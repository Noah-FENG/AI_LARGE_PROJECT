# Digit Quest: design notes

One section per presentation part, so that anyone in the team can present any
part. The numbers come from `results/` (regenerate them with `python src/experiments.py`).

## 1. Whole structure

**Rules in brief**
* 6x6 grid, start S=(0,0), exit E=(5,5), at most 40 moves.
* 3 hidden prohibited cells; entering one fails the run.
* A safe cell raises an alarm iff an orthogonal neighbour is prohibited.
* The 31 other cells each hold one MNIST image, seen only when visited.
* Collecting = declaring the digit. It is free; a wrong declaration fails the run.
* Missions: exact total, fewest steps, most copies of one digit.

```
user text -> chatbot.py -> Goal ──────────────┐
                                              ▼
csp.py (board) -> game.py (hidden board) <-> RobotInterface <-> robot.py
                                                                  ├ knowledge.py  (possible worlds)
                                                                  └ classifier.py (CNN + threshold)
```

| file | content |
|---|---|
| `game.py` | grid helpers, BFS, `Goal`, the simulator `Game`, `RobotInterface` |
| `csp.py` | CSP constraints, backtracking, rejection sampling, `make_board` |
| `chatbot.py` | rule-based intent and parameter parsing with clarification |
| `classifier.py` | CNN, training, threshold selection, `DigitClassifier` |
| `knowledge.py` | `ModelCheckingKB` (ours) and `LocalRulesKB` (baseline) |
| `robot.py` | perceive -> decide -> act loop and the three mission policies |
| `visualize.py` | drawings of layouts and of the robot's knowledge |
| `train_classifier.py`, `demo.py`, `experiments.py` | entry points |

**No leakage**
* The robot only gets a `RobotInterface` with `observe / move / collect / stop / is_running`.
* An observation contains the current cell's alarm and image, the moves left and the score, but never labels or hazards.
* The simulator executes every move as requested, so a move into a prohibited cell really fails.

## 2. CSP board generation and safe movement

**CSP model**
* Variables: `x_c` in {0,1} for each cell (1 = prohibited).
* C1: `sum x_c = 3`.
* C2: S, E and their neighbours are not prohibited.
* C3: S and E are connected through safe, alarm-free cells (checked with BFS).

**Randomized backtracking**
* Cells are assigned in random order.
* Protected cells may only take 0.
* A branch stops when too few cells remain to place 3.
* C3 is checked on partial assignments, because adding a prohibited cell can only remove alarm-free cells.
* About 34 search nodes per board.

**Rejection sampling** draws 3 random cells until C1-C3 hold; it is used to show rejected examples.
4060 layouts satisfy C1+C2; **2208** also satisfy C3.
The figure `results/csp/accepted_vs_rejected.png` shows one accepted layout and two rejected ones (one fails C2, one fails only C3).

**Safe movement = model checking over possible worlds**
* The robot starts with all 2208 valid layouts (public rules only).
* Standing on cell c with alarm reading a removes every layout where c is prohibited or where c's alarm differs from a.
* A cell is **certified safe** iff it is safe in every remaining layout, and **certified prohibited** iff prohibited in all of them.
* This is sound, because the true layout is never removed.
* It also derives facts that local rules miss. For example, it certifies prohibited cells using the "exactly 3" rule and C3.
* The robot only steps on certified-safe cells.
* Because a safe, alarm-free route always exists (C3), certified cells always lead to the exit.
* Baseline `LocalRulesKB` uses only: no alarm -> neighbours safe; an alarm with one unknown neighbour -> that neighbour is prohibited.
* The `p` shown in the figures is the **share of consistent layouts** in which a cell is prohibited.
  * It counts every valid layout equally, but the backtracking generator does not sample layouts exactly uniformly, so `p` is not a true probability.
  * It is used only for display and for ranking. Certification (p = 0 or 1) does not depend on any distribution.

## 3. Chatbot and digit classification

**Chatbot**
1. Lower-case the text and turn number words into digits ("twelve" -> 12, "ones" -> "1s",
   "one hundred and twenty" -> 120). Amounts that are not exact numbers ("a dozen", "hundreds") are treated as invalid, so the bot asks again.
2. Score keyword rules per intent; strong cues from two intents count as ambiguous.
3. Extract the parameter: a nonnegative integer target, or a digit 0-9.
4. If the parameter is missing, invalid or ambiguous, ask a question and remember which mission is waiting for it.

Example: "Collect as many as you can" -> "Which digit should I collect?" -> "sevens" -> `Goal(most_copies, digit=7)`.
All dialogues are in `results/chatbot/dialogues.txt`.

**Classifier**
* A small CNN (2 conv layers, max-pooling, dropout, 2 dense layers) trained with Adam for 8 epochs, with random 2-pixel shifts as augmentation.
* TRAIN 54k / DEV 6k come from the MNIST training set; the MNIST test set is the final test set and also supplies the board images.

**Collect-or-skip rule**
* Confidence = the largest softmax probability.
* A wrong declaration loses the whole run, while skipping is free. So the robot collects only if confidence >= tau.
* tau is the smallest threshold whose error rate on accepted **DEV** images is at most 0.1%.
  * Every distinct confidence value is tried as a candidate, so tied confidences (many are exactly 1.0) are accepted or rejected together, just like the `>= tau` rule.
  * Result: tau = 0.975. DEV: 95.3% accepted, 0.09% errors. Test: 95.3% accepted, 0.04% errors; test accuracy 99.27%.
* On top of that, in exact total the robot only collects digits that belong to a feasible plan, so it never overshoots.
* **Every skipped digit is logged with its reason**, which makes the rule visible in the demo:
  * "skip 9 (conf 0.84 < tau 0.975)"
  * "skip 7: not part of an exact-sum plan yet"
  * "skip 7: would overshoot"
  * "skip 3: not the requested digit 1"
  * "skip 5: this mission collects nothing"

## 4. Navigation, collection and adaptation

**State**
* position, moves left, score and collected cells
* hazard knowledge (the remaining worlds)
* digit memory: cell -> (label, confidence, confident?)

The robot re-plans after every action.

**Fewest steps (A\*-style)**
* Candidates: the exit (if a certified route exists) and unvisited certified-safe cells.
* Pick the candidate minimising `BFS distance through certified cells + optimistic BFS distance to E`. The optimistic part may cross unknown cells; it is only an estimate.

**Exact total**
* Enumerate every subset of the (up to 10 nearest) confident digits that sums exactly to what is still needed.
* Order each subset greedily (nearest digit first; fast, but not always the optimal order), and follow the shortest resulting plan that fits in the moves left.
* A digit is collected only when it is part of that plan.
* If no plan exists, explore the cell that adds the least to a route to E.
* Stop early if nothing affordable is left.

**Most copies**
* Collect every confident copy the robot stands on.
* Keep exploring while "explore this cell + collect all known copies + go to E" still fits in the moves left; then collect and exit.
* **Why it uses (almost) the whole budget.** The mission ranks copies first and moves only as a tie-breaker.
  * A copy only becomes visible when the robot stands on its cell, and the robot collects it immediately. So "known but not yet collected" copies are almost always empty.
  * Every unexplored cell may still hide a copy. Stopping early can never gain a copy, while one more cell might.
  * So the best policy is to explore as long as the exit stays reachable.
  * As a result, the route does not depend on which digit was requested: "ones" and "sevens" use exactly the same moves on all 200 evaluation boards, and 64% of the runs use all 40 moves.
  * The subset planner matters on retries, when the digit memory already knows where copies are.

**Budget:** once a certified route to E exists, its exact length is used; before that, the optimistic estimate plus 2 spare moves.

**Visible adaptation**
* (A) **Within a run** (`results/adaptation/replan_board*.png`): an alarm removes many worlds, the cell on the planned route is no longer certified, the estimated remaining moves go up, and the robot takes a new route.
* (B) **Retries on the same board** (`results/adaptation/retries.png`): position, score, moves and collected cells are reset. The robot **keeps (disclosed)** its alarm readings (worlds) and digit memory. No parameters are learned and no hidden information is used. Attempt 2 is much shorter.

## 5. Evaluation

`experiments.py` plays 200 boards (seeds 10000+, not used during development) with
5 chatbot commands and the same 40-move budget for three robots:
* **ours**
* **local_rules** (hazard-reasoning ablation)
* **no_threshold** (collects every prediction)

Results are in `results/evaluation/summary.md` and `results.png`.

| mission | success (ours) | mean moves of successful runs |
|---|---|---|
| fewest steps | 100% | 13.34 (hidden-map optimum 10.0; `local_rules` 15.64) |
| exact 12 | 100% | 17.68 (`local_rules` 19.74; `no_threshold` 99.0% success) |
| exact 25 | 99.5% | 21.83 (`no_threshold` 97.0% success) |
| most 1s | 100%, 2.91 copies | 38.87 |
| most 7s | 100%, 2.57 copies | 38.87 (identical moves to most 1s, see section 4) |

A failure case is in `failure_case.png`: a 6 read as a 5 with confidence 0.985. The
threshold bounds this risk but cannot remove it. Better calibration (temperature
scaling, ensembles) or a stricter threshold after several copies are collected
would help.
