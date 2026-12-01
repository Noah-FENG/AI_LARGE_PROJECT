# Digit Quest

Introduction to Artificial Intelligence (IDSC-GH 5040), Large Project, Group 1
Shiyan Wang, Zhimu Huang, Hongwei Wang, Xianghe (Eric) Meng, Noah Feng

The robot gets a mission from a rule-based chatbot. It explores a 6x6 grid with 3 hidden
prohibited cells, using model checking over possible worlds to decide which cells are
safe, and reads MNIST digits with a CNN plus a confidence threshold. It plans with BFS
and A\*-style search. Boards are generated as a CSP. Design notes: [docs/design.md](docs/design.md).

## Files

```
src/game.py              grid, Goal, simulator, RobotInterface
src/csp.py               CSP board generator (backtracking, rejection sampling)
src/chatbot.py           rule-based chatbot
src/classifier.py        CNN + confidence threshold
src/knowledge.py         hazard knowledge (model checking / local rules)
src/robot.py             navigation and collection decisions
src/visualize.py         figures
src/train_classifier.py  train the CNN and choose the threshold
src/demo.py              live demo
src/experiments.py       all experiments and figures
tests/test_digit_quest.py
data/  models/  results/  docs/  slides/
```

## How to run

```powershell
pip install -r requirements.txt
```

1. (Optional) retrain the classifier. The trained model is already in `models/`; training takes about 2.5 minutes on CPU and uses the GPU automatically if one is available.

   ```powershell
   python src/train_classifier.py
   ```

2. Run all experiments. Results go to `results/`.

   ```powershell
   python src/experiments.py
   ```

3. Run the tests.

   ```powershell
   python -m unittest discover tests
   ```

4. Start the live demo: chat first, then watch the robot.
   * `--pause replan|skip|collect` stops at the first decision of that kind.
   * `--pause-at N` stops at decision N.

   At a pause the demo prints the hazard knowledge, the digit in the current cell (prediction, confidence, tau) and the reason for the decision.

   ```powershell
   python src/demo.py --show --pause skip
   ```

5. Reproduce the three runs in `results/demo/` (log, final picture and GIF).

   ```powershell
   python src/demo.py --seed 3 --command "Get to the exit in as few steps as possible."
   ```

   ```powershell
   python src/demo.py --seed 3 --command "Reach the exit with exactly 12 points."
   ```

   ```powershell
   python src/demo.py --seed 3 --command "Reach the exit collecting as many ones as possible."
   ```

MNIST (`data/mnist.npz`) is downloaded automatically if missing. Every file in
`results/` is produced by `src/train_classifier.py` (`results/classifier/`),
`src/experiments.py` (csp, chatbot, adaptation, evaluation) or the three demo
commands above (`results/demo/`).

## Results (200 evaluation boards, 40-move budget)

| command | success | mean moves (successful runs) | mean copies (successful runs) |
|---|---|---|---|
| Get to the exit in as few steps as possible. | 100% | 13.34 (hidden-map optimum 10) | - |
| Reach the exit with exactly 12 points. | 100% | 17.68 | - |
| Reach the exit with exactly 25 points. | 99.5% | 21.83 | - |
| Reach the exit collecting as many ones as possible. | 100% | 38.87 | 2.91 |
| Reach the exit collecting as many sevens as possible. | 100% | 38.87 | 2.57 |

**Baselines** (same boards, same commands; see `results/evaluation/summary.md`):
* `local_rules` (local alarm rules only) needs 1.6-2.3 more moves.
* `no_threshold` (collect every prediction) fails up to 3% of collection runs.

**Classifier:** 99.27% test accuracy. The DEV-selected threshold tau = 0.975 accepts 95% of the digits, with 0.04% errors on the test set.

**Adaptation (retries on the same board):**
* fewest steps: 12.9 moves in attempt 1, 10.0 in attempt 2
* exact 12: 17.4 moves in attempt 1, 10.0 in attempt 2

**Most copies:** the "ones" and "sevens" runs use exactly the same number of moves on all 200 boards, and 64% of runs use all 40 moves.
* A copy is only visible after the robot visits its cell, and the robot collects it at once.
* Copies count first and moves only break ties, so the robot keeps exploring while it can still reach the exit, whatever digit was requested.

**Failure case:** a 6 read as a 5 with confidence 0.985 (`results/evaluation/failure_case.png`).

## Notes on fairness
* The robot only receives a `RobotInterface`, so labels and hazards cannot leak.
* The simulator never filters unsafe moves.
* Every executed move goes to a cell that is safe in all layouts consistent with the robot's own observations.
* Retries keep hazards and images fixed and reset position, score, moves and collectibles. The robot keeps its alarm readings and digit memory (disclosed).
* The threshold is chosen on DEV data only.
