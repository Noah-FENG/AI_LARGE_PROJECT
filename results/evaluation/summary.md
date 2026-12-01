Evaluation on 200 boards (seeds 10000+), 40-move budget

| command | robot | success | mean moves (successful) | mean copies (successful) | failures |
|---|---|---|---|---|---|
| Get to the exit in as few steps as possible. | ours | 100.0% | 13.34 | - | - |
| Get to the exit in as few steps as possible. | local_rules | 100.0% | 15.64 | - | - |
| Get to the exit in as few steps as possible. | no_threshold | 100.0% | 13.34 | - | - |
| Reach the exit with exactly 12 points. | ours | 100.0% | 17.68 | - | - |
| Reach the exit with exactly 12 points. | local_rules | 100.0% | 19.74 | - | - |
| Reach the exit with exactly 12 points. | no_threshold | 99.0% | 17.46 | - | {'fail_wrong_digit': 2} |
| Reach the exit with exactly 25 points. | ours | 99.5% | 21.83 | - | {'fail_wrong_digit': 1} |
| Reach the exit with exactly 25 points. | local_rules | 100.0% | 23.43 | - | - |
| Reach the exit with exactly 25 points. | no_threshold | 97.0% | 21.45 | - | {'fail_wrong_digit': 6} |
| Reach the exit collecting as many ones as possible. | ours | 100.0% | 38.87 | 2.91 | - |
| Reach the exit collecting as many ones as possible. | local_rules | 100.0% | 38.94 | 2.88 | - |
| Reach the exit collecting as many ones as possible. | no_threshold | 99.5% | 38.86 | 2.96 | {'fail_wrong_digit': 1} |
| Reach the exit collecting as many sevens as possible. | ours | 100.0% | 38.87 | 2.57 | - |
| Reach the exit collecting as many sevens as possible. | local_rules | 100.0% | 38.94 | 2.54 | - |
| Reach the exit collecting as many sevens as possible. | no_threshold | 97.5% | 38.86 | 2.72 | {'fail_wrong_digit': 5} |

fewest steps: hidden-map shortest path = 10.00 moves on average; ours matches it on 53/200 boards

most copies: moves for '1s' and '7s' are identical on 200/200 boards; 64% of runs use all 40 moves. Copies come first and moves only break ties, so the robot keeps exploring (every new cell may hide a copy) until it must head to the exit.

failure case: board 10177, reach the exit with exactly 25 points: declared 5 at (3, 1), which is wrong (true label 6, confidence 0.985)