# Runs for the Mac

Long offline calculations for the final GTO work, prepared on another computer. Nothing here plays anywhere or uses the network, apart from
pushing the results to this branch (`runs/mac`).

1. `bash experiments/mac/setup.sh` shows the machine, makes `.venv` in this folder and prints how many workers to use (at most half the cores).
2. `bash experiments/mac/one.sh tests 1` runs all tests (`out/tests_1.txt`).
3. `bash experiments/mac/one.sh smoke 1` runs the turn comparison once in a very small form. It has never run before: this is its first real test.
4. `caffeinate -i bash experiments/mac/all.sh WORKERS` does the rest and pushes `out/` after every stage:
   - the second attack on the adaptive player, parts 6 to 8 of 8 (`attack2_rule.txt`; parts 1 to 5 are played on the other computer)
   - seven ways to solve the turn: spots 300-323 choose a candidate, fresh spots 400-423 confirm it (`turnplay_rule.txt`)
   - calibration before the flop at 25, 50 and 100 big blinds with turns and rivers played out

Finished pieces have a `.done` file and are skipped, so everything can be stopped and started again with the same command.

The rules, spots, seeds, iterations and thresholds were fixed before the first result. They must not change, and no rounds are added.
A crash may be fixed as long as what is measured stays the same; the fix belongs in its own commit that says what was wrong.
The code in `pokerlab/` is frozen for these runs.
