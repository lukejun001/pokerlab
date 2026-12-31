# Fifth batch for the Mac: flops, rake and other depths

Branch `runs/mac-5`, same folder and `.venv`. **No downloads and no installs.** Pure computing, the longest batch so far: flop measurements (about 12 to 16 hours) and about 25 hours of
training with matches in between. It needs 5 GB of free disk for its working files (`external/training`, not in git, mostly deleted as it goes) and up to 3 GB of memory. `W` is the number
of workers of the batches before (at most half the cores).

1. `bash experiments/mac5/one.sh tests 1`: all tests, since the code is newer.
2. `bash experiments/mac5/one.sh smoke 1`: both flop measurements once in a tiny form (its numbers mean nothing).
3. `caffeinate -i bash experiments/mac5/all.sh W` as a background task, saved and pushed after every stage:
   - flop solves, round two (`flop2_rule.txt`), and flops with several players (`multiflop_rule.txt`)
   - stored strategies (`strategies_rule.txt`): the whole bot on the finer strategy, if the fourth batch had a winner; a strategy for tables with rake; the depths 200, 45, 20 and 10bb
4. Afterwards `bash experiments/mac5/next.sh 6` waits for the sixth batch.

It reads the verdict and the strategies of the fourth batch from the branch `runs/mac-4` of this repository, so that batch must be finished and pushed. Finished pieces have a `.done` file
and are skipped; an interrupted training session starts again from the last saved state. The rules, spots, seeds, training times and numbers of deals were fixed before and must not change.
A crash may be fixed as long as what is measured stays the same, in a commit of its own that says what was wrong. `pokerlab/` is frozen for these runs.
