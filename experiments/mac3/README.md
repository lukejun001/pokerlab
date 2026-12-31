# Third batch for the Mac: computing only

Branch `runs/mac-3`, same folder and `.venv` as before. **No downloads and no installs**: an earlier version of this batch had them, it now runs elsewhere. The results are a few
megabytes of text. `W` is the number of workers of the batches before (at most half the cores).

1. `bash experiments/mac3/one.sh tests 1`: all tests, since the code is newer than in batch two.
2. `caffeinate -i bash experiments/mac3/all.sh W` as a background task, saved and pushed after every part:
   - the third attack on the adaptive player, with three limits for what it may risk (`attack3_rule.txt`): 296 blocks, about 40 core hours
   - an exam for the GTO strategy: an attacker that knows it (`exam_rule.txt`)
3. Afterwards `bash experiments/mac3/next.sh 4` waits for the fourth batch, the longest one: training a finer strategy for six players.

Finished parts have a `.done` file and are skipped, so everything can be stopped and started again with the same command. The rules, opponents, seeds and numbers of hands were fixed
before the first result and must not change; no rounds are added. A crash may be fixed as long as what is measured stays the same, in a commit of its own. `pokerlab/` is frozen.
