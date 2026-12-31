# Fourth batch for the Mac: a finer strategy for six players

Branch `runs/mac-4`, same folder and `.venv`. **No downloads and no installs.** Pure computing, about 15 hours of training and 1 to 2 of matches. It needs 4 GB of free disk for its
working files (`external/training`, not in git; about 1.5 GB are used, most of it is deleted at the end) and up to 3 GB of memory. `W` is the number of workers of the batches before.

1. `.venv/bin/python -m pytest -q tests`: all tests, since the code is newer.
2. `caffeinate -i bash experiments/mac4/all.sh W` as a background task: hand groups, training in sessions of 50 minutes, matches, verdict (`rule.txt`). Pushed after every step.
3. Afterwards `bash experiments/mac4/next.sh 5` waits for the fifth batch.

Finished sessions have a `.done` file and are skipped; an interrupted one starts again from the last saved state. The rule, the training time, the seeds and the numbers of deals were
fixed before and must not change. A crash may be fixed as long as what is measured stays the same, in a commit of its own.
