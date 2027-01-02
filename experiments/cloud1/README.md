# Start-to-finish test, shared between cloud sessions

What a perfect opponent wins from the bot over flop, turn and river, on hands that come up six-handed. The question and the pass mark are in
`start_to_finish_rule.txt`, fixed before the first hand. This folder only runs the calculations. It judges nothing.

Steps for a session with share X (a, b, c or d), from the repository root on the branch `runs/cloud-1`:

1. `python3 -m venv /tmp/venv && /tmp/venv/bin/pip install -q "pokerkit>=0.7" "numpy>=1.26" "numba>=0.60" "pandas>=2.0" "pyyaml>=6.0"`
2. `/tmp/venv/bin/python experiments/cloud1/run.py trial` (about 4 minutes, so with a timeout of ten). It must say TRIAL MATCHES. If not, stop and report the output.
3. `/tmp/venv/bin/python experiments/cloud1/run.py X` starts the share in the background.
4. `/tmp/venv/bin/python experiments/cloud1/run.py wait` in the foreground, with a timeout of ten minutes. Repeat it until it says ALL DONE. Do not end the turn before that: the machine pauses without activity and the work is lost.
5. After the trial and after every `wait`, commit `experiments/cloud1/out` and push.

Change no code, no settings and no rule. If a solve FAILED, commit its `.txt`, run step 3 once more, and report it.
