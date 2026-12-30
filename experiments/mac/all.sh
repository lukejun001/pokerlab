#!/bin/bash
# all.sh WORKERS: everything after setup, tests and smoke, in order. Saves and pushes the results after every stage.
cd "$(dirname "$0")" || exit 1; W=$1; [ -n "$W" ] || { echo "all.sh WORKERS"; exit 2; }; py=${PY:-../../.venv/bin/python}
save() { local at="$(date '+%d %H:%M')"; git add out; git diff --cached --quiet || git commit -q -m "Mac results: $1" || { echo "$at NOT COMMITTED: $1"; return; }
 GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:runs/mac 2>/dev/null && echo "$at saved: $1" || echo "$at NOT PUSHED: $1"; }
side() { p=$1; k=$2; shift 2; printf '%s\n' "$@" | xargs -P "$p" -n 1 bash one.sh "$k"; }
export WORKERS=$W; side 1 attack 6 7 8; save "second attack, parts 6 to 8"
side "$W" turn $(seq 300 323); "$py" score_turn.py choose out/turn_*.json > out/turn_choice.txt; cat out/turn_choice.txt; save "turn solves, choosing"
if [ -s out/candidate.txt ]; then side "$W" confirm $(seq 400 423); "$py" score_turn.py confirm out/confirm_*.json > out/turn_confirmed.txt; cat out/turn_confirmed.txt; save "turn solves, confirming"; fi
side "$(( W < 3 ? W : 3 ))" preflop 25 50 100; save "calibration before the flop"; echo "ALL DONE"
