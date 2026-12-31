#!/bin/bash
# all.sh WORKERS: the third batch after the tests. Saves and pushes after every part.
cd "$(dirname "$0")" || exit 1; export WORKERS=$1; [ -n "$WORKERS" ] || { echo "all.sh WORKERS"; exit 2; }; py=${PY:-../../.venv/bin/python}
save() { local at="$(date '+%d %H:%M')"; git add out; git diff --cached --quiet || git commit -q -m "Mac results: $1" || { echo "$at NOT COMMITTED: $1"; return; }
 GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/runs/mac-3 2>/dev/null && echo "$at saved: $1" || echo "$at NOT PUSHED: $1"; }
for p in $(seq 1 12); do bash one.sh attack3 $p; save "third attack, part $p of 12"; done
"$py" score_attack3.py ../attack3.json out/attack3_*.txt | tee out/result_attack3.txt; save "third attack, scored"
for p in $(seq 1 6); do bash one.sh exam $p; save "exam, part $p of 6"; done
"$py" score_exam.py ../exam-lbr.json out/exam_*.txt | tee out/result_exam.txt; save "exam, scored"; echo "ALL DONE"
