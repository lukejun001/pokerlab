#!/bin/bash
# all.sh WORKERS [SESSIONS MINUTES]: trains both strategies in sessions (new boards each time, continues where it stopped), then plays the matches. Pushes after every step.
cd "$(dirname "$0")/../.." || exit 1; W=$1; S=${2:-9}; M=${3:-50}; [ -n "$W" ] || { echo "all.sh WORKERS"; exit 2; }; D=experiments/mac4; py=${PY:-.venv/bin/python}
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; state=external/training; mkdir -p "$state"
free=$(df -k . | tail -1 | awk '{print int($4 / 1048576)}'); [ "$free" -ge 4 ] || { echo "only $free GB of disk free, 4 are needed"; exit 3; }
save() { local at="$(date '+%d %H:%M')"; git add $D/out; git diff --cached --quiet || git commit -q -m "Mac results: $1" || { echo "$at NOT COMMITTED: $1"; return; }
 GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/runs/mac-4 2>/dev/null && echo "$at saved: $1" || echo "$at NOT PUSHED: $1"; }
for g in 200 80; do
 if [ $g != 80 ] && [ ! -f pokerlab/solver/data/buckets_$g.npz ]; then NUMBA_NUM_THREADS=$W "$py" -m pokerlab.solver.abstraction --buckets $g > $D/out/groups_$g.txt 2>&1 || { echo "FAILED groups $g"; exit 4; }; cp pokerlab/solver/data/buckets_$g.npz $D/out/; echo "$(date '+%d %H:%M') $g groups made"; fi
 for s in $(seq 1 $S); do [ -f $D/out/train_${g}_$s.done ] && continue
  NUMBA_NUM_THREADS=$W "$py" -m pokerlab.solver.blueprint --minutes $M --threads $W --buckets $g --out $state/blueprint_$g.npz --checkpoint $state/state_$g.npz > $D/out/train_${g}_$s.txt 2>&1 && touch $D/out/train_${g}_$s.done || { echo "FAILED training $g session $s: $(tail -n 1 $D/out/train_${g}_$s.txt)"; exit 5; }
  save "training with $g groups, session $s of $S: $(tail -n 1 $D/out/train_${g}_$s.txt | grep -o 'after.*')"; done
 [ -f $D/out/blueprint_$g.npz ] || { cp $state/blueprint_$g.npz $D/out/ && save "strategy with $g groups"; rm -f $state/state_$g.npz; }; done
"$py" $D/matches.py make $D/out/matches.json; export NUMBA_NUM_THREADS=1
for p in 1 2 3 4 5 6; do [ -f $D/out/match_$p.done ] && continue; "$py" -m pokerlab part $p/6 --experiment $D/out/matches.json --workers $W > $D/out/match_$p.txt 2> $D/out/match_$p.err && touch $D/out/match_$p.done || { echo "FAILED match part $p: $(tail -n 1 $D/out/match_$p.err)"; exit 6; }; save "matches, part $p of 6"; done
"$py" $D/matches.py score $D/out/match_?.txt | tee $D/out/result.txt; save "matches, scored"; echo "ALL DONE"
