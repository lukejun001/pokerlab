#!/bin/bash
# one.sh KIND NUMBER: one piece of work. Output in out/; a finished piece is not done again, so everything can be stopped and started again.
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../.." || exit 1; k=$1; n=$2; o="experiments/mac/out/${k}_$n"; [ -f "$o.done" ] && exit 0
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; py=${PY:-.venv/bin/python}; t=$(date +%s)
case $k in
 tests)   "$py" -m pytest -q tests ;;
 smoke)   "$py" experiments/mac/turnplay.py 1 299 "$o.json" 1 ;;
 attack)  "$py" -m pokerlab part "$n/8" --experiment experiments/attack2.json --workers "${WORKERS:-1}" ;;
 turn)    "$py" experiments/mac/turnplay.py 1 "$n" "$o.json" ;;
 confirm) "$py" experiments/mac/turnplay.py 1 "$n" "$o.json" 12 "0,$(cat experiments/mac/out/candidate.txt)" ;;
 preflop) "$py" -m pokerlab.solver.realization --stacks "$n" --deep-flops --workers 1 --out "$o.json" ;;
 *) echo "unknown kind $k"; exit 2 ;;
esac > "$o.txt" 2> "$o.err" && touch "$o.done" || { echo "FAILED $k $n: $(cat "$o.err" "$o.txt" | tail -n 1)"; exit 1; }
[ -s "$o.err" ] || rm -f "$o.err"; echo "$(date '+%d %H:%M') $k $n, $(( ($(date +%s) - t) / 60 )) min"
