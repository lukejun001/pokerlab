#!/bin/bash
# one.sh KIND NUMBER: one piece of work. Output in out/; a finished piece is not done again.
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../.." || exit 1; k=$1; n=$2; o="experiments/mac3/out/${k}_$n"; [ -f "$o.done" ] && exit 0
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; py=${PY:-.venv/bin/python}; t=$(date +%s)
case $k in
 tests)   "$py" -m pytest -q tests ;;
 attack3) "$py" -m pokerlab part "$n/12" --experiment experiments/attack3.json --workers "${WORKERS:-1}" ;;
 exam)    "$py" -m pokerlab part "$n/6" --experiment experiments/exam-lbr.json --workers "${WORKERS:-1}" ;;
 *) echo "unknown kind $k"; exit 2 ;;
esac > "$o.txt" 2> "$o.err" && touch "$o.done" || { echo "FAILED $k $n: $(cat "$o.err" "$o.txt" | tail -n 1)"; exit 1; }
[ -s "$o.err" ] || rm -f "$o.err"; echo "$(date '+%d %H:%M') $k $n, $(( ($(date +%s) - t) / 60 )) min"
