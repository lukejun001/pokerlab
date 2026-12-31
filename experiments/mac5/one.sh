#!/bin/bash
# one.sh KIND NUMBER: one piece of work. Output in out/; a finished piece is not done again, so everything can be stopped and started again.
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../.." || exit 1; D=experiments/mac5; k=$1; n=$2; o="$D/out/${k}_$n"; [ -f "$o.done" ] && exit 0
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; py=${PY:-.venv/bin/python}; t=$(date +%s)
case $k in
 tests)   "$py" -m pytest -q tests ;;
 smoke)   WAYS=0,1 "$py" $D/flopplay.py 1199 "$o.json" 4 12 && "$py" $D/multiflop.py 1399 "$o.json" 0,1 4 12 ;;
 flop)    "$py" $D/flopplay.py "$n" "$o.json" ;;
 flopc)   WAYS="0,$(cat $D/out/candidate_flop.txt)" "$py" $D/flopplay.py "$n" "$o.json" ;;
 multi)   "$py" $D/multiflop.py "$n" "$o.json" ;;
 multic)  "$py" $D/multiflop.py "$n" "$o.json" "0,$(cat $D/out/candidate_multi.txt)" ;;
 whole|rake|depth200|depth45|depth20|depth10) "$py" -m pokerlab part "$n/6" --experiment "$D/out/match_$k.json" --workers "${WORKERS:-1}" ;;
 *) echo "unknown kind $k"; exit 2 ;;
esac > "$o.txt" 2> "$o.err" && touch "$o.done" || { echo "FAILED $k $n: $(cat "$o.err" "$o.txt" | tail -n 1)"; exit 1; }
[ -s "$o.err" ] || rm -f "$o.err"; echo "$(date '+%d %H:%M') $k $n, $(( ($(date +%s) - t) / 60 )) min"
