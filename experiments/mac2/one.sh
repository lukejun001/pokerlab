#!/bin/bash
# one.sh KIND NUMBER: one piece of work. Output in out/; a finished piece is not done again, so everything can be stopped and started again.
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../.." || exit 1; D=experiments/mac2; k=$1; n=$2; o="$D/out/${k}_$n"; [ -f "$o.done" ] && exit 0
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; py=${PY:-.venv/bin/python}; t=$(date +%s); s=${n%%_*}; f=${n##*_}
case $k in
 tests)   "$py" -m pytest -q tests ;;
 smoke)   "$py" $D/turnplay2.py 1 499 "$o.json" 1 && "$py" $D/asplayed.py 699 "$o.json" 1 && WAYS=0,1 "$py" $D/flopplay.py 799 "$o.json" 4 12 && DEEP=4,1,12 "$py" $D/preflop_duel.py 25 $D/new/first_25.json 500 1 "$o.json" ;;
 turn2)   "$py" $D/turnplay2.py 1 "$n" "$o.json" ;;
 turn2c)  "$py" $D/turnplay2.py 1 "$n" "$o.json" 12 "0,$(cat $D/out/candidate_turn2.txt)" ;;
 as)      "$py" $D/asplayed.py "$n" "$o.json" ;;
 flop)    "$py" $D/flopplay.py "$n" "$o.json" ;;
 flopc)   WAYS="0,$(cat $D/out/candidate_flop.txt)" "$py" $D/flopplay.py "$n" "$o.json" ;;
 duel)    "$py" $D/preflop_duel.py "$s" $D/new/first_$s.json "$f" 12 "$o.json" ;;
 cal)     "$py" -m pokerlab.solver.realization --stacks "$n" --classes-only --deep-flops --flops 192 --workers 1 --out "$o.json" ;;
 again)   [ -f "$D/out/place_$s.json" ] && export TODAY="$D/out/place_$s.json"; "$py" $D/preflop_duel.py "$s" $D/out/cal_$s.json "$f" 12 "$o.json" ;;
 *) echo "unknown kind $k"; exit 2 ;;
esac > "$o.txt" 2> "$o.err" && touch "$o.done" || { echo "FAILED $k $n: $(cat "$o.err" "$o.txt" | tail -n 1)"; exit 1; }
[ -s "$o.err" ] || rm -f "$o.err"; echo "$(date '+%d %H:%M') $k $n, $(( ($(date +%s) - t) / 60 )) min"
