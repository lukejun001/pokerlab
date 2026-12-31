#!/bin/bash
# all.sh WORKERS: the whole second batch after tests and smoke. Two lanes: the long calibrations, and everything else. Saves and pushes after every stage.
cd "$(dirname "$0")" || exit 1; export PYTHONPATH="$(cd ../.. && pwd)"; W=$1; [ -n "$W" ] || { echo "all.sh WORKERS"; exit 2; }; py=${PY:-../../.venv/bin/python}; A=1; [ "$W" -ge 5 ] && A=2; B=$(( W > A ? W - A : 1 ))
save() { local at="$(date '+%d %H:%M')"; git add out; git diff --cached --quiet || git commit -q -m "Mac results: $1" || { echo "$at NOT COMMITTED: $1"; return; }
 GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/runs/mac-2 2>/dev/null && echo "$at saved: $1" || echo "$at NOT PUSHED: $1"; }
side() { local p=$1 k=$2; shift 2; printf '%s\n' "$@" | xargs -P "$p" -n 1 bash one.sh "$k"; }
score() { local o=$1; shift; "$py" "$@" > "out/$o.txt" 2>> out/score.err; cat "out/$o.txt"; }
parts() { local first=$1 s p; shift; for s in "$@"; do for p in 0 12 24 36 48 60 72 84; do echo "${s}_$((first + p))"; done; done; }
side "$A" cal 200 100 50 25 & cal=$!
side "$B" turn2 $(seq 500 523); score result_turn2 score_ways.py choose 2 0.5 out/candidate_turn2.txt out/turn2_*.json; save "turn solves, round two, choosing"
if [ -s out/candidate_turn2.txt ]; then side "$B" turn2c $(seq 600 623); score result_turn2_confirmed score_ways.py confirm 2 0.5 x out/turn2c_*.json; save "turn solves, round two, confirming"; fi
side "$B" as $(seq 700 723); score result_asplayed score_ways.py show 9 0.5 x out/as_*.json; save "turn and river as played"
side "$B" flop $(seq 800 823); score result_flop score_ways.py choose 2.5 1.0 out/candidate_flop.txt out/flop_*.json; save "flop solves, choosing"
if [ -s out/candidate_flop.txt ]; then side "$B" flopc $(seq 900 923); score result_flop_confirmed score_ways.py confirm 2.5 1.0 x out/flopc_*.json; save "flop solves, confirming"; fi
side "$B" duel $(parts 0 25 50 100)
for s in 25 50 100; do score "result_duel_$s" preflop_duel.py score out/duel_${s}_*.json; grep -q "verdict: the new one replaces" "out/result_duel_$s.txt" && cp "new/first_$s.json" "out/place_$s.json"; done; save "preflop duel, first calibration"
wait $cal; save "second calibration"
side "$W" again $(parts 96 25 50 100 200); for s in 25 50 100 200; do score "result_again_$s" preflop_duel.py score out/again_${s}_*.json; done; save "preflop duel, second calibration"; echo "ALL DONE"
