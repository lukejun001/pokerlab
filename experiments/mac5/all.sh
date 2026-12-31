#!/bin/bash
# all.sh WORKERS [SESSION_MINUTES]: the fifth batch after tests and smoke. Saves and pushes after every stage. Adapts to the verdict of the fourth batch, which it reads from its branch.
cd "$(dirname "$0")" || exit 1; export WORKERS=$1; M=${2:-50}; [ -n "$WORKERS" ] || { echo "all.sh WORKERS"; exit 2; }; W=$WORKERS; here="$PWD"; root="$(cd ../.. && pwd)"; export PYTHONPATH="$root"; py=${PY:-$root/.venv/bin/python}
T="$root/external/training"; mkdir -p "$T"; free=$(df -k . | tail -1 | awk '{print int($4 / 1048576)}'); [ "$free" -ge 5 ] || { echo "only $free GB of disk free, 5 are needed"; exit 3; }
save() { [ -n "$NOSAVE" ] && return; local at="$(date '+%d %H:%M')"; git add out; git diff --cached --quiet || git commit -q -m "Mac results: $1" || { echo "$at NOT COMMITTED: $1"; return; }
 GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/runs/mac-5 2>/dev/null && echo "$at saved: $1" || echo "$at NOT PUSHED: $1"; }
side() { local k=$1; shift; printf '%s\n' "$@" | xargs -P "$W" -n 1 bash one.sh "$k"; }
score() { local o=$1; shift; "$py" "$@" > "out/$o.txt" 2>> out/score.err; cat "out/$o.txt"; }
# --- flop solves
side flop $(seq 1200 1223); score result_flop score_ways.py choose 2 1.0 out/candidate_flop.txt out/flop_*.json; save "flop solves, round two, choosing"
if [ -s out/candidate_flop.txt ]; then side flopc $(seq 1300 1323); score result_flop_confirmed score_ways.py confirm 2 1.0 x out/flopc_*.json; save "flop solves, round two, confirming"; fi
side multi $(seq 1400 1423); score result_multi score_ways.py choose 2 1.0 out/candidate_multi.txt out/multi_*.json; save "flops with several players, choosing"
if [ -s out/candidate_multi.txt ]; then side multic $(seq 1500 1523); score result_multi_confirmed score_ways.py confirm 2 1.0 x out/multic_*.json; save "flops with several players, confirming"; fi
# --- stored strategies: which one is in force after the fourth batch?
if [ ! -f "$T/fourth.txt" ]; then
 git fetch -q origin runs/mac-4 && git show FETCH_HEAD:experiments/mac4/out/result.txt > "$T/fourth.tmp" && grep -q "^verdict:" "$T/fourth.tmp" || { echo "FAILED: no verdict of the fourth batch"; exit 4; }
 for g in 200 80; do git show "FETCH_HEAD:experiments/mac4/out/blueprint_$g.npz" > "$T/fourth_$g.npz" || exit 4; done; git show FETCH_HEAD:experiments/mac4/out/buckets_200.npz > "$T/buckets_200.npz" || exit 4; mv "$T/fourth.tmp" "$T/fourth.txt"; fi
G=80; force=stored; if grep -q "200 groups PASSES" "$T/fourth.txt"; then G=200; force=external/training/fourth_200.npz; elif grep -q "80 groups PASSES" "$T/fourth.txt"; then force=external/training/fourth_80.npz; fi
[ -f "$root/pokerlab/solver/data/buckets_200.npz" ] || cp "$T/buckets_200.npz" "$root/pokerlab/solver/data/buckets_200.npz"
echo "$G groups, in force: $force" | tee out/in_force.txt
matches() { local k=$1 kind=$2 new=$3 old=$4 p; (cd "$root" && "$py" experiments/mac5/strategies.py make "$kind" "experiments/mac5/out/match_$k.json" "$new" "$old") || exit 5
 for p in 1 2 3 4 5 6; do bash one.sh "$k" $p || exit 6; save "matches $k, part $p of 6"; done; score "result_$k" strategies.py score "$kind" out/${k}_?.txt; save "matches $k, scored"; }
train() { local name=$1 sessions=$2 s; shift 2
 for s in $(seq 1 "$sessions"); do [ -f "out/train_${name}_$s.done" ] && continue
  (cd "$root" && NUMBA_NUM_THREADS=$W OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 "$py" -m pokerlab.solver.blueprint --minutes "$M" --threads "$W" --buckets "$G" --out "external/training/$name.npz" --checkpoint "external/training/state_$name.npz" "$@") > "out/train_${name}_$s.txt" 2>&1 \
   && touch "out/train_${name}_$s.done" || { echo "FAILED training $name, session $s: $(tail -n 1 "out/train_${name}_$s.txt")"; exit 7; }
  save "training $name, session $s of $sessions: $(tail -n 1 "out/train_${name}_$s.txt" | grep -o 'after.*')"; done
 [ -f "out/$name.npz" ] || { cp "$T/$name.npz" out/ && save "strategy $name"; rm -f "$T/state_$name.npz"; }; }
[ "$force" = stored ] || matches whole whole "$force" stored
train rake 9 --stack 100 --rake 0.05 --rake-cap 3; matches rake rake experiments/mac5/out/rake.npz "$force"
for x in "200 9 5" "45 6 4" "20 4 4" "10 2 4"; do set -- $x; train "depth$1" "$2" --stack "$1" --preflop-raises "$3"; matches "depth$1" "$1" "experiments/mac5/out/depth$1.npz" stored; done
echo "ALL DONE"
