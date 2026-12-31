#!/bin/bash
# check.sh: is the lock tight, and do both bots play by our rules? Results in out/. No matches.
. "$(dirname "$0")/common.sh"; cd "$root" || exit 1; o="$here/out"; mkdir -p "$o"; py=${PY:-.venv/bin/python}; export PYTHONPATH="$root"
{ echo "network: $("${box[@]}" curl -sS -m 8 https://example.com > /dev/null 2>&1 && echo OPEN || echo closed)"; echo "own files: $("${box[@]}" ls "$HOME/Library" > /dev/null 2>&1 && echo READABLE || echo closed)"
  echo "writing: $("${box[@]}" touch "$root/not-allowed" 2>/dev/null && echo POSSIBLE || echo closed)"; } | tee "$o/lock.txt"; rm -f "$root/not-allowed"
grep -qE "OPEN|READABLE|POSSIBLE" "$o/lock.txt" && { echo "THE LOCK IS NOT TIGHT"; exit 1; }
cmd=$("$py" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${box[@]}" "$(command -v dotnet)" "$ext/g5/bin/G5Bridge.dll")
"$py" -m pokerlab.connectors.outside_check g5 --hands 2000 --command "$cmd" > "$o/g5_100bb.txt" 2>&1 & "$py" -m pokerlab.connectors.outside_check g5 --hands 500 --stack 200 --seed 2 --command "$cmd" > "$o/g5_200bb.txt" 2>&1 &
bash "$here/serve.sh" > "$scratch/serve.log" 2>&1 & s=$!; for i in $(seq 1 90); do curl -s -m 2 "http://127.0.0.1:$PORT/v1/health" > /dev/null && break; sleep 1; done
curl -s -m 5 "http://127.0.0.1:$PORT/v1/info" > "$o/sharingan_info.json"; "$py" -m pokerlab.connectors.outside_check sharingan --hands 5000 --url "http://127.0.0.1:$PORT" > "$o/sharingan.txt" 2>&1; kill $s; wait
for f in "$o"/g5_*.txt "$o/sharingan.txt"; do echo "$(basename "$f"): $(tail -n 1 "$f")"; done
