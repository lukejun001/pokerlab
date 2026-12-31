#!/bin/bash
# fetch.sh: both sources at fixed commits and SHARINGAN's B blueprint (28.3 GB) with its card tables (0.3 GB), checked by their published checksums. Can be started again at any time.
. "$(dirname "$0")/common.sh"; export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
source_at() { local d="$ext/$1/src"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] || { mkdir -p "$d" && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 "$2" "$3" && git -C "$d" checkout -q FETCH_HEAD; }; echo "$1: $(git -C "$d" rev-parse HEAD)"; }
source_at sharingan https://github.com/markokraemer/poker-sharingan 6a11d9b4e44e4819ed5eacb53552118ed1374f1b || exit 1
source_at g5 https://github.com/Nemandza82/g5-poker-bot cc51e81ceaf3e61887e84cabdc94f9be9b5792d8 || exit 1
w="$ext/sharingan/weights"; mkdir -p "$w"; cd "$w" || exit 1; B=https://huggingface.co/markokraemer/sharingan-1/resolve/7cc90baa6c4350692668dd70e29601d5590a0d71
size() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1" 2>/dev/null || echo 0; }
get() { local f=$1 want=$2 sum=$3 i; [ -f "$f.ok" ] && return 0
 for i in $(seq 1 400); do [ "$(size "$f")" -ge "$want" ] && break; curl -sS -L -C - --connect-timeout 30 --speed-limit 20000 --speed-time 60 -o "$f" "$B/$f" 2>> get.err || sleep 8; done
 [ "$(size "$f")" = "$want" ] && [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$sum" ] && touch "$f.ok" && echo "$(date +%H:%M) $f: complete, checksum right" || { echo "$f: INCOMPLETE OR WRONG CHECKSUM"; return 1; }; }
get buckets-200.tar 276817920 72c46597e63c6a245037d65989e72e8d03e76078aa758f149a9b2c61694227bc || exit 2
if [ ! -f B-local-2e10.plcp ]; then
 get B-local-2e10.plcp.part-01 1451514478 1f6f79cb4e3f787c6966cd8f0d749e3060fa9448f82b7d2bff581c975b9198e4 || exit 3
 get B-local-2e10.plcp.part-00 26843545600 abf7c46f7076ff3ac44fc98564e1a38928932cae1c3b7a0842169a26152763f2 || exit 4
 cat B-local-2e10.plcp.part-01 >> B-local-2e10.plcp.part-00 && [ "$(size B-local-2e10.plcp.part-00)" = 28295060078 ] && mv B-local-2e10.plcp.part-00 B-local-2e10.plcp && rm -f B-local-2e10.plcp.part-01 *.part-0?.ok || { echo "joining failed"; exit 5; }
fi
tar tf buckets-200.tar | grep -qE '^/|(^|/)\.\.(/|$)' && { echo "the archive wants to write elsewhere"; exit 6; }; mkdir -p tables && tar xf buckets-200.tar -C tables && find tables -name '*.u16' | sort; echo "FETCHED"
