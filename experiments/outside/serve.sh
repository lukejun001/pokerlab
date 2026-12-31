#!/bin/bash
# serve.sh: SHARINGAN's B blueprint on this computer only, locked in, without search. Stop it with Ctrl-C.
. "$(dirname "$0")/common.sh"; w="$ext/sharingan/weights"; t=$(dirname "$(find "$w/tables" -name river.u16 | head -1)")
exec "${box[@]}" "$ext/sharingan/sharingan-serve" --bind "127.0.0.1:$PORT" --no-auth --blueprint "$w/B-local-2e10.plcp" --buckets "$t" --sizing local --no-search --model-id sharingan-B --rate-rps 1000000 --rate-burst 1000000
