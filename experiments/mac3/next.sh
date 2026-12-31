#!/bin/bash
# next.sh NUMBER: ends as soon as the branch runs/mac-NUMBER exists on GitHub (looks every 5 minutes, for up to three days).
cd "$(dirname "$0")" || exit 1
for i in $(seq 1 864); do h=$(GIT_TERMINAL_PROMPT=0 git ls-remote origin "refs/heads/runs/mac-$1" 2>/dev/null | cut -f1); [ -n "$h" ] && { echo "batch $1 is there: $h"; exit 0; }; sleep 300; done; echo "no batch $1 within three days"; exit 1
