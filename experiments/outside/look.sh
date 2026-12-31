#!/bin/bash
# look.sh: is everything there that the builds need? Changes nothing.
. "$(dirname "$0")/common.sh"; miss=0; need() { if command -v "$1" > /dev/null; then echo "ok       $1: $($2 2>&1 | head -1)"; else echo "MISSING  $1 ($3)"; miss=1; fi; }
need clang++ "clang++ --version" "Apple's command line tools: xcode-select --install"
need cargo "cargo --version" "Rust, https://rustup.rs; put it in tools/ of this checkout, see README"
need dotnet "dotnet --version" ".NET 10 SDK, https://dot.net; put it in tools/ of this checkout, see README"
need sandbox-exec "echo part of macOS" "part of macOS"
free=$(df -g "$root" | tail -1 | awk '{print $4}'); echo "free disk: $free GB (needed: 40)"; [ "$free" -ge 40 ] || miss=1; [ $miss = 0 ] && echo "ALL THERE" || echo "NOT YET"; exit $miss
