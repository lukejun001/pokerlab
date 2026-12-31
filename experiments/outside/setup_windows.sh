#!/bin/bash
# setup_windows.sh: both bots on Windows, from Git Bash. Everything lands in external/ (not in git): 28.6 GB for SHARINGAN, 1.5 GB for tools, 0.3 GB for G5.
# Needs: a .NET SDK (8 or newer), a MinGW C++ compiler (GPP=path/to/g++.exe) and Python. Rust is fetched into external/tools. Can be started again at any time.
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"; ext="$root/external"; w() { cygpath -m "$1"; }; PY=${PY:-$root/.venv/Scripts/python.exe}; set -e
[ -n "$GPP" ] || { echo "GPP=path/to/g++.exe bash setup_windows.sh"; exit 2; }; mkdir -p "$ext"/{g5/bin,sharingan/bin,sharingan/weights,tools/cc/bin,scratch/tmp,scratch/target}
"$PY" "$here/check_lock_windows.py" || exit 1  # nothing of theirs runs before the lock holds
at() { [ "$(git -C "$ext/$1/src" rev-parse HEAD 2>/dev/null)" = "$3" ] || { mkdir -p "$ext/$1/src"; git -C "$ext/$1/src" init -q; git -C "$ext/$1/src" config core.autocrlf false; git -C "$ext/$1/src" fetch -q --depth 1 "$2" "$3"; git -C "$ext/$1/src" checkout -q FETCH_HEAD; }; }
at sharingan https://github.com/markokraemer/poker-sharingan 6a11d9b4e44e4819ed5eacb53552118ed1374f1b; at g5 https://github.com/Nemandza82/g5-poker-bot cc51e81ceaf3e61887e84cabdc94f9be9b5792d8
echo "== G5"; ( cd "$ext/g5/src/src/DecisionMaking"; PATH="$(dirname "$GPP"):$PATH" "$GPP" -std=c++11 -O2 -DNDEBUG -shared -static -w -I "$(w "$here/g5")" $(ls *.cpp | grep -vE 'SoTest|dllmain') -o "$(w "$ext/g5/bin/libdecisionmaking.so")" )
( cd "$here/g5"; dotnet build -c Release -p:Net=net$(dotnet --version | cut -d. -f1).0 "-p:G5=$(w "$ext/g5/src")" -o "$(w "$ext/g5/bin")" | tail -3; rm -rf obj bin )
echo "== SHARINGAN: B-local-2e10.plcp and buckets-200 come from huggingface.co/markokraemer/sharingan-1 (revision 7cc90ba); fetch.sh has names, sizes and checksums"
[ -f "$ext/sharingan/weights/B-local-2e10.plcp" ] && [ -d "$ext/sharingan/weights/tables/buckets-200" ] || { echo "the weights are missing in external/sharingan/weights"; exit 3; }
export CARGO_HOME="$(w "$ext/tools/cargo")" RUSTUP_HOME="$(w "$ext/tools/rustup")" TC=stable-x86_64-pc-windows-gnu
[ -f "$ext/tools/cargo/bin/cargo.exe" ] || { curl -sS -o "$ext/tools/rustup-init.exe" https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe; "$ext/tools/rustup-init.exe" -y --no-modify-path --profile minimal --default-toolchain $TC; }
"$PY" "$here/sharingan/prepare.py" "$(w "$ext/sharingan/src")"; ( cd "$ext/sharingan/src"; "$ext/tools/cargo/bin/cargo.exe" fetch --locked --target x86_64-pc-windows-gnu )
[ -f "$ext/tools/cc/bin/gcc.exe" ] || { echo "external/tools/cc needs gcc, as, ar, ld, ranlib and dlltool with their headers (a MinGW copy), for one library that contains C"; exit 4; }
export CARGO_TARGET_DIR="$(w "$ext/scratch/target")" TMP="$(w "$ext/scratch/tmp")" TEMP="$(w "$ext/scratch/tmp")" RUSTUP_TOOLCHAIN=$TC CARGO_NET_OFFLINE=true CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_PANIC=unwind
bin="$ext/tools/rustup/toolchains/$TC/bin"; PATH="$bin:$ext/tools/cc/bin:$PATH" "$PY" "$(w "$here/locked_windows.py")" --read "$(w "$ext/tools")" --read "$(w "$ext/sharingan/src")" --write "$(w "$ext/scratch")" --write "$(w "$ext/tools/cargo")" --memory 2500 \
 --folder "$(w "$ext/sharingan/src")" -- "$(w "$bin/cargo.exe")" build --release --locked --offline -j 3 -p sharingan-serve --bin lines
cp "$ext/scratch/target/release/lines.exe" "$ext/sharingan/bin/"; "$PY" "$here/commands_windows.py" "$(w "$ext")"; echo "BUILT"
