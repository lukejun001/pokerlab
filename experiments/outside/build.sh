#!/bin/bash
# build.sh: both bots from source. Rust's packages are fetched first; everything that runs code of theirs (build scripts included) runs locked in.
. "$(dirname "$0")/common.sh"; set -e
g="$ext/g5/src"; out="$ext/g5/bin"; mkdir -p "$out"
"${box[@]}" true; echo "== G5"
( cd "$g/src/DecisionMaking" && clang++ -std=c++11 -O2 -DNDEBUG -fPIC -shared -w -I "$here/g5" $(ls *.cpp | grep -vE 'SoTest|dllmain') -o "$out/libdecisionmaking.so" )
( cd "$here/g5" && dotnet build -c Release -p:G5="$g" -o "$out" 2>&1 | tail -4 ); rm -rf "$here/g5/obj" "$here/g5/bin"
echo "== SHARINGAN"; cd "$ext/sharingan/src"; export CARGO_TARGET_DIR="$scratch/target"
cargo fetch --locked; real="${CARGO_HOME:-$HOME/.cargo}"
sandbox-exec -D "ROOT=$root" -D "HOME=$(cd "$HOME" && pwd -P)" -D "SCRATCH=$scratch" -D "CARGO=$real" -D "RUSTUP=${RUSTUP_HOME:-$HOME/.rustup}" -p '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath (param "SCRATCH")) (subpath (param "CARGO")) (literal "/dev/null"))(deny file-read* (subpath (param "HOME")))(allow file-read-metadata (subpath (param "HOME")))(allow file-read* (subpath (param "ROOT")) (subpath (param "CARGO")) (subpath (param "RUSTUP")))' \
 cargo build --release --locked --offline -p sharingan-serve --config 'profile.release.panic="unwind"' 2>&1 | tail -3
cp "$CARGO_TARGET_DIR/release/sharingan-serve" "$ext/sharingan/sharingan-serve"; echo "BUILT"
