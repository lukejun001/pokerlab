# common.sh: what the other scripts share. Everything stays inside this checkout: external/ (theirs, not in git) and experiments/outside (ours).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; root="$(cd "$here/../.." && pwd -P)"; ext="$root/external"; scratch="$ext/scratch"; mkdir -p "$scratch"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_EnableDiagnostics=0 DOTNET_CLI_HOME="$scratch" TMPDIR="$scratch"
[ -d "$root/tools/dotnet" ] && export DOTNET_ROOT="$root/tools/dotnet" PATH="$root/tools/dotnet:$PATH"
[ -d "$root/tools/cargo" ] && export CARGO_HOME="$root/tools/cargo" RUSTUP_HOME="$root/tools/rustup" PATH="$root/tools/cargo/bin:$PATH"
PORT=${PORT:-8080}; box=(sandbox-exec -D "ROOT=$root" -D "HOME=$(cd "$HOME" && pwd -P)" -D "SCRATCH=$scratch" -D "PORT=localhost:$PORT" -f "$here/locked.sb")
