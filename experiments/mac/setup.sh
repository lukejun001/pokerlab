#!/bin/bash
# setup.sh: what is this Mac, and a Python environment inside this folder (.venv). Changes nothing outside the folder.
cd "$(dirname "$0")/../.." || exit 1
c=$(sysctl -n hw.physicalcpu); g=$(( $(sysctl -n hw.memsize) / 1073741824 )); w=$(( c / 2 )); m=$(( (g - 6) / 1 )); [ $m -lt $w ] && w=$m; [ $w -lt 1 ] && w=1
echo "chip: $(sysctl -n machdep.cpu.brand_string), $c cores, $g GB, macOS $(sw_vers -productVersion)"; pmset -g batt | head -1; df -h . | tail -1
if [ ! -x .venv/bin/python ]; then
 for v in 3.12 3.13 3.14 3.11; do for d in /opt/homebrew/bin /usr/local/bin "/Library/Frameworks/Python.framework/Versions/$v/bin" "$HOME/.local/bin"; do [ -x "$d/python$v" ] && { py="$d/python$v"; break 2; }; done; done
 [ -z "$py" ] && { echo "NO PYTHON 3.11 OR NEWER"; exit 3; }
 echo "python: $py"; "$py" -m venv .venv && .venv/bin/python -m pip install -q "pokerkit>=0.7" "numpy>=1.26" "numba>=0.60" "pandas>=2.0" "pyyaml>=6.0" "pytest>=8" || exit 4
fi
.venv/bin/python -c "import sys, numpy, numba, pokerkit; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'numba', numba.__version__)" || exit 5
GIT_TERMINAL_PROMPT=0 git push --dry-run origin HEAD:runs/mac > /dev/null 2>&1 && echo "results can be pushed" || echo "RESULTS CANNOT BE PUSHED: this Mac is not signed in to GitHub for git"
echo "workers: $w"
