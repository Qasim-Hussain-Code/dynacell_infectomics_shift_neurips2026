#!/usr/bin/env bash
# run the whole pipeline
# usage: bash run_all.sh [--smoke|--refine]
set -euo pipefail
cd "$(dirname "$0")"

# local environment comes first
if [[ -f .venv/Scripts/python.exe ]]; then py=.venv/Scripts/python.exe
elif [[ -x .venv/bin/python ]]; then py=.venv/bin/python
else py=python
fi
exec "$py" scripts/run.py "$@"
