#!/usr/bin/env bash
# Run python with THIS checkout's packages on the path (user 2026-11-11, architecture step 1):
#
#   ./py -m trajectory_data_process.harvest --airport KRDU
#   ./py -m evaluation --input <dir>
#
# The packages live in the lane directories (simulation/, data_pipe/, learning/, apps/); `import_roots.py` is the one
# list of them, and this script asks it for the PYTHONPATH (its own entries after the lanes). Use the thesis env
# (`conda activate aeroviz`); this script picks no interpreter of its own.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHONPATH="$(python -c 'import sys; sys.path.insert(0, sys.argv[1]); import import_roots; print(import_roots.child_env()["PYTHONPATH"])' "$ROOT")"
export PYTHONPATH
exec python "$@"
