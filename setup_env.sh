#!/usr/bin/env bash
# Build the thesis Python environment and the C++ modules, so the scripts in scripts/ and the root scripts run.
#
#   ./setup_env.sh           conda when it is on PATH, else a venv
#   ./setup_env.sh --venv    a venv even when conda is there
#
# conda: the env AEROVIZ_CONDA_ENV (default aeroviz) with Python 3.12, created when missing, reused when present.
# venv:  .venv in the repository, made from pyenv's Python 3.12 (installed by pyenv when missing) or a python3.12
#        on PATH. scripts/lib/activate_env.sh finds it when no conda env qualifies.
# Then:  pip install -r requirements.txt, geokit (editable), the two C++ modules (executor, vocabulary),
#        npm install for the frontend (when npm is there), and an import check through the scripts' own activator.
# Running it again updates the same environment. Needs a C++17 compiler (Xcode command line tools, or g++).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY_VERSION=3.12

case "${1:-}" in
  "")     MODE=auto ;;
  --venv) MODE=venv ;;
  *)      echo "usage: ./setup_env.sh [--venv]" >&2; exit 2 ;;
esac

step() { echo; echo "== $*"; }

# ---- 1. the interpreter
if [ "$MODE" = auto ] && command -v conda >/dev/null 2>&1; then
  ENV_NAME="${AEROVIZ_CONDA_ENV:-aeroviz}"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    step "conda env $ENV_NAME exists: updating it"
  else
    step "creating conda env $ENV_NAME (Python $PY_VERSION)"
    conda create -y -n "$ENV_NAME" "python=$PY_VERSION"
  fi
  conda activate "$ENV_NAME"
else
  if [ ! -x .venv/bin/python ]; then
    if command -v pyenv >/dev/null 2>&1; then
      step "Python $PY_VERSION from pyenv"
      pyenv install -s "$PY_VERSION"
      BASE_PY="$(pyenv root)/versions/$(pyenv latest "$PY_VERSION")/bin/python"
    elif command -v "python$PY_VERSION" >/dev/null 2>&1; then
      BASE_PY="$(command -v "python$PY_VERSION")"
    else
      echo "error: no conda, no pyenv and no python$PY_VERSION on PATH." >&2
      echo "       Install one of them (pyenv: https://github.com/pyenv/pyenv#installation) and run this again." >&2
      exit 1
    fi
    step "creating .venv from $BASE_PY"
    "$BASE_PY" -m venv .venv
  else
    step ".venv exists: updating it"
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python - <<'EOF'
import sys
if sys.version_info < (3, 12):
    sys.exit(f"error: Python {sys.version.split()[0]} is too old: cifparse needs 3.12 or newer")
EOF
echo "python: $(command -v python) ($(python --version 2>&1))"

# ---- 2. the packages
step "pip packages (requirements.txt) and geokit"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e simulation/geokit

# ---- 3. the C++ modules (the build checks the generated constants header against the Python constants)
for project in simulation/executor/cpp simulation/vocabulary/cpp; do
  step "building $project"
  cmake -S "$project" -B "$project/build" -DPython_EXECUTABLE="$(command -v python)"
  cmake --build "$project/build" -j
done

# ---- 4. the frontend's packages
if command -v npm >/dev/null 2>&1; then
  step "npm install (apps/frontend)"
  (cd apps/frontend && npm install)
else
  echo "note: npm not found, the frontend was skipped (needed only by start_app.sh)" >&2
fi

# ---- 5. check: the scripts' own activator finds this environment, and the lanes import
step "checking"
# shellcheck disable=SC1091
source scripts/lib/activate_env.sh
aeroviz_activate_env
./py -c "import casadi, torch, pandas, cifparse, geokit
from executor import _executor_cpp
from vocabulary import _masks_cpp
print('ok: casadi', casadi.__version__, '| torch', torch.__version__, '| C++ modules built')"

if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "done. Activate it in a shell with: source .venv/bin/activate"
else
  echo "done. Activate it in a shell with: conda activate $CONDA_DEFAULT_ENV"
fi
