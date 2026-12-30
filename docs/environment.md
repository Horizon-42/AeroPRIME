# Environment

One Python 3.12 environment runs everything: the data pipeline, the optimizer, the learned model, the backend and the
tests.

## Build

`./setup_env.sh` makes or updates the environment: the conda env `aeroviz` when conda is on PATH, else a venv at `.venv`
from pyenv's or the system's Python 3.12 (`--venv` forces the venv). It installs `requirements.txt` and `geokit`
(editable), builds the two C++ modules (`simulation/executor/cpp`, `simulation/vocabulary/cpp`), runs `npm install` for
the viewer when npm is there, and checks the imports. It needs a C++17 compiler. GDAL (`osgeo`) is needed only for the
terrain step and is not in `requirements.txt`.

A worktree needs its own C++ builds and its own links to `data/` and `outputs/`.

## How the scripts find it

`scripts/lib/activate_env.sh` tries the candidates and keeps the first whose Python can `import casadi`, so an env of
the right name that belongs to another project is skipped. It activates the env and never runs its `python` directly.
`AEROVIZ_CONDA_ENV` names the only candidate; a wrong name fails. Without a qualifying conda env, `.venv` is used.

## Known limits

- **Python 3.12 is the floor**: `cifparse` 2.0.4 and newer use f-string syntax that 3.11 cannot compile.
- **`import torch` before matplotlib from conda-forge** can load the system's older `libstdc++` and break matplotlib
  (`CXXABI_1.3.15 not found`). Put `$CONDA_PREFIX/lib` first on `LD_LIBRARY_PATH` in an `activate.d` hook, and always
  activate the env. The pip matplotlib of `setup_env.sh` does not have the problem.
- **In a container** `/proc/meminfo` and `os.cpu_count` are the host's; the speaking workers read the cgroup limits.
- **macOS**: `start_app.sh` needs bash 4.1 or newer first on PATH, `perl`, `ps` and `lsof`.
- A killed formal run leaves a `running` manifest. If its directory holds only `config.json` and the manifest, move it
  aside and run the same command again.
- A formal run refuses a dirty tree. `data/`, `outputs/`, `notes/` and `.claude/worktrees/` are git-ignored, so they do
  not count.
