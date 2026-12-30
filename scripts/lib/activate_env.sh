# Activate the thesis env (a conda env, else the repository's .venv). SOURCE this file, then call aeroviz_activate_env.
#
# It must be sourced (not executed): activation has to mutate the caller's shell so the
# env's activate.d hooks run — zz-libstdcxx.sh prepends $CONDA_PREFIX/lib to
# LD_LIBRARY_PATH, and invoking envs/<env>/bin/python directly bypasses it (see
# docs/environment.md E5: that bypass is how the torch/matplotlib CXXABI clash comes back).
#
# Resolution:
#   AEROVIZ_CONDA_ENV set  -> that env and ONLY that env. A typo fails loudly instead of
#                             silently falling back to a different env.
#   otherwise              -> first of (aeroviz, aviation) whose python can import casadi.
#                             The NAME alone is not enough: on this machine `aviation` is
#                             a DIFFERENT project's env (py3.11, no casadi) while on other
#                             machines it IS the thesis env — the casadi probe is what
#                             tells them apart. An already-active qualifying env is kept.
#                             No conda, or no conda env qualifies -> the repository's .venv
#                             (setup_env.sh makes it on a machine without conda).
#
# aeroviz_activate_env returns 0 with the env active, non-zero with a message on stderr.
# The CALLER decides whether failure is fatal (the test runner warns and continues, the
# fullstack launcher aborts).

_aeroviz_env_qualifies() {  # <path-to-env-python>
  [ -x "$1" ] && "$1" -c "import casadi" >/dev/null 2>&1
}

_AEROVIZ_VENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.venv"

aeroviz_activate_env() {
  local candidates name conda_base
  if [ -n "${AEROVIZ_CONDA_ENV:-}" ]; then
    candidates=("$AEROVIZ_CONDA_ENV")
  else
    candidates=(aeroviz aviation)
    # Already inside the repository's qualifying venv? Keep it.
    if [ "${VIRTUAL_ENV:-}" = "$_AEROVIZ_VENV" ] && _aeroviz_env_qualifies "$_AEROVIZ_VENV/bin/python"; then
      return 0
    fi
  fi

  conda_base="$(conda info --base 2>/dev/null)" || conda_base=""
  if [ -n "$conda_base" ]; then
    # Already inside a qualifying candidate env? Keep it (its activate.d hooks already ran).
    for name in "${candidates[@]}"; do
      if [ "${CONDA_DEFAULT_ENV:-}" = "$name" ] \
          && _aeroviz_env_qualifies "$conda_base/envs/$name/bin/python"; then
        return 0
      fi
    done

    if [ ! -f "$conda_base/etc/profile.d/conda.sh" ]; then
      echo "error: $conda_base/etc/profile.d/conda.sh not found — cannot activate a conda env" >&2
      return 1
    fi
    # shellcheck disable=SC1091
    source "$conda_base/etc/profile.d/conda.sh"

    for name in "${candidates[@]}"; do
      if _aeroviz_env_qualifies "$conda_base/envs/$name/bin/python"; then
        conda activate "$name"
        return 0
      fi
    done
  fi

  # No qualifying conda env (or no conda): the repository's venv, unless a conda env was pinned.
  if [ -z "${AEROVIZ_CONDA_ENV:-}" ] && _aeroviz_env_qualifies "$_AEROVIZ_VENV/bin/python"; then
    # shellcheck disable=SC1091
    source "$_AEROVIZ_VENV/bin/activate"
    return 0
  fi

  echo "error: no thesis env — conda envs tried: ${candidates[*]} (conda base: ${conda_base:-no conda});" >&2
  echo "       venv tried: $_AEROVIZ_VENV. An env qualifies when its python can 'import casadi'." >&2
  echo "       Build one with setup_env.sh, or pin a conda env with AEROVIZ_CONDA_ENV=<name>." >&2
  return 1
}
