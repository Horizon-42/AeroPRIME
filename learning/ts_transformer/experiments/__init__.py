"""The re-runnable experiment runners — one module each, one entry point.

    python learning/run_ts.py <name> [args]            # from the repository root
    ./py -m ts_transformer.experiments <name> [args]   # with the lanes (`import_roots.py`) on the path

`<name>` is the module: `prior_train`, `campaign_train`, `campaign_ceiling`, … (`python
learning/run_ts.py --list` prints them with their first docstring line). The runners' tests are in `tests/`.
A runner is a CONSUMER of the package — it may import anything in it, and nothing in the package imports a runner
(`tests/test_architecture.py`).
"""
