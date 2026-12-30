# ts_transformer

The learned model: a prior that says controller-like instructions, an executor that flies them, and several aircraft
under separation; beside it the position-only baselines (PatchTST, iTransformer, MAIFormer).

- Design: [`docs/learning/ts_transformer/two_tier/design/outline.md`](../../docs/learning/ts_transformer/two_tier/design/outline.md)
  first, then `vocabulary.md`, `executor.md`, `prior.md`, `training.md`; `symbols.md` maps the paper's symbols to code names.
- Runners: `python learning/run_ts.py --list`; their manual is
  [`runners.md`](../../docs/learning/ts_transformer/reference/runners.md).
- Contracts, layout, defaults and traps: [`CLAUDE.md`](CLAUDE.md), the index of the reference documents.
- Tests: `python -m pytest learning/ts_transformer/tests -q --import-mode=importlib`.
