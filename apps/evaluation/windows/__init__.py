"""Traffic windows flown by any method and judged by one judge (the user, 2026-11-16: every producer writes the one
format, one judge judges it). The format: `tracks` (window tracks). The windows: `selection`; their commanded aircraft
as every method flies them: `flights`. The judge: `judge` (its core) and `judged` (``./py -m evaluation.windows.judged
--tracks <dir>``). The producers: a position-only baseline (`rollout`, `run`: ``./py -m evaluation.windows``) and the
trajectory optimizer's test read (`optimizer`: ``./py -m evaluation.windows.optimizer``)."""
