# evaluation — the reports

The batch CLI (`cli`, `__main__`) and the HTML report (`visualize`); the record writer is `judge.record_writer`
(architecture review 2.1). The judging
core they run, its contracts and gotchas (EV IDs) are `simulation/judge/` — read `simulation/judge/CLAUDE.md`.

- `windows/`: traffic windows flown by any method, judged by ONE judge (the user, 2026-11-16). Every producer writes
  the window tracks (`windows/tracks.py`, `window-tracks-v1`: each commanded aircraft under its key in the window, flown
  or not, positions + executor states + load factors on the 2 s rows from its start); `./py -m evaluation.windows.judged
  --tracks <dir>` judges them into `<dir>/judged` (landing as the single reads judge a flight; separation by stage D's
  `Answering`; an aircraft not flown `no_solution`, silent on its record). Producers: a position-only baseline
  (`./py -m evaluation.windows`, a list of the val days, a test list only with `--test`, ledger reader
  `baseline_windows_<list>`) and the optimizer's read
  (`./py -m evaluation.windows.optimizer --read <read dir>`, no solve, no claim); the two-tier model's
  (`./py -m evaluation.windows.two_tier`, `campaign_test`'s arguments: a stage D round read on any fixed list by
  `ts_transformer.campaign.multi_list_read`, ledger reader `two_tier_windows_<list>…`; each aircraft's own verdict, words,
  runway and go-around rows in its `extra`; `windows.judged` refuses these tracks by name, the model judged them as it
  flew).
