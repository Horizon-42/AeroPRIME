"""The Python faces of the masks (`simulation/vocabulary/cpp/`, which decides every mask), by category:
`procedure` (the procedure masks, rules 1–9: the finals, the legs, the state), `separation` (the separation mask: the
rules shared with the evaluation's judge and the words' targets) and `speed` (the speed masks, a kind of separation
mask: the leader and the required distance). The grammar is the language itself (`vocabulary.grammar`); the masks of
a row are put together in `prior.speaker` through `_masks_cpp`'s composition. Re-exports nothing."""
