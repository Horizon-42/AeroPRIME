"""The instruction vocabulary: the words, their grammar and masks, what each word allows, and the airport and procedure
geometry they are said in — the language the executor flies, the labeller writes and the prior speaks.

Part of the shared simulation environment (architecture step 2, 2026-11-11): it imports nothing outside `simulation/`.
The grammar and the procedure masks are computed in C++ (`cpp/`, the module `_masks_cpp`, built per checkout); the
caller's speed mask (`masks.speed`, which post-training applies) is Python. Design: docs/learning/ts_transformer/two_tier/
design/vocabulary.md.
"""
