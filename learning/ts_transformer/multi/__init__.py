"""The multi-aircraft post-training (stage D): what is its own — the traffic windows of several commanded aircraft and
their census, the window's reward and the credit, and the joint module (Joint Control Attention) through which each
commanded aircraft reads the others. It imports the vocabulary and the labeller (`simulation/vocabulary/`, `data_pipe/labeller/`), the names of `post/` in the post-training's public
interface and the names of `prior/` in the prior's public interface; never `autopilot/` nor a runner
(`tests/test_architecture.py`).

Design: multi_control.md (D152, D265); post_training.md §9; prior.md §7.
"""
