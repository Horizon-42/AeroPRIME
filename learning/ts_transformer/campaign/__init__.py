"""The campaigns of the two tiers: the code that joins the layers below and that the runners share.

The instruction language (`simulation/vocabulary/`, the labeller `data_pipe/labeller/`), the executor (`autopilot/`) and the prior (`prior/`) do not import each
other; the post-training (`post/`) and the multi-aircraft control (`multi/`) do not import the executor. This package
joins them: one step of the closed loop (`speaking_loop`: the prior draws the instructions, the executor flies them),
the traffic-window loop of stage C (`window_loop`), one round of standard GRPO (`grpo_round`), the round of a
post-training campaign (`round_loop`) and the processes that draw its instructions (`speaker_workers`), and the
flights and attitude of the Training views (`training_flights`, `training_attitude`), which the backend's live executor
imports too. It sits below the runners (`experiments/`): nothing here imports a runner, and a runner keeps only its
command line.
"""
