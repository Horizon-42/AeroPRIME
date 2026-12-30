"""The post-training and the multi-aircraft work: the scene and its steps, the edge features, "established on the
final", Traffic Attention (the traffic module), the reward, the groups of runs and the loss.

It reads the instruction language (`simulation/vocabulary/` and `data_pipe/labeller/`, through the vocabulary's public interface), the separation rules
(`inference.separation`, `inference.runway_schedule`) and from the prior only the names of its public interface; it
never imports the executor (Tier-2, `autopilot/`): the window loop and the runners under `experiments/` join them
(`tests/test_architecture.py`).

The speed mask is the vocabulary's (`simulation/vocabulary/masks/speed.py`).

Design: post_training.md §8, §9; prior.md §7; vocabulary.md §6.
"""
