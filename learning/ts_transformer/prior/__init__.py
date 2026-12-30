"""The prior (Tier-1), P_Θ: the upper part of the two-tier model, a language model of the controller.

It reads the instruction language (`simulation/vocabulary/` and `data_pipe/labeller/`, through the vocabulary's public interface) and the artefact files;
it never imports the executor (Tier-2, `autopilot/`): only the runners join the two (`tests/test_architecture.py`).

Design: prior.md §1.
"""
