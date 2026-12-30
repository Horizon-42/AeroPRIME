"""The executor's glue to the data and the models; the executor itself is `simulation/executor/`, its
landing judge `simulation/judge/landing.py`.

- ``flights``     a labelled flight's inputs, rebuilt from the data plane and checked row for row
- ``replay``      a batch of labelled flights: who is flown, flying and judging them
- ``start``       the start of a speaker's closed loop and its step
- ``closed_loop`` the labeller's closed-loop reading
- ``conformance`` the executor's check by what it flies

Design: vocabulary.md §5.
"""
