"""The mask contracts (`vocabulary.masks.contracts`, the user 2026-11-21): each contract's rules as written, the one
registry, and the names and records before v9 (they speak the angle column) refused by name."""
from __future__ import annotations

import argparse

import pytest

from ts_transformer.tests.support import TEST_CONTRACTS

from vocabulary.masks import contracts
from vocabulary.masks.contracts import (CONTRACTS, DEFAULT_CONTRACT, RETIRED, MaskContract, Rule, contract,
                                        held_by_checkpoint, readout_contract, settings_record, spoken_contract)

#: Each contract's rules by number. A contract never changes (module docstring): a change here is a new contract.
WRITTEN = {
    "approach-v9": (1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16, 101, 102, 106),
    "approach-v10": (1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16, 101, 102, 106, 107),
    "approach-v10-no-separation": (1, 2, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16, 101, 106, 107),
}


def test_each_contract_holds_the_rules_written_for_it():
    """The registry holds every contract once, by its name, with the rules written for it; v9 is v8's rules without
    rule 12 (the angle column's; notes/two_tier4_offset_stage_b_handover.zh.md §2.4) and with the terrain floor, rules 15
    and 16 (the user 2026-12-06); v10 is v9 with rule 107, the speed target within the floor and the ceiling (the user
    2026-12-07), the default for a new campaign."""
    tests = {c.name for c in TEST_CONTRACTS}                  # registered for the tests only (`support`)
    assert {name: tuple(int(r) for r in c.rules) for name, c in CONTRACTS.items() if name not in tests} == WRITTEN
    assert all(contract(name).name == name for name in CONTRACTS)
    assert DEFAULT_CONTRACT.name == "approach-v10"
    with pytest.raises(ValueError, match="no mask contract 'final'"):
        contract("final")


@pytest.mark.parametrize("name", RETIRED)
def test_a_name_before_v9_is_refused_by_name(name):
    """The contracts v6–v8 and the procedure masks before the contracts speak the angle column: a record that names one
    is refused by name, never read as another contract."""
    with pytest.raises(ValueError, match="speaks the angle column, deleted in approach-v9"):
        contract(name)
    assert name not in CONTRACTS


def test_a_contract_holds_one_separation_mask_under_one_judge():
    """Rules 102 and 104 are one separation mask under two judges (`MaskContract.separation`): never both."""
    assert contract("approach-v9").separation == Rule.SEPARATION
    assert MaskContract("x", contracts.rules_of(Rule.SEPARATION_AS_JUDGED)).separation == Rule.SEPARATION_AS_JUDGED
    assert MaskContract("x", contracts.rules_of(Rule.OCS_FLOOR)).separation is None
    with pytest.raises(ValueError, match="102 and 104"):
        MaskContract("x", contracts.rules_of(Rule.SEPARATION, Rule.SEPARATION_AS_JUDGED))


def test_a_contract_is_its_rules_each_once_in_order_rules_5_and_6_together():
    """`MaskContract`: a name, its rules each once in the numbers' order (`rules_of` orders them), rules 5 and 6 one
    with the other, rule 16 only with 15; ``procedure`` the rules of the procedure masks."""
    assert contracts.rules_of(Rule.SEPARATION, contracts.Group.FINAL) == (Rule.OCS_FLOOR, Rule.NO_CLIMB_BEFORE_JOIN,
                                                                         Rule.SEPARATION)
    for wrong in ((Rule.DA_FLOOR, Rule.OCS_FLOOR), (Rule.OCS_FLOOR, Rule.OCS_FLOOR), (Rule.LEGS,),
                  (Rule.TERRAIN_TABLE,)):
        with pytest.raises(ValueError):
            MaskContract("x", wrong)
    with pytest.raises(ValueError):
        MaskContract("", ())
    for wrong in ((Rule.SPEED_FLOOR, Rule.SPEED_TARGET), (Rule.SPEED_CEILING, Rule.SPEED_TARGET)):
        with pytest.raises(ValueError, match="rule 107 keeps the target within rules 101 and 106"):
            MaskContract("x", wrong)
    v9 = contract("approach-v9")
    assert v9.procedure == frozenset(r for r in v9.rules if r < 100)


def test_the_records_before_the_contracts_are_refused_by_name():
    """A campaign's settings with the mask groups, a checkpoint or a readout before the contracts and a Training set's
    model of the groups speak the angle column: each is refused by name; a record of a contract reads as it is."""
    groups = {"procedure": "final", "general": True, "go_around": False, "separation": False}
    assert settings_record({"seed": 1, "mask_contract": "approach-v9"}) == {"seed": 1, "mask_contract": "approach-v9"}
    with pytest.raises(ValueError, match="before the mask contracts"):
        settings_record({"seed": 1, "masks": groups})
    v9 = contract("approach-v9")
    assert held_by_checkpoint({"mask_contract": "approach-v9"}, v9)
    assert not held_by_checkpoint({"mask_contract": "approach-v8"}, v9)
    for before in ({"procedure_masks": "procedure-masks-v6"}, {}):
        with pytest.raises(ValueError, match="before the mask contracts"):
            held_by_checkpoint(before, v9)
        with pytest.raises(ValueError, match="before the mask contracts"):
            readout_contract(before)
    assert readout_contract({"mask_contract": "approach-v9"}) == v9
    with pytest.raises(ValueError, match="speaks the angle column"):
        readout_contract({"mask_contract": "approach-v8"})
    assert spoken_contract({"procedureMasks": "approach-v9"}) == v9
    with pytest.raises(ValueError, match="before the mask contracts"):
        spoken_contract({"procedureMasks": "procedure-masks-v6", "masks": groups})
    with pytest.raises(ValueError, match="speaks the angle column"):
        spoken_contract({"procedureMasks": "approach-v7"})


def test_the_command_line_names_a_contract():
    """``--masks``: a contract's name; left out, the base given (`DEFAULT_CONTRACT` unless a reader gives its
    campaign's); a name no contract has is refused by the parser."""
    parser = argparse.ArgumentParser()
    contracts.add_contract_argument(parser, reader=False)
    assert contracts.contract_given(parser.parse_args([])) == DEFAULT_CONTRACT
    assert contracts.contract_given(parser.parse_args(["--masks", "approach-v9"])).name == "approach-v9"
    for wrong in ("final", "approach-v8"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--masks", wrong])


def test_the_forced_go_around_draws_each_aircraft_by_seed_round_and_flight():
    """`ForcedGoAround` (the user 2026-11-21: share 0.2, another draw each round): a flight's draw is a function of the
    seed, the round and its key; over many flights the share drawn is p; a record reads back; a seed below 0 or a share
    outside (0, 1] is refused."""
    from vocabulary.masks.forced import ForcedGoAround

    forced = ForcedGoAround(seed=7, share=0.2)
    keys = [f"flight_{i}" for i in range(4000)]
    drawn = [forced.drawn(3, k) for k in keys]
    assert drawn == [ForcedGoAround(7, 0.2).drawn(3, k) for k in keys]
    assert abs(sum(drawn) / len(keys) - 0.2) < 0.02
    assert drawn != [forced.drawn(4, k) for k in keys] and drawn != [ForcedGoAround(8, 0.2).drawn(3, k) for k in keys]
    assert all(ForcedGoAround(7, 1.0).drawn(3, k) for k in keys[:50])
    assert ForcedGoAround.of(forced.record()) == forced and ForcedGoAround.of(None) is None
    for wrong in (dict(seed=-1, share=0.2), dict(seed=1, share=0.0), dict(seed=1, share=1.5)):
        with pytest.raises(ValueError):
            ForcedGoAround(**wrong)
    with pytest.raises(ValueError, match="keys"):
        ForcedGoAround.of({"seed": 1})


def test_the_mixed_forced_go_around_forces_the_last_runs_of_a_group_and_has_its_own_rule():
    """Rule 105 (the user 2026-11-25: half of the 8 runs forced, the forced word weighed 0.5): `ForcedGoAround` with
    ``runs`` and ``weight`` forces the last ``runs`` of a group's draws, fewer than the group; the two go together;
    rules 103 and 105 never in one contract."""
    from vocabulary.masks.contracts import rules_of
    from vocabulary.masks.forced import ForcedGoAround

    mixed = ForcedGoAround(seed=7, share=0.2, runs=4, weight=0.5)
    assert mixed.mixed and mixed.forced_runs(8) == {4, 5, 6, 7}
    assert ForcedGoAround(7, 0.2).forced_runs(8) == set(range(8)) and not ForcedGoAround(7, 0.2).mixed
    assert ForcedGoAround.of(mixed.record()) == mixed
    assert [mixed.drawn(3, f"k{i}") for i in range(50)] == [ForcedGoAround(7, 0.2).drawn(3, f"k{i}") for i in range(50)]
    with pytest.raises(ValueError, match="not forced"):
        mixed.forced_runs(4)
    for wrong in (dict(runs=4), dict(weight=0.5), dict(runs=0, weight=0.5), dict(runs=4, weight=0.0),
                  dict(runs=4, weight=1.5)):
        with pytest.raises(ValueError):
            ForcedGoAround(7, 0.2, **wrong)
    assert MaskContract("x", rules_of(Rule.FORCED_GO_AROUND_MIXED)).forced == Rule.FORCED_GO_AROUND_MIXED
    assert MaskContract("x", rules_of(Rule.FORCED_GO_AROUND)).forced == Rule.FORCED_GO_AROUND
    assert contract("approach-v9").forced is None
    with pytest.raises(ValueError, match="103 and 105"):
        MaskContract("x", rules_of(Rule.FORCED_GO_AROUND, Rule.FORCED_GO_AROUND_MIXED))


def test_the_heading_horizon_of_rules_4_5_8_and_9_is_two_intervals():
    """`ProcedureRules.of` (step targets): after a heading word the next is said one Δ later at the earliest and its
    track reached one Δ after that, so T of rules 4, 5, 8 and 9 is 2Δ."""
    from vocabulary.masks.procedure import ProcedureRules

    for interval in (2.0, 4.0, 8.0):
        assert ProcedureRules.of(contract("approach-v9"), interval).heading_horizon_s == 2.0 * interval
