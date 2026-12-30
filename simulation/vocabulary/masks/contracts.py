"""The mask contracts: which of the speaker's feasibility masks a loop applies, by name (the user, 2026-11-21: "mask的版本
就只是调用契约的名字 从契约映射到具体函数"; design vocabulary.md §4).

- **A rule** (`Rule`) is one mask, an atomic test that only removes words (or, in the altitude column, narrows the
  heights a target may be said at; rule 107, the speeds a speed target may be said at). The procedure masks' rules 1–16 keep the numbers of the design (7, 12 and 17 were
  deleted, their numbers are not given again); each is one C++ function or one condition of the shared standing
  (`procedure.cpp`), and `cpp/include/masks/procedure/procedure.hpp` `Rule` mirrors the numbers.
  More act in the loops: the speed floor and the speed ceiling (`masks.speed`, the speaking loop) and the separation
  mask (`masks.separation`, the window loop); and the forced go-around (`masks.forced`), only in a training round's
  runs.
  The grammar (`vocabulary.grammar`) and the go-around bound are the language's,
  always on, in no contract.
- **A contract** (`MaskContract`) is a name and the rules it applies, written out. A record (a campaign's settings, a
  checkpoint's identity, a readout) holds the name; the name reads back through `CONTRACTS`, and a name not there is
  refused. A contract never changes: a change of its rules, or of what one of them means, is a new contract, so a model
  is always read under the rules it was trained under (`tests/test_mask_contracts.py` holds each contract's rules).
  One exception: a contract no formal run has used yet takes a change under its name (v9 gained rules 15 and 16 on
  2026-12-06, the user, before any formal run; the smoke records written before are superseded).
- **A group** (`Group`) names rules that go together, to write a contract with; a contract holds the rules, not its
  groups, so a group changed later changes no contract.

The contracts before v9 (v6–v8) and the records before the contracts (a campaign's settings that held the mask groups
``masks``, checkpoints and readouts that held ``procedure-masks-v5`` or ``-v6``) speak the angle column, deleted in
v9 (notes/two_tier4_offset_stage_b_handover.zh.md §2.4): their names are refused by name (`RETIRED`). The files are not
changed.
"""

from __future__ import annotations

import argparse
import enum
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


class Rule(enum.IntEnum):
    """One mask (module docstring); the procedure rules' numbers are the design's (`masks.procedure` docstring)."""

    OCS_FLOOR = 1                    #: inside the final's region, no target under the W OCS
    DA_FLOOR = 2                     #: outside the region, no target under the DA
    NO_CLIMB_BEFORE_JOIN = 3         #: before the join, after a dip under the entry height, no target above it
    LPV_CONE = 4                     #: inside the region, a heading word's straight run stays in it
    LEGS = 5                         #: before the FAF, a heading word's straight run stays on the legs (with 6)
    LEGS_FLOOR = 6                   #: on the legs, no target under their floor (with 5)
    REAPPROACH = 8                   #: after a go-around, the final intercepted outside the gate at 30° at most
    INTERCEPT_ANGLE = 9              #: before the join, the final intercepted at 30° at most
    NO_GO_AROUND_PAST_DA = 10        #: no "go-around" inside the region past the DA point
    ENTRY_FLOOR_AFTER_GO_AROUND = 11 #: after a go-around until a join, the entry height in place of the DA
    MISSED_ALTITUDE = 13             #: in G, no target under the missed approach altitude M
    STRAIGHT_CLIMB = 14              #: in G under M, the heading "unchanged"
    #: outside the region, the terrain floor ahead: no turn towards terrain above the aircraft, no target under the
    #: terrain ahead of any heading it may say (`masks.terrain`; the user 2026-11-21)
    TERRAIN = 15
    #: rule 15's floor ahead read from the airport's look-ahead table (`masks.terrain`, rule 16; the user 2026-11-22);
    #: only with rule 15
    TERRAIN_TABLE = 16
    SPEED_FLOOR = 101                #: no speed word under the type's approach-speed window (the speaking loop)
    SEPARATION = 102                 #: the IFR separation mask, its go-around forced on the final (the window loop)
    #: a training round's drawn aircraft go around on their first approach once inside the final's region (past the
    #: FAF), before the DA point (`masks.forced`; the user 2026-11-21; only in a round's training runs, never a readout)
    FORCED_GO_AROUND = 103
    #: rule 102 reading the rules of the campaign's judge contract (`recorded_traffic.judge`: the departures' rules too)
    #: in place of `ifr-arrivals` (design docs/simulation/traffic_scene/judge_rules.md §6); never with 102
    SEPARATION_AS_JUDGED = 104
    #: rule 103 in some of a group's runs only (`ForcedGoAround.runs`, the last of the group's draws), the forced word
    #: recorded with the masks before the forcing and weighed `ForcedGoAround.weight` in the loss (`masks.forced`; the
    #: user 2026-11-25); never with 103
    FORCED_GO_AROUND_MIXED = 105
    #: on the final (inside the region of the runway in force, out of G), no speed word above the type's
    #: approach-speed window (`masks.speed`; the user 2026-12-01: the speed column has no "unspecified" from v9 on)
    SPEED_CEILING = 106
    #: the speed target (the class's speed and its position in the band) kept within the floor of rule 101 everywhere
    #: and, where rule 106 binds, its ceiling: the position is drawn in the part of the band between them, and a
    #: position held outside it is said again (`masks.speed`; the user 2026-12-07: rules 101 and 106 test the class's
    #: speed alone, so a position past the ceiling flew over it); only with 101 and 106
    SPEED_TARGET = 107


#: The procedure masks' rules (C++ `permitted`, `runway_allowed`); the others act in the loops.
PROCEDURE_RULES = frozenset(rule for rule in Rule if rule < 100)


class Group(enum.Enum):
    """Rules that go together, to write a contract with (module docstring)."""

    FINAL = (Rule.OCS_FLOOR, Rule.NO_CLIMB_BEFORE_JOIN)
    LEGS = (Rule.LEGS, Rule.LEGS_FLOOR)
    GENERAL = (Rule.DA_FLOOR, Rule.INTERCEPT_ANGLE, Rule.SPEED_FLOOR)
    GO_AROUND = (Rule.REAPPROACH, Rule.NO_GO_AROUND_PAST_DA, Rule.ENTRY_FLOOR_AFTER_GO_AROUND, Rule.MISSED_ALTITUDE,
                 Rule.STRAIGHT_CLIMB)
    SEPARATION = (Rule.SEPARATION,)


def rules_of(*parts: Group | Rule) -> tuple[Rule, ...]:
    """The rules of ``parts`` (groups and rules), each once, in the numbers' order."""
    out: set[Rule] = set()
    for part in parts:
        out.update(part.value if isinstance(part, Group) else (part,))
    return tuple(sorted(out))


@dataclass(frozen=True)
class MaskContract:
    """A contract (module docstring): its name, what a record holds, and its rules, each once, in the numbers' order."""

    name: str
    rules: tuple[Rule, ...]

    def __post_init__(self) -> None:
        if not self.name or tuple(sorted(set(self.rules))) != self.rules:
            raise ValueError(f"a mask contract has a name and its rules each once, in order: {self}")
        if (Rule.LEGS in self.rules) != (Rule.LEGS_FLOOR in self.rules):
            raise ValueError(f"{self.name}: rules 5 and 6 read the same legs, one with the other")
        if Rule.TERRAIN_TABLE in self.rules and Rule.TERRAIN not in self.rules:
            raise ValueError(f"{self.name}: rule 16 reads rule 15's floor from a table, only with rule 15")
        if {Rule.SEPARATION, Rule.SEPARATION_AS_JUDGED} <= set(self.rules):
            raise ValueError(f"{self.name}: rules 102 and 104 are one separation mask under two judges, never both")
        if Rule.SPEED_TARGET in self.rules and not {Rule.SPEED_FLOOR, Rule.SPEED_CEILING} <= set(self.rules):
            raise ValueError(f"{self.name}: rule 107 keeps the target within rules 101 and 106, only with both")
        if {Rule.FORCED_GO_AROUND, Rule.FORCED_GO_AROUND_MIXED} <= set(self.rules):
            raise ValueError(f"{self.name}: rules 103 and 105 are one forced go-around in two forms, never both")

    @property
    def forced(self) -> Rule | None:
        """The contract's forced go-around: rule 103, 105 or none."""
        return next((r for r in (Rule.FORCED_GO_AROUND, Rule.FORCED_GO_AROUND_MIXED) if r in self.rules), None)

    @property
    def separation(self) -> Rule | None:
        """The contract's separation mask: rule 102, 104 or none."""
        return next((r for r in (Rule.SEPARATION, Rule.SEPARATION_AS_JUDGED) if r in self.rules), None)

    def __contains__(self, rule: Rule) -> bool:
        return rule in self.rules

    @property
    def procedure(self) -> frozenset[Rule]:
        """The contract's procedure rules (`PROCEDURE_RULES`)."""
        return frozenset(self.rules) & PROCEDURE_RULES


#: v9 (notes/two_tier4_offset_stage_b_handover.zh.md §2.4, the user 2026-12-06): v8's rules without the angle column —
#: rule 12 deleted, the altitude rules bounding the exact target (`masks.procedure`), grammar rule 3 the reach — and the
#: terrain floor, rules 15 and 16, in stage B too (the labels' corrector and free generation; the user 2026-12-06). The
#: variants stage C and D use are named when those stages are built.
APPROACH_V9 = MaskContract("approach-v9", rules_of(Group.FINAL, Rule.LPV_CONE, Group.GENERAL, Group.GO_AROUND,
                                                   Group.SEPARATION, Rule.TERRAIN, Rule.TERRAIN_TABLE,
                                                   Rule.SPEED_CEILING))
#: v10 (the user 2026-12-07): v9 and rule 107, the speed target within the floor and the ceiling.
APPROACH_V10 = MaskContract("approach-v10", rules_of(*APPROACH_V9.rules, Rule.SPEED_TARGET))
#: Stage C's (the user 2026-12-08: stage C commands one aircraft and draws no separation mask, as v29's
#: `approach-v8-no-separation-terrain-table-ocs` did): v10 without rule 102. A loss of separation is still judged.
APPROACH_V10_NO_SEPARATION = MaskContract("approach-v10-no-separation",
                                          tuple(r for r in APPROACH_V10.rules if r is not Rule.SEPARATION))
#: Every contract by name: the one place a record's name reads back (module docstring). Add, never change.
CONTRACTS: dict[str, MaskContract] = {c.name: c for c in (APPROACH_V9, APPROACH_V10, APPROACH_V10_NO_SEPARATION)}
#: A new campaign's and a base's free generation's contract when none is named.
DEFAULT_CONTRACT = APPROACH_V10
#: The names before v9 (module docstring): the contracts and the procedure masks of the records before the contracts.
#: Each speaks the angle column; a record that names one is refused by name.
RETIRED = ("approach-v6", "approach-v6-no-separation", "approach-v6-no-go-around",
           "approach-v6-no-go-around-no-separation", "approach-v6-full-no-go-around-no-separation", "approach-v7",
           "approach-v7-no-separation", "approach-v7-forced-go-around", "approach-v7-forced-go-around-no-separation",
           "approach-v7-terrain", "approach-v7-no-separation-terrain", "approach-v7-terrain-table",
           "approach-v7-no-separation-terrain-table", "approach-v7-terrain-table-ocs",
           "approach-v7-no-separation-terrain-table-ocs", "approach-v7-terrain-table-ocs-as-judged",
           "approach-v7-no-separation-terrain-table-ocs-forced-mixed", "approach-v8",
           "approach-v8-no-separation-terrain-table-ocs", "approach-v8-no-separation-terrain-table-ocs-forced-mixed",
           "procedure-masks-v5", "procedure-masks-v6")


def contract(name: str) -> MaskContract:
    """The contract a record names, refused by name if there is none (a name before v9: `RETIRED`)."""
    if name in RETIRED:
        raise ValueError(f"the mask contract {name!r} speaks the angle column, deleted in approach-v9: a record under "
                         f"it is not read")
    if name not in CONTRACTS:
        raise ValueError(f"no mask contract {name!r}: the contracts are {sorted(CONTRACTS)}")
    return CONTRACTS[name]


def _before_contracts() -> ValueError:
    return ValueError("a record before the mask contracts (its mask groups ``masks``, or ``procedure_masks``) speaks "
                      "the angle column, deleted in approach-v9: it is not read")


def settings_record(settings: Mapping[str, Any]) -> dict[str, Any]:
    """A campaign's settings record, which names its mask contract (``mask_contract``); a record before the contracts
    (the groups ``masks``) is refused by name."""
    if "masks" in settings:
        raise _before_contracts()
    return dict(settings)


def held_by_checkpoint(identity: Mapping[str, Any], campaign: MaskContract) -> bool:
    """Whether a post-trained checkpoint's identity names its campaign's contract ``campaign`` (``mask_contract``); a
    checkpoint before the contracts is refused by name."""
    if "mask_contract" not in identity:
        raise _before_contracts()
    return identity["mask_contract"] == campaign.name


def readout_contract(readout: Mapping[str, Any]) -> MaskContract:
    """The contract a readout was read under (its ``mask_contract``, `contract`); a readout before the contracts is
    refused by name."""
    if "mask_contract" not in readout:
        raise _before_contracts()
    return contract(readout["mask_contract"])


def add_contract_argument(parser: argparse.ArgumentParser, *, reader: bool) -> None:
    """``--masks``: the contract of a new campaign or a base's free generation (`DEFAULT_CONTRACT` when left out), or
    (``reader``) the contract a reader of a campaign reads under in place of the campaign's own."""
    parser.add_argument("--masks", choices=sorted(CONTRACTS), default=None,
                        help="the mask contract (vocabulary.masks.contracts): " + (
                            "left out, the campaign's own" if reader else f"left out, {DEFAULT_CONTRACT.name}"))


def contract_given(args: argparse.Namespace, base: MaskContract = DEFAULT_CONTRACT) -> MaskContract:
    """The contract ``--masks`` names (`add_contract_argument`), else ``base``."""
    return base if args.masks is None else CONTRACTS[args.masks]


def spoken_contract(model: Mapping[str, Any]) -> MaskContract:
    """The contract a window Training set's models spoke under (its ``model`` block's ``procedureMasks``, `contract`);
    a set before the contracts (the groups ``masks``) is refused by name."""
    if "masks" in model:
        raise _before_contracts()
    return contract(model["procedureMasks"])
