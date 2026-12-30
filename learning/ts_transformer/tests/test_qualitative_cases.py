"""The qualitative cases' picker (`experiments/qualitative_cases.py`, R101): the spread inside an airport and a flight's
operating day."""

from __future__ import annotations

from ts_transformer.experiments.qualitative_cases import Case, landing_day, spread


def _case(name: str, day: str, runway: str, *flights: str) -> Case:
    return Case("KXXX", 0, None, frozenset(flights or (name,)), day, runway, {"name": name})


def test_a_pick_takes_a_new_day_and_runway_first_then_a_new_day_then_any_in_rank_order():
    a, b, c, d = (_case("a", "d1", "05L"), _case("b", "d1", "23R"), _case("c", "d2", "05L"),
                  _case("d", "d3", "23R"))
    taken: set[str] = set()
    # a (d1, 05L), then d (new day and runway); c is a new day only, b neither
    assert [x.row["name"] for x in spread([a, b, c, d], 3, taken)] == ["a", "c", "d"]
    assert taken == {"a", "c", "d"}
    assert [x.row["name"] for x in spread([a, b, c, d], 4, set())] == ["a", "b", "c", "d"]


def test_a_flight_another_pick_holds_is_never_taken_again():
    shared = _case("w", "d1", "05L", "f1", "f2")
    other = _case("v", "d2", "23R", "f2")
    taken = {"f1"}
    assert spread([shared, other], 2, taken) == [other]
    assert taken == {"f1", "f2"}


def test_a_flight_s_day_is_its_landing_s_operating_day():
    # the day turns at 09Z (`scenes.day_split.operational_day`)
    assert landing_day("AAL1472_29_ad63a1_20260524T045344Z") == "2026-05-23"
    assert landing_day("AAL1472_29_ad63a1_20260524T095344Z") == "2026-05-24"


# ---- the kinds' rules, on a pool of rows alone
from types import SimpleNamespace  # noqa: E402

from ts_transformer.experiments import qualitative_cases as qc  # noqa: E402


def _row(name: str, window: int, outcome: str, *, answered=False, day="d1", runway="05L", **extra) -> dict:
    return {"datasetId": f"KXXX:{name}", "flightKey": name, "window": window, "outcome": outcome,
            "landed": outcome == qc.LANDED, "answered": answered, "inLoss": answered, "day": day,
            "observedRunway": runway, "givenRows": 0, "goArounds": 0, "routes": True, "arcAdeM": 100.0,
            "crossingViolations": [], "crossingSpeedMps": None, "crossingSpeedBoundsMps": None, "identity": {},
            "spanS": 600.0, "commanded": 2, "traffic": 0, "member": 0, **extra}


def _pool(code: str, rows: list[list[dict]], losses=None) -> SimpleNamespace:
    windows = [{"rounds": [{"round": 9, "losses": (losses or {}).get(w, [])}]} for w in range(len(rows))]
    return SimpleNamespace(airport=code, rows=rows, windows=[None] * len(rows), sample={"windows": windows},
                           not_rebuilt=[])


def test_an_aircraft_that_answered_for_a_loss_is_no_case_of_the_failure_or_generation_kinds():
    pool = _pool("KXXX", [[_row("a", 0, qc.GROUND_CONTACT, answered=True), _row("b", 0, qc.GROUND_CONTACT)],
                          [_row("c", 1, qc.TIMEOUT, answered=True), _row("d", 1, qc.TIMEOUT, givenRows=4),
                           _row("e", 1, qc.TIMEOUT)],
                          [_row("f", 2, qc.LANDING_FAILED, answered=True, crossingViolations=["speed"],
                                crossingSpeedMps=90.0, crossingSpeedBoundsMps=[60.0, 80.0]),
                           _row("g", 2, qc.LANDING_FAILED, crossingViolations=["speed"], crossingSpeedMps=50.0,
                                crossingSpeedBoundsMps=[60.0, 80.0])],
                          [_row("h", 3, qc.LANDED, answered=True, goArounds=1), _row("i", 3, qc.LANDED, goArounds=1)]])
    names = lambda cases: [c.row["flightKey"] for c in cases]  # noqa: E731
    assert names(qc.ground_contact(pool)) == ["b"]
    # an aircraft not taken over first; a taken-over one is named
    assert names(qc.timed_out(pool)) == ["e", "d"] and qc.timed_out(pool)[1].row["takenOver"]
    assert names(qc.overspeed(pool)) == []                    # g is below the gate, f answered
    assert names(qc.go_around_landed(pool)) == ["i"]
    assert names(qc.largest_arc_landed(pool)) == ["i"]


def test_a_detour_window_holds_no_aircraft_that_answered_for_a_loss():
    pool = _pool("KXXX", [[_row("a", 0, qc.LANDED), _row("b", 0, qc.LANDED, answered=True)],
                          [_row("c", 1, qc.LANDED, member=0), _row("d", 1, qc.LANDED, member=1)]])
    pool.recorded_route_conflicts = lambda w, m: ["KXXX:other"]
    assert [c.window for c in qc.detour(pool)] == [1, 1]


def test_a_kind_takes_its_airport_first_then_the_one_with_most_candidates_and_says_what_it_lacks():
    def pool(code, n):
        return _pool(code, [[_row(f"{code}{k}", k, qc.GROUND_CONTACT, day=f"d{k}")] for k in range(n)])
    pools = {"KAAA": pool("KAAA", 1), "KBBB": pool("KBBB", 2), "KCCC": pool("KCCC", 3)}
    kind = qc.Kind("k", "K", "ground contact", False, None, (("ground contact", 5, qc.ground_contact),), 5)
    picked, counts = qc.choose(kind, pools, set())
    assert [c.airport for _, c in picked] == ["KCCC"] * 3 + ["KBBB"] * 2
    assert counts["short"] == {}
    preferred = qc.Kind("k", "K", "ground contact", False, "KAAA", (("ground contact", 5, qc.ground_contact),), 5)
    picked, counts = qc.choose(preferred, pools, set())
    assert [c.airport for _, c in picked] == ["KAAA"] + ["KCCC"] * 3 + ["KBBB"]
    picked, counts = qc.choose(kind, {"KAAA": pool("KAAA", 1)}, set())
    assert counts["short"] == {"ground contact": {"asked": 5, "found": 1}}


def test_a_filler_group_takes_what_the_kind_still_lacks():
    rows = [[_row("a", 0, qc.GROUND_CONTACT)],
            *([_row(f"o{k}", k + 1, qc.LANDING_FAILED, day=f"d{k}", crossingViolations=["speed"],
                    crossingSpeedMps=90.0, crossingSpeedBoundsMps=[60.0, 80.0])] for k in range(4))]
    kind = qc.Kind("k", "K", "", False, None,
                   (("ground contact", 3, qc.ground_contact), ("overspeed", None, qc.overspeed)), 4)
    picked, counts = qc.choose(kind, {"KXXX": _pool("KXXX", rows)}, set())
    assert [label for label, _ in picked] == ["ground contact", "overspeed", "overspeed", "overspeed"]
    assert counts["short"] == {"ground contact": {"asked": 3, "found": 1}}


def test_each_commanded_aircraft_s_first_loss_on_the_records_is_on_the_window_s_clock(monkeypatch):
    # the census on the records (with a commanded or a recorded aircraft); an aircraft in no loss gets None
    window = SimpleNamespace(commanded_all=[SimpleNamespace(key=k) for k in ("KXXX:a", "KXXX:b", "KXXX:c")],
                             step0_s=100.0, step_s=lambda step: 100.0 + 2.0 * step)
    steps = [SimpleNamespace(step=10, losses=[SimpleNamespace(keys=("KXXX:a", "KXXX:traffic"))]),
             SimpleNamespace(step=12, losses=[SimpleNamespace(keys=("KXXX:a", "KXXX:b"))])]
    monkeypatch.setattr(qc, "on_records", lambda w: "records")
    pool = SimpleNamespace(windows=[window], _losses=lambda w, positions: steps if positions == "records" else [])
    assert qc.Pool.recorded_loss_times_s(pool, 0) == {"KXXX:a": 20.0, "KXXX:b": 24.0, "KXXX:c": None}
