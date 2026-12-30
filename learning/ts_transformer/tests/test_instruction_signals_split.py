"""The signals runner deals its flights by landing day (`scenes.day_split`) and never builds a test day."""

import json

import pytest

from ts_transformer.tests.support import fixture_days


def _arrivals(tmp_path, airport: str, landings: dict[str, str]):
    path = tmp_path / f"{airport}.json"
    path.write_text(json.dumps({"records": [{"flight_key": k, "landing_time_utc": t} for k, t in landings.items()]}),
                    encoding="utf-8")
    return path


def test_the_signals_runner_deals_flights_by_landing_day_and_never_builds_a_test_day(tmp_path):
    from ts_transformer.experiments.instruction_signals import build_jobs, keys_by_day
    from ts_transformer.tests.support import landing_on

    days = fixture_days()
    manifests = {"KAAA": _arrivals(tmp_path, "KAAA", {"a1": landing_on("train"), "a2": landing_on("test"),
                                                      "a3": landing_on("select"), "late": "2026-06-30T12:00:00Z"}),
                 "KBBB": _arrivals(tmp_path, "KBBB", {"b1": landing_on("val"), "b2": landing_on("test")})}
    # the provenance lists airports in its own (sorted) order and only the eligible flights
    provenance = {"manifests": [{"airport": "KBBB", "source_records": [{"flight_key": "b1"}, {"flight_key": "b2"}]},
                                {"airport": "KAAA", "source_records": [{"flight_key": k} for k in ("a1", "a2", "a3")]}]}
    keys = keys_by_day(provenance, manifests, days)
    assert keys == {"test": ["KBBB:b2", "KAAA:a2"], "val": ["KBBB:b1"], "select": ["KAAA:a3"], "train": ["KAAA:a1"]}
    jobs = build_jobs(keys, manifests, limit=0)
    built = [key for _, _, _, chunk in jobs for key in chunk]
    assert sorted(built) == ["KAAA:a1", "KAAA:a3", "KBBB:b1"] and {split for split, *_ in jobs} == {"train", "select", "val"}
    assert all(key.startswith(f"{airport}:") and manifest == str(manifests[airport]) for _, airport, manifest, chunk in jobs
               for key in chunk)
    # D55: a limit is a seeded random sample of each airport and split, the same at every run; 0 takes all
    many = {"train": [f"KAAA:AAL{i:03d}" for i in range(40)] + [f"KAAA:UAL{i:03d}" for i in range(40)],
            "select": [], "val": []}
    drawn = [key for _, _, _, chunk in build_jobs(many, {"KAAA": manifests["KAAA"]}, limit=10) for key in chunk]
    assert len(drawn) == 10 and drawn == sorted(drawn)
    assert drawn == [key for _, _, _, chunk in build_jobs(many, {"KAAA": manifests["KAAA"]}, limit=10) for key in chunk]
    assert any(key.startswith("KAAA:UAL") for key in drawn) and any(key.startswith("KAAA:AAL") for key in drawn)
    assert len([k for _, _, _, c in build_jobs(many, {"KAAA": manifests["KAAA"]}, limit=0) for k in c]) == 80
    # an eligible flight landing on a day the deal never saw is refused, never guessed into a split
    provenance["manifests"][1]["source_records"].append({"flight_key": "late"})
    with pytest.raises(KeyError, match="2026-06-30 is not in this day split"):
        keys_by_day(provenance, manifests, days)
    # --open-test builds the test split alone; nothing else reaches a worker
    assert {split for split, *_ in build_jobs(keys, manifests, limit=0, splits=("test",))} == {"test"}
    assert sorted(k for _, _, _, c in build_jobs(keys, manifests, limit=0, splits=("test",)) for k in c) == \
        ["KAAA:a2", "KBBB:b2"]


def test_a_held_out_airport_s_every_eligible_arrival_is_test_and_its_harvest_has_its_deal_s_days(tmp_path):
    """`--held-out` (D296): every eligible arrival of the airport is a test key; a harvest with a day the deal never saw,
    or without one of its days, is refused by name before anything is built."""
    from scenes.held_out_split import deal_held_out
    from ts_transformer.experiments.instruction_signals import held_out_keys

    deal = deal_held_out("KHLD", ["2026-07-30", "2026-07-31", "2026-08-01"], 1337, 3)
    provenance = {"manifests": [{"airport": "KHLD", "source_records": [{"flight_key": "h1"}, {"flight_key": "h2"}]}]}
    assert held_out_keys(provenance, set(deal.listed), deal) == {"test": ["KHLD:h1", "KHLD:h2"]}
    with pytest.raises(ValueError, match=r"\['2026-08-02'\] new, \[\] gone"):
        held_out_keys(provenance, set(deal.listed) | {"2026-08-02"}, deal)
    with pytest.raises(ValueError, match=r"\[\] new, \['2026-07-31'\] gone"):
        held_out_keys(provenance, set(deal.listed) - {"2026-07-31"}, deal)


def test_a_test_artefact_is_opened_only_from_a_development_artefact_of_today_s_harvest_and_candidates(tmp_path):
    """`--open-test` (C32): refused beside another parent, from a test artefact, from another harvest (an airport's
    eligible set), under another build configuration or with other candidates; a held-out airport's (`--held-out`, its
    own harvest and candidates) only beside another parent, from a test artefact or under another configuration."""
    from ts_transformer.experiments.instruction_signals import label_differences, test_opening_refused
    from labeller.artefact import CANDIDATES_SCHEMA, TEST_OPENING

    def airport(ident, label="faa_cifp_runway_record"):
        return {"candidates": [{"ident": ident, "evaluation": {"runway_source": label, "runway_width_m": 45.72}}]}

    config, geometry = {"dt_s": 2.0, "seq_len": 60}, {"KAAA": airport("09")}
    provenance = {"manifests": [{"airport": "KAAA", "eligibility": {"eligible_set_sha256": "set-a"}}]}
    source = tmp_path / "pool" / "v24"
    source.mkdir(parents=True)

    def write(record=None, candidates=None):
        record = {"config": config, "sources": [{"airport": "KAAA", "eligible_set_sha256": "set-a"}], **(record or {})}
        (source / "signals.json").write_text(json.dumps(record))
        (source / "candidates.json").write_text(json.dumps(candidates or {"schema": CANDIDATES_SCHEMA, "airports": geometry}))

    def refused(out=source.parent / "v24_test", held_out=False):
        return test_opening_refused(source, out, config, geometry, provenance, held_out)

    write()
    assert refused() is None
    assert "beside its source" in refused(tmp_path / "elsewhere" / "v24_test")
    write({TEST_OPENING: {"source": "v23"}})
    assert "a test artefact" in refused()
    assert "a test artefact" in refused(held_out=True)
    write({"sources": [{"airport": "KAAA", "eligible_set_sha256": "set-b"}]})
    assert "another harvest" in refused()
    assert refused(held_out=True) is None                                  # its own harvest
    assert "beside its source" in refused(tmp_path / "elsewhere" / "v24_kaus", held_out=True)
    write({"config": {**config, "dt_s": 1.0}})
    assert "built under" in refused()
    assert "built under" in refused(held_out=True)
    write(candidates={"schema": CANDIDATES_SCHEMA, "airports": {"KAAA": airport("27")}})
    assert "candidates" in refused()
    assert refused(held_out=True) is None                                  # its own candidates
    # the label of the width's source alone may differ (TD29's rename; the user, 2026-11-07): kept, and recorded
    write()
    assert label_differences(source, geometry) is None
    write(candidates={"schema": CANDIDATES_SCHEMA, "airports": {"KAAA": airport("09", "faa_nasr_apt_rwy")}})
    assert refused() is None
    assert label_differences(source, geometry) == {"field": "runway_source", "source": ["faa_nasr_apt_rwy"],
                                                   "today": ["faa_cifp_runway_record"], "candidates": ["KAAA 09"]}
    wider = airport("09", "faa_nasr_apt_rwy")
    wider["candidates"][0]["evaluation"]["runway_width_m"] = 60.0
    write(candidates={"schema": CANDIDATES_SCHEMA, "airports": {"KAAA": wider}})
    assert "candidates" in refused()                                       # any other field: refused
