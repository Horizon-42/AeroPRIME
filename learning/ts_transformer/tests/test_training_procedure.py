"""The airport's procedure file of the Training view (`campaign.training_procedure`; the user, 2026-11-14): each
candidate's limits are the masks' own — the region the FAF and the LPV cone, the floor the W OCS, the DA where the
glidepath reaches the decision height, the entry height the glidepath at the FAF, MSL (+ E) — and the file is written
once: where there is none, left where it holds the same text, refused where it holds another."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from final_approach.fas_geometry import course_halfwidth_m, fas_course_geometry
from ts_transformer.campaign import training_procedure
from ts_transformer.experiments import training_procedure as runner
from vocabulary.airport import relative_to_runway
from vocabulary.masks.procedure import PROCEDURE_MASKS, Final
from ts_transformer.tests.support import MISSED_M, parallel_airport


def finals():
    geometry = parallel_airport()
    return tuple(Final(geometry, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M)
                 for k, c in enumerate(geometry.candidates))


def _axes(final, e, n):
    """The distance before the final's threshold along its course and the distance off it."""
    relative = relative_to_runway(e, n, 0.0, 0.0, final.geometry.candidates[final.index])
    return relative.before_threshold_m, np.abs(relative.right_of_course_m)


def test_the_procedure_limits_are_the_masks_own():
    """The region's outline is the FAF and the LPV cone; the floor is the W OCS (`Final.ocs_m`, which the C++ masks'
    floor equals: `test_prior_speaker`) at the outline's points and at its origin, level at the threshold's elevation
    up to the origin and rising after it; the DA where the glidepath reaches the decision height; the entry height the
    glidepath at the FAF — MSL (+ E)."""
    finals_ = finals()
    block = training_procedure.procedure_block(finals_)
    assert [item["ident"] for item in block] == [c.ident for c in finals_[0].geometry.candidates]
    for final, item in zip(finals_, block):
        elevation = final.geometry.elevation_m
        region = item["region"]
        assert (region["eM"][0], region["nM"][0]) == (region["eM"][-1], region["nM"][-1])          # closed
        before, off = _axes(final, np.array(region["eM"]), np.array(region["nM"]))
        assert np.allclose(off, course_halfwidth_m(before, final.cone), atol=0.2)
        assert before.min() > -0.2 and before.max() < final.faf_m + 0.2
        floor = item["ocsFloor"]
        along = np.array(floor["beforeThresholdM"])
        assert along[0] == 0.0 and along[-1] == round(final.faf_m, 1) and (np.diff(along) > 0).all()
        assert floor["originBeforeThresholdM"] == round(final.ocs_origin_m, 1) and round(final.ocs_origin_m, 1) in along
        assert floor["angleDeg"] == round(np.degrees(final.ocs_angle_rad), 4)
        assert np.allclose(floor["heightMslM"], final.ocs_m(along) + elevation, atol=0.06)
        flat = along <= final.ocs_origin_m
        assert np.allclose(np.array(floor["heightMslM"])[flat], final.threshold_m + elevation, atol=0.06)
        assert (np.diff(np.array(floor["heightMslM"])[~flat]) > 0).all()
        e, n = _axes(final, np.array(floor["eM"]), np.array(floor["nM"]))
        assert np.allclose(e, along, atol=0.2) and np.allclose(n, 0.0, atol=0.2)
        da = item["decision"]
        assert abs(final.glidepath_m(np.array(da["beforeThresholdM"])) + elevation - da["heightMslM"]) < 0.2
        assert da["heightMslM"] == round(final.decision_m + elevation, 1)
        assert item["entry"]["heightMslM"] == round(final.entry_m + elevation, 1)
        e, n = _axes(final, np.array(item["entry"]["eM"]), np.array(item["entry"]["nM"]))
        assert abs(e[0] - final.faf_m) < 0.2 and abs(n[0]) < 0.2
        assert "glidepathLowerEdge" not in item and "glidepathBelowM" not in item


def test_the_file_names_its_airport_its_masks_and_its_candidates_in_order():
    finals_ = finals()
    payload = json.loads(training_procedure.procedure_text(finals_))
    assert payload == {"schema": training_procedure.PROCEDURE_SCHEMA, "airport": "KXXX", "masks": PROCEDURE_MASKS,
                       "candidates": ["09", "09L"], "procedure": training_procedure.procedure_block(finals_)}
    with pytest.raises(ValueError, match="every candidate's"):
        training_procedure.procedure_text(finals_[1:])
    with pytest.raises(ValueError, match="every candidate's"):
        training_procedure.procedure_text(finals_[::-1])


def test_the_file_is_written_once_and_never_overwritten(tmp_path):
    text = training_procedure.procedure_text(finals())
    training = tmp_path / "KXXX" / "training"
    path = training_procedure.write_procedure(training, text)                    # none: written
    assert path == training / training_procedure.PROCEDURE_FILE and path.read_text() == text
    stamp = path.stat().st_mtime_ns
    training_procedure.require_procedure(training, text)
    assert training_procedure.write_procedure(training, text) == path           # the same: left as it is
    assert path.stat().st_mtime_ns == stamp
    path.write_text(text.replace("09L", "27R"))                                  # another: refused, kept
    with pytest.raises(ValueError, match="never overwritten"):
        training_procedure.require_procedure(training, text)
    with pytest.raises(ValueError, match="never overwritten"):
        training_procedure.write_procedure(training, text)
    assert path.read_text() == text.replace("09L", "27R")
    assert sorted(p.name for p in training.iterdir()) == [training_procedure.PROCEDURE_FILE]   # no temporary left


def test_the_runner_writes_the_file_of_every_published_airport_or_none(tmp_path, monkeypatch, capsys):
    """The runner (`experiments.training_procedure`) writes each airport's file beside its published sets, as the
    exports compute it; an airport with another file, or with no published set, refuses the run before any is written."""
    geometry = finals()[0].geometry
    other = replace(parallel_airport(), code="KYYY")
    monkeypatch.setattr(runner, "load_candidates", lambda instructions: {"KXXX": geometry, "KYYY": other})
    monkeypatch.setattr(runner, "airport_finals", lambda g, root: root == tmp_path and tuple(
        Final(g, k, 9_000.0, fas_course_geometry(c.length_m), (), MISSED_M) for k, c in enumerate(g.candidates)))
    root = tmp_path / "airports"
    argv = ["--instructions", str(tmp_path / "artefact"), "--root", str(root), "--procedure-root", str(tmp_path)]
    (root / "KXXX" / "training").mkdir(parents=True)
    with pytest.raises(SystemExit):                                     # KYYY has no published set
        runner.main(argv)
    assert not list(root.rglob("*.json"))
    (root / "KYYY" / "training").mkdir(parents=True)
    other_text = training_procedure.procedure_text(runner.airport_finals(other, tmp_path))
    (root / "KYYY" / "training" / training_procedure.PROCEDURE_FILE).write_text(other_text.replace("09L", "27R"))
    with pytest.raises(ValueError, match="never overwritten"):          # KYYY holds another file
        runner.main(argv)
    assert not (root / "KXXX" / "training" / training_procedure.PROCEDURE_FILE).exists()
    (root / "KYYY" / "training" / training_procedure.PROCEDURE_FILE).write_text(other_text)
    assert runner.main(argv) == 0
    assert (root / "KXXX" / "training" / training_procedure.PROCEDURE_FILE).read_text() == \
        training_procedure.procedure_text(finals())
    assert runner.main(argv) == 0                                       # the same: left as it is
    with pytest.raises(SystemExit):
        runner.main([*argv, "--airports", "KZZZ"])
