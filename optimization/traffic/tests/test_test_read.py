"""The optimizer's read of a fixed window set (`traffic.test_read`, the batch's ``read`` mode): the recipe, the set's
checksum and list, a test read (``--test``) claimed before the run and spent only after its readout, a val read claimed
nowhere, and a resume that is the same read."""

import hashlib
import json
import sys

import pytest

import optimization.traffic_optimization as to
from optimization.traffic import test_read
from traffic_windows.record import FIXED_WINDOWS_SCHEMA

RECIPE = {"max_iterations": 3000, "max_duration_s": 2000.0, "rollout_dt_s": 0.5, "row_window_s": 60.0, "margin": 0.01,
          "max_rounds": 5, "joint": True}


def _set(tmp_path, name="real", split="test"):
    directory = tmp_path / "set"
    directory.mkdir(exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"schema": FIXED_WINDOWS_SCHEMA, "list": name, "split": split, "row_interval_s": 4.0,
                                "instructions": "/x/v24_test", "seed": 1, "windows": []}))
    (directory / test_read.SUMS).write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    return directory


def _recipe(tmp_path, **changes):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps({**RECIPE, **changes}))
    return path


def test_a_recipe_holds_exactly_its_fields_each_of_its_kind(tmp_path):
    assert test_read.read_recipe(_recipe(tmp_path)) == RECIPE
    for wrong in ({"extra": 1}, {"joint": 1}, {"margin": 0}, {"max_rounds": 5.0}, {"max_duration_s": True}):
        with pytest.raises(SystemExit):
            test_read.read_recipe(_recipe(tmp_path, **wrong))


def test_a_list_is_read_only_as_its_checksum_names_it_and_the_test_days_only_when_asked(tmp_path):
    directory = _set(tmp_path)
    assert test_read.checked_set(directory, "real", test=True)[1]["list"] == "real"
    with pytest.raises(SystemExit, match="only with --test"):
        test_read.checked_set(directory, "real", test=False)
    (directory / "real.json").write_text((directory / "real.json").read_text() + " ")
    with pytest.raises(SystemExit, match="SHA256SUMS"):
        test_read.checked_set(directory, "real", test=True)
    with pytest.raises(SystemExit, match="--test reads only a list of the test days"):
        test_read.checked_set(_set(tmp_path, split="select"), "real", test=True)


def test_the_read_is_claimed_flown_by_the_recipe_spent_after_its_readout_and_a_rerun_is_the_same_read(monkeypatch,
                                                                                                        tmp_path):
    directory, recipe, out = _set(tmp_path), _recipe(tmp_path), tmp_path / "out"
    claims, spent, runs = [], [], []
    monkeypatch.setattr(to, "git_state", lambda: {"head": "h", "dirty": False})
    monkeypatch.setattr(to, "this_checkout", lambda recorded: tmp_path / "v24_test")
    monkeypatch.setattr(to, "claim_test_read", lambda *a: claims.append(a) or tmp_path / "claim")
    monkeypatch.setattr(to, "spend_test_read", spent.append)

    def fixed(args, settings, config, header, items):
        runs.append((args, settings, config))
        run = out / "run"
        run.mkdir(exist_ok=True)
        if len(runs) > 1:                                     # the first run stops before its end
            (run / to.FIXED_READOUT_FILE).write_text("{}")
    monkeypatch.setattr(to, "_run_fixed", fixed)
    argv = ["traffic_optimization.py", "read", "--test", "--windows", str(directory), "--list", "real", "--recipe",
            str(recipe), "--out", str(out), "--jobs", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="not done"):
        to.main()
    assert spent == [] and (out / "config.json").exists()
    to.main()
    assert spent == [tmp_path / "claim"] and claims[0] == claims[1] and claims[0][2] == "optimizer_windows_real"
    assert claims[0][4] == {"windows": str(directory / "real.json"), "list": "real", "recipe": RECIPE}   # the runner's
    args, settings, config = runs[-1]
    assert (args.jobs, args.max_iterations, args.joint, settings.step_s, settings.max_rounds) == (3, 3000, True, 4.0, 5)
    assert config["traffic"]["selection"]["list"] == "real" and config["max_iterations"] == 3000
    monkeypatch.setattr(sys, "argv", argv[:-1] + ["2"])            # a resume with fewer processes is the same read
    to.main()
    monkeypatch.setattr(sys, "argv", argv[:8] + [str(_recipe(tmp_path, max_rounds=4))] + argv[9:])
    with pytest.raises(SystemExit, match="another read"):
        to.main()
    (tmp_path / "used").mkdir()
    monkeypatch.setattr(sys, "argv", argv[:10] + [str(tmp_path / "used"), "--jobs", "3"])
    with pytest.raises(SystemExit, match="new directory"):
        to.main()
    monkeypatch.setattr(to, "git_state", lambda: {"head": "h", "dirty": True})
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="uncommitted"):
        to.main()


def test_a_val_list_is_read_by_the_recipe_and_claimed_nowhere_and_test_reads_no_val_list(monkeypatch, tmp_path):
    """C32 (the user, 2026-11-16): a list of the val days is read without --test and claimed nowhere; --test on it is
    refused before anything is written."""
    directory, recipe, out = _set(tmp_path, split="val"), _recipe(tmp_path), tmp_path / "out"
    claims, spent = [], []
    monkeypatch.setattr(to, "git_state", lambda: {"head": "h", "dirty": False})
    monkeypatch.setattr(to, "this_checkout", lambda recorded: tmp_path / "v24")
    monkeypatch.setattr(to, "claim_test_read", lambda *a: claims.append(a))
    monkeypatch.setattr(to, "spend_test_read", spent.append)
    monkeypatch.setattr(to, "_run_fixed", lambda *a: ((out / "run").mkdir(), (out / "run" / to.FIXED_READOUT_FILE)
                                                       .write_text("{}")))
    argv = ["traffic_optimization.py", "read", "--windows", str(directory), "--list", "real", "--recipe", str(recipe),
            "--out", str(out), "--jobs", "3"]
    monkeypatch.setattr(sys, "argv", argv[:2] + ["--test"] + argv[2:])
    with pytest.raises(SystemExit, match="--test reads only"):
        to.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    to.main()
    assert claims == spent == [] and (out / "run" / to.FIXED_READOUT_FILE).exists()
