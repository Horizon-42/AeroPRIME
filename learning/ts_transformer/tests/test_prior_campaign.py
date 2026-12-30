"""B5's campaign and its choices (prior §5, §12 B5): the rules of §5 on synthetic scores, a fold read only when it is
complete and its own, the plan of the 15 fold runs and the base, a whole campaign flown with a stand-in for the runners
(the choice made by `prior_select` itself), a resume after a kill, the refusal of other inputs, the behaviour check
before each step in place of a commit (D108), and the steps started early (each on the GPU only at its turn); the size
comparison (`prior_sizes`, O32): the folds of the configurations it is given, read as the choice reads them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ts_transformer.campaign.record_fields import MissingFields

from ts_transformer.campaign import prior_plan as campaign_module
from ts_transformer.campaign import prior_choice as select_module
from ts_transformer.experiments import prior_select
from ts_transformer.experiments import prior_sizes as sizes_module
from ts_transformer.campaign.prior_choice import choose_configuration

SEEDS = (1337, 2024)
AIRPORTS = ("KAAA", "KBBB", "KCCC", "KDDD", "KEEE")
#: The parameters of each configuration's stand-in.
PARAMETERS = {"A": 1_000_000, "B": 1_300_000, "C": 2_000_000, "D": 3_900_000, "E": 4_000_000}


def passing(instructions, executor):
    """The stand-in of the conformance checks (`conformance`): the code conforms."""


def same(instructions):
    """The stand-in of the behaviour check (`prior_behaviour`): the code behaves as at the start, its settings those of
    the code this process loaded."""
    return {"train_loss": ["0x1p+0"], "words": [[0]], "settings": campaign_module.settings()}


def scores(**given):
    return {arm: {"score": score, "parameters": PARAMETERS[arm[0]]} for arm, score in given.items()}


def test_the_fewest_parameters_within_twice_the_seed_scale_of_the_best():
    # seed scale 0.02: the best is E (1.50); within 1.54: C (1.53), E — C has the fewer parameters
    base = dict(C_full_s1337=1.53, C_full_s2024=1.55, E_full_s1337=1.50)
    choice = choose_configuration(scores(**base), SEEDS)
    assert choice["seed_scale"] == pytest.approx(0.02) and choice["within"] == ["C", "E"] and choice["chosen"] == "C"
    # a smaller seed scale leaves E alone
    choice = choose_configuration(scores(**{**base, "C_full_s2024": 1.535}), SEEDS)
    assert choice["within"] == ["E"] and choice["chosen"] == "E"
    # C the best: C, whatever the seed scale
    assert choose_configuration(scores(**{**base, "E_full_s1337": 1.60}), SEEDS)["chosen"] == "C"


def test_the_choice_at_its_edges():
    """§5 at its edges, on scores a float holds exactly: a score at exactly twice the seed scale of the best is within;
    a seed scale of 0 leaves the best alone."""
    edge = dict(C_full_s1337=1.5, C_full_s2024=1.75, E_full_s1337=1.0)
    choice = choose_configuration(scores(**edge), SEEDS)                 # scale 0.25: C at exactly 1.0 + 0.5
    assert choice["seed_scale"] == 0.25 and choice["within"] == ["C", "E"] and choice["chosen"] == "C"
    choice = choose_configuration(scores(**{**edge, "C_full_s2024": 1.5}), SEEDS)      # scale 0
    assert choice["seed_scale"] == 0.0 and choice["within"] == ["E"] and choice["chosen"] == "E"


def write_fold(run: Path, airport: str, loss: float, configuration: str = "C", variant: str = "full",
               seed: int = SEEDS[0], *, held_out: str | None = None, rule: str = "landed", **changed) -> None:
    """A fold's files as `prior_train` writes them, of its arm (``changed``: values of its shape or training)."""
    values = {**select_module.configuration_values(configuration), **changed}
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({
        "run": {"airports": list(AIRPORTS), "held_out": held_out or airport}, "sample": None,
        "parameters": PARAMETERS[configuration],
        "model_config": {**{k: values[k] for k in select_module.SHAPE_FIELDS}, "variant": variant},
        "train_config": {**{k: values[k] for k in select_module.TRAIN_FIELDS}, "seed": seed},
        "identity": {"artefact": "fixture", "selection": {"rule": rule}}}))
    (run / "held_out.json").write_text(json.dumps({"airport": held_out or airport, "loss_per_step": loss}))


def test_a_fold_is_read_only_complete_and_as_the_fold_of_its_arm(tmp_path):
    for k, airport in enumerate(AIRPORTS):
        write_fold(tmp_path / "C_full_s1337" / airport, airport, 1.0 + k)
    assert select_module.arm_score(tmp_path, "C", "full", 1337, AIRPORTS)["score"] == pytest.approx(3.0)
    (tmp_path / "C_full_s1337" / "KEEE" / "held_out.json").unlink()
    with pytest.raises(ValueError, match="not complete"):
        select_module.arm_score(tmp_path, "C", "full", 1337, AIRPORTS)
    with pytest.raises(ValueError, match="a formal run in a smoke campaign"):
        select_module.arm_score(tmp_path, "C", "full", 1337, AIRPORTS[:4], smoke=True)
    write_fold(tmp_path / "E_full_s1337" / "KAAA", "KAAA", 1.0, "E", held_out="KBBB")
    with pytest.raises(ValueError, match="a fold of KBBB, not KAAA"):
        select_module.arm_score(tmp_path, "E", "full", 1337, ["KAAA"])
    # a fold of another arm: another variant, seed, shape or training value, or the selection `all`
    for name, kwargs in {"variant": {"variant": "constants"}, "seed": {"seed": 2024}, "shape": {"d_model": 128},
                         "rope base": {"rope_base": 500.0}, "weight decay": {"weight_decay": 0.05},
                         "patience": {"patience": 5}, "epochs": {"max_epochs": 40}, "warm-up": {"warmup_steps": 100},
                         "clip": {"clip_norm": 0.5}, "batch": {"tokens_per_batch": 8_192},
                         "selection": {"rule": "all"}}.items():
        run = tmp_path / name / "E_full_s1337" / "KAAA"
        write_fold(run, "KAAA", 1.0, "E", **kwargs)
        with pytest.raises(ValueError, match="not a fold of E_full_s1337"):
            select_module.arm_score(tmp_path / name, "E", "full", 1337, ["KAAA"])
    # a fold recorded before the schedule existed is refused by name until the field is added (`add_record_fields`,
    # its value before: constant); a cosine fold is another arm
    from ts_transformer.experiments import add_record_fields

    write_fold(tmp_path / "old" / "C_full_s1337" / "KAAA", "KAAA", 1.0)
    old = tmp_path / "old" / "C_full_s1337" / "KAAA" / "config.json"
    config = json.loads(old.read_text())
    del config["train_config"]["schedule"]
    old.write_text(json.dumps(config))
    with pytest.raises(MissingFields, match="the training values written before schedule existed"):
        select_module.arm_score(tmp_path / "old", "C", "full", 1337, ["KAAA"])
    assert add_record_fields.add_fields(old, ["schedule"]) == {"schedule": "constant"}
    assert select_module.arm_score(tmp_path / "old", "C", "full", 1337, ["KAAA"])["score"] == 1.0
    write_fold(tmp_path / "cosine" / "C_full_s1337" / "KAAA", "KAAA", 1.0, schedule="cosine")
    with pytest.raises(ValueError, match="not a fold of C_full_s1337"):
        select_module.arm_score(tmp_path / "cosine", "C", "full", 1337, ["KAAA"])
    # a fold whose held-out loss is not a number is refused by name, not left out of the choice
    write_fold(tmp_path / "nan" / "C_full_s1337" / "KAAA", "KAAA", float("nan"))
    with pytest.raises(ValueError, match="not a finite score"):
        select_module.arm_score(tmp_path / "nan", "C", "full", 1337, ["KAAA"])


def record(tmp_path, smoke=None):
    return {"instructions": str(tmp_path / "artefact"), "executor": str(tmp_path / "executor"), "row_interval_s": 4.0,
            "airports": list(AIRPORTS), "seeds": list(SEEDS), "smoke": smoke}


def test_the_plan_holds_15_training_runs_and_the_base_only_once_the_choice_is_made(tmp_path):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    steps = campaign_module.plan(campaign, record(tmp_path), "cuda")
    assert [s.runner for s in steps].count("prior_train") == 15 and steps[-1].name == "choice_configuration"
    assert [s.name for s in steps if s.runner == "prior_train"][::5] == ["C_full_s1337/KAAA", "E_full_s1337/KAAA",
                                                                         "C_full_s2024/KAAA"]
    assert steps[1].name == "C_full_s1337/KAAA/free_generation"
    assert all("--held-out" in s.argv and "landed" in s.argv and s.argv[s.argv.index("--variant") + 1] == "full"
               for s in steps if s.runner == "prior_train")
    (campaign / "choice_configuration.json").write_text(json.dumps({"chosen": "E"}))
    steps = campaign_module.plan(campaign, record(tmp_path), "cuda")
    assert [s.runner for s in steps].count("prior_train") == 16
    assert [s.name for s in steps[-3:]] == ["base/run", "base/validation", "base/free_generation"]
    assert "--held-out" not in steps[-3].argv and "val" in steps[-1].argv
    assert "--d-model" in steps[-3].argv and "256" in steps[-3].argv and "full" in steps[-3].argv


class StandIn:
    """The runners, as the campaign sees them: each step started (``started``: its name, whether early) returns a
    process (`StandInChild`) that writes its step's files when it is waited for; `prior_select` is the real one. ``ran``:
    the steps whose turn came, in order; ``stopped``: the steps stopped before they ran. A fold's loss: configuration E
    best, by more than twice the seed scale."""

    LOSS = {"C_full_s1337": 1.50, "C_full_s2024": 1.51, "E_full_s1337": 1.45, "A_full_s1337": 1.60,
            "B_full_s1337": 1.55, "D_full_s1337": 1.48}

    def __init__(self, fail_at: str | None = None):
        self.ran, self.started, self.stopped, self.turns, self.fail_at = [], [], [], [], fail_at

    def __call__(self, step, log, early):
        self.started.append((step.name, early))
        return StandInChild(self, step, log)

    def run(self, step, log):
        self.ran.append(step.name)
        log.write_text("stand-in")
        if step.name == self.fail_at:
            step.out.mkdir(parents=True)           # a kill: the directory without its last file
            return 1
        if step.runner == "prior_select":
            return prior_select.main(list(step.argv))
        if step.runner == "prior_train" and step.name.startswith("base/"):
            step.out.mkdir(parents=True)
            (step.out / "checkpoint.pt").write_text("checkpoint")
            step.done.write_text("{}")
        elif step.runner == "prior_train":
            arm, airport = step.name.split("/")
            configuration, variant, seed = arm.split("_")
            write_fold(step.out, airport, self.LOSS[arm], configuration, variant, int(seed[1:]))
        else:
            step.out.mkdir(parents=True)
            step.done.write_text("{}")
        return 0


class StandInChild:
    """A step's process as the campaign sees it (`prior_plan.Child`): its turn (`go`) comes only when every step
    whose turn came before it has ended; it runs when it is waited for."""

    pid = 4242

    def __init__(self, owner, step, log):
        self.owner, self.step, self.log, self.turn, self.ended = owner, step, log, False, False

    def go(self):
        assert all(child.ended for child in self.owner.turns), f"{self.step.name}: its turn while a step still runs"
        self.turn = True
        self.owner.turns.append(self)

    def wait(self):
        assert self.turn, f"{self.step.name} waited for before its turn"
        self.ended = True
        return self.owner.run(self.step, self.log)

    def stop(self):
        if not self.ended:
            self.ended = True
            self.owner.stopped.append(self.step.name)


def test_a_campaign_runs_every_step_once_makes_its_choices_and_resumes_after_a_kill(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "campaign"
    git = {"head": "a" * 40, "dirty": False}
    rec = campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                        conformance=passing, behaviour=same)
    killed = StandIn(fail_at="E_full_s1337/KCCC")
    with pytest.raises(SystemExit, match="E_full_s1337/KCCC failed"):
        campaign_module.run_campaign(campaign, rec, "cpu", killed, lambda line: None, lambda: git)
    # resumed from another commit whose code behaves the same: the commit is information (D108)
    later = {"head": "c" * 40, "dirty": False}
    rec = campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, later,
                                        conformance=passing, behaviour=same)
    runner = StandIn()
    campaign_module.run_campaign(campaign, rec, "cpu", runner, lambda line: None, lambda: later)
    assert json.loads((campaign / "campaign.json").read_text())["running"] is None
    assert runner.ran[0] == "E_full_s1337/KCCC"                         # the killed step again, first
    assert not set(runner.ran) & set(killed.ran[:-1])                  # nothing done is run again
    # the steps the killed campaign started early were stopped before their turn, and the resume ran them
    assert killed.stopped == ["E_full_s1337/KCCC/free_generation", "E_full_s1337/KDDD"]
    assert set(killed.stopped) <= set(runner.ran)
    # early: a fold's steps, never the choice or the base's (a reader of the val days among them); at most `AHEAD`
    assert {name for name, early in runner.started if early} == {
        name for name in runner.ran if name.count("/") >= 1 and not name.startswith("base/")} - {runner.ran[0]}
    assert all(name.startswith("choice") or name.startswith("base/") or name == runner.ran[0]
               for name, early in runner.started if not early)
    stored = json.loads((campaign / "campaign.json").read_text())
    assert stored["schema"] == select_module.CAMPAIGN_SCHEMA and stored["behaviour"] == same(None)
    assert [s["git"]["head"][0] for s in stored["steps"]] == ["a"] * len(killed.started) + ["c"] * len(runner.started)
    assert [a["step"] for a in stored["aborted"]] == ["E_full_s1337/KCCC"]
    assert (campaign / "E_full_s1337" / Path(stored["aborted"][0]["moved_to"]).name).exists()
    configuration = json.loads((campaign / "choice_configuration.json").read_text())
    assert configuration["chosen"] == "E" and configuration["within"] == ["E"]
    assert not (campaign / "choice_variant.json").exists()
    assert (campaign / "base" / "free_generation" / "readout.json").exists()
    trained = [name for name in killed.ran + runner.ran if "/" in name and name.count("/") == 1
               and not name.endswith(("validation", "free_generation"))]
    assert len(trained) == 16 + 1                                      # 16 runs, the killed one twice


def test_a_resume_with_other_inputs_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "campaign"
    git = {"head": "a" * 40, "dirty": False}
    campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git, conformance=passing, behaviour=same)
    with pytest.raises(SystemExit, match="row_interval_s"):
        campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 2.0, git, conformance=passing, behaviour=same)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "file").write_text("x")
    with pytest.raises(SystemExit, match="is no campaign"):
        campaign_module.open_campaign(tmp_path / "other", tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                      conformance=passing, behaviour=same)


def test_a_smoke_campaign_tells_every_runner_it_is_a_smoke_and_a_formal_one_none(tmp_path):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "choice_configuration.json").write_text(json.dumps({"chosen": "C"}))
    formal = campaign_module.plan(campaign, record(tmp_path), "cuda")
    smoke = campaign_module.plan(campaign, record(tmp_path, {"sample": 20, "flights": 5}), "cuda")
    assert not any("--sample" in s.argv or "--smoke" in s.argv for s in formal)
    for step in smoke:
        if step.runner == "prior_train":
            assert step.argv[step.argv.index("--sample") + 1] == "20"
        elif step.runner in ("prior_free_generation", "prior_validation"):
            assert "--smoke" in step.argv
    assert all(s.argv[s.argv.index("--per-airport") + 1] == str(campaign_module.SMOKE_FLIGHTS)
               for s in smoke if s.runner == "prior_free_generation")


def test_a_campaign_stops_when_its_code_behaves_otherwise_or_its_tree_has_changes(tmp_path, monkeypatch):
    """D108: on a resume the behaviour check on fixed inputs, compared with the campaign's start; a difference stops it
    by name (the user, 2026-11-16: once a process, not before each step), as uncommitted changes before a step do (a
    formal campaign runs on a clean checkout). A resume while its step runs is refused."""
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "campaign"
    git = {"head": "a" * 40, "dirty": False}
    rec = campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                        conformance=passing, behaviour=same)
    runner = StandIn()
    with pytest.raises(SystemExit, match=r"on this resume: the prior's code behaves otherwise.*\['words'\]"):
        campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                      conformance=passing, behaviour=lambda i: {**same(i), "words": [[1]]})
    with pytest.raises(SystemExit, match="uncommitted changes"):
        campaign_module.run_campaign(campaign, rec, "cpu", runner, lambda line: None,
                                     lambda: {"head": "a" * 40, "dirty": True})
    # the code on the disk sets another temperature (the behaviour check's process gives the settings, D108): stopped
    disk = {**same(None), "settings": {**campaign_module.settings(), "temperature": 0.5}}
    with pytest.raises(SystemExit, match=r"behaves otherwise.*\['settings'\]"):
        campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                      conformance=passing, behaviour=lambda i: disk)
    with monkeypatch.context() as patch:            # this process plans with other settings than the disk's: refused
        patch.setattr(campaign_module, "FREE_GENERATION", {**campaign_module.FREE_GENERATION, "samples": 3})
        with pytest.raises(SystemExit, match=r"the campaign's start record sets \['free_generation'\] otherwise than "
                                             r"this campaign's process"):
            campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                          conformance=passing, behaviour=same)
        with pytest.raises(SystemExit, match="free_generation"):
            campaign_module.open_campaign(tmp_path / "new", tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                          conformance=passing, behaviour=lambda i: {**same(i), "settings": disk["settings"]})
    assert runner.ran == [] and runner.started == []                   # nothing started
    stored = json.loads((campaign / "campaign.json").read_text())
    stored["running"] = {"step": "C_full_s1337/KAAA", "pid": 4242, "utc": "x"}
    (campaign / "campaign.json").write_text(json.dumps(stored))
    monkeypatch.setattr(campaign_module, "alive_step", lambda running: True)
    with pytest.raises(SystemExit, match="still runs as PID 4242"):
        campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git)


def test_the_behaviour_check_gives_one_answer_and_sees_a_change_of_the_training_or_the_speaker(monkeypatch):
    """D108: `prior_behaviour` on fixed inputs gives the same answer twice; a change of the training's loss or of the
    speaker's draw changes it."""
    from ts_transformer.experiments import prior_behaviour
    from vocabulary.words import Words
    from ts_transformer.prior import speaker as speaker_module
    from ts_transformer.prior import train as train_module
    from ts_transformer.tests.support import fixture_days, instruction_spec
    from ts_transformer.tests.test_prior_speaker import finals

    words, days = Words(instruction_spec()), fixture_days()
    answer = prior_behaviour.behaviour(words, finals(), days)
    assert answer == prior_behaviour.behaviour(words, finals(), days)
    assert {"train_config", "model_config", "first_step_runway", "heard", "inputs",
            "speaking_loop"} <= set(answer)
    assert [len(w) for w in answer["speaking_loop"]["words"]] == [3, 5, 7]       # each flight to the row it ended in
    assert len(answer["train_loss"]) == 2 and len(answer["words"]) == prior_behaviour.SAID
    with monkeypatch.context() as patch:
        nll = train_module.step_nll
        patch.setattr(train_module, "step_nll", lambda logits, rows, asked=None: nll(logits, rows, asked) * 1.0001)
        changed = prior_behaviour.behaviour(words, finals(), days)
        assert changed["train_loss"] != answer["train_loss"]
    with monkeypatch.context() as patch:
        patch.setattr(speaker_module, "draw", lambda probabilities, numbers: probabilities.argmax(-1, keepdim=True))
        changed = prior_behaviour.behaviour(words, finals(), days)
        assert changed["train_loss"] == answer["train_loss"] and changed["words"] != answer["words"]


def test_the_behaviour_check_covers_the_procedure_masks(monkeypatch):
    """B14, D108: `prior_behaviour` speaks its fixed inputs under the procedure masks: masks whose FAF altitude is 600 m
    up give another answer (the speaker's words and the speaking loop's): the floor it gives bounds the altitude targets
    of the fixed flights (900 m above E; the speaking loop's are never over the OCS, 2026-12-06: a 1500 m higher OCS
    changed none of their heights)."""
    from ts_transformer.experiments import prior_behaviour
    from vocabulary.words import Words
    from vocabulary.masks import procedure
    from ts_transformer.tests.support import fixture_days, instruction_spec
    from ts_transformer.tests.test_prior_speaker import finals

    words, days = Words(instruction_spec()), fixture_days()
    answer = prior_behaviour.behaviour(words, finals(), days)
    values = procedure.final_values

    def raised(finals, width):                                  # the FAF altitude 600 m up
        out = values(finals, width)
        out[..., procedure.cpp.FINAL_FIELDS.index("faf_m")] += 600.0
        return out

    monkeypatch.setattr(procedure, "final_values", raised)
    changed = prior_behaviour.behaviour(words, finals(), days)
    assert changed["words"] != answer["words"] and changed["speaking_loop"] != answer["speaking_loop"]
    assert changed["train_loss"] == answer["train_loss"]


def test_the_behaviour_check_covers_the_sentence_rows_the_selection_the_choices_and_the_settings(monkeypatch):
    """B12 (D108): the answer changes when the training sentences' inputs (`inputs.sentence_rows`: the distance before
    a threshold on another scale), the selection (`selection.left_out`) or a rule of `prior_select` (the seed scale) changes; its
    settings are the campaign's as a second process loads them."""
    import os
    import subprocess
    import sys

    from ts_transformer.experiments import prior_behaviour
    from vocabulary.words import Words
    from ts_transformer.prior import inputs as inputs_module
    from ts_transformer.prior import selection as selection_module
    from ts_transformer.repo_layout import REPO_ROOT
    from ts_transformer.tests.support import fixture_days, instruction_spec
    from ts_transformer.tests.test_prior_speaker import finals

    words, days = Words(instruction_spec()), fixture_days()
    answer = prior_behaviour.behaviour(words, finals(), days)
    assert {"settings", "selection", "select_rules", "sentence_rows"} <= set(answer)
    # the given rows of a taken-over aircraft (D232) are not written: 0 in stage B (the user, 2026-10-25)
    assert "given" not in answer["sentence_rows"]["full"] and "first_step" in answer["sentence_rows"]["full"]
    assert answer["selection"]["left_out"]["landed"]["landed"] == {"False": None, "True": "fault"}
    assert answer["selection"]["kept"]["landed"]["landed"] == {"False": True, "True": False}
    assert answer["selection"]["side"]["all"]["landing_failed"] == {"False": "inside", "True": "inside"}
    assert answer["select_rules"]["edge"]["within"] == ["C", "E"] and answer["select_rules"]["edge"]["chosen"] == "C"
    assert answer["select_rules"]["zero"]["within"] == ["E"]
    assert answer["settings"]["variant"] == "full"
    for patch_it, key in ((lambda patch: patch.setattr(inputs_module, "DISTANCE_SCALE_M",
                                                       2.0 * inputs_module.DISTANCE_SCALE_M), "sentence_rows"),
                          (lambda patch: patch.setattr(selection_module, "LANDING", "landing_failed"), "selection"),
                          (lambda patch: patch.setattr(select_module, "seed_scale", lambda scores, seeds: 0.0),
                           "select_rules")):
        with monkeypatch.context() as patch:
            patch_it(patch)
            changed = prior_behaviour.behaviour(words, finals(), days)
        assert changed[key] != answer[key] and changed["train_loss"] == answer["train_loss"], key
    from ts_transformer.experiments import prior_behaviour as behaviour_module
    from ts_transformer.campaign import free_generation as generation_module
    from ts_transformer.prior.loop import LoopRows

    # B13: each new part of the answer moves when what it holds changes
    rows_call = LoopRows.__call__
    for patch_it, keys in (
            # the loop's rows read every aircraft 50 m higher
            (lambda patch: patch.setattr(LoopRows, "__call__", lambda self, t, at, before, known, heard: rows_call(
                self, t, at + np.array([0.0, 0.0, 50.0, 0.0, 0.0, 0.0]), before, known, heard)),
             ("speaking_loop",)),
            (lambda patch: patch.setattr(behaviour_module, "kept", lambda rule, outcome, faulty: True), ("selection",)),
            (lambda patch: patch.setattr(behaviour_module, "side", lambda rule, outcome, faulty: "inside"),
             ("selection",)),
            (lambda patch: patch.setattr(campaign_module, "FREE_GENERATION",
                                         {**campaign_module.FREE_GENERATION, "per_airport": 100}),
             ("campaign_plan", "settings")),
            (lambda patch: patch.setattr(generation_module, "draw",
                                         lambda sentences, flights, airports, per_airport, seed: sorted(sentences)[:4]),
             ("free_generation_draw",))):
        with monkeypatch.context() as patch:
            patch_it(patch)
            changed = prior_behaviour.behaviour(words, finals(), days)
        assert all(changed[key] != answer[key] for key in keys), keys
    loaded = subprocess.run([sys.executable, "-c", "import json; from ts_transformer.campaign.prior_plan import "
                             "settings; print(json.dumps(settings()))"], cwd=REPO_ROOT,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True,
                            check=True)
    assert json.loads(loaded.stdout) == answer["settings"] == campaign_module.settings()


def test_a_resume_marks_spent_the_claim_of_a_val_step_killed_after_its_readout(tmp_path, monkeypatch):
    """D128 along the campaign's path: a val step killed between its readout and its claim's mark is done (its
    readout.json is there) and never runs again; the campaign — its loop, on the steps of its own plan — marks its claim
    spent; a smoke campaign reads no val."""
    campaign = tmp_path / "campaign"
    rec = {**record(tmp_path), "smoke": None}
    campaign.mkdir()
    (campaign / "choice_configuration.json").write_text(json.dumps({"chosen": "C"}))
    steps = campaign_module.plan(campaign, rec, "cpu")
    val = [step for step in steps if step.runner in campaign_module.VAL_READERS and step.name.startswith("base/")]
    assert [step.runner for step in val] == list(campaign_module.VAL_READERS)
    for step in steps:                                                  # every step done: a resume runs none
        step.done.parent.mkdir(parents=True, exist_ok=True)
        if not step.done.exists():                                      # the choices' files are their own
            step.done.write_text("{}")
    run = campaign / "base" / "run"
    for step in val:
        (run / f"val_read_{step.runner}.json").write_text(json.dumps({"reader": step.runner, "out": str(step.out),
                                                                      "utc": "x", "options": {}}))
    campaign_module.settle_val_steps(campaign, {**rec, "smoke": {"sample": 5}}, steps)
    assert not any("spent_utc" in json.loads(path.read_text()) for path in run.glob("val_read_*.json"))
    git = {"head": "a" * 40, "dirty": False}
    campaign_module.run_campaign(campaign, {**rec, "behaviour": same(None), "steps": [], "aborted": [], "running": None},
                                 "cpu", StandIn(), lambda line: None, lambda: git)
    spent = [json.loads((run / f"val_read_{step.runner}.json").read_text()) for step in val]
    assert len(spent) == 2 and all("spent_utc" in claim for claim in spent)


def test_a_step_started_early_waits_for_its_turn_and_a_stopped_one_never_runs_on(tmp_path, monkeypatch):
    """`Child` on real processes (a stand-in `learning/run_ts.py`): a step started early takes ``--gate`` and goes on at `GO`; a
    step started at its turn goes on at once with no stdin; `stop` ends a step that waits."""
    script = tmp_path / "learning/run_ts.py"
    script.parent.mkdir()
    script.write_text("import sys\nprint(sys.argv[1:], repr(sys.stdin.readline()), flush=True)\n")
    monkeypatch.setattr(campaign_module, "REPO_ROOT", tmp_path)
    step = campaign_module.Step("A/KAAA", "prior_train", ("--out", "x"), tmp_path / "x", tmp_path / "x" / "done",
                                early=True)
    early = campaign_module.Child(step, tmp_path / "early.log", True)
    early.go()
    assert early.wait() == 0
    assert (tmp_path / "early.log").read_text() == "['prior_train', '--out', 'x', '--gate'] 'go\\n'\n"
    now = campaign_module.Child(step, tmp_path / "now.log", False)
    assert now.wait() == 0
    assert (tmp_path / "now.log").read_text() == "['prior_train', '--out', 'x'] ''\n"
    script.write_text("import sys, time\nsys.stdin.readline()\ntime.sleep(60)\n")
    stopped = campaign_module.Child(step, tmp_path / "stopped.log", True)
    stopped.stop()
    assert stopped.process.returncode not in (None, 0)
    stopped.stop()                                                       # again: nothing
    # a step started early that fails before its turn (its checks): its turn gives its exit code, nothing hangs
    script.write_text("import sys\nprint('a check failed', flush=True)\nsys.exit(3)\n")
    failed = campaign_module.Child(step, tmp_path / "failed.log", True)
    failed.process.wait()
    failed.go()
    assert failed.wait() == 3 and (tmp_path / "failed.log").read_text() == "a check failed\n"


def test_the_configurations_differ_in_the_width_alone_or_the_depth_alone_and_the_choice_is_between_c_and_e():
    values = {c: select_module.configuration_values(c) for c in "ABCDE"}
    assert all(v["heads"] * 32 == v["d_model"] and v["feedforward"] == 4 * v["d_model"] for v in values.values())
    differ = {c: sorted(k for k in values[c] if values[c][k] != values["C"][k]) for c in "ABDE"}
    assert differ == {"A": ["d_model", "feedforward", "heads"], "B": ["layers"], "D": ["layers"],
                      "E": ["d_model", "feedforward", "heads"]}
    assert [values[c]["layers"] for c in "BCD"] == [2, 4, 8] and [values[c]["d_model"] for c in "ACE"] == [128, 192, 256]
    # a better A or B in the scores does not enter the choice: it is made between C and E (`CHOICE`)
    given = scores(C_full_s1337=1.50, C_full_s2024=1.51, E_full_s1337=1.45, A_full_s1337=1.0, B_full_s1337=1.0)
    choice = choose_configuration(given, SEEDS)
    assert choice["within"] == ["E"] and choice["chosen"] == "E" and choice["best_score"] == 1.45


#: The data identity `write_fold` writes.
IDENTITY = {"artefact": "fixture", "selection": {"rule": "landed"}}


def fixed_answer(instructions):
    """A behaviour check's answer with a part of the fixed sentence's rows."""
    return {**same(instructions), "sentence_rows": {"full": {"first_step": 6}}}


def beside_campaign(tmp_path, git):
    """A finished campaign of `prior_campaign` to stand beside: its record and configuration C's five folds."""
    b21 = tmp_path / "b21"
    campaign_module.open_campaign(b21, tmp_path / "artefact", tmp_path / "executor", 4.0, git, conformance=passing, behaviour=fixed_answer)
    for airport in AIRPORTS:
        write_fold(b21 / "C_full_s1337" / airport, airport, 1.50)
    return b21


def test_a_size_campaign_runs_the_folds_of_its_configurations_only_and_scores_them(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "sizes"
    git = {"head": "a" * 40, "dirty": False}
    b21 = beside_campaign(tmp_path, git)

    def opened(configurations, where=campaign):
        return campaign_module.open_campaign(where, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                             conformance=passing, behaviour=same, schema=sizes_module.SIZES_SCHEMA,
                                             own_inputs={"configurations": configurations, "beside": str(b21),
                                                         "identity": IDENTITY})

    rec = opened(["D", "B"])
    steps = sizes_module.plan(campaign, rec, "cuda")
    trains = [s for s in steps if s.runner == "prior_train"]
    assert [s.name for s in trains][::5] == ["D_full_s1337/KAAA", "B_full_s1337/KAAA"] and len(steps) == 20
    assert all(s.argv[s.argv.index("--seed") + 1] == "1337" and "--held-out" in s.argv for s in trains)
    assert all(s.argv[s.argv.index("--layers") + 1] == ("8" if s.name.startswith("D") else "2") for s in trains)
    assert {s.runner for s in steps} == {"prior_train", "prior_free_generation"}
    runner = StandIn()
    campaign_module.run_campaign(campaign, rec, "cpu", runner, lambda line: None, lambda: git,
                                 steps_of=sizes_module.plan)
    assert len(runner.ran) == 20
    written = sizes_module.scores(campaign, rec)
    assert list(written["arms"]) == ["D_full_s1337", "B_full_s1337"] and written["seed"] == 1337
    assert written["arms"]["B_full_s1337"]["score"] == pytest.approx(1.55) and written["beside"] == str(b21)
    assert written["arms"]["D_full_s1337"]["parameters"] == PARAMETERS["D"] and written["identity"]["artefact"] == "fixture"
    stored = json.loads((campaign / "campaign.json").read_text())
    assert stored["schema"] == sizes_module.SIZES_SCHEMA and stored["configurations"] == ["D", "B"]
    # a resume with other configurations, a size campaign opened as B5's, B5's as a size campaign: refused by name
    with pytest.raises(SystemExit, match="configurations"):
        opened(["D"])
    with pytest.raises(SystemExit, match="not ts-prior-campaign"):
        campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git, conformance=passing, behaviour=same)
    with pytest.raises(SystemExit, match="not ts-prior-sizes"):
        opened(["A"], b21)
    # one fold of an arm that read other data: the arm's own refusal; every fold of it: refused against B21's C
    def identity_of(arm, airports, artefact):
        for airport in airports:
            path = campaign / arm / airport / "config.json"
            config = json.loads(path.read_text())
            config["identity"]["artefact"] = artefact
            path.write_text(json.dumps(config))

    identity_of("B_full_s1337", ["KEEE"], "another")
    with pytest.raises(ValueError, match="B_full_s1337: its folds read other data"):
        sizes_module.scores(campaign, rec)
    identity_of("B_full_s1337", AIRPORTS, "another")
    with pytest.raises(ValueError, match="its arm B_full_s1337 read other data than the campaign's start"):
        sizes_module.scores(campaign, rec)


def test_a_size_campaign_stands_beside_a_campaign_of_the_same_inputs_and_behaviour(tmp_path):
    """Against the campaign it stands beside: the inputs by their names and the row interval; the behaviour check's
    answer whole, apart from the configurations only one of them defines."""
    beside = {"instructions": "/run-b21/outputs/v19", "executor": "/run-b21/outputs/v24", "row_interval_s": 4.0}
    assert sizes_module.beside_inputs(beside, Path("/run-o32/outputs/v19"), Path("/x/v24"), 4.0) == []
    assert sizes_module.beside_inputs(beside, Path("/x/v20"), Path("/x/v25"), 2.0) == [
        "instructions", "executor", "row_interval_s"]
    there = {"train_loss": ["0x1p+0"], "settings": {"seeds": [1337, 2024], "configurations": {"C": [], "E": ["--x"]}},
             "sentence_rows": {"full": {"time_s": [0], "first_step": 6}}}
    here = {"train_loss": ["0x1p+0"],
            "settings": {"seeds": [1337, 2024], "configurations": {"A": ["--a"], "C": [], "E": ["--x"]}},
            "sentence_rows": {"full": {"time_s": [0], "first_step": 6}}}
    assert sizes_module.beside_differences(here, there) == []
    assert sizes_module.beside_differences({**here, "train_loss": ["0x1p+1"]}, there) == ["train_loss"]
    changed = {**here, "settings": {**here["settings"], "configurations": {"C": ["--y"], "E": ["--x"]}}}
    assert sizes_module.beside_differences(changed, there) == ["settings"]
    rows = {**here, "sentence_rows": {"full": {"time_s": [0], "first_step": 7}}}
    assert sizes_module.beside_differences(rows, there) == ["sentence_rows"]


def test_a_size_campaign_compares_its_data_with_the_beside_campaign_but_for_the_landings():
    b21 = {**IDENTITY, "landings": "digest"}                     # B21's folds hold the digest of the landings (D63)
    assert sizes_module.identity_differences(IDENTITY, b21) == []
    assert sizes_module.identity_differences({**IDENTITY, "artefact": "another"}, b21) == ["artefact"]
    assert sizes_module.identity_differences({**IDENTITY, "new": 1}, b21) == ["new"]
    assert sizes_module.identity_differences({**IDENTITY, "landings": "digest"}, b21) == ["landings"]


def test_the_size_runner_refuses_other_inputs_data_or_behaviour_before_it_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    git = {"head": "a" * 40, "dirty": False}
    b21 = beside_campaign(tmp_path, git)
    monkeypatch.setattr(sizes_module, "git_state", lambda: git)
    monkeypatch.setattr(sizes_module, "hold", lambda campaign, parser: None)
    monkeypatch.setattr(sizes_module, "artefact_identity", lambda directory, interval_s, selection: IDENTITY)
    monkeypatch.setattr(sizes_module, "run_behaviour", lambda instructions: {**fixed_answer(None), "words": [[1]]})
    out = tmp_path / "sizes"

    def run(interval="4", instructions="artefact"):
        sizes_module.main(["--instructions", str(tmp_path / instructions), "--executor", str(tmp_path / "executor"),
                           "--row-interval-s", interval, "--configurations", "A", "--beside", str(b21),
                           "--out", str(out)])

    with pytest.raises(SystemExit):
        run(interval="2")
    assert "was run with other ['row_interval_s']" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(instructions="v20")
    assert "was run with other ['instructions']" in capsys.readouterr().err
    monkeypatch.setattr(sizes_module, "artefact_identity", lambda directory, interval_s, selection: {**IDENTITY, "x": 1})
    with pytest.raises(SystemExit):
        run()
    assert "the data differ from those" in capsys.readouterr().err
    monkeypatch.setattr(sizes_module, "artefact_identity", lambda directory, interval_s, selection: IDENTITY)
    with pytest.raises(SystemExit, match=r"behaves otherwise than at .*\['words'\] differ"):
        run()
    assert not (out / "campaign.json").exists()


def test_the_size_runner_refuses_a_configuration_twice_and_one_it_does_not_know(tmp_path, capsys):
    common = ["--instructions", str(tmp_path), "--executor", str(tmp_path), "--row-interval-s", "4",
              "--beside", str(tmp_path / "b21"), "--out", str(tmp_path / "sizes")]
    with pytest.raises(SystemExit):
        sizes_module.main([*common, "--configurations", "A", "A"])
    assert "names a configuration twice" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sizes_module.main([*common, "--configurations", "F"])
    assert "invalid choice: 'F'" in capsys.readouterr().err
    assert not (tmp_path / "sizes").exists()


class HoldoutStandIn(StandIn):
    """The runners of a holdout campaign (`prior_holdout`): a range test writes its choice (a learning rate of each
    configuration), a run the files `prior_holdout.score` reads, of the values its argv gives. First-seed scores: C
    best (1.390); each configuration within twice ITS OWN seed scale (its two seeds' difference) of it or not: A (scale
    0.01) and B (0.02) within, E (0.001) and D (0.01) outside — E, better than B at its first seed, by its own small
    scale."""

    RATE = {"A": 2e-3, "B": 1e-3, "C": 8e-4, "D": 5e-4, "E": 6e-4}
    LOSS = {("C", 1337): 1.390, ("A", 1337): 1.405, ("E", 1337): 1.411, ("B", 1337): 1.42, ("D", 1337): 1.45,
            ("C", 2024): 1.395, ("A", 2024): 1.395, ("E", 2024): 1.412, ("B", 2024): 1.40, ("D", 2024): 1.44}

    def run(self, step, log):
        self.ran.append(step.name)
        log.write_text("stand-in")
        if step.name == self.fail_at:
            step.out.mkdir(parents=True)
            return 1
        configuration, what = step.name.split("/")
        argv = list(step.argv)
        step.out.mkdir(parents=True)
        if what == "lr_range":
            (step.out / "lr_range.json").write_text(json.dumps({"chosen_learning_rate": self.RATE[configuration],
                                                                "minimum_at_last_step": False,
                                                                "rows": [{"learning_rate": 1.0, "loss": 1.0}]}))
            return 0
        values = select_module.configuration_values(configuration)
        flag = lambda name: argv[argv.index(name) + 1]
        (step.out / "config.json").write_text(json.dumps({
            "run": {"airports": list(AIRPORTS), "held_out": None}, "sample": None,
            "parameters": PARAMETERS[configuration],
            "model_config": {**{k: values[k] for k in select_module.SHAPE_FIELDS}, "variant": flag("--variant")},
            "train_config": {**{k: values[k] for k in select_module.TRAIN_FIELDS},
                             "seed": int(flag("--seed")), "learning_rate": float(flag("--learning-rate")),
                             "schedule": flag("--schedule"), "max_epochs": int(flag("--max-epochs")),
                             "patience": int(flag("--patience"))},
            "identity": {"artefact": "fixture", "selection": {"rule": flag("--selection"),
                                                              "counts": {"train": 1, "val": 2}}}}))
        loss = self.LOSS[(configuration, int(flag("--seed")))]
        (step.out / "history.json").write_text(json.dumps({"best_epoch": 2, "epochs": [
            {"select_loss_per_step": loss + 0.1, "seconds": 10.0}, {"select_loss_per_step": loss, "seconds": 10.0},
            {"select_loss_per_step": loss + 0.01, "seconds": 10.0}]}))
        step.done.write_text("{}")
        return 0


def test_a_holdout_campaign_tests_each_range_then_runs_each_size_at_its_rate_at_both_seeds(tmp_path, monkeypatch):
    from ts_transformer.experiments import prior_holdout as holdout

    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "campaign"
    git = {"head": "a" * 40, "dirty": False}

    def opened():
        return campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                             conformance=passing, behaviour=same, schema=holdout.HOLDOUT_SCHEMA,
                                             own_inputs={"configurations": list("ABCDE"),
                                                         "holdout": holdout.settings(False, "full")})

    killed = HoldoutStandIn(fail_at="D/s1337")
    with pytest.raises(SystemExit, match="D/s1337 failed"):
        campaign_module.run_campaign(campaign, opened(), "cpu", killed, lambda line: None, lambda: git,
                                     steps_of=holdout.plan)
    # the range tests first, then the runs; nothing of the second seed before every first-seed run is done
    assert killed.ran == [f"{c}/lr_range" for c in "ABCDE"] + [f"{c}/s1337" for c in "ABCD"]
    runner = HoldoutStandIn()
    rec = opened()
    campaign_module.run_campaign(campaign, rec, "cpu", runner, lambda line: None, lambda: git,
                                 steps_of=holdout.plan)
    assert runner.ran == ["D/s1337", "E/s1337", *(f"{c}/s2024" for c in "ABCDE")]   # every configuration at both seeds
    for step in holdout.plan(campaign, rec, "cpu"):
        argv = list(step.argv)
        assert "--held-out" not in argv and argv[argv.index("--selection") + 1] == "landed"
        assert argv[argv.index("--variant") + 1] == "full"
        if step.name.endswith("lr_range"):
            assert argv[argv.index("--lr-range-steps") + 1] == "300" and "--schedule" not in argv
        else:
            configuration = step.name.split("/")[0]
            assert float(argv[argv.index("--learning-rate") + 1]) == HoldoutStandIn.RATE[configuration]
            assert argv[argv.index("--schedule") + 1] == "cosine"
            assert argv[argv.index("--max-epochs") + 1] == argv[argv.index("--patience") + 1] == "120"
    chosen = holdout.choice(campaign, rec)
    assert chosen["seed_scales"] == pytest.approx({"A": 0.01, "B": 0.02, "C": 0.005, "D": 0.01, "E": 0.001})
    assert chosen["best_score"] == pytest.approx(1.390)
    assert chosen["within"] == ["A", "B", "C"] and chosen["chosen"] == "A"   # the fewest parameters of those within
    assert all(set(chosen["runs"][c]) == {"1337", "2024"} for c in "ABCDE")
    assert chosen["runs"]["C"]["1337"] == {"score": 1.390, "best_epoch": 2, "epochs": 3, "seconds": 30.0,
                                           "parameters": PARAMETERS["C"]}
    assert chosen["lr_range"]["E"] == {"chosen_learning_rate": 6e-4, "minimum_at_last_step": False}
    assert chosen["identity"]["selection"]["counts"] == {"train": 1}          # D120: no val counts before the val read
    # a run that is not the one its name says is refused by name
    config = json.loads((campaign / "B" / "s1337" / "config.json").read_text())
    config["train_config"]["learning_rate"] = 3e-4
    (campaign / "B" / "s1337" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not the run B at seed 1337"):
        holdout.choice(campaign, rec)
    config["train_config"]["learning_rate"] = HoldoutStandIn.RATE["B"]
    config["train_config"]["weight_decay"] = 0.05                     # a training value the name does not say
    (campaign / "B" / "s1337" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not the run B at seed 1337"):
        holdout.choice(campaign, rec)
    # a range test whose smallest smoothed loss is at its last step: its upper end would decide the rate
    written = json.loads((campaign / "A" / "lr_range" / "lr_range.json").read_text())
    (campaign / "A" / "lr_range" / "lr_range.json").write_text(json.dumps({**written, "minimum_at_last_step": True,
                                                                          "at_learning_rate": 1e-2}))
    with pytest.raises(SystemExit, match="its upper end decides the choice"):
        holdout.chosen_rate(campaign, "A")


def test_a_campaign_runs_its_checks_once_a_process_and_its_steps_none(tmp_path, monkeypatch):
    """The user, 2026-11-16: the behaviour check and the conformance checks run when a campaign opens (its start and
    each resume), once; never before a step, and a step runs none itself."""
    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign = tmp_path / "campaign"
    git = {"head": "a" * 40, "dirty": False}
    ran = []

    def behaviour(instructions):
        ran.append("behaviour")
        return same(instructions)

    def conformance(instructions, executor):
        ran.append(("conformance", instructions, executor))

    opened = [campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git]
    rec = campaign_module.open_campaign(*opened, behaviour=behaviour, conformance=conformance)
    checks = ["behaviour", ("conformance", str(tmp_path / "artefact"), str(tmp_path / "executor"))]
    assert ran == checks
    runner = StandIn(fail_at="E_full_s1337/KCCC")
    with pytest.raises(SystemExit, match="failed"):
        campaign_module.run_campaign(campaign, rec, "cpu", runner, lambda line: None, lambda: git)
    assert len(runner.ran) > 1 and ran == checks                       # many steps, no check
    assert not any("conformance" in s.runner or "behaviour" in s.runner
                   for s in campaign_module.plan(campaign, rec, "cpu"))
    campaign_module.open_campaign(*opened, behaviour=behaviour, conformance=conformance)
    assert ran == checks + checks                                      # a resume: once again


def test_a_holdout_campaign_runs_every_step_on_its_recorded_variant(tmp_path, monkeypatch):
    """``--variant wind`` (an air-referenced artefact, W5): every step of the plan reads it, and a run of another
    variant is not the campaign's."""
    from ts_transformer.experiments import prior_holdout as holdout

    monkeypatch.setattr(campaign_module, "load_candidates", lambda instructions: dict.fromkeys(AIRPORTS))
    campaign, git = tmp_path / "campaign", {"head": "a" * 40, "dirty": False}
    record = campaign_module.open_campaign(campaign, tmp_path / "artefact", tmp_path / "executor", 4.0, git,
                                           conformance=passing, behaviour=same, schema=holdout.HOLDOUT_SCHEMA,
                                           own_inputs={"configurations": list("AC"),
                                                       "holdout": holdout.settings(False, "wind")})
    campaign_module.run_campaign(campaign, record, "cpu", HoldoutStandIn(), lambda line: None, lambda: git,
                                 steps_of=holdout.plan)
    for step in holdout.plan(campaign, record, "cpu"):
        argv = list(step.argv)
        assert argv[argv.index("--variant") + 1] == "wind"
    assert holdout.choice(campaign, record)["chosen"] in ("A", "C")
    config = json.loads((campaign / "A" / "s1337" / "config.json").read_text())
    config["model_config"]["variant"] = "full"
    (campaign / "A" / "s1337" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not the run A at seed 1337"):
        holdout.choice(campaign, record)


def test_the_instruction_spec_runner_measures_a_words_frame_and_a_kept_spec_keeps_its_own(tmp_path):
    from ts_transformer.experiments import instruction_spec as runner

    with pytest.raises(SystemExit):
        runner.main(["--dir", str(tmp_path), "--spec-from", str(tmp_path / "old"), "--words-frame", "air"])
    with pytest.raises(SystemExit):
        runner.main(["--dir", str(tmp_path), "--words-frame", "water"])
