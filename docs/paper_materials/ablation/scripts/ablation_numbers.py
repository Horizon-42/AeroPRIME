"""Read the numbers of the ablation tables from the sealed run directories (read only) into one JSON file.

Usage (from the repository root, in the thesis env: ``conda activate aeroviz``):
``python docs/paper_materials/ablation/scripts/ablation_numbers.py``. Python 3.12 or later: its ``sum`` of floats is
compensated, so an older Python changes some last digits.
Output: ``docs/paper_materials/ablation/measured/ablation_numbers.json``. It reads only JSON files that the runs wrote;
it starts no model, no executor and no GPU work.

Three parts:

1. ``prior_cv_steps``: the leave-one-airport-out cross-validation of the prior, configuration C, seed 1337, at each
   step of the design (labels, input scale, stop rule, landing-count input). A fold's number is the landed share of its
   held-out airport's free generation, inside the selection (``free_generation/readout.json`` → ``inside``). A step
   with folds not run pools fewer folds, so each step also gives ``pooled_common``: the share over the folds that every
   step has. The repeat gives it over its own folds, for itself and for the last step.
2. ``prior_cv_configurations``: the same cross-validation at the final design, for configuration C (seeds 1337 and
   2024) and configuration E (seed 1337), with each arm's held-out loss (``choice_configuration.json``).
3. ``multi_modules``: stage D on the selection windows of seed 2035 (D232's windows): the traffic modules at reading
   time (``multi_diagnose`` of a trained round: on, off, start; paired bootstrap intervals) and the joint module in
   training (two campaigns from the same start that differ only in the joint module; each round's selection readout).
   The campaign with the module also records the settings of the points' values that it does not use (no depths), and
   its campaign schema is the next one; its first round speaks the same batches as the one without (``round0_check``).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
POOLED = ROOT / "4dTrajectory" / "outputs" / "POOLED"
PRIOR = POOLED / "prior"
MULTI = POOLED / "multi"
OUT = Path(__file__).resolve().parents[1] / "measured" / "ablation_numbers.json"
AIRPORTS = ("KMSY", "KRDU", "KSJC", "KSMF", "KSTL")

#: The steps of the prior's design, each a cross-validation of configuration C with seed 1337 (named A before B21's
#: directories were renamed, 2026-10-25). Each step adds one
#: change to the step before it. A new label version comes with its own executor build (v22, v23, v24): the builds have
#: the same parameters (spec sha256 6e1027dd...), so the label version is the change.
STEPS = (
    ("labels_v17", "prior_b15_20261013/A_full_s1337",
     "Labels v17: lateral corrections on the final aim at the observed path; the lateral offset inputs on a 1 km scale; "
     "stop after 3 epochs without a lower select loss, at most 30 epochs; the landing-count input"),
    ("final_on_centreline", "prior_b16_20261013/A_full_s1337",
     "Labels v18: lateral corrections on the final aim at the runway centreline (vocabulary D201)"),
    ("lateral_scale_100m", "prior_lateral100_20261013/A_full_s1337",
     "The lateral offset inputs on a 100 m scale, as the height above the glidepath (prior D204)"),
    ("final_on_glidepath", "prior_b19_20261014/A_full_s1337",
     "Labels v19: vertical corrections on the final aim at the published glidepath, on to the threshold (vocabulary "
     "D203)"),
    ("stop_15_of_150", "prior_b20_20261014/A_full_s1337",
     "Stop after 15 epochs without a lower select loss, at most 150 epochs (prior D205)"),
    ("no_landing_count", "prior_b21_20261014/C_full_s1337",
     "No input of the landings on each candidate runway (prior D206): the final design"),
)
#: The same setting as the last step, in a trial build of the code (two folds only): a repeat, not a step.
REPEAT = ("no_landing_count_trial", "trial_no_landings_20261014/A_no_landings_s1337")
ARMS = ("C_full_s1337", "C_full_s2024", "E_full_s1337")


def fold(directory: Path, airport: str) -> dict | None:
    """One fold's held-out free generation inside the selection, or None when the fold has no readout."""
    readout_file = directory / airport / "free_generation" / "readout.json"
    if not readout_file.is_file():
        return None
    inside = json.loads(readout_file.read_text())["inside"][airport]
    config = json.loads((directory / airport / "config.json").read_text())
    history = json.loads((directory / airport / "history.json").read_text())
    by_kind = {kind: {"sentences": cell["sentences"], "landed": cell["outcomes"].get("landed", 0)}
               for kind, cell in inside.items()}
    outcomes = Counter()
    for cell in inside.values():
        outcomes.update(cell["outcomes"])
    sentences = sum(cell["sentences"] for cell in inside.values())
    return {"sentences": sentences, "landed": outcomes["landed"], "landed_share": outcomes["landed"] / sentences,
            "by_kind": by_kind, "outcomes": dict(outcomes), "epochs": len(history["epochs"]),
            "best_epoch": history["best_epoch"], "max_epochs": config["train_config"]["max_epochs"],
            "patience": config["train_config"]["patience"], "variant": config["model_config"]["variant"],
            "d_model": config["model_config"]["d_model"]}


def cv(directory: Path) -> dict:
    """Every fold of one arm, and the pooled share over the folds that have a readout."""
    folds = {airport: fold(directory, airport) for airport in AIRPORTS}
    done = [f for f in folds.values() if f is not None]
    config = json.loads((directory / AIRPORTS[0] / "config.json").read_text())
    return {"directory": str(directory.relative_to(ROOT)), "labels": Path(config["instructions"]).name,
            "executor": Path(config["executor"]).name, "folds": folds,
            "folds_done": [a for a, f in folds.items() if f is not None], "pooled": pooled(done)}


def pooled(folds: list[dict]) -> dict:
    """The landed share over the given folds' sentences."""
    landed, sentences = sum(f["landed"] for f in folds), sum(f["sentences"] for f in folds)
    return {"sentences": sentences, "landed": landed, "landed_share": landed / sentences}


def selection_totals(readout: dict) -> dict:
    """A stage D selection readout over every airport and span: commanded aircraft, landed and lost separation."""
    outcomes, aircraft, windows = Counter(), 0, 0
    for airport in AIRPORTS:
        for span, cell in readout[airport].items():
            if span in ("all", "reward_mean"):
                continue
            outcomes.update(cell["all"]["outcomes"])
            aircraft += cell["all"]["aircraft"]
            windows += cell["all"]["windows"]
    return {"windows": windows, "aircraft": aircraft, "landed": outcomes["landed"],
            "lost_separation": outcomes["lost_separation"], "landed_share": outcomes["landed"] / aircraft,
            "lost_separation_share": outcomes["lost_separation"] / aircraft}


def campaign_rounds(name: str, rounds: range) -> dict:
    """Each round's selection readout of a stage D campaign, and the mean of the shares over the rounds."""
    each = {}
    for r in rounds:
        record = json.loads((MULTI / name / f"round_{r}" / "round.json").read_text())
        each[r] = selection_totals(record["selection_readout"])
    n = len(each)
    return {"directory": str((MULTI / name).relative_to(ROOT)), "rounds": each,
            "mean_landed_share": sum(v["landed_share"] for v in each.values()) / n,
            "mean_lost_separation_share": sum(v["lost_separation_share"] for v in each.values()) / n}


def main() -> None:
    steps = []
    for key, directory, change in STEPS:
        steps.append({"key": key, "change": change, **cv(PRIOR / directory)})
    common = [a for a in AIRPORTS if all(a in step["folds_done"] for step in steps)]
    for step in steps:
        step["pooled_common"] = {"folds": common, **pooled([step["folds"][a] for a in common])}
    repeat = {"key": REPEAT[0], **cv(PRIOR / REPEAT[1])}
    repeat["pooled_common"] = {"folds": repeat["folds_done"],
                               **pooled([repeat["folds"][a] for a in repeat["folds_done"]])}
    repeat["last_step_on_these_folds"] = {"folds": repeat["folds_done"],
                                         **pooled([steps[-1]["folds"][a] for a in repeat["folds_done"]])}

    choice_file = PRIOR / "prior_b21_20261014" / "choice_configuration.json"
    choice = json.loads(choice_file.read_text())
    arms = {}
    for arm in ARMS:
        arms[arm] = {**cv(PRIOR / "prior_b21_20261014" / arm), "held_out_loss": choice["arms"][arm]["score"],
                     "held_out_loss_by_fold": choice["arms"][arm]["folds"],
                     "parameters": choice["arms"][arm]["parameters"]}
    configurations = {"choice_file": str(choice_file.relative_to(ROOT)), "seed_scale": choice["seed_scale"],
                      "within": choice["within"], "chosen": choice["chosen"], "arms": arms}

    diagnose_dir = MULTI / "diagnose_d235_r27_20261022"
    diagnose = json.loads((diagnose_dir / "summary.json").read_text())
    diagnose_config = json.loads((diagnose_dir / "config.json").read_text())
    traffic = {"directory": str(diagnose_dir.relative_to(ROOT)), "round": diagnose_config["round"],
               "start": diagnose_config["start"], "bootstrap": diagnose_config["bootstrap"],
               "reads": {name: read["all"] for name, read in diagnose["reads"].items()},
               "differences": {name: diff["all"] for name, diff in diagnose["differences"].items()}}
    start_file = MULTI / "multi_d232_grpo_spread_20261018_start" / "start_read.json"
    start_read = json.loads(start_file.read_text())
    joint = {"without": campaign_rounds("multi_d234_conflict_credit_20261019", range(6)),
             "with": campaign_rounds("multi_d242_v2_control_20261022", range(6)),
             "start": {"file": str(start_file.relative_to(ROOT)),
                       **selection_totals(start_read["readout"])},
             "round0_check": (MULTI / "multi_d242_20261022.run" / "round0_check.txt").read_text().strip()}

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"prior_cv_steps": {"steps": steps, "repeat_of_last_step": repeat},
                               "prior_cv_configurations": configurations,
                               "multi_modules": {"traffic": traffic, "joint": joint}}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
