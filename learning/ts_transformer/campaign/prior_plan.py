"""Stage B's campaign (the pre-training of the prior): its steps (the folds, the choice of a configuration, the base
model and its readouts), each a child process; the behaviour check and the conformance checks run once, at the
campaign's start or resume (`open_campaign`); resumable; the record and the hold that a
step's claim takes.

The steps run one at a time, in order. While one step runs, up to `AHEAD` later steps that may start early (a fold's
training run, a fold's free generation) are started and wait for their turn, so that their CPU work runs while a
training run holds the GPU.

Design: outline.md §3.1 (D85); prior.md §4, §5, §7 (D68, D108, D119, D128).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from ts_transformer.campaign.free_generation import TEMPERATURE
from ts_transformer.campaign.prior_choice import (
    CAMPAIGN_SCHEMA, CHOICE, CONFIGURATIONS, SECOND_SEED, SELECTION, VARIANT, arm_name,
)
from labeller.artefact import load_candidates
from io_utils import utc_now, write_json_atomic
from ts_transformer.campaign.gate import GO
from ts_transformer.prior.checkpoint import settle_written_claim
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from ts_transformer.prior.training_files import CLAIM_READER
from ts_transformer.repo_layout import REPO_ROOT


#: The two seeds of the configuration comparison (the second sets the seed scale of step 2).
SEEDS = (1337, 2024)


#: The configurations (`prior_select.CONFIGURATIONS`) as `prior_train`'s flags of the same names.
CONFIGURATION_FLAGS = {name: tuple(item for key, value in values.items()
                                   for item in (f"--{key.replace('_', '-')}", str(value)))
                       for name, values in CONFIGURATIONS.items()}


#: The free generation of a fold at its held-out airport (200 flights × 2 samples) and of the base on the val days.
FREE_GENERATION = {"per_airport": 200, "samples": 2, "seed": 1337, "chunk": 400}


#: A smoke campaign's free generation: flights of each airport.
SMOKE_FLIGHTS = 5


#: How many steps after the running one are started early (module docstring): a fold's free generation and the next
#: fold's training run make their CPU work while a training run holds the GPU.
AHEAD = 2


#: The readers of the val days: each claims the base's one val read under its runner's name.
VAL_READERS = ("prior_validation", CLAIM_READER)


class Step(NamedTuple):
    name: str                   # its directory's (or file's) name in the campaign, and its log's
    runner: str                 # `learning/run_ts.py`'s runner
    argv: tuple[str, ...]
    out: Path                   # what it writes: a directory, or a file of the campaign
    done: Path                  # its last file: the step is done when this exists
    early: bool = False         # may start early, before its turn (module docstring): it takes ``--gate``


def smoke_flags(record: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """A smoke campaign's flags of `prior_train` and of the readouts, and its flights of a free generation."""
    if record["smoke"] is None:
        return (), (), FREE_GENERATION["per_airport"]
    return ("--sample", str(record["smoke"]["sample"])), ("--smoke",), SMOKE_FLIGHTS


def fold_steps(campaign: Path, record: dict[str, Any], configuration: str, seed: int, device: str) -> list[Step]:
    """One arm's 5 folds, each its training run then its free generation at its held-out airport."""
    arm = arm_name(configuration, VARIANT, seed)
    common = ("--instructions", record["instructions"], "--executor", record["executor"])
    sample, smoke, flights = smoke_flags(record)
    out = []
    for airport in record["airports"]:
        run = campaign / arm / airport
        out.append(Step(f"{arm}/{airport}", "prior_train",
                        (*common, "--row-interval-s", f"{record['row_interval_s']:g}", "--variant", VARIANT,
                         "--selection", SELECTION, "--held-out", airport, "--seed", str(seed), "--device", device,
                         *CONFIGURATION_FLAGS[configuration], *sample, "--out", str(run)),
                        run, run / "held_out.json", early=True))
        generation = run / "free_generation"
        out.append(Step(f"{arm}/{airport}/free_generation", "prior_free_generation",
                        ("--prior", str(run), *common, "--split", "select", "--airports", airport,
                         "--per-airport", str(flights), "--samples", str(FREE_GENERATION["samples"]),
                         "--seed", str(FREE_GENERATION["seed"]), "--chunk", str(FREE_GENERATION["chunk"]),
                         "--device", device, *smoke, "--out", str(generation)),
                        generation, generation / "readout.json", early=True))
    return out


def plan(campaign: Path, record: dict[str, Any], device: str) -> list[Step]:
    """Every step the campaign holds so far (module docstring), in order: the steps after the choice only once it is
    made."""
    first, second = record["seeds"]
    steps = [step for c in CHOICE for step in fold_steps(campaign, record, c, first, device)]
    steps += fold_steps(campaign, record, SECOND_SEED, second, device)
    choice = campaign / "choice_configuration.json"
    steps.append(Step("choice_configuration", "prior_select", ("--campaign", str(campaign)), choice, choice))
    if not choice.exists():
        return steps
    configuration = json.loads(choice.read_text(encoding="utf-8"))["chosen"]
    common = ("--instructions", record["instructions"], "--executor", record["executor"])
    sample, smoke, flights = smoke_flags(record)
    base = campaign / "base"
    steps.append(Step("base/run", "prior_train",
                      (*common, "--row-interval-s", f"{record['row_interval_s']:g}", "--variant", VARIANT,
                       "--selection", SELECTION, "--seed", str(first), "--device", device,
                       *CONFIGURATION_FLAGS[configuration], *sample, "--out", str(base / "run")),
                      base / "run", base / "run" / "procedure_masks.json"))       # `prior_train`'s last file
    # the base's one validation readout reads the val days; a smoke never does: it reads the select days
    split = "select" if smoke else "val"
    steps.append(Step("base/validation", "prior_validation",
                      ("--prior", str(base / "run"), *common, "--split", split, "--device", device, *smoke,
                       "--out", str(base / "validation")),
                      base / "validation", base / "validation" / "readout.json"))
    steps.append(Step("base/free_generation", "prior_free_generation",
                      ("--prior", str(base / "run"), *common, "--split", split,
                       "--per-airport", str(flights), "--samples", str(FREE_GENERATION["samples"]),
                       "--seed", str(FREE_GENERATION["seed"]), "--chunk", str(FREE_GENERATION["chunk"]),
                       "--device", device, *smoke, "--out", str(base / "free_generation")),
                      base / "free_generation", base / "free_generation" / "readout.json"))
    return steps


class Child:
    """A step's process (`python learning/run_ts.py <runner> <argv>` from the repository, its output into its log). A step
    started early takes ``--gate`` and waits on its stdin for `GO` (`go`); a step started at its turn goes on at
    once."""

    def __init__(self, step: Step, log: Path, early: bool):
        self.stream = open(log, "w", encoding="utf-8")
        argv = (*step.argv, "--gate") if early else step.argv
        self.process = subprocess.Popen([sys.executable, str(REPO_ROOT / "learning/run_ts.py"), step.runner, *argv],
                                        cwd=REPO_ROOT, stdout=self.stream, stderr=subprocess.STDOUT, text=True,
                                        stdin=subprocess.PIPE if early else subprocess.DEVNULL)
        self.pid = self.process.pid

    def go(self) -> None:
        """Its turn: `GO` to a step started early. A step that has already stopped (an error in its CPU work) gives its
        exit code to `wait`."""
        if self.process.stdin is None:
            return
        try:
            self.process.stdin.write(GO + "\n")
            self.process.stdin.close()
        except BrokenPipeError:
            pass

    def wait(self) -> int:
        try:
            return self.process.wait()
        finally:
            self.stop()

    def stop(self) -> None:
        """Stops the process if it still runs (a stopped campaign never leaves a step running alone); again, nothing."""
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.stream.close()


def alive_step(running: dict[str, Any] | None) -> bool:
    """Whether the child a campaign recorded as running is a live `learning/run_ts.py` process (a killed campaign's child)."""
    if running is None:
        return False
    cmdline = Path(f"/proc/{running['pid']}/cmdline")
    return cmdline.exists() and b"learning/run_ts.py" in cmdline.read_bytes()


def run_behaviour(instructions: str) -> dict[str, Any]:
    """The behaviour check of the prior's code on the disk now (`prior_behaviour`, its own process: not the code this
    process loaded): its answer; a check that fails stops the campaign with its error."""
    done = subprocess.run([sys.executable, str(REPO_ROOT / "learning/run_ts.py"), "prior_behaviour", "--instructions",
                           instructions], cwd=REPO_ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"the behaviour check failed (exit {done.returncode}):\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def run_conformance(instructions: str, executor: str) -> None:
    """The conformance checks of the code on the disk now (`conformance`, its own process: the labeller's, the
    executor's and the closed loop's on the campaign's artefact and spec); a check that fails stops the campaign. Its
    children run none (the user, 2026-11-16)."""
    done = subprocess.run([sys.executable, str(REPO_ROOT / "learning/run_ts.py"), "conformance", "--instructions",
                           instructions, "--executor", executor], cwd=REPO_ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"the conformance checks failed (exit {done.returncode}):\n{done.stdout[-2000:]}"
                         f"{done.stderr[-2000:]}")


def settings() -> dict[str, Any]:
    """What the campaign's code decides of its steps beside the prior's code: the seeds, the selection, the variant,
    each configuration's flags, the free generation of a fold and of a smoke, free generation's temperature and bound
    of go-arounds (at most 2 a flight). The behaviour check's process gives them as the code on the disk sets them."""
    return {"seeds": list(SEEDS), "selection": SELECTION, "variant": VARIANT,
            "configurations": {name: list(flags) for name, flags in CONFIGURATION_FLAGS.items()},
            "free_generation": FREE_GENERATION, "smoke_flights": SMOKE_FLIGHTS, "temperature": TEMPERATURE,
            "most_go_arounds": MOST_GO_AROUNDS}


def require_settings(campaign: Path, answer: dict[str, Any], given_by: str) -> None:
    """The settings of ``answer`` (a behaviour check's: ``given_by`` says whose, the code on the disk's now or the
    campaign's start record) are those this process plans with."""
    there, here = answer["settings"], settings()
    if there != here:
        differ = sorted(key for key in set(there) | set(here)
                        if key not in there or key not in here or there[key] != here[key])
        raise SystemExit(f"{campaign}: {given_by} sets {differ} otherwise than this campaign's process "
                         f"({ {k: (there.get(k), here.get(k)) for k in differ} }); stopped")


def open_campaign(campaign: Path, instructions: Path, executor: Path, interval_s: float, git: dict[str, Any],
                  smoke: int | None = None, behaviour: Callable[[str], dict[str, Any]] = run_behaviour,
                  conformance: Callable[[str, str], None] = run_conformance, schema: str = CAMPAIGN_SCHEMA,
                  own_inputs: Mapping[str, Any] = MappingProxyType({})
                  ) -> dict[str, Any]:
    """The campaign's record of the format ``schema``: written at its start with the answer of the behaviour check
    (``behaviour``), or read again on a resume and refused unless it is of the same inputs, the same smoke and the same
    ``own_inputs`` (a campaign kind's own inputs: `prior_sizes`'s configurations), no step of it still runs and the
    behaviour check of the code on the disk now gives the recorded answer. The behaviour check and the conformance
    checks (``conformance``) run here, once a process (the user, 2026-11-16: the code of a campaign on a clean checkout
    does not change between its steps; its children run no check)."""
    record = {"instructions": str(instructions), "executor": str(executor), "row_interval_s": interval_s,
              "smoke": None if smoke is None else {"sample": smoke, "flights": SMOKE_FLIGHTS}, **own_inputs}
    path = campaign / "campaign.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["schema"] != schema:
            raise SystemExit(f"{campaign} is a {stored['schema']} campaign, not {schema}")
        changed = sorted(k for k, v in record.items() if stored[k] != v)
        if changed:
            raise SystemExit(f"{campaign}: started with other {changed}; a campaign is resumed with its own inputs")
        require_settings(campaign, stored["behaviour"], "the campaign's start record")
        if alive_step(stored["running"]):
            raise SystemExit(f"{campaign}: its step {stored['running']['step']} still runs as PID "
                             f"{stored['running']['pid']}; stop it first")
        require_same_behaviour(behaviour(stored["instructions"]), stored["behaviour"], "on this resume")
        conformance(stored["instructions"], stored["executor"])
        return stored
    if campaign.exists() and any(campaign.iterdir()):
        raise SystemExit(f"{campaign} exists and is no campaign")
    campaign.mkdir(parents=True, exist_ok=True)
    answer = behaviour(str(instructions))
    require_settings(campaign, answer, "the code on the disk")
    conformance(str(instructions), str(executor))
    record = {"schema": schema, "written_utc": utc_now(), **record, "git": git,
              "airports": sorted(load_candidates(instructions)), "seeds": list(SEEDS), "behaviour": answer,
              "steps": [], "aborted": [], "running": None}
    write_json_atomic(path, record)
    return record


def require_same_behaviour(answer: dict[str, Any], stored: dict[str, Any], when: str) -> None:
    """Stop by name unless the behaviour check's ``answer`` is the campaign's recorded one (``stored``)."""
    if answer != stored:
        differ = sorted(key for key in set(answer) | set(stored)
                        if key not in answer or key not in stored or answer[key] != stored[key])
        raise SystemExit(f"{when}: the prior's code behaves otherwise than at the campaign's start "
                         f"({differ} differ on the fixed inputs of `prior_behaviour`, D108); stopped")


def settle_val_steps(campaign: Path, record: dict[str, Any], steps: Sequence[Step]) -> None:
    """A formal campaign's done steps of the base's val readers (`VAL_READERS`): a claim left unmarked by a step
    killed between its readout and the mark is marked spent (`checkpoint.settle_written_claim`) — a done step is
    never run again."""
    if record["smoke"] is not None:
        return
    for step in steps:
        if step.runner in VAL_READERS and step.name.startswith("base/") and step.done.exists():
            settle_written_claim(campaign / "base" / "run", step.runner, step.out)


def run_campaign(campaign: Path, record: dict[str, Any], device: str,
                 start: Callable[[Step, Path, bool], Any], log: Callable[[str], None],
                 tree: Callable[[], dict[str, Any]],
                 steps_of: Callable[[Path, dict[str, Any], str], list[Step]] = plan) -> None:
    """Every step not yet done, in order (module docstring); the plan (``steps_of``: this campaign's `plan`, or
    another campaign kind's) read again after each step (a choice adds the steps after it). ``start(step, log, early)``
    starts a step's process (`Child`). Before a step starts, at its turn or
    early, the tree (``tree``: `git_state`) must be clean unless a smoke; the step's commit is recorded (the behaviour
    check ran once, in `open_campaign`). Stops at the first step that fails, naming its
    log, and stops every step it started."""
    (campaign / "logs").mkdir(exist_ok=True)
    early: dict[str, Any] = {}                    # the steps started early, by name, each waiting for its turn
    children: list[Any] = []                      # every step this call started: none runs on after it

    def save() -> None:
        write_json_atomic(campaign / "campaign.json", record)

    def logfile(step: Step) -> Path:
        return campaign / "logs" / f"{step.name.replace('/', '__')}.log"

    def launch(step: Step, ahead: bool) -> Any:
        now = tree()
        if now["dirty"] and record["smoke"] is None:
            raise SystemExit(f"the tree has uncommitted changes before {step.name}; a campaign runs on a clean checkout")
        record["steps"].append({"step": step.name, "git": now, "utc": utc_now()})      # information, never compared
        if step.out.exists():                      # left by a crash or a kill: moved aside, recorded, run again
            aside = step.out.with_name(f"{step.out.name}.aborted-{utc_now().replace(':', '')}")
            step.out.rename(aside)
            record["aborted"].append({"step": step.name, "moved_to": str(aside), "utc": utc_now()})
            log(f"{step.name}: an unfinished output moved aside to {aside.name}")
        save()
        if ahead:
            log(f"{step.name}: {step.runner} started early, waits for its turn")
        children.append(start(step, logfile(step), ahead))
        return children[-1]

    try:
        while True:
            steps = steps_of(campaign, record, device)
            settle_val_steps(campaign, record, steps)
            pending = [step for step in steps if not step.done.exists()]
            if not pending:
                break
            step = pending[0]
            child = early.pop(step.name, None) or launch(step, False)
            started = time.perf_counter()
            log(f"{step.name}: {step.runner} ({len(steps) - len(pending) + 1} of {len(steps)} planned so far)")
            record["running"] = {"step": step.name, "pid": child.pid, "utc": utc_now()}
            save()
            child.go()
            for later in pending[1:1 + AHEAD]:
                if later.early and later.name not in early:
                    early[later.name] = launch(later, True)
            code = child.wait()
            record["running"] = None
            save()
            if code != 0 or not step.done.exists():
                raise SystemExit(f"{step.name} failed (exit {code}); its log: {logfile(step)}")
            log(f"{step.name}: done in {time.perf_counter() - started:.0f} s")
        log(f"{campaign}: every step done")
    finally:
        for child in children:
            child.stop()


def hold(campaign: Path, parser: argparse.ArgumentParser) -> Any:
    """One process for a campaign: the lock beside its directory, held while the returned file is open (a second
    launch on the directory is refused); a stop (SIGTERM) then unwinds through `run_campaign` and `Child.wait`, which
    stop every step's child."""
    campaign.parent.mkdir(parents=True, exist_ok=True)
    lock = open(campaign.parent / f".{campaign.name}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"{campaign} is run by another process")
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(f"stopped (signal {signum})"))
    return lock
