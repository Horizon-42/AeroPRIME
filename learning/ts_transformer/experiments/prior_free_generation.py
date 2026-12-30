"""Free generation: the prior speaks, the executor flies, the landing judge decides.

The prior (Tier-1) draws instructions from its policy, the executor (Tier-2) flies them, and the landing judge gives
each flight's outcome. `speak_and_fly` flies a batch of flights started at their first generated step through the
start of a closed loop (`autopilot.start`), in the step of a speaker's closed loop (`speaking_loop`: the observed
history, then at each instruction step (Δ row) the inputs from the flown states, the speaker under its feasibility masks
and the limit of at most 2 go-arounds, then the executor's step). Each flight uses its own uniform random numbers
(`flight_numbers`) and flies to its end; its outcome is that of the landing judge (`Loop.outcome`).
The mask contract (`vocabulary.masks.contracts`, ``--masks``) is `DEFAULT_CONTRACT` for the base, a round's
campaign's for a round, the one named in its place; ``config.json`` records its name (``mask_contract``).

A ROUND OF STAGE D speaks instead of the base (``--campaign``, ``--round``; the user, 2026-11-16: D309 r10 on the 1000
test flights the baselines read): the round's model (`multi_round.round_model`, checked against its campaign) on the
flights the base's selection keeps, drawn as for the base (the same flights at the same seed); the artefact is the
campaign's or a test artefact opened from it, the executor spec the campaign's; never val (`campaign_validation` reads
a round's val). Its test read is the round's checkpoint's, reader ``campaign_free_generation`` (under a mask contract other
than the campaign's ``campaign_free_generation_<its name>``).
The runner imports nothing else of `autopilot/` (`tests/test_architecture.py`).

Design: prior.md §7, §12 (D68, D70, D75, D96, D106, D119, D128); vocabulary.md §6 (D67, D69, D73, D74, D82, D111);
outline.md (D85).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ts_transformer.campaign.free_generation import (FREE_GENERATION_SCHEMA, TEMPERATURE, altitude_misses, draw_inside,
                                                      first_miss, readout, speak_and_fly)
from ts_transformer.autopilot.closed_loop import open_closed_loop
from ts_transformer.autopilot.start import start_moved
from traffic_scene.grid import interval_rows
from traffic_windows.motion import NO_MOVE
from ts_transformer.campaign.speaking_loop import Generated, flight_numbers
from labeller.test_reads import claim_test_read, spend_test_read
from labeller.artefact import closed_loop_sentences, load_spec, opened_from, signals_flights
from labeller.faults import faulty_flights
from vocabulary.words import COLUMNS
from io_utils import file_sha256, utc_now, write_json_atomic
from ts_transformer.campaign.gate import wait_for_turn
from ts_transformer.prior.checkpoint import open_prior, open_val_read, readable_identity
from ts_transformer.prior.source import artefact_winds, require_selection_of
from ts_transformer.prior.training_files import CLAIM_READER
from vocabulary.masks.contracts import MaskContract, add_contract_argument, contract_given
from vocabulary.masks.procedure import ProcedureMasks
from labeller.procedure import airport_finals
from ts_transformer.prior.selection import SIDES, side
from ts_transformer.prior.speaker import MOST_GO_AROUNDS, NUMBERS_PER_ROW
from ts_transformer.repo_layout import git_state, repo_relative
from data_roots import repo_path


def main(argv: list[str] | None = None) -> int:
    """`python learning/run_ts.py prior_free_generation --prior <a prior_train run> --instructions <artefact> --executor <spec>
    --split select --airports KSJC --out <a new directory>`: free generation of a prior at the airports given (a fold's
    held-out airport, or every airport of the base) on a split's flights: ``--per-airport`` flights inside the prior's
    selection drawn at random (seed; an airport with fewer is refused, `draw_inside`), each spoken ``--samples`` times.
    Writes into ``--out`` (new, never over an existing one; a clean tree unless ``--smoke``): ``config.json``,
    ``sentences.jsonl`` (one row a sentence: its flight, sample, the judge's outcome, crossing, the go-arounds and the
    word row of its first missed altitude target, `free_generation.first_miss`), ``sentences.npz`` (the words, the states, the probability and permission of "go-around" and the rows on
    the final, each sentence's by its offsets) and ``readout.json`` (`readout`, all samples together, by
    `selection.SIDES`: every flight drawn is inside, the outside sides are empty).

    ``--gate`` (a campaign's step started early, `prior_campaign`): the options first, then the step waits
    for its turn (`campaign.gate.wait_for_turn`) before it reads the prior run, the val read's lock or the output."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--prior", type=Path, help="a prior_train run's directory")
    parser.add_argument("--campaign", type=Path, help="a stage D campaign's directory (with --round), instead of --prior")
    parser.add_argument("--round", type=int, help="the campaign's round whose model speaks")
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True, help="the directory of the artefact's executor spec")
    parser.add_argument("--split", required=True, choices=("train", "select", "val", "test"),
                        help="a fold reads select (its held-out airport), the base its one val readout; test: a test "
                             "artefact's, read once a model (`labeller.test_reads`)")
    parser.add_argument("--airports", nargs="+", default=None, help="the airports spoken at (default: every one)")
    parser.add_argument("--per-airport", type=int, default=200)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--chunk", type=int, default=400, help="flights flown in one loop")
    add_contract_argument(parser, reader=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    parser.add_argument("--gate", action="store_true",
                        help="wait for a line `go` on stdin before the prior run is read (a campaign's step started early)")
    args = parser.parse_args(argv)
    if (args.prior is None) == (args.campaign is None):
        parser.error("either --prior or --campaign")
    if (args.campaign is None) != (args.round is None):
        parser.error("--round goes with --campaign, and only with it")
    if args.campaign is not None and args.split == "val":
        parser.error("a round's val days are read by campaign_validation")
    instructions, executor_dir, out = repo_path(args.instructions), repo_path(args.executor), repo_path(args.out)
    round_ = None if args.campaign is None else campaign_round(repo_path(args.campaign), args.round, instructions,
                                                                executor_dir, args, parser)
    prior_dir = repo_path(args.prior) if round_ is None else round_.prior_dir
    masks = contract_given(args) if round_ is None else round_.masks
    small = [name for name in ("per_airport", "samples", "chunk") if getattr(args, name) < 1]
    if small:                                   # options are checked before the val read is claimed
        parser.error(f"--{small[0].replace('_', '-')} is at least 1")
    if args.seed < 0:
        parser.error(f"--seed is not negative, got {args.seed}")
    if args.airports is not None and len(set(args.airports)) != len(args.airports):
        parser.error(f"--airports names an airport twice: {args.airports}")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a readout that is not a smoke needs a clean tree")
    open_closed_loop(instructions, executor_dir)
    wait_for_turn(args.gate)
    # the lock of the val read: taken before the output is looked at, and kept to the end
    if not (prior_dir / "config.json").is_file():
        parser.error(f"{prior_dir} is no prior_train run (no config.json)")
    val_read = open_val_read(prior_dir, CLAIM_READER, out, args.split)
    device = torch.device(args.device)

    prior = open_prior(prior_dir, instructions)        # its record, checkpoint and procedure masks
    geometries, interval_s = prior.geometries, prior.interval_s
    selection, checkpoint = prior.selection, prior.checkpoint           # the prior's own selection rule
    model = checkpoint.model.to(device) if round_ is None else round_.model(device, args.smoke)
    model_file = prior_dir / "checkpoint.pt" if round_ is None else round_.checkpoint
    finals = {code: airport_finals(geometry) for code, geometry in geometries.items()}
    spec = load_spec(instructions)
    airports = args.airports or sorted(geometries)
    unknown = sorted(set(airports) - set(geometries))
    if unknown:                                 # an option is checked before the val read is claimed
        parser.error(f"airports {unknown} are not the artefact's {sorted(geometries)}")
    if args.split == "val":                     # the base model's one validation readout: never a smoke, read once
        if args.smoke or checkpoint.run["held_out"] is not None or checkpoint.run["sample"] is not None:
            parser.error("the validation days are read only by the base's formal readout (D85)")
        val_read.claim({                                          # what decides the read
            "airports": airports, "per_airport": args.per_airport, "samples": args.samples, "seed": args.seed,
            "chunk": args.chunk, "device": str(device), "temperature": TEMPERATURE, "most_go_arounds": MOST_GO_AROUNDS,
            "mask_contract": masks.name})
        require_selection_of(instructions, interval_s, checkpoint.identity, args.split)
    test_claim = None
    if args.split == "test":                    # the test days: read once a model, never a smoke (the user, 2026-11-07)
        if args.smoke or checkpoint.run["held_out"] is not None or checkpoint.run["sample"] is not None:
            parser.error("the test days are read only by a base model's or a formal campaign's formal readout")
        test_claim = claim_test_read(
            instructions, model_file, "prior_free_generation" if round_ is None else round_.reader, out, {
                "airports": airports, "per_airport": args.per_airport, "samples": args.samples, "seed": args.seed,
                "chunk": args.chunk, "device": str(device), "temperature": TEMPERATURE,
                "most_go_arounds": MOST_GO_AROUNDS, "mask_contract": masks.name})
    sentences = closed_loop_sentences(instructions, args.split, interval_s, spec)
    flights = signals_flights(instructions, args.split)
    # withheld from the model, read for the readout: each flight's stratum and stored outcome
    strata = {i: sentence.withheld.stratum for i, sentence in sentences.items()}
    empty = sorted(set(airports) - {flights[i]["airport"] for i in sentences})
    if empty:
        parser.error(f"airports {empty} have no closed-loop sentence in {args.split}")
    faulty = faulty_flights(instructions, args.split)
    sides = {i: side(selection, sentence.withheld.outcome, i in faulty) for i, sentence in sentences.items()}
    try:
        drawn = draw_inside(sentences, sides, flights, airports, args.per_airport, args.seed)
    except ValueError as error:
        parser.error(str(error))

    winds = artefact_winds(instructions, spec, model.config.variant)
    generated: list[tuple[int, Generated]] = []
    for sample in range(args.samples):
        for begin in range(0, len(drawn), args.chunk):
            chunk = drawn[begin: begin + args.chunk]
            # the start's own observed rows (`NO_MOVE`: the stored sentence's, bit for bit) are what the speaker reads
            loop, order, observed = start_moved(instructions, args.split, interval_s, {i: sentences[i] for i in chunk},
                                                executor_dir, {i: NO_MOVE for i in chunk},
                                                most_go_arounds=MOST_GO_AROUNDS, device=device,
                                                variation=None if round_ is None else round_.settings.executor_variation)
            generated += [(sample, g) for g in speak_and_fly(
                model, loop, order, sentences, observed, dict(enumerate(flights)), geometries, finals, loop.words,
                interval_s=interval_s, variant=model.config.variant,
                numbers=[flight_numbers(args.seed, sample, i) for i in order], device=device,
                temperature=TEMPERATURE, masks=masks, winds=winds)]
            print(f"sample {sample}: {begin + len(chunk)} of {len(drawn)} flights", flush=True)

    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": FREE_GENERATION_SCHEMA,
        "written_utc": utc_now(), "prior": str(prior_dir), "prior_run": checkpoint.run,
        "checkpoint_sha256": file_sha256(model_file), "identity": readable_identity(checkpoint.identity),
        **({} if round_ is None else {"campaign": repo_relative(round_.campaign), "round": args.round}),
        "instructions": str(instructions), "executor": str(executor_dir),
        "split": args.split, "row_interval_s": interval_s, "selection": selection, "airports": airports,
        "per_airport": args.per_airport,
        "samples": args.samples, "seed": args.seed, "chunk": args.chunk, "temperature": TEMPERATURE, "drawn": len(drawn),
        "drawn_from": "the flights inside the selection",
        "numbers": "each flight's own: numpy default_rng([seed, sample, its place in the split's signals]), "
                   f"{NUMBERS_PER_ROW} uniform numbers a row said (D96)",
        "mask_contract": masks.name, "most_go_arounds": MOST_GO_AROUNDS,
        "git": git, "smoke": args.smoke,
        "device": str(device)})
    every = interval_rows(interval_s, spec.step_s)
    with open(out / "sentences.jsonl", "w", encoding="utf-8") as rows:
        for sample, g in generated:
            misses = altitude_misses(g.words, g.positions, g.states, loop.words, sentences[g.index].rows.start, every,
                                     geometries[flights[g.index]["airport"]].elevation_m)
            rows.write(json.dumps({"index": g.index, "dataset_id": flights[g.index]["dataset_id"],
                                   "airport": flights[g.index]["airport"], "stratum": strata[g.index], "sample": sample,
                                   "outcome": g.outcome, "crossing": g.crossing, "timed_out": g.timed_out,
                                   "go_arounds": g.go_arounds, "rows": len(g.words),
                                   "altitude_target_missed_row": first_miss(misses)}) + "\n")

    def offsets(items):
        return np.concatenate(([0], np.cumsum([len(item) for item in items]))).astype(np.int64)

    sentences_only = [g for _, g in generated]
    np.savez_compressed(
        out / "sentences.npz", schema=np.array(FREE_GENERATION_SCHEMA), index=np.array([g.index for g in sentences_only]),
        sample=np.array([s for s, _ in generated]), offsets=offsets([g.words for g in sentences_only]),
        words=np.concatenate([g.words for g in sentences_only]),
        positions=np.concatenate([g.positions for g in sentences_only]),
        word_probability=np.concatenate([g.word_probability for g in sentences_only]),
        truncated_mass=np.concatenate([g.truncated_mass for g in sentences_only]),
        go_around_probability=np.concatenate([g.go_around_probability for g in sentences_only]),
        go_around_permitted=np.concatenate([g.go_around_permitted for g in sentences_only]),
        on_final=np.concatenate([g.on_final for g in sentences_only]),
        state_offsets=offsets([g.states for g in sentences_only]),
        states=np.concatenate([g.states for g in sentences_only]),
        **{f"blocked_{COLUMNS[c]}": np.concatenate([g.blocked[c] for g in sentences_only]) for c in ProcedureMasks.columns})
    # every flight drawn is inside the selection; the readout keeps its sides (`selection.SIDES`), the outside ones empty
    airports_of = {i: flights[i]["airport"] for i in drawn}
    labelled = {i: sentences[i] for i in drawn}
    write_json_atomic(out / "readout.json", {"selection": selection, **{
        name: readout([g for g in sentences_only if sides[g.index] == name], airports_of, strata, labelled,
                      loop.words, every, geometries)
        for name in SIDES}})
    val_read.spend()                                                       # its readout written: the read is spent
    if test_claim is not None:
        spend_test_read(test_claim)
    print(json.dumps({"out": str(out), "sentences": len(generated)}))
    return 0


@dataclass(frozen=True)
class CampaignRound:
    """A round of a stage D campaign that speaks instead of the base (module docstring): its campaign, its round, its
    checkpoint, its base's run (``prior_dir``), the mask groups it speaks under and its test reader; the opened context's
    inputs (``inputs``: the campaign's, as this checkout reads them)."""

    campaign: Path
    round: int
    checkpoint: Path
    prior_dir: Path
    masks: MaskContract
    reader: str
    instructions: Path
    executor: Path
    inputs: dict[str, Any]
    settings: Any

    def model(self, device: torch.device, smoke: bool) -> Any:
        """The round's model on ``device``, in eval mode, checked against its campaign (`multi_round.round_model`)."""
        from ts_transformer.campaign.multi_round import round_model
        from ts_transformer.campaign.round_settings import CampaignPaths, open_context
        paths = replace(CampaignPaths.of(self.inputs), instructions=self.instructions,
                        executor=self.executor)          # the read's artefact (a test one with --test)
        context = open_context(paths, device, formal=not smoke, masks=self.masks,
                               recorded_losses=self.settings.recorded_losses,
                               data=False, splits=())
        return round_model(context, self.settings, self.campaign, self.round)


def campaign_round(campaign: Path, round_: int, instructions: Path, executor: Path, args: argparse.Namespace,
                   parser: argparse.ArgumentParser) -> CampaignRound:
    """The round ``round_`` of the stage D campaign ``campaign`` (module docstring), refused by name unless the campaign
    holds its checkpoint, ``instructions`` is its artefact or a test artefact opened from it, ``executor`` is its
    executor spec, and the mask contract ``--masks`` names (`contract_given`, on the campaign's) differs from the
    campaign's when one is named."""
    from ts_transformer.campaign.multi_round import of_stage_d
    from ts_transformer.campaign.multi_settings import multi_settings_of
    from ts_transformer.campaign.round_loop import inputs_here, round_done
    if not of_stage_d(campaign):
        parser.error(f"{campaign} is no campaign of stage D")
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    settings, inputs = multi_settings_of(record), inputs_here(record["inputs"])
    if not round_done(campaign, round_):                         # the round read, not the rounds before it
        parser.error(f"{campaign} holds no checkpoint of round {round_}")
    if record["inputs"]["smoke"]:
        parser.error(f"{campaign} is a smoke campaign")
    development = Path(inputs["instructions"])
    if instructions != development and opened_from(instructions) != development:
        parser.error(f"{instructions} is neither the campaign's artefact {development} nor a test artefact opened from it")
    if executor != Path(inputs["executor"]):
        parser.error(f"{executor} is not the campaign's executor spec {inputs['executor']}")
    masks = contract_given(args, settings.masks)
    if args.masks is not None and masks == settings.masks:
        parser.error(f"the mask contract named is the campaign's own ({masks.name}): leave the option out")
    return CampaignRound(campaign=campaign, round=round_, checkpoint=campaign / f"round_{round_}" / "checkpoint.pt",
                         prior_dir=Path(inputs["prior"]), masks=masks,
                         reader="campaign_free_generation" + ("" if masks == settings.masks else f"_{masks.name}"),
                         instructions=instructions, executor=executor, inputs=inputs, settings=settings)


if __name__ == "__main__":
    raise SystemExit(main())
