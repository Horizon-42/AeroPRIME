/**
 * trainingWindowSample.ts
 * -----------------------
 * The Training view's data contract for STAGE C of the two-tier model: the airport's index of WINDOW sets and one set's
 * windows of recorded traffic. Written by `ts_transformer/campaign/window_training_export.py` (the files:
 * `ts_transformer/post/training_files.py`); design: post-training §8 C11, outline §6.
 *
 * ONE WINDOW FORMAT FOR STAGES C AND D (frontend D156, §5.7): a window holds a LIST of commanded aircraft — stage C's
 * windows one, stage D's several — in the order they join it. A set's `flights` are stage A's heads of the windows'
 * commanded flights (read by stage A's reader: `trainingSample.ts`). A window holds its kind (real, A: one aircraft
 * inserted, D: the aircraft ahead moved, B: the commanded aircraft's start moved) and c (a compressed window's; none in
 * stage C), its commanded aircraft — each its flight (`datasetId`), its join offset from the window's row 0, its move in
 * time, its first predicted step, its start move (window B: `movedStart`, its observed rows to the first predicted step as
 * the start moved them) and, for each round of the campaign, the sentence that round's model said for it, flown (its
 * words, flown track and attitude, its outcome — the judge's, or `TRAINING_LOST_SEPARATION` —, its reward and the row
 * from which it is silent) —, the other aircraft on their records over the window (`traffic`: recorded arrivals and, in a
 * campaign at the level `departures`, recorded departures), and each round's end: its
 * losses of separation, each with its two aircraft, the ones that answer for it, the minimum it broke and whether it
 * costs W.
 *
 * TWO CLOCKS. The window's own times — the traffic, the losses — are seconds from the window's row 0. Each commanded
 * aircraft's are its flight's (from its observed track's row 0, as stage A's views read a flight): `clockS` is its flight
 * time at the window's row 0, so a window time t is the aircraft's t + `clockS` (`onAircraftClock`).
 *
 * THIS FILE COMPUTES NO WORD, NO SEPARATION AND NO REWARD: every number is the exporter's. The reader checks the file's
 * BOOKKEEPING — lengths, rows, that the events are the grid's words, that a round's sentence starts where the flight's
 * closed-loop sentence does, that a loss's aircraft are the window's and an aircraft that ended at a loss answers for one
 * — and places each aircraft's times on its flight's clock.
 *
 * NO COMPATIBILITY. The index and sample schemas and the set kind are pinned below; a file that carries anything else is
 * refused by name. This reader never reads stage A's or stage B's index.
 *
 * SI units only. Heights in the files are MSL; the 3D scene's are ellipsoid heights (each aircraft's own runway's
 * `haeMinusMslM` added once, here).
 */

import { fetchJson } from "../utils/fetchJson";
import { airportTrainingDirectory } from "./airportData";
import { lerpAt } from "../utils/trackSampling";
import { drawnAt } from "./aircraftPose";
import { attempt, parseManifest, Reader, type Parsed } from "./trainingReader";
import { readSetName } from "./trainingSetNames";
import {
  parseBaseModel, parseModelValues, parseStartCampaign, type TrainingBaseModel, type TrainingModelValues,
  type TrainingStartCampaign,
} from "./trainingSettings";
import { parseTrainingProcedure, trainingProcedurePath, type TrainingProcedure } from "./trainingProcedure";
import {
  parseCandidates,
  parseEvents,
  parseFlight,
  parseFlownBlock,
  parseFormats,
  parseGrid,
  parseVocabulary,
  parseWordProbability,
  wordUnreached,
  TRAINING_LOST_SEPARATION,
  TRAINING_OUTCOMES,
  TRAINING_READING_RULE,
  TRAINING_SPLITS,
  type TrainingCandidate,
  type TrainingClosedLoop,
  type TrainingCrossing,
  type TrainingEnvelopes,
  type TrainingEvent,
  type TrainingFlight,
  type TrainingFlownEnd,
  type TrainingSelection,
  type TrainingTrack,
  type TrainingVocabulary,
  type TrainingWordProbability,
} from "./trainingSample";
import { TRAINING_LOSS_KIND_TEXT, type TrainingLossKind } from "./trainingText";

/** MIRROR of the exporter's `INDEX_SCHEMA` (`ts_transformer/post/training_files.py`): the airport's index of window sets,
 *  one format for stages C and D (the stage is the index file's). A name changes with its file's shape, on both sides, in
 *  the same change. */
export const TRAINING_WINDOW_INDEX_SCHEMA = "aeroviz-training-window-index-v5";
/** The stages whose sets are windows (frontend §5.7): one format, the stage the index FILE's. */
export const TRAINING_WINDOW_STAGES = ["C", "D"] as const;
export type TrainingWindowStage = (typeof TRAINING_WINDOW_STAGES)[number];
/** Each stage's index: MIRROR of `post/training_files.INDEX_FILE` (stage C's) and `MULTI_INDEX_FILE` (stage D's). */
export const TRAINING_WINDOW_INDEX_FILES: Record<TrainingWindowStage, string> = {
  C: "index_post_v5.json",
  D: "index_multi_v3.json",
};
/** MIRROR of `training_files.SAMPLE_SCHEMA` (v4: the window format of stages C and D, frontend D156; v5: a cohort drawn
 *  or listed, post-training D176; v6: the vocabulary's `angleLeadS` and `speedLeadS`, a tube's and a speed span's
 *  `firstRow`, executor design D7, D8; v7: the outcomes `landed` / `landing_failed` and the crossing's `evaluation` (the evaluation's landing verdict, the user 2026-10-12) beside its DA check;
 *  from 2026-10-19 each round's sentence's `wordProbability`, absent in a set exported before, `parseWordProbability`; v8:
 *  a listed cohort's `seed` and `notFound`, its windows found by their identity, post-training D176 (3), the user 2026-10-24;
 *  v9: no procedure block — the procedure is the airport's file of every set, `trainingProcedure.ts`, the user 2026-11-14). */
export const TRAINING_WINDOW_SAMPLE_SCHEMA = "aeroviz-training-window-sample-v9";
/** MIRROR of `training_files.EARLIER_SAMPLE_SCHEMAS`: the sets written before the airport's procedure file, still read
 *  (the user, 2026-11-14); they differ only in holding a procedure block of their own, which is not read
 *  (`parseTrainingProcedure`). */
export const TRAINING_WINDOW_EARLIER_SAMPLE_SCHEMAS = ["aeroviz-training-window-sample-v8"] as const;
/** MIRROR of `training_files.SET_KIND`. */
export const TRAINING_WINDOW_SET_KIND = "training-windows";
/** MIRROR of `window_training_export.START`: the round that names the model at the start of the campaign. */
export const TRAINING_WINDOW_START = "start";
/** MIRROR of `traffic_windows.scene`'s window kinds (`REAL`, `INSERTED`, `LEADER_MOVED`, `MOVED_START`, `COMPRESSED`). */
export const TRAINING_WINDOW_KINDS = ["real", "A", "D", "B", "compressed"] as const;
export type TrainingWindowKind = (typeof TRAINING_WINDOW_KINDS)[number];
/** MIRROR of `window_training_export.traffic_payload`'s roles: an aircraft on its record, window A's inserted one, window D's
 *  moved one. */
export const TRAINING_WINDOW_ROLES = ["recorded", "inserted", "moved"] as const;
export type TrainingWindowRole = (typeof TRAINING_WINDOW_ROLES)[number];
/** MIRROR of `window_training_export.DRAWN_KINDS`: a recorded aircraft of the traffic is an arrival or, in a campaign at
 *  the level `departures` (the user, 2026-11-22), a departure. A set written before 2026-11-22 holds no kind: its traffic
 *  reads as not recorded (null) and is drawn as an arrival — the export wrote arrivals only then. */
export const TRAINING_WINDOW_TRAFFIC_KINDS = ["arrival", "departure"] as const;
export type TrainingWindowTrafficKind = (typeof TRAINING_WINDOW_TRAFFIC_KINDS)[number];

/** What the views tell a traffic aircraft by — its colour (`TRAINING_TRAFFIC_CLASS_COLOR`), its name and the counts: its
 *  role, a recorded departure apart (a kind not recorded: an arrival). */
export const TRAINING_TRAFFIC_CLASSES = ["recorded", "departure", "inserted", "moved"] as const;
export type TrainingTrafficClass = (typeof TRAINING_TRAFFIC_CLASSES)[number];

export function trafficClassOf({ kind, role }: TrainingWindowTraffic): TrainingTrafficClass {
  return kind === "departure" ? "departure" : role;
}

/** The settings of the procedure mask group of a set written before the mask contracts (2026-11-21): MIRROR of the
 *  deleted `vocabulary.masks.groups.PROCEDURES` (`vocabulary.masks.contracts.OLD_GROUPS` reads them). */
export const PROCEDURE_MASKS = ["final", "full", "off"] as const;
export type ProcedureMask = (typeof PROCEDURE_MASKS)[number];

/** The mask groups a loop of a set written before the mask contracts spoke under: MIRROR of the deleted
 *  `vocabulary.masks.groups.MaskGroups` record (snake case). */
export interface MaskGroups {
  procedure: ProcedureMask;
  general: boolean;
  goAround: boolean;
  separation: boolean;
}

/** A mask contract by name, or the mask groups of a set written before the contracts. */
export type MaskSetting = string | MaskGroups;

/** A round of a campaign: the model at its start, or the model after a round. */
export type TrainingWindowRound = number | typeof TRAINING_WINDOW_START;

/** The round of another campaign that a campaign starts from (post-training D162): its directory (repository-relative),
 *  the round and the checkpoint's SHA-256. */
export interface TrainingWindowStart {
  campaign: string;
  round: number;
  checkpointSha256: string;
}

export interface TrainingWindowModel {
  campaign: string;
  rounds: TrainingWindowRound[];
  rowIntervalS: number;
  mostGoArounds: number;
  procedureMasks: string;
  /** What the campaign starts from (the set's `model.settings.start`): null for the base (D29), else another campaign's
   *  round (D162). */
  start: TrainingWindowStart | null;
  /** The campaign's compared values (its ``settings`` and ``loss``, `trainingSettings`). */
  values: TrainingModelValues;
  /** The campaign it starts from (null: the base); undefined: a set written before the field (not recorded). */
  startCampaign: TrainingStartCampaign | null | undefined;
  /** The base model under it; undefined: a set written before the field (not recorded). */
  base: TrainingBaseModel | undefined;
  /** The masks the set's models spoke under and those their campaign trained under: a mask contract's name
   *  (`vocabulary.masks.contracts`; `procedureMasks` and `model.settings.mask_contract`), or in a set written before the
   *  contracts its mask groups (`model.masks`, `model.settings.masks`); undefined: a set written before either (not
   *  recorded). */
  masks: { spoken: MaskSetting; trained: MaskSetting } | undefined;
}

/** A set's windows (post-training D176, frontend §5.7): drawn by the export, a window list's, or one case of the case
 *  library (`case_export`, the user 2026-11-22). */
export type TrainingWindowCohort = TrainingWindowDrawn | TrainingWindowListed | TrainingWindowCase;

export interface TrainingWindowDrawn {
  form: "drawn";
  split: string;
  perAirport: number;
  kinds: TrainingWindowKind[];
  seed: number;
  windows: number;
  /** The airport's real windows of the split that do not open inside a loss (D113), and how many were drawn. */
  pool: number;
  real: number;
  /** By kind: the windows a drawn real window admitted none of, or that opened inside a loss. */
  leftOut: Record<string, number>;
  drawnFrom: string;
}

export interface TrainingWindowListed {
  form: "listed";
  split: string;
  /** The window list (repository-relative), its sha256 and the sentence of what chose its windows. */
  list: string;
  sha256: string;
  chose: string;
  /** The list's windows, and this airport's of them (the set's). */
  listCount: number;
  windows: number;
  /** The seed of the numbers each window flew with (with its place in the list): one list and seed, the same numbers in
   *  every campaign. */
  seed: number;
  /** This airport's listed windows that are none of the campaign's select windows, left out of the set. */
  notFound: TrainingWindowNotFound[];
}

/** One case of the case library, flown again with the random numbers it was seen with. */
export interface TrainingWindowCase {
  form: "case";
  split: string;
  windows: 1;
  /** The case's id, title and why (the library's words). */
  case: string;
  title: string;
  why: string;
  /** Its numbers: run `draw` of window `place` of round `round`'s training draw, or draw `draw` of the selection
   *  readout's window `place`. */
  numbers: { from: "train"; round: number; place: number; draw: number } | { from: "select"; place: number; draw: number };
  /** The library (repository-relative) and its sha256 when the set was exported. */
  library: string;
  sha256: string;
}

/** A listed window not found among a campaign's select windows: its (anchor) flight and the start of its window. */
export interface TrainingWindowNotFound {
  flight: string;
  row0S: number;
}

export interface TrainingWindowSource {
  campaign: string;
  instructions: string;
  executor: string;
  smoke: boolean;
  campaignSmoke: boolean;
  git: { head: string; dirty: boolean };
}

export interface TrainingWindowSetEntry {
  id: string;
  /** The name its exporter gave it (`--name`, the user 2026-11-14), unique in its index; undefined: a set written
   *  before names (not recorded), named by `trainingSetNames` from its data. */
  name: string | undefined;
  title: string;
  file: string;
  windows: number;
  flights: number;
  formats: Record<string, string>;
  model: TrainingWindowModel;
  cohort: TrainingWindowCohort;
  source: TrainingWindowSource;
}

export interface TrainingWindowIndex {
  airport: string;
  sets: TrainingWindowSetEntry[];
  rejected: Array<{ id: string; problem: string }>;
}

/** A loss of separation of a round: the loop's step and its time (on the WINDOW's clock: s from its row 0), its two
 *  aircraft (a commanded one's dataset id, or a key of the window's traffic), the commanded ones that answer for it, the
 *  kind of minimum and the distances, whether the other aircraft read a faulty point near it (D114) and whether it
 *  costs W. */
export interface TrainingWindowLoss {
  step: number;
  timeS: number;
  aircraft: [string, string];
  answering: string[];
  kind: TrainingLossKind;
  relation: string;
  requiredM: number;
  distanceM: number;
  verticalM: number;
  wakeKnown: boolean;
  readsFault: boolean;
  costsW: boolean;
}

/** A window's end in a round: its losses of separation and the steps at which a recorded aircraft read a faulty point. */
export interface TrainingWindowRoundEnd {
  round: TrainingWindowRound;
  losses: TrainingWindowLoss[];
  faultySteps: number;
}

/** One round's sentence for a commanded aircraft, flown. Rows are the sentence's Δ rows from the first predicted step. */
export interface TrainingWindowSentence {
  round: TrainingWindowRound;
  words: number[][];
  events: TrainingEvent[];
  /** The probability of each word in the distribution the round's model drew it from, null in a row given to the model;
   *  null as a whole: not recorded (a set exported before). */
  wordProbability: TrainingWordProbability | null;
  firstRow: number;
  startRow: number;
  flownFromRow: number;
  /** Its first rows given to the model, not said (D232; the leading rows with no word probability): the executor flies
   *  it from their end. */
  givenRows: number;
  /** The block of the flown sentence (stage A's reader, `parseFlownBlock`). */
  outcome: TrainingFlownEnd;
  endCycle: number;
  crossing: TrainingCrossing | null;
  flown: TrainingTrack;
  envelopes: TrainingEnvelopes | null;
  timedOut: boolean;
  goArounds: number;
  reward: number;
  /** The Δ row from which the model no longer speaks to it (it answered for a loss and flies on), or null. */
  silentFromRow: number | null;
  speedMaskRows: number;
}

/** Another aircraft of a window on its record's 2 s rows over the window, on the WINDOW's clock (s from its row 0). */
export interface TrainingWindowTraffic {
  key: string;
  /** Its kind; null: not recorded (a set written before the kinds, `TRAINING_WINDOW_TRAFFIC_KINDS`). */
  kind: TrainingWindowTrafficKind | null;
  role: TrainingWindowRole;
  /** The shift of an inserted or moved aircraft (s); null for one on its record. */
  shiftS: number | null;
  /** An arrival's landing runway (a candidate), a departure's departure runway (any runway of the airport). */
  runway: string;
  category: string | null;
  /** Its landing on the window's clock; null for a departure. */
  landingS: number | null;
  tS: number[];
  lon: number[];
  lat: number[];
  altitudeMslM: number[];
  altitudeHaeM: number[];
}

/** Window B's moved observed rows: positions and heights on the aircraft's flight clock. */
export interface TrainingWindowMovedStart {
  tS: number[];
  lon: number[];
  lat: number[];
  altitudeMslM: number[];
  altitudeHaeM: number[];
}

/** A commanded aircraft of a window. */
export interface TrainingWindowAircraft {
  /** Its place in the window's commanded aircraft (the order they join it). */
  place: number;
  datasetId: string;
  head: TrainingFlight;
  /** When it joins: its row 0, s from the window's row 0. */
  joinS: number;
  /** Its move in time in a compressed window (s), or null. */
  shiftS: number | null;
  /** Its flight time at the window's row 0: a window time t is its flight time t + clockS. */
  clockS: number;
  /** Its first predicted step, on its flight's clock. */
  firstStepS: number;
  startMove: { turnDeg: number; heightM: number; speedScale: number };
  /** Window B: its observed rows from its row 0 to the first predicted step as its start moved them (the view draws them
   *  beside the head's observed track, which stays the recorded flight's: its open-loop reading is read on it); null
   *  otherwise (its start is the head's). */
  movedStart: TrainingWindowMovedStart | null;
  rounds: TrainingWindowSentence[];
}

export interface TrainingWindow {
  /** Its place in the set's windows (the live executor's request names it). */
  index: number;
  kind: TrainingWindowKind;
  /** A compressed window's c; null for a window that is not compressed (every window of stage C). */
  c: number | null;
  /** In the order they join; stage C's windows hold one. */
  commanded: TrainingWindowAircraft[];
  moved: Array<[string, number]>;
  traffic: TrainingWindowTraffic[];
  rounds: TrainingWindowRoundEnd[];
}

export interface TrainingWindowSample {
  /** The stage whose index lists the set (C or D): what the view adds for several commanded aircraft, and the colour of
   *  a round's sentences (§3 item 11). */
  stage: TrainingWindowStage;
  setId: string;
  airport: string;
  executor: { cycleS: number };
  formats: Record<string, string>;
  vocabulary: TrainingVocabulary;
  airportFrame: { code: string; lat: number; lon: number; elevationM: number };
  candidates: TrainingCandidate[];
  /** The procedure's limits per candidate runway, from the airport's procedure file (`trainingProcedure.ts`), drawn in 3D. */
  procedure: TrainingProcedure[];
  model: TrainingWindowModel;
  cohort: TrainingWindowCohort;
  source: TrainingWindowSource;
  flights: TrainingFlight[];
  windows: TrainingWindow[];
}

// ── the index ────────────────────────────────────────────────────────────────

function parseRound(value: unknown, where: Reader): TrainingWindowRound {
  if (value === TRAINING_WINDOW_START || (Number.isInteger(value) && (value as number) >= 0)) return value as TrainingWindowRound;
  return where.fail(`round ${JSON.stringify(value)} is neither "${TRAINING_WINDOW_START}" nor a round's number`);
}

/** MIRROR of `post_train.Settings.start` as the campaign records it: null, or the round of another campaign (D162). Only
 *  this key of the campaign's settings is read. */
function parseStart(settings: Reader): TrainingWindowStart | null {
  const start = settings.nullableChild("start");
  if (start === null) return null;
  const checkpointSha256 = start.string("checkpoint_sha256");
  if (!/^[0-9a-f]{64}$/.test(checkpointSha256)) start.fail(`checkpoint_sha256 ${checkpointSha256} is not a SHA-256`);
  return { campaign: start.string("campaign"), round: start.count("round"), checkpointSha256 };
}

function parseModel(reader: Reader): TrainingWindowModel {
  const rounds = reader.list("rounds").map((value) => parseRound(value, reader));
  if (rounds.length === 0) reader.fail("rounds is empty");
  if (new Set(rounds).size !== rounds.length) reader.fail("a round is listed twice");
  return {
    campaign: reader.string("campaign"), rounds, rowIntervalS: reader.number("rowIntervalS"),
    mostGoArounds: reader.count("mostGoArounds"), procedureMasks: reader.string("procedureMasks"),
    start: parseStart(reader.child("settings")), values: parseModelValues(reader, "campaign"),
    // a new field only the view draws: absent in a set written before it (root CLAUDE.md, frontend AV64)
    startCampaign: reader.raw("startCampaign") === undefined ? undefined
      : reader.raw("startCampaign") === null ? null : parseStartCampaign(reader.child("startCampaign")),
    base: reader.raw("base") === undefined ? undefined : parseBaseModel(reader.child("base")),
    masks: parseMasks(reader),
  };
}

/** `TrainingWindowModel.masks`: a set of the contracts names its contract in its settings (``mask_contract``), one
 *  before them its groups beside the settings' (``masks``). */
function parseMasks(reader: Reader): TrainingWindowModel["masks"] {
  const settings = reader.child("settings");
  if (settings.raw("mask_contract") !== undefined) {
    return { spoken: reader.string("procedureMasks"), trained: settings.string("mask_contract") };
  }
  if (reader.raw("masks") === undefined) return undefined;
  return { spoken: parseMaskGroups(reader.child("masks")), trained: parseMaskGroups(settings.child("masks")) };
}

function parseMaskGroups(reader: Reader): MaskGroups {
  return { procedure: reader.oneOf("procedure", PROCEDURE_MASKS), general: reader.boolean("general"),
    goAround: reader.boolean("go_around"), separation: reader.boolean("separation") };
}

function parseCohort(reader: Reader): TrainingWindowCohort {
  const form = reader.oneOf("form", ["drawn", "listed", "case"] as const);
  const split = reader.string("split");
  if (!(TRAINING_SPLITS as readonly string[]).includes(split)) reader.fail(`split ${split} is none of ${TRAINING_SPLITS}`);
  if (form === "case") {
    if (reader.count("windows", 1) !== 1) reader.fail("a case set holds one window");
    const numbers = reader.child("numbers");
    const from = numbers.oneOf("from", ["train", "select"] as const);
    if (from !== split) reader.fail(`a case of the ${split} split with numbers from ${from}`);
    return {
      form, split, windows: 1, case: reader.string("case"), title: reader.string("title"), why: reader.string("why"),
      numbers: from === "train"
        ? { from, round: numbers.count("round"), place: numbers.count("place"), draw: numbers.count("draw") }
        : { from, place: numbers.count("place"), draw: numbers.count("draw") },
      library: reader.string("library"), sha256: reader.string("sha256"),
    };
  }
  if (form === "listed") {
    const listCount = reader.count("listCount", 1);
    const windows = reader.count("windows", 1);
    if (windows > listCount) reader.fail(`the set holds ${windows} of the list's ${listCount} windows`);
    return {
      form, split, list: reader.string("list"), sha256: reader.string("sha256"), chose: reader.string("chose"), listCount,
      windows, seed: reader.number("seed"),
      notFound: reader.children("notFound").map((item) => ({ flight: item.string("flight"), row0S: item.number("row0_s") })),
    };
  }
  const kinds = reader.strings("kinds").map((kind) => {
    if (!(TRAINING_WINDOW_KINDS as readonly string[]).includes(kind)) reader.fail(`kind ${kind} is none of ${TRAINING_WINDOW_KINDS}`);
    return kind as TrainingWindowKind;
  });
  return {
    form, split, perAirport: reader.count("perAirport", 1), kinds, seed: reader.number("seed"), windows: reader.count("windows"),
    pool: reader.count("pool"), real: reader.count("real"),
    leftOut: reader.record("leftOut", (value, where) => {
      if (!Number.isInteger(value) || (value as number) < 0) throw new Error(`${where} is not a count`);
      return value as number;
    }),
    drawnFrom: reader.string("drawnFrom"),
  };
}

function parseSource(reader: Reader): TrainingWindowSource {
  const git = reader.child("git");
  return {
    campaign: reader.string("campaign"), instructions: reader.string("instructions"), executor: reader.string("executor"),
    smoke: reader.boolean("smoke"), campaignSmoke: reader.boolean("campaignSmoke"),
    git: { head: git.string("head"), dirty: git.boolean("dirty") },
  };
}

function parseSetEntry(entry: Reader): TrainingWindowSetEntry {
  entry.oneOf("kind", [TRAINING_WINDOW_SET_KIND]);
  entry.oneOf("readingRule", [TRAINING_READING_RULE]);
  return {
    id: entry.string("id"), name: readSetName(entry), title: entry.string("title"), file: entry.string("file"),
    windows: entry.count("windows"),
    flights: entry.count("flights"), formats: parseFormats(entry), model: parseModel(entry.child("model")),
    cohort: parseCohort(entry.child("cohort")), source: parseSource(entry.child("source")),
  };
}

/** Parse the index. A bad entry is rejected on its own; a schema other than `TRAINING_WINDOW_INDEX_SCHEMA` is refused
 *  whole, naming the one found and the one expected. */
export function parseTrainingWindowIndex(raw: unknown): Parsed<TrainingWindowIndex> {
  const manifest = parseManifest(raw, {
    name: "index", schema: TRAINING_WINDOW_INDEX_SCHEMA, listKey: "sets", entryName: "set",
  }, parseSetEntry);
  if (!manifest.ok) return manifest;
  return { ok: true, value: { airport: manifest.value.airport, sets: manifest.value.entries, rejected: manifest.value.rejected } };
}

// ── one set ──────────────────────────────────────────────────────────────────

/** A loss as the file writes it (its time on the window's clock). Its aircraft are the window's (``known``: the commanded
 *  aircraft's dataset ids and the traffic's keys); the ones that answer for it are commanded aircraft of it. */
function parseLoss(reader: Reader, commanded: Set<string>, known: Set<string>): TrainingWindowLoss {
  const aircraft = reader.strings("aircraft");
  if (aircraft.length !== 2 || aircraft[0] === aircraft[1]) reader.fail(`aircraft is [${aircraft.join(", ")}], not two aircraft`);
  for (const key of aircraft) if (!known.has(key)) reader.fail(`aircraft ${key} is none of the window's`);
  const answering = reader.strings("answering");
  for (const key of answering) {
    if (!aircraft.includes(key) || !commanded.has(key)) reader.fail(`${key} answers for the loss but is not a commanded aircraft of it`);
  }
  return {
    step: reader.count("step", 1), timeS: reader.number("timeS"), aircraft: [aircraft[0], aircraft[1]], answering,
    kind: reader.oneOf("kind", Object.keys(TRAINING_LOSS_KIND_TEXT) as TrainingLossKind[]), relation: reader.string("relation"), requiredM: reader.number("requiredM"),
    distanceM: reader.number("distanceM"), verticalM: reader.number("verticalM"), wakeKnown: reader.boolean("wakeKnown"),
    readsFault: reader.boolean("readsFault"), costsW: reader.boolean("costsW"),
  };
}

function parseSentence(
  reader: Reader, head: TrainingFlight, model: TrainingWindowModel, candidates: TrainingCandidate[], vocabulary: TrainingVocabulary,
  cycleS: number, round: TrainingWindowRound,
): TrainingWindowSentence {
  const stepS = vocabulary.stepS;
  const closed = head.closedLoop[String(model.rowIntervalS)];
  const firstRow = reader.count("firstRow");
  const startRow = reader.count("startRow");
  const flownFromRow = reader.count("flownFromRow");
  const words = parseGrid(reader, "words");
  if (reader.count("rows", 1) !== words.length) reader.fail(`rows is ${reader.raw("rows")}, but words holds ${words.length}`);
  const events = parseEvents(reader, words, candidates, false, vocabulary.wordsFrame);
  const wordProbability = parseWordProbability(reader, words);
  // a window's sentences start at its first predicted step; the executor flies a taken-over aircraft (D232) from the end
  // of its given rows — its first rows, each with no word probability (none was drawn). A sentence whose probabilities
  // are not recorded names no given row.
  const drawn = wordProbability === null ? 0 : wordProbability.findIndex((row) => row !== null);
  const given = drawn === -1 ? words.length : drawn;
  const flownFrom = closed.flownFromRow + given * Math.round(model.rowIntervalS / stepS);
  if (firstRow !== closed.firstRow || startRow !== closed.startRow || flownFromRow !== flownFrom) {
    reader.fail(`starts at row ${firstRow} + ${startRow} (state row ${flownFromRow}), but the flight's closed-loop sentence starts at ` +
      `${closed.firstRow} + ${closed.startRow} (${closed.flownFromRow}) and its ${given} given rows end at state row ${flownFrom}`);
  }
  const block = parseFlownBlock(reader, [...TRAINING_OUTCOMES, TRAINING_LOST_SEPARATION], candidates, cycleS, stepS,
    firstRow + flownFromRow, head.haeMinusMslM, head.observed, vocabulary.wordsFrame);
  const { outcome, crossing } = block;
  if (outcome === TRAINING_LOST_SEPARATION && crossing !== null) reader.fail("a flight ended at a loss of separation crossed no threshold");
  const silentFromRow = reader.nullableNumber("silentFromRow");
  if (silentFromRow !== null && !(Number.isInteger(silentFromRow) && silentFromRow >= 0 && silentFromRow < words.length)) {
    reader.fail(`silentFromRow ${silentFromRow} is not a row of the sentence`);
  }
  return {
    round, words, events, wordProbability, firstRow, startRow, flownFromRow, givenRows: given, outcome, endCycle: block.endCycle, crossing,
    flown: block.flown,
    envelopes: block.envelopes, timedOut: reader.boolean("timedOut"), goArounds: reader.count("goArounds"),
    reward: reader.number("reward"), silentFromRow, speedMaskRows: reader.count("speedMaskRows"),
  };
}

function parseTraffic(reader: Reader, candidates: TrainingCandidate[]): TrainingWindowTraffic {
  const kind = reader.raw("kind") === undefined ? null : reader.oneOf("kind", TRAINING_WINDOW_TRAFFIC_KINDS);
  const departure = kind === "departure";
  const role = reader.oneOf("role", TRAINING_WINDOW_ROLES);
  if (departure && role !== "recorded") reader.fail(`a departure is ${role}: a departure is only recorded`);
  const shiftS = reader.nullableNumber("shiftS");
  if ((shiftS === null) !== (role === "recorded")) reader.fail(`an aircraft ${role} has ${shiftS === null ? "no" : "a"} shift`);
  const runway = reader.string("runway");
  // a departure's runway need not be a candidate (a runway no arrival is assigned to)
  if (!departure && !candidates.some((candidate) => candidate.ident === runway)) reader.fail(`runway ${runway} is none of the candidates`);
  const landingS = reader.nullableNumber("landingS");
  if ((landingS === null) !== departure) reader.fail(`a${departure ? " departure" : "n arrival"} has ${landingS === null ? "no" : "a"} landing`);
  const times = reader.numbers("tS");
  const rows = times.length;
  const hae = reader.number("haeMinusMslM");
  const heights = reader.numbers("heightMslM", rows);
  return {
    key: reader.string("key"), kind, role, shiftS, runway, category: reader.nullableString("category"),
    landingS, tS: times, lon: reader.numbers("lonDeg", rows),
    lat: reader.numbers("latDeg", rows), altitudeMslM: heights, altitudeHaeM: heights.map((value) => value + hae),
  };
}

/** Window B's observed rows from its row 0 to its first predicted step as its start moved them: the written positions and
 *  heights, on the aircraft's flight clock (`TrainingWindowMovedStart`). */
function parseMovedStart(reader: Reader, head: TrainingFlight, firstRow: number, stepS: number): TrainingWindowMovedStart {
  const rows = reader.count("rows", 1);
  const heights = reader.numbers("heightMslM", rows);
  return {
    tS: Array.from({ length: rows }, (_, i) => (firstRow + i) * stepS), lat: reader.numbers("latDeg", rows),
    lon: reader.numbers("lonDeg", rows), altitudeMslM: heights, altitudeHaeM: heights.map((value) => value + head.haeMinusMslM),
  };
}

function parseAircraft(
  reader: Reader, place: number, kind: TrainingWindowKind, c: number | null, heads: Map<string, TrainingFlight>,
  model: TrainingWindowModel, candidates: TrainingCandidate[], vocabulary: TrainingVocabulary, cycleS: number,
): TrainingWindowAircraft {
  const datasetId = reader.string("datasetId");
  const head = heads.get(datasetId);
  if (head === undefined) return reader.fail(`the set holds no flight ${datasetId}`);
  const joinS = reader.number("joinS");
  if (!(joinS >= 0)) reader.fail(`joinS ${joinS} is before the window's row 0`);
  const shiftS = reader.nullableNumber("shiftS");
  if (c === null && shiftS !== null) reader.fail(`a window that is not compressed moves aircraft ${datasetId} by ${shiftS} s`);
  const closed = head.closedLoop[String(model.rowIntervalS)];
  const row0S = closed.firstRow * vocabulary.stepS;
  const clockS = row0S - joinS;
  const move = reader.child("startMove");
  const startMove = { turnDeg: move.number("turnDeg"), heightM: move.number("heightM"), speedScale: move.number("speedScale") };
  const isMoved = startMove.turnDeg !== 0 || startMove.heightM !== 0 || startMove.speedScale !== 1;
  if (isMoved !== (kind === "B")) reader.fail(`a window ${kind} with ${isMoved ? "a" : "no"} start move: window B, and only B, moves its start`);
  const start = reader.nullableChild("movedStart");
  if ((start !== null) !== (kind === "B")) reader.fail(`a window ${kind} with ${start === null ? "no" : "a"} moved start`);
  const rounds = reader.children("rounds").map((item) => {
    const round = parseRound(item.raw("round"), item);
    return parseSentence(item, head, model, candidates, vocabulary, cycleS, round);
  });
  if (rounds.map((item) => item.round).join() !== model.rounds.join()) {
    reader.fail(`rounds ${rounds.map((item) => item.round).join(", ")}, the set's are ${model.rounds.join(", ")}`);
  }
  // the file's first predicted step is on the window's clock; on the aircraft's it is its closed-loop sentence's
  const firstStepS = clockS + reader.number("firstStepS");
  if (Math.abs(firstStepS - closed.startS) > 1e-6) {
    reader.fail(`firstStepS puts the first predicted step at ${firstStepS} s of the flight, its closed-loop sentence at ${closed.startS} s`);
  }
  return {
    place, datasetId, head, joinS, shiftS, clockS, firstStepS, startMove,
    movedStart: start === null ? null : parseMovedStart(start, head, closed.firstRow, vocabulary.stepS), rounds,
  };
}

function parseWindow(
  reader: Reader, index: number, heads: Map<string, TrainingFlight>, model: TrainingWindowModel, candidates: TrainingCandidate[],
  vocabulary: TrainingVocabulary, cycleS: number,
): TrainingWindow {
  const kind = reader.oneOf("kind", TRAINING_WINDOW_KINDS);
  const c = reader.nullableNumber("c");
  const commanded = reader.children("commanded").map((item, place) =>
    parseAircraft(item, place, kind, c, heads, model, candidates, vocabulary, cycleS));
  if (commanded.length === 0) reader.fail("the window commands no aircraft");
  if (commanded[0].joinS !== 0) reader.fail(`its first commanded aircraft joins at ${commanded[0].joinS} s: the window's row 0 is its row 0`);
  if (commanded.some((aircraft, place) => place > 0 && aircraft.joinS < commanded[place - 1].joinS)) {
    reader.fail("the commanded aircraft are not in the order they join");
  }
  const ids = new Set(commanded.map((aircraft) => aircraft.datasetId));
  if (ids.size !== commanded.length) reader.fail("the window commands one flight twice");
  const moved = reader.list("moved").map((pair) => {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || typeof pair[1] !== "number") {
      return reader.fail("a moved aircraft is [key, shift]");
    }
    return [pair[0], pair[1]] as [string, number];
  });
  const traffic = reader.children("traffic").map((item) => parseTraffic(item, candidates));
  const known = new Set([...ids, ...traffic.map((aircraft) => aircraft.key)]);
  const rounds = reader.children("rounds").map((item) => ({
    round: parseRound(item.raw("round"), item),
    losses: item.children("losses").map((loss) => parseLoss(loss, ids, known)),
    faultySteps: item.count("faultySteps"),
  }));
  if (rounds.map((item) => item.round).join() !== model.rounds.join()) {
    reader.fail(`the window's rounds ${rounds.map((item) => item.round).join(", ")}, the set's are ${model.rounds.join(", ")}`);
  }
  // a loss and the end of the aircraft that answers for it go together: an aircraft answers for at most one loss of a
  // round (it is not spoken to after it, D144); one whose flight ended at a loss answers for one, and one that answers
  // ended there or is silent from a row on; one silent from a row on answers for one
  for (const aircraft of commanded) {
    aircraft.rounds.forEach((sentence, r) => {
      const answered = rounds[r].losses.filter((loss) => loss.answering.includes(aircraft.datasetId)).length;
      if (answered > 1) reader.fail(`${aircraft.datasetId} answers for ${answered} losses in round ${sentence.round}: one at most`);
      if (sentence.outcome === TRAINING_LOST_SEPARATION && answered === 0) {
        reader.fail(`${aircraft.datasetId} ended at a loss of separation in round ${sentence.round}, but answers for none: they go together`);
      }
      if (answered === 1 && sentence.outcome !== TRAINING_LOST_SEPARATION && sentence.silentFromRow === null) {
        reader.fail(`${aircraft.datasetId} answers for a loss in round ${sentence.round}, but flew on spoken to its ${sentence.outcome}: they go together`);
      }
      if (sentence.silentFromRow !== null && answered === 0) {
        reader.fail(`${aircraft.datasetId} is silent from row ${sentence.silentFromRow} in round ${sentence.round}, but answers for no loss: they go together`);
      }
    });
  }
  return { index, kind, c, commanded, moved, traffic, rounds };
}

/** Parse a set's sample (``raw``) with its airport's procedure file (``procedure``, `parseTrainingProcedure`). A schema
 *  other than `TRAINING_WINDOW_SAMPLE_SCHEMA` or an earlier one still read is refused whole, naming the one found and the
 *  ones expected; so is a procedure file that is not the set's airport's and candidates'. */
export function parseTrainingWindowSample(raw: unknown, procedure: unknown, stage: TrainingWindowStage): Parsed<TrainingWindowSample> {
  return attempt(() => {
    const sample = Reader.of(raw, "sample");
    sample.oneOf("schema", [TRAINING_WINDOW_SAMPLE_SCHEMA, ...TRAINING_WINDOW_EARLIER_SAMPLE_SCHEMAS]);
    sample.oneOf("readingRule", [TRAINING_READING_RULE]);
    const vocabulary = parseVocabulary(sample.child("vocabulary"));
    const candidates = parseCandidates(sample);
    const frame = sample.child("airportFrame");
    const cycleS = sample.child("executor").number("cycleS");
    if (!(cycleS > 0)) sample.fail(`executor.cycleS is ${cycleS}, not a positive length`);
    if (!Number.isInteger(vocabulary.stepS / cycleS)) sample.fail(`a ${vocabulary.stepS} s row is not a whole number of ${cycleS} s cycles`);
    const model = parseModel(sample.child("model"));
    if (!vocabulary.rowIntervalsS.includes(model.rowIntervalS)) {
      sample.fail(`the windows are flown at Δ ${model.rowIntervalS} s, which is none of the vocabulary's [${vocabulary.rowIntervalsS.join(", ")}]`);
    }
    const cohort = parseCohort(sample.child("cohort"));
    const flights = sample.children("flights").map((flight) => parseFlight(flight, vocabulary, candidates, cycleS, [model.rowIntervalS], TRAINING_SPLITS));
    const heads = new Map(flights.map((flight) => [flight.datasetId, flight]));
    if (heads.size !== flights.length) sample.fail("two flights carry one dataset id");
    const windows = sample.children("windows").map((window, index) => parseWindow(window, index, heads, model, candidates, vocabulary, cycleS));
    if (windows.length !== cohort.windows) sample.fail(`cohort.windows is ${cohort.windows}, but the set holds ${windows.length}`);
    const airport = sample.string("airport");
    return {
      stage, setId: sample.string("setId"), airport, executor: { cycleS }, formats: parseFormats(sample),
      vocabulary, airportFrame: { code: frame.string("code"), lat: frame.number("lat"), lon: frame.number("lon"), elevationM: frame.number("elevationM") },
      candidates, procedure: parseTrainingProcedure(procedure, airport, candidates), model, cohort, source: parseSource(sample.child("source")),
      flights, windows,
    };
  });
}

// ── where the files live ─────────────────────────────────────────────────────

export function trainingWindowDirectory(airportCode: string): string {
  return airportTrainingDirectory(airportCode);
}

export function trainingWindowIndexPath(airportCode: string, stage: TrainingWindowStage): string {
  return `${trainingWindowDirectory(airportCode)}/${TRAINING_WINDOW_INDEX_FILES[stage]}`;
}

/** The airport's index of ``stage``'s window sets, refused unless it is the one asked for. */
export async function fetchTrainingWindowIndex(airportCode: string, stage: TrainingWindowStage): Promise<Parsed<TrainingWindowIndex>> {
  const path = trainingWindowIndexPath(airportCode, stage);
  const parsed = parseTrainingWindowIndex(await fetchJson<unknown>(path));
  if (parsed.ok && parsed.value.airport !== airportCode) {
    return { ok: false, problem: `${path} is ${parsed.value.airport}'s index, not ${airportCode}'s` };
  }
  return parsed;
}

/** A set's sample of ``stage`` with the airport's procedure file, refused unless it is the set and airport asked for. */
export async function fetchTrainingWindowSample(airportCode: string, file: string, setId: string, stage: TrainingWindowStage
): Promise<Parsed<TrainingWindowSample>> {
  const [raw, procedure] = await Promise.all([fetchJson<unknown>(`${trainingWindowDirectory(airportCode)}/${file}`),
    fetchJson<unknown>(trainingProcedurePath(airportCode))]);
  const parsed = parseTrainingWindowSample(raw, procedure, stage);
  if (parsed.ok && (parsed.value.airport !== airportCode || parsed.value.setId !== setId)) {
    return { ok: false, problem: `${file} holds set ${parsed.value.setId} of ${parsed.value.airport}, not ${setId} of ${airportCode}` };
  }
  return parsed;
}

/** A shift in time as a window shows it (D129): in days from a day, in hours from an hour, else in seconds — window A
 *  inserts a flight of another time, often days away. */
export function windowShiftText(seconds: number): string {
  const sign = seconds < 0 ? "−" : "+";
  const size = Math.abs(seconds);
  if (size >= 86_400) return `${sign}${(size / 86_400).toFixed(1)} d`;
  if (size >= 3_600) return `${sign}${(size / 3_600).toFixed(1)} h`;
  return `${sign}${size.toFixed(0)} s`;
}

// ── a round's sentence as the stage-A views read it ──────────────────────────

/** The model a campaign starts from, by name (frontend §4.3): the base (D29), or another campaign's round by the
 *  campaign's directory name (D162). The sentence bar's notes give this name; the tabs, the statistics rows and the lines
 *  call the round "start" only, because the name of a campaign is too long for them. */
export function startName(start: TrainingWindowStart | null): string {
  return start === null ? "base" : `${start.campaign.split("/").pop()} r${start.round}`;
}

/** A round as the view's lines and titles name it; the start is "start" (its model by name: `startName`). */
export function roundLabel(round: TrainingWindowRound): string {
  return round === TRAINING_WINDOW_START ? "start" : `round ${round}`;
}

/** Where a commanded aircraft is silent from (D144), on its flight clock: the start of its sentence's row
 *  ``silentFromRow`` (rows of Δ ``rowIntervalS`` from its first predicted step); null when it is not silent. */
export function silentFromS(aircraft: TrainingWindowAircraft, sentence: TrainingWindowSentence, rowIntervalS: number): number | null {
  return sentence.silentFromRow === null ? null : aircraft.firstStepS + sentence.silentFromRow * rowIntervalS;
}

/** A commanded aircraft's outcome in the window's round at ``place``, as the readouts count it: lost separation when it
 *  answers for a loss of the round — a silent one too, whose flight the executor took on to an end of its own (D144: the
 *  set gives that end; the loop's outcome is the loss) —, else its sentence's outcome. */
export function countedOutcome(window: TrainingWindow, place: number, aircraft: TrainingWindowAircraft): TrainingFlownEnd {
  const answered = window.rounds[place].losses.some((loss) => loss.answering.includes(aircraft.datasetId));
  return answered ? TRAINING_LOST_SEPARATION : aircraft.rounds[place].outcome;
}

/** The window's reward W of a round (multi-aircraft control D141): the sum of its commanded aircraft's rewards. */
export function windowReward(window: TrainingWindow, place: number): number {
  return window.commanded.reduce((sum, aircraft) => sum + aircraft.rounds[place].reward, 0);
}

/** The most recorded aircraft in the air at one time over the window (its traffic's tracks, by their first and last row). */
export function mostTrafficAtOnce(window: TrainingWindow): number {
  const edges = window.traffic.flatMap((aircraft) => [[aircraft.tS[0], 1], [aircraft.tS[aircraft.tS.length - 1], -1]] as Array<[number, number]>);
  edges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  let now = 0;
  let most = 0;
  for (const [, step] of edges) {
    now += step;
    most = Math.max(most, now);
  }
  return most;
}

/** The last moment of the window's scene in round ``place``, on its clock (s from its row 0): where the last of its
 *  aircraft stops — a recorded one's last row, a commanded one's flown track or observed track, whichever ends later. */
export function windowSceneEndS(window: TrainingWindow, place: number): number {
  const last = (tS: number[]) => tS[tS.length - 1];
  return Math.max(
    ...window.traffic.map((aircraft) => last(aircraft.tS)),
    ...window.commanded.map((aircraft) => onWindowClock(aircraft,
      Math.max(last(aircraft.rounds[place].flown.tS), last(aircraft.head.observed.tS)))),
  );
}

/** Where aircraft ``key`` of the window is at window time ``windowS`` in round ``place``: a commanded aircraft from the
 *  row it joins — on its observed rows before its first predicted step (window B's: as its start moved them, which end
 *  one 2 s row before that step: it stays at their last row until then), then on its round's flown track (its flight
 *  clock); another on its record; null before its track, at its last row after it (`trackAt`). */
export function windowAircraftAt(window: TrainingWindow, place: number, key: string, windowS: number): [number, number, number] | null {
  const commanded = window.commanded.find((aircraft) => aircraft.datasetId === key);
  if (commanded !== undefined) {
    if (windowS < commanded.joinS) return null;
    const t = onAircraftClock(commanded, windowS);
    if (t >= commanded.firstStepS) return trackAt(commanded.rounds[place].flown, t);
    return trackAt(commanded.movedStart ?? commanded.head.observed, t);
  }
  const traffic = window.traffic.find((aircraft) => aircraft.key === key);
  return traffic === undefined ? null : trackAt(traffic, windowS);
}

/** Where a track is at time ``t`` of its own clock (on the straight line between the two rows around it — the only
 *  number computed here, between two of the exporter's points); null before it, at its last row after it (a drawn
 *  aircraft's rule, `aircraftPose.drawnAt`). */
export function trackAt(track: { tS: number[]; lon: number[]; lat: number[]; altitudeHaeM: number[] }, t: number): [number, number, number] | null {
  const at = track.tS.length === 0 ? null : drawnAt(track.tS, t);
  return at === null ? null : [lerpAt(track.lon, at), lerpAt(track.lat, at), lerpAt(track.altitudeHaeM, at)];
}

/** A window time (s from its row 0) on ``aircraft``'s flight clock. */
export function onAircraftClock(aircraft: TrainingWindowAircraft, windowS: number): number {
  return windowS + aircraft.clockS;
}

/** A flight time of ``aircraft`` on the window's clock (s from its row 0): `onAircraftClock`'s inverse. */
export function onWindowClock(aircraft: TrainingWindowAircraft, flightS: number): number {
  return flightS - aircraft.clockS;
}

/** The losses of a round that ``datasetId`` is in. */
export function lossesOf(end: TrainingWindowRoundEnd, datasetId: string): TrainingWindowLoss[] {
  return end.losses.filter((loss) => loss.aircraft.includes(datasetId));
}

/** The other aircraft of a loss that ``datasetId`` is in. */
export function otherOf(loss: TrainingWindowLoss, datasetId: string): string {
  return loss.aircraft[0] === datasetId ? loss.aircraft[1] : loss.aircraft[0];
}

/** The other aircraft of the losses the commanded aircraft on screen is in, in its round. */
export function lostWith({ end, aircraft }: TrainingWindowOrigin): Set<string> {
  return new Set(lossesOf(end, aircraft.datasetId).map((loss) => otherOf(loss, aircraft.datasetId)));
}

/** What a derived flight stands for: the set's window, the commanded aircraft, the round, its sentence and the window's
 *  end in that round. */
export interface TrainingWindowOrigin {
  sample: TrainingWindowSample;
  window: TrainingWindow;
  aircraft: TrainingWindowAircraft;
  round: TrainingWindowRound;
  sentence: TrainingWindowSentence;
  end: TrainingWindowRoundEnd;
}

const origins = new WeakMap<TrainingFlight, TrainingWindowOrigin>();
const views = new WeakMap<TrainingWindowAircraft, Map<TrainingWindowRound, TrainingFlight>>();

/** The set's window, aircraft and round a flight on screen was derived from; undefined for any other flight. */
export function trainingWindowOriginOf(flight: TrainingFlight): TrainingWindowOrigin | undefined {
  return origins.get(flight);
}

/** A round's sentence as stage A's closed-loop sentence at Δ, so the sentence bar, the read-back window and the 3D layers
 *  read it unchanged (as stage B's: `trainingPriorSample.ts`): its envelopes the judge's on its flown track (D135); the
 *  reading added no word;
 *  `notReached` counts the words said after the aircraft's end (`wordUnreached`). */
function closedLoopOf(model: TrainingWindowModel, flight: TrainingFlight, sentence: TrainingWindowSentence): TrainingClosedLoop {
  const closed = flight.closedLoop[String(model.rowIntervalS)];
  const result = {
    rowIntervalS: model.rowIntervalS, firstRow: sentence.firstRow, startRow: sentence.startRow, flownFromRow: sentence.flownFromRow,
    startS: closed.startS, givenRows: sentence.givenRows, words: sentence.words, events: sentence.events,
    wordProbability: sentence.wordProbability,
    lateralM: sentence.words.map(() => null), verticalM: sentence.words.map(() => null), timedOut: sentence.timedOut,
    cycleS: closed.cycleS, flown: sentence.flown,
    replay: {
      outcome: sentence.outcome, endCycle: sentence.endCycle, crossing: sentence.crossing, flewTheSentence: true, notReached: 0,
      envelopes: sentence.envelopes,
    },
  };
  const notReached = sentence.events.filter((event) => wordUnreached(result, event.row)).length;
  return { ...result, replay: { ...result.replay, flewTheSentence: notReached === 0, notReached } };
}

/** A commanded aircraft of a window as the views draw it with ``round``'s sentence read at the set's Δ (its observed
 *  track and open-loop reading its head's: window B's moved start is drawn by the window's own layer). Another window,
 *  aircraft or round is another flight (its key says which), so the cursor and the live pick reset with it. Built once. */
export function trainingWindowFlightView(
  sample: TrainingWindowSample, window: TrainingWindow, aircraft: TrainingWindowAircraft, round: TrainingWindowRound,
): TrainingFlight {
  const kept = views.get(aircraft)?.get(round);
  if (kept !== undefined) return kept;
  const place = window.rounds.findIndex((item) => item.round === round);
  if (place < 0) throw new Error(`window ${window.index} has no round ${round}`);
  const sentence = aircraft.rounds[place];
  const key = String(sample.model.rowIntervalS);
  const view: TrainingFlight = {
    ...aircraft.head, flightKey: `${aircraft.head.flightKey}~window-${window.index}-aircraft-${aircraft.place}-round-${round}`,
    closedLoop: { [key]: closedLoopOf(sample.model, aircraft.head, sentence) },
  };
  origins.set(view, { sample, window, aircraft, round, sentence, end: window.rounds[place] });
  const byRound = views.get(aircraft) ?? new Map<TrainingWindowRound, TrainingFlight>();
  byRound.set(round, view);
  views.set(aircraft, byRound);
  return view;
}

/** What the sentence bar, the read-back window and the 3D layers read: the set's vocabulary with its one Δ, the candidates
 *  and the derived flight. */
export function trainingWindowSelectionOf(sample: TrainingWindowSample, flight: TrainingFlight): TrainingSelection {
  return {
    airport: sample.airport, setId: sample.setId, vocabulary: { ...sample.vocabulary, rowIntervalsS: [sample.model.rowIntervalS] },
    candidates: sample.candidates, flight,
  };
}
