/** Backend terminal-approach evaluation report.
 *
 * MUST match `simulation/judge/metrics.py` → `REPORT_SCHEMA_VERSION`. The frontend cannot
 * import the modeling tree, so this is a mirror; change both together. When the
 * producer bumped v4 → v5 and this literal stayed, `isEvaluationReport` silently
 * rejected every report the pipeline wrote — the panel simply rendered nothing, and
 * the vitest fixtures (also pinned to v4) stayed green throughout. Test fixtures now
 * import this constant instead of repeating the string.
 */
export const EVALUATION_REPORT_SCHEMA_VERSION = "terminal-approach-evaluation-v10";

export type EvaluationReportSchemaVersion = typeof EVALUATION_REPORT_SCHEMA_VERSION;

export interface MagnitudeSpread {
  mean: number;
  p95: number;
  max: number;
}

export interface SignedSpread {
  mean_signed: number;
  mean_abs: number;
  p95_abs: number;
  max_abs: number;
}

export type EvaluationSubject = "optimized" | "predicted" | "observed";
export type EvaluationVerdict = "pass" | "fail" | "indeterminate";
export type EvaluationComponentResult = EvaluationVerdict;

export interface EvaluationBounds {
  /** Always "runway_half_width_at_threshold" — the lateral bound is the runway, not
   *  the procedure's containment width. See simulation/judge/thresholds.py. */
  lateral_criterion: string;
  lateral_m: number;
  vertical_lower_m: number | null;
  vertical_upper_m: number | null;
  /** v6+: the crossing-speed window (simulation/judge/speed_gate.py). The numbers are null
   *  when no window could be resolved (unsolved records, no crossing, no aircraft
   *  type or no published entry for it, or an observed event without a fitted ground
   *  speed).
   *  v9: the window is anchored on the type's PUBLISHED approach speed —
   *  `reference_typecode` names the type, `mass_basis` says whether the window was
   *  framed at the record's crossing mass ("crossing_mass", computed subjects) or
   *  over the type's published mass range ("type_mass_range", observed subjects),
   *  `vref_low_ms`/`vref_high_ms` are the published speed at the framing masses
   *  (`speed_lower_ms` is the low one lifted by the crossing load factor) and
   *  `reference_sources` the table's source ids for the speed, the MALW and the
   *  minimum mass. */
  speed_criterion?: string;
  reference_typecode?: string | null;
  reference_sources?: { approach_speed: string; malw: string; min_mass: string | null } | null;
  mass_basis?: "crossing_mass" | "type_mass_range" | null;
  vref_low_ms?: number | null;
  vref_high_ms?: number | null;
  speed_lower_ms?: number | null;
  speed_upper_ms?: number | null;
}

export interface EvaluationRowReference {
  file: string;
  comparison_status: "compared" | "skipped";
  endpoint_tolerance_m: number;
  start_gap_m: number | null;
  end_gap_m: number | null;
  reference_flight_time_s?: number;
  flight_time_delta_s?: number;
  path_lateral_m?: MagnitudeSpread;
  path_vertical_m?: SignedSpread;
  note?: string;
}

/**
 * How a row's threshold crossing was found (`event_status`), in words: a MIRROR of the judge's values
 * (`simulation/judge/arrival.py` ArrivalOutcome, `metrics.py` "unsolved"; "estimated", "unavailable" and "invalid_support" the observed
 * track's event, `data_pipe/trajectory_data_process/harvest/classify.py`). A report with another value is refused by name.
 */
export const EVENT_STATUS_TEXT: Record<string, string> = {
  interpolated_threshold: "crossed the threshold",
  terminal_state: "ended at the threshold",
  estimated: "crossing estimated from the track",
  not_reached: "ended before the threshold",
  threshold_not_bracketed: "ended past the threshold, crossing not found",
  invalid_support: "threshold data implausible",
  unavailable: "no observed threshold event",
  unsolved: "unsolved",
};

/** A row's violations (`violations`: a failed component, or the event of a computed failure), in words. */
export const VIOLATION_TEXT: Record<string, string> = {
  ...EVENT_STATUS_TEXT,
  lateral: "lateral",
  vertical: "vertical",
  speed: "speed",
};

export interface EvaluationRow {
  id: string;
  file: string | null;
  /** The harvest's flight identity: the Details list matches a drawn flight by it. Every published row carries it. */
  flight_key: string;
  subject: EvaluationSubject;
  airport: string;
  runway: string;
  benchmark: "lpv" | "rnp_apch_lnav_vnav_baro";
  solved: boolean;
  success: boolean;
  verdict: EvaluationVerdict;
  event_status: string;
  lateral_result: EvaluationComponentResult;
  vertical_result: EvaluationComponentResult;
  /** v6: composes into `verdict` for every subject. Computed subjects are judged on
   *  the crossing model airspeed; ground-truth tracks on the fitted crossing GROUND
   *  speed as a stated proxy (bounds carry the `_ground_speed_proxy` criterion id).
   *  Indeterminate when the airframe is unresolvable or no crossing speed exists. */
  speed_result?: EvaluationComponentResult;
  /** v9: why the speed component is indeterminate (null when it was graded) — on the
   *  row itself, readable even when the composite is a lateral/vertical fail. */
  speed_reason?: string | null;
  violations: string[];
  bounds: EvaluationBounds;
  lateral_m?: number | null;
  cross_track_m?: number | null;
  along_track_m?: number | null;
  vertical_m?: number | null;
  speed_ms?: number;
  /** v6: airspeed at the graded threshold crossing — the value the speed gate judges
   *  (`speed_ms` above is the record's final-state speed). Null when not speed-gradable. */
  crossing_speed_ms?: number | null;
  /** v6-additive (2026-08-24): the event's ADS-B GROUND speed at the crossing
   *  (observed subjects) — the value the speed gate judges for ground truth, as a
   *  stated proxy for airspeed (wind unmodelled). Null on rows whose event predates
   *  the field or could not fit a speed. */
  crossing_ground_speed_ms?: number | null;
  /** v7: the load factor the crossing was flown at and where it came from —
   *  "controls_last_step" (the control active over the final rollout step),
   *  "adsb_kinematics" (v8, observed rows: inverted from the flight's own kinematics)
   *  or "assumed_1g" (state-output predictions; observed tracks too short to fit).
   *  Flat on the row like the two crossing speeds. */
  crossing_load_factor?: number;
  crossing_load_factor_source?: string;
  /** v8: the airspeed estimate the speed gate judges — an observed row's indicated
   *  airspeed in the airport's wind field (`bounds.speed_criterion` ends in
   *  `_wind_field_indicated_airspeed`), a computed row's ground speed + METAR headwind
   *  (`…_ground_speed_metar_airspeed_estimate`); null when the row fell back to the
   *  ground-speed proxy, and `wind.status`/`wind.reason` say why. */
  crossing_airspeed_estimate_ms?: number | null;
  /** v8: the wind used, or why none was — an observed row's wind-field block, a computed row's METAR
   *  report (read as a ground speed). */
  wind?: Record<string, number | string | null>;
  /** v8+: the judged value's signed distance to the nearest bound (positive inside
   *  the window, negative outside). v8 also carried `speed_uncertainty_ms`; v9 dropped
   *  it — the verdict is pass/fail against a published window. */
  speed_margin_ms?: number | null;
  heading_rad?: number;
  final_time_s?: number;
  reason?: string;
  reference?: EvaluationRowReference;
}

export interface EvaluationReferenceAggregate {
  compared: number;
  flight_time_delta_s: { mean: number; min: number; max: number };
  path_lateral_m: { mean: number; max: number };
  path_vertical_m: { mean_abs: number; max_abs: number };
}

export interface EvaluationReport {
  schema_version: EvaluationReportSchemaVersion;
  methodology: Record<string, unknown>;
  assessment_contexts: Record<string, unknown>[];
  /** One subject names itself; several are "mixed"; a batch with no records is "empty". */
  subject: EvaluationSubject | "mixed" | "empty";
  total: number;
  measured: number;
  solved: number;
  solve_rate: number;
  verdict_counts: Record<EvaluationVerdict, number>;
  successful: number;
  failed: number;
  indeterminate: number;
  success_rate: number;
  lateral_m: MagnitudeSpread | null;
  vertical_m: SignedSpread | null;
  /** v6: batch speed-gate tallies and crossing-speed spread (see
   *  EvaluationRow.speed_result). */
  speed_result_counts?: Record<EvaluationVerdict, number>;
  crossing_speed_ms?: MagnitudeSpread | null;
  /** v6-additive: spread of the observed rows' crossing GROUND speeds — the proxy
   *  their speed gate judges when no wind report is usable
   *  (`methodology.observed_crossing_ground_speed`), kept apart from
   *  `crossing_speed_ms`. Null when no row carries one. */
  crossing_ground_speed_ms?: MagnitudeSpread | null;
  /** v8: spread of the observed rows' METAR-corrected airspeed estimates and how many
   *  rows were judged on the estimate vs the proxy. */
  crossing_airspeed_estimate_ms?: MagnitudeSpread | null;
  wind_counts?: { estimated: number; unavailable: number };
  /** v9: why speed could not be judged, per cause (no type on the record, no
   *  published entry for the type, no published minimum mass, no crossing speed). */
  speed_indeterminate_reasons?: Record<string, number>;
  /** v8: `speed_result_counts` split by the criterion each row was judged under, so
   *  an observed batch's estimate-judged and proxy-judged rows are never pooled. */
  speed_result_counts_by_criterion?: Record<string, Record<EvaluationVerdict, number>>;
  /** v7: the load factor the crossings were flown at — spread, how many sat below 1 g
   *  (lower bound clamped to the 1-g floor) and how many were a declared 1 g. */
  crossing_load_factor?: {
    mean: number;
    min: number;
    p95: number;
    max: number;
    below_1g: number;
    adsb_kinematics: number;
    assumed_1g: number;
  } | null;
  final_time_s: { mean: number; min: number; max: number } | null;
  reference: EvaluationReferenceAggregate | null;
  trajectories: EvaluationRow[];
}

/** Compose component verdicts into an overall verdict.
 *
 * MUST match `judge.metrics._composite` (a declared mirror — the frontend
 * cannot import the modeling tree): any `fail` dominates, else any
 * `indeterminate`, else `pass`. Used by the Details window's speed-gate toggle
 * to re-derive two-gate verdicts client-side from the per-row component
 * results the report deliberately serializes. */
export function composeVerdict(
  components: readonly EvaluationComponentResult[],
): EvaluationVerdict {
  if (components.includes("fail")) return "fail";
  if (components.includes("indeterminate")) return "indeterminate";
  return "pass";
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function hasCommonRnavVerticalMethodology(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const methodology = value as Record<string, unknown>;
  const terminal = methodology.terminal_vertical;
  if (!terminal || typeof terminal !== "object") return false;
  const terminalRecord = terminal as Record<string, unknown>;
  const acceptance = terminalRecord.common_rnav_terminal_acceptance;
  if (!acceptance || typeof acceptance !== "object") return false;
  const acceptanceRecord = acceptance as Record<string, unknown>;
  const source = acceptanceRecord.source;
  if (!source || typeof source !== "object") return false;
  const sourceRecord = source as Record<string, unknown>;
  return (
    terminalRecord.reference === "LTP elevation MSL + published FAS TCH" &&
    terminalRecord.trajectory_altitude_datum === "msl" &&
    isFiniteNumber(terminalRecord.target_context_tolerance_m) &&
    terminalRecord.target_context_tolerance_m >= 0 &&
    acceptanceRecord.standard_id === "icao_doc_9613_rnp_apch_fas_22m" &&
    acceptanceRecord.lower_m === -22 &&
    acceptanceRecord.upper_m === 22 &&
    acceptanceRecord.claim_boundary ===
      "terminal final-approach geometry; not touchdown or landing certification" &&
    typeof sourceRecord.document === "string" &&
    sourceRecord.location ===
      "Volume II, Part C, Chapter 5, Section A, §5.3.4.4.7" &&
    typeof sourceRecord.use === "string"
  );
}

export function isEvaluationReport(value: unknown): value is EvaluationReport {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  const counts = candidate.verdict_counts as Record<string, unknown> | undefined;
  return (
    candidate.schema_version === EVALUATION_REPORT_SCHEMA_VERSION &&
    hasCommonRnavVerticalMethodology(candidate.methodology) &&
    typeof candidate.total === "number" &&
    typeof candidate.solved === "number" &&
    typeof candidate.measured === "number" &&
    !!counts &&
    typeof counts.pass === "number" &&
    typeof counts.fail === "number" &&
    typeof counts.indeterminate === "number" &&
    Array.isArray(candidate.assessment_contexts) &&
    Array.isArray(candidate.trajectories) &&
    candidate.trajectories.every((row) => {
      if (!row || typeof row !== "object") return false;
      const record = row as Record<string, unknown>;
      return (
        typeof record.id === "string" &&
        typeof record.flight_key === "string" &&
        typeof record.solved === "boolean" &&
        typeof record.event_status === "string" && Object.prototype.hasOwnProperty.call(EVENT_STATUS_TEXT, record.event_status) &&
        Array.isArray(record.violations) &&
        record.violations.every((item) => typeof item === "string" && Object.prototype.hasOwnProperty.call(VIOLATION_TEXT, item)) &&
        ["pass", "fail", "indeterminate"].includes(String(record.verdict)) &&
        !!record.bounds && typeof record.bounds === "object"
      );
    })
  );
}
