import { describe, expect, it } from "vitest";

import {
  EVALUATION_REPORT_SCHEMA_VERSION,
  composeVerdict,
  isEvaluationReport,
} from "../evaluationReport";

function report() {
  return {
    schema_version: EVALUATION_REPORT_SCHEMA_VERSION,
    methodology: {
      terminal_vertical: {
        reference: "LTP elevation MSL + published FAS TCH",
        trajectory_altitude_datum: "msl",
        target_context_tolerance_m: 0.01,
        common_rnav_terminal_acceptance: {
          standard_id: "icao_doc_9613_rnp_apch_fas_22m",
          lower_m: -22,
          upper_m: 22,
          source: {
            document: "ICAO Doc 9613",
            location: "Volume II, Part C, Chapter 5, Section A, §5.3.4.4.7",
            use: "common RNAV terminal vertical bound",
          },
          claim_boundary:
            "terminal final-approach geometry; not touchdown or landing certification",
        },
      },
    },
    total: 0,
    measured: 0,
    solved: 0,
    verdict_counts: { pass: 0, fail: 0, indeterminate: 0 },
    assessment_contexts: [],
    trajectories: [],
  };
}

describe("composeVerdict (mirror of judge.metrics._composite)", () => {
  it("lets fail dominate, then indeterminate, else pass — for any gate subset", () => {
    expect(composeVerdict(["pass", "pass", "pass"])).toBe("pass");
    expect(composeVerdict(["pass", "pass"])).toBe("pass");
    expect(composeVerdict(["pass", "indeterminate", "pass"])).toBe("indeterminate");
    expect(composeVerdict(["pass", "indeterminate", "fail"])).toBe("fail");
    expect(composeVerdict(["fail", "pass"])).toBe("fail");
    expect(composeVerdict(["indeterminate", "indeterminate"])).toBe("indeterminate");
  });
});


describe("isEvaluationReport", () => {
  it("reads a row's event and violations only when each has a name, refusing another value", () => {
    const row = { id: "a", flight_key: "a_17L_abc123_20260101T000000Z", solved: true, verdict: "fail", bounds: {}, event_status: "threshold_not_bracketed",
      violations: ["threshold_not_bracketed"] };
    expect(isEvaluationReport({ ...report(), trajectories: [row] })).toBe(true);
    expect(isEvaluationReport({ ...report(), trajectories: [{ ...row, event_status: "landed_somewhere" }] }))
      .toBe(false);
    expect(isEvaluationReport({ ...report(), trajectories: [{ ...row, violations: ["constructor"] }] }))
      .toBe(false);
  });

  it("refuses every other report version, the earlier speed-gated ones too", () => {
    for (const version of ["terminal-approach-evaluation-v2", "terminal-approach-evaluation-v8"]) {
      expect(isEvaluationReport({ ...report(), schema_version: version })).toBe(false);
    }
  });

  it("rejects the current schema without the auditable common RNAV vertical methodology", () => {
    expect(isEvaluationReport({
      ...report(),
      methodology: {},
    })).toBe(false);
  });

  it("refuses a row without its flight key: the Details list matches drawn flights by it", () => {
    const row = { id: "a", flight_key: "a_17L_abc123_20260101T000000Z", solved: true, verdict: "pass", bounds: {},
      event_status: "threshold_not_bracketed", violations: [] };
    expect(isEvaluationReport({ ...report(), trajectories: [row] })).toBe(true);
    const { flight_key: _key, ...keyless } = row;
    expect(isEvaluationReport({ ...report(), trajectories: [keyless] })).toBe(false);
    expect(isEvaluationReport({ ...report(), trajectories: [{ ...row, flight_key: null }] })).toBe(false);
  });
});
