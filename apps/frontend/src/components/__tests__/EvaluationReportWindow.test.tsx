import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import EvaluationReportWindow from "../EvaluationReportWindow";
import {
  EVALUATION_REPORT_SCHEMA_VERSION,
  type EvaluationReport,
} from "../../data/evaluationReport";

const REPORT: EvaluationReport = {
  schema_version: EVALUATION_REPORT_SCHEMA_VERSION,
  methodology: {}, assessment_contexts: [], subject: "optimized",
  total: 3,
  measured: 2,
  solved: 2,
  solve_rate: 2 / 3,
  successful: 1,
  failed: 2,
  indeterminate: 0,
  verdict_counts: { pass: 1, fail: 2, indeterminate: 0 },
  success_rate: 1 / 3,
  lateral_m: { mean: 101.0, p95: 171.7, max: 179.5 },
  vertical_m: { mean_signed: -13.5, mean_abs: 13.5, p95_abs: 24.2, max_abs: 25.4 },
  speed_result_counts: { pass: 2, fail: 0, indeterminate: 1 },
  crossing_speed_ms: { mean: 70.6, p95: 71.1, max: 71.2 },
  final_time_s: { mean: 364.6, min: 329.1, max: 400.2 },
  reference: {
    compared: 2,
    flight_time_delta_s: { mean: -43.9, min: -206.9, max: 119.2 },
    path_lateral_m: { mean: 11142.1, max: 21541.1 },
    path_vertical_m: { mean_abs: 618.8, max_abs: 1859.3 },
  },
  trajectories: [
    {
      id: "FDX1738", flight_key: "FDX1738_05L_k", file: "a_eval.json", solved: true, success: true, violations: [],
      subject: "optimized", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
      verdict: "pass", event_status: "terminal_state", lateral_result: "pass", vertical_result: "pass",
      speed_result: "pass",
      bounds: { lateral_criterion: "runway_half_width_at_threshold", lateral_m: 22.86, vertical_lower_m: -22, vertical_upper_m: 22,
        speed_criterion: "published_vref_at_crossing_mass_and_n_to_vref_plus_20kt", reference_typecode: "A320",
        reference_sources: { approach_speed: "faa_acd_2024_10", malw: "faa_acd_2024_10", min_mass: "openap_2_4" },
        mass_basis: "crossing_mass", vref_low_ms: 66.3, vref_high_ms: 66.3,
        speed_lower_ms: 66.3, speed_upper_ms: 76.6 },
      lateral_m: 22.43, vertical_m: -1.68, crossing_speed_ms: 69.9, final_time_s: 329.1,
      reference: { file: "r.json", comparison_status: "compared", endpoint_tolerance_m: 1,
        start_gap_m: 0, end_gap_m: 0, reference_flight_time_s: 536.0,
        flight_time_delta_s: -206.9 },
    },
    {
      id: "FDX1449", flight_key: "FDX1449_05L_k", file: "b_eval.json", solved: true, success: false,
      subject: "optimized", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
      verdict: "fail", event_status: "terminal_state", lateral_result: "fail", vertical_result: "fail",
      speed_result: "pass",
      bounds: { lateral_criterion: "runway_half_width_at_threshold", lateral_m: 22.86, vertical_lower_m: -22, vertical_upper_m: 22,
        speed_criterion: "published_vref_at_crossing_mass_and_n_to_vref_plus_20kt", reference_typecode: "A320",
        reference_sources: { approach_speed: "faa_acd_2024_10", malw: "faa_acd_2024_10", min_mass: "openap_2_4" },
        mass_basis: "crossing_mass", vref_low_ms: 66.3, vref_high_ms: 66.3,
        speed_lower_ms: 66.3, speed_upper_ms: 76.6 },
      violations: ["lateral", "vertical"],
      lateral_m: 179.53, vertical_m: -25.4, crossing_speed_ms: 71.2, final_time_s: 400.2,
      reference: { file: "r2.json", comparison_status: "compared", endpoint_tolerance_m: 1,
        start_gap_m: 0, end_gap_m: 0, reference_flight_time_s: 281.0,
        flight_time_delta_s: 119.2 },
    },
    {
      id: "UPS1276", flight_key: "UPS1276_05L_k", file: "c_eval.json", solved: false, success: false,
      subject: "optimized", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
      verdict: "fail", event_status: "unsolved", lateral_result: "indeterminate", vertical_result: "indeterminate",
      speed_result: "indeterminate",
      bounds: { lateral_criterion: "runway_half_width_at_threshold", lateral_m: 22.86, vertical_lower_m: -22, vertical_upper_m: 22,
        speed_criterion: "published_vref_at_crossing_mass_and_n_to_vref_plus_20kt", reference_typecode: null,
        reference_sources: null, mass_basis: null, vref_low_ms: null, vref_high_ms: null,
        speed_lower_ms: null, speed_upper_ms: null },
      speed_reason: "no threshold crossing was measured (unsolved, not reached, or event unavailable); nothing to judge",
      violations: ["unsolved"], reason: "ValueError: Maximum_Iterations_Exceeded",
    },
  ],
};

/** A card's value, found by its label. */
function cardValue(label: string): string {
  const card = [...document.querySelectorAll(".eval-report-card")]
    .find((item) => item.querySelector(".eval-report-card-label")!.textContent === label)!;
  return card.querySelector(".eval-report-card-value")!.textContent!;
}

/** Every row's flight key: the list shows the flights drawn on the map, here all of them. */
function keysOf(report: EvaluationReport): Set<string> {
  return new Set(report.trajectories.map((row) => row.flight_key!));
}

describe("EvaluationReportWindow", () => {
  it("renders the report's cards, aggregates and verdict rows (backend numbers verbatim)", () => {
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={keysOf(REPORT)}
        title="Optimization Evaluation Report"
        subtitle="KRDU · runway_cons"
        onClose={vi.fn()}
      />,
    );

    expect(screen.getByRole("dialog", { name: "Optimization Evaluation Report" })).toBeTruthy();
    expect(screen.getByText("KRDU · runway_cons")).toBeTruthy();
    // a row's event and violations in words, never the judge's keys
    expect(screen.getAllByText("ended at the threshold").length).toBeGreaterThan(0);
    expect(screen.queryByText("terminal_state")).toBeNull();
    // cards — the default is the published three-gate view, the Evaluation card's (no "two-gate" label); for THIS fixture
    // the two- and three-gate counts coincide (no speed-only failure).
    expect(screen.getByText("solve rate 66.7%")).toBeTruthy();
    expect(screen.getByText(/pass rate 33.3%/)).toBeTruthy();
    expect(screen.queryByText(/two-gate view/)).toBeNull();
    expect(screen.getByText("1/3")).toBeTruthy();
    expect(screen.queryByText("1/2")).toBeNull();
    expect(screen.getByText("mean Δt vs observed (optimized − flown)")).toBeTruthy();
    // The gates are explained behind an ⓘ beside their rows, never as a paragraph (the user, 2026-11-23). The lateral
    // claim, not just "some gate text exists": it used to advertise the min(guidance, runway/2) rule that no longer
    // exists, contradicting the METHODOLOGY block of the very report it renders.
    expect(screen.queryByText(/over the runway \(within half its width\)/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "The lateral gate" }));
    expect(screen.getByText(/over the runway \(within half its width\)/)).toBeTruthy();
    expect(screen.queryByText(/guidance bound/i)).toBeNull();
    // aggregates straight from the report
    const aggregates = screen.getByRole("table", {
      name: "Aggregates",
    });
    expect(aggregates.textContent).toContain("101.0");
    expect(aggregates.textContent).toContain("171.7");
    // The combined 3D view exposes both deviations for every measured flight and is the grid's FIRST chart, seen
    // when the window opens (below the two profiles it was under the fold).
    const deviation3D = screen.getByRole("img", { name: "3D trajectory deviation view" });
    expect(deviation3D.tagName).toBe("CANVAS");
    expect(deviation3D.getAttribute("data-renderer")).toBe("webgl");
    expect(screen.getByText(/drag to orbit · wheel to zoom/i)).toBeTruthy();
    const deviationFigure = deviation3D.closest("figure")!;
    expect(deviationFigure.parentElement!.firstElementChild).toBe(deviationFigure);
    expect(screen.getByText(/wireframe = gate/)).toBeTruthy();
    // The complete plot region is an interaction boundary: events over its
    // overlays or empty space must not reach and scroll/activate the report.
    const stage = deviation3D.parentElement!;
    const dialog = deviation3D.closest('[role="dialog"]')!;
    const leakedWheel = vi.fn();
    dialog.addEventListener("wheel", leakedWheel);
    fireEvent.wheel(stage, { deltaY: 100 });
    expect(leakedWheel).not.toHaveBeenCalled();
    // verdict rows: gate-failed row flagged, unsolved row grayed with its reason
    const failRow = screen.getByText("FDX1449").closest("tr")!;
    expect(failRow.className).toContain("eval-row-fail");
    expect(failRow.textContent).toContain("fail");
    const unsolvedRow = screen.getByText("UPS1276").closest("tr")!;
    expect(unsolvedRow.className).toContain("eval-row-unsolved");
    expect(unsolvedRow.textContent).toContain("Maximum_Iterations_Exceeded");
  });

  it("gives each statistic its own aggregates column (p95 and min never share one)", () => {
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={keysOf(REPORT)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    const aggregates = screen.getByRole("table", { name: /Aggregates/ });

    const headers = Array.from(aggregates.querySelectorAll("thead th")).map((h) => h.textContent);
    expect(headers).toEqual(["Metric", "Mean", "P95", "Min", "Max"]);

    // Read a row as {header: cell} so a column swap fails loudly rather than
    // passing on a substring match somewhere else in the table.
    const cellsOf = (rowLabel: string | RegExp) => {
      const row = within(aggregates).getByText(rowLabel).closest("tr")!;
      const values = Array.from(row.querySelectorAll("td")).map((td) => td.textContent);
      return Object.fromEntries(headers.slice(1).map((h, i) => [h!.toLowerCase(), values[i]]));
    };

    // Deviation rows report p95, never min.
    expect(cellsOf("Final lateral deviation (m)")).toEqual(
      { mean: "101.0", p95: "171.7", min: "—", max: "179.5" },
    );
    expect(cellsOf("Final absolute vertical deviation (m)")).toEqual(
      { mean: "13.5", p95: "24.2", min: "—", max: "25.4" },
    );
    // The signed row is the only place a high/low bias is visible; the |…| row
    // above averages -13.5 to +13.5. Sign must survive to the cell.
    expect(cellsOf(/Final vertical deviation, signed/)).toEqual(
      { mean: "-13.5", p95: "—", min: "—", max: "—" },
    );
    // Time rows report min, never p95 — these used to land in the same column.
    expect(cellsOf("Flight time (s)")).toEqual(
      { mean: "364.6", p95: "—", min: "329.1", max: "400.2" },
    );
    expect(cellsOf(/Δt vs observed/)).toEqual(
      { mean: "-43.9", p95: "—", min: "-206.9", max: "119.2" },
    );
    // Path-shape carries only mean and max.
    expect(cellsOf("Path-shape deviation, lateral (m)")).toEqual(
      { mean: "11142.1", p95: "—", min: "—", max: "21541.1" },
    );
    // v6 crossing speed reports p95, never min.
    expect(cellsOf("Crossing speed (m/s)")).toEqual(
      { mean: "70.6", p95: "71.1", min: "—", max: "71.2" },
    );
  });

  it("surfaces the speed gate: its card, its window and its columns", () => {
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={keysOf(REPORT)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    // over the flights evaluated, the window's one total: the ungraded (unsolved) flight is not a pass
    expect(screen.getByText("speed gate pass 66.7%")).toBeTruthy();
    expect(cardValue("speed gate pass 66.7%")).toBe("2/3");
    // the speed gate's ⓘ, beside its switch, says in a line what the switch does
    fireEvent.click(screen.getByRole("button", { name: "The speed gate" }));
    expect(screen.getByText(/approach speed range/)).toBeTruthy();
    // per-row: verdict column + graded crossing speed with its per-flight window
    const table = screen.getByRole("table", { name: /Per-trajectory verdicts/ });
    const headers = Array.from(table.querySelectorAll("thead th")).map((h) => h.textContent);
    expect(headers).toContain("speed");
    expect(headers).toContain("V crossing (m/s)");
    const passRow = screen.getByText("FDX1738").closest("tr")!;
    const passCells = Array.from(passRow.children).map((cell) => cell.textContent);
    expect(passCells[headers.indexOf("speed")]).toBe("pass");
    expect(passCells[headers.indexOf("V crossing (m/s)")]).toBe("69.9");
    expect(
      (passRow.children[headers.indexOf("V crossing (m/s)")] as HTMLElement).title,
    ).toBe("window 66.3–76.6 m/s · published V_ref 66.3–66.3 m/s (A320)");
  });

  it("shows the graded ground-speed proxy for ground-truth tracks, card included", () => {
    const observedSpeeds: EvaluationReport = {
      ...REPORT,
      subject: "observed",
      speed_result_counts: { pass: 2, fail: 0, indeterminate: 1 },
      crossing_speed_ms: null,
      crossing_ground_speed_ms: { mean: 70.2, p95: 74.8, max: 75.9 },
      trajectories: REPORT.trajectories.map((row) => ({
        ...row,
        subject: "observed" as const,
        speed_result: (row.solved ? "pass" : "indeterminate") as "pass" | "indeterminate",
        crossing_speed_ms: null,
        crossing_ground_speed_ms: row.solved ? 70.2 : null,
        bounds: { ...row.bounds, mass_basis: row.solved ? ("type_mass_range" as const) : null },
      })),
    };
    render(
      <EvaluationReportWindow
        report={observedSpeeds}
        shownFlightKeys={keysOf(observedSpeeds)}
        title="Ground Truth Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );

    // Ground truth is speed-graded now: the card is a real pass rate.
    expect(screen.getByText("speed gate pass 66.7%")).toBeTruthy();
    // Aggregate row from the batch spread, explicitly labeled as ground speed.
    const aggregates = screen.getByRole("table", { name: /Aggregates/ });
    const groundRow = within(aggregates)
      .getByText("Crossing ground speed (m/s, ADS-B)").closest("tr")!;
    expect(Array.from(groundRow.querySelectorAll("td")).map((td) => td.textContent))
      .toEqual(["70.2", "74.8", "—", "75.9"]);
    // No graded-AIRSPEED aggregate (null for observed batches).
    expect(within(aggregates).queryByText("Crossing speed (m/s)")).toBeNull();

    // Per-row: the V crossing cell shows the graded ground speed with its window.
    const table = screen.getByRole("table", { name: /Per-trajectory verdicts/ });
    const headers = Array.from(table.querySelectorAll("thead th")).map((h) => h.textContent);
    const solvedRow = screen.getByText("FDX1738").closest("tr")!;
    expect(solvedRow.children[headers.indexOf("speed")].textContent).toBe("pass");
    const cell = solvedRow.children[headers.indexOf("V crossing (m/s)")] as HTMLElement;
    // A proxy-judged row (no usable wind report): the ground speed, labelled GS, and a
    // tooltip that says it was judged as the stated proxy against its window — the
    // observed producer frames it over the type's mass range, and the tooltip says so.
    expect(cell.textContent).toBe("70.2 GS");
    expect(cell.title).toBe(
      "ADS-B ground speed — judged as a stated proxy, no usable wind report (wind unmodelled)" +
        " · window 66.3–76.6 m/s · published V_ref 66.3–66.3 m/s (A320, type mass range)",
    );
  });

  it("shows an observed row's wind-field airspeed estimate when it was judged on it", () => {
    const withWind: EvaluationReport = {
      ...REPORT,
      trajectories: REPORT.trajectories.map((row) => ({
        ...row,
        crossing_speed_ms: null,
        crossing_ground_speed_ms: row.solved ? 70.2 : null,
        crossing_airspeed_estimate_ms: row.solved ? 74.9 : null,
        bounds: {
          ...row.bounds,
          speed_criterion: "published_vref_over_type_mass_range_and_n_to_vref_plus_20kt_wind_field_indicated_airspeed",
          mass_basis: row.solved ? ("type_mass_range" as const) : null,
        },
      })),
    };
    render(
      <EvaluationReportWindow
        report={withWind}
        shownFlightKeys={keysOf(withWind)}
        title="Ground Truth Evaluation Report"
        subtitle="x"
        onClose={() => undefined}
      />,
    );
    const table = screen.getByRole("table", { name: /Per-trajectory verdicts/ });
    const headers = Array.from(table.querySelectorAll("th")).map((th) => th.textContent);
    const solvedRow = screen.getByText("FDX1738").closest("tr")!;
    const cell = solvedRow.children[headers.indexOf("V crossing (m/s)")] as HTMLElement;
    expect(cell.textContent).toBe("74.9 est");
    expect(cell.title).toContain("Indicated airspeed in the airport's wind field");
    expect(cell.title).toContain("ground speed 70.2 m/s");
    expect(cell.title).toContain("window 66.3–76.6 m/s");
    expect(cell.title).toContain("(A320, type mass range)");
  });

  it("shows a computed row's METAR-corrected estimate when it was read as a ground speed", () => {
    const withWind: EvaluationReport = {
      ...REPORT,
      trajectories: REPORT.trajectories.map((row) => ({
        ...row,
        crossing_speed_ms: null,
        crossing_ground_speed_ms: row.solved ? 70.2 : null,
        crossing_airspeed_estimate_ms: row.solved ? 74.9 : null,
        bounds: {
          ...row.bounds,
          speed_criterion: "published_vref_at_crossing_mass_and_n_to_vref_plus_20kt_ground_speed_metar_airspeed_estimate",
          mass_basis: row.solved ? ("type_mass_range" as const) : null,
        },
      })),
    };
    render(
      <EvaluationReportWindow
        report={withWind}
        shownFlightKeys={keysOf(withWind)}
        title="Ground Truth Evaluation Report"
        subtitle="x"
        onClose={() => undefined}
      />,
    );
    const table = screen.getByRole("table", { name: /Per-trajectory verdicts/ });
    const headers = Array.from(table.querySelectorAll("th")).map((th) => th.textContent);
    const solvedRow = screen.getByText("FDX1738").closest("tr")!;
    const cell = solvedRow.children[headers.indexOf("V crossing (m/s)")] as HTMLElement;
    expect(cell.textContent).toBe("74.9 est");
    expect(cell.title).toContain("METAR-corrected airspeed estimate");
    expect(cell.title).toContain("ground speed 70.2 m/s");
    expect(cell.title).toContain("window 66.3–76.6 m/s");
    expect(cell.title).toContain("(A320, type mass range)");
  });

  it("toggling the speed gate off re-derives two-gate verdicts client-side", () => {
    // FDX1449 becomes a SPEED-ONLY failure; UPS1276 stays an unsolved fail whose
    // verdict never came from the gate composite and must not move.
    const speedOnlyFail: EvaluationReport = {
      ...REPORT,
      verdict_counts: { pass: 1, fail: 2, indeterminate: 0 },
      trajectories: REPORT.trajectories.map((row) =>
        row.id === "FDX1449"
          ? {
              ...row,
              lateral_result: "pass" as const,
              vertical_result: "pass" as const,
              speed_result: "fail" as const,
              verdict: "fail" as const,
              violations: ["speed"],
            }
          : row),
    };
    render(
      <EvaluationReportWindow
        report={speedOnlyFail}
        shownFlightKeys={keysOf(speedOnlyFail)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );

    // DEFAULT: the published three-gate verdicts, the Evaluation card's.
    expect(
      screen.getByText("pass rate 33.3%"),
    ).toBeTruthy();
    expect(screen.queryByText(/two-gate view/)).toBeNull();
    expect(screen.getByText("FDX1449").closest("tr")!.className).toContain("eval-row-fail");

    // Toggle OFF: the two-gate view — the speed-only failure passes; the unsolved
    // fail (whose verdict never came from the gate composite) stays.
    fireEvent.click(
      screen.getByLabelText(/Include the speed gate in verdicts/),
    );
    expect(screen.getByText(/pass rate 66.7%/)).toBeTruthy();
    expect(screen.getByText(/two-gate view/)).toBeTruthy();
    const speedRow = screen.getByText("FDX1449").closest("tr")!;
    expect(speedRow.className).not.toContain("eval-row-fail");
    const unsolvedRow = screen.getByText("UPS1276").closest("tr")!;
    expect(unsolvedRow.textContent).toContain("fail");

    // And on again: back to the published default.
    fireEvent.click(
      screen.getByLabelText(/Include the speed gate in verdicts/),
    );
    expect(screen.getByText(/pass rate 33.3%/)).toBeTruthy();
  });

  it("the cards count each outcome once, in the view chosen", () => {
    // A row whose lateral AND vertical passed but whose speed could not be judged
    // (the airframe's ICAO type resolves to no published window): the composite is
    // indeterminate, which drags pass/total down without any gate failing a flight.
    const withIndeterminate: EvaluationReport = {
      ...REPORT,
      total: 4,
      verdict_counts: { pass: 1, fail: 2, indeterminate: 1 },
      speed_result_counts: { pass: 2, fail: 0, indeterminate: 2 },
      trajectories: [
        ...REPORT.trajectories,
        {
          ...REPORT.trajectories[0],
          id: "SWA2201", flight_key: "SWA2201_05L_k", file: "d_eval.json",
          verdict: "indeterminate" as const,
          speed_result: "indeterminate" as const,
          crossing_speed_ms: null,
          bounds: {
            ...REPORT.trajectories[0].bounds,
            reference_typecode: null, reference_sources: null, mass_basis: null,
            vref_low_ms: null, vref_high_ms: null,
            speed_lower_ms: null, speed_upper_ms: null,
          },
          speed_reason: "the airframe's ICAO type could not be resolved; no published window",
        },
      ],
    };
    render(
      <EvaluationReportWindow
        report={withIndeterminate}
        shownFlightKeys={keysOf(withIndeterminate)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );

    // DEFAULT: the published three-gate verdicts — 1 pass, 2 fail, 1 indeterminate, each count once.
    expect(screen.getByText("pass rate 25.0%")).toBeTruthy();
    expect(cardValue("failed")).toBe("2");
    expect(cardValue("indeterminate")).toBe("1");

    // Toggle OFF: the two-gate view — the speed-indeterminate row is decided (a pass), so
    // nothing is left undecided — 2 pass / 2 fail of 4.
    fireEvent.click(
      screen.getByLabelText(/Include the speed gate in verdicts/),
    );
    expect(screen.getByText("pass rate 50.0% (two-gate view)")).toBeTruthy();
    expect(cardValue("indeterminate")).toBe("0");
  });

  it("closes via the Close button", () => {
    const onClose = vi.fn();
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={keysOf(REPORT)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={onClose}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalled();
  });

  it("renders without reference data and without solved flights", () => {
    const bare: EvaluationReport = {
      ...REPORT,
      solved: 0, solve_rate: 0, successful: 0, success_rate: 0,
      failed: 1, indeterminate: 0, verdict_counts: { pass: 0, fail: 1, indeterminate: 0 },
      lateral_m: null, vertical_m: null, final_time_s: null, reference: null,
      trajectories: [REPORT.trajectories[2]],
    };
    render(
      <EvaluationReportWindow
        report={bare}
        shownFlightKeys={keysOf(bare)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByText("No solved trajectories to chart.")).toBeTruthy();
    expect(screen.queryByText(/mean Δt vs observed/)).toBeNull();
  });

  it("excludes missing and non-finite deviations from plots and identifies them", () => {
    const observed: EvaluationReport = {
      ...REPORT,
      subject: "observed",
      total: 3,
      measured: 1,
      solved: 3,
      solve_rate: 1,
      successful: 1,
      failed: 0,
      indeterminate: 2,
      verdict_counts: { pass: 1, fail: 0, indeterminate: 2 },
      success_rate: 1 / 3,
      reference: null,
      trajectories: [
        {
          id: "MEASURED", flight_key: "MEASURED_05L_k", file: "measured.json", solved: true, success: true,
          subject: "observed", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
          verdict: "pass", event_status: "estimated", lateral_result: "pass", vertical_result: "pass",
          speed_result: "indeterminate",
          bounds: REPORT.trajectories[0].bounds, violations: [],
          lateral_m: 12.5, vertical_m: 1.25, final_time_s: 320,
        },
        {
          id: "NO_CROSSING", flight_key: "NO_CROSSING_05L_k", file: "missing.json", solved: true, success: false,
          subject: "observed", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
          verdict: "indeterminate", event_status: "unavailable", lateral_result: "indeterminate", vertical_result: "indeterminate",
          speed_result: "indeterminate",
          bounds: REPORT.trajectories[0].bounds, violations: [],
          lateral_m: null, vertical_m: null,
          reason: "vertical RMS 8.0 m > 6.0 m",
        },
        {
          id: "NON_FINITE", flight_key: "NON_FINITE_05L_k", file: "invalid.json", solved: true, success: false,
          subject: "observed", airport: "KRDU", runway: "05L", benchmark: "rnp_apch_lnav_vnav_baro",
          verdict: "indeterminate", event_status: "unavailable", lateral_result: "indeterminate", vertical_result: "indeterminate",
          speed_result: "indeterminate",
          bounds: REPORT.trajectories[0].bounds, violations: [],
          lateral_m: Number.POSITIVE_INFINITY, vertical_m: 2, final_time_s: 315,
          reason: "invalid derived deviation",
        },
      ],
    };

    render(
      <EvaluationReportWindow
        report={observed}
        shownFlightKeys={keysOf(observed)}
        title="Ground Truth Evaluation Report"
        subtitle="KRDU"
        onClose={vi.fn()}
      />,
    );

    expect(screen.getByText(/2 flights not in the deviation charts/i).textContent)
      .toContain("1 not measured; 1 invalid/non-finite");

    // Ground-truth tracks are speed-graded (ground-speed proxy), so the card shows
    // for them too, and the per-row speed column carries the results.
    expect(screen.getByText(/speed gate pass/)).toBeTruthy();
    const verdictHeaders = Array.from(
      screen.getByRole("table", { name: /Per-trajectory verdicts/ }).querySelectorAll("thead th"),
    ).map((h) => h.textContent);
    expect(verdictHeaders).toContain("speed");

    const lateralChart = screen.getByRole("img", {
      name: "Final lateral deviation, worst → best",
    });
    const verticalChart = screen.getByRole("img", {
      name: "Final vertical deviation, low → high",
    });
    // one dot (one path a verdict colour, one segment a dot): only the measured flight
    const dotsOf = (chart: HTMLElement) =>
      Array.from(chart.querySelectorAll("path")).map((path) => (path.getAttribute("d") ?? "").split("M").length - 1);
    expect(dotsOf(lateralChart)).toEqual([1]);
    expect(dotsOf(verticalChart)).toEqual([1]);

    const missingRow = screen.getByText("NO_CROSSING").closest("tr")!;
    const invalidRow = screen.getByText("NON_FINITE").closest("tr")!;
    expect(within(missingRow).getByText("not measured")).toBeTruthy();
    expect(within(invalidRow).getByText("invalid (non-finite)")).toBeTruthy();
  });

  it("renders an indeterminate time result with the neutral third-state colour", () => {
    const uncertain = {
      ...REPORT.trajectories[0],
      id: "UNCERTAIN",
      success: false,
      verdict: "indeterminate" as const,
      lateral_result: "indeterminate" as const,
      violations: [],
    };
    const report: EvaluationReport = {
      ...REPORT,
      total: 1,
      measured: 1,
      solved: 1,
      successful: 0,
      failed: 0,
      indeterminate: 1,
      verdict_counts: { pass: 0, fail: 0, indeterminate: 1 },
      success_rate: 0,
      trajectories: [uncertain],
    };
    render(
      <EvaluationReportWindow
        report={report}
        shownFlightKeys={keysOf(report)}
        title="Indeterminate Evaluation Report"
        subtitle="KRDU"
        onClose={vi.fn()}
      />,
    );

    // one path a verdict colour: the indeterminate dot is in the neutral grey's
    const timeChart = screen.getByRole("img", { name: "Flight time scatter" });
    const paths = Array.from(timeChart.querySelectorAll("path"));
    expect(paths).toHaveLength(1);
    expect(paths[0].getAttribute("stroke")).toBe("#989da6");
  });

  it("lists only the flights drawn on the map; the counts and charts stay the whole report's", () => {
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={new Set(["FDX1449_05L_k"])}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    const table = screen.getByRole("table", { name: /Per-trajectory verdicts/ });
    expect(table.querySelector("caption")!.textContent).toBe(
      "Per-trajectory verdicts: the 1 flight drawn on the map, of 3 evaluated");
    expect(within(table).getByText("FDX1449")).toBeTruthy();
    expect(within(table).queryByText("FDX1738")).toBeNull();
    expect(within(table).queryByText("UPS1276")).toBeNull();
    // the cards still count every row
    expect(screen.getByText(/pass rate 33.3%/)).toBeTruthy();
    expect(screen.getByRole("img", { name: "3D trajectory deviation view" }).getAttribute("data-point-count")).toBe("2");
  });

  it("draws the 3D view without a gate when the rows' runways differ in width", () => {
    const narrow: EvaluationReport = {
      ...REPORT,
      trajectories: REPORT.trajectories.map((row) =>
        row.id === "FDX1449" ? { ...row, bounds: { ...row.bounds, lateral_m: 15.24 } } : row),
    };
    render(
      <EvaluationReportWindow
        report={narrow}
        shownFlightKeys={keysOf(narrow)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByRole("img", { name: "3D trajectory deviation view" })).toBeTruthy();
    expect(screen.getByText(/no gate drawn: the flights' runways differ in width/)).toBeTruthy();
    expect(screen.queryByText(/wireframe = gate/)).toBeNull();
  });

  it("shows ONE total, the flights evaluated, and says why a flight is not in the charts (the user, 2026-11-23)", () => {
    const base = REPORT.trajectories[0];
    const heightless = { ...base, id: "NOHEIGHT", flight_key: "NOHEIGHT_05L_k", file: "h.json", vertical_m: null,
      vertical_result: "indeterminate" as const, verdict: "indeterminate" as const, success: false };
    const observed: EvaluationReport = {
      ...REPORT,
      subject: "observed",
      total: 2, measured: 2, solved: 2, solve_rate: 1, successful: 1, failed: 0, indeterminate: 1,
      verdict_counts: { pass: 1, fail: 0, indeterminate: 1 }, success_rate: 0.5, reference: null,
      trajectories: [{ ...base, subject: "observed" as const }, { ...heightless, subject: "observed" as const }],
    };
    render(
      <EvaluationReportWindow
        report={observed}
        shownFlightKeys={keysOf(observed)}
        title="Ground Truth Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    expect(cardValue("flights evaluated")).toBe("2");
    // no other population: no arrival candidates' crossing rate, no solve rate of recorded tracks
    expect(screen.queryByText(/threshold crossing found/i)).toBeNull();
    expect(screen.queryByText(/solve rate/)).toBeNull();
    expect(screen.getByText("pass rate 50.0%")).toBeTruthy();
    expect(cardValue("indeterminate")).toBe("1");
    expect(screen.getByText(/1 flight not in the deviation charts/).textContent)
      .toContain("1 with no readable height at the threshold");
    expect(within(screen.getByText("NOHEIGHT").closest("tr")!).getByText("no height")).toBeTruthy();
  });

  describe("hover", () => {
    // jsdom has no PointerEvent: one that keeps the mouse coordinates, removed after each test whatever it found
    beforeEach(() => vi.stubGlobal("PointerEvent", class extends MouseEvent {}));
    afterEach(() => vi.unstubAllGlobals());

  it("reads the dot under the pointer, in a box of another aspect too (the viewBox centred, `meet`)", () => {
    render(
      <EvaluationReportWindow
        report={REPORT}
        shownFlightKeys={keysOf(REPORT)}
        title="Optimization Evaluation Report"
        subtitle="x"
        onClose={vi.fn()}
      />,
    );
    const chart = screen.getByRole("img", { name: "Final lateral deviation, worst → best" });
    const layer = chart.querySelector('rect[fill="transparent"]')!;
    // the plot's left edge (x = 50 in the 320 × 186 viewBox) is the worst flight, its right edge the best
    const hoverAt = (box: { width: number; height: number }, clientX: number) => {
      chart.getBoundingClientRect = () => ({ left: 0, top: 0, ...box }) as DOMRect;
      fireEvent.pointerMove(layer, { clientX, clientY: 93 });
      return chart.textContent ?? "";
    };
    expect(hoverAt({ width: 320, height: 186 }, 50)).toContain("FDX1449: 179.53 m");
    expect(hoverAt({ width: 320, height: 186 }, 308)).toContain("FDX1738: 22.43 m");
    // twice as wide: drawn at scale 1, 160 px of empty space each side
    expect(hoverAt({ width: 640, height: 186 }, 210)).toContain("FDX1449: 179.53 m");
    fireEvent.pointerLeave(layer);
    expect(chart.textContent).not.toContain("FDX1449:");
  });
  });
});
