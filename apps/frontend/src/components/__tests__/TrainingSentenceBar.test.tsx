/**
 * The sentence bar: five rows in the vocabulary's order (no approach row), row 0 complete, a short header whose chips carry
 * their full reading in their tooltips, a tab per sentence (the labelled one and each Δ), the words the closed-loop reading
 * added marked, the flown flight's outcome and DA check in chips, the cursor moved by the artefact's own rows, ONE column's word
 * selected at a time, and the live executor's pick made by a click on a closed-loop word.
 */
import { callsignOfKey } from "../../utils/flightKey";
import { TRAINING_SENTENCE_COLOR } from "../../utils/trainingWordColors";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, within } from "@testing-library/react";

const { appState, cursor, DEFAULT_LAYERS, setTrainingPick, setTrainingIntervalS } = vi.hoisted(() => {
  const DEFAULT_LAYERS = { observed: true, headingBands: true, vertical: true, candidates: true };
  return {
    DEFAULT_LAYERS,
    cursor: { s: 0 },
    setTrainingPick: vi.fn(),
    setTrainingIntervalS: vi.fn(),
    appState: {
      mode: "training", trainingSelection: null as unknown, trainingLayers: { ...DEFAULT_LAYERS },
      trainingIntervalS: 2 as number | null, trainingAutopilot: null as unknown, trainingPick: null as unknown,
    },
  };
});

vi.mock("../../context/AppContext", async () => {
  const { useState, useSyncExternalStore } = await import("react");
  // ONE cursor for every component, as the provider's (the bar and its Play button read and write the same)
  const listeners = new Set<() => void>();
  const setTrainingCursorS = (next: number | ((currentS: number) => number)) => {
    cursor.s = typeof next === "function" ? next(cursor.s) : next;
    listeners.forEach((listener) => listener());
  };
  return {
    useApp: () => {
      const [trainingColumn, setTrainingColumn] = useState<string | null>(null);
      return { ...appState, trainingColumn, setTrainingColumn, setTrainingPick, setTrainingIntervalS };
    },
    useTrainingCursor: () => {
      const trainingCursorS = useSyncExternalStore((listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      }, () => cursor.s);
      return { trainingCursorS, setTrainingCursorS };
    },
  };
});

import TrainingSentenceBar, { bandFillOpacity, bandText, PROBABILITY_FILL_OPACITY, spacedLabels } from "../TrainingSentenceBar";
import TrainingLegend from "../TrainingLegend";
import { CHART_SYMBOL_PATH } from "../../scene/chartSymbols";
import { setTrainingPriorLayer } from "../../data/trainingPriorLayers";
import { setTrainingWindowLayer } from "../../data/trainingWindowLayers";
import { parseTrainingAutopilot } from "../../data/trainingAutopilot";
import { TRAINING_COLUMNS } from "../../data/trainingSample";
import { formatProbability } from "../../data/trainingText";
import { TRAINING_CORRECTION_COLOR, TRAINING_SENTENCE_FAMILY } from "../../utils/trainingWordColors";
import { requestOf, stageAAnswers, stageASelection } from "../../data/__tests__/stageA";
import { publishTrainingTabs, useTrainingTabs } from "../../data/trainingTabs";
import { trainingCompareState } from "../../data/trainingCompare";
import { DEFAULT_PLAYBACK_SPEED, setPlaybackSpeed } from "../../hooks/useCursorPlayback";
import { handFrames } from "./handFrames";

// jsdom has no PointerEvent: a press would carry no clientX. The browser's is a MouseEvent with a pointer id.
if (typeof globalThis.PointerEvent === "undefined") {
  class TestPointerEvent extends MouseEvent {
    pointerId: number;
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init);
      this.pointerId = init.pointerId ?? 0;
    }
  }
  (globalThis as unknown as { PointerEvent: typeof TestPointerEvent }).PointerEvent = TestPointerEvent;
}

/** The tabs a stage-A session gives the bar (outline §6.2 item 2): Labelled and one per Δ, the outcome of each. */
function publishStageATabs(chosen: string) {
  const selection = stageASelection() as any;
  publishTrainingTabs({ scope: "test", chosen, tabs: [
    { id: "labelled", label: "Labelled", title: "the labelled sentence", outcome: null, kind: null },
    ...selection.vocabulary.rowIntervalsS.map((interval: number) => ({
      id: `interval-${interval}`, label: `Δ ${interval} s`, title: `Δ ${interval} s`, kind: "closedLoop",
      outcome: selection.flight.closedLoop[String(interval)].replay.outcome })),
  ] });
}

function open(intervalS: number | null = 2) {
  appState.trainingSelection = stageASelection();
  appState.trainingIntervalS = intervalS;
  publishStageATabs(intervalS === null ? "labelled" : `interval-${intervalS}`);
  return render(<TrainingSentenceBar />);
}

function band(container: HTMLElement, column: string, row: number): SVGGElement {
  const rowGroup = container.querySelector(`g[aria-label="${column} row"]`)!;
  const bands = [...rowGroup.querySelectorAll<SVGGElement>("g.training-sentence-band")];
  const found = bands.find((item) => item.getAttribute("aria-label")!.includes(`said at row ${row} `));
  if (!found) throw new Error(`no ${column} band at row ${row}`);
  return found;
}

// each test's bar opens with the cursor at 0
beforeEach(() => {
  cursor.s = 0;
});

describe("TrainingSentenceBar", () => {
  beforeEach(() => {
    appState.mode = "training";
    appState.trainingSelection = null;
    appState.trainingLayers = { ...DEFAULT_LAYERS };
    appState.trainingIntervalS = 2;
    appState.trainingAutopilot = null;
    appState.trainingPick = null;
    setTrainingPick.mockClear();
    setTrainingIntervalS.mockClear();
    // no backend in the tests
    vi.stubGlobal("fetch", vi.fn(async () => { throw new Error("no backend in the tests"); }));
  });

  it("draws only in Training and only with a flight", () => {
    const { container, rerender } = render(<TrainingSentenceBar />);
    expect(container.firstChild).toBeNull();
    appState.trainingSelection = stageASelection();
    appState.mode = "evaluation";
    rerender(<TrainingSentenceBar />);
    expect(container.firstChild).toBeNull();
  });

  it("has the five rows in the vocabulary's order and no approach row", () => {
    const { container } = open();
    const labels = [...container.querySelectorAll("text.training-sentence-row-label")].map((node) => node.textContent);
    expect(labels).toEqual(["Runway", "Heading", "Altitude", "Angle", "Speed"]);
    expect([...container.querySelectorAll('g[aria-label$=" row"]')].map((node) => node.getAttribute("aria-label")))
      .toEqual(TRAINING_COLUMNS.map((column) => `${column} row`));
    // row 0 says every column: each row opens with a band
    for (const column of TRAINING_COLUMNS) expect(band(container, column, 0)).toBeTruthy();
  });

  it("colours each flown tab in its kind's family, one colour each; Compare, right of the tabs, starts and ends the comparison", () => {
    open(4);
    const tabsNow = () => screen.getAllByRole("button").filter((item) => item.classList.contains("training-source-tab"));
    const swatches = tabsNow().map((tab) => (tab.querySelector(".training-source-tab-swatch") as HTMLElement | null)?.style.background ?? null);
    const rgb = (hex: string) => `rgb(${[1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)).join(", ")})`;
    expect(swatches).toEqual([null, ...TRAINING_SENTENCE_FAMILY.closedLoop.slice(0, 3).map(rgb)]);
    const group = screen.getByRole("group", { name: "Which sentence is read" });
    const toggle = screen.getByRole("switch", { name: "Compare" }) as HTMLInputElement;
    expect(group.nextElementSibling!.contains(toggle)).toBe(true);
    expect(toggle.checked).toBe(false);
    fireEvent.click(toggle);
    expect(trainingCompareState().on).toBe(true);
    fireEvent.click(toggle);
    expect(trainingCompareState().on).toBe(false);
  });

  it("shows the tabs the session gives, a dot in each flown sentence's outcome colour, and chooses by click and by key", () => {
    let chosen: string | null = null;
    function Spy() {
      chosen = useTrainingTabs()?.chosen ?? null;
      return null;
    }
    open(4);
    render(<Spy />);
    const tabsNow = () => screen.getAllByRole("button").filter((item) => item.classList.contains("training-source-tab"));
    expect(tabsNow().map((tab) => tab.textContent)).toEqual(["Labelled", "Δ 2 s", "Δ 4 s", "Δ 8 s"]);
    expect(tabsNow().map((tab) => tab.getAttribute("aria-pressed"))).toEqual(["false", "false", "true", "false"]);
    expect(tabsNow()[0].querySelector(".training-source-tab-dot")).toBeNull();               // not flown: no dot
    expect(tabsNow()[1].querySelector(".training-source-tab-dot")).not.toBeNull();
    fireEvent.click(tabsNow()[3]);
    expect(chosen).toBe("interval-8");
    const group = screen.getByRole("group", { name: "Which sentence is read" });
    fireEvent.keyDown(group, { key: "ArrowRight" });                                        // wraps to the first
    expect(chosen).toBe("labelled");
    fireEvent.keyDown(group, { key: "End" });
    expect(chosen).toBe("interval-8");
    fireEvent.keyDown(group, { key: "Home" });
    expect(chosen).toBe("labelled");
    fireEvent.keyDown(group, { key: "ArrowLeft" });
    expect(chosen).toBe("interval-8");
    expect(tabsNow().map((tab) => tab.getAttribute("aria-pressed"))).toEqual(["false", "false", "false", "true"]);
    expect(setTrainingIntervalS).not.toHaveBeenCalled();                                     // the session maps the choice
  });

  it("marks a correction word three ways: dashed, orange and with a mark; the labelled sentence has none", () => {
    const { container, unmount } = open(2);
    const corrections = [...container.querySelectorAll("g.training-sentence-band.correction")];
    expect(corrections.length).toBe(14);
    const first = corrections[0];
    expect(first.getAttribute("aria-label")).toContain("a CORRECTION: added by the closed-loop reading");
    const fill = first.querySelector("rect.training-sentence-band-fill")!;
    expect(fill.getAttribute("stroke-dasharray")).toBe("3 2");
    expect(fill.getAttribute("fill")).toBe(TRAINING_CORRECTION_COLOR);
    expect(first.querySelector("polygon.training-sentence-correction-mark")).toBeTruthy();
    expect(screen.getByText("14 corrections")).toBeTruthy();
    // an ordinary word is none of the three
    const ordinary = band(container, "heading", 0);
    expect(ordinary.classList.contains("correction")).toBe(false);
    expect(ordinary.querySelector("polygon.training-sentence-correction-mark")).toBeNull();
    unmount();
    const labelled = open(null);
    expect(labelled.container.querySelectorAll("g.training-sentence-band.correction")).toHaveLength(0);
    expect(screen.queryByText(/correction/)).toBeNull();
  });

  it("says how the flown flight ended and its DA check, with the values in the tooltips", () => {
    open(2);
    const outcome = screen.getByText("landing failed");
    expect(outcome.title).toContain("17.0 m left of the centreline, 48.5 m above the threshold");
    expect(outcome.title).toContain("evaluation failed");
    const da = screen.getByText("DA failed");       // the chip says its verdict in words, no mark (the user, 2026-10-24)
    expect(da.title).toBe("DA check failed · 17.0 m left of the centreline (cone half width 111.0 m) ✓ · 36.8 m above the glidepath ✗");
    expect(screen.getByText("runway 09")).toBeTruthy();
  });

  it("the axis under the rows is the time scrubber: press or drag moves the cursor, the keys step a row; nothing above the rows is a control", () => {
    const { container } = open(4);
    const scrubber = screen.getByRole("slider", { name: "Time" });
    // jsdom has no pointer capture: the browser's, for one pointer
    let captured: number | null = null;
    Object.assign(scrubber, {
      setPointerCapture: (id: number) => { captured = id; },
      hasPointerCapture: (id: number) => captured === id,
    });
    const readout = () => container.querySelector(".training-sentence-cursor-readout")!.textContent;
    const axis = container.querySelector("line.training-sentence-axis")!;
    const [x1, x2] = [Number(axis.getAttribute("x1")), Number(axis.getAttribute("x2"))];
    const end = Number(scrubber.getAttribute("aria-valuemax"));
    expect(end).toBe(500);
    // jsdom lays nothing out: the svg's left is 0, so a press at clientX is at x = clientX
    fireEvent.pointerDown(scrubber, { clientX: x1 + (x2 - x1) / 2, pointerId: 1 });
    expect(scrubber.getAttribute("aria-valuenow")).toBe("250");
    expect(readout()).toContain("t = 250 s");
    fireEvent.pointerMove(scrubber, { clientX: x1 + (x2 - x1) * 0.75, pointerId: 1 });   // a drag
    expect(scrubber.getAttribute("aria-valuenow")).toBe("375");
    fireEvent.pointerMove(scrubber, { clientX: x2 + 500, pointerId: 1 });       // past the end: held at the end
    expect(scrubber.getAttribute("aria-valuenow")).toBe("500");
    captured = null;                                                             // released: a move no longer drags
    fireEvent.pointerMove(scrubber, { clientX: x1, pointerId: 1 });
    expect(scrubber.getAttribute("aria-valuenow")).toBe("500");
    fireEvent.pointerDown(scrubber, { clientX: x1, pointerId: 1, button: 2 });  // not the primary button: nothing
    expect(scrubber.getAttribute("aria-valuenow")).toBe("500");
    fireEvent.keyDown(scrubber, { key: "Home" });
    expect(scrubber.getAttribute("aria-valuenow")).toBe("0");
    fireEvent.keyDown(scrubber, { key: "ArrowRight" });
    expect(scrubber.getAttribute("aria-valuenow")).toBe("4");                   // one row of Δ 4 s
    fireEvent.keyDown(scrubber, { key: "End" });
    expect(scrubber.getAttribute("aria-valuenow")).toBe("500");
    // the played part of the track ends at the knob
    const played = container.querySelector("rect.training-sentence-scrub-played")!;
    const knob = container.querySelector("circle.training-sentence-scrub-knob")!;
    expect(Number(played.getAttribute("x")) + Number(played.getAttribute("width"))).toBeCloseTo(Number(knob.getAttribute("cx")), 6);
    // the old row numbers along the top are gone: the only buttons in the plot are the bands
    expect(container.querySelectorAll(".training-sentence-svg [role='button']:not(.training-sentence-band)")).toHaveLength(0);
  });

  it("plays the cursor by the Play button left of the scrubber, stops at the axis's end and when the user takes the scrubber", () => {
    const frames = handFrames();
    setPlaybackSpeed(DEFAULT_PLAYBACK_SPEED);
    try {
      open(4);
      const scrubber = screen.getByRole("slider", { name: "Time" });
      Object.assign(scrubber, { setPointerCapture: () => {}, hasPointerCapture: () => false });
      const play = screen.getByRole("button", { name: "Play" });
      // in the gutter, left of the scrubber's track
      const axis = document.querySelector("line.training-sentence-axis")!;
      expect(Number(play.closest("foreignObject")!.getAttribute("x"))).toBeLessThan(Number(axis.getAttribute("x1")));
      fireEvent.click(play);
      expect(screen.getByRole("button", { name: "Pause" }).title).toBe("Pause");
      frames.advance(1000);                                                 // 1 s at 10×, the slider's speed
      expect(Number(scrubber.getAttribute("aria-valuenow"))).toBeCloseTo(10);
      fireEvent.click(screen.getByRole("button", { name: "Pause" }));
      frames.advance(1000);
      expect(Number(scrubber.getAttribute("aria-valuenow"))).toBeCloseTo(10);
      setPlaybackSpeed(50);
      fireEvent.click(screen.getByRole("button", { name: "Play" }));
      frames.advance(20_000);
      expect(scrubber.getAttribute("aria-valuenow")).toBe("500");          // the axis's end, and stopped there
      expect(screen.getByRole("button", { name: "Play" }).title).toContain("at 50×");
      fireEvent.click(screen.getByRole("button", { name: "Play" }));       // Play at the end: from 0
      frames.advance(100);
      expect(Number(scrubber.getAttribute("aria-valuenow"))).toBeCloseTo(5);
      fireEvent.pointerDown(scrubber, { clientX: 0, pointerId: 1 });       // the user takes the scrubber
      expect(screen.getByRole("button", { name: "Play" })).toBeTruthy();
      frames.advance(1000);
      expect(scrubber.getAttribute("aria-valuenow")).toBe("0");
    } finally {
      frames.restore();
      setPlaybackSpeed(DEFAULT_PLAYBACK_SPEED);
    }
  });

  it("a band click still selects its instruction and puts the cursor at its row; the scrubber never selects one", () => {
    const { container } = open(4);
    const scrubber = screen.getByRole("slider", { name: "Time" });
    Object.assign(scrubber, { setPointerCapture: () => undefined, hasPointerCapture: () => false });
    fireEvent.pointerDown(scrubber, { clientX: 400, pointerId: 1 });
    expect(container.querySelectorAll("g.training-sentence-band[aria-pressed='true']")).toHaveLength(0);
    const target = band(container, "heading", 52);
    fireEvent.click(target);
    expect(target.getAttribute("aria-pressed")).toBe("true");
    expect(setTrainingPick).toHaveBeenCalled();
    expect(container.querySelector(".training-sentence-cursor-readout")!.textContent).toContain("row 52");
  });

  it("shades the rows before the first predicted step as observed only, and ends the axis at the flown flight", () => {
    const { container } = open(4);
    expect(container.querySelector("g.training-sentence-observed title")!.textContent).toContain("observed only");
    // the axis ends where the sentence does (16 s + 121 rows of 4 s); the flown flight ended at cycle 482 of the executor's 1 s
    const ticks = [...container.querySelectorAll("text.training-sentence-tick")].map((node) => node.textContent);
    expect(ticks[ticks.length - 1]).toBe("500 s");
    const end = [...container.querySelectorAll("g[aria-label^='the flown flight ended']")];
    expect(end).toHaveLength(1);
    expect(end[0].getAttribute("aria-label")).toContain("ended at 498 s: ");
    expect(end[0].querySelector("line.training-sentence-marker")).toBeTruthy();
    // and its x is the flown end's place on the axis: 498 of 500 s
    const x = (node: Element, attr: string) => Number(node.getAttribute(attr));
    const axis = container.querySelector("line.training-sentence-axis")!;
    const atEnd = (x(end[0].querySelector("line")!, "x1") - x(axis, "x1")) / (x(axis, "x2") - x(axis, "x1"));
    expect(atEnd).toBeCloseTo(498 / 500, 4);
    const { container: labelled } = open(null);
    expect(labelled.querySelectorAll("g.training-sentence-observed")).toHaveLength(0);
  });

  it("moves the cursor by the artefact's own rows and selects ONE column's word, again to clear", () => {
    const { container } = open(2);
    expect(screen.getByText(/t = 0 s · before the sentence/)).toBeTruthy();
    fireEvent.click(band(container, "heading", 0));
    // the sentence opens at 16 s (state row 8 of a Δ of 2 s)
    expect(screen.getByText(/t = 16 s · row 0/)).toBeTruthy();
    expect(setTrainingPick).toHaveBeenLastCalledWith({ rowIntervalS: 2, column: "heading", row: 0, attempt: 0 });
    const heading = band(container, "heading", 0);
    expect(heading.getAttribute("aria-pressed")).toBe("true");
    expect(band(container, "speed", 0).getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(heading);
    expect(heading.getAttribute("aria-pressed")).toBe("false");
    expect(setTrainingPick).toHaveBeenLastCalledWith(null);
  });

  it("picks for the live executor by the Fly button and by a band click, in a closed-loop sentence only", () => {
    const { container, unmount } = open(2);
    const fly = screen.getByRole("button", { name: /Fly/ }) as HTMLButtonElement;
    expect(fly.disabled).toBe(true);
    fireEvent.click(band(container, "altitude", 0));
    expect(fly.disabled).toBe(false);
    setTrainingPick.mockClear();
    fireEvent.click(fly);
    expect(setTrainingPick).toHaveBeenCalledWith({ rowIntervalS: 2, column: "altitude", row: 0, attempt: 0 });
    unmount();
    // the labelled sentence is not flown
    const labelled = open(null);
    setTrainingPick.mockClear();
    fireEvent.click(band(labelled.container, "heading", 0));
    expect(setTrainingPick).not.toHaveBeenCalled();
    expect((screen.getByRole("button", { name: /Fly/ }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByRole("button", { name: /Fly/ }).title).toContain("choose a Δ");
  });

  it("marks only an instruction the judge found NOT held, with a red dot (a held one has none); the row's tally at its end", () => {
    const { container } = open(4);      // Δ 4 has heading instructions not held (Δ 2 has none)
    const bands = [...container.querySelectorAll("g.training-sentence-band")];
    const notHeld = bands.filter((band) => band.getAttribute("aria-label")!.includes("the judge: not held"));
    const held = bands.filter((band) => /the judge: held/.test(band.getAttribute("aria-label")!));
    expect(held.length).toBeGreaterThan(0);
    expect(notHeld.length).toBeGreaterThan(0);
    expect(held.every((band) => band.querySelector("circle.training-sentence-verdict") === null)).toBe(true);
    expect(notHeld.every((band) => band.querySelector("circle.training-sentence-verdict-outside") !== null)).toBe(true);
    expect(container.querySelectorAll("circle.training-sentence-verdict").length).toBe(notHeld.length);
    const tally = container.querySelector('text[aria-label^="heading:"]')!;
    expect(tally.textContent).toMatch(/\d+\/\d+$/);
    expect(container.querySelector('g[aria-label="runway row"] text.training-sentence-tally')).toBeNull();
  });

  it("shows the live executor's line for the picked word and nothing for another interval", () => {
    const [raw] = stageAAnswers();
    const selection = stageASelection();
    const request = requestOf(raw);
    const answer = parseTrainingAutopilot(raw, request, selection);
    if (!answer.ok) throw new Error(answer.problem);
    appState.trainingAutopilot = { status: "ready", request, segment: answer.value, playedAt: Date.now() };
    const { container, unmount } = open(2);
    expect(screen.getByText(/flown to the next instruction/)).toBeTruthy();
    expect(container.querySelector("rect.training-sentence-autopilot-cursor")).toBeTruthy();
    unmount();
    open(4);
    expect(screen.queryByText(/flown to the next instruction/)).toBeNull();
  });

  it("opens the read-back check and the notes", () => {
    open(2);
    fireEvent.click(screen.getByRole("button", { name: "Read-back" }));
    expect(screen.getByRole("dialog", { name: "Read-back check" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "How to read the bar" }));
    expect(screen.getByText(/an orange dashed band is an instruction the reading added/)).toBeTruthy();
  });
});

describe("spacedLabels", () => {
  it("keeps a label only where it clears the last kept, and the last one if asked", () => {
    expect(spacedLabels([0, 5, 20, 22, 40], 14)).toEqual([true, false, true, false, true]);
    expect(spacedLabels([0, 10, 12], 14, true)).toEqual([false, false, true]);
    expect(spacedLabels([], 14, true)).toEqual([]);
  });
});

describe("TrainingLegend", () => {
  const legendText = () => [...document.querySelectorAll(".training-legend-row > span")].map((node) => node.textContent);
  const NO_DEVIATION = new Set<0 | 1 | 2 | null>();

  it("lists the flown trajectory in its kind's colour, the DA check and the correction instructions only for a flown sentence that has them", () => {
    const selection = stageASelection();
    const { vocabulary, flight } = selection;
    const layers = { ...DEFAULT_LAYERS };
    const { rerender } = render(<TrainingLegend layers={layers} vocabulary={vocabulary} flight={flight} flown="closedLoop" flownColour={TRAINING_SENTENCE_COLOR.closedLoop} selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(screen.getByText("flown trajectory (executor)")).toBeTruthy();
    const swatchOf = () => screen.getByText("flown trajectory (executor)").closest("li")!.querySelector("line")!.getAttribute("stroke");
    expect(swatchOf()).toBe(TRAINING_SENTENCE_COLOR.closedLoop);
    for (const kind of ["base", "postTrained"] as const) {
      rerender(<TrainingLegend layers={layers} vocabulary={vocabulary} flight={flight} flown={kind} flownColour={TRAINING_SENTENCE_COLOR[kind]} selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
      expect(swatchOf()).toBe(TRAINING_SENTENCE_COLOR[kind]);
    }
    expect(screen.getByText("DA check")).toBeTruthy();
    expect(screen.getByText("selected instruction")).toBeTruthy();
    rerender(<TrainingLegend layers={layers} vocabulary={vocabulary} flight={flight} flown={null} flownColour={null} selected={false} deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    expect(screen.queryByText("flown trajectory (executor)")).toBeNull();
    expect(screen.queryByText("selected instruction")).toBeNull();
    rerender(<TrainingLegend layers={{ ...layers, headingBands: false }} vocabulary={vocabulary} flight={flight} flown={null} flownColour={null} selected
      deviationSteps={NO_DEVIATION} autopilotColour="#2563eb" />);
    expect(screen.queryByText("heading: judged ground track")).toBeNull();
    expect(screen.getByText("live executor segment")).toBeTruthy();
  });

  it("lists the flown trajectory's distance steps from the observed one only where the flown path is drawn in them", () => {
    const { vocabulary, flight } = stageASelection();
    const layers = { ...DEFAULT_LAYERS };
    const { rerender } = render(<TrainingLegend layers={layers} vocabulary={vocabulary} flight={flight} flown="closedLoop" flownColour={TRAINING_SENTENCE_COLOR.closedLoop} selected={false}
      deviationSteps={new Set([0, 2])} autopilotColour={null} />);
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(legendText()).toContain("flown, over 60 m off the observed");
    expect(legendText()).not.toContain("flown, 25–60 m off the observed");
    rerender(<TrainingLegend layers={layers} vocabulary={vocabulary} flight={flight} flown={null} flownColour={null} selected={false}
      deviationSteps={new Set([1, 2])} autopilotColour={null} />);
    expect(legendText().some((text) => /off the observed/.test(text ?? ""))).toBe(false);   // the labelled sentence: not flown
  });

  it("names the aircraft as the scene draws them and the thresholds in their chart symbol; a stage A set has no procedure", () => {
    const { vocabulary, flight } = stageASelection();
    render(<TrainingLegend layers={{ ...DEFAULT_LAYERS, candidates: false }} vocabulary={vocabulary} flight={flight} flown="closedLoop" flownColour={TRAINING_SENTENCE_COLOR.closedLoop}
      selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(screen.getByText("observed aircraft")).toBeTruthy();
    expect(screen.getByText("flown aircraft (executor)")).toBeTruthy();
    expect(screen.queryByText(/cursor/)).toBeNull();
    // the landing runway's threshold always, the candidates' only with their switch
    const threshold = screen.getByText("threshold, landing runway").closest("li")!.querySelector("path")!;
    expect(threshold.getAttribute("d")).toBe(CHART_SYMBOL_PATH.threshold);
    expect(screen.queryByText("threshold, candidate runway")).toBeNull();
    for (const name of ["FAF", "DA point", "procedure region", "recorded traffic"]) expect(screen.queryByText(name)).toBeNull();
    // one heading for each group, before its first line
    expect([...document.querySelectorAll(".training-legend-group")].map((node) => node.textContent))
      .toEqual(["Aircraft", "Trajectories", "Events", "Instruction checks", "Runways and procedure"]);
  });

  it("a prior set: the FAF and the DA point in their chart symbols while Procedure limits is on", async () => {
    const { stageBSelection } = await import("../../data/__tests__/stageB");
    const { vocabulary, flight } = stageBSelection();
    render(<TrainingLegend layers={DEFAULT_LAYERS} vocabulary={vocabulary} flight={flight} flown="base" flownColour={TRAINING_SENTENCE_COLOR.base} selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(screen.getByText("FAF").closest("li")!.querySelector("path")!.getAttribute("d")).toBe(CHART_SYMBOL_PATH.faf);
    expect(screen.getByText("DA point").closest("li")!.querySelector("path")!.getAttribute("d")).toBe(CHART_SYMBOL_PATH.waypoint);
    expect(screen.getByText("OCS floor")).toBeTruthy();
    act(() => setTrainingPriorLayer("procedure", false));
    expect(screen.queryByText("FAF")).toBeNull();
    act(() => setTrainingPriorLayer("procedure", true));
  });

  it("a window set: the surrounding traffic by role, hidden with its switch; stage D's other commanded aircraft and the procedure", async () => {
    const { stageCSample, stageCSelection } = await import("../../data/__tests__/stageC");
    const { stageDSample, stageDSelection } = await import("../../data/__tests__/stageD");
    const stageC = stageCSelection(stageCSample(), 1);      // window 1 has an inserted aircraft
    const { rerender } = render(<TrainingLegend layers={DEFAULT_LAYERS} vocabulary={stageC.vocabulary} flight={stageC.flight} flown="base" flownColour={TRAINING_SENTENCE_COLOR.base}
      selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(legendText()).toContain("inserted traffic (window A)");
    expect(legendText()).not.toContain("recorded traffic");
    expect(legendText()).not.toContain("other commanded aircraft");
    act(() => setTrainingWindowLayer("traffic", false));
    expect(legendText()).not.toContain("inserted traffic (window A)");
    act(() => setTrainingWindowLayer("traffic", true));

    const stageD = stageDSelection(stageDSample(), 0, 0);
    rerender(<TrainingLegend layers={DEFAULT_LAYERS} vocabulary={stageD.vocabulary} flight={stageD.flight} flown="postTrained" flownColour={TRAINING_SENTENCE_COLOR.postTrained}
      selected deviationSteps={NO_DEVIATION} autopilotColour={null} />);
    expect(legendText()).toContain("other commanded aircraft");
    expect(legendText()).toContain("FAF");
    expect(legendText()).not.toContain("inserted traffic (window A)");
  });

  it("a loss with another COMMANDED aircraft draws no traffic red: the legend has the loss, not \"traffic in a loss of separation\"", async () => {
    const { stageDSample, stageDSelection } = await import("../../data/__tests__/stageD");
    const { trainingWindowOriginOf } = await import("../../data/trainingWindowSample");
    const sample = stageDSample();
    const { vocabulary, flight } = stageDSelection(sample, 0, 0);
    const origin = trainingWindowOriginOf(flight)!;
    const [own, other] = origin.window.commanded.map((aircraft) => aircraft.datasetId);
    // the traffic switch on and a traffic aircraft present, so only the loss's other aircraft decides the red line
    origin.window.traffic.push({ ...origin.window.traffic[0] ?? {}, key: "KXXX:traffic", role: "recorded" } as never);
    origin.end.losses.push({ step: 0, timeS: 10, aircraft: [own, other], answering: [own], kind: "radar_or_vertical", relation: "same",
      requiredM: 5556, distanceM: 4000, verticalM: 0, wakeKnown: true, readsFault: true, costsW: true });
    const legend = () => <TrainingLegend layers={DEFAULT_LAYERS} vocabulary={vocabulary} flight={flight} flown="postTrained" flownColour={TRAINING_SENTENCE_COLOR.postTrained} selected deviationSteps={NO_DEVIATION} autopilotColour={null} />;
    render(legend());
    fireEvent.click(screen.getByRole("button", { name: /Legend/ }));
    expect(legendText()).toContain("loss of separation");
    expect(legendText()).toContain("aircraft at the loss");
    expect(legendText()).toContain("recorded traffic");
    expect(legendText()).not.toContain("traffic in a loss of separation");
  });
});

describe("the bar's chips and notes follow the kind of the sentence on screen (outline §6.2 item 2)", () => {
  beforeEach(() => {
    appState.mode = "training";
    appState.trainingLayers = { ...DEFAULT_LAYERS };
    appState.trainingAutopilot = null;
    appState.trainingPick = null;
    vi.stubGlobal("fetch", vi.fn(async () => { throw new Error("no backend in the tests"); }));
  });

  const chips = () => [...document.querySelectorAll(".training-sentence-head .training-chip")].map((node) => node.textContent ?? "");

  it("a prior sample: the outcome, the DA check and the go-arounds — no corrections", async () => {
    const { stageBSelection, stageBSample } = await import("../../data/__tests__/stageB");
    const sample = stageBSample();
    appState.trainingSelection = stageBSelection(sample, 0);
    appState.trainingIntervalS = 4;
    render(<TrainingSentenceBar />);
    const said = sample.flights[0].sentences[0];
    expect(chips().some((text) => text === `${said.goArounds} go-around${said.goArounds === 1 ? "" : "s"}`)).toBe(true);
    expect(chips().some((text) => /correction/.test(text))).toBe(false);
  });

  it("a model's word: the plain tick, the number in its tooltip, and the notes say how to read its shading and the switch", async () => {
    const { stageBSelection, stageBSample } = await import("../../data/__tests__/stageB");
    const sample = stageBSample();
    appState.trainingSelection = stageBSelection(sample, 0);
    appState.trainingIntervalS = 4;
    const { container } = render(<TrainingSentenceBar />);
    const said = sample.flights[0].sentences[0];
    // the tick is the word being said and nothing else: one plain tick a word, of one width (the gauge is gone, the user)
    const ticks = [...container.querySelectorAll("g.training-sentence-band rect.training-sentence-issue")];
    expect(ticks).toHaveLength(said.events.length);
    expect(new Set(ticks.map((tick) => tick.getAttribute("width")))).toEqual(new Set(["2"]));
    const heading = said.events.find((event) => TRAINING_COLUMNS[event.column] === "heading")!;
    expect(band(container, "heading", heading.row).getAttribute("aria-label"))
      .toContain(`the model: said with probability ${formatProbability(said.wordProbability![heading.row]![heading.column])}`);
    fireEvent.click(screen.getByRole("button", { name: "How to read the bar" }));
    const notes = container.querySelector(".training-sentence-legend")!.textContent;
    expect(notes).toContain("A pale band is an instruction the model was not sure of");
    expect(notes).toContain("Instructions | p");
    expect(notes).not.toContain("tick is filled");
  });

  it("the switch Words | p: the bands say their words, or their probabilities; it is kept across sentences", async () => {
    const { stageBSelection, stageBSample } = await import("../../data/__tests__/stageB");
    const sample = stageBSample();
    appState.trainingSelection = stageBSelection(sample, 0);
    appState.trainingIntervalS = 4;
    const { rerender, unmount } = render(<TrainingSentenceBar />);
    const said = sample.flights[0].sentences[0];
    const words = () => [...document.querySelectorAll("text.training-sentence-word")].map((node) => node.textContent);
    const option = (name: string) => within(screen.getByRole("group", { name: "What the bands say" })).getByRole("button", { name });
    expect(option("Instructions").getAttribute("aria-pressed")).toBe("true");
    const asWords = words();
    expect(asWords.length).toBeGreaterThan(0);
    fireEvent.click(option("p"));
    expect(option("p").getAttribute("aria-pressed")).toBe("true");
    // each shown label is its band's probability, in the band's tooltip's format
    const expected = new Set(said.events.map((event) => formatProbability(said.wordProbability![event.row]![event.column])));
    expect(words().length).toBe(asWords.length);
    for (const text of words()) expect(expected.has(text!)).toBe(true);
    // another sample of the flight: still the probabilities
    appState.trainingSelection = stageBSelection(sample, 1);
    rerender(<TrainingSentenceBar />);
    expect(option("p").getAttribute("aria-pressed")).toBe("true");
    const second = sample.flights[0].sentences[1];
    const secondExpected = new Set(second.events.map((event) => formatProbability(second.wordProbability![event.row]![event.column])));
    expect(words().length).toBeGreaterThan(0);
    for (const text of words()) expect(secondExpected.has(text!)).toBe(true);
    // a sentence without probabilities (stage A's closed loop at Δ 2) says its words while "p" is chosen, the switch disabled
    appState.trainingSelection = stageASelection();
    appState.trainingIntervalS = 2;
    rerender(<TrainingSentenceBar />);
    expect([option("Instructions"), option("p")].map((item) => (item as HTMLButtonElement).disabled)).toEqual([true, true]);
    expect(option("Instructions").getAttribute("aria-pressed")).toBe("true");
    const closedWords = words();
    expect(closedWords.length).toBeGreaterThan(0);
    expect(closedWords.includes("—")).toBe(false);
    // and the choice comes back with a set that has them
    appState.trainingSelection = stageBSelection(sample, 1);
    appState.trainingIntervalS = 4;
    rerender(<TrainingSentenceBar />);
    expect(option("p").getAttribute("aria-pressed")).toBe("true");
    for (const text of words()) expect(secondExpected.has(text!)).toBe(true);
    // back to the words: what a fresh bar says of that sentence
    fireEvent.click(option("Instructions"));
    const back = words();
    unmount();
    render(<TrainingSentenceBar />);
    expect(words()).toEqual(back);
  });

  it("bandText: a word, or its probability; a row given to the model says \"—\"", () => {
    expect(bandText("−5°", 0.048, false)).toBe("−5°");
    expect(bandText("−5°", 0.048, true)).toBe(formatProbability(0.048));
    expect(bandText("−5°", null, true)).toBe("—");
    expect(bandText("−5°", null, false)).toBe("−5°");
  });

  it("a model's word band is shaded by its probability, never opaque; the selected word's probability is a chip", async () => {
    const { stageBSelection, stageBSample } = await import("../../data/__tests__/stageB");
    const sample = stageBSample();
    appState.trainingSelection = stageBSelection(sample, 0);
    appState.trainingIntervalS = 4;
    const { container } = render(<TrainingSentenceBar />);
    const said = sample.flights[0].sentences[0];
    const [low, high] = PROBABILITY_FILL_OPACITY;
    expect(high).toBeLessThan(1);
    for (const event of said.events) {
      const probability = said.wordProbability![event.row]![event.column];
      const fill = band(container, TRAINING_COLUMNS[event.column], event.row).querySelector("rect.training-sentence-band-fill")!;
      expect(Number(fill.getAttribute("fill-opacity"))).toBeCloseTo(low + (high - low) * probability, 6);
    }
    // no word selected: no probability chip; a heading word clicked: its probability in the header
    expect(chips().some((text) => / · p /.test(text))).toBe(false);
    const heading = said.events.find((event) => TRAINING_COLUMNS[event.column] === "heading")!;
    fireEvent.click(band(container, "heading", heading.row));
    const p = said.wordProbability![heading.row]![heading.column];
    // the selected word keeps its probability's fill; its outline shows that it is selected
    const picked = container.querySelector('g.training-sentence-band[aria-pressed="true"] rect.training-sentence-band-fill')!;
    expect(Number(picked.getAttribute("fill-opacity"))).toBeCloseTo(low + (high - low) * p, 6);
    expect(picked.getAttribute("stroke-width")).toBe("2");
    const chip = container.querySelectorAll(".training-sentence-facts .training-chip-probability");
    expect(chip).toHaveLength(1);
    expect(chip[0].textContent).toMatch(new RegExp(`^heading .+ · p ${formatProbability(p).replace(/[.+]/g, "\\$&")}$`));
  });

  it("a word no model said keeps its fixed fill, and the bar has no probability chip", () => {
    expect(bandFillOpacity(null, false, false)).toBe(0.16);
    expect(bandFillOpacity(null, true, false)).toBe(0.4);
    expect(bandFillOpacity(null, false, true)).toBe(0.3);
    const { container } = open(2);
    const reading = (appState.trainingSelection as any).flight.closedLoop["2"];
    const heading = reading.events.find((event: any) => TRAINING_COLUMNS[event.column] === "heading")!;
    fireEvent.click(band(container, "heading", heading.row));
    expect(chips().some((text) => / · p /.test(text))).toBe(false);
  });

  it("the header's controls are never inside the facts, which stay on one line (a long fact cannot move them)", async () => {
    const { stageBSelection, stageBSample } = await import("../../data/__tests__/stageB");
    appState.trainingSelection = stageBSelection(stageBSample(), 0);
    appState.trainingIntervalS = 4;
    const { container } = render(<TrainingSentenceBar />);
    const head = container.querySelector("header.training-sentence-head")!;
    const facts = head.querySelector(":scope > .training-sentence-facts")!;
    expect(facts).not.toBeNull();
    // every chip is a fact; every control is in a child of the header after the facts (the switch's two halves in one)
    expect(head.querySelectorAll(".training-chip").length).toBe(facts.querySelectorAll(".training-chip").length);
    const children = [...head.children];
    const childOf = (node: Element): Element => (node.parentElement === head ? node : childOf(node.parentElement!));
    for (const control of [...head.querySelectorAll("button:not(.training-source-tab)"), head.querySelector(".training-sentence-cursor-readout")!]) {
      expect(children.indexOf(childOf(control))).toBeGreaterThan(children.indexOf(facts));
    }
    expect(childOf(head.querySelector(".training-sentence-label-option")!).className).toBe("training-sentence-label-switch");
  });

  it("a sentence no model said says its words: the labelled one and the closed-loop reading's — the switch disabled", () => {
    for (const intervalS of [null, 2]) {
      const { container, unmount } = open(intervalS);
      expect(container.querySelectorAll("rect.training-sentence-issue").length).toBeGreaterThan(0);
      const options = within(screen.getByRole("group", { name: "What the bands say" })).getAllByRole("button");
      expect(options.map((item) => (item as HTMLButtonElement).disabled)).toEqual([true, true]);
      expect(options[0].getAttribute("aria-pressed")).toBe("true");
      unmount();
    }
  });

  it("a model's sentence of a set exported before the word probabilities says its words: the switch disabled, no note", async () => {
    const { stageBProcedureFile, stageBSampleFile, stageBSelection } = await import("../../data/__tests__/stageB");
    const { parseTrainingPriorSample } = await import("../../data/trainingPriorSample");
    const file = stageBSampleFile();
    for (const flight of file.flights) for (const sentence of flight.prior) delete sentence.wordProbability;
    const parsed = parseTrainingPriorSample(file, stageBProcedureFile());
    if (!parsed.ok) throw new Error(parsed.problem);
    appState.trainingSelection = stageBSelection(parsed.value, 0);
    appState.trainingIntervalS = 4;
    const { container } = render(<TrainingSentenceBar />);
    expect(container.querySelectorAll("rect.training-sentence-issue").length).toBeGreaterThan(0);
    const options = within(screen.getByRole("group", { name: "What the bands say" })).getAllByRole("button");
    expect(options.map((item) => (item as HTMLButtonElement).disabled)).toEqual([true, true]);
    fireEvent.click(screen.getByRole("button", { name: "How to read the bar" }));
    expect(container.querySelector(".training-sentence-legend")!.textContent).not.toContain("Instructions | p");
  });

  it("stage B's closed loop: the outcome, the DA check and the corrections — no go-arounds", async () => {
    const { stageBSelection } = await import("../../data/__tests__/stageB");
    appState.trainingSelection = stageBSelection(undefined, "closedLoop");
    appState.trainingIntervalS = 4;
    render(<TrainingSentenceBar />);
    expect(chips().some((text) => /correction/.test(text))).toBe(true);
  });

  it("a round: the outcome, the reward and the loss of separation — no DA check, no corrections", async () => {
    const { stageCSample, stageCSelection } = await import("../../data/__tests__/stageC");
    const { stageASample } = await import("../../data/__tests__/stageA");
    const sample = stageCSample();
    // a round that crossed the threshold with a DA check (the fixture's rounds did not cross): the bar still shows no DA chip
    const crossing = stageASample().flights[0].closedLoop["2"].replay.crossing!;
    expect(crossing.decision).not.toBeNull();
    sample.windows[0].commanded[0].rounds[0].crossing = crossing;
    appState.trainingSelection = stageCSelection(sample, 0, "start");
    appState.trainingIntervalS = sample.model.rowIntervalS;
    render(<TrainingSentenceBar />);
    const said = sample.windows[0].commanded[0].rounds[0];
    const lost = sample.windows[0].rounds[0].losses.length > 0;
    expect(chips()).toContain(`reward ${said.reward.toFixed(2)}`);
    expect(chips().some((text) => (lost ? text.startsWith("loss of separation") : text === "no loss of separation"))).toBe(true);
    expect(chips().some((text) => /correction|DA /.test(text))).toBe(false);
  });

  it("stage D: the aircraft's place, its reward r, its silence instead of the loss, and the window's W", async () => {
    const { stageDSample, stageDSelection } = await import("../../data/__tests__/stageD");
    const { windowReward } = await import("../../data/trainingWindowSample");
    const sample = stageDSample();
    const window = sample.windows[0];
    appState.trainingSelection = stageDSelection(sample, 0, 0, "start");
    appState.trainingIntervalS = sample.model.rowIntervalS;
    render(<TrainingSentenceBar />);
    const said = window.commanded[0].rounds[0];
    expect(chips()).toContain("1 of 2");
    expect(chips()).toContain(`reward ${said.reward.toFixed(2)}`);
    expect(chips()).toContain(`silent from row ${said.silentFromRow}`);
    expect(chips().some((text) => text.startsWith("loss of separation"))).toBe(false);   // the silence says it
    expect(chips()).toContain(`W ${windowReward(window, 0).toFixed(2)} of 2`);
  });

  it("stage D: an aircraft in a loss it does not answer for names the one it answers for", async () => {
    const { stageDSample, stageDSelection } = await import("../../data/__tests__/stageD");
    const sample = stageDSample();
    const [anchor, copy] = sample.windows[0].commanded;
    const own = sample.windows[0].rounds[0].losses.find((loss) => loss.answering.includes(copy.datasetId))!;
    expect(sample.windows[0].rounds[0].losses.findIndex((loss) => loss === own)).toBeGreaterThan(0);  // not its first loss
    appState.trainingSelection = stageDSelection(sample, 0, 1, "start");
    appState.trainingIntervalS = sample.model.rowIntervalS;
    render(<TrainingSentenceBar />);
    const chip = [...document.querySelectorAll(".training-sentence-head .training-chip")].find((node) => node.textContent === `loss of separation · ${callsignOfKey(anchor.datasetId)}`)!;
    expect(chip.getAttribute("title")).toContain(`${own.distanceM.toFixed(0)} m of`);
  });

  it("a labelled sentence: no chip of a flown flight", () => {
    open(null);
    expect(chips().some((text) => /correction|go-around|reward|DA /.test(text))).toBe(false);
  });

  it("the notes start with the set, and open the details page on the set", async () => {
    const { useDetailsPage } = await import("../training/PanelParts");
    let shown: string | null = null;
    function Page() {
      shown = useDetailsPage(false).shown?.section ?? null;
      return null;
    }
    open(2);
    render(<Page />);
    fireEvent.click(screen.getByRole("button", { name: "How to read the bar" }));
    const notes = document.querySelector(".training-sentence-legend")!;
    expect(notes.firstElementChild!.textContent).toBe("Set fixture_set · The set ›");
    expect(notes.textContent).toContain("added");                                   // a closed-loop sentence's notes
    fireEvent.click(screen.getByRole("button", { name: "The set ›" }));
    expect(shown).toBe("set");
  });
});
