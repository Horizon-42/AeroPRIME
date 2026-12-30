/**
 * TrainingPanel: the empty state, the readable set (read from `training/index_v5.json` and nothing else), an index or a set
 * of another schema refused by name — with the schema found and the one expected — an entry that is not a set entry, and the
 * flown flight's outcome and DA check in the dock.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";

const { appState, setTrainingSelection, setTrainingIntervalS, setTrainingAutopilot, setTrainingLayer, fetchMock } = vi.hoisted(() => ({
  appState: {
    activeAirportCode: "KXXX" as string,
    trainingLayers: { observed: true, headingBands: true, vertical: true, candidates: true },
    trainingIntervalS: 2 as number | null,
    // no word picked: the live executor asks for nothing
    trainingSelection: null as unknown, trainingPick: null,
    cursorS: 0,
  },
  setTrainingSelection: vi.fn(),
  setTrainingIntervalS: vi.fn(),
  setTrainingAutopilot: vi.fn(),
  setTrainingLayer: vi.fn(),
  fetchMock: vi.fn(),
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({ ...appState, setTrainingSelection, setTrainingIntervalS, setTrainingAutopilot, setTrainingLayer }),
  useTrainingCursor: () => ({ trainingCursorS: appState.cursorS, setTrainingCursorS: vi.fn() }),
}));

import TrainingPanel from "../TrainingPanel";
import { TRAINING_INDEX_FILE, TRAINING_INDEX_SCHEMA, TRAINING_SAMPLE_SCHEMA } from "../../data/trainingSample";
import { FLIGHT_KEY, stageAIndex, stageASample, stageASampleFile, stageASelection } from "../../data/__tests__/stageA";
import { chooseTrainingTab } from "../../data/trainingTabs";
import { setTrainingCompare } from "../../data/trainingCompare";

const INDEX_PATH = `published/airports/KXXX/training/${TRAINING_INDEX_FILE}`;
const SAMPLE_PATH = "published/airports/KXXX/training/fixture_set/sample.json";

function jsonResponse(body: unknown) {
  return { ok: true, headers: { get: () => "application/json" }, text: async () => JSON.stringify(body) };
}

function notFound() {
  return { ok: false, status: 404, headers: { get: () => "text/html" }, text: async () => "<!doctype html>" };
}

function serve(files: Record<string, unknown>) {
  fetchMock.mockImplementation(async (url: string) => (url in files ? jsonResponse(files[url]) : notFound()));
}

function lastPublished(): any {
  const calls = setTrainingSelection.mock.calls;
  return calls.length ? calls[calls.length - 1][0] : null;
}

describe("TrainingPanel", () => {
  beforeEach(() => {
    appState.activeAirportCode = "KXXX";
    appState.trainingIntervalS = 2;
    appState.trainingSelection = null;
    for (const mock of [setTrainingSelection, setTrainingIntervalS, setTrainingLayer]) mock.mockClear();
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe("with no export on disk", () => {
    beforeEach(() => serve({}));

    it("says the airport has no sets, naming no path or command (display audit R1)", async () => {
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("No Learning sets are published for KXXX.")).toBeTruthy();
    });
  });

  describe("with an export", () => {
    beforeEach(() => serve({ [INDEX_PATH]: stageAIndex(), [SAMPLE_PATH]: stageASampleFile() }));

    it("lists the flights, publishes the first, and puts the set's first Δ on screen", async () => {
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("test")).toBeTruthy();
      // the flight is published by an effect after the list renders
      await waitFor(() => expect(lastPublished()?.flight.flightKey).toBe(FLIGHT_KEY));
      expect(lastPublished()).toMatchObject({ airport: "KXXX", setId: "fixture_set" });
      expect(setTrainingIntervalS).toHaveBeenCalledWith(2);
      // the set's one line opens the details page; its first section, "The set"
      fireEvent.click(await screen.findByRole("button", { name: /^Landed/ }));
      fireEvent.click(await screen.findByRole("tab", { name: "The set" }));
      const page = await screen.findByRole("dialog");
      expect(page.textContent).toContain("made from the instruction language instruction_language and the executor executor");    // one line of provenance, by run name
    });

    it("lists the newest set first and opens it: the index lists the sets in the order they were written", async () => {
      const index = stageAIndex();
      index.sets = [{ ...index.sets[0], id: "older", file: "older/sample.json" }, index.sets[0]];
      serve({ [INDEX_PATH]: index, [SAMPLE_PATH]: stageASampleFile() });
      render(<TrainingPanel hidden={false} />);
      const select = (await screen.findByLabelText("Set")) as HTMLSelectElement;
      expect([...select.options].map((option) => option.value)).toEqual(["fixture_set", "older"]);
      await waitFor(() => expect(lastPublished()?.setId).toBe("fixture_set"));
    });

    it("says in the flight list how many of the flight's closed-loop sentences landed, each one's outcome in its tooltip", async () => {
      render(<TrainingPanel hidden={false} />);
      const tag = (await screen.findAllByText(/landed/)).find((node) => node.classList.contains("training-flight-executor"))!;
      expect(tag.textContent).toBe("0/3 landed");
      expect(tag.title).toContain("Δ 2 s: landing failed");
    });

    it("says the flown flight at the tab's Δ in one line, and follows the bar's tab", async () => {
      render(<TrainingPanel hidden={false} />);
      const line = await screen.findByTitle(/^This sentence/);
      expect(line.textContent).toContain("Δ 2 s: landing failed at 498 s · DA ✗");
      act(() => chooseTrainingTab("interval-8"));
      await waitFor(() => expect(screen.getByTitle(/^This sentence/).textContent).toContain("Δ 8 s"));
      expect(setTrainingIntervalS).toHaveBeenLastCalledWith(8);
      act(() => chooseTrainingTab("labelled"));
      await waitFor(() => expect(screen.getByTitle(/^This sentence/).textContent).toContain("not flown"));
      expect(setTrainingIntervalS).toHaveBeenLastCalledWith(null);
    });

    it("gives the cursor slider, on a closed-loop tab, its first predicted step and the rows of the words the reading added", async () => {
      // the bar's state as the session publishes it: the first flight at the set's first Δ
      appState.trainingSelection = stageASelection();
      render(<TrainingPanel hidden={false} />);
      await screen.findByText("test");
      const closed = stageASample().flights[0].closedLoop["2"];
      const corrections = new Set(closed.events.filter((event) => event.correction).map((event) => event.row));
      await waitFor(() => expect(document.querySelectorAll('[data-mark^="correction-"]').length).toBe(corrections.size));
      expect(document.querySelector('[data-mark="first-step"] title')!.textContent).toContain(`${closed.startS} s`);
      act(() => chooseTrainingTab("labelled"));
      await waitFor(() => expect(document.querySelector("[data-mark]")).toBeNull());     // the labelled sentence: none
    });

    it("during the trajectory comparison the envelopes are off and a switch set is the mode's; the user's come back after", async () => {
      appState.trainingSelection = stageASelection();
      render(<TrainingPanel hidden={false} />);
      await screen.findByText("test");
      const headingBands = () => screen.getByLabelText("Heading bands") as HTMLInputElement;
      expect(headingBands().checked).toBe(true);
      act(() => setTrainingCompare(true));
      expect(headingBands().checked).toBe(false);
      expect((screen.getByLabelText("Altitude tubes") as HTMLInputElement).checked).toBe(false);
      expect((screen.getByLabelText("Other candidate runways") as HTMLInputElement).checked).toBe(false);
      expect((screen.getByLabelText("Observed track") as HTMLInputElement).checked).toBe(true);    // a trajectory: the user's
      fireEvent.click(headingBands());
      expect(headingBands().checked).toBe(true);
      act(() => setTrainingCompare(false));
      expect(headingBands().checked).toBe(true);
      expect(setTrainingLayer).not.toHaveBeenCalled();
      act(() => setTrainingCompare(true));                                            // each start: off again
      expect(headingBands().checked).toBe(false);
      act(() => setTrainingCompare(false));
    });

    it("offers the four switches the view has and the three label switches, no more", async () => {
      render(<TrainingPanel hidden={false} />);
      await screen.findByText("test");
      expect(screen.getAllByRole("checkbox").map((box) => box.parentElement!.textContent)).toEqual([
        "Observed track", "Heading bands", "Altitude tubes", "Other candidate runways", "Aircraft labels", "Failure labels", "Runway labels"]);
      for (const name of ["Aircraft labels", "Failure labels", "Runway labels"]) {
        expect((screen.getByLabelText(name) as HTMLInputElement).checked).toBe(false);   // off until switched on
      }
      fireEvent.click(screen.getByLabelText("Failure labels"));
      expect((screen.getByLabelText("Failure labels") as HTMLInputElement).checked).toBe(true);
      fireEvent.click(screen.getByLabelText("Failure labels"));
      fireEvent.click(screen.getByLabelText("Heading bands"));
      expect(setTrainingLayer).toHaveBeenCalledWith("headingBands", false);
      fireEvent.click(screen.getByLabelText("Observed track"));
      expect(setTrainingLayer).toHaveBeenCalledWith("observed", false);
    });

    it("opens the details page on the models' statistics: two sections, a row for each Δ's closed loop", async () => {
      render(<TrainingPanel hidden={false} />);
      fireEvent.click(await screen.findByRole("button", { name: /^Landed/ }));
      const dialog = screen.getByRole("dialog", { name: "Learning details" });
      expect(within(dialog).getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["The set", "The models' statistics"]);
      const table = within(dialog).getByRole("table", { name: "The models' statistics" });
      const rows = within(table).getAllByRole("row").slice(2);
      expect(rows.map((row) => within(row).getByRole("rowheader").textContent)).toEqual(
        ["closed loop · Δ 2 s", "closed loop · Δ 4 s", "closed loop · Δ 8 s"]);
      // this set: the flights' closed-loop outcomes at Δ 2 s; the formal readout: no answer here, so "—"
      const flights = stageASample().flights;
      const landed = flights.filter((flight) => flight.closedLoop["2"].replay.outcome === "landed").length;
      const cells = within(rows[0]).getAllByRole("cell").map((cell) => cell.textContent);
      expect(cells[0]).toBe(`${((landed / flights.length) * 100).toFixed(1)} %${landed}/${flights.length}`);
      expect(cells[1]).toBe("—");                                                       // no go-around count in stage A
      expect(cells.slice(3)).toEqual(["—", "—", "—"]);
    });

    it("keeps its session while hidden in another task: the panel hides, nothing is torn down", async () => {
      const { container, rerender } = render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("test")).toBeTruthy();
      rerender(<TrainingPanel hidden />);
      expect((container.querySelector("section.training-panel") as HTMLElement).hidden).toBe(true);
      expect(setTrainingSelection).not.toHaveBeenLastCalledWith(null);
      rerender(<TrainingPanel hidden={false} />);
      expect((container.querySelector("section.training-panel") as HTMLElement).hidden).toBe(false);
      expect(screen.getByText("test")).toBeTruthy();
    });
  });

  describe("with files it refuses", () => {
    it("refuses an index of another schema whole, naming the schema found and the one expected", async () => {
      serve({ [INDEX_PATH]: { ...stageAIndex(), schema: "aeroviz-training-index-v1" } });
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("The Labelled sets of KXXX cannot be read.")).toBeTruthy();
      expect(screen.getByText(`schema is "aeroviz-training-index-v1", expected "${TRAINING_INDEX_SCHEMA}"`)).toBeTruthy();
      expect(setTrainingSelection).not.toHaveBeenCalledWith(expect.objectContaining({ flight: expect.anything() }));
    });

    it("names an entry that is not a set entry and the field, and still lists the others", async () => {
      const index = stageAIndex();
      index.sets.push({ ...index.sets[0], id: "old_set", kind: "vocabulary-readback" });
      serve({ [INDEX_PATH]: index, [SAMPLE_PATH]: stageASampleFile() });
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("Entry old_set was rejected.")).toBeTruthy();
      expect(screen.getByText(/old_set\.kind is "vocabulary-readback", not one of closed-loop-readback/)).toBeTruthy();
      expect(await screen.findByText("test")).toBeTruthy();
    });

    it("refuses a set with a val flight: the panel opens stage A's sets, train and select (D109)", async () => {
      const sample = stageASampleFile();
      sample.flights = sample.flights.map((flight: Record<string, unknown>) => ({ ...flight, split: "val" }));
      serve({ [INDEX_PATH]: stageAIndex(), [SAMPLE_PATH]: sample });
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("Set fixture_set cannot be read.")).toBeTruthy();
      expect(screen.getByText(/split is "val", not one of train, select/)).toBeTruthy();
      expect(lastPublished()).toBeNull();
    });

    it("refuses a set of another schema by name, and the others stay untouched", async () => {
      serve({ [INDEX_PATH]: stageAIndex(), [SAMPLE_PATH]: { ...stageASampleFile(), schema: "aeroviz-training-sample-v8" } });
      render(<TrainingPanel hidden={false} />);
      expect(await screen.findByText("Set fixture_set cannot be read.")).toBeTruthy();
      expect(screen.getByText(`sample.schema is "aeroviz-training-sample-v8", not one of ${TRAINING_SAMPLE_SCHEMA}`)).toBeTruthy();
      expect(lastPublished()).toBeNull();
    });
  });
});
