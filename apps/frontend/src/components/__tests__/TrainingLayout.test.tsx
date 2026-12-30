/**
 * One layout for the Training views of the three stages (outline §6.2): the set chooser with its details link and a SMOKE
 * tag (no intent text: AV63); the item list with four columns; one line per readout;
 * the details page in every stage — its header ⓘ never disabled, on "The set" — opened too from outside
 * the dock (the sentence bar's notes); the session's tabs (stage C: Labelled and its rounds).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";

const { appState, setTrainingSelection, setTrainingIntervalS, setTrainingAutopilot, setTrainingCursorS, fetchMock } = vi.hoisted(() => ({
  appState: {
    activeAirportCode: "KXXX" as string,
    trainingLayers: { observed: true, headingBands: true, vertical: true, candidates: true },
    trainingIntervalS: 4 as number | null,
    trainingSelection: null as unknown, trainingPick: null,
    cursorS: 0,
  },
  setTrainingSelection: vi.fn(),
  setTrainingIntervalS: vi.fn(),
  setTrainingAutopilot: vi.fn(),
  setTrainingCursorS: vi.fn(),
  fetchMock: vi.fn(),
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({ ...appState, setTrainingSelection, setTrainingIntervalS, setTrainingAutopilot, setTrainingLayer: vi.fn() }),
  useTrainingCursor: () => ({ trainingCursorS: appState.cursorS, setTrainingCursorS }),
}));

import TrainingPanel from "../TrainingPanel";
import { stageBIndexWrittenLast, stageBProcedureFile, stageBSampleFile, stageBValSampleFile } from "../../data/__tests__/stageB";
import {
  stageCIndex, stageCSample, stageCSampleFile, stageCSelection, WINDOW_SET_ID,
} from "../../data/__tests__/stageC";
import { flownOutputs } from "../../data/trainingSentenceKind";
import { chooseTrainingTab, useTrainingTabs, type TrainingTabs } from "../../data/trainingTabs";
import { requestTrainingDetails } from "../training/PanelParts";
import { resultsAnswer, resultsUrl } from "../../data/__tests__/trainingResults";
import { roundTabLabel } from "../training/TrainingWindowSession";
import { otherOf } from "../../data/trainingWindowSample";

const json = (body: unknown, ok = true) => ({ ok, status: ok ? 200 : 404, headers: { get: () => "application/json" }, text: async () => JSON.stringify(body) });
const notFound = () => ({ ok: false, status: 404, headers: { get: () => "text/html" }, text: async () => "<!doctype html>" });
/** ``files`` served by path, with the airport's procedure file beside them (every stage's fixtures share it). */
function serve(files: Record<string, unknown>, answers: Record<string, unknown> = {}) {
  const procedure: Record<string, unknown> = { "published/airports/KXXX/training/procedure_v1.json": stageBProcedureFile() };
  fetchMock.mockImplementation(async (url: string) => {
    if (url in files) return json(files[url]);
    if (url in procedure) return json(procedure[url]);
    if (url in answers) return json(answers[url], (answers[url] as { ok: boolean }).ok);
    return notFound();
  });
}
const lastPublished = (): any => {
  const calls = setTrainingSelection.mock.calls;
  return calls.length ? calls[calls.length - 1][0] : null;
};
let shownTabs: TrainingTabs | null = null;
function TabsSpy() {
  shownTabs = useTrainingTabs();
  return null;
}

const C_FILES = {
  "published/airports/KXXX/training/index_post_v5.json": stageCIndex(),
  [`published/airports/KXXX/training/${WINDOW_SET_ID}/sample.json`]: stageCSampleFile(),
};
const B_FILES = {
  "published/airports/KXXX/training/index_prior_v3.json": stageBIndexWrittenLast("fixture_set"),      // the set that opens
  "published/airports/KXXX/training/fixture_set/sample.json": stageBSampleFile(),
  "published/airports/KXXX/training/fixture_val/sample.json": stageBValSampleFile(),
};

async function openStage(value: "prior" | "window") {
  render(<><TrainingPanel hidden={false} /><TabsSpy /></>);
  fireEvent.change(await screen.findByLabelText("Kind"), { target: { value } });
}

describe("one layout for the three stages", () => {
  beforeEach(() => {
    appState.trainingSelection = null;
    for (const mock of [setTrainingSelection, setTrainingIntervalS, setTrainingCursorS]) mock.mockClear();
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("stage C: the windows in four columns, its tabs Labelled and the rounds, one line per readout, its details page", async () => {
    serve(C_FILES);
    await openStage("window");
    const sample = stageCSample();
    const head = sample.windows[0].commanded[0].head;
    expect((await screen.findAllByText(head.callsign)).length).toBe(sample.windows.length);
    expect(screen.queryByRole("table")).toBeNull();                                      // no table in the left panel
    const column = screen.getAllByText(/landed ·/).find((node) => node.classList.contains("training-flight-executor"))!;
    expect(column.textContent).toMatch(/^\d+\/1 landed · \d+ other$/);
    await waitFor(() => expect(shownTabs?.tabs.map((tab) => tab.label)).toEqual(["Labelled", "Start"]));
    expect(shownTabs!.chosen).toBe("start");
    // the flown tabs are the outputs the bar colours by (each tab's colour is its output's: one list, AV69)
    await waitFor(() => expect(shownTabs!.tabs.slice(1).map((tab) => tab.id))
      .toEqual(flownOutputs(lastPublished(), sample.model.rowIntervalS).map((output) => output.key)));
    // window B's Labelled tab says the window starts from a moved start
    expect(sample.windows[2].kind).toBe("B");
    fireEvent.click(screen.getByRole("list", { name: "Windows" }).querySelectorAll("button")[2]);
    await waitFor(() => expect(shownTabs!.tabs[0].title).toContain("moved start"));
    act(() => chooseTrainingTab("labelled"));
    await waitFor(() => expect(setTrainingIntervalS).toHaveBeenLastCalledWith(null));
    expect(screen.getByTitle(/^This round/).textContent).toContain("not flown");
    expect(screen.getByTitle(/^The window/).textContent).toContain("B: the commanded aircraft's start moved");
    // the set's one line opens the details page; "The set": one line of provenance (D134)
    fireEvent.click(await screen.findByRole("button", { name: /^Landed/ }));
    fireEvent.click(await screen.findByRole("tab", { name: "The set" }));
    const page = await screen.findByRole("dialog");
    expect(page.textContent).toContain(`Set ${WINDOW_SET_ID}, made from`);
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["The set", "The models' statistics"]);
  });

  it("stage C: the cursor slider carries the window's first predicted step and, on a round's tab, its loss of separation", async () => {
    serve(C_FILES);
    const sample = stageCSample();
    const lost = sample.windows.findIndex((window) => window.rounds[0].losses.length > 0);
    appState.trainingSelection = stageCSelection(sample, lost);                       // the bar's state: that window's round
    await openStage("window");
    await screen.findAllByText(sample.windows[0].commanded[0].head.callsign);
    fireEvent.click(screen.getByRole("list", { name: "Windows" }).querySelectorAll("button")[lost]);
    const [aircraft] = sample.windows[lost].commanded;
    const [loss] = sample.windows[lost].rounds[0].losses;
    await waitFor(() => expect(document.querySelector('[data-mark^="loss-"] title')?.textContent)
      .toContain(`with ${otherOf(loss, aircraft.datasetId)}`));
    expect(document.querySelector('[data-mark="first-step"] title')!.textContent).toContain(`${aircraft.firstStepS} s`);
    act(() => chooseTrainingTab("labelled"));
    await waitFor(() => expect(document.querySelector('[data-mark^="loss-"]')).toBeNull());
    expect(document.querySelector('[data-mark="first-step"]')).not.toBeNull();
  });

  it("a readout without fields says why, and the statistics still count the set's own rounds", async () => {
    serve(C_FILES, { [resultsUrl("C", "KXXX", WINDOW_SET_ID)]: resultsAnswer("Cmissing") });
    await openStage("window");
    fireEvent.click(await screen.findByRole("button", { name: /^Landed/ }));
    fireEvent.click(await screen.findByRole("tab", { name: /The models' statistics/ }));
    const page = await screen.findByRole("dialog");
    await waitFor(() => expect(page.textContent).toContain("has no campaign.json"));
    const table = screen.getByRole("table", { name: "The models' statistics" });
    const [row] = within(table).getAllByRole("row").slice(2);
    expect(within(row).getByRole("rowheader").textContent).toBe("start");
    expect(within(row).getAllByRole("cell").slice(5).map((cell) => cell.textContent)).toEqual(["—", "—", "—", "—", "—"]);
  });

  it("stage B: the set's line opens the details page; the claimed val set says its readout", async () => {
    serve(B_FILES, { [resultsUrl("B", "KXXX", "fixture_val")]: resultsAnswer("Bval") });
    await openStage("prior");
    expect((await screen.findByRole("button", { name: /^Landed/ })).textContent).toMatch(/^Landedsample 0 \d+\/\d+/);
    fireEvent.change(screen.getByLabelText("Set"), { target: { value: "fixture_val" } });
    await waitFor(() => expect(lastPublished()?.setId).toBe("fixture_val"));
    fireEvent.click(await screen.findByRole("button", { name: /^Landed/ }));
    fireEvent.click(await screen.findByRole("tab", { name: "The set" }));
    const page = await screen.findByRole("dialog");
    // the first section: one line of provenance (D134); the results: the base's validation, for this set only
    expect(page.textContent).toContain("made from the free-generation readout fixture/readout_val");
    expect(page.textContent).not.toContain("What this view shows");
    // the formal readout of the claimed val set's free generation, counted for its sentences (D109)
    fireEvent.click(await screen.findByRole("tab", { name: /The models' statistics/ }));
    const table = await screen.findByRole("table", { name: "The models' statistics" });
    await waitFor(() => expect(within(within(table).getAllByRole("row")[3]).getAllByRole("cell")[3].textContent).toMatch(/\d+\/\d+$/));
  });

  it("the header's ⓘ explains the kinds offered and the terms of the kind on screen, nothing of one set", async () => {
    serve(B_FILES, { [resultsUrl("B", "KXXX", "fixture_set")]: resultsAnswer("B") });
    await openStage("prior");
    fireEvent.click(await screen.findByRole("button", { name: "What the Learning view shows" }));
    const notes = screen.getByRole("note", { name: "What the Learning view shows" });
    const terms = [...notes.querySelectorAll("dt")].map((term) => term.textContent);
    expect(terms.slice(0, 2)).toEqual(["Labelled", "Base Model"]);
    expect(terms).toContain("Sample 0, 1 …");
    expect(terms).not.toContain("Round");                                           // a window kind's term
    expect(notes.textContent).not.toContain("fixture");                             // no set, no experiment
  });

  it("the details page opens from outside the dock (the sentence bar's notes) on its section", async () => {
    serve(B_FILES, { [resultsUrl("B", "KXXX", "fixture_set")]: resultsAnswer("B") });
    await openStage("prior");
    await waitFor(() => expect(lastPublished()?.flight.flightKey).toContain("~prior-0"));
    const opener = document.createElement("button");
    document.body.appendChild(opener);
    act(() => requestTrainingDetails("statistics", opener));
    const page = await screen.findByRole("dialog");
    await waitFor(() => expect(within(page).getByRole("table", { name: "The models' statistics" })).toBeTruthy());
    expect(page.querySelector('[aria-label="The words at a row"]')).toBeNull();           // no row inspector (D134)
  });
});

describe("the tabs' short labels (the user, 2026-10-06)", () => {
  it("a round is r1, r2 …; the start is Start, whatever it starts from (the user, 2026-11-14: its name is in the notes)", () => {
    expect([1, 2, 12].map((round) => roundTabLabel(round))).toEqual(["r1", "r2", "r12"]);
    expect(roundTabLabel("start")).toBe("Start");
  });
});
