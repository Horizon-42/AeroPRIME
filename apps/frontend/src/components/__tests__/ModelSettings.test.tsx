/**
 * The models in the sentence bar's notes (`training/ModelSettings.tsx`): the start by name, and the comparison of the
 * airport's models — read only once opened, the set's own column marked, a click saying what it is.
 */
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import ModelSettings from "../training/ModelSettings";
import { stageCIndex, stageCSampleFromRound } from "../../data/__tests__/stageC";
import { parseTrainingWindowIndex } from "../../data/trainingWindowSample";
import type { TrainingWindowStage } from "../../data/trainingWindowSample";

const asked: string[] = [];
vi.mock("../../hooks/useTrainingPriorIndex", () => ({
  default: () => {
    asked.push("B");
    return { status: "absent" };
  },
}));
vi.mock("../../hooks/useTrainingWindowIndex", () => ({
  default: (_airport: string | null, stage: TrainingWindowStage) => {
    asked.push(stage);
    if (stage === "D") return { status: "absent" };
    const raw = stageCIndex();
    raw.sets.push({ ...structuredClone(raw.sets[0]), id: "other",
      model: { ...structuredClone(raw.sets[0].model), campaign: "x/post_other" } });
    const parsed = parseTrainingWindowIndex(raw);
    if (!parsed.ok) throw new Error(parsed.problem);
    return { status: "ready", index: parsed.value };
  },
}));

describe("ModelSettings", () => {
  it("names the start, reads the indexes only when opened, marks the set's own model and says what a click names", () => {
    const sample = stageCSampleFromRound();
    render(<ModelSettings airport="KXXX" model={sample.model} />);
    expect(screen.getByText("post_source_fixture r0")).toBeTruthy();                       // the start by name
    expect(asked).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: "Compare the models' settings ›" }));
    expect([...asked].sort()).toEqual(["B", "C", "D"]);
    const table = screen.getByRole("table");
    const headers = within(table).getAllByRole("columnheader");
    expect(headers.map((header) => header.textContent)).toEqual(["Base Modelfixture/p", "Single Commandstart only", "Single Commandstart only"]);
    expect(headers.map((header) => header.className)).toEqual(["", "current", ""]);

    const line = () => document.querySelector(".training-models-line[aria-live]")!.textContent;
    fireEvent.click(within(table).getByRole("button", { name: "Seed" }));
    expect(line()).toBe("Seed: The random seed of the training.");
    fireEvent.click(within(table).getByRole("button", { name: "Seed" }));                 // again: cleared
    expect(line()).toMatch(/^Click a setting or a model/);
    fireEvent.click(within(headers[2]).getByRole("button"));
    expect(line()).toContain("post_other (Single Command): starts from");
  });
});
