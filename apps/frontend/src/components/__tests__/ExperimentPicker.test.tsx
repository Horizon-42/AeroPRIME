import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import ExperimentPicker from "../ExperimentPicker";
import type { ExperimentOption } from "../../utils/trajectoryResultSources";

function run(id: string, group: string, groupTitle: string, width: string): ExperimentOption {
  return {
    id,
    group,
    groupTitle,
    label: id,
    runName: id,
    variantLabel: null,
    parameters: [{ section: "Architecture", name: "model width", value: width }],
  };
}

const RUNS = [run("arm_a", "first", "First campaign", "512"), run("arm_b", "second", "Second campaign", "256")];

function openBrowser(onSelect = vi.fn()) {
  render(<ExperimentPicker experiments={RUNS} activeId="arm_a" onSelect={onSelect} metricText={() => null} />);
  fireEvent.click(screen.getByLabelText("Experiment model"));
  const browser = screen.getByRole("dialog", { name: "Experiment browser" });
  return { browser, list: within(browser).getByRole("navigation", { name: "Experiment campaigns" }) };
}

describe("ExperimentPicker", () => {
  it("opens the active run's campaign; another campaign opens on its heading", () => {
    const onSelect = vi.fn();
    const { list } = openBrowser(onSelect);
    expect(within(list).getByRole("button", { name: /arm_a/ })).toBeTruthy();
    expect(within(list).queryByRole("button", { name: /arm_b/ })).toBeNull();
    fireEvent.click(within(list).getByRole("button", { name: /Second campaign/ }));
    fireEvent.click(within(list).getByRole("button", { name: /arm_b/ }));
    expect(onSelect).toHaveBeenCalledWith("arm_b");
  });

  it("a filter opens every campaign that still has a match", () => {
    const { browser, list } = openBrowser();
    fireEvent.change(within(browser).getByLabelText("Filter experiments"), { target: { value: "width 256" } });
    expect(within(list).queryByRole("button", { name: /arm_a/ })).toBeNull();
    expect(within(list).getByRole("button", { name: /arm_b/ })).toBeTruthy();
  });
});
