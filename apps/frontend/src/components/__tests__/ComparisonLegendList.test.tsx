import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ComparisonLegendModel } from "../../utils/comparisonLegend";

const { app } = vi.hoisted(() => ({
  app: {
    trajectoryComparisonKinds: { reference: true, optimizer: false, simulator: true, predicted: true, lookback: true },
    setTrajectoryComparisonKind: vi.fn(),
  },
}));
vi.mock("../../context/AppContext", () => ({ useApp: () => app }));

import ComparisonLegendList from "../ComparisonLegendList";

const model = (over: Partial<ComparisonLegendModel> = {}): ComparisonLegendModel => ({
  kinds: ["reference", "simulator"], statuses: [], lossScene: false, ...over });

beforeEach(() => app.setTrajectoryComparisonKind.mockReset());

describe("ComparisonLegendList", () => {
  it("keeps the Outcome colours block, with the off-target row in it", () => {
    render(<ComparisonLegendList legend={model({ statuses: ["offTargetResult"] })} />);
    expect(screen.getByLabelText("Reference")).toBeTruthy();
    expect(screen.getByText("Outcome colours")).toBeTruthy();
    expect(screen.getByText("Off-target optimize result")).toBeTruthy();
  });

  it("switches the path kinds", () => {
    render(<ComparisonLegendList legend={model()} />);
    fireEvent.click(screen.getByLabelText("Reference"));
    expect(app.setTrajectoryComparisonKind).toHaveBeenCalledWith("reference", false);
  });
});
