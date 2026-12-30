import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

const { appState, setSelectedRunway, setApproachViewOpen } = vi.hoisted(() => ({
  appState: {
    selectedRunway: null as string | null,
    isApproachViewOpen: false as boolean,
  },
  setSelectedRunway: vi.fn(),
  setApproachViewOpen: vi.fn(),
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({
    selectedRunway: appState.selectedRunway,
    setSelectedRunway,
    isApproachViewOpen: appState.isApproachViewOpen,
    setApproachViewOpen,
  }),
}));

import ApproachViewToggle from "../ApproachViewToggle";

describe("ApproachViewToggle", () => {
  beforeEach(() => {
    appState.selectedRunway = null;
    appState.isApproachViewOpen = false;
    vi.clearAllMocks();
  });

  it("is disabled with no runway to govern", () => {
    render(<ApproachViewToggle runwayIdent={null} />);
    const button = screen.getByRole("button") as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(button.textContent).toBe("View");
  });

  it("opens the approach view and focuses the global runway (bare) when closed", () => {
    render(<ApproachViewToggle runwayIdent="RW05L" />);
    const button = screen.getByRole("button") as HTMLButtonElement;
    expect(button.disabled).toBe(false);
    expect(button.getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(button);

    expect(setSelectedRunway).toHaveBeenCalledWith("05L");
    expect(setApproachViewOpen).toHaveBeenCalledWith(true);
  });

  it("reflects the open state for the matching runway and closes on click", () => {
    appState.isApproachViewOpen = true;
    appState.selectedRunway = "05L";
    render(<ApproachViewToggle runwayIdent="RW05L" />);
    const button = screen.getByRole("button") as HTMLButtonElement;
    expect(button.getAttribute("aria-pressed")).toBe("true");
    expect(button.textContent).toBe("Hide view");

    fireEvent.click(button);

    expect(setApproachViewOpen).toHaveBeenCalledWith(false);
    expect(setSelectedRunway).not.toHaveBeenCalled();
  });

  it("does not read as open when the approach view is open for a different runway", () => {
    appState.isApproachViewOpen = true;
    appState.selectedRunway = "23R";
    render(<ApproachViewToggle runwayIdent="RW05L" />);
    const button = screen.getByRole("button") as HTMLButtonElement;
    expect(button.getAttribute("aria-pressed")).toBe("false");
    expect(button.textContent).toBe("View");
  });

  it("does not read as open with no global selection, and opens on click (null-selection regression)", () => {
    // runwayMatchesSelection(null, X) is match-ALL (filter semantics) — the toggle must
    // not claim an open profile it can't be showing (the page renders nothing without a
    // selection). Every toggle used to flip to "Hide view" here and a click CLOSED
    // the invisible profile instead of opening this runway's.
    appState.isApproachViewOpen = true;
    appState.selectedRunway = null;
    render(<ApproachViewToggle runwayIdent="RW05L" />);
    const button = screen.getByRole("button") as HTMLButtonElement;
    expect(button.getAttribute("aria-pressed")).toBe("false");
    expect(button.textContent).toBe("View");

    fireEvent.click(button);

    expect(setSelectedRunway).toHaveBeenCalledWith("05L");
    expect(setApproachViewOpen).toHaveBeenCalledWith(true);
    expect(setApproachViewOpen).not.toHaveBeenCalledWith(false);
  });
});
