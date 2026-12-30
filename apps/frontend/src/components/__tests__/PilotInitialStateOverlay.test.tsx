import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { RnavInitialFixCandidate } from "../../data/rnavInitialFixCandidates";
import type { PilotResetState } from "../../pilot/pilotClient";
import PilotInitialStateOverlay from "../PilotInitialStateOverlay";

const defaultState: PilotResetState = {
  lon: -78.7873,
  lat: 35.878659,
  altM: 1000,
  speedMps: 120,
  headingDeg: 245,
  flightPathDeg: -3.2,
  massKg: 78000,
  aircraftType: "A320",
};


const rnavInitialFixCandidates: RnavInitialFixCandidate[] = [
  {
    key: "KRDU-R05LY-RW05L|branch:R|fix:SCHOO|fix:WEPAS|914.4",
    runwayIdent: "RW05L",
    procedureUid: "KRDU-R05LY-RW05L",
    procedureIdent: "R05LY",
    chartName: "RNAV(GPS) Y RWY 05L",
    branchId: "branch:R",
    branchIdent: "R",
    fixId: "fix:SCHOO",
    fixIdent: "SCHOO",
    nextFixId: "fix:WEPAS",
    nextFixIdent: "WEPAS",
    lon: -78.92647222,
    lat: 35.77341389,
    altM: 914.4,
    headingDeg: 39.1,
  },
];

describe("PilotInitialStateOverlay", () => {
  it("renders initial aircraft controls outside the flight ops panel flow", () => {
    const { container } = renderOverlay();
    const overlay = screen.getByRole("complementary", { name: "Initial aircraft setup" });

    expect(overlay.classList.contains("pilot-initial-overlay")).toBe(true);
    expect(container.contains(overlay)).toBe(false);
    expect(document.body.contains(overlay)).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Place Aircraft" }) as HTMLButtonElement).disabled,
    ).toBe(false);
    expect(
      (screen.getByRole("textbox", { name: "Path angle (°)" }) as HTMLInputElement).value,
    ).toBe("-3.2");
    expect(screen.queryByRole("combobox", { name: "Type" })).toBeNull();   // the type is chosen in the dock's card
    expect(screen.getByText("78000")).toBeTruthy();
  });

  it("can list RNAV IF candidates for trajectory initial placement", () => {
    const onRnavInitialFixChange = vi.fn();
    renderOverlay({
      rnavInitialFixCandidates,
      onRnavInitialFixChange,
    });

    const select = screen.getByRole("combobox", { name: "RNAV IF" });
    expect(select.textContent).toContain("SCHOO to WEPAS | R05LY | R | 914.4 m");

    fireEvent.change(select, {
      target: { value: rnavInitialFixCandidates[0].key },
    });

    expect(onRnavInitialFixChange).toHaveBeenCalledWith(
      rnavInitialFixCandidates[0].key,
    );
  });

  it("hides RNAV IF controls when no candidates are provided", () => {
    renderOverlay();

    expect(screen.queryByRole("combobox", { name: "RNAV IF" })).toBeNull();
  });

  it("normalizes decimal input to English period notation", () => {
    const onFieldChange = vi.fn();
    renderOverlay({ onFieldChange });

    const gammaInput = screen.getByRole("textbox", { name: "Path angle (°)" });
    fireEvent.change(gammaInput, { target: { value: "-4,5" } });
    expect((gammaInput as HTMLInputElement).value).toBe("-4.5");

    fireEvent.blur(gammaInput);
    expect(onFieldChange).toHaveBeenCalledWith(
      "flightPathDeg",
      -4.5,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
  });

  it("increments initial state fields with keyboard arrows", () => {
    const onFieldChange = vi.fn();
    renderOverlay({ onFieldChange });

    const altInput = screen.getByRole("textbox", { name: "Altitude (m)" });
    const psiInput = screen.getByRole("textbox", { name: "Heading (°)" });
    const gammaInput = screen.getByRole("textbox", { name: "Path angle (°)" });

    expect(altInput.getAttribute("step")).toBe("1");
    expect(psiInput.getAttribute("step")).toBe("1");
    expect(gammaInput.getAttribute("step")).toBe("1");

    fireEvent.keyDown(altInput, { key: "ArrowUp" });
    fireEvent.keyDown(psiInput, { key: "ArrowDown" });
    fireEvent.keyDown(gammaInput, { key: "ArrowUp" });

    expect(onFieldChange).toHaveBeenCalledWith("altM", 1001, -500, 14000);
    // the field shows ψ 245 as the compass heading 205°; ArrowDown enters 204°, sent as ψ −114
    expect(onFieldChange).toHaveBeenCalledWith(
      "headingDeg",
      -114,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
    expect(onFieldChange).toHaveBeenCalledWith(
      "flightPathDeg",
      -2.2,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
  });

  it("a field left without an edit sends nothing: the exact value stays, not its shown rounding", () => {
    const onFieldChange = vi.fn();
    renderOverlay({ onFieldChange, state: { ...defaultState, speedMps: 87.4555556, headingDeg: 245.1234567 } });
    for (const name of ["Speed (m/s)", "Heading (°)"]) {
      const input = screen.getByRole("textbox", { name });
      fireEvent.focus(input);
      fireEvent.blur(input);
    }
    expect(onFieldChange).not.toHaveBeenCalled();
  });

  it("does not clamp the heading or the path angle; a compass heading is sent as ψ", () => {
    const onFieldChange = vi.fn();
    renderOverlay({ onFieldChange });

    const psiInput = screen.getByRole("textbox", { name: "Heading (°)" });
    const gammaInput = screen.getByRole("textbox", { name: "Path angle (°)" });

    fireEvent.change(psiInput, { target: { value: "-12" } });
    fireEvent.blur(psiInput);
    fireEvent.change(gammaInput, { target: { value: "24" } });
    fireEvent.blur(gammaInput);

    expect(onFieldChange).toHaveBeenCalledWith(
      "headingDeg",
      102,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
    expect(onFieldChange).toHaveBeenCalledWith(
      "flightPathDeg",
      24,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
    );
  });
});

function renderOverlay({
  onFieldChange = vi.fn(),
  onRnavInitialFixChange = vi.fn(),
  rnavInitialFixCandidates = [],
  selectedRnavInitialFixKey = "",
  state = defaultState,
}: {
  state?: PilotResetState;
  onFieldChange?: ReturnType<typeof vi.fn>;
  onRnavInitialFixChange?: ReturnType<typeof vi.fn>;
  rnavInitialFixCandidates?: RnavInitialFixCandidate[];
  selectedRnavInitialFixKey?: string;
} = {}) {
  return render(
    <PilotInitialStateOverlay
      open
      isPlacing={false}
      state={state}
      rnavInitialFixCandidates={rnavInitialFixCandidates}
      selectedRnavInitialFixKey={selectedRnavInitialFixKey}
      disabled={false}
      onClose={vi.fn()}
      onPlaceToggle={vi.fn()}
      onFieldChange={onFieldChange}
      onRnavInitialFixChange={onRnavInitialFixChange}
    />,
  );
}
