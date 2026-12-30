import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";

const app = vi.hoisted(() => ({ windOn: true, setWindOn: vi.fn() }));
vi.mock("../../context/AppContext", () => ({ useApp: () => app }));
vi.mock("../HUD", () => ({
  default: ({ children }: { children: unknown }) => <section aria-label="Camera">{children as never}</section>,
}));
vi.mock("../HudLayers", () => ({ default: () => <section aria-label="Layers" /> }));

import WindSwitch from "../WindSwitch";
import InspectorColumn from "../InspectorColumn";
import { publishWindShown } from "../../wind/windStores";
import { uniformProfile, windOf } from "../../wind/windData";

describe("WindSwitch", () => {
  it("is one switch for the wind input and the wind layer", () => {
    app.windOn = true;
    render(<WindSwitch />);
    const toggle = screen.getByRole("switch", { name: "Wind" }) as HTMLInputElement;
    expect(toggle.checked).toBe(true);
    expect(screen.getByText("Input and layer on")).toBeTruthy();
    fireEvent.click(toggle);
    expect(app.setWindOn).toHaveBeenCalledWith(false);
  });
});

describe("InspectorColumn", () => {
  it("puts the wind panel under the Camera panel, while a wind is shown", () => {
    publishWindShown(null);
    const { container, rerender } = render(<InspectorColumn />);
    expect(container.querySelector(".wind-legend")).toBeNull();
    act(() => publishWindShown({ profile: uniformProfile(windOf(90, 4)), caption: "Set wind", note: null, recorded: false }));
    rerender(<InspectorColumn />);
    const camera = screen.getByLabelText("Camera");
    const wind = screen.getByLabelText("Wind legend");
    expect(camera.compareDocumentPosition(wind) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(camera.contains(wind)).toBe(false);
    expect(camera.contains(screen.getByRole("switch", { name: "Wind" }))).toBe(true);
    act(() => publishWindShown(null));
  });
});
