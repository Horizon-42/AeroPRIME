import { describe, expect, it } from "vitest";
import { windSourceOf, type WindSceneInputs } from "../windSource";
import { windOf } from "../windData";
import { landingUtcSOfKey } from "../../utils/flightKey";

const FLIGHT = "UPS1276_05L_a1b2c3_20260614T101112Z";
const MINUTE = Date.UTC(2026, 4, 18, 14, 5) / 1000;
const inputs = (changed: Partial<WindSceneInputs>): WindSceneInputs => ({
  mode: "fly", airport: "KRDU", fly: null, selectedFlightId: null, flights: {}, clockMinute: null, training: null, solveScene: null,
  solvePlayable: false, ...changed,
});

describe("windSourceOf", () => {
  it("Fly: nothing while its wind is not known, the note for none, the set wind, the recorded wind at its time", () => {
    expect(windSourceOf(inputs({}))).toBeNull();
    expect(windSourceOf(inputs({ fly: { kind: "none" } }))).toMatchObject({ kind: "none", caption: "No wind" });
    expect(windSourceOf(inputs({ fly: { kind: "uniform", wind: windOf(270, 10) } }))).toMatchObject({ kind: "uniform", caption: "Set wind, every height" });
    expect(windSourceOf(inputs({ fly: { kind: "field", airport: "KSMF", utcS: MINUTE } })))
      .toEqual({ kind: "field", airport: "KSMF", utcS: MINUTE, caption: "18 May 2026, 14:05 UTC" });
  });

  it("Evaluate: the selected flight's UTC at the clock, else a note", () => {
    const flights = { [FLIGHT]: { durationS: 384, callsign: "UPS1276" } } as unknown as WindSceneInputs["flights"];
    expect(windSourceOf(inputs({ mode: "evaluation", flights, clockMinute: 60 }))).toMatchObject({ kind: "none" });
    expect(windSourceOf(inputs({ mode: "evaluation", flights, selectedFlightId: FLIGHT }))).toMatchObject({ kind: "none" });
    expect(windSourceOf(inputs({ mode: "evaluation", flights, selectedFlightId: FLIGHT, clockMinute: 60 })))
      .toMatchObject({ kind: "field", airport: "KRDU", utcS: landingUtcSOfKey(FLIGHT)! - 384 + 60 });
  });

  it("Learning: the flight's time; Solve: the takeover minute, or the clock's once an answer plays", () => {
    expect(windSourceOf(inputs({ mode: "training" }))).toMatchObject({ kind: "none" });
    expect(windSourceOf(inputs({ mode: "training", training: { airport: "KSMF", callsign: "AAL1", utcS: MINUTE } })))
      .toEqual({ kind: "field", airport: "KSMF", utcS: MINUTE, caption: "AAL1 · 18 May 2026, 14:05 UTC" });
    const solveScene = { airport: "KSJC", t0Utc: MINUTE + 31 };
    expect(windSourceOf(inputs({ mode: "optimize" }))).toMatchObject({ kind: "none" });
    expect(windSourceOf(inputs({ mode: "optimize", solveScene }))).toMatchObject({ airport: "KSJC", utcS: MINUTE });
    expect(windSourceOf(inputs({ mode: "optimize", solveScene, solvePlayable: true }))).toBeNull();
    expect(windSourceOf(inputs({ mode: "optimize", solveScene, solvePlayable: true, clockMinute: MINUTE + 60 })))
      .toMatchObject({ utcS: MINUTE + 60 });
  });
});
