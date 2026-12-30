import { describe, expect, it } from "vitest";
import {
  NO_TRAINED_EDIT,
  editInTrainedRange,
  editedStart,
  editsForMode,
  freeEditOf,
  horizontalOf,
  moveOf,
  movedRows,
  entryBoundsS,
  shiftBoundsS,
  snapShiftS,
  takesHere,
  trainedEditOf,
  type SolveAircraft,
  type SolveScene,
} from "../solve";

const reference = { latDeg: 35.88, lonDeg: -78.79, metresPerDegLat: 111_319.49, metresPerDegLon: 90_197.73 };
const range = { turnDeg: 15, heightM: 300, speedScale: 0.1, entryShiftS: 120 };
const start = { latDeg: 36.03, lonDeg: -78.61, heightMslM: 1220, headingDeg: 197, speedMps: 107, pathAngleDeg: 0 };

function aircraft(key: string, role: SolveAircraft["role"], entryOffsetS: number): SolveAircraft {
  return {
    key, callsign: key, type: "A320", category: null, runway: "23R", role, entryOffsetS, start,
    observed: { latDeg: [start.latDeg], lonDeg: [start.lonDeg], heightMslM: [start.heightMslM] },
    editable: role !== "takenOver",
  };
}

const scene = {
  airport: "KRDU", anchor: "A", spanS: 600, intervalS: 4, row0Utc: 0, t0Utc: 16, step0Utc: 0, observationS: 16,
  candidates: [], trainedRange: range, recorded: [], reference,
  aircraft: [aircraft("A", "anchor", 0), aircraft("J", "joins", 156), aircraft("T", "takenOver", -172)],
} as unknown as SolveScene;

describe("a trained edit", () => {
  it("turns the start about the airport reference and its heading with it", () => {
    const moved = editedStart(start, { ...NO_TRAINED_EDIT, turnDeg: 10, heightM: 200, speedScale: 1.05 }, reference);
    const [e0, n0] = horizontalOf(start.latDeg, start.lonDeg, reference);
    const [e1, n1] = horizontalOf(moved.latDeg, moved.lonDeg, reference);
    expect(Math.hypot(e1, n1)).toBeCloseTo(Math.hypot(e0, n0), 6);       // on the arc about the reference
    const bearing = (e: number, n: number) => (Math.atan2(e, n) * 180) / Math.PI;
    expect(bearing(e1, n1) - bearing(e0, n0)).toBeCloseTo(10, 6);        // clockwise, as the backend's Move
    expect(moved.headingDeg).toBeCloseTo(207, 9);
    expect(moved.heightMslM).toBe(1420);
    expect(moved.speedMps).toBeCloseTo(112.35, 9);
  });

  it("becomes the free edit at the same start, and back", () => {
    const trained = { ...NO_TRAINED_EDIT, turnDeg: -12, heightM: 150, speedScale: 0.95, entryShiftS: 8, runway: "23L" };
    const free = freeEditOf(start, trained, reference);
    const back = trainedEditOf(start, free, reference, range);
    expect(back.turnDeg).toBeCloseTo(-12, 6);
    expect(back.heightM).toBeCloseTo(150, 6);
    expect(back.speedScale).toBeCloseTo(0.95, 9);
    expect(back.entryShiftS).toBe(8);
    expect(back.runway).toBe("23L");
    expect(editInTrainedRange(start, free, reference, range)).toBe(true);
  });
});

describe("a free edit", () => {
  const free = { kind: "free" as const, latDeg: 36.05, lonDeg: -78.64, headingDeg: 237, heightMslM: 1620, speedMps: 96,
    entryShiftS: 0, runway: null };

  it("is a turn to its heading, then a shift that puts the start where it was put", () => {
    const move = moveOf(start, free, reference);
    expect(move.turnDeg).toBeCloseTo(40, 9);
    const rows = movedRows({ latDeg: [start.latDeg], lonDeg: [start.lonDeg], heightMslM: [start.heightMslM] }, move, reference);
    expect(rows.latDeg[0]).toBeCloseTo(free.latDeg, 9);
    expect(rows.lonDeg[0]).toBeCloseTo(free.lonDeg, 9);
    expect(rows.heightMslM[0]).toBeCloseTo(1620, 9);
    expect(editInTrainedRange(start, free, reference, range)).toBe(false);
  });

  it("stretches the observed rows about the start by its speed scale", () => {
    const rows = { latDeg: [36.0, start.latDeg], lonDeg: [-78.6, start.lonDeg], heightMslM: [1300, 1220] };
    const out = movedRows(rows, { turnDeg: 0, shiftEastM: 0, shiftNorthM: 0, heightM: 0, speedScale: 0.5 }, reference);
    expect(out.latDeg[1]).toBeCloseTo(start.latDeg, 12);
    expect(out.latDeg[0]).toBeCloseTo((36.0 + start.latDeg) / 2, 9);
    expect(out.heightMslM[0]).toBeCloseTo(1260, 9);
  });
});

describe("the edits a mode sends", () => {
  const edits = {
    A: { ...NO_TRAINED_EDIT, turnDeg: 5, entryShiftS: 40 },
    J: { ...NO_TRAINED_EDIT, heightM: 100, entryShiftS: -8 },
    T: { ...NO_TRAINED_EDIT, heightM: 100 },
  };

  it("multiAll: every editable aircraft, the anchor's entry never", () => {
    const out = editsForMode("multiAll", scene, "A", edits);
    expect(Object.keys(out).sort()).toEqual(["A", "J"]);
    expect(out.A.entryShiftS).toBe(0);
    expect(out.J.entryShiftS).toBe(-8);
  });

  it("multiOne: the controlled aircraft's start, the others' entry only", () => {
    const out = editsForMode("multiOne", scene, "A", edits);
    expect(out.A).toEqual({ ...edits.A, entryShiftS: 0 });
    expect(out.J).toEqual({ ...NO_TRAINED_EDIT, entryShiftS: -8 });
    expect(out.T).toBeUndefined();
  });

  it("single: the controlled aircraft alone, with no entry shift", () => {
    expect(editsForMode("single", scene, "J", edits)).toEqual({ J: { ...edits.J, entryShiftS: 0 } });
  });
});

describe("what an aircraft takes, and what is sent", () => {
  const [anchor, joiner, inAir] = scene.aircraft;

  it("never an entry for the anchor or an aircraft in the air at the start; a start for the controlled one", () => {
    expect(takesHere(inAir, "multiOne", "A")).toEqual({ start: false, entry: false });
    expect(takesHere(anchor, "multiOne", "J")).toEqual({ start: false, entry: false });
    expect(takesHere(joiner, "multiOne", "A")).toEqual({ start: false, entry: true });
    expect(takesHere(joiner, "multiAll", "A")).toEqual({ start: true, entry: true });
    expect(takesHere(inAir, "multiAll", "A")).toEqual({ start: false, entry: false });
    expect(takesHere(joiner, "single", "J")).toEqual({ start: true, entry: false });
  });

  it("sends no shift of an aircraft in the air at the start, in any mode", () => {
    const edits = { T: { ...NO_TRAINED_EDIT, entryShiftS: 40 } };
    expect(editsForMode("multiOne", scene, "A", edits)).toEqual({});
    expect(editsForMode("multiAll", scene, "A", edits)).toEqual({});
  });

  it("sends a shift past the trained range as a free edit at the aircraft's own start, exactly", () => {
    const out = editsForMode("multiOne", scene, "A", { J: { ...NO_TRAINED_EDIT, entryShiftS: 200 } });
    expect(out.J).toEqual({ kind: "free", latDeg: start.latDeg, lonDeg: start.lonDeg, headingDeg: start.headingDeg,
      heightMslM: start.heightMslM, speedMps: start.speedMps, entryShiftS: 200, runway: null });
  });

  it("holds a shift kept from another mode inside the scene in multiAll", () => {
    const out = editsForMode("multiAll", scene, "A", { J: { ...NO_TRAINED_EDIT, entryShiftS: -200 } });
    expect(out.J.entryShiftS).toBe(-156);
    expect(entryBoundsS(joiner, scene, "multiAll", false)).toEqual([-120, 120]);
    expect(entryBoundsS(joiner, scene, "multiAll", true)).toEqual([-156, 440]);
  });
});

describe("entry times", () => {
  it("snap to the row interval and keep a joining aircraft inside the scene", () => {
    expect(snapShiftS(-41, 4)).toBe(-40);
    expect(snapShiftS(10.1, 4)).toBe(12);
    expect(shiftBoundsS(scene.aircraft[1], scene)).toEqual([-156, 600 - 4 - 156]);
    // an entry off the grid in the scene's last Δ keeps its place: 598 + 0 < 600
    expect(shiftBoundsS({ ...scene.aircraft[1], entryOffsetS: 598 }, scene)).toEqual([-598, 0]);
  });
});
