import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const {
  setSelectedFlightId,
  mockViewer,
  capturedHeadingPitchRolls,
} = vi.hoisted(() => {
  const addEntity = vi.fn((entity: unknown) => entity);
  const removeEntity = vi.fn();
  const requestRender = vi.fn();
  const setSelectedFlightId = vi.fn();
  const capturedHeadingPitchRolls: Array<{ heading: number; pitch: number; roll: number }> = [];
  const mockViewer = {
    isDestroyed: vi.fn(() => false),
    trackedEntity: undefined as any,
    entities: {
      add: addEntity,
      remove: removeEntity,
    },
    scene: {
      requestRender,
    },
  };
  return {
    setSelectedFlightId,
    mockViewer,
    capturedHeadingPitchRolls,
  };
});

vi.mock("cesium", () => ({
  Cartesian2: class Cartesian2 {
    constructor(public x: number, public y: number) {}
  },
  Cartesian3: {
    fromDegrees: (lon: number, lat: number, alt = 0) => ({ lon, lat, alt }),
  },
  Math: {
    toRadians: (degrees: number) => degrees * globalThis.Math.PI / 180,
  },
  Transforms: {
    headingPitchRollQuaternion: (_position: unknown, hpr: unknown) => ({ hpr }),
  },
  HeadingPitchRoll: class HeadingPitchRoll {
    constructor(
      public heading: number,
      public pitch: number,
      public roll: number,
    ) {
      capturedHeadingPitchRolls.push({ heading, pitch, roll });
    }
  },
  ConstantPositionProperty: class ConstantPositionProperty {
    constructor(public value: unknown) {}

    setValue(value: unknown) {
      this.value = value;
    }
  },
  ConstantProperty: class ConstantProperty {
    constructor(public value: unknown) {}

    setValue(value: unknown) {
      this.value = value;
    }
  },
  ColorMaterialProperty: class ColorMaterialProperty {
    constructor(public color: unknown) {}
  },
  CallbackPositionProperty: class CallbackPositionProperty {
    constructor(
      public callback: (time: unknown, result: unknown) => unknown,
      public isConstant: boolean,
    ) {}

    getValue() {
      return this.callback(undefined, undefined);
    }
  },
  CallbackProperty: class CallbackProperty {
    constructor(
      public callback: () => unknown,
      public isConstant: boolean,
    ) {}

    getValue() {
      return this.callback();
    }
  },
  Color: {
    WHITE: "white",
    BLACK: "black",
    fromCssColorString: (color: string) => ({
      withAlpha: (alpha: number) => `${color}:${alpha}`,
    }),
  },
  LabelStyle: { FILL_AND_OUTLINE: "FILL_AND_OUTLINE" },
  VerticalOrigin: { BOTTOM: "BOTTOM" },
}));

vi.mock("../../context/AppContext", () => ({
  useApp: () => ({
    viewer: mockViewer,
    setSelectedFlightId,
  }),
}));

import { usePilotAircraft, type PilotAircraftPose } from "../usePilotAircraft";
import { LiveClock } from "../../utils/liveClock";

/** An answer of the simulator at ``elapsedS``: east 0.01° a second, level, heading ψ 0, no bank. */
function answer(elapsedS: number, extra: Partial<PilotAircraftPose> = {}): PilotAircraftPose {
  return { elapsedS, lon: 0.01 * elapsedS, lat: 0, altM: 1000, headingDeg: 0, flightPathDeg: 0, bankDeg: 0, ...extra };
}

describe("usePilotAircraft", () => {
  let nowMs = 0;

  beforeEach(() => {
    capturedHeadingPitchRolls.length = 0;
    mockViewer.trackedEntity = undefined;
    mockViewer.entities.add.mockClear();
    mockViewer.entities.remove.mockClear();
    mockViewer.scene.requestRender.mockClear();
    setSelectedFlightId.mockClear();
    nowMs = 1000;
    vi.spyOn(performance, "now").mockImplementation(() => nowMs);
  });

  function drawn(trail: PilotAircraftPose[], clock = new LiveClock()) {
    const hook = renderHook(
      (props: { trail: PilotAircraftPose[] }) => usePilotAircraft({ enabled: true, trail: props.trail, clock, follow: false }),
      { initialProps: { trail } },
    );
    const aircraft = mockViewer.entities.add.mock.calls[0][0] as any;
    const line = mockViewer.entities.add.mock.calls[1][0] as any;
    return { hook, aircraft, line };
  }

  it("draws the simulator's psi as the compass heading, its left bank as a right roll, the path angle as the pitch", () => {
    // ψ increases from east toward north, Cesium's heading from east toward south; positive simulator bank turns left
    const { aircraft } = drawn([answer(0, { headingDeg: 10, bankDeg: 12, flightPathDeg: 2 })]);
    aircraft.orientation.getValue();
    expect(capturedHeadingPitchRolls[0].heading).toBeCloseTo(-10 * Math.PI / 180);
    expect(capturedHeadingPitchRolls[0].roll).toBeCloseTo(-12 * Math.PI / 180);
    expect(capturedHeadingPitchRolls[0].pitch).toBeCloseTo(2 * Math.PI / 180);
  });

  it("draws the aircraft between the answers at wall time, stopped at the newest, run on from there (no jump)", () => {
    const { hook, aircraft, line } = drawn([answer(0)]);
    expect(aircraft.position.getValue().lon).toBeCloseTo(0);           // a new flight: drawn at its first answer

    hook.rerender({ trail: [answer(0), answer(0.2), answer(0.4)] });
    nowMs = 1100;                                                       // 0.1 s of wall time later: halfway to 0.2
    expect(aircraft.position.getValue().lon).toBeCloseTo(0.001);
    // the trail ends at the aircraft, not at the newest answer ahead of it
    expect(line.polyline.positions.getValue().map((p: any) => p.lon)).toEqual([0, expect.closeTo(0.001, 9)]);

    nowMs = 1600;                                                       // past the newest answer: it waits there
    expect(aircraft.position.getValue().lon).toBeCloseTo(0.004);
    hook.rerender({ trail: [answer(0), answer(0.2), answer(0.4), answer(0.6)] });
    nowMs = 1700;                                                       // and runs on from it when the next one comes
    expect(aircraft.position.getValue().lon).toBeCloseTo(0.005);
    expect(mockViewer.entities.add).toHaveBeenCalledTimes(2);           // the same entities and properties throughout
  });

  it("turns between two answers the shorter way round", () => {
    const { hook, aircraft } = drawn([answer(0, { headingDeg: 170 })]);
    aircraft.position.getValue();                                        // a frame drawn at the first answer
    hook.rerender({ trail: [answer(0, { headingDeg: 170 }), answer(0.2, { headingDeg: -170 })] });
    nowMs = 1100;
    capturedHeadingPitchRolls.length = 0;
    aircraft.orientation.getValue();
    // ψ 170 → 190 through 180: compass −80 → −100 through −90, Cesium heading (compass − 90) −180°
    expect(Math.abs(capturedHeadingPitchRolls[0].heading)).toBeCloseTo(Math.PI);
  });

  it("draws a reset flight at its one answer when the clock is past it", () => {
    const clock = new LiveClock();
    const { hook, aircraft } = drawn([answer(0), answer(0.2), answer(0.4)], clock);
    nowMs = 5000;
    expect(aircraft.position.getValue().lon).toBeCloseTo(0.004);
    hook.rerender({ trail: [answer(0, { lon: 1 })] });                  // a reset: the flight's time starts again
    expect(aircraft.position.getValue().lon).toBeCloseTo(1);
  });
});
