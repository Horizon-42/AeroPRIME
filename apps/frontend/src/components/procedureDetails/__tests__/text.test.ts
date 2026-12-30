import { describe, expect, it } from "vitest";
import { procedureFamilyName } from "../../../data/procedureTerms";
import { formatFixKind, formatSurfaceTypes, formatVerticalBasis } from "../text";

describe("procedure details wording", () => {
  it("names final-approach surfaces, none as 'none'", () => {
    expect(formatSurfaceTypes([])).toBe("none");
    expect(formatSurfaceTypes(["LPV_W", "RNP_AR_FINAL_TEMPLATE"])).toBe("LPV W, RNP AR final template");
  });

  it("names a fix kind, a vertical basis and a procedure family; refuses an unnamed one by name", () => {
    expect(formatFixKind("runway_threshold")).toBe("Runway threshold");
    expect(formatVerticalBasis("cifp_leg_constraints")).toBe("CIFP leg altitude constraints");
    expect(procedureFamilyName("RNAV_RNP")).toBe("RNAV(RNP)");
    expect(() => formatFixKind("fix_of_another_kind")).toThrow(/fix_of_another_kind/);
    expect(() => formatVerticalBasis("other")).toThrow(/other/);
    expect(() => procedureFamilyName("ILS")).toThrow(/ILS/);
  });
});
