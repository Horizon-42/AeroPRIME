import { describe, expect, it } from "vitest";
import { isCodeName, isFingerprint, isShownRow, isShownValue, isStoredPath, readableValue } from "../shownValue";

describe("shown values", () => {
  it("names a place on disk, never a ratio, a number pair or a sentence", () => {
    for (const path of ["4dTrajectory/outputs/POOLED/executor/v31_20261101", "test_20261107/maiformer_rel",
                        "step5_pool_table/rolled_truth.npz", "/home/user/outputs/KRDU/run/checkpoint.pt"]) {
      expect(isStoredPath(path)).toBe(true);
    }
    for (const value of ["8/4", "35 / 69", "-7 / 120", "the observed flight from the first predicted step (ADE / FDE)",
                         "November labelling", "train", "1.000"]) {
      expect(isStoredPath(value)).toBe(false);
    }
  });

  it("names a hash prefix, never a number, a word or an id with a date", () => {
    for (const hash of ["4ffd4e91f5a3", "33300cd6983b", "D13AA08B960B"]) expect(isFingerprint(hash)).toBe(true);
    for (const value of ["20261114", "12345678", "deadbeef", "abc123", "closed_loop_v24_20261113", "custom-6d529a43",
                         "0.75"]) {
      expect(isFingerprint(value)).toBe(false);
    }
  });

  it("names a code identifier or an internal id, never words, a label or a number", () => {
    for (const code of ["random_train_anchor_l1_share", "d_model", "closed_loop_v24_20261113"]) {
      expect(isCodeName(code)).toBe(true);
    }
    for (const text of ["flights", "set id", "ADE median (m)", "procedure-masks-v6 (final)", "openap-direct", "0.75",
                        "Backbone"]) {
      expect(isCodeName(text)).toBe(false);
    }
  });

  it("shows a row whose name and value read; a truth value in words", () => {
    expect(["4ffd4e91f5a3", "outputs/learning/x", "closed_loop_v24_20261113", "A", "train", "8/4", "Sample 0"]
      .map(isShownValue)).toEqual([false, false, false, false, true, true, true]);
    expect(isShownRow({ name: "learning_rate", value: "0.0001" })).toBe(false);
    expect(isShownRow({ name: "set id", value: "closed_loop_v24_20261113" })).toBe(false);
    expect(isShownRow({ name: "stage", value: "A" })).toBe(false);
    expect(isShownRow({ name: "set", value: "November labelling" })).toBe(true);
    expect(["True", "False", "true", "3", "custom-6d529a43", "plan-v1(fan=4)", "openap-direct"].map(readableValue))
      .toEqual(["yes", "no", "true", "3", "custom", "plan-v1(fan=4)", "openap-direct"]);
  });
});
