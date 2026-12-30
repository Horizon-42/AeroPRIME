import { describe, expect, it } from "vitest";
import { countText } from "../countText";

describe("countText", () => {
  it("keeps the noun singular for one only", () => {
    expect(countText(0, "runway")).toBe("0 runways");
    expect(countText(1, "runway")).toBe("1 runway");
    expect(countText(2, "loss", "losses")).toBe("2 losses");
  });
});
