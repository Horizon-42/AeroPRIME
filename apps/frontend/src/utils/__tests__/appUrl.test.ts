import { afterEach, describe, expect, it } from "vitest";
import { appSearchParams, isDeveloperView, keepDeveloperView } from "../appUrl";
import { navigateWithinApp } from "../navigation";

describe("appUrl", () => {
  afterEach(() => window.history.replaceState({}, "", "/"));

  it("reads the search, then the hash's query for keys the search lacks", () => {
    window.history.replaceState({}, "", "/?airport=KSTL#procedure-details?airport=KRDU&runway=RW06");
    const params = appSearchParams();
    expect(params.get("airport")).toBe("KSTL");
    expect(params.get("runway")).toBe("RW06");
  });

  it("opens the developer view only with dev=1, in the search or the hash", () => {
    expect(isDeveloperView()).toBe(false);
    window.history.replaceState({}, "", "/?dev=0");
    expect(isDeveloperView()).toBe(false);
    window.history.replaceState({}, "", "/?dev=1");
    expect(isDeveloperView()).toBe(true);
    window.history.replaceState({}, "", "/#procedure-details?dev=1");
    expect(isDeveloperView()).toBe(true);
  });

  it("keeps the developer view in a URL the app moves to, and only then", () => {
    expect(keepDeveloperView("/procedure-details?airport=KSTL")).toBe("/procedure-details?airport=KSTL");
    window.history.replaceState({}, "", "/?dev=1");
    expect(keepDeveloperView("/procedure-details?airport=KSTL")).toBe("/procedure-details?airport=KSTL&dev=1");
    expect(keepDeveloperView("/")).toBe("/?dev=1");
    expect(keepDeveloperView("#procedure-details?airport=KSTL")).toBe("#procedure-details?airport=KSTL&dev=1");
  });

  it("keeps the developer view across a move inside the app", () => {
    window.history.replaceState({}, "", "/?dev=1");
    navigateWithinApp("/procedure-details?airport=KSTL");
    expect(window.location.pathname).toBe("/procedure-details");
    expect(new URLSearchParams(window.location.search).get("dev")).toBe("1");
  });
});
