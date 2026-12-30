/**
 * The live executor's line in the sentence bar: short enough to share the header's row with its buttons — how the segment
 * ended, the two times; the word in the line only once the selection has moved off it; the word and the full reading, or a
 * refusal's reason, in its tooltip.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, render, screen } from "@testing-library/react";

import { OPENING_NOTE_AFTER_MS, TrainingAutopilotStatus } from "../TrainingAutopilotStatus";
import { autopilotFailureText } from "../../data/trainingText";
import { parseTrainingAutopilot } from "../../data/trainingAutopilot";
import { requestOf, stageAAnswers, stageASelection } from "../../data/__tests__/stageA";

const selection = stageASelection();

function ready(which: number) {
  const raw = stageAAnswers()[which];
  const request = requestOf(raw);
  const answer = parseTrainingAutopilot(raw, request, selection);
  if (!answer.ok) throw new Error(answer.problem);
  return { request, view: { status: "ready", request, segment: answer.value, playedAt: 1 } as const };
}

describe("the sentence bar's line", () => {
  it("says a segment flown to the next instruction, the two times, and the instruction only off the selection", () => {
    const { view } = ready(0);
    const { container, unmount } = render(<TrainingAutopilotStatus selection={selection} view={view} named={false} />);
    const line = container.firstChild as HTMLElement;
    expect(line.textContent).toBe("Autopilot · flown to the next instruction · 10.0 s flown · computed 0 ms");
    expect(line.title).toContain("the flight reached the point where the next heading instruction is said");
    expect(line.title).toContain("0.000 m from the exported flight");
    unmount();
    const { container: off } = render(<TrainingAutopilotStatus selection={selection} view={view} named />);
    expect(off.textContent).toMatch(/^Autopilot · heading [+−]?\d+° · flown to the next instruction/);
  });

  it("tags a word flown on to the flight's outcome with the judge's outcome, and names a correction", () => {
    const { view } = ready(1);
    const { container, unmount } = render(<TrainingAutopilotStatus selection={selection} view={view} named={false} />);
    expect(container.textContent).toContain("landing failed");
    expect((container.firstChild as HTMLElement).title).not.toContain("(a correction)");
    expect((container.firstChild as HTMLElement).title).toContain("17.0 m left of the centreline, 48.5 m above the threshold");
    unmount();
    // the fixture's last heading word is not a correction: the same answer with the mark set is named one
    const corrected = { ...view, segment: { ...view.segment, segment: { ...view.segment.segment, correction: true } } };
    const { container: named } = render(<TrainingAutopilotStatus selection={selection} view={corrected} named={false} />);
    expect((named.firstChild as HTMLElement).title).toContain("(a correction)");
  });

  it("says in red where the segment left the drawn path, whatever its end's colour", () => {
    const { view } = ready(0);
    const off = { ...view, segment: { ...view.segment, path: { kind: "aside", metres: 412.4 } as const } };
    const { container } = render(<TrainingAutopilotStatus selection={selection} view={off} named={false} />);
    expect(container.textContent).toContain("flown to the next instruction · 10.0 s flown · computed 0 ms · 412 m off the stored path");
    const strong = [...container.querySelectorAll("strong")];
    expect(strong.map((item) => item.style.color !== "")).toEqual([false, true]);
  });

  it("says flying, and a refusal with its reason, the whole problem in the tooltip", () => {
    const { request } = ready(0);
    const { unmount } = render(<TrainingAutopilotStatus selection={selection} view={{ status: "flying", request }} named={false} />);
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying …");
    unmount();
    render(<TrainingAutopilotStatus selection={selection} named={false}
      view={{ status: "failed", request, failure: { kind: "refused", status: 404, error: "no flight" } }} />);
    expect(screen.getByText("Autopilot · not flown: no flight").title).toMatch(/not flown — the backend refused \(404\): no flight$/);
  });
});

describe("the reason on the line", () => {
  it("is the backend's words for a refusal, and never a path, an address or an exception", () => {
    const refused = (status: number, error: string) => autopilotFailureText({ kind: "refused", status, error });
    expect(refused(400, "the word at Δ row 2 is given")).toBe("the word at Δ row 2 is given");
    expect(refused(500, "FileNotFoundError: [Errno 2] No such file or directory: '/a/b'")).toBe("the data this set was flown with is deleted");
    expect(refused(400, "set x: the prior a/b/run holds no written claim")).toBe("the backend refused this set");
    expect(refused(500, "ValueError: /a/b")).toBe("the backend failed");
    expect(autopilotFailureText({ kind: "noAnswer", backendUrl: "http://x:1", error: "Failed to fetch" })).toBe("the backend did not answer");
    expect(autopilotFailureText({ kind: "unreadable", problem: "autopilot answer.window is 3" })).toBe("the answer cannot be read");
  });
});

describe("an answer that takes long (vocabulary A43)", () => {
  afterEach(() => vi.useRealTimers());

  it("says that the backend is opening the set once the request has flown for two seconds, and no sooner", () => {
    vi.useFakeTimers();
    const { request } = ready(0);
    render(<TrainingAutopilotStatus selection={selection} view={{ status: "flying", request }} named={false} />);
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying …");
    act(() => { vi.advanceTimersByTime(OPENING_NOTE_AFTER_MS - 1); });
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying …");
    act(() => { vi.advanceTimersByTime(1); });
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying … the backend is opening the set");
    expect(screen.getByRole("status").title).toContain("the backend is opening the set");
  });

  it("starts the wait again for a new request at once, and says nothing once the answer is there", () => {
    vi.useFakeTimers();
    const first = ready(0);
    const { rerender } = render(<TrainingAutopilotStatus selection={selection} view={{ status: "flying", request: first.request }} named={false} />);
    act(() => { vi.advanceTimersByTime(OPENING_NOTE_AFTER_MS); });
    expect(screen.getByRole("status").textContent).toContain("opening the set");
    const another = { ...first.request, row: first.request.row + 1 };
    rerender(<TrainingAutopilotStatus selection={selection} view={{ status: "flying", request: another }} named={false} />);
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying …");          // the first commit, no stale note
    act(() => { vi.advanceTimersByTime(OPENING_NOTE_AFTER_MS - 500); });
    const third = { ...first.request, row: first.request.row + 2 };                     // switched at 1.5 s: the timer restarts
    rerender(<TrainingAutopilotStatus selection={selection} view={{ status: "flying", request: third }} named={false} />);
    act(() => { vi.advanceTimersByTime(600); });                                         // 2.1 s after the second request
    expect(screen.getByRole("status").textContent).toBe("Autopilot · flying …");
    act(() => { vi.advanceTimersByTime(OPENING_NOTE_AFTER_MS); });
    expect(screen.getByRole("status").textContent).toContain("opening the set");
    rerender(<TrainingAutopilotStatus selection={selection} view={first.view} named={false} />);
    act(() => { vi.advanceTimersByTime(10 * OPENING_NOTE_AFTER_MS); });
    expect(document.body.textContent).not.toContain("opening the set");
  });
});
