/**
 * useTrainingAutopilot.ts
 * -----------------------
 * The Training panel's live executor (`data/trainingAutopilot.ts`): the PICKED word's segment of the sentence on screen —
 * `trainingPick`, set by the sentence bar's Fly button or by a band clicked, and reset with the flight and its Δ
 * (`AppContext`) — is flown by the backend the moment it is picked, on the endpoint of the flight's set
 * (`data/trainingAutopilotRoutes.ts`), and the answer is published as `trainingAutopilot` for the sentence bar, the
 * read-back window and 3D.
 *
 * EVERY PICK IS FLOWN AGAIN: nothing is cached here — the point is to see what the executor does now. The cursor asks
 * nothing (the charts move it on hover); a new pick, or a new attempt at the same one ("Fly again", `nextPick`), does. A
 * request still in flight when the pick moves is aborted, and an answer to anything but the current pick is never
 * published.
 */

import { useEffect, useMemo, useRef } from "react";
import { useApp } from "../context/AppContext";
import { AEROVIZ_BACKEND_URL } from "../pilot/pilotClient";
import { trainingAutopilotRequest, type TrainingAutopilotRequest } from "../data/trainingAutopilot";
import { AutopilotError, postAutopilot, type AutopilotFailure } from "../data/trainingAutopilotRequest";
import { autopilotRouteOf } from "../data/trainingAutopilotRoutes";

export default function useTrainingAutopilot(backendUrl: string = AEROVIZ_BACKEND_URL): void {
  const { trainingSelection, trainingPick, setTrainingAutopilot, windOn } = useApp();
  // The answer is read against the flight on screen; the pick is reset with it, so the latest is the one asked about.
  const selection = useRef(trainingSelection);
  selection.current = trainingSelection;

  // The segment picked and the attempt at it, as a key.
  const key = useMemo(() => trainingSelection === null || trainingPick === null ? null
    : JSON.stringify({ request: trainingAutopilotRequest(trainingSelection, trainingPick, windOn), attempt: trainingPick.attempt }),
  [trainingSelection, trainingPick, windOn]);

  useEffect(() => {
    if (key === null) {
      setTrainingAutopilot(null);
      return;
    }
    const { request } = JSON.parse(key) as { request: TrainingAutopilotRequest };
    const route = autopilotRouteOf(selection.current!);
    const controller = new AbortController();
    const fail = (failure: AutopilotFailure) => setTrainingAutopilot({ status: "failed", request, failure });
    setTrainingAutopilot({ status: "flying", request });
    postAutopilot(backendUrl, route.path, route.client, route.body(request, selection.current!), controller.signal)
      .then((raw) => {
        if (controller.signal.aborted) return;
        // not aborted: the pick, and so the flight on screen, is the one asked about
        const parsed = route.parse(raw, request, selection.current!);
        if (parsed.ok) setTrainingAutopilot({ status: "ready", request, segment: parsed.value, playedAt: Date.now() });
        else fail({ kind: "unreadable", problem: parsed.problem });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        fail(error instanceof AutopilotError ? error.failure : { kind: "unreadable", problem: String(error) });
      });
    return () => controller.abort();
  }, [key, backendUrl, setTrainingAutopilot]);

  useEffect(() => () => setTrainingAutopilot(null), [setTrainingAutopilot]);
}
