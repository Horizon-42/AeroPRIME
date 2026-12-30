/**
 * trainingAutopilotRequest.ts
 * ---------------------------
 * The one request to the backend's live executor, for the sets of every stage (`trainingAutopilotRoutes.ts` names the
 * path and the body): the answer's JSON, or an `AutopilotFailure` — why there is none — thrown as `AutopilotError`.
 */

/** Why a word was not flown: the backend refused the request (an HTTP error with its ``error``), nothing answered, or what
 *  answered cannot be read. `trainingText.ts` words each, in short and in full. */
export type AutopilotFailure =
  | { kind: "refused"; status: number; error: string }
  | { kind: "noAnswer"; backendUrl: string; error: string }
  | { kind: "unreadable"; problem: string };

export class AutopilotError extends Error {
  constructor(readonly failure: AutopilotFailure) {
    super(`the live executor: ${failure.kind}`);
  }
}

/** This page, as the backend knows it: a request from the same page supersedes an older one still waiting or flying there
 *  (409). Random per page load. */
const PAGE_ID = Array.from(globalThis.crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
/** The page's requests, numbered in the order it makes them (`seq`): the backend flies only a client's highest. */
let requestSeq = 0;

/** Ask the backend to fly ``body``'s segment; ``client`` is the page's client id there, beside its other ones. */
export async function postAutopilot(
  backendUrl: string, path: string, client: string, body: object, signal: AbortSignal,
): Promise<unknown> {
  let response: Response;
  let text: string;
  try {
    response = await fetch(`${backendUrl.replace(/\/+$/, "")}${path}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, clientId: `${PAGE_ID}${client}`, seq: (requestSeq += 1) }), signal,
    });
    text = await response.text();
  } catch (error) {
    throw new AutopilotError({ kind: "noAnswer", backendUrl, error: error instanceof Error ? error.message : String(error) });
  }
  let answer: unknown;
  try {
    answer = JSON.parse(text);
  } catch {
    throw new AutopilotError({ kind: "unreadable", problem: `HTTP ${response.status} with something that is not JSON: ${text.slice(0, 120)}` });
  }
  // the backend's error answer (`apps/aeroviz_backend/http_server.py`): {"ok": false, "error": …}
  if (!response.ok) throw new AutopilotError({ kind: "refused", status: response.status, error: (answer as { error: string }).error });
  return answer;
}
