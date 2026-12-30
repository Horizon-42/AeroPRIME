// @vitest-environment node
import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { acceptsGzip, gzipPublicJsonMiddleware } from "../gzipPublicJson";

interface Answer {
  passedOn: boolean;
  status: number;
  headers: Record<string, string | number>;
  body: Buffer | null;
}

/** One request through the middleware: what it answered, or that it passed the request on to Vite. */
function ask(
  middleware: ReturnType<typeof gzipPublicJsonMiddleware>["middleware"],
  url: string,
  headers: Record<string, string> = { "accept-encoding": "gzip, deflate" },
  method = "GET",
): Promise<Answer> {
  return new Promise((resolve) => {
    const answer: Answer = { passedOn: false, status: 200, headers: {}, body: null };
    const res = {
      set statusCode(value: number) { answer.status = value; },
      setHeader(name: string, value: string | number) { answer.headers[name] = value; },
      end(body?: Buffer) {
        answer.body = body ?? null;
        resolve(answer);
      },
    };
    middleware({ url, method, headers } as unknown as IncomingMessage, res as unknown as ServerResponse, () => {
      answer.passedOn = true;
      resolve(answer);
    });
  });
}

describe("gzipPublicJson", () => {
  let root: string;
  let publicDir: string;

  beforeEach(() => {
    root = mkdtempSync(path.join(tmpdir(), "gzip-public-"));
    publicDir = path.join(root, "public");
    mkdirSync(path.join(publicDir, "published"), { recursive: true });
    writeFileSync(path.join(publicDir, "published", "report.json"), JSON.stringify({ rows: [1, 2, 3] }));
    writeFileSync(path.join(root, "secret.json"), "{}");
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  it("sends a public JSON file gzipped, byte for byte, and answers its ETag with 304", async () => {
    const { middleware } = gzipPublicJsonMiddleware(publicDir);
    const answer = await ask(middleware, "/published/report.json?t=1");
    expect(answer.passedOn).toBe(false);
    expect(answer.headers["Content-Encoding"]).toBe("gzip");
    expect(gunzipSync(answer.body!).toString()).toBe(JSON.stringify({ rows: [1, 2, 3] }));
    const etag = String(answer.headers.ETag);

    const again = await ask(middleware, "/published/report.json", { "accept-encoding": "gzip", "if-none-match": etag });
    expect(again.status).toBe(304);
    expect(again.body).toBeNull();
  });

  it("sends a file's new bytes once it changed, never the kept ones, and keeps one entry a file", async () => {
    const { middleware, kept } = gzipPublicJsonMiddleware(publicDir);
    const file = path.join(publicDir, "published", "report.json");
    await ask(middleware, "/published/report.json");
    expect(kept().entries).toBe(1);
    writeFileSync(file, JSON.stringify({ rows: [4, 5, 6, 7] }));
    utimesSync(file, new Date(), new Date(Date.now() + 5000));
    const answer = await ask(middleware, "/published/report.json");
    expect(gunzipSync(answer.body!).toString()).toBe(JSON.stringify({ rows: [4, 5, 6, 7] }));
    expect(kept().entries).toBe(1);
    expect(kept().bytes).toBe(answer.body!.length);
  });

  it("serves a file whose gzip is larger than the memory bound but keeps none of it", async () => {
    const { middleware, kept } = gzipPublicJsonMiddleware(publicDir, 1);
    for (let i = 0; i < 2; i += 1) {
      const answer = await ask(middleware, "/published/report.json");
      expect(gunzipSync(answer.body!).toString()).toBe(JSON.stringify({ rows: [1, 2, 3] }));
      expect(kept()).toEqual({ entries: 0, bytes: 0 });
    }
  });

  it("passes on to Vite, setting no header, whatever it does not serve", async () => {
    const { middleware } = gzipPublicJsonMiddleware(publicDir);
    const cases: Array<[string, Record<string, string>, string]> = [
      ["/published/report.json", { "accept-encoding": "br" }, "GET"],
      ["/published/report.json", { "accept-encoding": "gzip;q=0, br" }, "GET"],
      ["/published/report.json", { "accept-encoding": "gzip", range: "bytes=0-9" }, "GET"],
      ["/published/report.json", { "accept-encoding": "gzip" }, "HEAD"],
      ["/published/report.czml", { "accept-encoding": "gzip" }, "GET"],
      ["/published/missing.json", { "accept-encoding": "gzip" }, "GET"],
      ["/published", { "accept-encoding": "gzip" }, "GET"],
      ["/../secret.json", { "accept-encoding": "gzip" }, "GET"],
      ["/published/bad%E0%A4%A.json", { "accept-encoding": "gzip" }, "GET"],
    ];
    for (const [url, headers, method] of cases) {
      const answer = await ask(middleware, url, headers, method);
      expect(answer.passedOn, `${method} ${url} ${JSON.stringify(headers)}`).toBe(true);
      expect(answer.headers).toEqual({});
    }
  });

  it("reads Accept-Encoding by gzip's own entry, else by *", () => {
    expect(acceptsGzip("gzip, deflate, br")).toBe(true);
    expect(acceptsGzip("GZIP;q=0.5")).toBe(true);
    expect(acceptsGzip("*")).toBe(true);
    expect(acceptsGzip("*;q=0, gzip")).toBe(true);
    expect(acceptsGzip("gzip;q=0, *")).toBe(false);
    expect(acceptsGzip("br")).toBe(false);
    expect(acceptsGzip(undefined)).toBe(false);
  });
});
