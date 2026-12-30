/**
 * The dev server sends `public/`'s JSON gzipped: sirv, which serves `public/`, sends it raw, and a ground-truth
 * evaluation report is 50–180 MB (24 MB gzipped at level 1). Compressing 180 MB takes ~3 s on one core, so a file's
 * gzipped bytes are kept in memory by file and ETag (size + mtime), and a repeated open costs nothing. The kept bytes
 * stay under `cacheBytes` (a bound on this server's memory, not on what is served): the oldest finished entries go
 * first, a file's entry of an older ETag goes when a new one is made, and a file whose gzip alone is larger is served
 * but not kept. A request carrying the ETag is answered 304, as sirv's was. Anything this cannot serve — another
 * method, a Range, a client that does not accept gzip, a file it cannot read — goes on to Vite as before.
 */

import type { IncomingMessage, ServerResponse } from "node:http";
import { stat } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { gzip } from "node:zlib";
import type { Plugin } from "vite";

const gzipAsync = promisify(gzip);

export const GZIP_CACHE_BYTES = 256 * 1024 * 1024;

/** Whether an Accept-Encoding header accepts gzip: by its own entry if it has one, else by `*`; a q-value of 0
 *  refuses. */
export function acceptsGzip(header: string | undefined): boolean {
  const q = new Map<string, number>();
  for (const part of (header ?? "").split(",")) {
    const [coding, ...params] = part.trim().toLowerCase().split(";").map((item) => item.trim());
    const value = params.find((param) => param.startsWith("q="));
    q.set(coding, value === undefined ? 1 : Number(value.slice(2)));
  }
  const gzipQ = q.get("gzip") ?? q.get("*");
  return gzipQ !== undefined && gzipQ > 0;
}

/** The middleware, and a readout of what its cache holds (finished entries and their bytes) for the tests. */
export function gzipPublicJsonMiddleware(publicDir: string, cacheBytes = GZIP_CACHE_BYTES) {
  // file + ETag → its gzipped bytes (size null while compressing), oldest first; only finished entries are evicted
  // for room, every entry of a file whose ETag changed is dropped
  const cache = new Map<string, { bytes: Promise<Buffer>; size: number | null }>();
  let cachedBytes = 0;
  const drop = (key: string) => {
    cachedBytes -= cache.get(key)?.size ?? 0;
    cache.delete(key);
  };
  const gzipped = (file: string, etag: string): Promise<Buffer> => {
    const key = `${file}\n${etag}`;
    const kept = cache.get(key);
    if (kept !== undefined) return kept.bytes;
    for (const oldKey of [...cache.keys()]) {
      if (oldKey.startsWith(`${file}\n`)) drop(oldKey);   // the file changed: its older bytes, finished or not
    }
    const created = { bytes: readFile(file).then((raw) => gzipAsync(raw, { level: 1 })), size: null as number | null };
    cache.set(key, created);
    created.bytes.then((bytes) => {
      if (cache.get(key) !== created) return;   // dropped while it was compressing
      if (bytes.length > cacheBytes) {
        cache.delete(key);
        return;
      }
      created.size = bytes.length;
      cachedBytes += bytes.length;
      for (const [oldKey, old] of cache) {
        if (cachedBytes <= cacheBytes) break;
        if (oldKey !== key && old.size !== null) drop(oldKey);
      }
    }, () => cache.delete(key));
    return created.bytes;
  };
  const middleware = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawPath = (req.url ?? "").split("?")[0];
    if (req.method !== "GET" || !rawPath.endsWith(".json") || req.headers.range ||
        !acceptsGzip(req.headers["accept-encoding"])) return next();
    let url: string;
    try {
      url = decodeURIComponent(rawPath);
    } catch {
      return next();   // a malformed escape: Vite answers it as before
    }
    const file = path.join(publicDir, url);
    if (!file.startsWith(publicDir + path.sep)) return next();
    stat(file, (error, stats) => {
      if (error || !stats.isFile()) return next();
      const etag = `W/"${stats.size}-${Math.floor(stats.mtimeMs)}-gz"`;
      const cacheHeaders = () => {
        res.setHeader("ETag", etag);
        res.setHeader("Cache-Control", "no-cache");
        res.setHeader("Vary", "Accept-Encoding");
      };
      if (req.headers["if-none-match"] === etag) {
        cacheHeaders();
        res.statusCode = 304;
        res.end();
        return;
      }
      gzipped(file, etag).then((bytes) => {
        cacheHeaders();
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Content-Encoding", "gzip");
        res.setHeader("Content-Length", bytes.length);
        res.end(bytes);
      }, () => next());
    });
  };
  const kept = () => ({
    entries: [...cache.values()].filter((entry) => entry.size !== null).length,
    bytes: cachedBytes,
  });
  return { middleware, kept };
}

export function gzipPublicJson(publicDir: string): Plugin {
  return {
    name: "aeroviz-gzip-public-json",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use(gzipPublicJsonMiddleware(publicDir).middleware);
    },
  };
}
