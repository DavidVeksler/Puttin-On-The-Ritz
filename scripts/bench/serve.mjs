// Serves a production build with the cache rules of its _headers file and ETag
// revalidation, like Workers static assets. Text is gzipped, binaries are not.
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, normalize } from "node:path";
import { gzipSync } from "node:zlib";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".webp": "image/webp",
  ".avif": "image/avif",
  ".mp3": "audio/mpeg",
  ".glb": "model/gltf-binary",
  ".ktx2": "image/ktx2",
  ".woff2": "font/woff2",
};

export function serve(root, port = 0) {
  const rules = [];
  const headers = join(root, "_headers");
  if (existsSync(headers))
    for (const line of readFileSync(headers, "utf8").split(/\r?\n/)) {
      if (/^\S/.test(line))
        rules.push([
          new RegExp(
            "^" + line.trim().replace(/[.]/g, "\\.").replace(/\*/g, ".*") + "$",
          ),
          {},
        ]);
      else if (line.trim()) {
        const at = line.indexOf(":");
        rules.at(-1)[1][line.slice(0, at).trim().toLowerCase()] = line
          .slice(at + 1)
          .trim();
      }
    }
  const files = new Map();
  const server = createServer((request, response) => {
    let path = decodeURIComponent(new URL(request.url, "http://x").pathname);
    if (path.endsWith("/")) path += "index.html";
    const file = normalize(join(root, path));
    if (
      !file.startsWith(normalize(root)) ||
      !existsSync(file) ||
      !statSync(file).isFile()
    ) {
      response.writeHead(404).end();
      return;
    }
    if (!files.has(file)) {
      const type = TYPES[extname(file)] || "application/octet-stream";
      let body = readFileSync(file);
      const etag = '"' + createHash("md5").update(body).digest("hex") + '"';
      const text = /text|svg/.test(type);
      if (text) body = gzipSync(body);
      files.set(file, { type, body, etag, text });
    }
    const { type, body, etag, text } = files.get(file);
    const out = { "cache-control": "public, max-age=0, must-revalidate" };
    for (const [match, set] of rules)
      if (match.test(path)) Object.assign(out, set);
    Object.assign(out, { etag, "content-type": type });
    if (text) out["content-encoding"] = "gzip";
    if (request.headers["if-none-match"] === etag) {
      response.writeHead(304, out).end();
      return;
    }
    out["content-length"] = body.length;
    response.writeHead(200, out).end(body);
  });
  return new Promise((done) =>
    server.listen(port, "127.0.0.1", () =>
      done({
        url: `http://127.0.0.1:${server.address().port}/`,
        close: () => server.close(),
      }),
    ),
  );
}

if (process.argv[1]?.endsWith("serve.mjs")) {
  const { url } = await serve(
    process.argv[2] || "dist",
    Number(process.argv[3] || 5398),
  );
  console.log(url);
}
