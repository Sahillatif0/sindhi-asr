import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const walk = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
  entry.isDirectory() ? walk(resolve(dir, entry.name)) : [resolve(dir, entry.name)]
);
const src = walk(resolve(root, "src"));
assert.ok(!src.some((p) => /\/app\/api\/|\/route\.[jt]sx?$/.test(p)), "Public demo must not have a server API route");
const source = src.filter((p) => /\.[jt]sx?$/.test(p)).map((p) => readFileSync(p, "utf8")).join("\n");
assert.doesNotMatch(source, /\b(?:customEndpoint|hfToken|ASR_BACKEND_URL|HF_TOKEN|MediaRecorder|getUserMedia)\b|\/api\/transcribe/);
assert.match(source, /Sample-only demo/);
assert.match(readFileSync(resolve(root, "next.config.ts"), "utf8"), /output:\s*"export"/);
const headers = JSON.parse(readFileSync(resolve(root, "vercel.json"), "utf8")).headers[0].headers;
assert.ok(headers.some(({ key, value }) => key === "Permissions-Policy" && value.includes("microphone=()")));
assert.ok(headers.some(({ key, value }) => key === "Content-Security-Policy" && value.includes("connect-src 'self'")));
const clips = readdirSync(resolve(root, "public/samples")).filter((f) => f.endsWith(".wav"));
assert.equal(clips.length, 4);
if (process.argv.includes("--built")) {
  const out = resolve(root, "out");
  assert.ok(existsSync(resolve(out, "index.html")), "Static export must contain index.html");
  assert.ok(!existsSync(resolve(out, "api")), "Static export must have no API directory");
  assert.match(readFileSync(resolve(out, "index.html"), "utf8"), /Sample-only demo/);
  for (const clip of clips) assert.ok(existsSync(resolve(out, "samples", clip)), clip);
}
console.log("Public sample demo checks passed.");
