import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { listSupportedProviders } from "./providers.mjs";

test("provider registry exposes multiple API families", () => {
  const providers = listSupportedProviders();
  const ids = providers.map(p => p.id);
  for (const id of ["openai", "anthropic", "google-gemini", "mistral", "groq", "deepseek", "together"]) {
    assert.ok(ids.includes(id), "missing provider " + id);
  }
  assert.equal(providers.find(p => p.id === "anthropic").apiStyle, "anthropic");
  assert.equal(providers.find(p => p.id === "google-gemini").apiStyle, "gemini");
});

test("live research uses server-side Brave key and has bounded queries", async () => {
  const source = await readFile(new URL("./index.mjs", import.meta.url), "utf8");
  assert.match(source, /BRAVE_SEARCH_API_KEY/);
  assert.match(source, /X-Subscription-Token/);
  assert.match(source, /url\.pathname === "\/api\/research"/);
  assert.match(source, /query\.length > 1500/);
  assert.doesNotMatch(source, /localStorage/);
});

test("Safari app is served from the same origin as the API", async () => {
  const source = await readFile(new URL("./index.mjs", import.meta.url), "utf8");
  assert.match(source, /allowedStatic = new Set\(\["index\.html", "manifest\.webmanifest", "sw\.js"\]\)/);
  assert.match(source, /SameSite=Lax/);
  assert.match(source, /server\.listen\(PORT, "0\.0\.0\.0"/);
});
