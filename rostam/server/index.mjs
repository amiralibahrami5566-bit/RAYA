import http from "node:http";
import crypto from "node:crypto";
import { URL, fileURLToPath } from "node:url";
import path from "node:path";
import { readFile } from "node:fs/promises";
import { callProvider, listSupportedProviders } from "./providers.mjs";

const PORT = Number(process.env.PORT || 8787);
const APP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CLIENT_API_KEY = process.env.ROSTAM_CLIENT_API_KEY || "";
const ACCESS_PASSWORD = process.env.ROSTAM_ACCESS_PASSWORD || "";
const SESSION_SECRET = process.env.ROSTAM_SESSION_SECRET || "";
const BRAVE_SEARCH_API_KEY = process.env.BRAVE_SEARCH_API_KEY || "";
const ALLOWED_ORIGIN = process.env.ROSTAM_ALLOWED_ORIGIN || "";
const MODEL_LIST = (() => {
  try {
    const configured = JSON.parse(process.env.ROSTAM_MODELS || "[]");
    if (Array.isArray(configured)) return configured;
  } catch { /* invalid model config yields an empty registry */ }
  return process.env.ROSTAM_MODEL ? [{ id: process.env.ROSTAM_MODEL, name: process.env.ROSTAM_MODEL, provider: "openai-compatible", enabled: true }] : [];
})();

const json = (res, status, value) => {
  res.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" });
  res.end(JSON.stringify(value));
};
const sendError = (res, status, code, message) => json(res, status, { error: { code, message } });

function readBody(req, maxBytes = 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", chunk => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(Object.assign(new Error("Request body too large"), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString("utf8"))); }
      catch { reject(Object.assign(new Error("Invalid JSON body"), { status: 400 })); }
    });
    req.on("error", reject);
  });
}

function makeSession(expiry) {
  const payload = Buffer.from(String(expiry)).toString("base64url");
  const signature = crypto.createHmac("sha256", SESSION_SECRET).update(payload).digest("base64url");
  return payload + "." + signature;
}
function validSession(req) {
  if (!SESSION_SECRET) return false;
  const cookie = req.headers.cookie || "";
  const token = cookie.split(";").map(v => v.trim()).find(v => v.startsWith("rostam_session="))?.slice("rostam_session=".length);
  if (!token) return false;
  const [payload, signature] = token.split(".");
  if (!payload || !signature) return false;
  const expected = crypto.createHmac("sha256", SESSION_SECRET).update(payload).digest();
  const actual = Buffer.from(signature, "base64url");
  if (actual.length !== expected.length || !crypto.timingSafeEqual(actual, expected)) return false;
  const expiry = Number(Buffer.from(payload, "base64url").toString("utf8"));
  return Number.isFinite(expiry) && expiry > Date.now();
}
function authorized(req) {
  return validSession(req) || (Boolean(CLIENT_API_KEY) && req.headers.authorization === "Bearer " + CLIENT_API_KEY);
}

const researchWindows = new Map();
function allowResearch(ip) {
  const now = Date.now(), windowMs = 60000, limit = 8;
  const recent = (researchWindows.get(ip) || []).filter(t => now - t < windowMs);
  if (recent.length >= limit) return false;
  recent.push(now); researchWindows.set(ip, recent); return true;
}
async function braveSearch(query) {
  const url = new URL("https://api.search.brave.com/res/v1/web/search");
  url.searchParams.set("q", query); url.searchParams.set("count", "6");
  url.searchParams.set("safesearch", "strict"); url.searchParams.set("search_lang", "fa"); url.searchParams.set("country", "ALL");
  const response = await fetch(url, { headers: { "Accept": "application/json", "X-Subscription-Token": BRAVE_SEARCH_API_KEY }, signal: AbortSignal.timeout(20000) });
  if (!response.ok) throw Object.assign(new Error("سرویس جستجوی وب پاسخ مناسب نداد (" + response.status + ")."), { status: 502, code: "SEARCH_PROVIDER_ERROR" });
  const data = await response.json();
  return (data.web?.results || []).slice(0, 6).map(x => ({ title: String(x.title || "بدون عنوان").slice(0, 300), url: String(x.url || ""), description: String(x.description || "").slice(0, 1200) })).filter(x => /^https?:\\/\\//i.test(x.url));
}
const server = http.createServer(async (req, res) => {
  const origin = req.headers.origin || "";
  if (ALLOWED_ORIGIN && origin && origin !== ALLOWED_ORIGIN) return sendError(res, 403, "ORIGIN_NOT_ALLOWED", "This origin is not allowed.");
  if (origin && ALLOWED_ORIGIN && origin === ALLOWED_ORIGIN) {
    res.setHeader("access-control-allow-origin", origin);
    res.setHeader("vary", "Origin");
    res.setHeader("access-control-allow-headers", "authorization, content-type");
    res.setHeader("access-control-allow-credentials", "true");
    res.setHeader("access-control-allow-methods", "GET, POST, OPTIONS");
  }
  if (req.method === "OPTIONS") { res.writeHead(204); return res.end(); }

  const url = new URL(req.url || "/", "http://localhost");
  if (url.pathname === "/api/login" && req.method === "POST") {
    if (!ACCESS_PASSWORD || !SESSION_SECRET) return sendError(res, 503, "AUTH_NOT_CONFIGURED", "Set ROSTAM_ACCESS_PASSWORD and ROSTAM_SESSION_SECRET on the server.");
    let body;
    try { body = await readBody(req, 4096); }
    catch (error) { return sendError(res, error.status || 400, "BAD_REQUEST", error.message); }
    const supplied = Buffer.from(String(body?.password || ""));
    const expected = Buffer.from(ACCESS_PASSWORD);
    if (supplied.length !== expected.length || !crypto.timingSafeEqual(supplied, expected)) return sendError(res, 401, "INVALID_PASSWORD", "رمز ورود درست نیست.");
    const token = makeSession(Date.now() + 12 * 60 * 60 * 1000);
    res.setHeader("set-cookie", "rostam_session=" + token + "; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=43200");
    return json(res, 200, { ok: true, expiresIn: 43200 });
  }
  if (url.pathname === "/api/logout" && req.method === "POST") {
    res.setHeader("set-cookie", "rostam_session=; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=0");
    return json(res, 200, { ok: true });
  }
  if (url.pathname === "/api/health" && req.method === "GET") {
    return json(res, 200, {
      status: "ok",
      clientAuthConfigured: Boolean(CLIENT_API_KEY),
      configuredProviders: listSupportedProviders().filter(p => p.keyConfigured).map(p => p.id),
      researchConfigured: Boolean(BRAVE_SEARCH_API_KEY),
      modelsConfigured: MODEL_LIST.filter(m => m && m.enabled !== false).length
    });
  }
  if (!authorized(req)) return sendError(res, 401, "UNAUTHORIZED", "A valid server-to-server ROSTAM client key is required.");

  if (url.pathname === "/api/providers" && req.method === "GET") {
    return json(res, 200, { data: listSupportedProviders() });
  }
  if (url.pathname === "/api/models" && req.method === "GET") {
    const models = MODEL_LIST.filter(m => m && m.enabled !== false).map(m => ({
      id: String(m.id || ""),
      name: String(m.name || m.id || ""),
      provider: String(m.provider || "openai-compatible"),
      capabilities: Array.isArray(m.capabilities) ? m.capabilities : ["chat"]
    })).filter(m => m.id);
    return json(res, 200, { data: models });
  }
  if (url.pathname === "/api/research" && req.method === "POST") {
    let body;
    try { body = await readBody(req, 16384); }
    catch (error) { return sendError(res, error.status || 400, "BAD_REQUEST", error.message); }
    const query = String(body?.query || "").trim();
    if (query.length < 3 || query.length > 1500) return sendError(res, 400, "INVALID_QUERY", "موضوع تحقیق باید بین ۳ تا ۱۵۰۰ نویسه باشد.");
    if (!BRAVE_SEARCH_API_KEY) return sendError(res, 503, "SEARCH_NOT_CONFIGURED", "کلید جستجوی وب هنوز در تنظیمات محرمانهٔ سرور ثبت نشده است.");
    const ip = String(req.headers["x-forwarded-for"] || req.socket.remoteAddress || "unknown").split(",")[0].trim();
    if (!allowResearch(ip)) return sendError(res, 429, "RATE_LIMITED", "تعداد جستجوها زیاد است؛ یک دقیقه بعد دوباره امتحان کن.");
    const model = MODEL_LIST.find(m => m && m.id === body?.model && m.enabled !== false);
    if (!model) return sendError(res, 400, "UNKNOWN_MODEL", "برای تحلیل منابع یک مدل فعال انتخاب کن.");
    try {
      const sources = await braveSearch(query);
      if (!sources.length) return json(res, 200, { answer: "منبع قابل استفاده‌ای پیدا نشد. عبارت جستجو را دقیق‌تر کن.", sources: [] });
      const sourceText = sources.map((v, i) => "[" + (i + 1) + "] " + v.title + "\\nURL: " + v.url + "\\nخلاصه: " + v.description).join("\\n\\n");
      const messages = [
        { role: "system", content: "تو دستیار پژوهشی فارسی هستی. فقط بر اساس منابع ارائه‌شده پاسخ بده. برای هر ادعای factual ارجاع شماره‌ای مانند [1] بگذار. اگر شواهد کافی نیست، صریح بگو. منابع را جعل نکن و تفاوت واقعیت و برداشت را روشن کن." },
        { role: "user", content: "موضوع تحقیق: " + query + "\\n\\nنتایج جستجوی وب (ممکن است خلاصه باشند):\\n" + sourceText + "\\n\\nیک جمع‌بندی دقیق و کوتاه فارسی با ارجاع درون‌متنی ارائه کن." }
      ];
      const result = await callProvider(model, messages, { temperature: 0.2, maxTokens: 1400 });
      return json(res, 200, { answer: result.choices?.[0]?.message?.content || "پاسخ خالی بود.", sources });
    } catch (error) { return sendError(res, error.status || 500, error.code || "RESEARCH_FAILED", error.message || "تحقیق ناموفق بود."); }
  }
  if (url.pathname === "/api/chat" && req.method === "POST") {
    let body;
    try { body = await readBody(req); }
    catch (error) { return sendError(res, error.status || 400, "BAD_REQUEST", error.message); }
    const model = MODEL_LIST.find(m => m && m.id === body?.model && m.enabled !== false);
    if (!model) return sendError(res, 400, "UNKNOWN_MODEL", "Select a model enabled in the server registry.");
    if (!Array.isArray(body.messages) || body.messages.length < 1 || body.messages.length > 40) return sendError(res, 400, "INVALID_MESSAGES", "messages must contain between 1 and 40 entries.");
    const messages = body.messages.map(m => {
      if (!m || !["system", "user", "assistant"].includes(m.role) || typeof m.content !== "string" || m.content.length > 24000) return null;
      return { role: m.role, content: m.content };
    });
    if (messages.some(m => !m)) return sendError(res, 400, "INVALID_MESSAGE", "Each message needs a supported role and text content.");
    try {
      const result = await callProvider(model, messages, { temperature: body.temperature, maxTokens: body.max_tokens });
      return json(res, 200, result);
    } catch (error) {
      return sendError(res, error.status || 500, error.code || "INTERNAL_ERROR", error.message || "Unexpected gateway error.");
    }
  }
  if (req.method === "GET" && !url.pathname.startsWith("/api/")) {
    const staticName = url.pathname === "/" ? "index.html" : (url.pathname.startsWith("/") ? url.pathname.slice(1) : url.pathname);
    const allowedStatic = new Set(["index.html", "manifest.webmanifest", "sw.js"]);
    if (!allowedStatic.has(staticName)) return sendError(res, 404, "NOT_FOUND", "File not found.");
    try {
      const body = await readFile(path.join(APP_ROOT, staticName));
      const types = { "index.html": "text/html; charset=utf-8", "manifest.webmanifest": "application/manifest+json; charset=utf-8", "sw.js": "text/javascript; charset=utf-8" };
      res.writeHead(200, { "content-type": types[staticName], "cache-control": staticName === "index.html" ? "no-cache" : "public, max-age=3600", "x-content-type-options": "nosniff" });
      return res.end(body);
    } catch { return sendError(res, 404, "STATIC_NOT_FOUND", "Static app file is missing."); }
  }
  return sendError(res, 404, "NOT_FOUND", "Route not found.");
});

server.listen(PORT, "0.0.0.0", () => console.log(`ROSTAM API gateway listening on port ${PORT}`));
