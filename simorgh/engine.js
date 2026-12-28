import { Tokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers/+esm";

const MODEL_URL = "https://huggingface.co/tm13911391/simorgh-model/resolve/a4593a9/model_int8.onnx";
const TOKENIZER_URL = "https://huggingface.co/tm13911391/simorgh-model/resolve/a4593a9/tokenizer.json";
const CACHE_NAME = "simorgh-assets-v1";
const $ = (id) => document.getElementById(id);
const input = $("input"), chat = $("chat"), statusEl = $("status");
const loadBtn = $("loadModel"), progressBar = $("progressBar"), loadInfo = $("loadInfo");
const welcome = $("welcome"), suggestions = $("suggestions"), sendBtn = $("send");
let ort, session, tokenizer, tokenIds = {}, busy = false;
let history = [];
try { history = JSON.parse(localStorage.getItem("simorgh_chat_v1") || "[]"); } catch { history = []; }

function status(text, good = false) {
  statusEl.textContent = text;
  statusEl.style.color = good ? "#8ce8cf" : "#ffdca5";
  statusEl.style.borderColor = good ? "#68e0dc66" : "#b78a4c55";
}
function saveHistory() {
  history = history.slice(-12);
  try { localStorage.setItem("simorgh_chat_v1", JSON.stringify(history)); } catch {}
}
function render() {
  chat.replaceChildren();
  for (const m of history) {
    const el = document.createElement("div");
    el.className = "msg " + (m.role === "user" ? "user" : "assistant");
    el.textContent = m.text;
    chat.appendChild(el);
  }
  welcome.hidden = history.length > 0;
  suggestions.hidden = history.length > 0;
  chat.scrollTop = chat.scrollHeight;
}
function showProgress(p, label) {
  progressBar.style.width = Math.max(0, Math.min(100, p)) + "%";
  loadInfo.textContent = label;
}
async function cachedAsset(url, label, onProgress) {
  const cache = await caches.open(CACHE_NAME);
  const old = await cache.match(url);
  if (old) {
    onProgress?.(100, label + " از حافظهٔ مرورگر خوانده شد");
    return await old.arrayBuffer();
  }
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error("دریافت " + label + " ناموفق بود: HTTP " + response.status);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body) {
    const data = await response.arrayBuffer();
    await cache.put(url, new Response(data, { headers: response.headers }));
    onProgress?.(100, label + " دریافت شد");
    return data;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const percent = total ? received / total * 100 : 0;
    onProgress?.(percent, label + " · " + (received / 1048576).toFixed(1) + " مگابایت" + (total ? " از " + (total / 1048576).toFixed(1) : ""));
  }
  const blob = new Blob(chunks);
  await cache.put(url, new Response(blob, { headers: response.headers }));
  onProgress?.(100, label + " ذخیره شد");
  return await blob.arrayBuffer();
}
async function loadModel() {
  if (session) return;
  loadBtn.disabled = true;
  status("در حال آماده‌سازی موتور...");
  try {
    if (!("serviceWorker" in navigator) || !("caches" in window)) {
      throw new Error("این مرورگر ذخیره‌سازی لازم را در دسترس نگذاشته است.");
    }
    if (!window.ort) throw new Error("موتور ONNX بارگذاری نشد. صفحه را با اینترنت دوباره باز کن.");
    ort = window.ort;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    status("در حال دریافت توکنایزر...");
    const tokenizerBuffer = await cachedAsset(TOKENIZER_URL, "توکنایزر", (p, t) => showProgress(p, t));
    tokenizer = Tokenizer.fromJson(new TextDecoder().decode(tokenizerBuffer));
    const special = (s) => {
      const enc = tokenizer.encode(s, { addSpecialTokens: false });
      const ids = Array.from(enc.ids);
      enc.free?.();
      if (ids.length !== 1) throw new Error("توکن ویژهٔ " + s + " در توکنایزر شناسایی نشد.");
      return ids[0];
    };
    tokenIds = {
      bos: special("<|bos|>"),
      user: special("<|user|>"),
      assistant: special("<|assistant|>"),
      context: special("<|context|>"),
      end: special("<|end|>")
    };

    status("در حال دریافت مدل ۱۳٫۳ مگابایتی...");
    const modelBuffer = await cachedAsset(MODEL_URL, "مدل INT8", (p, t) => {
      showProgress(p, t);
      status("دریافت مدل · " + Math.round(p) + "%");
    });
    status("در حال ساخت موتور ONNX...");
    session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    const requiredInputs = session.inputNames;
    if (!requiredInputs.includes("input_ids") || !requiredInputs.includes("past_kv")) {
      throw new Error("ساختار ورودی فایل ONNX با نسخهٔ مورد انتظار یکی نیست: " + requiredInputs.join(", "));
    }
    if (!session.outputNames.includes("logits") || !session.outputNames.includes("present_kv")) {
      throw new Error("ساختار خروجی فایل ONNX با نسخهٔ مورد انتظار یکی نیست.");
    }
    progressBar.style.width = "100%";
    loadInfo.textContent = "مدل و توکنایزر بارگذاری شدند. وزن مدل ۱۳٫۳ مگابایت + توکنایزر ۱٫۰۷ مگابایت؛ کتابخانهٔ اجرا جداگانه است.";
    status("مدل روی دستگاه آماده است", true);
    loadBtn.textContent = "مدل آماده است ✓";
    loadBtn.disabled = true;
    input.focus();
  } catch (err) {
    console.error(err);
    status("بارگذاری کامل نشد");
    loadInfo.textContent = (err && err.message ? err.message : String(err)) + " · برای تلاش دوباره دکمه را بزن.";
    loadBtn.disabled = false;
  }
}
function makePrompt(message) {
  const previous = history.slice(0, -1).slice(-4);
  let prompt = "<|bos|>" + previous.map(m =>
    (m.role === "user" ? "<|user|>" : "<|assistant|>") + m.text + "<|end|>"
  ).join("") + "<|user|>" + message + "<|context|><|assistant|>";
  let enc = tokenizer.encode(prompt, { addSpecialTokens: false });
  let ids = Array.from(enc.ids);
  enc.free?.();
  if (ids.length > 240) ids = [tokenIds.bos, ...ids.slice(-239)];
  return ids;
}
function chooseToken(logits, generated) {
  const values = Array.from(logits);
  const seen = new Set(generated.slice(-128));
  for (const id of seen) {
    if (id >= 0 && id < values.length) values[id] = values[id] < 0 ? values[id] * 1.15 : values[id] / 1.15;
  }
  const candidates = values.map((v, id) => ({ id, score: v / 0.7 }))
    .sort((a, b) => b.score - a.score).slice(0, 40);
  const max = candidates[0].score;
  const probs = candidates.map(x => Math.exp(x.score - max));
  const sum = probs.reduce((a, b) => a + b, 0);
  let cumulative = 0, kept = [];
  for (let i = 0; i < candidates.length; i++) {
    const p = probs[i] / sum;
    kept.push({ id: candidates[i].id, p });
    cumulative += p;
    if (cumulative >= 0.9) break;
  }
  const total = kept.reduce((a, x) => a + x.p, 0);
  let r = Math.random() * total;
  for (const item of kept) { r -= item.p; if (r <= 0) return item.id; }
  return kept[kept.length - 1].id;
}
async function generate(message) {
  const ids = makePrompt(message);
  const inputName = "input_ids", pastName = "past_kv";
  const emptyPast = new ort.Tensor("float32", new Float32Array(0), [6, 2, 1, 6, 0, 48]);
  let result = await session.run({
    [inputName]: new ort.Tensor("int64", BigInt64Array.from(ids, x => BigInt(x)), [1, ids.length]),
    [pastName]: emptyPast
  });
  let past = result.present_kv;
  let logits = result.logits.data;
  const generated = [];
  for (let step = 0; step < 88; step++) {
    const next = chooseToken(logits, [...ids, ...generated]);
    if (next === tokenIds.end) break;
    generated.push(next);
    if (generated.length >= 88) break;
    result = await session.run({
      [inputName]: new ort.Tensor("int64", BigInt64Array.of(BigInt(next)), [1, 1]),
      [pastName]: new ort.Tensor("float32", past.data, past.dims)
    });
    past = result.present_kv;
    logits = result.logits.data;
  }
  const answer = tokenizer.decode(Uint32Array.from(generated), true).trim();
  return answer || "مدل پاسخی تولید نکرد. لطفاً سؤال را کوتاه‌تر و روشن‌تر بنویس.";
}
async function send(text) {
  const value = (text || input.value).trim();
  if (!value || busy) return;
  if (!session) {
    status("اول مدل را دانلود و فعال کن");
    loadInfo.textContent = "برای پاسخ واقعی، ابتدا دکمهٔ «دانلود و فعال‌سازی مغز سیمرغ» را بزن.";
    return;
  }
  busy = true;
  sendBtn.disabled = true;
  const userMessage = { role: "user", text: value };
  history.push(userMessage);
  saveHistory(); render();
  input.value = "";
  const pending = document.createElement("div");
  pending.className = "msg assistant";
  pending.textContent = "سیمرغ در حال فکرکردن است…";
  chat.appendChild(pending);
  status("در حال تولید پاسخ...");
  try {
    const answer = await generate(value);
    pending.textContent = answer;
    history.push({ role: "assistant", text: answer });
    saveHistory();
    status("مدل آماده است", true);
  } catch (err) {
    console.error(err);
    pending.textContent = "اجرای مدل با خطا روبه‌رو شد: " + (err?.message || String(err));
    status("خطا در اجرای مدل");
  } finally {
    busy = false;
    sendBtn.disabled = false;
    chat.scrollTop = chat.scrollHeight;
    input.focus();
  }
}
loadBtn.addEventListener("click", loadModel);
sendBtn.addEventListener("click", () => send());
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
document.querySelectorAll("[data-prompt]").forEach(b => b.addEventListener("click", () => send(b.dataset.prompt)));
render();
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./sw.js").catch(err => console.warn("Service worker:", err));
}
