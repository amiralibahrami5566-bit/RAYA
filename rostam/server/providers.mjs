const PROVIDERS = {
  "openai-compatible": { keyEnv: "OPENAI_API_KEY", baseEnv: "OPENAI_BASE_URL", kind: "openai" },
  openai: { keyEnv: "OPENAI_API_KEY", baseEnv: "OPENAI_BASE_URL", kind: "openai" },
  mistral: { keyEnv: "MISTRAL_API_KEY", baseEnv: "MISTRAL_BASE_URL", defaultBase: "https://api.mistral.ai/v1", kind: "openai" },
  groq: { keyEnv: "GROQ_API_KEY", baseEnv: "GROQ_BASE_URL", defaultBase: "https://api.groq.com/openai/v1", kind: "openai" },
  deepseek: { keyEnv: "DEEPSEEK_API_KEY", baseEnv: "DEEPSEEK_BASE_URL", defaultBase: "https://api.deepseek.com/v1", kind: "openai" },
  together: { keyEnv: "TOGETHER_API_KEY", baseEnv: "TOGETHER_BASE_URL", defaultBase: "https://api.together.xyz/v1", kind: "openai" },
  anthropic: { keyEnv: "ANTHROPIC_API_KEY", baseEnv: "ANTHROPIC_BASE_URL", defaultBase: "https://api.anthropic.com", kind: "anthropic" },
  "google-gemini": { keyEnv: "GEMINI_API_KEY", baseEnv: "GEMINI_BASE_URL", defaultBase: "https://generativelanguage.googleapis.com", kind: "gemini" }
};

const trimSlash = value => String(value || "").replace(/\/+$/, "");

function providerSettings(model) {
  const name = String(model.provider || "openai-compatible").toLowerCase();
  const definition = PROVIDERS[name];
  if (!definition) throw Object.assign(new Error(`Unsupported provider: ${name}`), { status: 400, code: "UNSUPPORTED_PROVIDER" });
  const apiKey = process.env[definition.keyEnv] || "";
  if (!apiKey) throw Object.assign(new Error(`Server secret ${definition.keyEnv} is not configured.`), { status: 503, code: "PROVIDER_NOT_CONFIGURED" });
  const baseUrl = trimSlash(process.env[definition.baseEnv] || definition.defaultBase || "https://api.openai.com/v1");
  return { name, definition, apiKey, baseUrl };
}

function splitSystem(messages) {
  const system = messages.filter(m => m.role === "system").map(m => m.content).join("\n\n");
  const rest = messages.filter(m => m.role !== "system");
  return { system, rest };
}

async function fetchJson(url, options) {
  let response;
  try {
    response = await fetch(url, { ...options, signal: AbortSignal.timeout(90000) });
  } catch {
    throw Object.assign(new Error("The model provider could not be reached."), { status: 502, code: "PROVIDER_UNREACHABLE" });
  }
  const raw = await response.text().catch(() => "");
  let data;
  try { data = raw ? JSON.parse(raw) : {}; } catch { data = null; }
  if (!response.ok) {
    const message = data?.error?.message || data?.message || `Provider returned HTTP ${response.status}.`;
    throw Object.assign(new Error(String(message).slice(0, 500)), { status: 502, code: "PROVIDER_ERROR" });
  }
  if (!data) throw Object.assign(new Error("Provider returned invalid JSON."), { status: 502, code: "INVALID_PROVIDER_RESPONSE" });
  return data;
}

export function listSupportedProviders() {
  return Object.entries(PROVIDERS).map(([id, value]) => ({ id, apiStyle: value.kind, keyConfigured: Boolean(process.env[value.keyEnv]) }));
}

export async function callProvider(model, messages, options = {}) {
  const { name, definition, apiKey, baseUrl } = providerSettings(model);
  const maxTokens = Math.max(1, Math.min(8192, Number(options.maxTokens) || 1024));
  const temperature = Number.isFinite(options.temperature) ? Math.max(0, Math.min(1.5, options.temperature)) : 0.7;

  if (definition.kind === "openai") {
    const data = await fetchJson(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${apiKey}`, "content-type": "application/json" },
      body: JSON.stringify({ model: model.id, messages, temperature, max_tokens: maxTokens, stream: false })
    });
    const content = data.choices?.[0]?.message?.content;
    if (typeof content !== "string") throw Object.assign(new Error("OpenAI-compatible provider returned no text choice."), { status: 502, code: "INVALID_PROVIDER_RESPONSE" });
    return { id: data.id || null, provider: name, model: model.id, choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: data.choices?.[0]?.finish_reason || "stop" }], usage: data.usage || null };
  }

  if (definition.kind === "anthropic") {
    const { system, rest } = splitSystem(messages);
    const data = await fetchJson(`${baseUrl}/v1/messages`, {
      method: "POST",
      headers: { "x-api-key": apiKey, "anthropic-version": "2023-06-01", "content-type": "application/json" },
      body: JSON.stringify({ model: model.id, max_tokens: maxTokens, temperature, ...(system ? { system } : {}), messages: rest.map(m => ({ role: m.role === "assistant" ? "assistant" : "user", content: m.content })) })
    });
    const content = (data.content || []).filter(part => part.type === "text").map(part => part.text).join("");
    if (!content) throw Object.assign(new Error("Anthropic returned no text content."), { status: 502, code: "INVALID_PROVIDER_RESPONSE" });
    return { id: data.id || null, provider: name, model: model.id, choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: data.stop_reason || "stop" }], usage: data.usage || null };
  }

  if (definition.kind === "gemini") {
    const { system, rest } = splitSystem(messages);
    const contents = rest.map(m => ({ role: m.role === "assistant" ? "model" : "user", parts: [{ text: m.content }] }));
    const data = await fetchJson(`${baseUrl}/v1beta/models/${encodeURIComponent(model.id)}:generateContent`, {
      method: "POST",
      headers: { "x-goog-api-key": apiKey, "content-type": "application/json" },
      body: JSON.stringify({ ...(system ? { systemInstruction: { parts: [{ text: system }] } } : {}), contents, generationConfig: { maxOutputTokens: maxTokens, temperature } })
    });
    const content = (data.candidates?.[0]?.content?.parts || []).map(part => part.text || "").join("");
    if (!content) throw Object.assign(new Error("Gemini returned no text candidate."), { status: 502, code: "INVALID_PROVIDER_RESPONSE" });
    return { id: null, provider: name, model: model.id, choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: data.candidates?.[0]?.finishReason || "stop" }], usage: data.usageMetadata || null };
  }

  throw Object.assign(new Error("Provider adapter is not implemented."), { status: 501, code: "ADAPTER_NOT_IMPLEMENTED" });
}
