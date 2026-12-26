// Arivu AI image generator (server route, v56). Key stays in Vercel env only.
// Deploy target when approved: api/image.js in the arivu-ai-brain Vercel project.
//
// Model/request facts checked 2026-12-27 against official Google docs:
//   https://docs.cloud.google.com/gemini/platform/models/capabilities/image-generation
//   https://docs.cloud.google.com/gemini/platform/models/gemini/2-5-flash-image
// Current image models listed there: gemini-3.1-flash-image, gemini-3-pro-image,
// gemini-3.1-flash-lite-image, gemini-2.5-flash-image (plus Vertex-only
// gemini-nano-banana-3 / 2.1, not used here: this route uses an AI Studio API
// key against generativelanguage.googleapis.com).
// v55 bugs fixed: "gemini-3.5-flash-image" is not a real model and
// "gemini-2.0-flash-preview-image-generation" is legacy/deprecated, so 2 of 3
// attempts could never succeed; responseModalities now ["TEXT","IMAGE"] per
// the official REST example (was ["IMAGE"] only); aspect ratio is sent via
// generationConfig.imageConfig.aspectRatio (14 presets); API key goes in the
// x-goog-api-key header, never in the URL (keeps it out of logs/referrers).
// Custom pixel imageSize ("1920x1080") is documented only for
// gemini-nano-banana-3, so width/height are mapped to the nearest aspect
// preset instead of risking HTTP 400 on these models.
// Failure contract: 502 {error:"busy"} only — no upstream error reason leaks.

const MODELS = [
  "gemini-3.1-flash-image",      // current balanced default
  "gemini-2.5-flash-image",      // previous generation, still listed GA
  "gemini-3.1-flash-lite-image", // cheapest/fastest tier
  "gemini-3-pro-image",          // premium tier, last resort
];

// The 14 aspect presets accepted by imageConfig.aspectRatio.
const ASPECT_PRESETS = [
  "1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4",
  "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
];

const PER_MODEL_TIMEOUT_MS = 15000;
const TOTAL_BUDGET_MS = 55000; // stay inside typical serverless limits

function nearestAspect(width, height, aspect) {
  if (typeof aspect === "string" && ASPECT_PRESETS.includes(aspect.trim())) {
    return aspect.trim();
  }
  const w = Number(width), h = Number(height);
  if (!(w > 0) || !(h > 0)) return "1:1";
  const target = Math.log(w / h);
  let best = "1:1", bestDiff = Infinity;
  for (const p of ASPECT_PRESETS) {
    const [a, b] = p.split(":").map(Number);
    const diff = Math.abs(Math.log(a / b) - target);
    if (diff < bestDiff) { bestDiff = diff; best = p; }
  }
  return best;
}

function parseBody(req) {
  if (!req || req.body == null) return {};
  if (typeof req.body === "string") {
    try { return JSON.parse(req.body); } catch (e) { return {}; }
  }
  return req.body;
}

async function tryModel(model, prompt, aspectRatio, apiKey, timeoutMs, fetchFn) {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const r = await fetchFn(
      "https://generativelanguage.googleapis.com/v1beta/models/" +
        encodeURIComponent(model) + ":generateContent",
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
        signal: controller ? controller.signal : undefined,
        body: JSON.stringify({
          contents: [{ role: "user", parts: [{ text: "Generate an image: " + prompt }] }],
          generationConfig: {
            responseModalities: ["TEXT", "IMAGE"],
            imageConfig: { aspectRatio },
          },
        }),
      }
    );
    if (!r || !r.ok) {
      // Sanitized diagnostics for Vercel logs: model + status + error code
      // only. Never log key, prompt, or upstream message text.
      let code = "";
      try { const e = await r.json(); code = String((e && e.error && (e.error.status || e.error.code)) || "").slice(0, 60); } catch (e) {}
      console.error("[arivu-image] model=" + model + " status=" + (r ? r.status : 0) + " code=" + code);
      return null;
    }
    const d = await r.json();
    const parts = (d && d.candidates && d.candidates[0] &&
      d.candidates[0].content && d.candidates[0].content.parts) || [];
    for (const part of parts) {
      const inline = part && (part.inlineData || part.inline_data);
      if (inline && inline.data) {
        const mime = inline.mimeType || inline.mime_type || "image/png";
        return { image: "data:" + mime + ";base64," + inline.data, source: "ai", model };
      }
    }
    console.error("[arivu-image] model=" + model + " status=200 code=no-image-part");
    return null; // 200 but no image part (e.g. safety block) -> try next model
  } catch (e) {
    console.error("[arivu-image] model=" + model + " status=0 code=" + String((e && e.name) || "error").slice(0, 40));
    return null; // timeout/network/parse -> try next model, never leak reason
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "https://sreejithsureshkumar7-sketch.github.io");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ error: "busy" });

  const body = parseBody(req);
  const prompt = String(body.prompt || "").trim().slice(0, 1000);
  const apiKey = process.env.GEMINI_API_KEY;
  if (!prompt || !apiKey) return res.status(502).json({ error: "busy" });

  const aspectRatio = nearestAspect(body.width, body.height, body.aspectRatio || body.aspect);
  const fetchFn = handler._fetchFn || fetch;
  const deadline = Date.now() + TOTAL_BUDGET_MS;

  for (const model of MODELS) {
    const remaining = deadline - Date.now();
    if (remaining <= 0) break;
    const result = await tryModel(
      model, prompt, aspectRatio, apiKey,
      Math.min(PER_MODEL_TIMEOUT_MS, remaining), fetchFn
    );
    if (result) return res.status(200).json(result);
  }
  return res.status(502).json({ error: "busy" });
}

handler.MODELS = MODELS;
handler.ASPECT_PRESETS = ASPECT_PRESETS;
handler.nearestAspect = nearestAspect;
module.exports = handler;
