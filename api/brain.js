// Arivu brain proxy - keys server-la maraichu irukum (Vercel env)
export default async function handler(req, res) {
  const origin = req.headers.origin || "";
  const allowed = origin === "https://sreejithsureshkumar7-sketch.github.io";
  res.setHeader("Access-Control-Allow-Origin", allowed ? origin : "https://sreejithsureshkumar7-sketch.github.io");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(200).end();
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
  const prompt = (req.body && req.body.prompt || "").slice(0, 4000);
  if (!prompt) return res.status(400).json({ error: "prompt venum" });
  async function viaGroq() {
    const k = process.env.GROQ_API_KEY;
    if (!k) throw new Error("no groq");
    const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + k },
      body: JSON.stringify({ model: "llama-3.3-70b-versatile", messages: [{ role: "user", content: prompt }], max_tokens: 800 })
    });
    const d = await r.json();
    const t = d.choices?.[0]?.message?.content || "";
    if (!t) throw new Error("empty");
    return t;
  }
  async function viaCerebras() {
    const k = process.env.CEREBRAS_API_KEY;
    if (!k) throw new Error("no cerebras");
    const r = await fetch("https://api.cerebras.ai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + k },
      body: JSON.stringify({ model: "llama-3.3-70b", messages: [{ role: "user", content: prompt }], max_tokens: 800 })
    });
    const d = await r.json();
    const t = d.choices?.[0]?.message?.content || "";
    if (!t) throw new Error("empty");
    return t;
  }
  async function viaMistral() {
    const k = process.env.MISTRAL_API_KEY;
    if (!k) throw new Error("no mistral");
    const r = await fetch("https://api.mistral.ai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + k },
      body: JSON.stringify({ model: "mistral-small-latest", messages: [{ role: "user", content: prompt }], max_tokens: 800 })
    });
    const d = await r.json();
    const t = d.choices?.[0]?.message?.content || "";
    if (!t) throw new Error("empty");
    return t;
  }
  async function viaDeepSeek() {
    const k = process.env.DEEPSEEK_API_KEY;
    if (!k) throw new Error("no deepseek");
    const r = await fetch("https://api.deepseek.com/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + k },
      body: JSON.stringify({ model: "deepseek-chat", messages: [{ role: "user", content: prompt }], max_tokens: 800 })
    });
    const d = await r.json();
    const t = d.choices?.[0]?.message?.content || "";
    if (!t) throw new Error("empty");
    return t;
  }
  async function viaGemini() {
    const key = process.env.GEMINI_API_KEY;
    if (!key) throw new Error("no gemini");
    const r = await fetch(
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key=" + key,
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }) });
    const data = await r.json();
    const text = data.candidates?.[0]?.content?.parts?.[0]?.text || "";
    if (!text) throw new Error("empty");
    return text;
  }
  try {
    const text = await Promise.any([viaCerebras(), viaGroq(), viaMistral(), viaDeepSeek(), viaGemini()]);
    return res.status(200).json({ text });
  } catch (e) {
    return res.status(502).json({ error: "brain busy" });
  }
}
