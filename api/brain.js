// Arivu brain proxy - API key server-la maraichu irukum (Vercel env var)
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
  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: "server key set aagala" });
  try {
    const r = await fetch(
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key=" + key,
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }) });
    const data = await r.json();
    const text = data.candidates?.[0]?.content?.parts?.[0]?.text || "";
    if (!text) return res.status(502).json({ error: "brain busy" });
    return res.status(200).json({ text });
  } catch (e) {
    return res.status(502).json({ error: "brain busy" });
  }
}
