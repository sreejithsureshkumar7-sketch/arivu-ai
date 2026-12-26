// Arivu AI image generator (server route). Key stays in Vercel env only.
module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "https://sreejithsureshkumar7-sketch.github.io");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ error: "busy" });
  const prompt = String((req.body && req.body.prompt) || "").slice(0, 1000);
  if (!prompt || !process.env.GEMINI_API_KEY) return res.status(502).json({ error: "busy" });
  const models = ["gemini-2.5-flash-image", "gemini-3.5-flash-image",
                  "gemini-2.0-flash-preview-image-generation"];
  for (const model of models) {
    try {
      const r = await fetch("https://generativelanguage.googleapis.com/v1beta/models/" +
        model + ":generateContent?key=" + process.env.GEMINI_API_KEY, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ contents: [{ parts: [{ text: "Generate an image: " + prompt }] }],
          generationConfig: { responseModalities: ["IMAGE"] } })
      });
      if (!r.ok) continue;
      const d = await r.json();
      const part = d.candidates?.[0]?.content?.parts?.find(x => x.inlineData || x.inline_data);
      const data = part?.inlineData?.data || part?.inline_data?.data;
      if (data) return res.status(200).json({
        image: "data:image/png;base64," + data, source: "ai", model });
    } catch (e) {}
  }
  return res.status(502).json({ error: "busy" });
};
