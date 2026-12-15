# Arivu AI

**Arivu AI** is a from-scratch Tanglish (Tamil + English) AI assistant built by
[Sreejith Sureshkumar](https://github.com/sreejithsureshkumar7-sketch) — no
pretrained model, no API brain. Hand-written Transformer + BPE tokenizer in
Python/NumPy, trained on Tanglish data, with a ChatGPT-style web app and an
Android APK wrapper.

## Features
- Tanglish chat (offline, model runs in the browser/app)
- Live tools (internet): weather report, daily updates, information search
- Maths solver, PDF/notes/PPT/Excel/Word document maker, website creator
- Voice input + voice reply (Chrome)
- All-subject knowledge: animals, birds, plants, science, maths, food,
  construction, engineering, arts, nursing, doctors

## Try it
Open `arivu-app.html` in Chrome (phone or computer). Chat works offline;
live weather/search/document tools need internet.

## Train it
- CPU: `python3 train_v15.py` (needs the corpus files, see generators)
- GPU (Kaggle/Colab free T4): see `gpu/` — `train_gpu.py` is the PyTorch version
- Data: `generate_10lakh.py` (1M synthetic Tanglish sentences),
  `download_real_data.py` (1M real Tamil Wikipedia sentences, CC BY-SA),
  `generate_subjects.py` (all-subject Q&A)

## Android
`android/` contains the WebView wrapper source. The APK bundles
`arivu-app.html` as its asset.

## Honest note
Arivu is a learning project, not ChatGPT/Gemini level — it is a small model
trained at student scale. The point is understanding how AI actually works,
end to end.

MIT License. Built with Muse.

---
## Version history
