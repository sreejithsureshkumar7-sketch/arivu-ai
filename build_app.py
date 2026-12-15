"""Build a single-file Arivu AI app (mobile + computer browser).

Embeds the trained scratch Transformer weights + BPE tokenizer into one
HTML file. Inference runs fully in the browser JavaScript - no server,
no internet, no API. Open the file in Chrome on phone or computer.
Run: python3 build_app.py [model.npz] -> arivu-app.html
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "arivu_model_v8.npz"

s = np.load(model_path, allow_pickle=False)
vocab = [str(x) for x in s["vocab"]]
d, heads, layers, block, ffn = [int(x) for x in s["config"]]
bpe = json.loads((HERE / "bpe_v5.json").read_text())

names = ["tok_emb", "pos_emb"]
for i in range(layers):
    names += [f"l{i}_ln1_g", f"l{i}_ln1_b", f"l{i}_wq", f"l{i}_wq_b",
              f"l{i}_wk", f"l{i}_wk_b", f"l{i}_wv", f"l{i}_wv_b",
              f"l{i}_wo", f"l{i}_wo_b", f"l{i}_ln2_g", f"l{i}_ln2_b",
              f"l{i}_w1", f"l{i}_b1", f"l{i}_w2", f"l{i}_b2"]
names += ["lnf_g", "lnf_b", "lm_head", "lm_b"]

weights, shapes = {}, {}
for name in names:
    arr = np.asarray(s[name], dtype="<f4")
    weights[name] = base64.b64encode(arr.tobytes()).decode()
    shapes[name] = list(arr.shape)

data = {"vocab": vocab, "merges": bpe["merges"],
        "config": {"d": d, "heads": heads, "layers": layers,
                   "block": block, "ffn": ffn},
        "shapes": shapes, "weights": weights}

html = (HERE / "app_template.html").read_text()
html = html.replace("/*__ARIVU_DATA__*/null", json.dumps(data))
out = HERE / "arivu-app.html"
out.write_text(html)
print(f"Built {out} ({out.stat().st_size / 1e6:.2f} MB) from {model_path.name}")
print(f"Config: d={d} heads={heads} layers={layers} block={block} ffn={ffn} vocab={len(vocab)}")
