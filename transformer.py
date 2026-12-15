"""Arivu AI - a decoder-only Transformer built from scratch.

Same architecture family as GPT (ChatGPT) and Gemini, tiny scale:
  token embeddings + position embeddings
  -> Transformer blocks (multi-head causal self-attention + MLP,
     layer norm, residual connections)
  -> next-word probabilities

Forward pass, backpropagation and Adam are all hand-written.
NumPy is used only for matrix maths. No PyTorch / TensorFlow,
no pretrained weights, no API.
"""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
START, END, UNK = "<start>", "<end>", "<unk>"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_corpus():
    lines = [tokenize(l) for l in (HERE / "corpus.txt").read_text().splitlines() if l.strip()]
    vocab = [START, END, UNK] + sorted({w for line in lines for w in line})
    index = {w: i for i, w in enumerate(vocab)}
    stream = []
    for line in lines:
        stream += [index[START]] + [index[w] for w in line] + [index[END]]
    return vocab, index, np.array(stream), len(lines)


# ---------- building blocks with hand-written backward passes ----------

def linear(x, W, b):
    return x @ W + b


def linear_backward(dy, x, W):
    xf, dyf = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    return xf.T @ dyf, dyf.sum(axis=0), dy @ W.T


def layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    return gamma * xhat + beta, (x, mu, var, xhat, gamma, eps)


def layernorm_backward(dy, cache):
    x, mu, var, xhat, gamma, eps = cache
    n = x.shape[-1]
    dgamma = (dy * xhat).reshape(-1, n).sum(axis=0)
    dbeta = dy.reshape(-1, n).sum(axis=0)
    dxhat = dy * gamma
    std = np.sqrt(var + eps)
    dvar = (dxhat * (x - mu) * -0.5 * (var + eps) ** -1.5).sum(axis=-1, keepdims=True)
    dmu = (-dxhat / std).sum(axis=-1, keepdims=True)
    dx = dxhat / std + dvar * 2 * (x - mu) / n + dmu / n
    return dx, dgamma, dbeta


def softmax(x, axis=-1):
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


class Transformer:
    def __init__(self, vocab_size, d=48, heads=4, layers=2, block=16, ffn=96, seed=7):
        assert d % heads == 0
        self.vocab_size, self.d, self.heads = vocab_size, d, heads
        self.layers, self.block, self.ffn = layers, block, ffn
        self.head_dim = d // heads
        rng = np.random.default_rng(seed)
        s = lambda *shape: rng.normal(0, 0.02, shape)
        p = {"tok_emb": s(vocab_size, d), "pos_emb": s(block, d)}
        for i in range(layers):
            p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"] = np.ones(d), np.zeros(d)
            for name in ["wq", "wk", "wv", "wo"]:
                p[f"l{i}_{name}"] = s(d, d)
                p[f"l{i}_{name}_b"] = np.zeros(d)
            p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"] = np.ones(d), np.zeros(d)
            p[f"l{i}_w1"], p[f"l{i}_b1"] = s(d, ffn), np.zeros(ffn)
            p[f"l{i}_w2"], p[f"l{i}_b2"] = s(ffn, d), np.zeros(d)
        p["lnf_g"], p["lnf_b"] = np.ones(d), np.zeros(d)
        p["lm_head"], p["lm_b"] = s(d, vocab_size), np.zeros(vocab_size)
        self.p = p
        self.grads = {k: np.zeros_like(v) for k, v in p.items()}

    def param_count(self):
        return sum(v.size for v in self.p.values())

    def forward(self, idx):
        """idx: (B, T) -> logits (B, T, vocab). Caches for backward."""
        B, T = idx.shape
        p, c = self.p, {"idx": idx, "layers": []}
        x = p["tok_emb"][idx] + p["pos_emb"][:T]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        for i in range(self.layers):
            lc = {}
            # --- multi-head causal self-attention (pre-norm) ---
            h, lc["ln1"] = layernorm(x, p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"])
            lc["h"] = h
            def split(t):
                return t.reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            q = split(linear(h, p[f"l{i}_wq"], p[f"l{i}_wq_b"]))
            k = split(linear(h, p[f"l{i}_wk"], p[f"l{i}_wk_b"]))
            v = split(linear(h, p[f"l{i}_wv"], p[f"l{i}_wv_b"]))
            scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.head_dim)
            scores = np.where(mask, -1e9, scores)
            attn = softmax(scores)
            heads_out = attn @ v
            concat = heads_out.transpose(0, 2, 1, 3).reshape(B, T, self.d)
            lc.update(q=q, k=k, v=v, attn=attn, concat=concat)
            x = x + linear(concat, p[f"l{i}_wo"], p[f"l{i}_wo_b"])
            # --- MLP (pre-norm) ---
            h2, lc["ln2"] = layernorm(x, p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"])
            hidden_pre = linear(h2, p[f"l{i}_w1"], p[f"l{i}_b1"])
            hidden = np.maximum(0, hidden_pre)
            lc.update(h2=h2, hidden_pre=hidden_pre, hidden=hidden)
            x = x + linear(hidden, p[f"l{i}_w2"], p[f"l{i}_b2"])
            c["layers"].append(lc)
        xf, c["lnf"] = layernorm(x, p["lnf_g"], p["lnf_b"])
        c["xf"] = xf
        logits = linear(xf, p["lm_head"], p["lm_b"])
        self.cache = c
        return logits

    def loss_and_grads(self, idx, targets):
        B, T = idx.shape
        logits = self.forward(idx)
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(B)[:, None], np.arange(T), targets] + 1e-12).mean()
        acc = (logits.argmax(axis=-1) == targets).mean()

        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(T), targets] -= 1
        dlogits /= B * T
        c = self.cache
        g["lm_head"], g["lm_b"], dxf = linear_backward(dlogits, c["xf"], self.p["lm_head"])
        dx, g["lnf_g"], g["lnf_b"] = layernorm_backward(dxf, c["lnf"])

        for i in reversed(range(self.layers)):
            lc, p = c["layers"][i], self.p
            # MLP branch: x_out = x_in + MLP(LN2(x_in))
            g[f"l{i}_w2"], g[f"l{i}_b2"], dhidden = linear_backward(dx, lc["hidden"], p[f"l{i}_w2"])
            dhidden_pre = dhidden * (lc["hidden_pre"] > 0)
            g[f"l{i}_w1"], g[f"l{i}_b1"], dh2 = linear_backward(dhidden_pre, lc["h2"], p[f"l{i}_w1"])
            dx_ln2, g[f"l{i}_ln2_g"], g[f"l{i}_ln2_b"] = layernorm_backward(dh2, lc["ln2"])
            dx = dx + dx_ln2
            # Attention branch: x_out = x_in + Attn(LN1(x_in))
            g[f"l{i}_wo"], g[f"l{i}_wo_b"], dconcat = linear_backward(dx, lc["concat"], p[f"l{i}_wo"])
            dheads = dconcat.reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            q, k, v, attn = lc["q"], lc["k"], lc["v"], lc["attn"]
            dattn = dheads @ v.transpose(0, 1, 3, 2)
            dv = attn.transpose(0, 1, 3, 2) @ dheads
            dscores = attn * (dattn - (dattn * attn).sum(axis=-1, keepdims=True))
            dscores /= np.sqrt(self.head_dim)
            dq = dscores @ k
            dk = dscores.transpose(0, 1, 3, 2) @ q
            def merge(t):
                return t.transpose(0, 2, 1, 3).reshape(B, T, self.d)
            dh = np.zeros_like(lc["h"])
            for name, dt in [("wq", dq), ("wk", dk), ("wv", dv)]:
                g[f"l{i}_{name}"], g[f"l{i}_{name}_b"], dh_part = linear_backward(
                    merge(dt), lc["h"], p[f"l{i}_{name}"])
                dh += dh_part
            dx_ln1, g[f"l{i}_ln1_g"], g[f"l{i}_ln1_b"] = layernorm_backward(dh, lc["ln1"])
            dx = dx + dx_ln1

        np.add.at(g["tok_emb"], c["idx"], dx)
        g["pos_emb"][:T] += dx.sum(axis=0)
        self.grads = g
        return float(loss), float(acc)

    def train(self, stream, steps=2500, batch=32, lr=3e-3, seed=1):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(v) for k, v in self.p.items()}
        history = []
        for step in range(1, steps + 1):
            starts = rng.integers(0, len(stream) - self.block - 1, batch)
            idx = np.array([stream[s:s + self.block] for s in starts])
            targets = np.array([stream[s + 1:s + self.block + 1] for s in starts])
            loss, acc = self.loss_and_grads(idx, targets)
            if step == 1 or step % 250 == 0 or step == steps:
                history.append((step, loss, acc))
            step_lr = lr * (0.5 * (1 + np.cos(np.pi * step / steps))) + lr * 0.05
            for name in self.p:  # Adam, from scratch
                grad = self.grads[name]
                m[name] = 0.9 * m[name] + 0.1 * grad
                v[name] = 0.999 * v[name] + 0.001 * grad ** 2
                m_hat = m[name] / (1 - 0.9 ** step)
                v_hat = v[name] / (1 - 0.999 ** step)
                self.p[name] -= step_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return history

    def generate(self, prompt, vocab, index, max_words=20, temperature=0.7, seed=None):
        rng = np.random.default_rng(seed)
        words = tokenize(prompt)
        seq = [index[START]] + [index.get(w, index[UNK]) for w in words]
        out = list(words)
        for _ in range(max_words):
            ctx = np.array([seq[-self.block:]])
            probs = softmax(self.forward(ctx)[0, -1]).copy()
            probs[index[START]] = 0
            probs[index[UNK]] = 0
            probs = probs ** (1 / temperature)
            probs /= probs.sum()
            top = np.argsort(probs)[-8:]
            pick = rng.choice(top, p=probs[top] / probs[top].sum())
            if vocab[pick] == END:
                break
            out.append(vocab[pick])
            seq.append(int(pick))
        return " ".join(out)

    def save(self, path, vocab):
        np.savez(path, vocab=np.array(vocab),
                 config=np.array([self.d, self.heads, self.layers, self.block, self.ffn]),
                 **self.p)

    @classmethod
    def load(cls, path):
        s = np.load(path, allow_pickle=False)
        vocab = list(s["vocab"])
        d, heads, layers, block, ffn = [int(x) for x in s["config"]]
        net = cls(len(vocab), d=d, heads=heads, layers=layers, block=block, ffn=ffn)
        for name in net.p:
            net.p[name] = s[name]
        return net, vocab, {w: i for i, w in enumerate(vocab)}
