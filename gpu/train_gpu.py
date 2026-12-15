"""Arivu AI GPU training - Google Colab / Kaggle free GPU la run pannu.

Steps:
1. Colab (colab.research.google.com) illa Kaggle la pudhu notebook open pannu
2. Runtime > Change runtime type > GPU (T4) select pannu
3. Indha file + corpus file (corpus_10lakh.txt illa corpus_real_tamil_1m_clean.txt)
   + bpe.py upload pannu
4. Run: !python train_gpu.py corpus_10lakh.txt
5. arivu_gpu_model.pt download pannu

PyTorch GPU la CPU vida 20-50x vegam. 10 lakh sentences full train
T4 GPU la sila mani nerathula mudiyum.
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from bpe import BPE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "corpus_10lakh.txt"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
BLOCK, D, HEADS, LAYERS, BATCH, LR = 64, 256, 8, 6, 64, 3e-4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        h = self.ln1(x)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device) * float("-inf"), 1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class ArivuGPU(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tok = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(BLOCK, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        logits = self.head(self.lnf(self.blocks(x)))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


def main():
    lines = open(CORPUS, encoding="utf-8").read().splitlines()
    print(f"Corpus lines: {len(lines)}")
    # Tamil script na pudhu BPE, Tanglish na bpe_v5 use pannalam
    bpe = BPE()
    bpe.train(lines[:200000], num_merges=2000)
    vocab = ["<start>", "<end>", "<unk>"] + sorted(bpe.vocab)
    index = {t: i for i, t in enumerate(vocab)}
    print(f"Vocab: {len(vocab)}")
    ids = []
    for line in lines:
        ids.append(index["<start>"])
        for tok in bpe.encode(line.lower()):
            ids.append(index.get(tok, index["<unk>"]))
        ids.append(index["<end>"])
    data = torch.tensor(ids, dtype=torch.long)
    print(f"Total tokens: {len(data)}")

    model = ArivuGPU(len(vocab)).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps_per_epoch = len(data) // (BATCH * BLOCK)
    step = 0
    for epoch in range(EPOCHS):
        t0 = time.time()
        for i in range(steps_per_epoch):
            ix = torch.randint(len(data) - BLOCK - 1, (BATCH,))
            x = torch.stack([data[j:j + BLOCK] for j in ix]).to(DEVICE)
            y = torch.stack([data[j + 1:j + BLOCK + 1] for j in ix]).to(DEVICE)
            _, loss = model(x, y)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 200 == 0:
                print(f"epoch {epoch+1} step {step} loss {loss.item():.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "vocab": vocab,
                    "config": dict(block=BLOCK, d=D, heads=HEADS, layers=LAYERS)},
                   "arivu_gpu_model.pt")
        print(f"Epoch {epoch+1} mudinjiduchu, model save panniten")
    print("DONE - arivu_gpu_model.pt download pannu")


if __name__ == "__main__":
    main()
