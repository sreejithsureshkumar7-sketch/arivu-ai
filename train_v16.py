"""Arivu AI v16 - training from the 10 lakh corpus.

Full 10 lakh (1,000,000 sentences, corpus_10lakh.txt) on CPU would take
very long, so this trains on a large random sample (80,000 lines) plus
chat/fact lines repeated, continuing from v11. The full corpus file
stays ready for longer/GPU training.
Run: python3 train_v16.py -> arivu_model_v16.npz
"""
import random
from pathlib import Path

from bpe import BPE
from generate_corpus_v10 import MORE2_DEFINITIONS, QA_PAIRS
from generate_corpus_v11 import CHAT
from generate_subjects import lines as subject_lines
from generate_v16 import lines as v16_lines
from train_v5 import evaluate, generate, stream_of
from train_v8 import all_fact_lines
from transformer import Transformer

HERE = Path(__file__).parent
SAMPLE = 15000
PROMPTS = ["kelvi hi badhil", "kelvi eppadi iruka badhil",
           "kelvi enna panra badhil", "kelvi nee yaaru badhil",
           "kelvi html na enna badhil", "kelvi attendance evlo badhil",
           "kelvi motivation venum badhil", "kelvi joke sollu badhil",
           "kelvi mayil na enna badhil", "kelvi photosynthesis na enna badhil",
           "kelvi nurse na enna badhil", "kelvi cement na enna badhil",
           "kelvi percentage na enna badhil", "kelvi biryani na enna badhil"]


def main():
    net, vocab, index = Transformer.load(HERE / "arivu_model_v15.npz")
    bpe = BPE.load(HERE / "bpe_v5.json")
    corpus = (HERE / "corpus_10lakh.txt").read_text().splitlines()
    print(f"10 lakh corpus lines: {len(corpus)}")
    rng = random.Random(7)
    sample = rng.sample(corpus, SAMPLE)
    chat = [f"kelvi {q} badhil {a}" for qs, ans in CHAT for q in qs for a in ans]
    facts = all_fact_lines()
    facts += [f"kelvi {q} badhil {a}" for q, a in QA_PAIRS]
    facts += [f"kelvi {w} na enna badhil {m}" for w, m in MORE2_DEFINITIONS.items()]
    print(f"Training sample: {len(sample)} + chat x20 + facts x10")

    held = rng.sample(corpus, 2000)
    held_stream = stream_of(held, bpe, index)
    loss, acc = evaluate(net, held_stream)
    print(f"Before v16 held-out (10 lakh data): loss {loss:.4f}, accuracy {acc * 100:.1f}%")

    subjects = subject_lines()
    print(f'Subject lines: {len(subjects)} x30')
    extra = v16_lines()
    print(f'v16 extra lines: {len(extra)} x80')
    mix = sample + chat * 30 + facts * 25 + subjects * 60 + extra * 80
    random.Random(31).shuffle(mix)
    stream = stream_of(mix, bpe, index)
    print(f"Mix lines: {len(mix)}, tokens {len(stream)}", flush=True)
    for step, loss, acc in net.train(stream, steps=500, batch=32, lr=6e-4, seed=37):
        print(f"step {step:4d}   train loss {loss:.4f}   next-token accuracy {acc * 100:.1f}%", flush=True)

    loss, acc = evaluate(net, held_stream)
    print(f"\nAfter v16 held-out (10 lakh data): loss {loss:.4f}, accuracy {acc * 100:.1f}%")
    net.save(HERE / "arivu_model_v16.npz", vocab)
    print("Model saved -> arivu_model_v16.npz (uses bpe_v5.json)")
    for i, prompt in enumerate(PROMPTS):
        print(f"Prompt: {prompt!r}")
        print(f"  Arivu: {generate(net, bpe, vocab, index, prompt, temperature=0.15, seed=1200 + i)}")


if __name__ == "__main__":
    main()
