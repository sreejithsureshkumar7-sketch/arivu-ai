"""Chat with Arivu AI v16 (Transformer + BPE). Run: python3 chat_v16.py"""
from pathlib import Path

from bpe import BPE
from train_v5 import generate
from transformer import Transformer

HERE = Path(__file__).parent


def main():
    net, vocab, index = Transformer.load(HERE / "arivu_model_v16.npz")
    bpe = BPE.load(HERE / "bpe_v5.json")
    print("Arivu AI v16 - scratch Transformer + BPE tokenizer.")
    print("Sentence start type pannu. 'bye' na veliya.\n")
    while True:
        try:
            text = input("Nee  : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() == "bye":
            print("Arivu: bye sreejith apram pakalam")
            break
        print(f"Arivu: {generate(net, bpe, vocab, index, text)}\n")


if __name__ == "__main__":
    main()
