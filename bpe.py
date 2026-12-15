"""BPE (Byte Pair Encoding) tokenizer, built from scratch.

ChatGPT/Gemini use subword tokenizers like this: frequent letter
pairs merge into one token, so any new word can still be read as
pieces instead of being unknown.
"""
import json
from collections import Counter
from pathlib import Path

from transformer import tokenize

EOW = "</w>"


class BPE:
    def __init__(self):
        self.merges = []          # list of (a, b) in learned order
        self.vocab = []           # subword tokens

    def train(self, lines, num_merges=250):
        word_freq = Counter(w for line in lines for w in tokenize(line))
        splits = {w: list(w) + [EOW] for w in word_freq}
        for _ in range(num_merges):
            pairs = Counter()
            for word, freq in word_freq.items():
                symbols = splits[word]
                for a, b in zip(symbols, symbols[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            self.merges.append(best)
            for word in splits:
                symbols, merged, i = splits[word], [], 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                        merged.append(symbols[i] + symbols[i + 1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                splits[word] = merged
        tokens = set()
        for symbols in splits.values():
            tokens.update(symbols)
        # keep every single letter so any new word can be encoded
        tokens.update("abcdefghijklmnopqrstuvwxyz0123456789")
        tokens.add(EOW)
        self.vocab = sorted(tokens)
        return self

    def encode_word(self, word):
        symbols = list(word) + [EOW]
        for a, b in self.merges:
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == (a, b):
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
            if len(symbols) == 1:
                break
        return symbols

    def encode(self, text):
        out = []
        for word in tokenize(text):
            out.extend(self.encode_word(word))
        return out

    @staticmethod
    def decode(tokens):
        return "".join(tokens).replace(EOW, " ").strip()

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"merges": self.merges, "vocab": self.vocab}, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        bpe = cls()
        bpe.merges = [tuple(m) for m in data["merges"]]
        bpe.vocab = data["vocab"]
        return bpe
