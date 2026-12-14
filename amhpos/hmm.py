"""Task 2 - first-order HMM parameters estimated by (add-alpha smoothed) MLE.

    pi(t)      = (C(sentences starting with t) + a) / (C(sentences) + a|T|)
    A(t' -> t) = (C(t', t) + a) / (C(t', .) + a|T|)       C(t', .) only where t' has a successor
    B(t, w)    = (C(t, w) + a) / (C(t) + a(|V| + |U|))     U = set of <UNK> columns

With a single unknown-word token |U| = 1, which is exactly the |V| + 1 of the
specification; the optional unknown-word classes generalise it to |V| + |U|. All counts come from the training sentences only, and no
transition is ever counted across a sentence boundary because counting is done
sentence by sentence.
"""
import collections
import json
import os

import numpy as np

from .tokenizer import is_punct

UNK = "<UNK>"

# --- unknown-word classes (optional extension, chosen on validation) ---------
_PREFIXES = ["እንደ", "የሚ", "በማ", "ለማ", "የ", "በ", "ለ", "ከ", "ሲ"]
_SUFFIXES = {"ች": "PL", "ን": "ACC", "ና": "CONJ", "ም": "M", "ል": "V",
             "ሉ": "V", "ው": "DEF", "ት": "T", "ቱ": "DEF"}


UNK_SCHEMES = ("single", "groups", "fine")


def unk_class(word: str, scheme: str = "groups") -> str:
    """Map an unknown word to an <UNK...> token using surface features.

    single : one <UNK> token (the |V| + 1 of the specification)
    groups : digits / punctuation / Latin, else (prefix group x suffix group),
             using common Amharic prepositional/relative prefixes and endings
    fine   : digits / punctuation / Latin, else (prefix group x last character)
    """
    if scheme == "single":
        return UNK
    if any(ch.isdigit() or "፩" <= ch <= "፼" for ch in word):   # Arabic or Ethiopic digits
        return "<UNK-NUM>"
    if is_punct(word):
        return "<UNK-PUNC>"
    if any("a" <= ch.lower() <= "z" for ch in word):
        return "<UNK-LATIN>"
    pre = next((p for p in _PREFIXES if word.startswith(p) and len(word) > len(p)), "-")
    suf = _SUFFIXES.get(word[-1], "-") if scheme == "groups" else word[-1]
    return f"<UNK-{pre}-{suf}>"


class HMM:
    def __init__(self, alpha=0.1, k=1, unk="single"):
        assert unk in UNK_SCHEMES
        self.alpha, self.k, self.unk = alpha, k, unk

    # ------------------------------------------------------------------ helpers
    def config(self):
        return {"alpha": self.alpha, "k": self.k, "unk": self.unk}

    def unk_token(self, w):
        return unk_class(w, self.unk)

    def word_index(self, w):
        """Column of B used for word w, and whether it was mapped to <UNK>."""
        if w in self.w2i:
            return self.w2i[w], False
        u = self.unk_token(w)
        return self.w2i.get(u, self.w2i[UNK]), True

    # ------------------------------------------------------------------ training
    def fit(self, sents):
        freq = collections.Counter(w for s in sents for w, _ in s)
        self.tags = sorted({t for s in sents for _, t in s})
        self.t2i = {t: i for i, t in enumerate(self.tags)}

        # replace rare training words (freq <= k) by their <UNK> token
        def m(w):
            return w if freq[w] > self.k else self.unk_token(w)

        mapped = [[(m(w), t) for w, t in s] for s in sents]
        known = sorted({w for s in mapped for w, _ in s if not w.startswith("<UNK")})
        unks = sorted({w for s in mapped for w, _ in s if w.startswith("<UNK")} | {UNK})
        self.vocab = known + unks
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.n_known = len(known)

        T, W = len(self.tags), len(self.vocab)
        self.c_init = np.zeros(T)
        self.c_trans = np.zeros((T, T))
        self.c_emit = np.zeros((T, W))
        for s in mapped:
            ti = [self.t2i[t] for _, t in s]
            self.c_init[ti[0]] += 1
            for a, b in zip(ti[:-1], ti[1:]):     # within the sentence only
                self.c_trans[a, b] += 1
            for (w, _), t in zip(s, ti):
                self.c_emit[t, self.w2i[w]] += 1
        self.n_sents = len(mapped)
        self.smooth()
        return self

    def smooth(self):
        a, T, W = self.alpha, len(self.tags), len(self.vocab)
        self.pi = (self.c_init + a) / (self.n_sents + a * T)
        self.A = (self.c_trans + a) / (self.c_trans.sum(1, keepdims=True) + a * T)
        self.B = (self.c_emit + a) / (self.c_emit.sum(1, keepdims=True) + a * W)
        with np.errstate(divide="ignore"):
            self.log_pi, self.log_A, self.log_B = np.log(self.pi), np.log(self.A), np.log(self.B)
        return self

    # ------------------------------------------------------------------ I/O
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "hmm.npz"), pi=self.pi, A=self.A, B=self.B,
                            c_init=self.c_init, c_trans=self.c_trans, c_emit=self.c_emit)
        with open(os.path.join(d, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump({"config": self.config(), "tags": self.tags, "vocab": self.vocab,
                       "n_known": self.n_known, "n_sents": self.n_sents}, f, ensure_ascii=False)

    @classmethod
    def load(cls, d):
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
            meta = json.load(f)
        h = cls(**meta["config"])
        h.tags, h.vocab, h.n_known, h.n_sents = meta["tags"], meta["vocab"], meta["n_known"], meta["n_sents"]
        h.t2i = {t: i for i, t in enumerate(h.tags)}
        h.w2i = {w: i for i, w in enumerate(h.vocab)}
        z = np.load(os.path.join(d, "hmm.npz"))
        h.pi, h.A, h.B = z["pi"], z["A"], z["B"]
        h.c_init, h.c_trans, h.c_emit = z["c_init"], z["c_trans"], z["c_emit"]
        h.log_pi, h.log_A, h.log_B = np.log(h.pi), np.log(h.A), np.log(h.B)
        return h
