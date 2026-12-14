"""Optional extensions (beyond the required first-order model), selected on the
VALIDATION set only:

  E1  affix-based unknown-word model (TnT-style suffix analysis, Brants 2000,
      extended to Amharic prefixes): for an unknown word w
          P(w | t)  is proportional to  P(t | suffix(w)) / P(t)  *  P(t | prefix(w)) / P(t)
      (the two affix distributions are combined naive-Bayes style). Each is estimated
      from infrequent training words by successive abstraction:
          P(t | s_i) = (P^(t | s_i) + theta * P(t | s_{i-1})) / (1 + theta)
      over suffixes s_1..s_m (keyed by the prefix group) and, separately, over the
      first 1..pm characters; theta = std. dev. of the tag unigram probabilities.
  E2  separate add-alpha constants for transitions (alpha_A) and emissions (alpha_B).
  E3  second-order (trigram) HMM, P(t3 | t1, t2) by deleted interpolation of
      unigram / bigram / trigram MLEs (Brants 2000), decoded with a pair-state
      Viterbi in log space, O(n |T|^3).

The required deliverables use the first-order model in hmm.py / viterbi.py; this
module is reported separately.

Usage:  python -m amhpos.extensions          (writes outputs/extensions/)
"""
import collections
import itertools
import json
import os

import numpy as np
import pandas as pd

from .hmm import _PREFIXES, HMM
from .metrics import (MostFrequentTag, accuracy, predict_baseline, report)
from .preprocess import PROC, ROOT, read_tsv
from .tokenizer import is_punct

OUT = os.path.join(ROOT, "outputs", "extensions")


def affix_prefix(w):
    if any(ch.isdigit() or "፩" <= ch <= "፼" for ch in w):
        return "#NUM"
    if is_punct(w):
        return "#PUNC"
    if any("a" <= ch.lower() <= "z" for ch in w):
        return "#LATIN"
    return next((p for p in _PREFIXES if w.startswith(p) and len(w) > len(p)), "-")


class AffixModel:
    """P(t | prefix group, suffix) by successive abstraction (TnT suffix analysis)."""

    def __init__(self, max_suffix=3, rare=10, prefix_chars=2):
        self.m, self.rare, self.pm = max_suffix, rare, prefix_chars

    def fit(self, sents, tags, t2i):
        freq = collections.Counter(w for s in sents for w, _ in s)
        T = len(tags)
        uni = np.zeros(T)
        self.counts = collections.defaultdict(lambda: np.zeros(T))
        self.pcounts = collections.defaultdict(lambda: np.zeros(T))
        for s in sents:
            for w, t in s:
                uni[t2i[t]] += 1
                if freq[w] <= self.rare:
                    pre = affix_prefix(w)
                    self.counts[(pre,)][t2i[t]] += 1
                    for i in range(1, min(self.m, len(w)) + 1):
                        self.counts[(pre, w[-i:])][t2i[t]] += 1
                    for i in range(1, min(self.pm, len(w)) + 1):
                        self.pcounts[w[:i]][t2i[t]] += 1
        self.p_t = uni / uni.sum()
        self.theta = float(np.std(self.p_t, ddof=1))
        self.cache = {}
        return self

    def _abstract(self, table, keys):
        p = self.p_t
        for key in keys:
            c = table.get(key)
            if c is None or c.sum() == 0:
                break                      # longer affixes are unseen as well
            p = (c / c.sum() + self.theta * p) / (1 + self.theta)
        return np.log(p) - np.log(self.p_t)

    def log_ratio(self, w):
        """log [P(t | suffix) / P(t)] + log [P(t | prefix chars) / P(t)], a vector over tags."""
        if w in self.cache:
            return self.cache[w]
        pre = affix_prefix(w)
        r = self._abstract(self.counts, [(pre,)] + [(pre, w[-i:]) for i in
                                                    range(1, min(self.m, len(w)) + 1)])
        if self.pm:
            r = r + self._abstract(self.pcounts, [w[:i] for i in range(1, min(self.pm, len(w)) + 1)])
        self.cache[w] = r
        return r


class FirstOrderPlus:
    """First-order HMM with separate alpha_A / alpha_B and the affix unknown-word model."""

    def __init__(self, alpha_A=0.01, alpha_B=0.001, vocab_min=1, max_suffix=3, rare=10,
                 prefix_chars=2):
        self.alpha_A, self.alpha_B, self.vocab_min = alpha_A, alpha_B, vocab_min
        self.affix = AffixModel(max_suffix, rare, prefix_chars)

    def fit(self, sents):
        self.tags = sorted({t for s in sents for _, t in s})
        self.t2i = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)
        freq = collections.Counter(w for s in sents for w, _ in s)
        self.vocab = sorted(w for w, c in freq.items() if c >= self.vocab_min)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        ci, ct, ce = np.zeros(T), np.zeros((T, T)), np.zeros((T, len(self.vocab)))
        for s in sents:
            ti = [self.t2i[t] for _, t in s]
            ci[ti[0]] += 1
            for a, b in zip(ti[:-1], ti[1:]):
                ct[a, b] += 1
            for (w, _), t in zip(s, ti):
                if w in self.w2i:
                    ce[t, self.w2i[w]] += 1
        aA, aB = self.alpha_A, self.alpha_B
        self.log_pi = np.log((ci + aA) / (ci.sum() + aA * T))
        self.log_A = np.log((ct + aA) / (ct.sum(1, keepdims=True) + aA * T))
        self.log_B = np.log((ce + aB) / (ce.sum(1, keepdims=True) + aB * (len(self.vocab) + 1)))
        self.affix.fit(sents, self.tags, self.t2i)
        return self

    def emissions(self, words):
        cols, unk = [], []
        for w in words:
            j = self.w2i.get(w)
            unk.append(j is None)
            cols.append(self.log_B[:, j] if j is not None else self.affix.log_ratio(w))
        return np.stack(cols), unk

    def tag(self, words):
        from .viterbi import viterbi
        E, unk = self.emissions(words)
        path, _, _, _ = viterbi(self.log_pi, self.log_A, E)
        return [self.tags[p] for p in path], unk


class SecondOrderPlus(FirstOrderPlus):
    """Trigram HMM (deleted interpolation) + affix unknown-word model."""

    def fit(self, sents):
        super().fit(sents)
        T = len(self.tags)
        S = T                                   # index of the sentence-start symbol
        uni = np.zeros(T)
        bi = np.zeros((T + 1, T))
        tri = np.zeros((T + 1, T + 1, T))
        for s in sents:
            ti = [S, S] + [self.t2i[t] for _, t in s]
            for a, b, c in zip(ti, ti[1:], ti[2:]):
                uni[c] += 1
                bi[b, c] += 1
                tri[a, b, c] += 1
        N = uni.sum()
        uni_ctx = np.append(uni, len(sents))        # counts of t2 as a context (incl. start)
        bi_ctx = tri.sum(2)                          # f(t1, t2)
        lam = np.zeros(3)
        for a, b, c in zip(*np.nonzero(tri)):        # deleted interpolation (Brants 2000)
            f = tri[a, b, c]
            cand = [(uni[c] - 1) / (N - 1) if N > 1 else 0,
                    (bi[b, c] - 1) / (uni_ctx[b] - 1) if uni_ctx[b] > 1 else 0,
                    (f - 1) / (bi_ctx[a, b] - 1) if bi_ctx[a, b] > 1 else 0]
            lam[int(np.argmax(cand))] += f
        self.lam = lam / lam.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            p1 = uni / N
            p2 = np.nan_to_num(bi / bi.sum(1, keepdims=True))
            p3 = np.nan_to_num(tri / tri.sum(2, keepdims=True))
        P = self.lam[0] * p1[None, None, :] + self.lam[1] * p2[None, :, :] + self.lam[2] * p3
        self.log_P3 = np.log(P + 1e-12)              # (T+1, T+1, T)
        return self

    def tag(self, words):
        E, unk = self.emissions(words)
        T, S, n = len(self.tags), len(self.tags), len(words)
        NEG = -np.inf
        # delta[t1, t2]: best log prob of a path ending in tags (t1, t2); t1 may be S
        delta = np.full((T + 1, T), NEG)
        delta[S] = self.log_P3[S, S] + E[0]
        bps = []
        for i in range(1, n):
            # scores[t1, t2, t3] = delta[t1, t2] + log P(t3 | t1, t2)
            scores = delta[:, :, None] + self.log_P3[:, :T, :]
            bp = scores.argmax(0)                    # best t1 for each (t2, t3)
            new = np.full((T + 1, T), NEG)
            new[:T] = np.take_along_axis(scores, bp[None], 0)[0] + E[i][None, :]
            bps.append(bp)
            delta = new
        t1, t2 = np.unravel_index(np.argmax(delta), delta.shape)
        path = [int(t2)] if n == 1 else [int(t1), int(t2)]
        for i in range(n - 1, 1, -1):
            prev = int(bps[i - 1][path[0], path[1]])
            path.insert(0, prev)
        return [self.tags[p] for p in path], unk


def load_best_extension():
    """Re-fit (deterministic, ~2 s) the extension chosen on validation."""
    with open(os.path.join(OUT, "best_extension.json")) as f:
        b = json.load(f)
    cls = SecondOrderPlus if b["model"].startswith("E3") else FirstOrderPlus
    model = cls(b["alpha_A"] if b["alpha_A"] is not None else 0.01, b["alpha_B"],
                int(b["vocab_min"]), int(b["max_suffix"]), int(b["rare"]), int(b["prefix_chars"]))
    model.name = b["model"]
    return model.fit(read_tsv(os.path.join(PROC, "train.tsv")))


def evaluate(model, sents):
    gold, pred, unk = [], [], []
    for s in sents:
        p, u = model.tag([w for w, _ in s])
        gold += [t for _, t in s]
        pred += p
        unk += u
    rep = report(gold, pred)
    kn = [i for i, x in enumerate(unk) if not x]
    uk = [i for i, x in enumerate(unk) if x]
    return {"accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"],
            "weighted_f1": rep["weighted_f1"],
            "known_acc": accuracy([gold[i] for i in kn], [pred[i] for i in kn]),
            "unknown_acc": accuracy([gold[i] for i in uk], [pred[i] for i in uk]),
            "unknown_rate": len(uk) / len(unk)}, (gold, pred)


def main(final_test=False):
    os.makedirs(OUT, exist_ok=True)
    train = read_tsv(os.path.join(PROC, "train.tsv"))
    val = read_tsv(os.path.join(PROC, "val.tsv"))
    rows = []

    def run(name, model, **cfg):
        r, _ = evaluate(model.fit(train), val)
        rows.append({"model": name, **cfg, **{f"val_{k}": round(v, 4) for k, v in r.items()}})
        print(rows[-1], flush=True)

    # E1: affix unknown-word model (first order, spec's single alpha)
    for m, pm, rare, vmin in itertools.product([2, 3, 4], [0, 1, 2, 3], [1, 5, 10], [1, 2]):
        run("E1 first-order + affix UNK", FirstOrderPlus(0.001, 0.001, vmin, m, rare, pm),
            alpha_A=0.001, alpha_B=0.001, vocab_min=vmin, max_suffix=m, prefix_chars=pm,
            rare=rare)
    g = pd.DataFrame(rows)
    b1 = g.sort_values("val_accuracy", ascending=False).iloc[0]
    m, pm, rare, vmin = int(b1.max_suffix), int(b1.prefix_chars), int(b1.rare), int(b1.vocab_min)

    # E2: separate alpha_A / alpha_B with the best E1 affix setting
    for aA, aB in itertools.product([1, 0.1, 0.01, 0.001], [0.01, 0.001, 0.0001]):
        run("E2 first-order + affix UNK + alpha_A/alpha_B", FirstOrderPlus(aA, aB, vmin, m, rare, pm),
            alpha_A=aA, alpha_B=aB, vocab_min=vmin, max_suffix=m, prefix_chars=pm, rare=rare)
    g = pd.DataFrame(rows)
    b2 = g[g.model.str.startswith("E2")].sort_values("val_accuracy", ascending=False).iloc[0]

    # E3: second-order HMM with the same emission settings
    for aB in [0.01, 0.001, 0.0001]:
        run("E3 second-order + affix UNK", SecondOrderPlus(b2.alpha_A, aB, vmin, m, rare, pm),
            alpha_A=None, alpha_B=aB, vocab_min=vmin, max_suffix=m, prefix_chars=pm, rare=rare)

    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(OUT, "validation_extensions.csv"), index=False)
    best = g.sort_values("val_accuracy", ascending=False).iloc[0]
    with open(os.path.join(OUT, "best_extension.json"), "w") as f:
        json.dump({k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                   for k, v in best.items()}, f, indent=2)
    print("best on validation:", dict(best))

    # reference rows on validation: the submitted first-order model and the baseline
    h = HMM.load(os.path.join(ROOT, "models"))
    from .metrics import predict_hmm
    gold, pred, _, _, _ = predict_hmm(h, val)
    bgold, bpred = predict_baseline(MostFrequentTag().fit(train), val)
    ref = pd.DataFrame([
        {"model": "Most-frequent-tag baseline", "val_accuracy": accuracy(bgold, bpred),
         "val_macro_f1": report(bgold, bpred)["macro_f1"]},
        {"model": "Submitted first-order HMM (Task 2 selection)", "val_accuracy": accuracy(gold, pred),
         "val_macro_f1": report(gold, pred)["macro_f1"]}])
    summary = pd.concat([ref, g.sort_values("val_accuracy", ascending=False)
                         .groupby("model", sort=False).head(1)], ignore_index=True)
    summary.round(4).to_csv(os.path.join(OUT, "validation_summary.csv"), index=False)
    print(summary.round(4).to_string(index=False))

    if final_test:
        test = read_tsv(os.path.join(PROC, "test.tsv"))
        cls = SecondOrderPlus if best.model.startswith("E3") else FirstOrderPlus
        aA = best.alpha_A if not pd.isna(best.alpha_A) else b2.alpha_A
        model = cls(aA, best.alpha_B, int(best.vocab_min), int(best.max_suffix), int(best.rare),
                    int(best.prefix_chars))
        r, _ = evaluate(model.fit(train), test)
        with open(os.path.join(OUT, "test_best_extension.json"), "w") as f:
            json.dump({"model": best.model, **{k: round(v, 4) for k, v in r.items()},
                       "note": "single test run of the extension chosen on validation; "
                               "run after the primary first-order test evaluation"}, f, indent=2)
        print("TEST (extension):", r)


if __name__ == "__main__":
    import sys
    main(final_test="--test" in sys.argv)
