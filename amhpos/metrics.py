"""Evaluation helpers (Task 5) and the most-frequent-tag baseline.

scikit-learn is used for the metric arithmetic only, as the specification allows.
"""
import collections

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .viterbi import tag


class MostFrequentTag:
    """Known word -> its most frequent training tag; unknown -> most frequent tag overall."""

    def fit(self, sents):
        c = collections.defaultdict(collections.Counter)
        for s in sents:
            for w, t in s:
                c[w][t] += 1
        self.lex = {w: ct.most_common(1)[0][0] for w, ct in c.items()}
        self.default = collections.Counter(t for s in sents for _, t in s).most_common(1)[0][0]
        return self

    def predict(self, words):
        return [self.lex.get(w, self.default) for w in words]


class MostFrequentTagUnkClasses:
    """Ablation: the HMM's own emission counts without transitions. Every word is
    mapped exactly as in the HMM (rare/unseen words -> their <UNK> class) and gets
    argmax_t C(t, w). Difference to the HMM = what the transition model adds."""

    def __init__(self, hmm):
        self.h = hmm
        self.best = hmm.c_emit.argmax(axis=0)

    def predict(self, words):
        return [self.h.tags[self.best[self.h.word_index(w)[0]]] for w in words]


def predict_hmm(hmm, sents):
    """Returns flat lists gold, pred, unk_flags, words and per-sentence predictions."""
    gold, pred, unk, words, per_sent = [], [], [], [], []
    for s in sents:
        ws = [w for w, _ in s]
        p, u, _ = tag(hmm, ws)
        per_sent.append(p)
        gold += [t for _, t in s]
        pred += p
        unk += u
        words += ws
    return gold, pred, unk, words, per_sent


def predict_baseline(base, sents):
    gold, pred = [], []
    for s in sents:
        gold += [t for _, t in s]
        pred += base.predict([w for w, _ in s])
    return gold, pred


def accuracy(gold, pred):
    return float(np.mean([g == p for g, p in zip(gold, pred)])) if gold else float("nan")


def report(gold, pred, labels=None):
    """Per-tag P/R/F1 + macro and weighted F1 over the tags present in gold."""
    labels = labels or sorted(set(gold))
    p, r, f, sup = precision_recall_fscore_support(gold, pred, labels=labels, average=None,
                                                  zero_division=0)
    per_tag = [{"tag": l, "precision": p[i], "recall": r[i], "f1": f[i], "support": int(sup[i])}
               for i, l in enumerate(labels)]
    return {
        "accuracy": accuracy(gold, pred),
        "macro_f1": float(np.mean(f)),
        "weighted_f1": float(np.average(f, weights=sup)) if sup.sum() else float("nan"),
        "per_tag": per_tag,
    }


def confusion(gold, pred, labels):
    cm = confusion_matrix(gold, pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(1, keepdims=True))
    pairs = [(labels[i], labels[j], int(cm[i, j]))
             for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
    pairs.sort(key=lambda x: -x[2])
    return cm, norm, pairs
