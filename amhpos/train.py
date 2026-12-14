"""Task 2 - choose alpha, k (and optional extensions) on VALIDATION data, train the
final HMM on the training set, save it to models/ and export pi, A, B.

Usage:  python -m amhpos.train
"""
import csv
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .hmm import HMM
from .metrics import accuracy, predict_hmm, report
from .preprocess import PROC, ROOT, read_tsv

OUT = os.path.join(ROOT, "outputs", "task2")
MODEL_DIR = os.path.join(ROOT, "models")

ALPHAS = [1.0, 0.1, 0.01, 0.001]
KS = [1, 2]
UNKS = ["single", "groups", "fine"]


def tune(train, val):
    rows = []
    for a, k, scheme in itertools.product(ALPHAS, KS, UNKS):
        h = HMM(alpha=a, k=k, unk=scheme).fit(train)
        gold, pred, is_unk, _, _ = predict_hmm(h, val)
        rep = report(gold, pred)
        kn = [i for i, u in enumerate(is_unk) if not u]
        uk = [i for i, u in enumerate(is_unk) if u]
        rows.append({
            "alpha": a, "k": k, "unk": scheme,
            "val_accuracy": round(rep["accuracy"], 4),
            "val_known_acc": round(accuracy([gold[i] for i in kn], [pred[i] for i in kn]), 4),
            "val_unknown_acc": round(accuracy([gold[i] for i in uk], [pred[i] for i in uk]), 4),
            "val_unknown_rate": round(len(uk) / len(is_unk), 4),
            "val_macro_f1": round(rep["macro_f1"], 4),
        })
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def export(h, out=OUT):
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"tag": h.tags, "count_start": h.c_init.astype(int), "pi": h.pi}) \
        .sort_values("pi", ascending=False).to_csv(os.path.join(out, "pi.csv"), index=False)
    A = pd.DataFrame(h.A, index=h.tags, columns=h.tags)
    A.to_csv(os.path.join(out, "A_transition.csv"))
    pd.DataFrame(h.c_trans.astype(int), index=h.tags, columns=h.tags) \
        .to_csv(os.path.join(out, "A_counts.csv"))
    plt.figure(figsize=(13, 11))
    sns.heatmap(np.log10(A), cmap="viridis", xticklabels=h.tags, yticklabels=h.tags,
                cbar_kws={"label": "log10 A(t' -> t)"})
    plt.xlabel("next tag t"), plt.ylabel("previous tag t'")
    plt.title(f"Transition matrix A (add-alpha, alpha={h.alpha})")
    plt.tight_layout(), plt.savefig(os.path.join(out, "A_heatmap.png"), dpi=150), plt.close()

    # full B (tags x vocabulary) and top-10 words per tag
    pd.DataFrame(h.B.T, index=h.vocab, columns=h.tags).to_csv(
        os.path.join(out, "B_emission_full.csv.gz"), compression="gzip")
    with open(os.path.join(out, "B_top_words.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "rank", "word", "count", "B(t,w)"])
        for i, t in enumerate(h.tags):
            for r, j in enumerate(np.argsort(-h.c_emit[i])[:10], 1):
                if h.c_emit[i, j] > 0:
                    w.writerow([t, r, h.vocab[j], int(h.c_emit[i, j]), f"{h.B[i, j]:.5f}"])


def main():
    train = read_tsv(os.path.join(PROC, "train.tsv"))
    val = read_tsv(os.path.join(PROC, "val.tsv"))
    os.makedirs(OUT, exist_ok=True)

    grid = tune(train, val)
    grid.to_csv(os.path.join(OUT, "validation_grid.csv"), index=False)
    best = grid.sort_values(["val_accuracy", "val_macro_f1"], ascending=False).iloc[0]
    cfg = {"alpha": float(best.alpha), "k": int(best.k), "unk": str(best.unk)}
    print("best config on validation:", cfg, "acc", best.val_accuracy)

    # alpha table required by the spec: every alpha at the chosen k and <UNK> scheme
    base = grid[(grid.k == cfg["k"]) & (grid.unk == cfg["unk"])]
    base[["alpha", "val_accuracy", "val_known_acc", "val_unknown_acc", "val_macro_f1"]] \
        .to_csv(os.path.join(OUT, "alpha_validation.csv"), index=False)

    h = HMM(**cfg).fit(train)
    h.save(MODEL_DIR)
    export(h)
    with open(os.path.join(OUT, "best_config.json"), "w") as f:
        json.dump({**cfg, "val_accuracy": float(best.val_accuracy),
                   "tags": len(h.tags), "vocab_known": h.n_known,
                   "unk_columns": len(h.vocab) - h.n_known}, f, indent=2)


if __name__ == "__main__":
    main()
