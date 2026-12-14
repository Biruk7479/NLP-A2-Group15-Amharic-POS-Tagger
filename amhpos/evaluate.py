"""Task 5 - final evaluation of the saved HMM on the WIC TEST set (used once),
plus the most-frequent-tag baseline.

Usage:  python -m amhpos.evaluate
Writes outputs/task5/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .hmm import HMM
from .metrics import (MostFrequentTag, MostFrequentTagUnkClasses, accuracy, confusion, predict_baseline, predict_hmm,
                      report)
from .preprocess import PROC, ROOT, read_tsv

OUT = os.path.join(ROOT, "outputs", "task5")
MODEL_DIR = os.path.join(ROOT, "models")


def subset_acc(gold, pred, mask, want):
    idx = [i for i, m in enumerate(mask) if m == want]
    return accuracy([gold[i] for i in idx], [pred[i] for i in idx]), len(idx)


def main():
    os.makedirs(OUT, exist_ok=True)
    train = read_tsv(os.path.join(PROC, "train.tsv"))
    test = read_tsv(os.path.join(PROC, "test.tsv"))
    h = HMM.load(MODEL_DIR)

    gold, pred, unk, words, per_sent = predict_hmm(h, test)
    labels = sorted(set(gold))            # tags that occur in the test gold standard
    rep = report(gold, pred, labels)
    acc_known, n_known = subset_acc(gold, pred, unk, False)
    acc_unk, n_unk = subset_acc(gold, pred, unk, True)

    base = MostFrequentTag().fit(train)
    bgold, bpred = predict_baseline(base, test)
    brep = report(bgold, bpred, labels)
    b_unk = [w not in base.lex for w in words]
    b_known, _ = subset_acc(bgold, bpred, b_unk, False)
    b_unkacc, b_nunk = subset_acc(bgold, bpred, b_unk, True)

    abl = MostFrequentTagUnkClasses(h)
    _, apred = predict_baseline(abl, test)
    arep = report(gold, apred, labels)
    a_known, _ = subset_acc(gold, apred, unk, False)
    a_unk, _ = subset_acc(gold, apred, unk, True)

    summary = pd.DataFrame([
        {"system": "Most-frequent-tag baseline", "accuracy": brep["accuracy"],
         "known_acc": b_known, "unknown_acc": b_unkacc, "unknown_tokens": b_nunk,
         "macro_f1": brep["macro_f1"], "weighted_f1": brep["weighted_f1"]},
        {"system": "Ablation: most-frequent-tag with the HMM's <UNK> classes (no transitions)",
         "accuracy": arep["accuracy"], "known_acc": a_known, "unknown_acc": a_unk,
         "unknown_tokens": n_unk, "macro_f1": arep["macro_f1"], "weighted_f1": arep["weighted_f1"]},
        {"system": f"HMM + Viterbi ({h.config()})", "accuracy": rep["accuracy"],
         "known_acc": acc_known, "unknown_acc": acc_unk, "unknown_tokens": n_unk,
         "macro_f1": rep["macro_f1"], "weighted_f1": rep["weighted_f1"]},
    ])
    summary.round(4).to_csv(os.path.join(OUT, "results_vs_baseline.csv"), index=False)

    per_tag = pd.DataFrame(rep["per_tag"]).merge(
        pd.DataFrame(brep["per_tag"])[["tag", "f1"]].rename(columns={"f1": "baseline_f1"}), on="tag")
    per_tag.sort_values("support", ascending=False).round(4).to_csv(
        os.path.join(OUT, "per_tag_prf.csv"), index=False)

    cm_labels = sorted(set(gold) | set(pred))
    cm, norm, pairs = confusion(gold, pred, cm_labels)
    pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_csv(os.path.join(OUT, "confusion_counts.csv"))
    pd.DataFrame(norm, index=cm_labels, columns=cm_labels).round(4).to_csv(
        os.path.join(OUT, "confusion_row_normalised.csv"))
    plt.figure(figsize=(13, 11))
    sns.heatmap(norm, xticklabels=cm_labels, yticklabels=cm_labels, cmap="Blues", vmin=0, vmax=1,
                cbar_kws={"label": "share of gold tag (row-normalised)"})
    plt.xlabel("predicted tag"), plt.ylabel("gold tag")
    plt.title("HMM confusion matrix on the WIC test set (row-normalised)")
    plt.tight_layout(), plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150), plt.close()
    top = pd.DataFrame(pairs[:10], columns=["gold", "predicted", "count"])
    top["share_of_gold"] = [round(c / gold.count(g), 4) for g, _, c in pairs[:10]]
    top.to_csv(os.path.join(OUT, "top_confusions.csv"), index=False)

    # token-level predictions for the error analysis (Task 7)
    rows, k = [], 0
    for sid, (s, p) in enumerate(zip(test, per_sent), 1):
        for (w, g), t in zip(s, p):
            rows.append({"sent_id": sid, "word": w, "gold": g, "pred": t, "unk": unk[k],
                         "baseline": bpred[k]})
            k += 1
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "test_predictions.tsv"), sep="\t", index=False)

    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump({"test_tokens": len(gold), "test_sentences": len(test),
                   "tags_in_test_gold": len(labels), "hmm": {k: v for k, v in rep.items() if k != "per_tag"}
                   | {"known_acc": acc_known, "unknown_acc": acc_unk, "unknown_tokens": n_unk},
                   "baseline": {k: v for k, v in brep.items() if k != "per_tag"}}, f, indent=2)

    print(summary.round(4).to_string(index=False))
    print("\nTop confusions:\n", top.head(5).to_string(index=False))
    print("\nPer tag:\n", per_tag.sort_values("support", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
