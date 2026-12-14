"""Task 7 - error analysis support.

Classifies every WIC test error into a likely cause, counts them, and picks
example sentences for each cause. GPAC examples come from the automatically
tagged sample (domain shift / unknown words) and, once the manual sheet is
filled in, from the manual evaluation. The written explanations in the report
should be checked by the group; this script supplies the evidence.

Usage:  python -m amhpos.errors        (after evaluate.py and gpac.py)
Writes outputs/task7/.
"""
import collections
import os
import random

import pandas as pd

from .hmm import HMM
from .preprocess import PROC, ROOT, read_tsv

OUT = os.path.join(ROOT, "outputs", "task7")
RARE_TAG = 300            # gold tags with fewer training tokens count as "rare"
N_EXAMPLES = 3


def main():
    os.makedirs(OUT, exist_ok=True)
    h = HMM.load(os.path.join(ROOT, "models"))
    train = read_tsv(os.path.join(PROC, "train.tsv"))
    tag_count = collections.Counter(t for s in train for _, t in s)
    word_tags = collections.defaultdict(collections.Counter)
    for s in train:
        for w, t in s:
            word_tags[w][t] += 1

    pred = pd.read_csv(os.path.join(ROOT, "outputs", "task5", "test_predictions.tsv"), sep="\t",
                       keep_default_na=False, dtype={"word": str})
    pred["unk"] = pred["unk"].astype(str) == "True"

    def cause(r):
        if r.unk:
            return "unknown word (morphology / OOV)"
        if tag_count[r.gold] < RARE_TAG:
            return f"rare gold tag (< {RARE_TAG} training tokens)"
        if len(word_tags[r.word]) > 1:
            return "ambiguous known word (context-dependent tag)"
        return "known unambiguous word overruled by context (first-order / smoothing)"

    err = pred[pred.gold != pred.pred].copy()
    err["cause"] = err.apply(cause, axis=1)
    summary = err.groupby("cause").size().rename("errors").reset_index()
    summary["share_of_errors"] = (summary.errors / len(err)).round(4)
    summary.sort_values("errors", ascending=False).to_csv(os.path.join(OUT, "error_causes.csv"), index=False)

    sents = {sid: g for sid, g in pred.groupby("sent_id")}
    rng = random.Random(42)
    lines = ["# Error analysis - evidence\n",
             f"WIC test: {len(err)} errors out of {len(pred)} tokens.\n",
             "| cause | errors | share |", "|---|---:|---:|"]
    lines += [f"| {r.cause} | {r.errors} | {r.share_of_errors:.1%} |"
              for r in summary.sort_values("errors", ascending=False).itertuples()]
    lines.append("\n## WIC test examples (marked token in **bold**; gold -> predicted)\n")
    for c in summary.sort_values("errors", ascending=False).cause:
        lines.append(f"### {c}\n")
        sub = err[(err.cause == c) & err.sent_id.map(lambda s: len(sents[s]) <= 25)]
        for _, r in sub.sample(min(N_EXAMPLES, len(sub)), random_state=rng.randint(0, 10**6)).iterrows():
            g = sents[r.sent_id]
            ctx = " ".join(f"**{w}**" if i == r.name else w for i, w in zip(g.index, g.word))
            tagged = " ".join(f"{w}/{gt}{'' if gt == pt else '→' + pt}"
                              for w, gt, pt in zip(g.word, g.gold, g.pred))
            seen = dict(word_tags[r.word].most_common(4))
            prev = g.loc[r.name - 1, "pred"] if r.name - 1 in g.index else "<s>"
            lines.append(f"- {ctx}\n  - word **{r.word}**: gold **{r.gold}**, predicted "
                         f"**{r.pred}** (previous predicted tag {prev}); training tags of this "
                         f"word: {seen or 'never seen'}; training count of gold tag: "
                         f"{tag_count[r.gold]}\n  - full: {tagged}\n")

    # most-confused word types: ambiguity evidence
    amb = err[err.cause.str.startswith("ambiguous")].groupby(["word", "gold", "pred"]).size() \
        .sort_values(ascending=False).head(15).reset_index(name="errors")
    amb["training tags"] = amb.word.map(lambda w: dict(word_tags[w].most_common(3)))
    amb.to_csv(os.path.join(OUT, "top_ambiguous_word_errors.csv"), index=False)
    lines.append("\n## Most frequent errors on ambiguous known words\n")
    lines.append("```\n" + amb.to_string(index=False) + "\n```")

    # smoothing evidence from the validation grid
    grid = pd.read_csv(os.path.join(ROOT, "outputs", "task2", "validation_grid.csv"))
    lines.append("\n\n## Smoothing (validation, from Task 2)\n")
    lines.append("```\n" + grid.to_string(index=False) + "\n```")

    # GPAC domain-shift evidence
    gp = pd.read_csv(os.path.join(ROOT, "outputs", "task6", "gpac_auto_tagged.tsv"), sep="\t",
                     keep_default_na=False, dtype={"Word": str})
    lines.append(f"\n\n## GPAC (automatic output, no gold)\n\nUnknown-token rate GPAC: "
                 f"{gp.Unknown.mean():.1%} vs WIC test: {pred.unk.mean():.1%}.\n")
    unk_by_tag = gp[gp.Unknown == 1]["Predicted tag"].value_counts(normalize=True).head(8)
    lines.append("Predicted tags of GPAC unknown words: " +
                 ", ".join(f"{t} {v:.1%}" for t, v in unk_by_tag.items()) + "\n")
    man = os.path.join(ROOT, "outputs", "task6", "manual_eval", "manual_eval_predictions.tsv")
    if os.path.exists(man):
        m = pd.read_csv(man, sep="\t", keep_default_na=False, dtype=str)
        gcol = "adjudicated" if (m.adjudicated != "").all() else "annotator_A"
        bad = m[m[gcol] != m.predicted]
        lines.append(f"\n### GPAC manual sample errors ({len(bad)} of {len(m)} tokens)\n")
        for _, r in bad.head(15).iterrows():
            lines.append(f"- sentence {r.sent_id}: **{r.word}** gold {r[gcol]} -> predicted {r.predicted}")
    else:
        lines.append("\n(GPAC manual-sample errors will appear here after the annotation sheet "
                     "is filled in and `python -m amhpos.gpac --evaluate` is run.)\n")

    with open(os.path.join(OUT, "error_analysis_evidence.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(summary.sort_values("errors", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
