"""Task 6 - apply the tagger to GPAC (unannotated), and evaluate on a small manually
annotated GPAC sample.

GPAC.txt is a single 1.06 GB line of text on Google Drive. Instead of downloading
all of it we fetch N_CHUNKS byte ranges at seeded random offsets spread over the
whole file (HTTP Range requests), so the sample is not biased toward the first
source in the file.

Usage:
  python -m amhpos.gpac            # download (cached) + sample + tag + annotation sheet
  python -m amhpos.gpac --evaluate # score the filled-in manual annotation sheet
Writes outputs/task6/.
"""
import argparse
import collections
import json
import os
import random
import subprocess

import pandas as pd

from .hmm import HMM
from .metrics import accuracy, report
from .preprocess import ROOT
from .tokenizer import SENT_FINAL, is_punct, split_sentences, tokenise
from .viterbi import tag

GPAC_ID = "1jEOAORylTBAiNKes_JerD6gFF7cnLFyr"
GPAC_URL = f"https://drive.usercontent.google.com/download?id={GPAC_ID}&export=download&confirm=t"
GPAC_SIZE = 1_063_098_071
N_CHUNKS, CHUNK = 25, 200_000
SEED = 42
N_APPLY, N_MANUAL = 600, 20

RAW = os.path.join(ROOT, "data", "raw", "gpac")
OUT = os.path.join(ROOT, "outputs", "task6")
MAN = os.path.join(OUT, "manual_eval")
MODEL_DIR = os.path.join(ROOT, "models")


def is_ethiopic_word(t):
    return any("ሀ" <= ch <= "፿" for ch in t) and not is_punct(t)


def download_chunks():
    os.makedirs(RAW, exist_ok=True)
    rng = random.Random(SEED)
    offsets = sorted(rng.sample(range(GPAC_SIZE - CHUNK), N_CHUNKS))
    paths = []
    for i, off in enumerate(offsets):
        p = os.path.join(RAW, f"chunk_{i:02d}_{off}.txt")
        if not os.path.exists(p) or os.path.getsize(p) != CHUNK:
            subprocess.run(["curl", "-sSL", "--max-time", "120", "-r", f"{off}-{off + CHUNK - 1}",
                            "-o", p, GPAC_URL], check=True)
        paths.append((off, p))
    return paths


def candidate_sentences(paths):
    """Sentences from every chunk; the partial first/last sentence of a chunk is dropped."""
    log = collections.Counter()
    pool, seen = [], set()
    for off, p in paths:
        text = open(p, "rb").read().decode("utf-8", "ignore")
        sents = split_sentences(tokenise(text))
        sents = sents[1:-1]                       # cut-off sentences at the chunk edges
        for s in sents:
            log["sentences segmented"] += 1
            key = " ".join(s)
            n_words = sum(is_ethiopic_word(t) for t in s)
            if s[-1] not in SENT_FINAL:
                log["rejected: no sentence-final mark"] += 1
            elif not 5 <= len(s) <= 40:
                log["rejected: length outside 5-40 tokens"] += 1
            elif n_words < 0.8 * sum(not is_punct(t) for t in s):
                log["rejected: < 80% of words in Ethiopic script"] += 1
            elif key in seen:
                log["rejected: duplicate"] += 1
            else:
                seen.add(key)
                pool.append((off, s))
    log["candidate pool"] = len(pool)
    return pool, log


def run():
    os.makedirs(MAN, exist_ok=True)
    h = HMM.load(MODEL_DIR)
    pool, log = candidate_sentences(download_chunks())
    rng = random.Random(SEED)
    chosen = rng.sample(pool, N_APPLY)

    # ---------------- application: automatic tagging -------------------------
    rows, unk_words = [], collections.Counter()
    n_tok = n_unk = 0
    for sid, (off, s) in enumerate(chosen, 1):
        tags, unk, _ = tag(h, s)
        for w, t, u in zip(s, tags, unk):
            rows.append({"Sentence ID": sid, "Word": w, "Predicted tag": t, "Unknown": int(u)})
            n_tok += 1
            n_unk += u
            if u:
                unk_words[w] += 1
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gpac_auto_tagged.tsv"), sep="\t", index=False)
    pd.DataFrame([{"chunk_offset": o, "sentence_id": i, "text": " ".join(s)}
                  for i, (o, s) in enumerate(chosen, 1)]).to_csv(
        os.path.join(OUT, "gpac_selected_sentences.tsv"), sep="\t", index=False)
    pd.DataFrame(unk_words.most_common(100), columns=["word", "count"]).to_csv(
        os.path.join(OUT, "gpac_unknown_words_top100.csv"), index=False)
    pred_dist = collections.Counter(r["Predicted tag"] for r in rows)

    with open(os.path.join(OUT, "gpac_application_report.md"), "w", encoding="utf-8") as f:
        f.write("# GPAC application (automatic tagging, no gold labels)\n\n")
        f.write(f"Source: GPAC.txt ({GPAC_SIZE:,} bytes, one line, Google Drive id {GPAC_ID}).\n"
                f"Selection: {N_CHUNKS} byte ranges of {CHUNK:,} bytes at random offsets "
                f"(seed {SEED}) spread over the whole file; each chunk is normalised and "
                f"tokenised with the Task 1 rules (incl. ፡፡ -> ።), split after ። ! ? ፧, and the "
                f"cut-off first/last sentence of every chunk is dropped. From the filtered pool "
                f"{N_APPLY} sentences are sampled (seed {SEED}).\n\n| Step | Count |\n|---|---:|\n")
        for k, v in log.items():
            f.write(f"| {k} | {v} |\n")
        f.write(f"\n**Tokens tagged:** {n_tok}  \n**Unknown to the model (mapped to <UNK>):** "
                f"{n_unk} ({100 * n_unk / n_tok:.1f}%)\n\n")
        f.write("Most frequent unknown words: " + ", ".join(
            f"{w} ({c})" for w, c in unk_words.most_common(25)) + "\n\n")
        f.write("Predicted tag distribution: " + ", ".join(
            f"{t} {100 * c / n_tok:.1f}%" for t, c in pred_dist.most_common()) + "\n")

    # ---------------- evaluation: blank sheet for manual annotation ---------
    sheet = os.path.join(MAN, "annotation_sheet.tsv")
    if not os.path.exists(sheet):           # never overwrite human annotations
        short = [(i, s) for i, (_, s) in enumerate(chosen, 1) if len(s) <= 20]
        manual = random.Random(SEED + 1).sample(short, N_MANUAL)
        rows = []
        for sid, s in sorted(manual):
            for j, w in enumerate(s, 1):
                rows.append({"sent_id": sid, "token_id": j, "word": w,
                             "annotator_A": "", "annotator_B": "", "adjudicated": ""})
        pd.DataFrame(rows).to_csv(sheet, sep="\t", index=False)
    from .guidelines import main as write_guidelines
    write_guidelines()
    from .annotate_tool import main as write_annotation_page
    write_annotation_page()
    print(f"GPAC: {n_tok} tokens in {N_APPLY} sentences, unknown {100 * n_unk / n_tok:.1f}%")
    print(f"manual annotation sheet: {sheet}")


def evaluate():
    """Score the model against the adjudicated (or annotator A) manual tags."""
    h = HMM.load(MODEL_DIR)
    df = pd.read_csv(os.path.join(MAN, "annotation_sheet.tsv"), sep="\t", dtype=str,
                     keep_default_na=False)
    gold_col = "adjudicated" if (df["adjudicated"] != "").all() else "annotator_A"
    if (df[gold_col] == "").any():
        raise SystemExit(f"annotation sheet incomplete: {(df[gold_col] == '').sum()} empty "
                         f"'{gold_col}' cells")
    bad = sorted(set(df[gold_col]) - set(h.tags))
    if bad:
        raise SystemExit(f"tags not in the WIC tagset: {bad}")
    # predictions are stored per row, so they stay aligned with the sheet whatever its order
    from .extensions import load_best_extension
    ext = load_best_extension()
    p_col, u_col, e_col = (pd.Series("", index=df.index), pd.Series(False, index=df.index),
                           pd.Series("", index=df.index))
    for _, g in df.groupby("sent_id", sort=False):
        t, u, _ = tag(h, list(g["word"]))
        p_col[g.index], u_col[g.index] = t, u
        e_col[g.index] = ext.tag(list(g["word"]))[0]
    gold, pred, unk, epred = list(df[gold_col]), list(p_col), list(u_col), list(e_col)
    rep = report(gold, pred)
    erep = report(gold, epred)
    out = [f"# GPAC manual evaluation\n\nGold column: {gold_col}; sentences: "
           f"{df.sent_id.nunique()}; tokens: {len(gold)}\n",
           f"- Accuracy: {rep['accuracy']:.4f}",
           f"- Known-word accuracy: {accuracy([g for g, u in zip(gold, unk) if not u], [p for p, u in zip(pred, unk) if not u]):.4f}",
           f"- Unknown-word accuracy: {accuracy([g for g, u in zip(gold, unk) if u], [p for p, u in zip(pred, unk) if u]):.4f} ({sum(unk)} tokens)",
           f"- Macro F1: {rep['macro_f1']:.4f}; weighted F1: {rep['weighted_f1']:.4f}",
           f"- Extension ({ext.name}): accuracy {erep['accuracy']:.4f}, macro F1 {erep['macro_f1']:.4f}"]
    summary = {"gold_column": gold_col, "sentences": int(df.sent_id.nunique()), "tokens": len(gold),
               "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "unknown_tokens": int(sum(unk)),
               "ext_name": ext.name, "ext_accuracy": erep["accuracy"], "ext_macro_f1": erep["macro_f1"],
               "agreement": None, "kappa": None}
    if (df["annotator_B"] != "").all():
        from sklearn.metrics import cohen_kappa_score
        agree = (df.annotator_A == df.annotator_B).mean()
        kappa = cohen_kappa_score(df.annotator_A, df.annotator_B)
        out.append(f"- Inter-annotator agreement (A vs B): {agree:.4f} raw, Cohen's kappa {kappa:.4f}")
        summary.update(agreement=float(agree), kappa=float(kappa))
    # read by report/build_report.js and presentation/build_deck.js to fill in Table 19 / slide 13
    with open(os.path.join(MAN, "manual_eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if isinstance(v, float) else v) for k, v in summary.items()}, f, indent=2)
    df["predicted"] = pred
    df["predicted_extension"] = epred
    df.to_csv(os.path.join(MAN, "manual_eval_predictions.tsv"), sep="\t", index=False)
    pd.DataFrame(rep["per_tag"]).round(4).to_csv(os.path.join(MAN, "manual_eval_per_tag.csv"), index=False)
    with open(os.path.join(MAN, "manual_eval_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    evaluate() if ap.parse_args().evaluate else run()
