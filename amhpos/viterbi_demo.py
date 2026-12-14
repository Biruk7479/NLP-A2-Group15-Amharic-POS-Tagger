"""Task 3 deliverables: worked Viterbi example, underflow demonstration and
tagged sample sentences.

Usage:  python -m amhpos.viterbi_demo [--sentence "ሃላፊው ገለጻ ሰጡ ።"] [--hand-tags N,NP,V,PUNC]

Two worked examples are produced for the same sentence:
  worked_example_hand.md  - the trained model restricted to a few tags (pi and A
                            renormalised over them, B unchanged), small enough to
                            verify every number with a calculator;
  worked_example.md       - the full 31-tag model (key rows shown, full CSVs saved).
Writes outputs/task3/.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from .hmm import HMM
from .preprocess import PROC, ROOT, read_tsv
from .tokenizer import tokenise
from .viterbi import tag, viterbi

OUT = os.path.join(ROOT, "outputs", "task3")
MODEL_DIR = os.path.join(ROOT, "models")
TOP = 3   # candidate tags shown per column in the markdown tables


def hand_viterbi(pi, A, B_cols, tags):
    """Literal, loop-by-loop transcription of the formulas (the 'hand trace').
    Works on plain Python floats and math.log, independent of viterbi.py."""
    n, T = len(B_cols), len(tags)
    V = [[0.0] * T for _ in range(n)]
    bp = [[None] * T for _ in range(n)]
    for t in range(T):
        V[0][t] = math.log(pi[t]) + math.log(B_cols[0][t])
    for i in range(1, n):
        for t in range(T):
            best, arg = -math.inf, None
            for tp in range(T):
                s = V[i - 1][tp] + math.log(A[tp][t])
                if s > best:
                    best, arg = s, tp
            V[i][t] = best + math.log(B_cols[i][t])
            bp[i][t] = arg
    last = max(range(T), key=lambda t: V[n - 1][t])
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(bp[i][path[-1]])
    return V, bp, path[::-1]


def md_table(df, floatfmt="{:.3f}"):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def worked_example(h, sentence, f):
    words = tokenise(sentence)
    idx = [h.word_index(w) for w in words]
    cols = np.stack([h.log_B[:, j] for j, _ in idx])
    path, score, V, bp = viterbi(h.log_pi, h.log_A, cols)
    hV, hbp, hpath = hand_viterbi(h.pi.tolist(), h.A.tolist(),
                                  [h.B[:, j].tolist() for j, _ in idx], h.tags)
    assert np.allclose(V, np.array(hV)) and path == hpath
    assert all(bp[i][t] == hbp[i][t] for i in range(1, len(words)) for t in range(len(h.tags)))

    tags = np.array(h.tags)
    # candidate tags: union of the top-TOP tags of every column + the decoded path
    cand = sorted(set(np.argsort(-V, axis=1)[:, :TOP].ravel()) | set(path),
                  key=lambda t: -V[0, t])
    cn = tags[cand]
    hdr = [f"{i + 1}:{w}" for i, w in enumerate(words)]

    f.write(f"# Worked Viterbi example\n\nSentence: **{sentence}** "
            f"(tokens: {' | '.join(words)})\n\n")
    f.write(f"Model: alpha={h.alpha}, k={h.k}, unknown-word scheme={h.unk}; |T|={len(h.tags)}. "
            f"Full matrices over all {len(h.tags)} tags are in `V_full.csv`, `backpointers.csv`; "
            f"the tables below show the {len(cand)} tags that are ever among the top {TOP} "
            f"in some column plus every tag on the decoded path; the remaining tags never rank in the top {TOP} of any column and are omitted here only for readability.\n\n")
    f.write("Word -> emission column: " + ", ".join(
        f"{w} -> `{h.vocab[j]}`{' (UNK)' if u else ''}" for w, (j, u) in zip(words, idx)) + "\n\n")

    f.write("## 1. Parameters used\n\n### pi(t) and B(t, w_i)\n\n")
    pb = pd.DataFrame({"pi": h.pi[cand]}, index=pd.Index(cn, name="tag"))
    for i, (j, _) in enumerate(idx):
        pb[f"B(t,{words[i]})"] = h.B[cand, j]
    f.write(md_table(pb, "{:.3e}") + "\n\n### A(t' -> t) (rows t', columns t)\n\n")
    f.write(md_table(pd.DataFrame(h.A[np.ix_(cand, cand)], index=pd.Index(cn, name="t'"),
                                  columns=cn), "{:.3e}") + "\n\n")

    f.write("## 2. Initialisation  V_1(t) = log pi(t) + log B(t, w_1)\n\n")
    init = pd.DataFrame({"log pi": h.log_pi[cand], f"log B(t,{words[0]})": cols[0, cand],
                         "V_1": V[0, cand]}, index=pd.Index(cn, name="tag"))
    f.write(md_table(init) + "\n\n")

    f.write("## 3. Recursion  V_i(t) = max_t' [V_{i-1}(t') + log A(t'->t)] + log B(t, w_i)\n\n")
    for i in range(1, len(words)):
        rows = []
        for t in cand:
            tp = bp[i, t]
            rows.append({"tag": tags[t], "best t'": tags[tp], "V_{i-1}(t')": V[i - 1, tp],
                         "log A(t'->t)": h.log_A[tp, t], "log B(t,w_i)": cols[i, t],
                         f"V_{i + 1}(t)": V[i, t]})
        f.write(f"### Step i={i + 1}, word **{words[i]}**\n\n")
        f.write(md_table(pd.DataFrame(rows).set_index("tag")) + "\n\n")

    f.write("## 4. V matrix (candidate tags)\n\n")
    f.write(md_table(pd.DataFrame(V[:, cand].T, index=pd.Index(cn, name="tag"), columns=hdr)) + "\n\n")
    f.write("## 5. Backpointer matrix (bp_i(t), i >= 2)\n\n")
    f.write(md_table(pd.DataFrame(tags[bp[1:, cand]].T, index=pd.Index(cn, name="tag"),
                                  columns=hdr[1:])) + "\n\n")
    last = path[-1]
    f.write(f"## 6. Termination\n\nt*_n = argmax_t V_n(t) = **{tags[last]}** "
            f"with log score {score:.4f} (= log P(W, T*)).\n\n## 7. Backtracking\n\n")
    for i in range(len(words) - 1, 0, -1):
        f.write(f"- t*_{i} = bp_{i + 1}({tags[path[i]]}) = **{tags[path[i - 1]]}**\n")
    f.write("\n## 8. Output\n\n| word | tag |\n|---|---|\n")
    for w, p in zip(words, path):
        f.write(f"| {w} | {tags[p]} |\n")
    f.write("\nCheck: the loop-by-loop hand implementation `hand_viterbi()` (plain Python "
            "floats) reproduces the V matrix, every backpointer and the path of the NumPy "
            "decoder exactly (asserted when this script runs).\n")

    pd.DataFrame(V.T, index=h.tags, columns=hdr).to_csv(os.path.join(OUT, "V_full.csv"))
    pd.DataFrame(tags[bp].T, index=h.tags, columns=hdr).iloc[:, 1:].to_csv(
        os.path.join(OUT, "backpointers.csv"))
    return words, [h.tags[p] for p in path]


def restrict(h, tags_subset):
    """pi, A renormalised (add-alpha) over a tag subset; B rows taken as trained."""
    S = [h.t2i[t] for t in tags_subset]
    a, K = h.alpha, len(S)
    pi = (h.c_init[S] + a) / (h.c_init[S].sum() + a * K)
    c = h.c_trans[np.ix_(S, S)]
    A = (c + a) / (c.sum(1, keepdims=True) + a * K)
    return S, pi, A


def hand_example(h, sentence, tags_subset, f):
    """Fully written-out trace that can be checked by hand (every tag, every step)."""
    words = tokenise(sentence)
    S, pi, A = restrict(h, tags_subset)
    idx = [h.word_index(w) for w in words]
    B = np.stack([h.B[S, j] for j, _ in idx])                 # (n, K)
    path, score, V, bp = viterbi(np.log(pi), np.log(A), np.log(B))
    hV, hbp, hpath = hand_viterbi(pi.tolist(), A.tolist(), B.tolist(), tags_subset)
    assert np.allclose(V, np.array(hV)) and path == hpath
    tg, n, K = tags_subset, len(words), len(S)
    greedy = [tg[i] for i in B.argmax(1)]
    hdr = [f"{i + 1}:{w}" for i, w in enumerate(words)]
    idx_t = pd.Index(tg, name="tag")

    f.write(f"# Worked Viterbi example (hand-checkable)\n\nSentence: **{sentence}** "
            f"(\"The official gave a briefing.\")  \nTokens: {' | '.join(words)}\n\n")
    f.write(f"To keep every number checkable by hand, the trained model (alpha={h.alpha}) is "
            f"restricted to the {K} tags **{', '.join(tg)}**: pi and A are re-estimated from the "
            f"same training counts over these tags only (add-alpha, |T|={K}); B(t, w) is "
            f"the trained emission probability. The full 31-tag trace of the same sentence "
            f"is in `worked_example.md` and gives the same tag sequence.\n\n")
    f.write("## 1. Parameters\n\n### Initial probabilities pi(t)\n\n")
    f.write(md_table(pd.DataFrame({"count": h.c_init[S].astype(int).astype(str), "pi(t)": pi,
                                   "log pi(t)": np.log(pi)}, index=idx_t), "{:.4f}") + "\n\n")
    f.write("### Transition probabilities A(t' -> t) (row = previous tag t')\n\n")
    f.write(md_table(pd.DataFrame(A, index=pd.Index(tg, name="t' \\ t"), columns=tg), "{:.4f}")
            + "\n\nlog A:\n\n")
    f.write(md_table(pd.DataFrame(np.log(A), index=pd.Index(tg, name="t' \\ t"), columns=tg))
            + "\n\n### Emission probabilities B(t, w)\n\n")
    f.write(md_table(pd.DataFrame(B.T, index=idx_t, columns=hdr), "{:.3e}") + "\n\nlog B:\n\n")
    f.write(md_table(pd.DataFrame(np.log(B).T, index=idx_t, columns=hdr)) + "\n\n")

    f.write(f"## 2. Initialisation (word 1 = {words[0]})\n\nV_1(t) = log pi(t) + log B(t, w_1)\n\n")
    f.write("| tag | log pi(t) | + log B(t, w_1) | = V_1(t) |\n|---|---|---|---|\n")
    for k in range(K):
        f.write(f"| {tg[k]} | {np.log(pi[k]):.3f} | {np.log(B[0, k]):.3f} | **{V[0, k]:.3f}** |\n")

    f.write("\n## 3. Recursion\n\nV_i(t) = max over t' of [V_{i-1}(t') + log A(t' -> t)] "
            "+ log B(t, w_i); the maximising t' is stored as bp_i(t).\n\n")
    for i in range(1, n):
        f.write(f"### Step i = {i + 1} (word {words[i]})\n\n| t | " +
                " | ".join(f"from {x}" for x in tg) + " | max -> bp | + log B | = V_{} (t) |\n"
                .replace("V_{}", f"V_{i + 1}") + "|---" * (K + 4) + "|\n")
        for k in range(K):
            cand = [V[i - 1, j] + np.log(A[j, k]) for j in range(K)]
            cells = [f"**{c:.3f}**" if j == bp[i, k] else f"{c:.3f}" for j, c in enumerate(cand)]
            f.write(f"| {tg[k]} | " + " | ".join(cells) +
                    f" | {max(cand):.3f} -> {tg[bp[i, k]]} | {np.log(B[i, k]):.3f} | **{V[i, k]:.3f}** |\n")
        f.write("\n(each 'from t'' cell is V_{i-1}(t') + log A(t' -> t))\n\n")

    f.write("## 4. Complete V matrix\n\n")
    f.write(md_table(pd.DataFrame(V.T, index=idx_t, columns=hdr)) + "\n\n")
    f.write("## 5. Backpointer matrix bp_i(t)\n\n")
    f.write(md_table(pd.DataFrame(np.array(tg)[bp[1:]].T, index=idx_t, columns=hdr[1:])) + "\n\n")
    f.write(f"## 6. Termination\n\nt*_{n} = argmax_t V_{n}(t) = **{tg[path[-1]]}** "
            f"(V = {score:.3f}, i.e. P(W, T*) = {math.exp(score):.3e})\n\n## 7. Backtracking\n\n")
    for i in range(n - 1, 0, -1):
        f.write(f"- t*_{i} = bp_{i + 1}({tg[path[i]]}) = **{tg[path[i - 1]]}**\n")
    f.write("\n## 8. Output\n\n| word | Viterbi tag | best tag by B(t,w) alone |\n|---|---|---|\n")
    for w, p, g in zip(words, path, greedy):
        f.write(f"| {w} | **{tg[p]}** | {g}{'  <- differs' if g != tg[p] else ''} |\n")
    f.write(f"\nWhy the context matters: on its own, **{words[1]}** has a higher emission "
            f"probability under {greedy[1]} than under {tg[path[1]]}. But the transition "
            f"from the preceding noun and into the following verb makes the "
            f"{tg[path[0]]} -> {tg[path[1]]} -> {tg[path[2]]} path more probable overall.\n\n"
            "Check: `hand_viterbi()` (plain-Python loops) and the NumPy decoder produce the "
            "same V matrix, backpointers and path (asserted when the script runs).\n")
    pd.DataFrame(V.T, index=tg, columns=hdr).to_csv(os.path.join(OUT, "hand_V.csv"))
    with open(os.path.join(OUT, "hand_example.json"), "w", encoding="utf-8") as fj:
        json.dump({"sentence": sentence, "words": words, "tags": tg, "alpha": h.alpha,
                   "pi_count": h.c_init[S].astype(int).tolist(), "pi": pi.tolist(),
                   "A": A.tolist(), "B": B.tolist(), "V": V.tolist(), "bp": bp.tolist(),
                   "path": [tg[p] for p in path], "greedy": greedy, "score": score},
                  fj, ensure_ascii=False, indent=1)
    return words, [tg[p] for p in path], greedy


def underflow(h, f):
    sents = read_tsv(os.path.join(PROC, "train.tsv"))
    s = max(sents, key=len)
    words = [w for w, _ in s]
    tags_, _, score = tag(h, words)
    # the joint probability of that best path, multiplied in raw probability space
    prod = 1.0
    t_idx = [h.t2i[t] for t in tags_]
    cols = [h.word_index(w)[0] for w in words]
    prod *= h.pi[t_idx[0]] * h.B[t_idx[0], cols[0]]
    first_zero = None
    for i in range(1, len(words)):
        prod *= h.A[t_idx[i - 1], t_idx[i]] * h.B[t_idx[i], cols[i]]
        if prod == 0.0 and first_zero is None:
            first_zero = i + 1
    f.write("# Underflow demonstration\n\n")
    f.write(f"Longest training sentence: {len(words)} tokens.\n\n")
    f.write(f"- Raw product of the {2 * len(words)} probabilities on the best path "
            f"(float64): **{float(prod)!r}** (became 0.0 at token {first_zero})\n")
    f.write(f"- Log-space Viterbi score: **{score:.2f}**  (i.e. P = 10^{score / math.log(10):.1f}, "
            f"far below the float64 minimum of about 1e-308 / 5e-324 subnormal)\n")
    return len(words), prod, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentence", default="ሃላፊው ገለጻ ሰጡ ።")
    ap.add_argument("--hand-tags", default="N,NP,V,PUNC")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    h = HMM.load(MODEL_DIR)

    with open(os.path.join(OUT, "worked_example_hand.md"), "w", encoding="utf-8") as f:
        print("hand example (words, viterbi, emission-only):",
              hand_example(h, args.sentence, args.hand_tags.split(","), f))

    with open(os.path.join(OUT, "worked_example.md"), "w", encoding="utf-8") as f:
        words, path = worked_example(h, args.sentence, f)
    print("worked example:", list(zip(words, path)))

    with open(os.path.join(OUT, "underflow.md"), "w", encoding="utf-8") as f:
        print("underflow (tokens, raw product, log score):", underflow(h, f))

    # Task 4 demonstration: sentences written for this project (none occurs in WIC)
    demo = os.path.join(ROOT, "demo", "sentences.txt")
    if os.path.exists(demo):
        from .tag import tag_text
        out4 = os.path.join(ROOT, "outputs", "task4")
        os.makedirs(out4, exist_ok=True)
        rows = []
        for line in open(demo, encoding="utf-8"):
            if line.strip():
                for sent in tag_text(h, line):
                    rows.append({"sentence": line.strip(),
                                 "tagged": [[w, t, bool(u)] for w, t, u, _ in sent]})
        with open(os.path.join(out4, "demo_tagging.json"), "w", encoding="utf-8") as fj:
            json.dump(rows, fj, ensure_ascii=False, indent=1)

    samples = ["መንግስት ድጋፍ አደረገ ።", "ልጁ ትምህርት ቤት ሄደ ።", "አበበ መኪና ገዛ ።",
               "የአዲስ አበባ ከተማ አስተዳደር አዲስ ፕሮጀክት ጀመረ ።"]
    with open(os.path.join(OUT, "sample_tagging.md"), "w", encoding="utf-8") as f:
        f.write("# Tagged sample sentences\n\n`*` = word not in the training vocabulary "
                "(mapped to an <UNK> class)\n\n")
        for s in samples:
            ws = tokenise(s)
            t, u, sc = tag(h, ws)
            line = " ".join(f"{w}{'*' if x else ''}/{y}" for w, y, x in zip(ws, t, u))
            f.write(f"- {s}\n  - {line}  (log P = {sc:.2f})\n")
            print(line)


if __name__ == "__main__":
    main()
