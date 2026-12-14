"""Task 1 - parse wic.vert.gz into sentence-level (word, tag) sequences and
produce an article-level 80/10/10 train/validation/test split.

Usage:  python -m amhpos.preprocess [--seed 42]
Outputs (data/processed/, outputs/task1/):
  train.tsv / val.tsv / test.tsv   columns: sent_id, doc_id, word, tag
  summary.csv                      sentences, tokens, types, tags per subset
  tag_inventory.csv                count and share of every tag
  preprocessing_log.md             every decision that changed the corpus, with counts
"""
import argparse
import collections
import csv
import gzip
import os
import random
import re

from .tokenizer import SENT_FINAL, is_punct, normalise, tokenise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "wic.vert.gz")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs", "task1")

DOC_RE = re.compile(r'<doc id="([^"]+)"')


def parse_wic(path=RAW):
    """Return (docs, log). docs = list of (doc_id, [sentence]), sentence = [(w, t)]."""
    log = collections.Counter()
    examples = collections.defaultdict(list)

    def ex(key, item):
        log[key] += 1
        if len(examples[key]) < 5:
            examples[key].append(item)

    raw = gzip.open(path, "rb").read()
    lines = []
    for b in raw.split(b"\n"):
        try:
            lines.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            # only the 3rd (transliteration) column holds the stray cp1252 bytes
            lines.append(b.decode("utf-8", "replace"))
            ex("lines with invalid UTF-8 bytes (decoded with replacement; only the "
               "unused transliteration column was affected)", b[:40])

    docs, tags_seen = [], collections.Counter()
    doc_id, sents, cur, in_title = None, [], [], False

    def flush_sentence():
        nonlocal cur
        if cur:
            sents.append(cur)
        cur = []

    def flush_doc():
        nonlocal sents
        flush_sentence()
        if doc_id is not None and sents:
            docs.append((doc_id, sents))
        sents = []

    for line in lines:
        if not line.strip():
            continue
        if line.startswith("<"):
            m = DOC_RE.match(line)
            if m:
                flush_doc()
                doc_id = m.group(1)
            elif line.startswith("<title"):
                in_title = True
            elif line.startswith("</title"):
                # a headline is its own sentence even without a final ።
                flush_sentence()
                in_title = False
            # <dateline .../> carries metadata only (place/date); no tokens.
            continue

        cols = line.split("\t")
        word = cols[0]
        tag = cols[1].strip() if len(cols) >= 3 else ""

        if len(cols) < 3:
            if normalise(word) in SENT_FINAL:
                tag = "PUNC"
                ex("token with missing tag column fixed to PUNC (sentence-final mark)", line)
            else:
                ex("dropped: line with missing tag column (page-number residue such as '1\\t1')", line)
                continue
        if not normalise(word):
            ex("dropped: empty token (tag present, word missing)", line)
            continue
        tags_seen[tag] += 1

        if normalise(word) != word:
            ex("token normalised (NFC, C1 control chars U+0091/93/94/97 mapped, "
               "whitespace collapsed)", (word, normalise(word)))

        pieces = tokenise(word)
        if len(pieces) == 1:
            out = [(pieces[0], tag)]
        elif tag == "PUNC" and not all(is_punct(p) for p in pieces):
            # annotation error: a word (+punct) tagged PUNC. Keep the original tag.
            ex("kept as one token: PUNC-tagged token containing a word "
               "(annotation inconsistency, tag left unchanged)", word)
            out = [(normalise(word).replace(" ", "_"), tag)]
        else:
            out = []
            for p in pieces:
                out.append((p, "PUNC" if is_punct(p) else tag))
            if " " in normalise(word):
                ex("multi-word token split on whitespace, every part keeps the "
                   "original tag", word)
            if any(is_punct(p) for p in pieces) and tag != "PUNC":
                ex("glued punctuation split off as a separate PUNC token", word)

        for w, t in out:
            cur.append((w, t))
            if t == "PUNC" and w in SENT_FINAL and not in_title:
                flush_sentence()
    flush_doc()
    return docs, log, examples, len(tags_seen)


def split_docs(docs, seed=42, ratios=(0.8, 0.1, 0.1)):
    ids = [d for d, _ in docs]
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr, n_va = round(ratios[0] * n), round(ratios[1] * n)
    part = {}
    for i, d in enumerate(ids):
        part[d] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    out = {"train": [], "val": [], "test": []}
    for d, sents in docs:
        out[part[d]].append((d, sents))
    return out


def write_tsv(path, docs):
    sid = 0
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(["sent_id", "doc_id", "word", "tag"])
        for d, sents in docs:
            for s in sents:
                sid += 1
                for word, tag in s:
                    w.writerow([sid, d, word, tag])


def read_tsv(path):
    """Load a processed split as a list of sentences [(word, tag), ...]."""
    sents, cur, last = [], [], None
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            sid, _doc, word, tag = line.rstrip("\n").split("\t")
            if sid != last and cur:
                sents.append(cur)
                cur = []
            last = sid
            cur.append((word.replace("\\", ""), tag))
    if cur:
        sents.append(cur)
    return sents


def stats(docs):
    toks = [(w, t) for _, ss in docs for s in ss for (w, t) in s]
    return {
        "articles": len(docs),
        "sentences": sum(len(ss) for _, ss in docs),
        "tokens": len(toks),
        "word_types": len({w for w, _ in toks}),
        "tags": len({t for _, t in toks}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(PROC, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    docs, log, examples, n_raw_tags = parse_wic()
    splits = split_docs(docs, args.seed)
    for name, ds in splits.items():
        write_tsv(os.path.join(PROC, f"{name}.tsv"), ds)

    rows = [("overall", stats(docs))] + [(k, stats(v)) for k, v in splits.items()]
    with open(os.path.join(OUT, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "articles", "sentences", "tokens", "word_types", "tags"])
        for name, s in rows:
            w.writerow([name] + list(s.values()))

    tag_counts = collections.Counter(t for _, ss in docs for s in ss for _, t in s)
    total = sum(tag_counts.values())
    with open(os.path.join(OUT, "tag_inventory.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "count", "share_pct"])
        for t, c in tag_counts.most_common():
            w.writerow([t, c, f"{100 * c / total:.2f}"])

    with open(os.path.join(OUT, "preprocessing_log.md"), "w", encoding="utf-8") as f:
        f.write("# WIC preprocessing log\n\n")
        f.write(f"Random seed for the article split: {args.seed}\n\n")
        f.write("Sentence boundaries: after every PUNC token in {።, !, ?, ፧}; "
                "the headline (<title>) is always one sentence; a new <doc> "
                "always closes the open sentence. No transition crosses these.\n\n")
        f.write("| Decision | Count | Examples |\n|---|---:|---|\n")
        for k, c in log.most_common():
            eg = "; ".join(repr(e) for e in examples[k][:3]).replace("|", "\\|")
            f.write(f"| {k} | {c} | {eg} |\n")

    print(f"{'subset':8} " + " ".join(f"{k:>10}" for k in rows[0][1]))
    for name, s in rows:
        print(f"{name:8} " + " ".join(f"{v:>10}" for v in s.values()))
    print("\nlog:")
    for k, c in log.most_common():
        print(f"  {c:6}  {k}")


if __name__ == "__main__":
    main()
