"""Annotation guidelines for the manual GPAC sample (Task 6.5).

Tag descriptions follow the ELRC/WIC tagset (Demeke & Getachew 2006, as used in
Gambaeck et al. 2009); the examples are the most frequent words carrying each tag
in OUR training split, so annotators see the corpus's own conventions.

Usage:  python -m amhpos.guidelines   (also called by amhpos.gpac)
"""
import collections
import os

from .preprocess import PROC, ROOT, read_tsv

OUT = os.path.join(ROOT, "outputs", "task6", "manual_eval", "annotation_guidelines.md")

DESC = [
    ("Nouns", [
        ("N", "noun (incl. names, place names, titles used as nouns)"),
        ("NP", "noun with a prefixed preposition (በ-, ለ-, ከ-, የ- (genitive), እንደ-, ወደ- ...)"),
        ("NC", "noun with an attached conjunction (-ና 'and', -ም 'also')"),
        ("NPC", "noun with both a preposition and a conjunction"),
    ]),
    ("Verbs", [
        ("V", "finite verb (main verb)"),
        ("VP", "verb with a prefixed preposition / subordinator (በ-, ለ-, ሲ-, እንደ-, ...)"),
        ("VC", "verb with an attached conjunction"),
        ("VPC", "verb with both a preposition and a conjunction"),
        ("VN", "verbal noun / infinitive (መ- forms, e.g. 'to do', 'doing')"),
        ("VREL", "relative verb (የ-/የሚ- forms: 'that/who ...')"),
        ("AUX", "auxiliary verb (ነው, ናቸው, ነበር ... after another verb or predicate)"),
    ]),
    ("Adjectives", [
        ("ADJ", "adjective (also titles such as አቶ in WIC)"),
        ("ADJP", "adjective with a preposition"),
        ("ADJC", "adjective with a conjunction"),
        ("ADJPC", "adjective with a preposition and a conjunction"),
    ]),
    ("Pronouns", [
        ("PRON", "pronoun"),
        ("PRONP", "pronoun with a preposition"),
        ("PRONC", "pronoun with a conjunction"),
        ("PRONPC", "pronoun with a preposition and a conjunction"),
    ]),
    ("Numerals", [
        ("NUMCR", "cardinal number (digits or words)"),
        ("NUMOR", "ordinal number (-ኛ)"),
        ("NUMP", "number with a preposition (e.g. በ6.8ሚሊየን)"),
        ("NUMC", "number with a conjunction"),
        ("NUMPC", "number with a preposition and a conjunction"),
    ]),
    ("Other", [
        ("PREP", "preposition / postposition written as a separate word (ላይ, ውስጥ, ጋር ...)"),
        ("PREPC", "preposition with an attached conjunction (rare)"),
        ("CONJ", "conjunction written as a separate word (እና, ግን, ወይም ...)"),
        ("ADV", "adverb"),
        ("INT", "interjection"),
        ("PUNC", "punctuation"),
        ("UNC", "unclassified (use only if no other tag fits)"),
    ]),
]

RULES = """## How to annotate

1. Work alone first: annotator A fills `annotator_A`, annotator B fills `annotator_B`,
   without looking at each other's tags or at the model's output.
2. Tag every row (one token per row; punctuation rows are PUNC). Use only the 31 tags
   below, spelled exactly as shown.
3. The suffix letters P and C on a tag mean that the word carries an attached
   **P**reposition and/or **C**onjunction. Tag the whole word as one token. For example,
   `በአዲስ` = NP or ADJP depending on the stem, and `መንግስትና` = NC.
4. Use the stem's word class first, then add P/C for the attached affixes.
5. When a tag depends on context (e.g. `ነው` AUX after a verb vs V as the main verb,
   `አዲስ` ADJ vs N in the name `አዲስ አበባ`), decide from the sentence.
6. After both are done, compare: for every row where A and B differ, agree on a tag and
   write it in `adjudicated` (copy the agreed tag into every row). Then run
   `python -m amhpos.gpac --evaluate`. It reports accuracy, macro F1 and Cohen's kappa
   for A vs B.
7. Write the annotators' names in the report (the specification asks who annotated
   the sample and how agreement was checked).
"""


def main():
    train = read_tsv(os.path.join(PROC, "train.tsv"))
    by_tag = collections.defaultdict(collections.Counter)
    for s in train:
        for w, t in s:
            by_tag[t][w] += 1
    total = sum(sum(c.values()) for c in by_tag.values())
    lines = ["# Annotation guidelines: manual POS tagging of the GPAC sample\n",
             "Tagset: the 31 WIC tags (ELRC tagset; Demeke & Getachew 2006). Examples are "
             "the most frequent words with each tag in the WIC training split.\n", RULES,
             "## Tagset\n"]
    for group, tags in DESC:
        lines.append(f"### {group}\n\n| Tag | Meaning | Share of WIC training tokens | Frequent examples |\n|---|---|---:|---|")
        for t, d in tags:
            n = sum(by_tag[t].values())
            ex = ", ".join(w for w, _ in by_tag[t].most_common(8))
            lines.append(f"| {t} | {d} | {100 * n / total:.2f}% | {ex} |")
        lines.append("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return OUT


if __name__ == "__main__":
    print(main())
