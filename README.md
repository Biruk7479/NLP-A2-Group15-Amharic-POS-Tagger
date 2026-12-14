# Amharic POS tagger — first-order HMM + Viterbi (NLP Assignment 2)

Supervised HMM part-of-speech tagger for Amharic, trained on the WIC corpus,
decoded with a from-scratch log-space Viterbi, applied to GPAC.
Only NumPy/pandas (data), Matplotlib/Seaborn (plots) and scikit-learn (metrics only) are used.
No HMM or tagging library is used.

## Setup

```bash
# Python 3.10+; any way of creating a venv works, e.g. with uv:
uv venv .venv && uv pip install -p .venv -r requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`data/raw/wic.vert.gz` comes from <https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz>.
The GPAC chunks are downloaded automatically by `amhpos.gpac` (HTTP range requests on the
public Google Drive file) and cached in `data/raw/gpac/`.

## Reproduce everything (one command)

```bash
.venv/bin/python run_all.py
```

This runs Task 1 → 2 → 3 → 5 → extensions → 6 → 7 in order with every seed fixed (42), writes
all tables, figures and models, scores the GPAC manual evaluation if the annotation sheet is
complete, and finally runs the 16 unit tests (the exit code is non-zero if a test fails).
Running it twice gives byte-identical outputs.

## Individual steps

| Task | Command | Output |
|---|---|---|
| 1 Preprocess + split | `python -m amhpos.preprocess` | `data/processed/{train,val,test}.tsv`, `outputs/task1/` |
| 2 Tune on validation, train, export π/A/B | `python -m amhpos.train` | `models/`, `outputs/task2/` |
| 3 Worked example, underflow, samples | `python -m amhpos.viterbi_demo [--sentence "..."]` | `outputs/task3/` |
| 4 Tagger (CLI) | `python -m amhpos.tag "መንግስት ድጋፍ አደረገ ።"` | stdout |
| 4 Tagger (file / interactive) | `python -m amhpos.tag --file demo/sentences.txt` / `python -m amhpos.tag` | stdout |
| 4 Tagger (GUI) | `python -m amhpos.tag --gui` then open <http://127.0.0.1:8000/> | browser |
| 5 Test evaluation + baseline | `python -m amhpos.evaluate` | `outputs/task5/` |
| 6 GPAC application | `python -m amhpos.gpac` | `outputs/task6/` |
| 6 GPAC manual evaluation | fill in `outputs/task6/manual_eval/annotation_sheet.tsv`, then `python -m amhpos.gpac --evaluate` | `outputs/task6/manual_eval/` |
| 7 Error-analysis evidence | `python -m amhpos.errors` | `outputs/task7/` |
| Extensions (validation grid) | `python -m amhpos.extensions` (add `--test` for the single final test run) | `outputs/extensions/` |
| Tagger with the best extension | `python -m amhpos.tag --extended [--gui]` | stdout / browser |
| Unit tests | `python -m unittest discover tests` | stdout |

Run the commands from this folder with the venv's Python (`.venv/bin/python -m ...`).
In the tagger output, `*` marks a word that is not in the training vocabulary and was
mapped to an `<UNK>` class.

## Code layout

```
amhpos/tokenizer.py     shared normalisation + tokenisation (used for WIC, user input and GPAC)
amhpos/preprocess.py    Task 1: vertical format -> sentences, article-level split, logs
amhpos/hmm.py           Task 2: counting, add-alpha smoothing, <UNK> handling, save/load
amhpos/viterbi.py       Task 3: initialise / recursion / terminate / backtrack (log space)
amhpos/viterbi_demo.py  Task 3: worked example (checked against a loop-by-loop hand version), underflow demo
amhpos/tag.py           Task 4: CLI + local web GUI
amhpos/metrics.py       Task 5: accuracy, P/R/F1, confusion matrix, baselines
amhpos/evaluate.py      Task 5: final test evaluation
amhpos/gpac.py          Task 6: GPAC sampling, tagging, manual-evaluation sheet and scoring
amhpos/errors.py        Task 7: error classification and examples
amhpos/guidelines.py    Task 6: annotation guidelines for the manual GPAC evaluation
amhpos/annotate_tool.py Task 6: offline click-to-tag page (annotate.html) for the two annotators
amhpos/extensions.py    optional extensions: affix unknown-word model, separate alpha_A/alpha_B, second-order HMM
tests/test_core.py      16 unit tests (estimation formulas, no cross-sentence counts, Viterbi vs brute force, ...)
run_all.py              one-command reproduction
```

## Preprocessing decisions (details and counts: `outputs/task1/preprocessing_log.md`)

- **Format.** WIC has one token per line (`word<TAB>tag<TAB>transliteration`) inside
  `<doc>` blocks, each with a `<title>` and a `<dateline/>` (metadata only). There is no
  sentence markup.
- **Sentences.** A sentence ends after a PUNC token `።`, `!`, `?` or `፧`. Each headline is one
  sentence. A new article always closes the open sentence, so no transition crosses
  a sentence or article boundary.
- **Malformed lines.**
  - 15 page-number lines with no tag (`1\t1`) were dropped.
  - 31 empty tokens were dropped.
  - 1 untagged `።` was fixed to PUNC.
  - 8 lines with stray cp1252 bytes were cleaned (C1 control characters removed or mapped).
- **Multi-word tokens.** 5,417 tokens such as `ኪሎ ሜትር` were split on whitespace, and every
  part keeps the original tag. This way WIC and raw input are tokenised by the same rule.
- **Glued punctuation.** 302 cases (e.g. `አስታውቀዋል።`) were split off as separate PUNC tokens.
  31 PUNC-tagged tokens that contain words were kept with their original tag.
- **Tagset.** The original 31 WIC tags are kept; no tags were merged.
- **Spelling normalisation.**
  - Homophone letters are mapped to the forms WIC uses: ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ, and ዓ/ኣ→አ.
    WIC never uses ሐ, ኀ, ሠ, ዐ or ፀ (0 occurrences), so this almost never changes WIC, but it
    maps GPAC and user text onto WIC's spelling.
  - `፡፡` → `።`, because GPAC writes the full stop this way.
- **Split.** Articles are shuffled with seed 42 and split 80/10/10: 852 / 106 / 107 articles,
  which gives 6,450 / 771 / 848 sentences and 165,172 / 19,718 / 21,829 tokens.

## Model selection (validation only)

The grid searched α ∈ {1, 0.1, 0.01, 0.001}, k ∈ {1, 2}, and three `<UNK>` schemes:
single `<UNK>`; prefix/suffix groups; and prefix × last character.
The selected setting is **α = 0.001, k = 1, fine `<UNK>` classes**, with
**84.8 % validation accuracy**. The single `<UNK>` from the spec gives 79.4 %.
Full grid: `outputs/task2/validation_grid.csv`.

## Results on the WIC test set (used once)

| System | Accuracy | Known | Unknown | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| Most-frequent-tag baseline | 81.6 % | 88.7 % | 27.4 % | 0.579 | 0.808 |
| Ablation: most-frequent-tag with the HMM's `<UNK>` classes | 84.7 % | 89.4 % | 60.8 % | 0.585 | 0.842 |
| **HMM + Viterbi** | **84.3 %** | 88.6 % | 62.4 % | **0.616** | 0.841 |

Optional extensions (selected on validation only, kept separate from the required model):
the second-order HMM with the affix unknown-word model reaches 87.4 % on validation and
**87.2 % on test** (one run, made after the main test evaluation; unknown words 77.5 %).
Details: `outputs/extensions/`.

GPAC application: 600 sampled sentences (9,288 tokens); **41.1 % of the tokens are unknown**
to the model, compared with 16.5 % on WIC test.

## Report and presentation

The technical report and the presentation are submitted separately and are not part of this
repository. Every number in them is read from the files in `outputs/`, which `run_all.py`
regenerates.

## GPAC manual evaluation (Task 6.5)

Twenty GPAC sentences (223 tokens) were tagged independently by two members of the group, using
`outputs/task6/manual_eval/annotate.html` (an offline page that never shows the model's tags) and
the tag descriptions in `annotation_guidelines.md`. Their exports are `tags_A.tsv` and `tags_B.tsv`.
The 11 disagreements were resolved by hand in the page's *Adjudicate* view, which produced
`annotation_sheet.tsv` (columns `annotator_A`, `annotator_B`, `adjudicated`).

```bash
python -m amhpos.gpac --evaluate   # writes manual_eval_report.md, _metrics.json, _per_tag.csv, _predictions.tsv
```

| | First-order HMM | Extension E3 |
|---|---|---|
| Accuracy (adjudicated gold, 223 tokens) | 72.2% | 81.2% |
| Macro F1 | 0.530 | 0.616 |

Agreement between the annotators: 95.1% raw, Cohen's kappa 0.944. 44% of the GPAC tokens are
unknown to the model, and 52 of its 62 errors fall on them.

For a live demo, run `python -m amhpos.tag --gui` and open http://127.0.0.1:8000 (inputs to try:
`demo/sentences.txt`).

## Team (Group 15)

| Member | Part |
|---|---|
| Abigiya Daniel | Task 1 preprocessing and the Task 3 worked example |
| Abiy Aragie | Task 4 integrated tagger, run script and README |
| Betretsion Aklilu | Task 5 evaluation and unit tests |
| Biruk Ayalew | Task 3 Viterbi decoder and Task 7 error analysis |
| Girma Enkuchile | Task 6 GPAC application, manual evaluation and extensions |
| Yeabsira Yibeltal | Task 2 HMM parameter estimation |
