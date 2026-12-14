# GPAC application (automatic tagging, no gold labels)

Source: GPAC.txt (1,063,098,071 bytes, one line, Google Drive id 1jEOAORylTBAiNKes_JerD6gFF7cnLFyr).
Selection: 25 byte ranges of 200,000 bytes at random offsets (seed 42) spread over the whole file; each chunk is normalised and tokenised with the Task 1 rules (incl. ፡፡ -> ።), split after ። ! ? ፧, and the cut-off first/last sentence of every chunk is dropped. From the filtered pool 600 sentences are sampled (seed 42).

| Step | Count |
|---|---:|
| sentences segmented | 25702 |
| rejected: length outside 5-40 tokens | 3050 |
| rejected: < 80% of words in Ethiopic script | 183 |
| rejected: duplicate | 140 |
| candidate pool | 22329 |

**Tokens tagged:** 9288  
**Unknown to the model (mapped to <UNK>):** 3816 (41.1%)

Most frequent unknown words: ? (43), ( (21), ) (21), አ (16), እኔ (12), ይሄ (8), ስርአት (8), ብዬ (8), ለምን (8), እንዲህ (7), ብለን (7), እናም (7), እነሱ (6), እኮ (6), ማን (6), ሺህ (5), ምክንያቱም (5), የለውም (5), ትንሽ (5), አስተዋጽኦ (5), እዚህ (5), አንቀጽ (5), አንዴ (5), እናንተ (4), አይቀርም (4)

Predicted tag distribution: N 32.8%, NP 13.1%, PUNC 10.1%, V 8.3%, VP 8.2%, VREL 4.1%, PREP 3.6%, ADJ 3.3%, NC 2.2%, AUX 2.1%, PRON 2.0%, VN 1.8%, NUMCR 1.6%, CONJ 1.5%, ADV 1.1%, PRONP 0.9%, NPC 0.8%, NUMP 0.8%, ADJP 0.6%, NUMOR 0.3%, UNC 0.2%, VPC 0.2%, VC 0.1%, ADJC 0.1%, PRONPC 0.1%, PRONC 0.1%, NUMPC 0.0%, ADJPC 0.0%, NUMC 0.0%, PREPC 0.0%
