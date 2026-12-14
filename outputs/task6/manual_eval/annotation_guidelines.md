# Annotation guidelines: manual POS tagging of the GPAC sample

Tagset: the 31 WIC tags (ELRC tagset; Demeke & Getachew 2006). Examples are the most frequent words with each tag in the WIC training split.

## How to annotate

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

## Tagset

### Nouns

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| N | noun (incl. names, place names, titles used as nouns) | 35.78% | ማእከል, ብር, ስራ, እንፎርሜሽን, ቤት, ልማት, አመት, ትምህርት |
| NP | noun with a prefixed preposition (በ-, ለ-, ከ-, የ- (genitive), እንደ-, ወደ- ...) | 16.84% | ለዋልታ, የኢትዮጵያ, የልማት, የክልሉ, በክልሉ, የስራ, በኢትዮጵያ, የትምህርት |
| NC | noun with an attached conjunction (-ና 'and', -ም 'also') | 2.28% | መከላከልና, ልማትና, ድርጅቶችና, መከላከያና, ግንባታና, ሰራተኛና, መሆኑንና, ትናትና |
| NPC | noun with both a preposition and a conjunction | 1.19% | በመሆኑም, የገንዘብና, የንግድና, በተጨማሪም, በኢትዮጵያና, የልማትና, የቴክኒክና, የዞንና |

### Verbs

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| V | finite verb (main verb) | 6.08% | አስታወቀ, ገልጸዋል, ዘግቧል, አስታውቀዋል, ተናግረዋል, አስረድተዋል, አመልክተዋል, ተቁመዋል |
| VP | verb with a prefixed preposition / subordinator (በ-, ለ-, ሲ-, እንደ-, ...) | 7.57% | እንደገለጹት, ሲሆን, በተካሄደው, እንደሆነ, በተለያዩ, ባለፉት, ባለፈው, እንደሚገኝ |
| VC | verb with an attached conjunction | 0.09% | አያይዘውም, ሆኖም, ይሁንና, አያይዞም, ያላቸውና, ሆነውና, ገምግመውና, መመልከቱንና |
| VPC | verb with both a preposition and a conjunction | 0.41% | ቢሆንም, እንደሆነም, ያላቸውና, እንደሆነና, በተዘጋጀውና, እንዳለውና, እንደሚገኙና, ቢኖርበትም |
| VN | verbal noun / infinitive (መ- forms, e.g. 'to do', 'doing') | 2.49% | መሆኑን, መሆናቸውን, መስጠት, መግለጻቸውን, መከላከል, መጀመሩን, መሆኑ, ማድረግ |
| VREL | relative verb (የ-/የሚ- forms: 'that/who ...') | 3.60% | የተለያዩ, ያለው, ያልሆኑ, የሚገኙ, የሚያስችል, የጠቆሙት, የገለጹት, ያላቸው |
| AUX | auxiliary verb (ነው, ናቸው, ነበር ... after another verb or predicate) | 0.48% | ነው, ናቸው, ሲሆን, ነበር, ሆነ, የነበረው, መሆኑን, በመሆኑ |

### Adjectives

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| ADJ | adjective (also titles such as አቶ in WIC) | 4.49% | አቶ, ከፍተኛ, ዶክተር, መንግስታዊ, ዋና, ልዩ, ብሄራዊ, ተግባራዊ |
| ADJP | adjective with a preposition | 1.14% | በሙሉ, በከፍተኛ, በአዲሱ, በአዲስ, በቀጣይ, በመጪው, አቀፍ, የብሄራዊ |
| ADJC | adjective with a conjunction | 0.11% | መንግስታዊና, ማሀበራዊና, እኮኖሚያዊና, ነጻና, መደበኛና, ከባድና, ባህላዊና, ውስጥና |
| ADJPC | adjective with a preposition and a conjunction | 0.05% | የጥቃቅንና, በሌሎችም, በቀጣይም, በጥቃቅንና, የከባድና, በጥራትና, የአጭርና, የማሀበራዊና |

### Pronouns

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| PRON | pronoun | 0.49% | ሌሎች, ይህ, አንዳንድ, ይኸው, ይህም, ከዚህ, ሁሉ, ይህን |
| PRONP | pronoun with a preposition | 0.73% | እንዲሁም, ከዚህ, በዚሁ, በዚህም, በበኩላቸው, በዚህ, በሁሉም, በሌላ |
| PRONC | pronoun with a conjunction | 0.03% | ይህም, ሌሎችም, ይሁንና, ሌሎችንም, ራሳቸውንና, ሁሉንም, ሁሉም, አንተም |
| PRONPC | pronoun with a preposition and a conjunction | 0.04% | በዚህም, እንዲሁም, ለዚህም, በሁሉም, ከሁሉም, በራሳቸውና, ሌሎችም, ኢንዲሁም |

### Numerals

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| NUMCR | cardinal number (digits or words) | 3.13% | ሺ, ሚሊየን, አንድ, 8, ሁለት, ሶስት, 2, 5 |
| NUMOR | ordinal number (-ኛ) | 0.13% | 2ኛ, 3ኛ, 4ኛ, ሁለተኛ, 12ኛ, ሁለተኛው, 1ኛ, አንደኛ |
| NUMP | number with a preposition (e.g. በ6.8ሚሊየን) | 1.39% | ሺ, በመቶ, ሚሊየን, ለአንድ, በአንድ, የአንድ, በሁለት, ከአንድ |
| NUMC | number with a conjunction | 0.01% | አንድም, 10, ከመቶ, 781, አምስትና, 64ና, 6ኛና, ሁለቱም |
| NUMPC | number with a preposition and a conjunction | 0.02% | በሁለቱም, የሁለቱም, በመቶና, እና, በ1988, በሁለት, ለ10, በአምስቱም |

### Other

| Tag | Meaning | Share of WIC training tokens | Frequent examples |
|---|---|---:|---|
| PREP | preposition / postposition written as a separate word (ላይ, ውስጥ, ጋር ...) | 2.66% | ላይ, ወደ, ጋር, ውስጥ, እስከ, መካከል, በላይ, እንደ |
| PREPC | preposition with an attached conjunction (rare) | 0.00% | ውስጥና, ላይም, በኋላም, ውስጥም |
| CONJ | conjunction written as a separate word (እና, ግን, ወይም ...) | 0.67% | እና, ግን, ደግሞ, በመሆኑም, ኢና, ና, ወይም, እንጂ |
| ADV | adverb | 1.17% | ዛሬ, ትናንት, በተለይም, ብቻ, በተለይ, ሰሞኑን, ዘንድሮ, አሁን |
| INT | interjection | 0.00% | መካከል, እግጅ |
| PUNC | punctuation | 6.83% | ።, ፣, ፤, ", -, /, !, ፡ |
| UNC | unclassified (use only if no other tag fits) | 0.08% | ያህል, በተለይም, ብቻ, አቶ, መካከል, መሰል, ያህሉ, ነጥብ |

