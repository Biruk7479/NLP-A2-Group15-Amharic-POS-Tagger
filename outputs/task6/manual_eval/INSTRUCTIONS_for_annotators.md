# Instructions for annotators: tagging 20 GPAC sentences

**Your job:** give every word in 20 short Amharic sentences one part-of-speech tag.
Two of us do this separately; then we compare and agree. Time: about 30–45 minutes.

## Rules

1. **Work alone.** Don't look at your partner's tags and don't discuss words until both of
   you are finished. The report measures how much two people agree on their own.
2. **Tag every word.** Punctuation is already tagged PUNC for you.
3. **Use only the 31 tags** in the page. If you're unsure, pick your best guess and move on.
   Disagreements get sorted out together afterwards. Use UNC only if nothing fits at all.
4. **Tag the whole word as written.** Don't split it. Prefixes and suffixes change the tag
   (see step 2 below).
5. **Read the whole sentence first.** Some words change tag depending on context.

## How to use the page

1. Open `annotate.html` in a browser (Chrome or Firefox). It works offline.
2. Click **Annotator A** or **Annotator B**, whichever you were given.
3. The current word has a green outline. Type its tag (e.g. `np`) and press **Enter**, or
   click the tag on the right. The page moves to the next word by itself.
4. Hover over any tag to see what it means and real examples.
5. **←/→** moves between words to fix something; **Next untagged word** finds anything
   you skipped. Your work saves automatically. Stay in the same browser until you finish.
6. When the top right says **223 / 223**, click **Download my tags** and send the file
   (`tags_A.tsv` or `tags_B.tsv`) to the group.

## How to choose a tag: three steps for every word

**Step 1. What is the core word?**

| If the core word is a… | base tag |
|---|---|
| noun (thing, person, place, name) | N |
| main verb | V |
| adjective | ADJ |
| pronoun (this, I, others…) | PRON |
| number | NUMCR (ordinals with -ኛ: NUMOR) |
| adverb (today, only, now…) | ADV |
| separate preposition (ላይ, ውስጥ, ጋር, ወደ, እስከ) | PREP |
| separate conjunction (እና, ግን, ወይም, ደግሞ) | CONJ |

**Step 2. What is attached to it?**

- A **preposition glued to the front** (በ-, ለ-, ከ-, የ-, እንደ-, ወደ-): add **P**.
  በኢትዮጵያ → NP, በከፍተኛ → ADJP, በአንድ → NUMP, በዚህ → PRONP
- **"and / also" glued to the end** (-ና, -ም): add **C**.
  ልማትና → NC, ሌሎችም → PRONC
- **Both**: add **PC**. የገንዘብና → NPC, በመሆኑም → NPC

**Step 3. Check the special verb tags:**

| Form | Tag | Examples |
|---|---|---|
| "that / who …" verbs (የ-, የሚ-, ያ- forms) | VREL | የሚገኙ, የተለያዩ, ያለው |
| verb with a preposition or "when/as" prefix (በ-, ሲ-, እንደ-) | VP | ሲሆን, እንደገለጹት, በተካሄደው |
| "to do / doing" (መ- / ማ- forms) | VN | መሆኑን, መስጠት, ማድረግ |
| ነው, ናቸው, ነበር after another word ("is / are / was") | AUX | … ነው ። |
| verb + -ና / -ም | VC | ሆኖም, አያይዘውም |

## WIC quirks (follow these, even if they feel odd)

- **Titles አቶ and ዶክተር are ADJ** (not N) before a name. ወይዘሮ is usually N.
- **Names are N:** person and place names are N. አዲስ አበባ → N N.
- **Multi-word names with a prefix: every part gets the prefixed tag.**
  በአዲስ አበባ → NP NP (not NP N). That is how WIC tags them.
- **አዲስ** meaning "new" is ADJ; as part of the name አዲስ አበባ it is N.
- **ነው** at the end of a sentence is almost always AUX.

## Example

ሃላፊው ገለጻ ሰጡ ። ("The official gave a briefing.")
→ ሃላፊው **N** · ገለጻ **N** · ሰጡ **V** · ። **PUNC**

## Afterwards (both together)

Open the page, click **Adjudicate**, load both files at once (hold Ctrl), and for every
listed disagreement agree on the right tag. Then click **Download annotation_sheet.tsv**
and send it to the group.
