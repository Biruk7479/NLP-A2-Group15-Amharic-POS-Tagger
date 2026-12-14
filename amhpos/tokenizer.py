"""Shared tokenisation / normalisation rules.

The SAME functions are used for (a) cleaning WIC tokens in Task 1, (b) tokenising
raw sentences in the tagger (Task 4) and (c) tokenising GPAC (Task 6), so that the
model always sees text produced by one set of rules.
"""
import re
import unicodedata

# Ethiopic + ASCII punctuation that is split off as its own token.
# ።  full stop, ፡ word separator, ፣ comma, ፤ semicolon, ፥ colon, ፦ preface colon, ፧ question mark,
# ፨ paragraph separator, plus ASCII/typographic quotes and brackets.
SPLIT_PUNCT = "።፡፣፤፥፦፧፨!?\"“”«»‘’(),;"
SENT_FINAL = {"።", "!", "?", "፧"}

# Windows-1252 smart quotes / dashes that survived as C1 control characters
# (e.g. U+0093) in the WIC file, mapped to plain characters or removed.
_C1_MAP = {
    "\u0091": "", "\u0092": "", "\u0097": "", "\u0096": "",
    "\u0093": '"', "\u0094": '"',
}
_C1_RE = re.compile("[" + "".join(_C1_MAP) + "]")
_DOUBLE_SEP_RE = re.compile("፡\\s*፡")

# Homophone normalisation: Amharic has letters that are pronounced alike and
# used interchangeably (ሐ/ኀ -> ሀ, ሠ -> ሰ, ዐ -> አ, ፀ -> ጸ). WIC was produced from a
# Latin transliteration and contains ONLY the target forms (0 occurrences of the
# others in the training set), so this is a no-op on WIC but maps real-world text
# (GPAC, user input) onto WIC's spelling conventions.
_HOMOPHONE_BASES = [
    ("ሐ", "ሀ"), ("ኀ", "ሀ"), ("ሠ", "ሰ"), ("ዐ", "አ"), ("ፀ", "ጸ"),
]


def _build_homophone_table():
    table = {}
    for src, dst in _HOMOPHONE_BASES:
        s, d = ord(src), ord(dst)
        for k in range(7):  # the seven vowel orders of a consonant row
            table[s + k] = d + k
    # WIC writes the glottal 'a' as አ (e.g. አመት for ዓመት/ኣመት): ዓ and ኣ -> አ
    table[ord("ዓ")] = ord("አ")
    table[ord("ኣ")] = ord("አ")
    return table


_HOMOPHONE_TABLE = _build_homophone_table()


def normalise(text: str, homophones: bool = True) -> str:
    """Unicode NFC, drop C1 artefacts, map homophone letters, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = _C1_RE.sub(lambda m: _C1_MAP[m.group(0)], text)
    # many web texts (e.g. GPAC) write the full stop as two word separators ፡፡
    text = _DOUBLE_SEP_RE.sub("።", text)
    if homophones:
        text = text.translate(_HOMOPHONE_TABLE)
    return re.sub(r"\s+", " ", text).strip()


_SPLIT_RE = re.compile("([" + re.escape(SPLIT_PUNCT) + "])")


def tokenise(text: str, homophones: bool = True) -> list:
    """Whitespace tokenisation with the punctuation in SPLIT_PUNCT split off.

    Hyphens, slashes and dots stay attached (WIC keeps e.g. 'ስነ-', '251/', '6.8').
    """
    text = normalise(text, homophones)
    out = []
    for chunk in text.split(" "):
        for piece in _SPLIT_RE.split(chunk):
            if piece:
                out.append(piece)
    return out


def is_punct(token: str) -> bool:
    return all(ch in SPLIT_PUNCT or unicodedata.category(ch).startswith("P")
               for ch in token)


def split_sentences(tokens: list) -> list:
    """Split a token list into sentences after each sentence-final mark."""
    sents, cur = [], []
    for t in tokens:
        cur.append(t)
        if t in SENT_FINAL:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents
