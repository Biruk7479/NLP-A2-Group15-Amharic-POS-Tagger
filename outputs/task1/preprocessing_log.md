# WIC preprocessing log

Random seed for the article split: 42

Sentence boundaries: after every PUNC token in {።, !, ?, ፧}; the headline (<title>) is always one sentence; a new <doc> always closes the open sentence. No transition crosses these.

| Decision | Count | Examples |
|---|---:|---|
| multi-word token split on whitespace, every part keeps the original tag | 5417 | 'ስህፈት ቤት'; 'ኪሎ ሜትር'; 'ኪሎ ሜትር' |
| glued punctuation split off as a separate PUNC token | 302 | 'ወሎ፣'; 'ህገ - ወጥ'; 'ደቡብ፣' |
| kept as one token: PUNC-tagged token containing a word (annotation inconsistency, tag left unchanged) | 31 | '"ቦዲጋርድና" "'; 'ተዋቀረ ።'; 'ተፈጸመ።' |
| dropped: empty token (tag present, word missing) | 31 | '\tV\t'; '\tPUNC\t'; '\tPUNC\t' |
| dropped: line with missing tag column (page-number residue such as '1\t1') | 15 | '1 298\t1 298'; '1\t1'; '1\t1' |
| token normalised (NFC, C1 control chars U+0091/93/94/97 mapped, whitespace collapsed) | 14 | ('\x93', '"'); ('\x93', '"'); ('ከጎበ\x97ቸው', 'ከጎበቸው') |
| lines with invalid UTF-8 bytes (decoded with replacement; only the unused transliteration column was affected) | 8 | b'\xc2\x93\tPUNC\t\x93'; b'\xc2\x93\tPUNC\t\x93'; b'\xe1\x8a\xa8\xe1\x8c\x8e\xe1\x89\xa0\xc2\x97\xe1\x89\xb8\xe1\x8b\x8d\tVP\tkegobe\x97cew' |
| token with missing tag column fixed to PUNC (sentence-final mark) | 1 | '።\t::' |
