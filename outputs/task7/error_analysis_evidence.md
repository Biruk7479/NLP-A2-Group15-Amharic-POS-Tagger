# Error analysis - evidence

WIC test: 3434 errors out of 21829 tokens.

| cause | errors | share |
|---|---:|---:|
| ambiguous known word (context-dependent tag) | 1826 | 53.2% |
| unknown word (morphology / OOV) | 1355 | 39.5% |
| known unambiguous word overruled by context (first-order / smoothing) | 219 | 6.4% |
| rare gold tag (< 300 training tokens) | 34 | 1.0% |

## WIC test examples (marked token in **bold**; gold -> predicted)

### ambiguous known word (context-dependent tag)

- የኤርትራ ሉክ ግን ከሀገሩ ደህንነት ጋር የተያያዘ **በመሆኑ** እንደማያሳውቅ ለአዛዡ መግለጹ ተመልክቷል ።
  - word **በመሆኑ**: gold **CONJ**, predicted **NP** (previous predicted tag NUMC); training tags of this word: {'NP': 114, 'VP': 31, 'AUX': 10, 'CONJ': 3}; training count of gold tag: 1114
  - full: የኤርትራ/NP ሉክ/N ግን/CONJ ከሀገሩ/NP ደህንነት/N ጋር/PREP የተያያዘ/VREL→NUMC በመሆኑ/CONJ→NP እንደማያሳውቅ/VP ለአዛዡ/NP→V መግለጹ/VN ተመልክቷል/V ።/PUNC

- ከሰልጠኞቹ ሰባቱ በፐብሊክ ነርሲንግነት ሲሆን ፤ 13ቱ በክሊኒካል ነርስነት መሰልጠናቸው በምረቃው **ስነ-** ስራት ላይ ተገልጿል ።
  - word **ስነ-**: gold **N**, predicted **NC** (previous predicted tag NP); training tags of this word: {'N': 6, 'NC': 4, 'PUNC': 4, 'NPC': 1}; training count of gold tag: 59094
  - full: ከሰልጠኞቹ/NP ሰባቱ/NUMCR በፐብሊክ/NP ነርሲንግነት/N ሲሆን/VP→V ፤/PUNC 13ቱ/NUMCR በክሊኒካል/ADJP→NP ነርስነት/N መሰልጠናቸው/VN→VP በምረቃው/NP ስነ-/N→NC ስራት/N ላይ/PREP ተገልጿል/V ።/PUNC

- ስልጠናው ትናንት እና **ከትናንት** በስቲያ በወረራው ስር በነበሩ የታህታይ አዲያቦ ፣ መረብለ ትግራይና በክልሉ ሰራተኛና ማሀበራዊ ጉዳይ ቢሮ ትብብር ነው ።
  - word **ከትናንት**: gold **NP**, predicted **ADV** (previous predicted tag CONJ); training tags of this word: {'NP': 9, 'ADV': 2, 'V': 1}; training count of gold tag: 27819
  - full: ስልጠናው/N ትናንት/ADV እና/CONJ ከትናንት/NP→ADV በስቲያ/ADV በወረራው/NP ስር/PREP በነበሩ/VP የታህታይ/N→NP አዲያቦ/N ፣/PUNC መረብለ/N→NC ትግራይና/NC በክልሉ/NP ሰራተኛና/NC ማሀበራዊ/ADJ ጉዳይ/N ቢሮ/N ትብብር/N ነው/AUX ።/PUNC

### unknown word (morphology / OOV)

- ባለፉት 2 አመታትም ከ10 ሚሊየን ብር በላይ የተገነቡ ከ144ሺ በላይ ነዋሪዎችን ተጠቃሚ **ያደረጉና** ፕሮጀክቶች አገልግሎት በመስጠት ላይ መሆናቸውን ከሃላፊው ገለጻ ለመረዳት ተችሏል ።
  - word **ያደረጉና**: gold **VPC**, predicted **NC** (previous predicted tag N); training tags of this word: never seen; training count of gold tag: 673
  - full: ባለፉት/VP→ADV 2/NUMCR አመታትም/NC→N ከ10/NUMP ሚሊየን/NUMP ብር/N በላይ/NP→PREP የተገነቡ/VREL ከ144ሺ/NUMP በላይ/NP→PREP ነዋሪዎችን/N ተጠቃሚ/N ያደረጉና/VPC→NC ፕሮጀክቶች/N አገልግሎት/N በመስጠት/NP ላይ/PREP መሆናቸውን/VN ከሃላፊው/NP ገለጻ/N ለመረዳት/NP→VP ተችሏል/V ።/PUNC

- ኢኒስቲትዮቱን ለማጠናከር **የ64ሚሊየን** ብር ኮንትራት ስምምነት ተፈረመ ።
  - word **የ64ሚሊየን**: gold **NUMP**, predicted **NUMCR** (previous predicted tag NP); training tags of this word: never seen; training count of gold tag: 2290
  - full: ኢኒስቲትዮቱን/N ለማጠናከር/NP የ64ሚሊየን/NUMP→NUMCR ብር/N ኮንትራት/N ስምምነት/N ተፈረመ/V ።/PUNC

- ስልጠናው ትናንት እና ከትናንት በስቲያ በወረራው ስር በነበሩ **የታህታይ** አዲያቦ ፣ መረብለ ትግራይና በክልሉ ሰራተኛና ማሀበራዊ ጉዳይ ቢሮ ትብብር ነው ።
  - word **የታህታይ**: gold **N**, predicted **NP** (previous predicted tag VP); training tags of this word: never seen; training count of gold tag: 59094
  - full: ስልጠናው/N ትናንት/ADV እና/CONJ ከትናንት/NP→ADV በስቲያ/ADV በወረራው/NP ስር/PREP በነበሩ/VP የታህታይ/N→NP አዲያቦ/N ፣/PUNC መረብለ/N→NC ትግራይና/NC በክልሉ/NP ሰራተኛና/NC ማሀበራዊ/ADJ ጉዳይ/N ቢሮ/N ትብብር/N ነው/AUX ።/PUNC

### known unambiguous word overruled by context (first-order / smoothing)

- በኦሮሚያ የከፍተኛ ትምህርት ማዘጋጃና ቴክኒና ሙያ ትምህርት ተጀመረ ከምስራቅ ሸዋ በስተቀር በ11ዱ ዞኖች **የተሳካ** ነው ።
  - word **የተሳካ**: gold **V**, predicted **VREL** (previous predicted tag N); training tags of this word: {'VREL': 4}; training count of gold tag: 10049
  - full: በኦሮሚያ/NP የከፍተኛ/ADJP ትምህርት/N ማዘጋጃና/NC ቴክኒና/NC ሙያ/N ትምህርት/N ተጀመረ/V ከምስራቅ/NP ሸዋ/N በስተቀር/PREP በ11ዱ/NUMP→NUMCR ዞኖች/N የተሳካ/V→VREL ነው/AUX ።/PUNC

- አምባሲው ለሀገሪቱ ፕሬዚዳንት እሳያስ አፈወርቂ ደብዳቤ በመጻፍ ስለ ሰራተኞቹ ጉዳይ ቢጠይቅም አንድም የኤምባሲው ዲፕሎማት እንዲጎበኛቸው አለመፈቀዱና ፍርድ **ቤትም** እንዳልቀረቡ ዘገባው አመልክቷል ።
  - word **ቤትም**: gold **N**, predicted **NC** (previous predicted tag N); training tags of this word: {'NC': 3}; training count of gold tag: 59094
  - full: አምባሲው/N ለሀገሪቱ/NP ፕሬዚዳንት/N እሳያስ/N አፈወርቂ/N ደብዳቤ/N በመጻፍ/VP→NP ስለ/PREP ሰራተኞቹ/N ጉዳይ/N ቢጠይቅም/VP→VPC አንድም/PRON የኤምባሲው/NP ዲፕሎማት/N እንዲጎበኛቸው/VREL→VP አለመፈቀዱና/V→NC ፍርድ/N ቤትም/N→NC እንዳልቀረቡ/VREL→N ዘገባው/VP→N አመልክቷል/V ።/PUNC

- በመሆኑም የወጣት ዴሞክራሲያዊ ማሀበራት ከምን **ጊዜውም** በበለጠ ተደራጅተው በልማትም ሆነ በሁሉም መስክ ከመንግስት ጎን እንዲሰለፉ አስተባባሪው ትሪ አቅርቧል ።
  - word **ጊዜውም**: gold **ADV**, predicted **N** (previous predicted tag PRON); training tags of this word: {'N': 2}; training count of gold tag: 1930
  - full: በመሆኑም/CONJ የወጣት/NP ዴሞክራሲያዊ/ADJ ማሀበራት/N ከምን/ADV→PRON ጊዜውም/ADV→N በበለጠ/ADV→VP ተደራጅተው/VP→V በልማትም/NPC→NP ሆነ/N→CONJ በሁሉም/ADJ→PRONP መስክ/N ከመንግስት/NP ጎን/N→PREP እንዲሰለፉ/VP አስተባባሪው/N ትሪ/N አቅርቧል/V ።/PUNC

### rare gold tag (< 300 training tokens)

- በኢትዮጵያ የአራት ቀናት ቆይታቸውን ዛሬ የሚያጠናቅቁት ጄሪ ሮውሊንግስ **አክለውም** መገናኛ ብዙሃን ሀብረተሰቡ ራሱን ከበሽታው እንዲከላከልና በፈቃደኝነት የኤች አይቪ ኤድስ ምርመራ እንዲያደርግ መቀስቀስ እንደሚጠበቅባቸው አስረድተዋል ።
  - word **አክለውም**: gold **VC**, predicted **VP** (previous predicted tag N); training tags of this word: {'V': 1, 'ADV': 1, 'VP': 1}; training count of gold tag: 154
  - full: በኢትዮጵያ/NP የአራት/NUMP ቀናት/N ቆይታቸውን/N ዛሬ/ADV የሚያጠናቅቁት/VREL ጄሪ/N→ADJ ሮውሊንግስ/N አክለውም/VC→VP መገናኛ/VN→N ብዙሃን/N ሀብረተሰቡ/N ራሱን/PRON ከበሽታው/NP እንዲከላከልና/VPC→NC በፈቃደኝነት/NP የኤች/NP አይቪ/NP ኤድስ/N ምርመራ/VN→N እንዲያደርግ/VP መቀስቀስ/VN→N እንደሚጠበቅባቸው/VP አስረድተዋል/V ።/PUNC

- ትምህርቱ ዘንድሮ 10ሺ ለሚጠጉ ተማሪዎች እንደሚሰጥ ተቁመው ፤ ደረጃ በደረጃም ለ9ኛ እና **10ኛ** ክፍል ተማሪዎች እንደሚሰጥ አስታውቀዋል ።
  - word **10ኛ**: gold **NUMC**, predicted **NUMOR** (previous predicted tag CONJ); training tags of this word: {'NUMOR': 3}; training count of gold tag: 20
  - full: ትምህርቱ/N ዘንድሮ/ADV 10ሺ/NUMCR ለሚጠጉ/VP ተማሪዎች/N እንደሚሰጥ/VP ተቁመው/V ፤/PUNC ደረጃ/N በደረጃም/NP ለ9ኛ/NUMP→NUMCR እና/NUMP→CONJ 10ኛ/NUMC→NUMOR ክፍል/N ተማሪዎች/N እንደሚሰጥ/VP አስታውቀዋል/V ።/PUNC

- የደቡብ ዩኒቨርስቲ አዲስ የተከፈቱትን **10** አዳዲስ የትምህርት ፕሮግራሞች ቸምሮ ከ1ሺ 200 በላይ የተማሪዎችን ተቀብሎ እንደሚያስተምርና ለዚህም 30 ሚሊየን ብር የሚጠጋ በጀት እንደተመደበለት ለማወቅ ተችሏል ።
  - word **10**: gold **NUMPC**, predicted **NUMCR** (previous predicted tag VREL); training tags of this word: {'NUMCR': 86, 'NUMP': 3, 'NUMC': 1, 'PUNC': 1}; training count of gold tag: 39
  - full: የደቡብ/ADJP→NP ዩኒቨርስቲ/N አዲስ/ADJ→N የተከፈቱትን/VP→VREL 10/NUMPC→NUMCR አዳዲስ/ADJ የትምህርት/NP ፕሮግራሞች/N ቸምሮ/V ከ1ሺ/NUMP 200/NUMP በላይ/PREP የተማሪዎችን/NP→N ተቀብሎ/V እንደሚያስተምርና/VPC ለዚህም/PRON 30/NUMCR ሚሊየን/NUMCR ብር/N የሚጠጋ/VP→VREL በጀት/N እንደተመደበለት/VP ለማወቅ/NP ተችሏል/V ።/PUNC


## Most frequent errors on ambiguous known words

```
 word  gold  pred  errors                        training tags
  የውጭ   ADJ    NP      27    {'NP': 120, 'ADJP': 14, 'ADJ': 8}
ለመረዳት    NP    VP      15      {'NP': 98, 'VP': 21, 'VREL': 1}
  ሲሆን    VP   AUX      13       {'VP': 165, 'AUX': 20, 'V': 9}
   ቤቱ    NP     N      12       {'N': 249, 'NP': 119, 'VP': 2}
 ሚሊየን     N NUMCR      12 {'NUMCR': 314, 'N': 165, 'NUMP': 80}
  በላይ    NP  PREP      11   {'PREP': 204, 'NP': 79, 'ADJ': 17}
   አይ    NP     N      10        {'N': 33, 'NP': 28, 'NPC': 1}
 ሚሊየን  NUMP NUMCR      10 {'NUMCR': 314, 'N': 165, 'NUMP': 80}
    ሺ NUMCR  NUMP       9 {'NUMCR': 428, 'NUMP': 107, 'N': 61}
  ሃገር    NP     N       9                  {'N': 12, 'ADJ': 3}
  ኤድስ    NP     N       9       {'N': 87, 'NP': 48, 'ADJP': 4}
 በአሁኑ   ADV    NP       8    {'NP': 88, 'ADV': 20, 'PRONP': 4}
  አቀፍ     N   ADJ       8       {'ADJ': 61, 'N': 55, 'NP': 32}
   መቶ     N NUMCR       8    {'NUMCR': 28, 'N': 16, 'NUMP': 6}
  ገለጻ     V     N       8                  {'N': 182, 'V': 54}
```


## Smoothing (validation, from Task 2)

```
 alpha  k    unk  val_accuracy  val_known_acc  val_unknown_acc  val_unknown_rate  val_macro_f1
 1.000  1 single        0.7626         0.8574           0.2957            0.1688        0.4416
 1.000  1 groups        0.8118         0.8547           0.6007            0.1688        0.4739
 1.000  1   fine        0.8134         0.8549           0.6088            0.1688        0.4783
 1.000  2 single        0.7552         0.8720           0.2968            0.2030        0.4462
 1.000  2 groups        0.8149         0.8702           0.5978            0.2030        0.4846
 1.000  2   fine        0.8175         0.8689           0.6158            0.2030        0.4884
 0.100  1 single        0.7917         0.8904           0.3059            0.1688        0.5241
 0.100  1 groups        0.8422         0.8892           0.6109            0.1688        0.5567
 0.100  1   fine        0.8462         0.8895           0.6328            0.1688        0.5595
 0.100  2 single        0.7769         0.8962           0.3085            0.2030        0.5208
 0.100  2 groups        0.8359         0.8939           0.6083            0.2030        0.5562
 0.100  2   fine        0.8427         0.8943           0.6400            0.2030        0.5612
 0.010  1 single        0.7940         0.8930           0.3065            0.1688        0.5474
 0.010  1 groups        0.8448         0.8921           0.6118            0.1688        0.5851
 0.010  1   fine        0.8477         0.8921           0.6286            0.1688        0.5838
 0.010  2 single        0.7784         0.8975           0.3108            0.2030        0.5379
 0.010  2 groups        0.8377         0.8962           0.6078            0.2030        0.5774
 0.010  2   fine        0.8440         0.8965           0.6378            0.2030        0.5789
 0.001  1 single        0.7935         0.8926           0.3056            0.1688        0.5686
 0.001  1 groups        0.8449         0.8919           0.6136            0.1688        0.6063
 0.001  1   fine        0.8478         0.8920           0.6298            0.1688        0.6043
 0.001  2 single        0.7784         0.8971           0.3123            0.2030        0.5665
 0.001  2 groups        0.8378         0.8963           0.6080            0.2030        0.6132
 0.001  2   fine        0.8442         0.8967           0.6380            0.2030        0.6101
```


## GPAC (automatic output, no gold)

Unknown-token rate GPAC: 41.1% vs WIC test: 16.5%.

Predicted tags of GPAC unknown words: N 37.7%, NP 18.3%, VP 12.6%, V 11.3%, NC 4.7%, VREL 4.1%, PUNC 2.4%, NPC 1.7%


### GPAC manual sample errors (62 of 223 tokens)

- sentence 12: **በራሳችንም** gold PRONPC -> predicted NP
- sentence 12: **አዳራሹ** gold N -> predicted VP
- sentence 12: **ዘግየት** gold ADV -> predicted N
- sentence 12: **ብለን** gold V -> predicted VN
- sentence 12: **ብንደርስም** gold VPC -> predicted V
- sentence 23: **ምክንያቱም** gold NC -> predicted N
- sentence 23: **በሚደረግበት** gold VP -> predicted NP
- sentence 23: **እያሰራ** gold V -> predicted VP
- sentence 23: **ማለት** gold VN -> predicted V
- sentence 65: **ለመናገር** gold VP -> predicted NP
- sentence 65: **ሺህ** gold NUMCR -> predicted N
- sentence 65: **ቢጻፍም** gold VPC -> predicted N
- sentence 65: **እህ** gold INT -> predicted N
- sentence 65: **ብዬ** gold V -> predicted N
- sentence 94: **ገብተን** gold V -> predicted N
