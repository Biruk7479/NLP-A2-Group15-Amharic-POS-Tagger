# Worked Viterbi example (hand-checkable)

Sentence: **ሃላፊው ገለጻ ሰጡ ።** ("The official gave a briefing.")  
Tokens: ሃላፊው | ገለጻ | ሰጡ | ።

To keep every number checkable by hand, the trained model (alpha=0.001) is restricted to the 4 tags **N, NP, V, PUNC**: pi and A are re-estimated from the same training counts over these tags only (add-alpha, |T|=4); B(t, w) is the trained emission probability. The full 31-tag trace of the same sentence is in `worked_example.md` and gives the same tag sequence.

## 1. Parameters

### Initial probabilities pi(t)

| tag | count | pi(t) | log pi(t) |
|---|---|---|---|
| N | 1293 | 0.2980 | -1.2107 |
| NP | 2954 | 0.6808 | -0.3845 |
| V | 30 | 0.0069 | -4.9742 |
| PUNC | 62 | 0.0143 | -4.2482 |

### Transition probabilities A(t' -> t) (row = previous tag t')

| t' \ t | N | NP | V | PUNC |
|---|---|---|---|---|
| N | 0.5311 | 0.2538 | 0.1430 | 0.0722 |
| NP | 0.7339 | 0.1891 | 0.0385 | 0.0385 |
| V | 0.0594 | 0.0780 | 0.0523 | 0.8104 |
| PUNC | 0.4699 | 0.5152 | 0.0083 | 0.0066 |

log A:

| t' \ t | N | NP | V | PUNC |
|---|---|---|---|---|
| N | -0.633 | -1.371 | -1.945 | -2.629 |
| NP | -0.309 | -1.666 | -3.258 | -3.257 |
| V | -2.824 | -2.552 | -2.951 | -0.210 |
| PUNC | -0.755 | -0.663 | -4.792 | -5.026 |

### Emission probabilities B(t, w)

| tag | 1:ሃላፊው | 2:ገለጻ | 3:ሰጡ | 4:። |
|---|---|---|---|---|
| N | 4.365e-03 | 3.079e-03 | 1.692e-08 | 1.692e-08 |
| NP | 3.597e-05 | 3.593e-08 | 3.593e-08 | 3.593e-08 |
| V | 9.938e-08 | 5.367e-03 | 1.989e-04 | 1.989e-04 |
| PUNC | 8.855e-08 | 8.855e-08 | 8.855e-08 | 5.694e-01 |

log B:

| tag | 1:ሃላፊው | 2:ገለጻ | 3:ሰጡ | 4:። |
|---|---|---|---|---|
| N | -5.434 | -5.783 | -17.895 | -17.895 |
| NP | -10.233 | -17.142 | -17.142 | -17.142 |
| V | -16.124 | -5.228 | -8.523 | -8.523 |
| PUNC | -16.240 | -16.240 | -16.240 | -0.563 |

## 2. Initialisation (word 1 = ሃላፊው)

V_1(t) = log pi(t) + log B(t, w_1)

| tag | log pi(t) | + log B(t, w_1) | = V_1(t) |
|---|---|---|---|
| N | -1.211 | -5.434 | **-6.645** |
| NP | -0.384 | -10.233 | **-10.617** |
| V | -4.974 | -16.124 | **-21.098** |
| PUNC | -4.248 | -16.240 | **-20.488** |

## 3. Recursion

V_i(t) = max over t' of [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i); the maximising t' is stored as bp_i(t).

### Step i = 2 (word ገለጻ)

| t | from N | from NP | from V | from PUNC | max -> bp | + log B | = V_2 (t) |
|---|---|---|---|---|---|---|---|
| N | **-7.278** | -10.927 | -23.922 | -21.243 | -7.278 -> N | -5.783 | **-13.061** |
| NP | **-8.016** | -12.283 | -23.650 | -21.151 | -8.016 -> N | -17.142 | **-25.158** |
| V | **-8.590** | -13.876 | -24.049 | -25.280 | -8.590 -> N | -5.228 | **-13.817** |
| PUNC | **-9.274** | -13.874 | -21.309 | -25.514 | -9.274 -> N | -16.240 | **-25.513** |

(each 'from t'' cell is V_{i-1}(t') + log A(t' -> t))

### Step i = 3 (word ሰጡ)

| t | from N | from NP | from V | from PUNC | max -> bp | + log B | = V_3 (t) |
|---|---|---|---|---|---|---|---|
| N | **-13.694** | -25.467 | -16.641 | -26.268 | -13.694 -> N | -17.895 | **-31.588** |
| NP | **-14.432** | -26.823 | -16.369 | -26.176 | -14.432 -> N | -17.142 | **-31.574** |
| V | **-15.006** | -28.416 | -16.768 | -30.306 | -15.006 -> N | -8.523 | **-23.529** |
| PUNC | -15.689 | -28.415 | **-14.028** | -30.539 | -14.028 -> V | -16.240 | **-30.267** |

(each 'from t'' cell is V_{i-1}(t') + log A(t' -> t))

### Step i = 4 (word ።)

| t | from N | from NP | from V | from PUNC | max -> bp | + log B | = V_4 (t) |
|---|---|---|---|---|---|---|---|
| N | -32.221 | -31.883 | **-26.353** | -31.023 | -26.353 -> V | -17.895 | **-44.248** |
| NP | -32.960 | -33.239 | **-26.080** | -30.931 | -26.080 -> V | -17.142 | **-43.222** |
| V | -33.533 | -34.832 | **-26.479** | -35.060 | -26.479 -> V | -8.523 | **-35.002** |
| PUNC | -34.217 | -34.831 | **-23.739** | -35.293 | -23.739 -> V | -0.563 | **-24.302** |

(each 'from t'' cell is V_{i-1}(t') + log A(t' -> t))

## 4. Complete V matrix

| tag | 1:ሃላፊው | 2:ገለጻ | 3:ሰጡ | 4:። |
|---|---|---|---|---|
| N | -6.645 | -13.061 | -31.588 | -44.248 |
| NP | -10.617 | -25.158 | -31.574 | -43.222 |
| V | -21.098 | -13.817 | -23.529 | -35.002 |
| PUNC | -20.488 | -25.513 | -30.267 | -24.302 |

## 5. Backpointer matrix bp_i(t)

| tag | 2:ገለጻ | 3:ሰጡ | 4:። |
|---|---|---|---|
| N | N | N | V |
| NP | N | N | V |
| V | N | N | V |
| PUNC | N | V | V |

## 6. Termination

t*_4 = argmax_t V_4(t) = **PUNC** (V = -24.302, i.e. P(W, T*) = 2.791e-11)

## 7. Backtracking

- t*_3 = bp_4(PUNC) = **V**
- t*_2 = bp_3(V) = **N**
- t*_1 = bp_2(N) = **N**

## 8. Output

| word | Viterbi tag | best tag by B(t,w) alone |
|---|---|---|
| ሃላፊው | **N** | N |
| ገለጻ | **N** | V  <- differs |
| ሰጡ | **V** | V |
| ። | **PUNC** | PUNC |

Why the context matters: on its own, **ገለጻ** has a higher emission probability under V than under N. But the transition from the preceding noun and into the following verb makes the N -> N -> V path more probable overall.

Check: `hand_viterbi()` (plain-Python loops) and the NumPy decoder produce the same V matrix, backpointers and path (asserted when the script runs).
