# Underflow demonstration

Longest training sentence: 215 tokens.

- Raw product of the 430 probabilities on the best path (float64): **0.0** (became 0.0 at token 99)
- Log-space Viterbi score: **-1627.41**  (i.e. P = 10^-706.8, far below the float64 minimum of about 1e-308 / 5e-324 subnormal)
