"""Task 3 - Viterbi decoding in log space, written from scratch (NumPy arrays only).

    V_1(t) = log pi(t) + log B(t, w_1)
    V_i(t) = max_{t'} [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i),  bp_i(t) = argmax_{t'}
    t*_n   = argmax_t V_n(t);   t*_{i-1} = bp_i(t*_i)

Time O(n |T|^2), memory O(n |T|) for the V and backpointer matrices.
"""
import numpy as np


def initialise(log_pi, log_b_col):
    return log_pi + log_b_col


def recursion_step(v_prev, log_A, log_b_col):
    scores = v_prev[:, None] + log_A          # scores[t', t]
    bp = scores.argmax(axis=0)                # best predecessor t' for each t
    v = scores[bp, np.arange(len(bp))] + log_b_col
    return v, bp


def terminate(v_last):
    return int(v_last.argmax()), float(v_last.max())


def backtrack(bp, last):
    path = [last]
    for i in range(len(bp) - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    return path[::-1]


def viterbi(log_pi, log_A, log_B_cols):
    """log_B_cols: (n, T) array, row i = log B(., w_i). Returns (path, score, V, bp)."""
    n, T = log_B_cols.shape
    V = np.empty((n, T))
    bp = np.zeros((n, T), dtype=int)          # bp[0] unused
    V[0] = initialise(log_pi, log_B_cols[0])
    for i in range(1, n):
        V[i], bp[i] = recursion_step(V[i - 1], log_A, log_B_cols[i])
    last, score = terminate(V[-1])
    return backtrack(bp, last), score, V, bp


def tag(hmm, words):
    """Tag a token list with a trained HMM. Returns (tags, unk_flags, score)."""
    if not words:
        return [], [], 0.0
    idx = [hmm.word_index(w) for w in words]
    cols = np.stack([hmm.log_B[:, j] for j, _ in idx])
    path, score, _, _ = viterbi(hmm.log_pi, hmm.log_A, cols)
    return [hmm.tags[p] for p in path], [u for _, u in idx], score
