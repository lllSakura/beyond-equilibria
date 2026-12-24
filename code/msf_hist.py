import numpy as np, numba as nb, time

@nb.njit(cache=True)
def hist_orbit(mid, a, v0, T_tr, T, nb_, lo, hi):
    v = v0
    for t in range(T_tr):
        v = v * (1.0 + a - v) if mid == 0 else v * np.exp(a - v)
    H = np.zeros(nb_)
    S = np.zeros(nb_)
    le = 0.0
    w = (hi - lo) / nb_
    for t in range(T):
        if mid == 0:
            le += np.log(abs(1.0 + a - 2.0 * v) + 1e-300)
        else:
            le += np.log(abs(np.exp(a - v) * (1.0 - v)) + 1e-300)
        b = int((v - lo) / w)
        if b < 0: b = 0
        if b >= nb_: b = nb_ - 1
        H[b] += 1.0
        S[b] += v
        v = v * (1.0 + a - v) if mid == 0 else v * np.exp(a - v)
        if not (v > 0.0 and v < 1e6):
            return H, S, np.nan, 1
    return H, S, le / T, 0

@nb.njit(cache=True)
def lam_from_hist(mid, a, H, S, kg):
    out = np.zeros(kg.size)
    tot = H.sum()
    for b in range(H.size):
        if H[b] == 0.0: continue
        s = S[b] / H[b]
        p = H[b] / tot
        for k in range(kg.size):
            if mid == 0:
                out[k] += p * np.log(abs(1.0 + a - (1.0 + kg[k]) * s) + 1e-300)
            else:
                out[k] += p * (a - s + np.log(abs(1.0 - kg[k] * s) + 1e-300))
    return out
