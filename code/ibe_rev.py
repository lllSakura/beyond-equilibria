import numpy as np
import numba as nb
import ibe_core as C


@nb.njit(cache=True)
def simulate_c(model, indptr, indices, data, alpha, w, x0, T_trans, T_rec, xq, cap):
    N = alpha.size
    x = x0.copy()
    xn = np.empty(N)
    ext = np.zeros(N, dtype=np.bool_)
    s1 = np.zeros(N)
    s2 = np.zeros(N)
    n_cap = 0
    n_neg = 0
    t_first = -1
    t_first_cap = -1
    d_trans = np.nan
    xe1 = 0.0
    xe2 = 0.0
    T = T_trans + T_rec
    for t in range(T):
        for i in range(N):
            acc = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                acc += data[p] * x[indices[p]]
            r = alpha[i] - x[i] + acc
            if model == 0:
                gg = 1.0 + r
            else:
                gg = np.exp(r)
            y = x[i] * gg
            if y < xq and x[i] > 0.0:
                if y < 0.0:
                    n_neg += 1
                y = 0.0
                if not ext[i]:
                    ext[i] = True
                    if t_first < 0:
                        t_first = t
            if not np.isfinite(y) or y > cap:
                y = cap
                n_cap += 1
                if t_first_cap < 0:
                    t_first_cap = t
            xn[i] = y
        for i in range(N):
            x[i] = xn[i]
        if t == T_trans - 1:
            xe = 0.0
            for i in range(N):
                xe += w[i] * x[i]
            d = 0.0
            for i in range(N):
                d += w[i] * (x[i] - xe) ** 2
            d_trans = np.sqrt(d) / max(abs(xe), 1e-300)
        if t >= T_trans:
            xe = 0.0
            for i in range(N):
                xe += w[i] * x[i]
                s1[i] += x[i]
                s2[i] += x[i] * x[i]
            xe1 += xe
            xe2 += xe * xe
    m = s1 / max(T_rec, 1)
    var = s2 / max(T_rec, 1) - m * m
    mxe = xe1 / max(T_rec, 1)
    vxe = xe2 / max(T_rec, 1) - mxe * mxe
    return x, int(ext.sum()), t_first, d_trans, n_cap, t_first_cap, n_neg, m, var, mxe, vxe


@nb.njit(cache=True)
def guild_orbit_c(mid, alpha, gam, eps, T_trans, T_rec, xq, cap):
    xs = alpha / (1.0 - gam)
    xP = xs * (1 + eps)
    xA = xs * (1 - eps)
    traj = np.zeros((T_rec, 2))
    n_cap = 0
    for t in range(T_trans + T_rec):
        rP = alpha - xP + gam * xA
        rA = alpha - xA + gam * xP
        if mid == 0:
            nP = xP * (1 + rP)
            nA = xA * (1 + rA)
        else:
            nP = xP * np.exp(rP)
            nA = xA * np.exp(rA)
        if nP < xq or nA < xq:
            return traj, t, n_cap
        if not np.isfinite(nP) or nP > cap:
            nP = cap
            n_cap += 1
        if not np.isfinite(nA) or nA > cap:
            nA = cap
            n_cap += 1
        xP = nP
        xA = nA
        if t >= T_trans:
            traj[t - T_trans, 0] = xP
            traj[t - T_trans, 1] = xA
    return traj, -1, n_cap
