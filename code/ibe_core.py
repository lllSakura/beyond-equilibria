import numpy as np
import numba as nb
import scipy.sparse as sp

MODEL_ID = {"glv": 0, "ricker": 1}


def coupling_matrix(Y, gamma, norm="deg"):
    Y = np.array(Y, dtype=float)
    np.fill_diagonal(Y, 0.0)
    k = Y.sum(1)
    if norm == "deg":
        A = gamma * Y / k[:, None]
    elif norm == "raw":
        A = gamma * Y / k.mean()
    else:
        raise ValueError(norm)
    return A


def gbb_weights(A):
    s_out = np.abs(A).sum(0)
    return s_out / s_out.sum()


def reduction_params(A, alpha):
    w = gbb_weights(A)
    s_in = A.sum(1)
    return float(w @ alpha), float(w @ s_in), w


def hhi(w):
    return float(np.sum(np.asarray(w) ** 2))


def to_csr(A):
    S = sp.csr_matrix(A)
    S.sort_indices()
    return S.indptr.astype(np.int64), S.indices.astype(np.int64), S.data.astype(np.float64)


def fixed_point(A, alpha):
    N = A.shape[0]
    return np.linalg.solve(np.eye(N) - A, alpha)


def flip_matrix(A, alpha):
    x = fixed_point(A, alpha)
    return x, x[:, None] * (np.eye(A.shape[0]) - A)


def flip_index(A, alpha_hat):
    x, M = flip_matrix(A, alpha_hat)
    ev = np.linalg.eigvals(M)
    if np.max(np.abs(ev.imag)) > 1e-8 * max(1.0, np.max(np.abs(ev.real))):
        raise RuntimeError("complex spectrum")
    ev = np.sort(ev.real)
    return x, ev


def kappa_spectrum(A):
    a1 = A.sum(1).mean()
    ev = np.linalg.eigvals(A).real
    return np.sort((1 - ev) / (1 - a1)), a1


@nb.njit(cache=True)
def _g(model, r):
    if model == 0:
        return 1.0 + r
    return np.exp(r)


@nb.njit(cache=True)
def msf_orbit(model, alpha, kappas, T_trans, T_rec, v0):
    v = v0
    for t in range(T_trans):
        v = v * _g(model, alpha - v)
        if model == 0 and (v <= 0.0 or v > 1e6):
            return np.nan, np.full(kappas.size, np.nan), 1
    nk = kappas.size
    acc = np.zeros(nk)
    le = 0.0
    for t in range(T_rec):
        gr = _g(model, alpha - v)
        if model == 0:
            d = 1.0 + alpha - 2.0 * v
        else:
            d = gr * (1.0 - v)
        le += np.log(abs(d) + 1e-300)
        for k in range(nk):
            if model == 1:
                m = gr * (1.0 - kappas[k] * v)
            else:
                m = 1.0 + alpha - (1.0 + kappas[k]) * v
            acc[k] += np.log(abs(m) + 1e-300)
        v = v * gr
        if model == 0 and (v <= 0.0 or v > 1e6):
            return np.nan, np.full(kappas.size, np.nan), 1
    return le / T_rec, acc / T_rec, 0


@nb.njit(cache=True)
def reduced_orbit(model, alpha_eff, beta_eff, x0, T_trans, T_rec):
    x = x0
    out = np.empty(T_rec)
    for t in range(T_trans + T_rec):
        x = x * _g(model, alpha_eff - (1.0 - beta_eff) * x)
        if x < 1e-6:
            x = 0.0
        if t >= T_trans:
            out[t - T_trans] = x
    return out


@nb.njit(cache=True)
def simulate(model, indptr, indices, data, alpha, w, x0, T_trans, T_rec, n_keep, do_le, seed, xq=1e-6):
    N = alpha.size
    x = x0.copy()
    xn = np.empty(N)
    h = np.empty(N)
    gr = np.empty(N)
    s1 = np.zeros(N)
    s2 = np.zeros(N)
    ext = np.zeros(N, dtype=np.bool_)
    clipped = np.zeros(N, dtype=np.bool_)
    xe_keep = np.empty(n_keep)
    xe1 = 0.0
    xe2 = 0.0
    disp = 0.0
    np.random.seed(seed)
    v = np.random.randn(N)
    v /= np.sqrt(np.sum(v * v))
    vn = np.empty(N)
    le = 0.0
    t_first = -1
    d_trans = np.nan
    T = T_trans + T_rec
    for t in range(T):
        for i in range(N):
            acc = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                acc += data[p] * x[indices[p]]
            h[i] = acc
        for i in range(N):
            r = alpha[i] - x[i] + h[i]
            gg = _g(model, r)
            gr[i] = gg
            y = x[i] * gg
            clipped[i] = False
            if y < xq and x[i] > 0.0:
                y = 0.0
                clipped[i] = True
                if not ext[i]:
                    ext[i] = True
                    if t_first < 0:
                        t_first = t
            if not np.isfinite(y) or y > 1e8:
                y = 1e8
            xn[i] = y
        if do_le and t >= T_trans // 2:
            for i in range(N):
                acc = 0.0
                for p in range(indptr[i], indptr[i + 1]):
                    acc += data[p] * v[indices[p]]
                gp = 1.0 if model == 0 else gr[i]
                if clipped[i]:
                    vn[i] = 0.0
                else:
                    vn[i] = (gr[i] - x[i] * gp) * v[i] + x[i] * gp * acc
            nrm = np.sqrt(np.sum(vn * vn))
            if nrm == 0.0:
                nrm = 1e-300
            if t >= T_trans:
                le += np.log(nrm)
            for i in range(N):
                v[i] = vn[i] / nrm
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
            d = 0.0
            for i in range(N):
                d += w[i] * (x[i] - xe) ** 2
            disp += np.sqrt(d)
            xe1 += xe
            xe2 += xe * xe
            for i in range(N):
                s1[i] += x[i]
                s2[i] += x[i] * x[i]
            k = t - (T - n_keep)
            if k >= 0:
                xe_keep[k] = xe
    m = s1 / T_rec
    var = s2 / T_rec - m * m
    for i in range(N):
        if var[i] < 0.0:
            var[i] = 0.0
    mxe = xe1 / T_rec
    vxe = xe2 / T_rec - mxe * mxe
    if vxe < 0.0:
        vxe = 0.0
    le_out = le / T_rec if do_le else np.nan
    return xe_keep, m, var, vxe, int(ext.sum()), le_out, disp / T_rec, x, t_first, d_trans


def run_network(model, A, alpha, x0=None, T_trans=4000, T_rec=4000, n_keep=256, do_le=False, seed=0,
                pert=1e-3, w=None, xq=1e-6):
    mid = MODEL_ID[model] if isinstance(model, str) else model
    N = A.shape[0]
    if w is None:
        w = gbb_weights(A)
    if x0 is None:
        rng = np.random.default_rng(seed)
        try:
            xs = fixed_point(A, alpha)
            if np.any(xs <= 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            xs = np.full(N, max(alpha.mean(), 0.1))
        x0 = xs * (1 + pert * rng.standard_normal(N))
    ip, ix, dv = to_csr(A)
    res = simulate(mid, ip, ix, dv, np.asarray(alpha, float), np.asarray(w, float), np.asarray(x0, float),
                   T_trans, T_rec, n_keep, do_le, seed, xq)
    xe_keep, m, var, vxe, n_ext, le, disp, xf, t_first, d_trans = res
    sd = np.sqrt(var)
    denom = (w @ sd) ** 2
    chi = vxe / denom if denom > 0 else np.nan
    return dict(xe=xe_keep, mean=m, var=var, var_xeff=vxe, n_ext=n_ext, le=le, disp=disp, xfinal=xf,
                chi=chi, xeff_mean=float(w @ m), t_first_ext=t_first, d_trans=d_trans)


def n_distinct(series, tol=1e-6):
    s = np.sort(np.asarray(series))
    scale = max(1e-12, np.abs(s).max())
    gaps = np.diff(s) > tol * scale
    return int(1 + gaps.sum())
