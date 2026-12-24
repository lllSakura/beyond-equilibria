import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "bif")
os.makedirs(OUT, exist_ok=True)
K = 64


def case(name, Y, model, g, norm, agrid, nP=None, seed=7):
    A = C.coupling_matrix(Y, g, norm)
    N = len(Y)
    w = C.gbb_weights(A)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    k = Y.sum(1)
    hub, leaf = int(np.argmax(k)), int(np.argmin(k))
    mid = C.MODEL_ID[model]
    ip, ix, dv = C.to_csr(A)
    xi = np.random.default_rng(seed).standard_normal(N)
    beta = float(w @ A.sum(1))
    res = dict(alpha=agrid, xe=np.full((len(agrid), K), np.nan), red=np.full((len(agrid), K), np.nan),
               prof=np.full((len(agrid), K), np.nan), hub=np.full((len(agrid), K), np.nan),
               leaf=np.full((len(agrid), K), np.nan), n_ext=np.zeros(len(agrid), int),
               P=np.full((len(agrid), K), np.nan), Aan=np.full((len(agrid), K), np.nan))
    for j, a in enumerate(agrid):
        a = float(a)
        v = 0.5 * a
        for t in range(20000):
            v = v * (1 + a - v) if mid == 0 else v * np.exp(a - v)
            if v < 1e-6 or not np.isfinite(v):
                v = np.nan
                break
        red = C.reduced_orbit(mid, a, beta, 0.5 * a / (1 - beta), 20000, K)
        prof = C.reduced_orbit(mid, a, 0.0, 0.5 * a, 20000, K) * (w @ xh)
        res["red"][j] = red
        res["prof"][j] = prof
        if not np.isfinite(v):
            v = 0.5 * a
        x = v * xh * (1 + 1e-7 * xi)
        n_ext = 0
        T1 = 6000
        r = C.simulate(mid, ip, ix, dv, np.full(N, a), w, x, T1, 1, 2, False, seed, 1e-6)
        x = r[7]
        n_ext = int(np.sum(x == 0))
        for t in range(K):
            r = C.simulate(mid, ip, ix, dv, np.full(N, a), w, x, 0, 1, 1, False, seed, 1e-6)
            x = r[7]
            res["xe"][j, t] = w @ x
            res["hub"][j, t] = x[hub]
            res["leaf"][j, t] = x[leaf]
            if nP is not None:
                res["P"][j, t] = x[:nP].mean()
                res["Aan"][j, t] = x[nP:].mean()
        res["n_ext"][j] = max(n_ext, int(np.sum(x == 0)))
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **res, hub_k=k[hub], leaf_k=k[leaf], N=N,
                        wxh=float(w @ xh), beta=beta)


if __name__ == "__main__":
    S = nets.synthetic()
    W = nets.webs()
    which = sys.argv[1]
    ag = np.round(np.arange(0.6, 3.2001, 0.005), 4)
    agr = np.round(np.arange(0.6, 4.2001, 0.005), 4)
    if which == "1":
        case("ER_k12_glv_comp", S["ER_k12"]["Y"], "glv", -0.5, "deg", ag)
        case("ER_k12_glv_mut", S["ER_k12"]["Y"], "glv", 0.2, "deg", ag)
    elif which == "2":
        case("SF_glv_raw_comp", S["SF_g2.5"]["Y"], "glv", -0.2, "raw", ag)
        case("ER_k12_ricker_comp", S["ER_k12"]["Y"], "ricker", -0.5, "deg", agr)
    elif which == "3":
        case("web_memmott_glv_mut", W["memmott1999"]["Y"], "glv", 0.2, "deg", ag, nP=W["memmott1999"]["nP"])
        case("web_memmott_ricker_mut", W["memmott1999"]["Y"], "ricker", 0.2, "deg", agr, nP=W["memmott1999"]["nP"])
