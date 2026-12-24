import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "gate")
os.makedirs(OUT, exist_ok=True)
GAMMAS = [-2.0, -1.0, -0.5, -0.2, 0.2, 0.4]
MODELS = ["glv", "ricker"]
AGRID = {"glv": np.round(np.arange(0.05, 3.2001, 0.01), 4), "ricker": np.round(np.arange(0.05, 4.5001, 0.01), 4)}
T1, T2 = 5000, 1000
PERT = 1e-7


def tasks(NETS):
    out = []
    for name in sorted(NETS):
        for model in MODELS:
            for g in GAMMAS:
                out.append((name, model, g))
    return out


import numba as nb


@nb.njit(cache=True)
def _red_point(mid, alpha, T):
    v = 0.5 * alpha if alpha > 0 else 0.1
    vmin = np.inf
    for t in range(T):
        if mid == 0:
            v = v * (1 + alpha - v)
        else:
            v = v * np.exp(alpha - v)
        if t > T // 2:
            vmin = min(vmin, v)
        if v <= 0 or not np.isfinite(v):
            return np.nan, 0.0
    return v, vmin


def reduced_point(model, alpha, T=20000):
    return _red_point(C.MODEL_ID[model], float(alpha), T)


def run_task(name, model, g, Y, seed):
    A = C.coupling_matrix(Y, g, "deg")
    N = A.shape[0]
    w = C.gbb_weights(A)
    p = nets.p_spectrum(Y)
    kap = np.sort((1 - g * p) / (1 - g))
    i1 = np.argmin(np.abs(p - 1.0))
    kt = np.delete((1 - g * p) / (1 - g), i1)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    rows = []
    mid = C.MODEL_ID[model]
    ip, ix, dv = C.to_csr(A)
    for a in AGRID[model]:
        v, vmin = reduced_point(model, a)
        row = dict(net=name, model=model, gamma=g, alpha=float(a))
        if not np.isfinite(v) or vmin * 1.0 / (1 - g) < 1e-6:
            row.update(red_extinct=1)
            rows.append(row)
            continue
        le, L, esc = C.msf_orbit(mid, float(a), kt, 4000, 8000, float(v))
        s0 = v / (1 - g)
        x0 = s0 * (1 + PERT * xi)
        res = C.simulate(mid, ip, ix, dv, np.full(N, float(a)), w, x0, T1, T2, 64, False, seed, 1e-6)
        xe_keep, m, var, vxe, n_ext, _, disp, xf, t_first, d_trans = res
        sd = np.sqrt(var)
        rows.append(dict(row, red_extinct=0, red_le=float(le), lam_max=float(np.nanmax(L)),
                         kappa_at_max=float(kt[np.nanargmax(L)]), d_trans=float(d_trans), n_ext=int(n_ext),
                         t_first_ext=int(t_first), xeff_mean=float(w @ m), var_xeff=float(vxe),
                         node_sd_w=float(w @ sd), disp=float(disp),
                         red_mean=float(np.mean(C.reduced_orbit(mid, a, g, s0, 2000, 4000)))))
    return rows


def main(wid, nw):
    NETS = nets.all_networks()
    T = tasks(NETS)
    for j, (name, model, g) in enumerate(T):
        fn = os.path.join(OUT, f"{name}__{model}__{g:+.2f}.json")
        lock = fn + ".lock"
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = run_task(name, model, g, NETS[name]["Y"], seed=1000 + j)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, name, model, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
