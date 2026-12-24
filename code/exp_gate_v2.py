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


def run_task(name, model, g, Y, seed, norm="deg"):
    A = C.coupling_matrix(Y, g, norm)
    N = A.shape[0]
    w = C.gbb_weights(A)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    if np.any(xh <= 0):
        return [dict(net=name, model=model, gamma=g, norm=norm, status="infeasible")]
    if norm == "deg":
        kap = (1 - g * nets.p_spectrum(Y)) / (1 - g)
    else:
        sq = np.sqrt(xh)
        kap = np.linalg.eigvalsh(sq[:, None] * (np.eye(N) - A) * sq[None, :])
    if kap.min() <= 0:
        return [dict(net=name, model=model, gamma=g, norm=norm, status="unstable")]
    i1 = np.argmin(np.abs(kap - 1.0))
    kt = np.delete(kap, i1)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    rows = []
    mid = C.MODEL_ID[model]
    ip, ix, dv = C.to_csr(A)
    for a in AGRID[model]:
        v, vmin = reduced_point(model, a)
        row = dict(net=name, model=model, gamma=g, norm=norm, alpha=float(a))
        if not np.isfinite(v) or vmin * xh.min() < 1e-6:
            row.update(red_extinct=1)
            rows.append(row)
            continue
        le, L, esc = C.msf_orbit(mid, float(a), kt, 4000, 8000, float(v))
        s0 = v
        x0 = s0 * xh * (1 + PERT * xi)
        al = np.full(N, float(a))
        r1 = C.simulate(mid, ip, ix, dv, al, w, x0, T1, 1, 2, False, seed, 1e-6)
        x1 = r1[7]
        z = x1 / xh
        zm = w @ z
        d_trans = float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.inf
        res = C.simulate(mid, ip, ix, dv, al, w, x1, 0, T2, 64, False, seed, 1e-6)
        xe_keep, m, var, vxe, n_ext2, _, disp, xf, t_first2, _ = res
        n_ext = int(np.sum((x1 == 0) | (xf == 0)))
        t_first = r1[8] if r1[8] >= 0 else (T1 + t_first2 if t_first2 >= 0 else -1)
        sd = np.sqrt(var)
        rows.append(dict(row, red_extinct=0, red_le=float(le), lam_max=float(np.nanmax(L)),
                         kappa_at_max=float(kt[np.nanargmax(L)]), d_trans=float(d_trans), n_ext=int(n_ext),
                         t_first_ext=int(t_first), xeff_mean=float(w @ m), var_xeff=float(vxe),
                         node_sd_w=float(w @ sd), disp=float(disp),
                         red_mean=float(np.mean(C.reduced_orbit(mid, a, float(w @ A.sum(1)), float(s0 * (w @ xh)), 2000, 4000))),
                         prof_mean=float(np.mean(C.reduced_orbit(mid, a, 0.0, float(s0), 2000, 4000)) * (w @ xh)),
                         kappa_max_t=float(kt.max()), kappa_min_t=float(kt.min())))
    return rows


RAW_GAMMAS = [-0.5, -0.2, 0.2]


def main(wid, nw, norm="deg"):
    NETS = nets.all_networks()
    if norm == "deg":
        T = tasks(NETS)
    else:
        T = [(n, m, g) for n in sorted(NETS) if NETS[n]["cls"] != "web" for m in MODELS for g in RAW_GAMMAS]
    for j, (name, model, g) in enumerate(T):
        tag = "" if norm == "deg" else "__raw"
        fn = os.path.join(OUT, f"{name}__{model}__{g:+.2f}{tag}.json")
        lock = fn + ".lock"
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = run_task(name, model, g, NETS[name]["Y"], seed=1000 + j, norm=norm)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, name, model, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "deg")
