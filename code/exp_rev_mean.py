import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import ibe_rev as R
import exp_fluct as EF
OUT = os.path.join(HERE, "results", "rev_mean")
os.makedirs(OUT, exist_ok=True)
SEGS = [1000, 9000, 40000, 150000]


def task(name, Y, model, norm, g, sig, a, seed):
    N = len(Y)
    rng = np.random.default_rng(seed)
    A = C.coupling_matrix(Y, g, norm)
    xi = np.clip(rng.standard_normal(N), -2.5, 2.5)
    alpha = a * (1 + sig * xi)
    xs = np.linalg.solve(np.eye(N) - A, alpha)
    base = dict(net=name, model=model, norm=norm, gamma=g, sigma=sig, alpha=a, N=N, seed=seed)
    if np.any(xs <= 0):
        return dict(base, status="infeasible")
    x0 = xs * (1 + 0.05 * rng.standard_normal(N))
    mid = C.MODEL_ID[model]
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    out = R.simulate_c(mid, ip, ix, dv, alpha, w, x0, 5000, 0, 1e-6, 1e8)
    x = out[0]
    n_ext, n_cap, n_neg = out[1], out[4], out[6]
    xstart = x.copy()
    S1 = np.zeros(N)
    S2 = np.zeros(N)
    Tt = 0
    devs = {}
    bnd = {}
    for seg in SEGS:
        o = R.simulate_c(mid, ip, ix, dv, alpha, w, x, 0, seg, 1e-6, 1e8)
        x = o[0]
        n_ext += o[1]
        n_cap += o[4]
        n_neg += o[6]
        S1 += o[7] * seg
        S2 += (o[8] + o[7] ** 2) * seg
        Tt += seg
        m = S1 / Tt
        devs[str(Tt)] = float(np.max(np.abs(m - xs) / xs))
        with np.errstate(divide="ignore"):
            bnd[str(Tt)] = float(np.max(np.abs(np.log(np.maximum(x, 1e-300) / xstart)))) / Tt
    m = S1 / Tt
    var = S2 / Tt - m ** 2
    st = "ok" if (n_ext == 0 and n_cap == 0) else ("extinction" if n_ext > 0 else "cap")
    ae, be = float(w @ alpha), float(w @ A.sum(1))
    return dict(base, status=st, n_ext=int(n_ext), n_cap=int(n_cap), n_neg=int(n_neg), node_var_max=float(var.max()),
                dev_T=devs, bound_T=bnd, beta_eff=be, lam_static=float((1 - be) * (w @ xs) / ae) if ae else np.nan,
                xeff_mean=float(w @ m), L_xstar=float(w @ xs), static_red=ae / (1 - be) if be != 1 else np.nan)


def main(wid, nw):
    T, pick = EF.all_tasks()
    T = [t for t in T if t[0] == "mean"]
    for j, (_, args) in enumerate(T):
        if j % nw != wid:
            continue
        name, model, norm, g, sig, a, seed = args
        fn = os.path.join(OUT, f"{name}__{model}__{norm}__{g:+.2f}__{sig:.2f}__{a:.2f}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        r = task(name, pick[name], model, norm, g, sig, a, seed)
        json.dump(r, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        print(wid, name, model, norm, g, sig, a, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
