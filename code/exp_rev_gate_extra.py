import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets
import exp_gate_v2 as EG2


def run_task_xq(name, model, g, Y, seed, xq):
    A = C.coupling_matrix(Y, g, "deg")
    N = A.shape[0]
    w = C.gbb_weights(A)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    kap = (1 - g * nets.p_spectrum(Y)) / (1 - g)
    if kap.min() <= 1e-9:
        return [dict(net=name, model=model, gamma=g, xq=xq, status="unstable_or_neutral")]
    kt = np.delete(kap, np.argmin(np.abs(kap - 1.0)))
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    mid = C.MODEL_ID[model]
    ip, ix, dv = C.to_csr(A)
    rows = []
    for a in EG2.AGRID[model]:
        v, vmin = EG2.reduced_point(model, a)
        row = dict(net=name, model=model, gamma=g, xq=xq, alpha=float(a))
        if not np.isfinite(v) or vmin * xh.min() < xq:
            rows.append(dict(row, red_extinct=1))
            continue
        le, L, esc = C.msf_orbit(mid, float(a), kt, 4000, 8000, float(v))
        x0 = v * xh * (1 + EG2.PERT * xi)
        al = np.full(N, float(a))
        r1 = C.simulate(mid, ip, ix, dv, al, w, x0, EG2.T1, 1, 2, False, seed, xq)
        x1 = r1[7]
        z = x1 / xh
        zm = w @ z
        d_trans = float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.inf
        res = C.simulate(mid, ip, ix, dv, al, w, x1, 0, EG2.T2, 64, False, seed, xq)
        n_ext = int(np.sum((x1 == 0) | (res[7] == 0)))
        rows.append(dict(row, red_extinct=0, lam_max=float(np.nanmax(L)), red_le=float(le), d_trans=d_trans,
                         n_ext=n_ext))
    return rows


def main(mode, wid, nw):
    OUT = os.path.join(HERE, "results", "rev_gate_" + mode)
    os.makedirs(OUT, exist_ok=True)
    if mode == "rawwebs":
        W = nets.webs()
        W["BIP_60x90"] = nets.synthetic()["BIP_60x90"]
        jobs = [(n, m, g, None) for n in sorted(W) for m in ("glv", "ricker") for g in (-0.5, -0.2, 0.1, 0.2)]
    else:
        W = nets.synthetic()
        jobs = [(n, "ricker", g, xq) for n in sorted(W) for g in EG2.GAMMAS for xq in (1e-4, 1e-8)]
    for j, (n, m, g, xq) in enumerate(jobs):
        if j % nw != wid:
            continue
        fn = os.path.join(OUT, f"{n}__{m}__{g:+.2f}" + (f"__xq{xq:.0e}" if xq else "") + ".json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        if mode == "rawwebs":
            rows = EG2.run_task(n, m, g, W[n]["Y"], seed=21000 + j, norm="raw")
        else:
            rows = run_task_xq(n, m, g, W[n]["Y"], 1000 + j, xq)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        print(wid, n, m, g, xq, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
