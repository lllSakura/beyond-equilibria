import os, sys, json
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import ibe_rev as R
import nets
import exp_rev_bubble as B
from exp_rev_basin import CLASSES, NDRAW, T

OUT = os.path.join(HERE, "results", "rev_basin_chaos")
os.makedirs(OUT, exist_ok=True)


def run_point(net, model, g, norm, a, Y, seed):
    mid = C.MODEL_ID[model]
    A = C.coupling_matrix(Y, g, norm)
    N = A.shape[0]
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    v0 = 0.5 * a
    for _ in range(20000):
        v0 = B.fmap(mid, a, v0)
    rng = np.random.default_rng(seed)
    al = np.full(N, a)
    xs = C.x_star(mid, a) if hasattr(C, "x_star") else a
    res = []
    for cls, par in CLASSES:
        n_sync = n_off = n_ext = 0
        for d in range(NDRAW):
            if cls == "eps":
                x0 = v0 * xh * (1 + par * rng.standard_normal(N))
            elif cls == "local":
                x0 = v0 * xh * rng.uniform(1 - par, 1 + par, N)
            else:
                x0 = a * xh * rng.uniform(0.05, 2.0, N)
            out = R.simulate_c(mid, ip, ix, dv, al, w, x0, T, 0, 1e-6, 1e8)
            x = out[0]
            if out[1] > 0:
                n_ext += 1
                continue
            z = x / xh
            zm = w @ z
            dd = np.sqrt(w @ (z - zm) ** 2) / zm
            if dd < 1e-9:
                n_sync += 1
            else:
                n_off += 1
        res.append(dict(cls=cls, par=par, n=NDRAW, n_sync=n_sync, n_off=n_off, n_ext=n_ext))
    return dict(net=net, model=model, gamma=g, norm=norm, alpha=float(a), v0=float(v0), res=res)


def main(wid, nw):
    NETS = nets.all_networks()
    P = pd.read_csv(os.path.join(HERE, "results", "tables_rev", "basin_chaos_points.csv"))
    for j, r in P.iterrows():
        if j % nw != wid:
            continue
        fn = os.path.join(OUT, f"{r.net}__{r.model}__{r.gamma:+.2f}__{r.norm}__{r.alpha:.2f}.json")
        if os.path.exists(fn):
            continue
        out = run_point(r.net, r.model, float(r.gamma), r.norm, float(r.alpha), NETS[r.net]["Y"], 9000 + j)
        json.dump(out, open(fn, "w"))
        print(wid, r.net, r.model, r.gamma, r.alpha, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
