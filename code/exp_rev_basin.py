import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import ibe_rev as R
import nets
import exp_rev_bubble as B

OUT = os.path.join(HERE, "results", "rev_basin")
os.makedirs(OUT, exist_ok=True)
NETW = ["ER_k12", "SF_g2.5", "windsurfers", "memmott1999", "REG_k6"]
AL = {"glv": np.round(np.arange(0.5, 2.951, 0.15), 3), "ricker": np.round(np.arange(0.5, 3.951, 0.15), 3)}
CLASSES = [("eps", 1e-12), ("eps", 1e-7), ("eps", 1e-4), ("eps", 1e-2), ("eps", 1e-1), ("local", 0.5), ("broad", 0.0)]
NDRAW = 20
T = 20000


def run_point(net, model, g, a, Y, seed):
    mid = C.MODEL_ID[model]
    A = C.coupling_matrix(Y, g, "deg")
    N = A.shape[0]
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    v0 = 0.5 * a
    for _ in range(20000):
        v0 = B.fmap(mid, a, v0)
    if not (v0 > 1e-6 / xh.min()):
        return None
    rng = np.random.default_rng(seed)
    al = np.full(N, a)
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
    return dict(net=net, model=model, gamma=g, alpha=float(a), v0=float(v0), res=res)


def main(wid, nw):
    NETS = nets.all_networks()
    jobs = [(n, m, g, float(a)) for n in NETW for m in ("glv", "ricker") for g in (-0.5, 0.2) for a in AL[m]]
    for j, (n, m, g, a) in enumerate(jobs):
        fn = os.path.join(OUT, f"{n}__{m}__{g:+.2f}__{a:.3f}.json")
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(fn + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        r = run_point(n, m, g, a, NETS[n]["Y"], 3000 + j)
        json.dump(r if r else dict(net=n, model=m, gamma=g, alpha=a, status="reduced_extinct"), open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(fn + ".lock")
        print(wid, n, m, g, a, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
