import os, sys, json, time
import numpy as np
import numba as nb

CODE = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "ibe")
sys.path.insert(0, CODE)
import ibe_core as C
import nets
import exp_gate as G1

OUT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "rev3work", "atlas")
os.makedirs(OUT, exist_ok=True)
RAW_GAMMAS = [-0.5, -0.2, 0.2]


@nb.njit(cache=True)
def lam_many(model, alpha, kappas, T_trans, T_rec, v0):
    v = v0
    for t in range(T_trans):
        v = v * C._g(model, alpha - v)
        if model == 0 and (v <= 0.0 or v > 1e6):
            return np.nan, np.full(kappas.size, np.nan), 1
    vs = np.empty(T_rec)
    gs = np.empty(T_rec)
    le = 0.0
    for t in range(T_rec):
        gr = C._g(model, alpha - v)
        if model == 0:
            d = 1.0 + alpha - 2.0 * v
        else:
            d = gr * (1.0 - v)
        le += np.log(abs(d) + 1e-300)
        vs[t] = v
        gs[t] = gr
        v = v * gr
        if model == 0 and (v <= 0.0 or v > 1e6):
            return np.nan, np.full(kappas.size, np.nan), 1
    p = 0
    scale = 0.0
    for t in range(T_rec):
        scale = max(scale, abs(vs[t]))
    for q in range(1, 129):
        ok = True
        for t in range(T_rec - q):
            if abs(vs[t + q] - vs[t]) > 1e-14 * scale:
                ok = False
                break
        if ok:
            p = q
            break
    out = np.empty(kappas.size)
    nfull = T_rec // p if p > 0 else 0
    rem = T_rec - nfull * p if p > 0 else 0
    for k in range(kappas.size):
        kk = kappas[k]
        acc = 0.0
        if p > 0:
            s_p = 0.0
            s_r = 0.0
            for t in range(p):
                if model == 1:
                    lv = np.log(abs(gs[t] * (1.0 - kk * vs[t])) + 1e-300)
                else:
                    lv = np.log(abs(1.0 + alpha - (1.0 + kk) * vs[t]) + 1e-300)
                s_p += lv
                if t < rem:
                    s_r += lv
            acc = nfull * s_p + s_r
        elif model == 1:
            for t in range(T_rec):
                acc += np.log(abs(gs[t] * (1.0 - kk * vs[t])) + 1e-300)
        else:
            for t in range(T_rec):
                acc += np.log(abs(1.0 + alpha - (1.0 + kk) * vs[t]) + 1e-300)
        out[k] = acc / T_rec
    return le / T_rec, out, 0


def task_list():
    NETS = nets.all_networks()
    T = []
    for j, (name, model, g) in enumerate(G1.tasks(NETS)):
        T.append(dict(name=name, model=model, gamma=g, norm="deg", seed=1000 + j))
    raw = [(n, m, g) for n in sorted(NETS) if NETS[n]["cls"] != "web" for m in G1.MODELS for g in RAW_GAMMAS]
    for j, (name, model, g) in enumerate(raw):
        T.append(dict(name=name, model=model, gamma=g, norm="raw", seed=1000 + j))
    return NETS, T


def setup(NETS, t):
    Y = NETS[t["name"]]["Y"]
    g = t["gamma"]
    A = C.coupling_matrix(Y, g, t["norm"])
    N = A.shape[0]
    if t["norm"] == "deg":
        p = nets.p_spectrum(Y)
        i1 = np.argmin(np.abs(p - 1.0))
        kt = np.delete((1 - g * p) / (1 - g), i1)
        xh = None
        kmin = float(np.min((1 - g * p) / (1 - g)))
    else:
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
        if np.any(xh <= 0):
            return None
        sq = np.sqrt(xh)
        kap = np.linalg.eigvalsh(sq[:, None] * (np.eye(N) - A) * sq[None, :])
        if kap.min() <= 0:
            return None
        i1 = np.argmin(np.abs(kap - 1.0))
        kt = np.delete(kap, i1)
        kmin = float(kap.min())
    return A, N, kt, xh, kmin


def phase1(wid, nw):
    NETS, T = task_list()
    for i, t in enumerate(T):
        if i % nw != wid:
            continue
        fn = os.path.join(OUT, f"p1__{t['name']}__{t['model']}__{t['gamma']:+.2f}__{t['norm']}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        s = setup(NETS, t)
        if s is None:
            json.dump(dict(task=t, status="no_points"), open(fn, "w"))
            continue
        A, N, kt, xh, kmin = s
        ku = np.unique(kt)
        mid = C.MODEL_ID[t["model"]]
        g = t["gamma"]
        rows = []
        for a in G1.AGRID[t["model"]]:
            v, vmin = G1.reduced_point(t["model"], a)
            thr = vmin * (1.0 / (1 - g) if t["norm"] == "deg" else xh.min())
            if not np.isfinite(v) or thr < 1e-6:
                rows.append((float(a), 1, np.nan, np.nan))
                continue
            le, L, esc = lam_many(mid, float(a), ku, 4000, 8000, float(v))
            rows.append((float(a), 0, float(np.nanmax(L)), float(le)))
        json.dump(dict(task=t, kmin=kmin, N=int(N), rows=rows), open(fn, "w"))
        print(wid, "p1", t["name"], t["model"], t["gamma"], t["norm"], f"{time.time() - t0:.1f}s", flush=True)


def phase2(wid, nw):
    import glob
    NETS, T = task_list()
    todo = json.load(open(os.path.join(OUT, "phase2_points.json")))
    keys = sorted(todo)
    for i, key in enumerate(keys):
        if i % nw != wid:
            continue
        fn = os.path.join(OUT, f"p2__{key}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        name, model, gs, norm = key.split("__")
        t = next(x for x in T if x["name"] == name and x["model"] == model and f"{x['gamma']:+.2f}" == gs and x["norm"] == norm)
        A, N, kt, xh, kmin = setup(NETS, t)
        g = t["gamma"]
        w = C.gbb_weights(A)
        ip, ix, dv = C.to_csr(A)
        rng = np.random.default_rng(t["seed"])
        xi = rng.standard_normal(N)
        mid = C.MODEL_ID[model]
        out = []
        for a in todo[key]:
            v, vmin = G1.reduced_point(model, a)
            al = np.full(N, float(a))
            if norm == "deg":
                s0 = v / (1 - g)
                x0 = s0 * (1 + G1.PERT * xi)
                res = C.simulate(mid, ip, ix, dv, al, w, x0, G1.T1, G1.T2, 64, False, t["seed"], 1e-6)
                n_ext, d_trans = int(res[4]), float(res[9])
            else:
                x0 = v * xh * (1 + G1.PERT * xi)
                r1 = C.simulate(mid, ip, ix, dv, al, w, x0, G1.T1, 1, 2, False, t["seed"], 1e-6)
                x1 = r1[7]
                z = x1 / xh
                zm = w @ z
                d_trans = float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.inf
                res = C.simulate(mid, ip, ix, dv, al, w, x1, 0, G1.T2, 64, False, t["seed"], 1e-6)
                n_ext = int(np.sum((x1 == 0) | (res[7] == 0)))
            out.append(dict(alpha=float(a), n_ext=n_ext, d_trans=d_trans))
        json.dump(dict(key=key, rows=out), open(fn, "w"))
        print(wid, "p2", key, len(out), f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ph, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    (phase1 if ph == "phase1" else phase2)(wid, nw)
