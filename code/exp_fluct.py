import os, sys, json, time
import numpy as np
import numba as nb
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "fluct")
os.makedirs(OUT, exist_ok=True)


@nb.njit(cache=True)
def sim_stats(model, indptr, indices, data, alpha, w, x0, T1, T2, do_le, xq, seed):
    N = alpha.size
    x = x0.copy()
    xn = np.empty(N)
    gr = np.empty(N)
    clipped = np.zeros(N, dtype=np.bool_)
    sx = np.zeros(N)
    sxx = np.zeros(N)
    sr = np.zeros(N)
    srr = np.zeros(N)
    slg = np.zeros(N)
    se = 0.0
    see = 0.0
    sel = 0.0
    eprev = 0.0
    n_ext = 0
    np.random.seed(seed)
    v = np.random.randn(N)
    v /= np.sqrt(np.sum(v * v))
    vn = np.empty(N)
    le = 0.0
    for t in range(T1 + T2):
        for i in range(N):
            acc = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                acc += data[p] * x[indices[p]]
            r = alpha[i] - x[i] + acc
            if model == 0:
                gg = 1.0 + r
            else:
                gg = np.exp(min(r, 700.0))
            gr[i] = gg
            y = x[i] * gg
            clipped[i] = False
            if y < xq and x[i] > 0.0:
                y = 0.0
                clipped[i] = True
                n_ext += 1
            if y > 1e8:
                y = 1e8
            xn[i] = y
            if t >= T1 and x[i] > 0.0:
                sr[i] += r
                srr[i] += r * r
                if gg > 0.0:
                    slg[i] += np.log(gg)
        if do_le and t >= T1 // 2:
            for i in range(N):
                acc = 0.0
                for p in range(indptr[i], indptr[i + 1]):
                    acc += data[p] * v[indices[p]]
                gp = 1.0 if model == 0 else gr[i]
                vn[i] = 0.0 if clipped[i] else (gr[i] - x[i] * gp) * v[i] + x[i] * gp * acc
            nr = np.sqrt(np.sum(vn * vn))
            if nr == 0.0:
                nr = 1e-300
            if t >= T1:
                le += np.log(nr)
            for i in range(N):
                v[i] = vn[i] / nr
        for i in range(N):
            x[i] = xn[i]
        if t >= T1:
            e = 0.0
            for i in range(N):
                e += w[i] * x[i]
                sx[i] += x[i]
                sxx[i] += x[i] * x[i]
            se += e
            see += e * e
            if t > T1:
                sel += e * eprev
            eprev = e
    T = T2
    mx = sx / T
    vx = sxx / T - mx * mx
    mr = sr / T
    vr = srr / T - mr * mr
    me = se / T
    ve = see / T - me * me
    ac1 = (sel / (T - 1) - me * me) / ve if ve > 0 else np.nan
    return mx, vx, mr, vr, slg / T, me, ve, n_ext, le / T2 if do_le else np.nan, x, ac1


def run_sim(model, A, alpha, x0, T1, T2, do_le=False, seed=0):
    ip, ix, dv = C.to_csr(A)
    w = C.gbb_weights(A)
    mx, vx, mr, vr, mlg, me, ve, n_ext, le, xf, ac1 = sim_stats(C.MODEL_ID[model], ip, ix, dv, alpha, w, x0, T1,
                                                                T2, do_le, 1e-6, seed)
    return dict(w=w, mx=mx, vx=vx, mr=mr, vr=vr, mlg=mlg, me=me, ve=ve, n_ext=n_ext, le=le, xf=xf, ac1=ac1)


@nb.njit(cache=True)
def red_stats(mid, a, T1, T2):
    v = 0.5 * a
    s = 0.0
    ss = 0.0
    le = 0.0
    for t in range(T1 + T2):
        d = (1 + a - 2 * v) if mid == 0 else np.exp(a - v) * (1 - v)
        v = v * (1 + a - v) if mid == 0 else v * np.exp(a - v)
        if t >= T1:
            s += v
            ss += v * v
            le += np.log(abs(d) + 1e-300)
    m = s / T2
    return m, ss / T2 - m * m, le / T2


def task_mean(name, Y, model, norm, g, sig, a, seed):
    N = len(Y)
    rng = np.random.default_rng(seed)
    A = C.coupling_matrix(Y, g, norm)
    xi = np.clip(rng.standard_normal(N), -2.5, 2.5)
    alpha = a * (1 + sig * xi)
    xs = np.linalg.solve(np.eye(N) - A, alpha)
    base = dict(kind="mean", net=name, model=model, norm=norm, gamma=g, sigma=sig, alpha=a, N=N)
    if np.any(xs <= 0):
        return dict(base, status="infeasible")
    x0 = xs * (1 + 0.05 * rng.standard_normal(N))
    r = run_sim(model, A, alpha, x0, 5000, 50000, False, seed)
    alive = r["xf"] > 0
    w = r["w"]
    ok = (r["n_ext"] == 0) and (r["xf"].max() < 1e7)
    dev = np.abs(r["mx"] - xs) / xs
    rho = r["mr"] - r["mlg"]
    pred_glv = xs - np.linalg.solve(np.eye(N) - A, rho)
    pred_glv_var = xs - np.linalg.solve(np.eye(N) - A, 0.5 * (r["vr"] + r["mr"] ** 2))
    mid = C.MODEL_ID[model]
    ae, be = float(w @ alpha), float(w @ A.sum(1))
    rm, rv, rle = red_stats(mid, ae, 2000, 20000)
    return dict(base, status="ok" if ok else "extinction/blowup", n_ext=int(r["n_ext"]),
                max_rel_dev_mean_vs_xstar=float(dev.max()), med_rel_dev=float(np.median(dev)),
                xeff_mean=float(r["me"]), L_xstar=float(w @ xs), xeff_static_red=ae / (1 - be),
                red_mean=float(rm / (1 - be)), red_var=float(rv / (1 - be) ** 2), xeff_var=float(r["ve"]),
                max_abs_mlg=float(np.abs(r["mlg"]).max()), mean_rho=float(np.mean(rho)),
                identity_resid=float(np.max(np.abs(r["mx"] - pred_glv) / xs)),
                var_approx_err=float(np.max(np.abs(r["mx"] - pred_glv_var) / xs)) if model == "glv" else 0.0,
                L_glv_shift=float(w @ (r["mx"] - xs) / (w @ xs)))


def er_graph(N, k, seed):
    G = nx.gnm_random_graph(N, int(N * k / 2), seed=seed)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.to_numpy_array(G)


def task_scale(fam, N, seed, model, g, a, norm):
    if fam == "ER":
        Y = er_graph(N, 10, seed)
    else:
        expo = float(fam[2:])
        Y = nx.to_numpy_array(nets._sf(N, expo, 4, seed))
    N = len(Y)
    A = C.coupling_matrix(Y, g, norm)
    xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    if np.any(xh <= 0) or np.linalg.eigvalsh(np.sqrt(xh)[:, None] * (np.eye(N) - A) * np.sqrt(xh)[None, :] if norm == "raw" else np.eye(1))[0] <= 0:
        return dict(kind="scale", fam=fam, N=N, seed=seed, model=model, gamma=g, alpha=a, norm=norm, status="infeasible")
    rng = np.random.default_rng(seed)
    x0 = a * xh * (1 + 0.05 * rng.standard_normal(N))
    r = run_sim(model, A, np.full(N, a), x0, 5000, 20000, True, seed)
    w = r["w"]
    mid = C.MODEL_ID[model]
    rm, rv, rle = red_stats(mid, a, 2000, 20000)
    wx = w @ xh
    sd = np.sqrt(np.maximum(r["vx"], 0))
    return dict(kind="scale", fam=fam, N=N, seed=seed, model=model, gamma=g, alpha=a, norm=norm,
                hhi=float(np.sum(w ** 2)), var_xeff=float(r["ve"]), indep_var=float(np.sum(w ** 2 * r["vx"])),
                mean_node_var=float(w @ r["vx"]), chi=float(r["ve"] / (w @ sd) ** 2), n_ext=int(r["n_ext"]),
                le_net=float(r["le"]), le_red=float(rle), red_var_xeff=float(rv * wx ** 2),
                xeff_mean=float(r["me"]), prof_mean=float(rm * wx), ac1=float(r["ac1"]),
                ratio_R=float(r["ve"] / np.sum(w ** 2 * r["vx"])) if np.sum(w ** 2 * r["vx"]) > 0 else np.nan)


def all_tasks():
    T = []
    S = nets.synthetic()
    E = nets.empirical_unipartite()
    pick = dict(ER_k12=S["ER_k12"]["Y"], SF_g25=S["SF_g2.5"]["Y"], REG_k6=S["REG_k6"]["Y"],
                dolphins=E["dolphins"]["Y"], jazz=E["jazz_collab"]["Y"], celegans=E["celegans_2019"]["Y"])
    j = 0
    for name, Y in pick.items():
        for model, alist in (("glv", [1.5, 2.3, 2.6, 2.8]), ("ricker", [1.5, 2.5, 3.0, 3.5])):
            for norm in ("deg", "raw"):
                for g in (-0.5, -0.2, 0.2):
                    for sig in (0.0, 0.1, 0.3):
                        for a in alist:
                            T.append(("mean", (name, model, norm, g, sig, a, 100 + j)))
                            j += 1
    for fam in ("ER", "SF2.5"):
        for N in (200, 800, 3200):
            for seed in (1, 2):
                for model, a in (("glv", 2.7), ("ricker", 3.0), ("ricker", 3.6)):
                    for g in (-1.0, -0.5, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2):
                        T.append(("scale", (fam, N, seed, model, g, a, "deg")))
    return T, pick


def main(wid, nw):
    T, pick = all_tasks()
    chunk = 40
    for c0 in range(0, len(T), chunk):
        fn = os.path.join(OUT, f"chunk_{c0:05d}.json")
        lock = fn + ".lock"
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = []
        for kind, args in T[c0:c0 + chunk]:
            if kind == "mean":
                name = args[0]
                rows.append(task_mean(name, pick[name], *args[1:]))
            else:
                rows.append(task_scale(*args))
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, c0, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
