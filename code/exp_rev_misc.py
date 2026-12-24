import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import ibe_rev as R
import nets
import exp_hetero as EH

OUT = os.path.join(HERE, "results", "rev_misc")
os.makedirs(OUT, exist_ok=True)


def gmap(mid, r):
    return 1.0 + r if mid == 0 else np.exp(r)


def p2_net(mid, A, al, x0, nT):
    import ibe_rev as R
    Nn = A.shape[0]
    w = np.full(Nn, 1.0 / Nn)
    ip, ix, dv = C.to_csr(A)
    al = np.asarray(al, float)
    o = R.simulate_c(mid, ip, ix, dv, al, w, np.asarray(x0, float), nT, 0, 1e-300, 1e300)
    x = o[0]
    if o[1] > 0 or not np.all(np.isfinite(x)):
        return np.nan, np.nan, np.nan
    x1 = R.simulate_c(mid, ip, ix, dv, al, w, x, 1, 0, 1e-300, 1e300)[0]
    x2 = R.simulate_c(mid, ip, ix, dv, al, w, x1, 1, 0, 1e-300, 1e300)[0]
    sc = np.max(np.abs(x))
    return float(np.max(np.abs(x1 - x)) / sc), float(np.max(np.abs(x2 - x)) / sc), 0.0


def p2_test(step, x0, nT=200000):
    x = x0.copy()
    for t in range(nT):
        x = step(x)
        if not np.all(np.isfinite(x)) or np.any(x <= 0):
            return np.nan, np.nan, np.nan
    x1 = step(x)
    x2 = step(x1)
    sc = np.max(np.abs(x))
    return float(np.max(np.abs(x1 - x)) / sc), float(np.max(np.abs(x2 - x)) / sc), float(np.max(np.abs(x1 - x)) / sc)


def flip_guild():
    rows = []
    for model in ("glv", "ricker"):
        mid = C.MODEL_ID[model]
        for g in np.round(np.arange(0.05, 0.601, 0.05), 3):
            ap = 2 * (1 - g) / (1 + g)
            A2 = np.array([[0.0, g], [g, 0.0]])
            for eps in (1e-4, 1e-3, 1e-2):
                a = ap * (1 + eps)
                xs = a / (1 - g)
                amp, r2, _ = p2_net(mid, A2, np.full(2, a), np.array([xs * 1.001, xs * 0.999]), 400000)
                ab = ap * (1 - eps)
                xsb = ab / (1 - g)
                amp_b, r2b, _ = p2_net(mid, A2, np.full(2, ab), np.array([xsb * 1.3, xsb * 0.7]), 400000)
                rows.append(dict(kind="guild", model=model, gamma=float(g), eps=eps, alpha_perp=ap,
                                 amp_above=amp, p2_resid_above=r2, amp_below_from_large=amp_b))
                print("guild", model, g, eps, amp, r2, amp_b, flush=True)
    return rows


def flip_unipartite():
    rows = []
    NETS = nets.all_networks()
    for name in ("ER_k12", "SF_g2.5", "windsurfers", "dolphins", "karate", "WS_k6"):
        Y = NETS[name]["Y"]
        for norm, g in (("deg", 0.2), ("deg", 0.4), ("raw", 0.2)):
            A = C.coupling_matrix(Y, g, norm)
            N = len(Y)
            xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
            if np.any(xh <= 0):
                continue
            M = xh[:, None] * (np.eye(N) - A)
            ev, V = np.linalg.eig(M)
            ev = ev.real
            o = np.argsort(ev)
            km, k2 = ev[o[-1]], ev[o[-2]]
            vc = V[:, o[-1]].real
            ac = 2 / km
            for model in ("glv", "ricker"):
                mid = C.MODEL_ID[model]
                for eps in (1e-3, 1e-2):
                    out = {}
                    for side, f, amp0 in (("above", 1 + eps, 1e-4), ("below", 1 - eps, 1e-2)):
                        a = ac * f
                        xs = a * xh
                        x0 = xs * (1 + amp0 * vc / np.max(np.abs(vc)))
                        out[side] = p2_net(mid, A, np.full(len(xh), a), x0, 200000)
                    rows.append(dict(kind="unipartite", net=name, norm=norm, gamma=g, model=model, eps=eps,
                                     a_c=ac, kappa_max=km, kappa_2=k2, degenerate=bool(abs(km - k2) < 1e-8),
                                     amp_above=out["above"][0], p2_resid_above=out["above"][1],
                                     amp_below_from_large=out["below"][0]))
    return rows


def flip_hetero():
    rows = []
    hc = json.load(open(os.path.join(HERE, "results", "hetcheck.json")))
    NETS = nets.synthetic()
    NETS.update(nets.empirical_unipartite())
    for r in hc:
        Y = NETS[r["net"]]["Y"]
        N = len(Y)
        xi = np.clip(np.random.default_rng(r["seed"]).standard_normal(N), -2.5, 2.5)
        ahat = 1 + r["sigma"] * xi
        A, B, xh, Dg, S0 = EH.parts(Y, r["gamma"], r["norm"], ahat)
        lam, Phi = EH.spectrum(Dg, S0)
        vc = np.sqrt(Dg) * Phi[:, -1]
        ac = 2 / lam[-1]
        mid = C.MODEL_ID[r["model"]]
        a = 1.02 * ac
        al = a * ahat
        xs = a * xh
        amp, r2, _ = p2_net(mid, A, al, xs * (1 + 1e-4 * vc / np.max(np.abs(vc))), 200000)
        rows.append(dict(kind="hetero", net=r["net"], norm=r["norm"], gamma=r["gamma"], sigma=r["sigma"],
                         model=r["model"], a_c=ac, amp_above=amp, p2_resid_above=r2,
                         period2=bool(np.isfinite(amp) and amp > 1e-4 and r2 < 1e-8)))
    return rows


def cont(cases=(("glv", -0.5, 0.6, 2.99), ("glv", 0.2, 0.6, 2.99), ("ricker", -0.5, 2.6, 3.4))):
    NETS = nets.all_networks()
    Y = NETS["ER_k12"]["Y"]
    res = []
    for model, g, lo, hi in cases:
        mid = C.MODEL_ID[model]
        A = C.coupling_matrix(Y, g, "deg")
        N = len(Y)
        w = C.gbb_weights(A)
        ip, ix, dv = C.to_csr(A)
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
        grid = np.round(np.arange(lo, hi + 1e-9, 0.002), 4)
        rng = np.random.default_rng(11)
        xi = rng.standard_normal(N)
        for direction in ("fwd", "bwd"):
            al_seq = grid if direction == "fwd" else grid[::-1]
            a0 = al_seq[0]
            x = 0.5 * a0 * xh * (1 + 1e-7 * xi)
            for a in al_seq:
                o = R.simulate_c(mid, ip, ix, dv, np.full(N, float(a)), w, x, 3000, 0, 1e-6, 1e8)
                x = o[0]
                xe = []
                dl = []
                for t in range(32):
                    o2 = R.simulate_c(mid, ip, ix, dv, np.full(N, float(a)), w, x, 1, 0, 1e-6, 1e8)
                    x = o2[0]
                    z = x / xh
                    zm = w @ z
                    xe.append(float(w @ x))
                    dl.append(float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.nan)
                x = x * (1 + 1e-12 * rng.standard_normal(N))
                res.append(dict(model=model, gamma=g, dir=direction, alpha=float(a), n_dead=int(np.sum(x == 0)),
                                disp=float(np.nanmax(dl)), xe=xe))
    return res


def mismatch(wid, nw):
    NETS = nets.all_networks()
    jobs = [(n, m, g, s, d) for n in ("ER_k12", "SF_g2.5") for m in ("glv", "ricker") for g in (-0.5, 0.2)
            for s in (1e-4, 1e-3, 1e-2) for d in range(5)]
    for j, (n, m, g, s, d) in enumerate(jobs):
        if j % nw != wid:
            continue
        fn = os.path.join(OUT, "mismatch", f"{n}__{m}__{g:+.2f}__{s:.0e}__{d}.json")
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        if os.path.exists(fn):
            continue
        Y = NETS[n]["Y"]
        mid = C.MODEL_ID[m]
        A = C.coupling_matrix(Y, g, "deg")
        N = len(Y)
        w = C.gbb_weights(A)
        ip, ix, dv = C.to_csr(A)
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
        xi = np.clip(np.random.default_rng(500 + d).standard_normal(N), -2.5, 2.5)
        grid = np.round(np.arange(0.3, (2.99 if m == "glv" else 3.99) + 1e-9, 0.02), 3)
        rows = []
        for a in grid:
            v = 0.5 * a
            for _ in range(5000):
                v = v * gmap(mid, a - v)
            x = v * xh
            al = a * (1 + s * xi)
            o = R.simulate_c(mid, ip, ix, dv, al, w, x, 5000, 0, 1e-6, 1e8)
            x = o[0]
            n_ext = o[1]
            dl = []
            for t in range(50):
                o = R.simulate_c(mid, ip, ix, dv, al, w, x, 100, 0, 1e-6, 1e8)
                x = o[0]
                n_ext += o[1]
                z = x / xh
                zm = w @ z
                dl.append(float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.inf)
            rows.append(dict(alpha=float(a), disp_mean=float(np.mean(dl)), disp_max=float(np.max(dl)),
                             disp_min=float(np.min(dl)), n_ext=int(n_ext)))
        json.dump(dict(net=n, model=m, gamma=g, sigma=s, draw=d, rows=rows), open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        print(wid, n, m, g, s, d, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "flip":
        rows = flip_guild() + flip_unipartite() + flip_hetero()
        json.dump(rows, open(os.path.join(OUT, "flip.json"), "w"))
        print("flip done", len(rows))
    elif mode == "cont":
        json.dump(cont(), open(os.path.join(OUT, "cont.json"), "w"))
    elif mode == "cont2":
        json.dump(cont((("glv", -0.5, 0.6, 2.764), ("glv", 0.2, 0.6, 2.008))), open(os.path.join(OUT, "cont2.json"), "w"))
        print("cont done")
    else:
        mismatch(int(sys.argv[2]), int(sys.argv[3]))
