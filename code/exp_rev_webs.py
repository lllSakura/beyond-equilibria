import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import ibe_rev as R
import nets
import exp_webs as EW

GAMMAS = [0.1, 0.2, 0.3, 0.4]
MODELS = ["glv", "ricker"]
AGRID = EW.AGRID
VAR = dict(base=dict(xq=1e-6, cap=1e8, T1=5000), xq4=dict(xq=1e-4, cap=1e8, T1=5000),
           xq8=dict(xq=1e-8, cap=1e8, T1=5000), cap6=dict(xq=1e-6, cap=1e6, T1=5000),
           cap10=dict(xq=1e-6, cap=1e10, T1=5000), Tlong=dict(xq=1e-6, cap=1e8, T1=20000),
           wtd=dict(xq=1e-6, cap=1e8, T1=5000), ahet=dict(xq=1e-6, cap=1e8, T1=5000))
IC_WEBS = ["memmott1999", "Safariland", "kevan1970", "bezerra2009", "olesen2002flores", "vazarr"]


def weighted_webs():
    d = json.load(open(os.path.join(HERE, "data", "bipartite_webs_weighted.json")))
    out = {}
    for k, Wm in d.items():
        Wm = np.asarray(Wm, float)
        Bb = (Wm > 0).astype(float)
        Wm = Wm[Bb.sum(1) > 0][:, Bb.sum(0) > 0]
        Bl = nets._bip_lcc((Wm > 0).astype(float))
        import networkx as nx
        G = nx.from_numpy_array(nets.bip_to_Y((Wm > 0).astype(float)))
        comp = max(nx.connected_components(G), key=len)
        nP = Wm.shape[0]
        rows = sorted(i for i in comp if i < nP)
        cols = sorted(i - nP for i in comp if i >= nP)
        Wl = Wm[np.ix_(rows, cols)]
        assert np.array_equal((Wl > 0).astype(float), Bl)
        out[k] = dict(Y=nets.bip_to_Y(Wl), nP=Wl.shape[0])
    return out


def p_spec_w(Yw):
    s = Yw.sum(1)
    return np.linalg.eigvalsh(Yw / np.sqrt(np.outer(s, s)))


def null_modes(Y, nP, tol=1e-9):
    Bm = Y[:nP, nP:]
    sv = np.linalg.svd(Bm, compute_uv=False)
    rk = int(np.sum(sv > tol * sv.max()))
    return nP - rk, Bm.shape[1] - rk


def cluster_lams(mid, a, g, traj, pu, nP_null, nA_null):
    pnz = pu[np.abs(pu) > 1e-9]
    lam = list(EW.cluster_msf(mid, a, g, traj, pnz)) if pnz.size else []
    if nP_null > 0 or nA_null > 0:
        xP, xA = traj[:, 0], traj[:, 1]
        rP = a - xP + g * xA
        rA = a - xA + g * xP
        if mid == 0:
            dP, dA = 1 + rP - xP, 1 + rA - xA
        else:
            dP, dA = np.exp(rP) * (1 - xP), np.exp(rA) * (1 - xA)
        if nP_null > 0:
            lam.append(float(np.mean(np.log(np.abs(dP) + 1e-300))))
        if nA_null > 0:
            lam.append(float(np.mean(np.log(np.abs(dA) + 1e-300))))
    return np.array(lam)


def scan(name, model, g, Y, nP, seed, var, alphas=None, x0fun=None, store_ic=None):
    P = VAR.get(var, VAR["base"])
    mid = C.MODEL_ID[model]
    s = Y.sum(1)
    A = g * Y / s[:, None]
    N = A.shape[0]
    w = C.gbb_weights(A)
    p = p_spec_w(Y)
    pu = np.unique(np.round(p[np.abs(p) < 1 - 1e-9], 10))
    nPn, nAn = null_modes(Y, nP)
    ip, ix, dv = C.to_csr(A)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    xi_a = np.clip(rng.standard_normal(N), -2.5, 2.5)
    rows = []
    for a in (AGRID[model] if alphas is None else alphas):
        a = float(a)
        row = dict(net=name, model=model, gamma=g, alpha=a, var=var, N=int(N), nP=int(nP))
        traj, t_ext, ncap_g = R.guild_orbit_c(mid, a, g, 1e-3, 3000, 4000, P["xq"], P["cap"])
        row.update(guild_ext=int(t_ext >= 0), guild_ncap=int(ncap_g))
        if t_ext < 0:
            lam = cluster_lams(mid, a, g, traj, pu, nPn, nAn)
            row["cl_lam_max"] = float(lam.max()) if lam.size else -np.inf
            lam_old = EW.cluster_msf(mid, a, g, traj, pu)
            row["cl_lam_max_r1"] = float(lam_old.max()) if lam_old.size else -np.inf
        xs = a / (1 - g)
        al = np.full(N, a) if var != "ahet" else a * (1 + 1e-3 * xi_a)
        x0 = xs * (1 + 1e-7 * xi) if x0fun is None else x0fun(a)
        out = R.simulate_c(mid, ip, ix, dv, al, w, x0, P["T1"], 2000, P["xq"], P["cap"])
        xf, n_ext, t_first, d_trans, n_cap, t_cap, n_neg = out[:7]
        dP = np.std(xf[:nP]) / max(np.mean(xf[:nP]), 1e-300)
        dA = np.std(xf[nP:]) / max(np.mean(xf[nP:]), 1e-300)
        row.update(n_ext=int(n_ext), t_first_ext=int(t_first), d_trans=float(d_trans), within_disp=float(max(dP, dA)),
                   n_cap=int(n_cap), t_first_cap=int(t_cap), n_neg=int(n_neg))
        rows.append(row)
    return rows


def summarize(rows, model, g):
    import pandas as pd
    d = pd.DataFrame(rows).sort_values("alpha")
    th = 2 * (1 - g) / (1 + g)
    f = lambda m: float(d[m].alpha.min()) if m.any() else np.nan
    a_ext = f(d.n_ext > 0)
    a_disp = f(d.within_disp > 1e-4)
    cl = d.get("cl_lam_max", pd.Series(np.nan, index=d.index))
    a_cl = f((d.alpha > th) & ((cl > 2e-3) | (d.guild_ext == 1)))
    a_2g = f(d.guild_ext == 1)
    return dict(alpha_perp_th=th, a_ext=a_ext, a_disp=a_disp, a_cl=a_cl, a_2g=a_2g,
                bracket=bool(a_cl <= a_ext <= a_2g) if np.isfinite(a_ext) and np.isfinite(a_cl) and np.isfinite(a_2g) else None,
                n_cap_points=int((d.n_cap > 0).sum()), n_cap_before_ext=int(((d.n_cap > 0) & (d.alpha < a_ext)).sum()) if np.isfinite(a_ext) else int((d.n_cap > 0).sum()),
                guild_cap_points=int((d.guild_ncap > 0).sum()))


def tasks(var):
    if var == "wtd":
        WB = weighted_webs()
    else:
        WB = nets.webs()
        S = nets.synthetic()
        WB["BIP_60x90"] = S["BIP_60x90"]
        if var != "ic":
            for k in WB:
                WB[k] = dict(Y=WB[k]["Y"], nP=WB[k]["nP"])
    models = ["ricker"] if var in ("cap6", "cap10") else MODELS
    if var == "ic":
        return [(n, m, g) for n in IC_WEBS for m in MODELS for g in GAMMAS], WB
    return [(n, m, g) for n in sorted(WB) for m in models for g in GAMMAS], WB


def main(wid, nw, var):
    OUT = os.path.join(HERE, "results", "rev_webs", var)
    os.makedirs(OUT, exist_ok=True)
    T, WB = tasks(var)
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
        Y, nP = WB[name]["Y"], WB[name]["nP"]
        if var == "ic":
            import pandas as pd
            base = json.load(open(os.path.join(HERE, "results", "rev_webs", "base", f"{name}__{model}__{g:+.2f}.json")))
            sb = base["summary"]
            lo = max(0.3, sb["a_cl"] - 0.1)
            hi = (sb["a_2g"] if np.isfinite(sb["a_2g"]) else AGRID[model][-1]) + 0.1
            al = np.round(np.arange(lo, hi + 1e-9, 0.01), 4)
            res = []
            for ic in range(20):
                rng = np.random.default_rng(10000 + 97 * j + ic)
                u = rng.uniform(0.5, 1.5, len(Y))
                rows = scan(name, model, g, Y, nP, 6000 + j, "base", alphas=al,
                            x0fun=lambda a, u=u: a / (1 - g) * u)
                sm = summarize(rows, model, g)
                sm.update(ic=ic)
                res.append(sm)
            json.dump(dict(base=sb, ic=res), open(fn + ".tmp", "w"))
        else:
            rows = scan(name, model, g, Y, nP, 5000 + j, var)
            json.dump(dict(rows=rows, summary=summarize(rows, model, g)), open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, var, name, model, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
