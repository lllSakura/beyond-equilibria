import os, sys, json, glob
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_numbers as MN
import nets

RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables_rev")
os.makedirs(TAB, exist_ok=True)
MARG = 2e-3
TOL = 1e-9


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def load_atlas():
    g = MN.load_dir("gate")
    g["norm"] = g["norm"].fillna("deg")
    tasks = g.groupby(["net", "model", "gamma", "norm"]).size().reset_index()[["net", "model", "gamma", "norm"]]
    st = g[g.status.notna()] if "status" in g else g.iloc[:0]
    a = g[g.red_extinct.notna()].copy()
    a = MN.classify(a)
    a["obs_disp"] = np.where(a.n_ext > 0, "ext", np.where(a.d_trans < 1e-9, "sync",
                             np.where(a.d_trans > 1e-4, "desync", "amb")))
    a["regime"] = np.where(a.alpha < 2, "fixed", np.where(a.red_le > 0.01, "chaotic", "periodic"))
    return g, a, st


def kappa_partition(NETS, tasks):
    rows = []
    for (net, model, gamma, norm) in tasks:
        Y = NETS[net]["Y"]
        if norm == "deg":
            kap = (1 - gamma * nets.p_spectrum(Y)) / (1 - gamma)
        else:
            import ibe_core as C
            A = C.coupling_matrix(Y, gamma, norm)
            N = len(Y)
            xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
            if np.any(xh <= 0):
                rows.append(dict(net=net, model=model, gamma=gamma, norm=norm, kmin=np.nan, kmax=np.nan, cls="infeasible"))
                continue
            sq = np.sqrt(xh)
            kap = np.linalg.eigvalsh(sq[:, None] * (np.eye(N) - A) * sq[None, :])
        km = float(kap.min())
        cls = "stable" if km > TOL else ("neutral" if km >= -TOL else "unstable")
        rows.append(dict(net=net, model=model, gamma=gamma, norm=norm, kmin=km, kmax=float(kap.max()), cls=cls))
    return pd.DataFrame(rows)


def atlas_numbers(N):
    NETS = nets.all_networks()
    g, a, st = load_atlas()
    T = sorted(set(zip(g.net, g.model, g.gamma, g.norm)))
    KP = kappa_partition(NETS, T)
    KP.to_csv(os.path.join(TAB, "kappa_partition.csv"), index=False)
    N["tasks_total"] = int(len(KP))
    N["tasks_infeasible"] = int((KP.cls == "infeasible").sum())
    for c in ("stable", "neutral", "unstable"):
        N[f"tasks_{c}"] = int((KP.cls == c).sum())
    a = a.merge(KP[["net", "model", "gamma", "norm", "cls", "kmin"]], on=["net", "model", "gamma", "norm"], how="left")
    N["atlas_rows_total"] = int(len(g))
    N["atlas_red_extinct"] = int((a.red_extinct == 1).sum())
    b = a[a.red_extinct == 0].copy()
    N["atlas_points"] = int(len(b))
    N["atlas_points_neutral_tasks"] = int((b.cls == "neutral").sum())
    bs = b[b.cls != "neutral"]
    N["atlas_points_nonneutral"] = int(len(bs))
    marg = bs.lam_max.abs() < MARG
    N["atlas_marg"] = int(marg.sum())
    N["atlas_marg_neutral"] = int(((b.lam_max.abs() < MARG) & (b.cls == "neutral")).sum())
    dec = bs[~marg & (bs.obs != "amb")]
    N["atlas_amb_nonmarg"] = int((~marg & (bs.obs == "amb")).sum())
    N["atlas_decisive"] = int(len(dec))
    agree = dec.pred == dec.obs
    N["atlas_agree"] = int(agree.sum())
    N["atlas_agree_pct"] = 100 * float(agree.mean())
    N["atlas_disagree"] = int((~agree).sum())
    m1 = (b.lam_max.abs() < MARG)
    d1 = b[~m1 & (b.obs != "amb")]
    N["r1_decisive"] = int(len(d1)); N["r1_agree"] = int((d1.pred == d1.obs).sum())
    ne = dec[dec.obs_disp != "ext"]
    N["atlas_ext_points"] = int((dec.obs_disp == "ext").sum())
    N["atlas_nonext_decisive"] = int(len(ne[ne.obs_disp != "amb"]))
    ne = ne[ne.obs_disp != "amb"]
    N["atlas_nonext_agree"] = int((ne.pred == ne.obs_disp).sum())
    N["atlas_nonext_agree_pct"] = 100 * float((ne.pred == ne.obs_disp).mean())
    N["atlas_ext_points_pred_sync"] = int(((bs.n_ext > 0) & (bs.lam_max < 0)).sum())
    N["atlas_ext_points_pred_sync_nonmarg"] = int(((bs.n_ext > 0) & (bs.lam_max < -MARG)).sum())
    N["atlas_ext_points_all"] = int((bs.n_ext > 0).sum())
    cm = pd.crosstab(dec.pred, dec.obs)
    N["conf_pred_sync_obs_desync"] = int(cm.loc["sync", "desync"]) if "desync" in cm.columns else 0
    N["conf_pred_desync_obs_sync"] = int(cm.loc["desync", "sync"]) if "sync" in cm.columns else 0
    rows = []
    for (mdl, reg), d in dec.groupby(["model", "regime"]):
        ag = d.pred == d.obs
        ps = d[d.pred == "sync"]
        rows.append(dict(model=mdl, regime=reg, decisive=len(d), agree=int(ag.sum()), pct=100 * ag.mean(),
                         pred_sync=len(ps), pred_sync_fail=int((ps.obs == "desync").sum()),
                         pred_desync_fail=int(((d.pred == "desync") & (d.obs == "sync")).sum())))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(TAB, "agreement_by_regime.csv"), index=False)
    for _, r in R.iterrows():
        k = f"reg_{r.model}_{r.regime}"
        N[k + "_dec"] = int(r.decisive); N[k + "_agree"] = int(r.agree); N[k + "_pct"] = float(r.pct)
        N[k + "_ps"] = int(r.pred_sync); N[k + "_psfail"] = int(r.pred_sync_fail)
    ch = dec[dec.regime == "chaotic"]
    N["chaotic_dec"] = int(len(ch)); N["chaotic_agree_pct"] = 100 * float((ch.pred == ch.obs).mean())
    chps = ch[ch.pred == "sync"]
    N["chaotic_pred_sync"] = int(len(chps)); N["chaotic_pred_sync_fail"] = int((chps.obs == "desync").sum())
    rows = []
    for (mdl, sg, nm), d in bs.assign(sign=np.where(bs.gamma < 0, "competitive", "mutualistic")).groupby(["model", "sign", "norm"]):
        mg = d.lam_max.abs() < MARG
        dd = d[~mg & (d.obs != "amb")]
        rows.append(dict(model=mdl, sign=sg, norm=nm, tasks=d.groupby(["net", "gamma"]).ngroups, points=len(d),
                         marginal=int(mg.sum()), decisive=len(dd), ext=int((dd.n_ext > 0).sum()),
                         agree=int((dd.pred == dd.obs).sum()), pct=100 * float((dd.pred == dd.obs).mean()),
                         tasks_with_error=int(dd[dd.pred != dd.obs].groupby(["net", "gamma"]).ngroups)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table2_agreement.csv"), index=False)
    tk = dec.groupby(["net", "model", "gamma", "norm"]).apply(lambda d: pd.Series(dict(n=len(d), err=int((d.pred != d.obs).sum()))), include_groups=False)
    N["tasks_with_error"] = int((tk.err > 0).sum()); N["tasks_scored"] = int(len(tk))
    N["task_agree_min_pct"] = 100 * float((1 - tk.err / tk.n).min())
    netg = dec.groupby("net").apply(lambda d: pd.Series(dict(n=len(d), ok=int((d.pred == d.obs).sum()))), include_groups=False)
    netg.to_csv(os.path.join(TAB, "agreement_by_network.csv"))
    rng = np.random.default_rng(1)
    bt = []
    arr = netg.values
    for _ in range(4000):
        s = arr[rng.integers(0, len(arr), len(arr))]
        bt.append(s[:, 1].sum() / s[:, 0].sum())
    N["atlas_agree_boot_lo"] = 100 * float(np.percentile(bt, 2.5)); N["atlas_agree_boot_hi"] = 100 * float(np.percentile(bt, 97.5))
    N["networks_with_error"] = int((netg.n - netg.ok > 0).sum()); N["networks_scored"] = int(len(netg))
    rows = []
    for band in (0, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2):
        d = bs[(bs.lam_max.abs() >= band) & (bs.obs != "amb")] if band > 0 else bs[(bs.obs != "amb")]
        rows.append(dict(band=band, coverage=len(d) / len(bs), agree_pct=100 * float((d.pred == d.obs).mean()), errors=int((d.pred != d.obs).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "coverage_accuracy.csv"), index=False)
    kx = dec.merge(KP[["net", "model", "gamma", "norm", "kmax"]], on=["net", "model", "gamma", "norm"])
    base_eq = np.where(kx.alpha < 2.0 / np.maximum(kx.kmax, 1.0), "sync", "desync")
    N["baseline_eq_agree_pct"] = 100 * float((base_eq == kx.obs).mean())
    N["baseline_red_agree_pct"] = 100 * float((kx.obs == "sync").mean())
    cr = []
    for key, d in bs.sort_values("alpha").groupby(["net", "model", "gamma", "norm"]):
        d = d[d.obs != "amb"]
        p = (d.lam_max.values >= 0).astype(int)
        o = (d.obs.values == "desync").astype(int)
        al = d.alpha.values
        pc = al[1:][np.diff(p) != 0]
        oc = al[1:][np.diff(o) != 0]
        for x in oc:
            dist = np.min(np.abs(pc - x)) if pc.size else np.inf
            cr.append(dict(task=key, alpha=x, dist=dist))
    CR = pd.DataFrame(cr)
    N["crossings_obs"] = int(len(CR)); N["crossings_matched_001"] = int((CR.dist <= 0.0101).sum())
    N["crossings_matched_002"] = int((CR.dist <= 0.0201).sum())
    fl = []
    for key, d in bs.sort_values("alpha").groupby(["net", "model", "gamma", "norm"]):
        cls = d.cls.iloc[0]
        if cls != "stable":
            continue
        ap = d[d.lam_max > MARG].alpha.min()
        ao = d[d.obs != "sync"][d[d.obs != "sync"].obs != "amb"].alpha.min()
        adisp = d[(d.obs_disp == "desync")].alpha.min()
        aext = d[d.n_ext > 0].alpha.min()
        fl.append(dict(net=key[0], model=key[1], gamma=key[2], norm=key[3], a_pred=ap, a_obs=ao, a_disp=adisp, a_ext=aext))
    FL = pd.DataFrame(fl)
    FL.to_csv(os.path.join(TAB, "first_loss_rev.csv"), index=False)
    ok = FL.dropna(subset=["a_pred", "a_obs"])
    N["fl_stable_n"] = int(len(FL)); N["fl_stable_scored"] = int(len(ok))
    N["fl_within_001"] = int((np.abs(ok.a_pred - ok.a_obs) <= 0.0101).sum())
    N["fl_comp_n"] = int((ok.gamma < 0).sum()); N["fl_mut_n"] = int((ok.gamma > 0).sum())
    cmp_ = ok[ok.gamma < 0]
    N["fl_comp_min"] = float(cmp_.a_obs.min()); N["fl_comp_all_ge2"] = int((cmp_.a_obs >= 2.0).sum())
    mu = ok[ok.gamma > 0]
    N["fl_mut_all_lt2"] = int((mu.a_obs < 2.0).sum())
    E = FL.dropna(subset=["a_ext"])
    N["ext_tasks"] = int(len(E))
    N["ext_after_pred"] = int((E.a_ext > E.a_pred).sum())
    lead = (E.a_ext - E.a_pred)
    N["ext_lead_pred_min"] = float(lead.min()); N["ext_lead_pred_med"] = float(lead.median())
    Ed = E.dropna(subset=["a_disp"])
    N["ext_after_disp"] = int((Ed.a_ext > Ed.a_disp).sum()); N["ext_disp_n"] = int(len(Ed))
    N["ext_ratio_q_med_comp"] = float((E[E.gamma < 0].a_ext / E[E.gamma < 0].model.map(MN.ALPHA_Q)).median())
    N["ext_ratio_q_med_mut"] = float((E[E.gamma > 0].a_ext / E[E.gamma > 0].model.map(MN.ALPHA_Q)).median())
    un = []
    for key, d in bs.groupby(["net", "model", "gamma", "norm"]):
        if d.cls.iloc[0] == "unstable":
            un.append(d[d.n_ext > 0].alpha.min())
    N["unstable_tasks_ext_at_start"] = int(np.sum(np.array(un) <= 0.0501))
    return a, KP, FL


def basin_chaos_points(a):
    ch = a[(a.red_extinct == 0) & (a.lam_max < -2e-3) & (a.red_le > 0.01)]
    ch[["net", "model", "gamma", "norm", "alpha", "lam_max", "red_le", "obs"]].to_csv(
        os.path.join(TAB, "basin_chaos_points.csv"), index=False)


if __name__ == "__main__":
    N = {}
    a_, _, _ = atlas_numbers(N)
    basin_chaos_points(a_)
    json.dump(N, open(os.path.join(RES, "numbers_rev_A.json"), "w"), indent=1)
    for k, v in N.items():
        print(k, v)
