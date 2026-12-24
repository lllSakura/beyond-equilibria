import os, sys, json, glob
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets
import make_numbers_rev as MR
RES = MR.RES; TAB = MR.TAB


def jl(pat):
    rows = []
    for f in glob.glob(os.path.join(RES, pat)):
        d = json.load(open(f))
        rows += d if isinstance(d, list) else [d]
    return pd.DataFrame(rows)


def hetero(N):
    H = jl("rev_hetero/*.json")
    base = H[H.sigma == 0] if "sigma" in H else H.iloc[:0]
    N["het_configs"] = int(H.groupby(["net", "norm", "gamma"]).ngroups)
    N["het_cfg_infeasible"] = int((H.status == "infeasible_baseline").sum()); N["het_cfg_unstable"] = int((H.status == "unstable_baseline").sum())
    D = H[(H.sigma > 0)].copy()
    N["het_draws"] = int(len(D))
    fl = D.groupby(["sigma", "status"]).size().unstack(fill_value=0)
    fl.to_csv(os.path.join(TAB, "hetero_flow.csv"))
    ok = D[D.status == "ok"].copy()
    ok["comp"] = ok.gamma < 0
    ok["e_red"] = ok.a_red - ok.a_c
    ok["fo"] = 2 * ok.sigma * (ok.k1 - ok.w_xi)
    N["het_ok"] = int(len(ok))
    N["het_ost_viol"] = int(((ok.a_c < ok.ost_lo - 1e-10) | (ok.a_c > ok.ost_hi + 1e-10)).sum())
    pd_ = ok[ok.kappa_min > 0]
    N["het_convex_viol"] = int((ok.a_c > ok.a_first + 1e-10).sum()); N["het_k2_neg"] = int((ok.k2 < -1e-10).sum())
    N["het_varbound_viol"] = int((ok.a_c > ok.a_varbound + 1e-10).sum())
    c = ok[ok.comp]
    N["het_comp_n"] = int(len(c))
    rows = []
    for (en, s), d in c.groupby(["ens", "sigma"]):
        rows.append(dict(ens=en, sigma=s, n=len(d), over=float((d.e_red > 0).mean()),
                         fo_sign_agree=float((np.sign(d.e_red) == np.sign(d.fo)).mean()),
                         rel_fo_err=float(np.median(np.abs(d.e_red - d.fo) / np.maximum(np.abs(d.e_red), 1e-300))),
                         med_abs_fo=float(np.median(np.abs(d.fo))), med_so=float(np.median(2 * d.sigma ** 2 * d.k2)),
                         med_e_red=float(np.median(d.e_red / d.a_c)), med_e_second=float(np.median(np.abs(d.a_second / d.a_c - 1))),
                         med_e_bound=float(np.median(d.a_varbound / d.a_c - 1)),
                         med_e_ostlo=float(np.median(1 - d.ost_lo / d.a_c)),
                         ac_gt2=int((d.a_c > 2).sum()), suff=float(((d.k1 >= d.w_xi) <= (d.e_red > 0)).mean())))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(TAB, "hetero_by_sigma.csv"), index=False)
    for _, r in T.iterrows():
        k = f"het_{r.ens}_{r.sigma:g}"
        N[k + "_n"] = int(r.n); N[k + "_over"] = float(r.over); N[k + "_foagree"] = float(r.fo_sign_agree)
        N[k + "_ered"] = float(r.med_e_red); N[k + "_acgt2"] = int(r.ac_gt2)
    big = c[c.sigma >= 0.05]
    N["het_comp_big_n"] = int(len(big)); N["het_comp_big_over"] = int((big.e_red > 0).sum())
    N["het_comp_big_acgt2"] = int((big.a_c > 2).sum())
    small = c[c.sigma <= 1e-3]
    N["het_comp_small_n"] = int(len(small)); N["het_comp_small_under"] = int((small.e_red < 0).sum())
    N["het_comp_small_foagree"] = float((np.sign(small.e_red) == np.sign(small.fo)).mean())
    N["het_suff_viol"] = int(((c.k1 >= c.w_xi) & (c.e_red < -1e-12) & (c.kappa_min > 0)).sum())
    pr = c[np.isfinite(c.pert_ratio)]
    N["het_pert_small_n"] = int((pr.pert_ratio < 0.5).sum())
    N["het_pert_small_esec"] = float(np.median(np.abs(pr[pr.pert_ratio < 0.5].a_second / pr[pr.pert_ratio < 0.5].a_c - 1)))
    N["het_pert_large_n"] = int((pr.pert_ratio > 2).sum())
    lg = c[c.pert_ratio > 2]
    N["het_large_part_med"] = float(lg.part.median()); N["het_large_partfrac_med"] = float((lg.part / lg.N).median())
    N["het_large_overlap_med"] = float(lg.overlap.median()); N["het_large_ebound_med"] = float(np.median(lg.a_varbound / lg.a_c - 1))
    N["het_large_ered_med"] = float(np.median(lg.a_red / lg.a_c - 1))
    N["het_base_part_med"] = float((base.N / base.ipr_r).median()) if len(base) else np.nan
    m = ok[~ok.comp]
    N["het_mut_n"] = int(len(m))
    if len(m):
        bm = base[base.gamma > 0].set_index(["net", "norm", "gamma"]).a_c
        mm = m.join(bm.rename("a_c0"), on=["net", "norm", "gamma"])
        N["het_mut_advance_frac"] = float((mm.a_c < mm.a_c0).mean())
        N["het_mut_ost_viol"] = int(((m.a_c < m.ost_lo - 1e-10) | (m.a_c > m.ost_hi + 1e-10)).sum())
    ok.to_csv(os.path.join(TAB, "hetero_rows_rev.csv"), index=False)


def mean_law(N):
    Mm = jl("rev_mean/*.json")
    N["mean_total"] = int(len(Mm))
    for s in ("ok", "extinction", "cap", "infeasible"):
        N[f"mean_{s}"] = int((Mm.status == s).sum())
    ok = Mm[Mm.status == "ok"].copy()
    ok["noneq"] = ok.node_var_max > 1e-8
    N["mean_cap_any"] = int((Mm.n_cap.fillna(0) > 0).sum())
    for mdl in ("ricker", "glv"):
        d = ok[(ok.model == mdl) & ok.noneq]
        N[f"mean_{mdl}_noneq"] = int(len(d))
        for T in ("1000", "10000", "50000", "200000"):
            v = d.dev_T.apply(lambda x: x.get(T, np.nan))
            N[f"mean_{mdl}_dev_{T}_max"] = float(v.max()); N[f"mean_{mdl}_dev_{T}_med"] = float(v.median())
    r = ok[(ok.model == "ricker") & ok.noneq]
    N["mean_ricker_static_err_max"] = float((r.xeff_mean / r.static_red - 1).abs().max()) if len(r) else np.nan
    g = ok[(ok.model == "glv") & ok.noneq]
    N["mean_glv_shift_med"] = float(((g.xeff_mean - g.L_xstar) / g.L_xstar).median())
    N["mean_glv_shift_neg_frac"] = float(((g.xeff_mean - g.L_xstar) < 0).mean())
    Mm.to_csv(os.path.join(TAB, "mean_law_rev.csv"), index=False)


def fss(N):
    F = jl("rev_fss/*.json")
    F = F[F.get("status", pd.Series("ok", index=F.index)).fillna("ok") != "infeasible"]
    F = F[F.n_ext == 0]
    rows = []
    rng = np.random.default_rng(3)
    for (fam, mdl, g), d in F.groupby(["fam", "model", "gamma"]):
        if d.N.nunique() < 3:
            continue
        x = np.log(d.N.values.astype(float)); y = np.log(d.var_xeff.values)
        b = np.polyfit(x, y, 1)[0]
        bh = np.polyfit(np.log(1 / d.hhi.values), y, 1)[0]
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(d), len(d))
            if len(np.unique(x[i])) < 2:
                continue
            bs.append(np.polyfit(x[i], y[i], 1)[0])
        rows.append(dict(fam=fam, model=mdl, gamma=g, n=len(d), slope=b, slope_neff=bh, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         R_med=float(d.ratio_R.median()), ac1_med=float(d.ac1.median()), chi_med=float(d.chi.median())))
    Fs = pd.DataFrame(rows)
    Fs.to_csv(os.path.join(TAB, "fss_slopes.csv"), index=False)
    for _, r in Fs.iterrows():
        k = f"fss_{r.fam}_{r.model}_{abs(r.gamma):g}"
        N[k + "_bneff"] = float(r.slope_neff); N[k + "_b"] = float(r.slope); N[k + "_lo"] = float(r.lo); N[k + "_hi"] = float(r.hi); N[k + "_R"] = float(r.R_med)
    N["fss_runs"] = int(len(F))
    F.to_csv(os.path.join(TAB, "fss_runs.csv"), index=False)


def basin(N):
    Bs = jl("rev_basin/*.json")
    Bs = Bs[Bs.get("status", pd.Series(np.nan, index=Bs.index)).isna()] if "status" in Bs else Bs
    T = {}
    import make_numbers_rev_B as MB
    tab = MB.load_msf()
    import exp_rev_bubble as B
    NETS = nets.all_networks()
    rows = []
    for _, r in Bs.iterrows():
        _, _, kt = B.transverse_kappas(NETS[r.net]["Y"], float(r.gamma), "deg")
        ku = np.unique(kt.round(9))
        a2 = round(r.alpha, 2)
        key = (r.model, a2)
        if key not in tab:
            continue
        L, LE, kg = tab[key]
        lam = float(np.nanmax(np.interp(ku, kg, np.nanmean(L, axis=0))))
        le = float(np.nanmean(LE))
        for c in r.res:
            rows.append(dict(net=r.net, model=r.model, gamma=r.gamma, alpha=r.alpha, lam=lam, lered=le, cls=c["cls"], par=c["par"],
                             n=c["n"], n_sync=c["n_sync"], n_off=c["n_off"], n_ext=c["n_ext"]))
    Bb = pd.DataFrame(rows)
    if Bb.empty:
        return
    Bb["regime"] = np.where(Bb.alpha < 2, "fixed", np.where(Bb.lered > 0.01, "chaotic", "periodic"))
    Bb["pred"] = np.where(Bb.lam < -2e-3, "sync", np.where(Bb.lam > 2e-3, "desync", "marg"))
    Bb["set"] = "grid"
    Pc = pd.read_csv(os.path.join(TAB, "basin_chaos_points.csv"))
    Pc["key"] = [f"{a}|{b}|{c:+.2f}|{d}|{e:.2f}" for a, b, c, d, e in zip(Pc.net, Pc.model, Pc.gamma, Pc.norm, Pc.alpha)]
    Pc = Pc.set_index("key")
    rc = []
    for f in glob.glob(os.path.join(RES, "rev_basin_chaos", "*.json")):
        r = json.load(open(f))
        k = f"{r['net']}|{r['model']}|{r['gamma']:+.2f}|{r['norm']}|{r['alpha']:.2f}"
        p = Pc.loc[k]
        for c in r["res"]:
            rc.append(dict(net=r["net"], model=r["model"], gamma=r["gamma"], norm=r["norm"], alpha=r["alpha"], lam=float(p.lam_max),
                           lered=float(p.red_le), cls=c["cls"], par=c["par"], n=c["n"], n_sync=c["n_sync"], n_off=c["n_off"],
                           n_ext=c["n_ext"], regime="chaotic", pred="sync", set="chaos_targeted", obs_atlas=p.obs))
    N["basin_chaos_points"] = int(len(rc) // 7); N["basin_chaos_points_total"] = int(len(Pc))
    if rc:
        Bc = pd.DataFrame(rc)
        Bb = pd.concat([Bb, Bc], ignore_index=True)
        e13 = Bc[(Bc.cls == "eps") & np.isclose(Bc.par, 1e-12)]
        N["basin_chaos_atlas_desync"] = int((Bc.drop_duplicates(["net", "model", "gamma", "norm", "alpha"]).obs_atlas == "desync").sum())
    Bb.to_csv(os.path.join(TAB, "basin_rows.csv"), index=False)
    g = Bb[Bb.pred == "sync"].groupby(["regime", "cls", "par"])[["n", "n_sync", "n_off", "n_ext"]].sum().reset_index()
    g["frac_sync"] = g.n_sync / g.n
    g["lo"], g["hi"] = zip(*[MR.wilson(a, b) for a, b in zip(g.n_sync, g.n)])
    g.to_csv(os.path.join(TAB, "basin_summary.csv"), index=False)
    for _, r in g.iterrows():
        k = f"basin_{r.regime}_{r.cls}_{r.par:g}"
        N[k] = float(r.frac_sync); N[k + "_n"] = int(r.n)
    pdx = Bb[Bb.pred == "desync"]
    N["basin_preddesync_sync_eps"] = int(pdx[pdx.cls == "eps"].n_sync.sum()); N["basin_preddesync_n_eps"] = int(pdx[pdx.cls == "eps"].n.sum())
    N["basin_points"] = int(Bb.groupby(["net", "model", "gamma", "alpha"]).ngroups)


def mismatch(N):
    rows = []
    import make_numbers_rev_B as MB
    tab = MB.load_msf()
    import exp_rev_bubble as B
    NETS = nets.all_networks()
    cache = {}
    for f in glob.glob(os.path.join(RES, "rev_misc", "mismatch", "*.json")):
        d = json.load(open(f))
        key = (d["net"], d["gamma"])
        if key not in cache:
            _, _, kt = B.transverse_kappas(NETS[d["net"]]["Y"], float(d["gamma"]), "deg")
            cache[key] = np.unique(kt.round(9))
        ku = cache[key]
        for r in d["rows"]:
            k2 = (d["model"], round(r["alpha"], 2))
            if k2 not in tab:
                continue
            L, LE, kg = tab[k2]
            lam = float(np.nanmax(np.interp(ku, kg, np.nanmean(L, axis=0))))
            rows.append(dict(net=d["net"], model=d["model"], gamma=d["gamma"], sigma=d["sigma"], draw=d["draw"], alpha=r["alpha"],
                             lam=lam, lered=float(np.nanmean(LE)), dmean=r["disp_mean"], dmax=r["disp_max"], n_ext=r["n_ext"]))
    Mm = pd.DataFrame(rows)
    if Mm.empty:
        return
    Mm["regime"] = np.where(Mm.alpha < 2, "fixed", np.where(Mm.lered > 0.01, "chaotic", "periodic"))
    Mm.to_csv(os.path.join(TAB, "mismatch_rows.csv"), index=False)
    ins = Mm[(Mm.lam < -2e-3) & (Mm.n_ext == 0)]
    for (reg, s), d in ins.groupby(["regime", "sigma"]):
        N[f"mm_in_{reg}_{s:.0e}_ratio_med"] = float((d.dmean / s).median())
        N[f"mm_in_{reg}_{s:.0e}_ratio_p95"] = float((d.dmax / s).quantile(0.95))
        N[f"mm_in_{reg}_{s:.0e}_frac_big"] = float((d.dmax > 1e-2).mean())
    out = Mm[(Mm.lam > 2e-3)]
    N["mm_out_dmean_med"] = float(out.dmean.median())


def flips(N):
    F = pd.DataFrame(json.load(open(os.path.join(RES, "rev_misc", "flip.json"))))
    G = F[F.kind == "guild"]
    sup = []
    for (m, g), d in G.groupby(["model", "gamma"]):
        d = d.sort_values("eps")
        sl = np.polyfit(np.log(d.eps), np.log(d.amp_above), 1)[0]
        sup.append(dict(model=m, gamma=g, slope=sl, p2=bool((d.p2_resid_above < 1e-8).all()), below=float(d.amp_below_from_large.max())))
    S = pd.DataFrame(sup)
    S.to_csv(os.path.join(TAB, "flip_guild.csv"), index=False)
    N["flip_guild_n"] = int(len(S)); N["flip_guild_super"] = int(((S.slope.between(0.4, 0.6)) & S.p2 & (S.below < 1e-6)).sum())
    N["flip_guild_slope_min"] = float(S.slope.min()); N["flip_guild_slope_max"] = float(S.slope.max())
    U = F[F.kind == "unipartite"]
    us = []
    for k, d in U.groupby(["net", "norm", "gamma", "model"]):
        d = d.sort_values("eps")
        sl = np.log(d.amp_above.iloc[-1] / d.amp_above.iloc[0]) / np.log(d.eps.iloc[-1] / d.eps.iloc[0])
        us.append(dict(net=k[0], norm=k[1], gamma=k[2], model=k[3], slope=sl, p2=bool((d.p2_resid_above < 1e-8).all()),
                       below=float(d.amp_below_from_large.max()), degenerate=bool(d.degenerate.iloc[0])))
    Us = pd.DataFrame(us)
    Us.to_csv(os.path.join(TAB, "flip_unipartite.csv"), index=False)
    N["flip_uni_n"] = int(len(Us)); N["flip_uni_super"] = int(((Us.slope.between(0.4, 0.6)) & Us.p2 & (Us.below < 1e-6)).sum())
    N["flip_uni_p2"] = int(Us.p2.sum())
    Hh = F[F.kind == "hetero"]
    N["flip_het_n"] = int(len(Hh)); N["flip_het_p2"] = int(Hh.period2.sum())


def rawwebs(N):
    import make_numbers as MN
    g = jl("rev_gate_rawwebs/*.json")
    if g.empty:
        return
    st = g[g.status.notna()] if "status" in g else g.iloc[:0]
    a = g[g.red_extinct.notna()].copy() if "red_extinct" in g else g.iloc[:0]
    N["rw_tasks"] = int(g.groupby(["net", "model", "gamma"]).ngroups); N["rw_tasks_excluded"] = int(len(st))
    a = a[a.red_extinct == 0]
    a = MN.classify(a)
    dec = a[(a.lam_max.abs() >= 2e-3) & (a.obs != "amb")]
    N["rw_decisive"] = int(len(dec)); N["rw_agree"] = int((dec.pred == dec.obs).sum())
    fl = []
    for (net, m, gm), d in a.sort_values("alpha").groupby(["net", "model", "gamma"]):
        ap = d[d.lam_max > 2e-3].alpha.min(); ao = d[(d.obs == "desync") & (d.n_ext == 0)].alpha.min()
        ae = d[d.n_ext > 0].alpha.min()
        fl.append(dict(net=net, model=m, gamma=gm, a_pred=ap, a_obs=ao, a_ext=ae, kmax=d.kappa_max_t.iloc[0]))
    FL = pd.DataFrame(fl)
    FL.to_csv(os.path.join(TAB, "rawwebs_first_loss.csv"), index=False)
    mu = FL[FL.gamma > 0]
    N["rw_mut_tasks"] = int(len(mu)); N["rw_mut_within"] = int((np.abs(mu.a_pred - mu.a_obs) <= 0.0101).sum())
    for gm in (0.1, 0.2):
        d = mu[mu.gamma == gm]
        N[f"rw_perp_lo_{int(gm*10)}"] = float((2 / d.kmax).min()); N[f"rw_perp_hi_{int(gm*10)}"] = float((2 / d.kmax).max())
        N[f"rw_ext_lo_{int(gm*10)}"] = float(d.a_ext.min()); N[f"rw_ext_hi_{int(gm*10)}"] = float(d.a_ext.max())
        N[f"rw_ext_sd_{int(gm*10)}"] = float(d.a_ext.std())
    N["rw_ext_after_pred"] = int((FL.dropna(subset=["a_ext", "a_pred"]).pipe(lambda d: (d.a_ext > d.a_pred).sum())))
    N["rw_ext_n"] = int(FL.dropna(subset=["a_ext", "a_pred"]).shape[0])
    cen = mu[mu.a_obs.isna()]
    N["rw_mut_cens"] = int(len(cen)); N["rw_cens_nets"] = ", ".join("\\texttt{" + n.replace("_", "\\_") + "}" for n in sorted(cen.net.unique()))
    N["rw_cens_perp_max"] = float((2 / cen.kmax).max()) if len(cen) else float("nan")
    N["rw_cens_tie"] = int((FL.dropna(subset=["a_ext", "a_pred"]).pipe(lambda d: (d.a_ext == d.a_pred).sum())))
    N["rw_grid_min"] = float(g.alpha.min())


def xq_atlas(N):
    g = jl("rev_gate_xq/*.json")
    if g.empty:
        return
    base = MR.load_atlas()[1]
    base = base[(base.model == "ricker") & (base.norm == "deg") & base.net.isin(g.net.unique())]
    rows = []
    for (net, gm), d in base.groupby(["net", "gamma"]):
        r = dict(net=net, gamma=gm, a_ext_6=d[d.n_ext > 0].alpha.min())
        for xq in (1e-4, 1e-8):
            e = g[(g.net == net) & (g.gamma == gm) & (g.xq == xq) & (g.red_extinct == 0)]
            r[f"a_ext_{-int(np.log10(xq))}"] = e[e.n_ext > 0].alpha.min() if len(e) else np.nan
        rows.append(r)
    X = pd.DataFrame(rows)
    X.to_csv(os.path.join(TAB, "xq_atlas.csv"), index=False)
    N["xqa_tasks"] = int(len(X))
    N["xqa_shift4_med"] = float((X.a_ext_4 - X.a_ext_6).median()); N["xqa_shift8_med"] = float((X.a_ext_8 - X.a_ext_6).median())
    N["xqa_shift4_max"] = float((X.a_ext_4 - X.a_ext_6).abs().max()); N["xqa_shift8_max"] = float((X.a_ext_8 - X.a_ext_6).abs().max())


def lam_table(N):
    NETS = nets.all_networks()
    rows = []
    for name, v in NETS.items():
        if v["cls"] == "web":
            continue
        for g in (-0.5, -0.2, 0.2):
            A = C.coupling_matrix(v["Y"], g, "raw")
            Nn = len(A)
            try:
                xh = np.linalg.solve(np.eye(Nn) - A, np.ones(Nn))
            except np.linalg.LinAlgError:
                continue
            if np.any(xh <= 0):
                continue
            w = C.gbb_weights(A)
            be = float(w @ A.sum(1))
            rows.append(dict(net=name, gamma=g, beta_eff=be, lam=(1 - be) * float(w @ xh)))
    L = pd.DataFrame(rows)
    L.to_csv(os.path.join(TAB, "lambda_table.csv"), index=False)
    N["lam_n"] = int(len(L)); N["lam_beta_ge1"] = int((L.beta_eff >= 1).sum())
    N["lam_beta_ge1_nets"] = ", ".join("\\texttt{" + n.replace("_", "\\_") + "}" for n in sorted(L[L.beta_eff >= 1].net))
    ok = L[L.beta_eff < 1]
    N["lam_med"] = float(ok.lam.median()); N["lam_min"] = float(ok.lam.min()); N["lam_max"] = float(ok.lam.max())


if __name__ == "__main__":
    N = {}
    for f in (hetero, mean_law, fss, basin, mismatch, flips, rawwebs, xq_atlas, lam_table):
        try:
            f(N)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", f.__name__, e)
    json.dump(N, open(os.path.join(RES, "numbers_rev_D.json"), "w"), indent=1)
    for k, v in N.items():
        print(k, v)
