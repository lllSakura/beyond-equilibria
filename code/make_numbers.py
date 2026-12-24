import os, sys, json, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)
MARG = 0.002
ALPHA_Q = {"glv": 3.0, "ricker": 4.04}


def load_dir(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, d, "*.json"))):
        rows += json.load(open(f))
    return pd.DataFrame(rows)


def classify(g):
    g = g.copy()
    g["obs"] = np.where(g.d_trans < 1e-9, "sync", np.where(g.d_trans > 1e-4, "desync", "amb"))
    g.loc[g.n_ext > 0, "obs"] = "desync"
    g["pred"] = np.where(g.lam_max < 0, "sync", "desync")
    g["marg"] = g.lam_max.abs() < MARG
    return g


def network_table(NETS):
    rows = []
    for k, d in NETS.items():
        Y = d["Y"]
        p = nets.p_spectrum(Y)
        deg = Y.sum(1)
        rows.append(dict(name=k, cls=d["cls"], N=len(Y), edges=int(Y.sum() / 2), kmean=deg.mean(), kmax=deg.max(),
                         p_min=p[0], p_2=p[-2], nP=d["nP"] if d["nP"] is not None else np.nan))
    return pd.DataFrame(rows)


def first_losses(g, pmin=None):
    out = []
    for (net, model, gam, norm), d in g.groupby(["net", "model", "gamma", "norm"]):
        d = d.sort_values("alpha")
        a_pred = d[(d.lam_max > MARG)].alpha.min()
        a_obs = d[d.obs == "desync"].alpha.min()
        a_ext = d[d.n_ext > 0].alpha.min()
        if norm == "deg":
            kmin = (1 - gam * pmin[net]) / (1 - gam)
        else:
            kmin = float(d.kappa_min_t.iloc[0])
        out.append(dict(net=net, model=model, gamma=gam, norm=norm, a_pred=a_pred, a_obs=a_obs, a_ext=a_ext,
                        kmin=kmin,
                        kmax=d.kappa_max_t.iloc[0] if "kappa_max_t" in d and d.kappa_max_t.notna().any() else np.nan))
    return pd.DataFrame(out)


def main():
    N = {}
    NETS = nets.all_networks()
    NT = network_table(NETS)
    NT.to_csv(os.path.join(TAB, "networks.csv"), index=False)
    N["n_networks"] = len(NT)
    N["n_syn"] = int((NT.cls == "synthetic").sum())
    N["n_uni"] = int((NT.cls == "empirical").sum())
    N["n_webs"] = int((NT.cls == "web").sum())
    for c, key in (("empirical", "uni"), ("web", "web")):
        N[f"{key}_Nmin"] = int(NT[NT.cls == c].N.min())
        N[f"{key}_Nmax"] = int(NT[NT.cls == c].N.max())

    G = load_dir("gate")
    if "status" in G:
        N["gate_n_skipped_tasks"] = int(G.status.notna().sum())
        G = G[G.status.isna()]
    G["norm"] = G["norm"].fillna("deg") if "norm" in G else "deg"
    g = classify(G[G.red_extinct == 0])
    N["gate_n_tasks"] = int(G.groupby(["net", "model", "gamma", "norm"]).ngroups)
    N["gate_n_points"] = int(len(g))
    dec = g[(~g.marg) & (g.obs != "amb")]
    N["gate_n_decisive"] = int(len(dec))
    N["gate_n_agree"] = int((dec.pred == dec.obs).sum())
    N["gate_agree_pct"] = 100 * N["gate_n_agree"] / N["gate_n_decisive"]
    N["gate_n_disagree"] = N["gate_n_decisive"] - N["gate_n_agree"]
    N["gate_n_marg"] = int(g.marg.sum())
    N["gate_n_amb_nonmarg"] = int(((~g.marg) & (g.obs == "amb")).sum())
    tab = []
    for (model, norm, sgn), d in g.groupby([g.model, g.norm, np.sign(g.gamma)]):
        dd = d[(~d.marg) & (d.obs != "amb")]
        tab.append(dict(model=model, norm=norm, coupling="mutualistic" if sgn > 0 else "competitive",
                        tasks=d.groupby(["net", "gamma"]).ngroups, points=len(d), decisive=len(dd),
                        agree=int((dd.pred == dd.obs).sum()), pct=100 * (dd.pred == dd.obs).mean(),
                        marginal=int(d.marg.sum())))
    pd.DataFrame(tab).to_csv(os.path.join(TAB, "gate_agreement.csv"), index=False)
    bad = dec[dec.pred != dec.obs]
    bad.to_csv(os.path.join(TAB, "gate_disagreements.csv"), index=False)
    N["gate_disagree_ricker_frac"] = float((bad.model == "ricker").mean()) if len(bad) else 0.0
    N["gate_disagree_alpha_3p0_3p12"] = int(((bad.model == "ricker") & (bad.alpha >= 3.0) & (bad.alpha <= 3.12)).sum())
    oth = bad[~((bad.alpha >= 3.0) & (bad.alpha <= 3.12))]
    N["gate_disagree_other_n"] = int(len(oth))
    N["gate_disagree_other_maxlam"] = float(oth.lam_max.abs().max()) if len(oth) else 0.0
    pmin = {k: nets.p_spectrum(d["Y"])[0] for k, d in NETS.items()}
    FL = first_losses(g, pmin)
    FL.to_csv(os.path.join(TAB, "first_loss.csv"), index=False)
    ok = FL.dropna(subset=["a_pred", "a_obs"])
    ok = ok[ok.a_pred > 0.06]
    N["fl_n"] = int(len(ok))
    N["fl_within_001"] = 100 * float(((ok.a_obs - ok.a_pred).abs() <= 0.0101).mean())
    N["fl_within_002"] = 100 * float(((ok.a_obs - ok.a_pred).abs() <= 0.0201).mean())
    N["fl_n_unstable_start"] = int(((FL.a_pred <= 0.06) & FL.a_pred.notna()).sum())
    N["fl_n_kmin_neg"] = int((FL.kmin <= 0).sum())
    N["fl_kmin_neg_pred_ok"] = int(((FL.kmin <= 0) & ((FL.a_obs - FL.a_pred).abs() <= 0.0501)).sum())
    comp = ok[(ok.gamma < 0) & (ok.kmin > 0)]
    N["comp_first_loss_min"] = float(comp.a_obs.min())
    N["comp_n"] = int(len(comp))
    N["comp_frac_loss_ge2"] = 100 * float((comp.a_obs >= 1.995).mean())
    mut = ok[ok.gamma > 0].copy()
    N["mut_n"] = int(len(mut))
    N["mut_first_loss_max"] = float(mut.a_obs.max())
    N["mut_frac_loss_lt2"] = 100 * float((mut.a_obs < 2.0).mean())
    sc = g[(g.red_le > 0.01) & (g.obs == "sync") & (~g.marg)]
    N["syncchaos_points"] = int(len(sc))
    N["syncchaos_tasks"] = int(sc.groupby(["net", "model", "gamma", "norm"]).ngroups)
    N["syncchaos_nets"] = sorted(sc.net.unique().tolist())
    N["syncchaos_n_nets"] = int(sc.net.nunique())
    N["syncchaos_all_comp"] = bool((sc.gamma < 0).all())
    N["syncchaos_frac_er"] = 100 * float(sc.groupby(["net", "model", "gamma", "norm"]).ngroups and
                                         sc[sc.net.str.startswith("ER")].groupby(["net", "model", "gamma", "norm"]).ngroups
                                         / sc.groupby(["net", "model", "gamma", "norm"]).ngroups)
    ch = g[(g.red_le > 0.01)]
    N["chaos_points"] = int(len(ch))
    ext = FL.dropna(subset=["a_ext"]).copy()
    ext["aq"] = ext.model.map(ALPHA_Q)
    ext["ratio"] = ext.a_ext / ext.aq
    ext = ext[ext.a_pred > 0.06]
    N["ext_n"] = int(len(ext))
    N["ext_frac_before_q"] = 100 * float((ext.a_ext < ext.aq - 0.005).mean())
    N["ext_ratio_med_mut"] = float(ext[ext.gamma > 0].ratio.median())
    N["ext_ratio_med_comp"] = float(ext[ext.gamma < 0].ratio.median())
    N["ext_after_gate_frac"] = 100 * float((ext.a_ext >= ext.a_obs - 1e-9).mean())
    ext.to_csv(os.path.join(TAB, "extinction_onset.csv"), index=False)
    rk = g[(g.model == "ricker") & (g.norm == "deg") & (g.n_ext == 0) & (g.obs == "desync")].copy()
    rk["xstar"] = rk.alpha / (1 - rk.gamma)
    rk["dev"] = (rk.xeff_mean - rk.xstar).abs() / rk.xstar
    N["atlas_ricker_desync_rows"] = int(len(rk))
    N["atlas_ricker_meandev_med"] = float(rk.dev.median())
    N["atlas_ricker_meandev_p99"] = float(rk.dev.quantile(0.99))

    W = load_dir("webs")
    W2 = load_dir("webs2")
    rows = []
    for (net, model, gam), d in W.groupby(["net", "model", "gamma"]):
        d = d.sort_values("alpha")
        th = 2 * (1 - gam) / (1 + gam)
        a_perp = d[(d.d_trans > 1e-4) | (d.n_ext > 0)].alpha.min()
        cl_fail = d[(d.alpha > th) & (d.cl_lam_max > MARG)].alpha.min()
        a_ext = d[d.n_ext > 0].alpha.min()
        a_ext2 = d[d.guild_ext == 1].alpha.min()
        near = d[(d.alpha > a_perp) & (d.alpha <= a_perp + 0.05) & (d.n_ext == 0) & (d.node_sd_w > 0)]
        o_meas = float(np.median(np.sqrt(near.var_xeff) / near.node_sd_w)) if len(near) else np.nan
        nP, NN = d.nP.iloc[0], d.N.iloc[0]
        rows.append(dict(net=net, model=model, gamma=gam, N=NN, nP=nP, a_perp_th=th, a_perp_obs=a_perp,
                         cl_fail=cl_fail, a_ext=a_ext, a_ext2g=a_ext2, o_th=abs(NN - 2 * nP) / NN, o_meas=o_meas))
    WS = pd.DataFrame(rows)
    WS["aq"] = WS.model.map(ALPHA_Q)
    WS["ext_ratio"] = WS.a_ext / WS.aq
    WS.to_csv(os.path.join(TAB, "webs_summary.csv"), index=False)
    N["web_tasks"] = int(len(WS))
    N["web_perp_exact"] = int((WS.a_perp_obs - WS.a_perp_th).between(0, 0.0101).sum())
    N["web_obs_maxdiff"] = float((WS.o_meas - WS.o_th).abs().max())
    N["web_bracket_ok"] = int(((WS.a_ext >= WS.cl_fail - 1e-9) & (WS.a_ext <= WS.a_ext2g + 1e-9)).sum())
    N["web_bracket_w_glv"] = float((WS.a_ext2g - WS.cl_fail)[WS.model == "glv"].median())
    N["web_bracket_w_ricker"] = float((WS.a_ext2g - WS.cl_fail)[WS.model == "ricker"].median())
    N["web_ext_ratio_med"] = float(WS.ext_ratio.median())
    for m in ("glv", "ricker"):
        for gm in (0.1, 0.4):
            N[f"web_ext_ratio_{m}_{int(gm * 10)}"] = float(WS[(WS.model == m) & (WS.gamma == gm)].ext_ratio.median())
    WS2 = W2.merge(W[["net", "model", "gamma", "alpha", "cl_lam_max"]], on=["net", "model", "gamma", "alpha"],
                   how="left")
    WS2 = WS2[WS2.guild_ext == 0]
    st = (WS2.within < 1e-9) & (WS2.n_ext == 0)
    un = (WS2.within > 1e-4) | (WS2.n_ext > 0)
    decw = WS2[(WS2.cl_lam_max.abs() >= MARG) & (st | un)]
    N["cl_decisive"] = int(len(decw))
    N["cl_agree"] = int(((decw.cl_lam_max < 0) == ((decw.within < 1e-9) & (decw.n_ext == 0))).sum())
    N["cl_agree_pct"] = 100 * N["cl_agree"] / max(N["cl_decisive"], 1)
    lost_early = 0
    for (net, model, gam), d in W.groupby(["net", "model", "gamma"]):
        d = d.sort_values("alpha")
        th = 2 * (1 - gam) / (1 + gam)
        post = d[d.alpha > th + 0.01]
        a2o = post[(post.within_disp > 1e-6) | (post.n_ext > 0)].alpha.min()
        clf = d[(d.alpha > th) & ((d.cl_lam_max > MARG) | (d.guild_ext == 1))].alpha.min()
        if a2o < clf - 0.0201:
            lost_early += 1
    N["web_uniform_ic_lost_early"] = lost_early

    H = load_dir("hetero")
    H = H[H.status == "ok"]
    Hs = H[H.sigma > 0].copy()
    Hs["e_red"] = Hs.a_red / Hs.a_c - 1
    Hs["e_first"] = Hs.a_first / Hs.a_c - 1
    Hs["e_second"] = Hs.a_second / Hs.a_c - 1
    Hs["e_bound"] = Hs.a_bound / Hs.a_c - 1
    Hs["zeta"] = Hs.sigma / Hs.gap
    Hs.to_csv(os.path.join(TAB, "hetero_rows.csv"), index=False)
    N["het_n"] = int(len(Hs))
    N["het_n_configs"] = int(Hs.groupby(["net", "norm", "gamma"]).ngroups)
    N["het_bound_violations"] = int((Hs.a_c > Hs.a_bound * (1 + 1e-9)).sum())
    N["het_red_optimistic_pct"] = 100 * float((Hs.e_red > 0).mean())
    N["het_bound_tight_med"] = float(Hs.e_bound.median())
    for s in (0.05, 0.1, 0.2, 0.3):
        d = Hs[Hs.sigma == s]
        N[f"het_ered_med_s{int(s * 100)}"] = float(d.e_red.median())
        N[f"het_esec_med_s{int(s * 100)}"] = float(d.e_second.abs().median())
        N[f"het_ebound_med_s{int(s * 100)}"] = float(d.e_bound.median())
    small = Hs[Hs.zeta < 0.5]
    large = Hs[Hs.zeta > 2]
    N["het_small_zeta_n"] = int(len(small))
    N["het_small_zeta_esec"] = float(small.e_second.abs().median())
    N["het_small_zeta_ered"] = float(small.e_red.abs().median())
    N["het_large_zeta_n"] = int(len(large))
    N["het_large_zeta_ebound"] = float(large.e_bound.median())
    N["het_large_zeta_ered"] = float(large.e_red.median())
    N["het_large_zeta_ipr"] = float(large.ipr.median())
    N["het_small_zeta_ipr"] = float(small.ipr.median())
    H0 = H[(H.sigma == 0) & (H.norm == "raw")]
    N["het_raw_sigma0_maxdev"] = float((H0.a_c / 2 - 1).abs().max()) if len(H0) else np.nan
    N["het_infeasible_or_unstable"] = int((load_dir("hetero").status != "ok").sum())

    F = load_dir("fluct")
    if len(F):
        Fm = F[(F.kind == "mean")]
        Fm_ok = Fm[Fm.status == "ok"]
        N["mean_n_ok"] = int(len(Fm_ok))
        N["mean_n_total"] = int(len(Fm))
        rk = Fm_ok[Fm_ok.model == "ricker"]
        gl = Fm_ok[Fm_ok.model == "glv"]
        N["mean_ricker_n"] = int(len(rk))
        N["mean_ricker_maxdev"] = float(rk.max_rel_dev_mean_vs_xstar.max())
        N["mean_ricker_meddev"] = float(rk.med_rel_dev.median())
        N["mean_glv_n"] = int(len(gl))
        N["mean_glv_identity_max"] = float(gl.identity_resid.max())
        N["mean_glv_shift_med"] = float(gl.L_glv_shift.median())
        N["mean_glv_shift_min"] = float(gl.L_glv_shift.min())
        N["mean_glv_varapprox_med"] = float(gl.var_approx_err.median())
        Fm_ok.to_csv(os.path.join(TAB, "mean_law.csv"), index=False)
        Fs = F[(F.kind == "scale")]
        if "status" in Fs:
            Fs = Fs[Fs.status.isna()]
        Fs = Fs[Fs.n_ext == 0].copy()
        Fs["absg"] = Fs.gamma.abs()
        Fs.to_csv(os.path.join(TAB, "fluct_scale.csv"), index=False)
        N["scale_n"] = int(len(Fs))
        weak = Fs[Fs.absg <= 0.05]
        strong = Fs[Fs.absg >= 0.5]
        N["scale_weak_R_med"] = float(weak.ratio_R.median())
        N["scale_strong_R_med"] = float(strong.ratio_R.median())
        N["scale_strong_R_min"] = float(strong.ratio_R.min())
        N["scale_strong_R_max"] = float(strong.ratio_R.max())
        N["scale_strong_chi_med"] = float(strong.chi.median())
        N["scale_strong_ac1_med"] = float(strong.ac1.median())
        piv = Fs.groupby(["fam", "model", "alpha", "gamma", "N"]).var_xeff.mean().unstack("N")
        if 200 in piv and 3200 in piv:
            r = (piv[3200] / piv[200]).reset_index()
            r["absg"] = r.gamma.abs()
            N["scale_var_ratio_3200_200_strong_med"] = float(r[r.absg >= 0.5][0].median())
            N["scale_var_ratio_3200_200_weak_med"] = float(r[r.absg <= 0.05][0].median())
            r.to_csv(os.path.join(TAB, "fluct_var_ratio.csv"), index=False)
    N = extra(N)
    json.dump({k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in N.items()},
              open(os.path.join(RES, "numbers.json"), "w"), indent=1, default=float)
    return N


def extra(N):
    NT = pd.read_csv(os.path.join(TAB, "networks.csv"))
    for c, key in (("synthetic", "syn"), ("empirical", "uni"), ("web", "web")):
        d = NT[NT.cls == c]
        N[f"{key}_Nmin"], N[f"{key}_Nmax"] = int(d.N.min()), int(d.N.max())
        N[f"{key}_kmin"], N[f"{key}_kmax"] = float(d.kmean.min()), float(d.kmean.max())
        N[f"{key}_pmin_lo"], N[f"{key}_pmin_hi"] = float(d.p_min.min()), float(d.p_min.max())
    N["ricker_q"] = "4.04"
    mm = NT[NT.name == "memmott1999"].iloc[0]
    N["memmott_nP"], N["memmott_nA"] = int(mm.nP), int(mm.N - mm.nP)
    FL = pd.read_csv(os.path.join(TAB, "first_loss.csv"))
    for tag, g in (("comp", -0.5), ("mut", 0.2)):
        r = FL[(FL.net == "ER_k12") & (FL.model == "glv") & (FL.gamma == g) & (FL.norm == "deg")].iloc[0]
        N[f"ex_{tag}_aobs"], N[f"ex_{tag}_aext"] = float(r.a_obs), float(r.a_ext)
    Y = nets.synthetic()["ER_k12"]["Y"]
    p = nets.p_spectrum(Y)
    N["ex_mut_aperp"] = float(2 * (1 - 0.2) / (1 - 0.2 * p[0]))
    T = pd.read_csv(os.path.join(TAB, "gate_agreement.csv"))
    lines = []
    for _, r in T.sort_values(["model", "coupling", "norm"]).iterrows():
        mp = "Lotka--Volterra" if r.model == "glv" else "Ricker"
        nm = "degree-normalized" if r.norm == "deg" else "strength-heterogeneous"
        lines.append(f"{mp} & {r.coupling} & {nm} & {int(r.points):,} & {int(r.decisive):,} & {r.pct:.2f}\\\\")
    N["agree_table"] = "\n".join(lines).replace(",", "{,}")
    f = os.path.join(TAB, "mutualism_preemption.csv")
    if os.path.exists(f):
        U = pd.read_csv(f).dropna(subset=["o_m"])
        err = (U.o_m - U.o_th).abs()
        N["obs_uni_n"] = int(len(U))
        N["obs_uni_med_err"] = float(err.median())
        N["obs_uni_frac_small"] = 100 * float((err < 0.02).mean())
        N["obs_uni_med_o"] = float(U.o_th.median())
    f = os.path.join(TAB, "mean_law.csv")
    if os.path.exists(f):
        M = pd.read_csv(f)
        ne = M[M.xeff_var > 1e-8]
        rk, gl = ne[ne.model == "ricker"], ne[ne.model == "glv"]
        N["mean_ricker_noneq_n"] = int(len(rk))
        N["mean_ricker_noneq_maxdev"] = float(rk.max_rel_dev_mean_vs_xstar.max())
        N["mean_glv_noneq_n"] = int(len(gl))
        N["mean_glv_identity_max"] = float(gl.identity_resid.max())
        N["mean_glv_shift_med_pct"] = float(-100 * gl.L_glv_shift.median())
        N["mean_glv_shift_max_pct"] = float(-100 * gl.L_glv_shift.min())
        N["mean_glv_varapprox_med_pct"] = float(100 * gl.var_approx_err.median())
        N["mean_excluded"] = int(N["mean_n_total"] - N["mean_n_ok"])
    H = load_dir("hetero")
    N["het_total_rows"] = int((H.sigma.fillna(0) > 0).sum())
    N["het_infeasible_or_unstable"] = int(((H.status != "ok") & (H.sigma.fillna(0) > 0)).sum())
    f = os.path.join(RES, "hetcheck.json")
    if os.path.exists(f):
        hc = pd.DataFrame(json.load(open(f)))
        N["het_sim_n"] = int(len(hc))
        N["het_sim_ok"] = int(hc.ok.sum())
    import re
    tot = 0.0
    for lf in glob.glob(os.path.join(HERE, "logs", "*.log")):
        for m in re.finditer(r"([0-9.]+)s\s*$", open(lf, errors="ignore").read(), re.M):
            tot += float(m.group(1))
    N["cpu_hours"] = int(round(tot / 3600.0))
    return N


if __name__ == "__main__":
    N = main()
    for k, v in N.items():
        print(k, v)
