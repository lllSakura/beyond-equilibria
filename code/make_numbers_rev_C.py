import os, sys, json, glob
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nets
RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables_rev")
AQ = {"glv": 3.0}


def alpha_q_ricker(xq):
    from scipy.optimize import brentq
    return brentq(lambda a: 2 * a - 1 - np.exp(a - 1) - np.log(xq), 3.0, 6.0)


def load_var(var):
    S, Rw = [], []
    for f in glob.glob(os.path.join(RES, "rev_webs", var, "*.json")):
        d = json.load(open(f))
        net, model, g = os.path.basename(f)[:-5].split("__")
        s = dict(d["summary"], net=net, model=model, gamma=float(g), var=var)
        S.append(s)
        Rw += [dict(r) for r in d["rows"]]
    return pd.DataFrame(S), pd.DataFrame(Rw)


def main():
    N = {}
    W = nets.webs()
    N["aq_ricker_1e-4"] = alpha_q_ricker(1e-4); N["aq_ricker_1e-6"] = alpha_q_ricker(1e-6); N["aq_ricker_1e-8"] = alpha_q_ricker(1e-8)
    N["aq_ricker_1e-10"] = alpha_q_ricker(1e-10)
    S, Rw = load_var("base")
    S["cls"] = np.where(S.net == "BIP_60x90", "synthetic", "empirical")
    xqmap = {"base": 1e-6, "xq4": 1e-4, "xq8": 1e-8}
    S["aq"] = np.where(S.model == "glv", 3.0, N["aq_ricker_1e-6"])
    S["ratio"] = S.a_ext / S.aq
    E = S[S.cls == "empirical"]
    N["web_emp_n"] = int(len(E)); N["web_syn_n"] = int((S.cls == "synthetic").sum())
    N["web_emp_bracket"] = int(E.bracket.fillna(False).astype(bool).sum())
    N["web_syn_bracket"] = int(S[S.cls == "synthetic"].bracket.fillna(False).astype(bool).sum())
    N["web_emp_ratio_med"] = float(E.ratio.median())
    for m in ("glv", "ricker"):
        N[f"web_emp_ratio_med_{m}"] = float(E[E.model == m].ratio.median())
        for g in (0.1, 0.2, 0.3, 0.4):
            e = E[(E.model == m) & (E.gamma == g)]
            N[f"web_ratio_{m}_{int(g*10)}"] = float(e.ratio.median())
            N[f"web_onset_sd_{m}_{int(g*10)}"] = float(e.a_ext.std())
            N[f"web_onset_lo_{m}_{int(g*10)}"] = float(e.a_ext.min()); N[f"web_onset_hi_{m}_{int(g*10)}"] = float(e.a_ext.max())
    tot = E.a_ext.var()
    within = E.groupby(["model", "gamma"]).a_ext.var().mean()
    N["web_onset_var_explained_by_map_gamma"] = float(1 - within / tot)
    N["web_bracket_width_med_glv"] = float((E[E.model == "glv"].a_2g - E[E.model == "glv"].a_cl).median())
    N["web_bracket_width_med_ricker"] = float((E[E.model == "ricker"].a_2g - E[E.model == "ricker"].a_cl).median())
    Rw["cls"] = np.where(Rw.net == "BIP_60x90", "synthetic", "empirical")
    R2 = Rw[Rw.cl_lam_max.notna() & np.isfinite(Rw.cl_lam_max)].copy()
    th = 2 * (1 - R2.gamma) / (1 + R2.gamma)
    R2 = R2[R2.alpha > th]
    R2["changed_sign"] = (R2.cl_lam_max > 0) != (R2.cl_lam_max_r1 > 0)
    N["cl_exponents"] = int(len(R2)); N["cl_changed_sign"] = int(R2.changed_sign.sum())
    N["cl_changed_decisive"] = int((R2.changed_sign & (R2.cl_lam_max.abs() > 2e-3) & (R2.cl_lam_max_r1.abs() > 2e-3)).sum())
    fx = []
    for (net, m, g), d in Rw.groupby(["net", "model", "gamma"]):
        d = d.sort_values("alpha")
        th = 2 * (1 - g) / (1 + g)
        ao = d[(d.d_trans > 1e-4) | (d.n_ext > 0)].alpha.min()
        fx.append(dict(net=net, ok=bool(0 <= ao - th <= 0.0101)))
    FX = pd.DataFrame(fx)
    N["web_perp_exact_emp"] = int(FX[FX.net != "BIP_60x90"].ok.sum()); N["web_perp_exact_syn"] = int(FX[FX.net == "BIP_60x90"].ok.sum())
    import make_numbers as MN
    W2 = MN.load_dir("webs2")
    W2 = W2.merge(Rw[["net", "model", "gamma", "alpha", "cl_lam_max", "cl_lam_max_r1"]], on=["net", "model", "gamma", "alpha"], how="inner")
    W2 = W2[W2.guild_ext == 0]
    st = (W2.within < 1e-9) & (W2.n_ext == 0)
    un = (W2.within > 1e-4) | (W2.n_ext > 0)
    dw = W2[(W2.cl_lam_max.abs() >= 2e-3) & (st | un)].copy()
    dw["ok"] = (dw.cl_lam_max < 0) == ((dw.within < 1e-9) & (dw.n_ext == 0))
    for cl, sel in (("emp", dw.net != "BIP_60x90"), ("syn", dw.net == "BIP_60x90")):
        N[f"cl_dec_{cl}"] = int(sel.sum()); N[f"cl_agree_{cl}"] = int(dw[sel].ok.sum())
    N["web_base_cap_points"] = int((Rw.n_cap > 0).sum()); N["web_base_cap_before_ext"] = int(S.n_cap_before_ext.sum())
    N["web_base_guild_cap_points"] = int((Rw.guild_ncap > 0).sum())
    N["web_base_negovershoot_points"] = int((Rw.n_neg > 0).sum())
    ed = []
    for (net, m, g), d in Rw.groupby(["net", "model", "gamma"]):
        d = d.sort_values("alpha")
        th = 2 * (1 - g) / (1 + g)
        a_cl = S[(S.net == net) & (S.model == m) & (S.gamma == g)].a_cl.iloc[0]
        post = d[d.alpha > th + 0.01]
        a2o = post[(post.within_disp > 1e-6) | (post.n_ext > 0)].alpha.min()
        ed.append(dict(net=net, model=m, gamma=g, early=bool(a2o < a_cl - 0.0201)))
    ED = pd.DataFrame(ed)
    N["web_early_emp"] = int(ED[ED.net != "BIP_60x90"].early.sum()); N["web_early_syn"] = int(ED[ED.net == "BIP_60x90"].early.sum())
    o = [abs(len(v["Y"]) - 2 * v["nP"]) / len(v["Y"]) for v in W.values()]
    N["web_obs_med"] = float(np.median(o)); N["web_obs_min"] = float(np.min(o)); N["web_obs_max"] = float(np.max(o))
    N["web_obs_below_02"] = int(np.sum(np.array(o) < 0.2))
    rows = []
    for var in ("base", "xq4", "xq8", "cap6", "cap10", "Tlong", "wtd", "ahet"):
        Sv, _ = load_var(var)
        if Sv.empty:
            continue
        Sv = Sv[Sv.net != "BIP_60x90"]
        xq = xqmap.get(var, 1e-6)
        Sv["aq"] = np.where(Sv.model == "glv", 3.0, alpha_q_ricker(xq))
        Sv["ratio"] = Sv.a_ext / Sv.aq
        mg = Sv.merge(E[["net", "model", "gamma", "a_ext", "a_cl", "a_2g"]], on=["net", "model", "gamma"], suffixes=("", "_base"))
        for m in ("glv", "ricker"):
            d = Sv[Sv.model == m]
            dm = mg[mg.model == m]
            if d.empty:
                continue
            rows.append(dict(variant=var, model=m, n=len(d), bracket=int(d.bracket.fillna(False).astype(bool).sum()),
                             bracket_defined=int(d.bracket.notna().sum()),
                             ratio_med=float(d.ratio.median()), onset_med=float(d.a_ext.median()),
                             onset_shift_med=float((dm.a_ext - dm.a_ext_base).median()),
                             onset_shift_maxabs=float((dm.a_ext - dm.a_ext_base).abs().max()),
                             a2g_shift_med=float((dm.a_2g - dm.a_2g_base).median()),
                             cap_points=int(d.n_cap_points.sum())))
    V = pd.DataFrame(rows)
    V.to_csv(os.path.join(TAB, "web_robustness.csv"), index=False)
    for _, r in V.iterrows():
        k = f"wv_{r.variant}_{r.model}"
        N[k + "_n"] = int(r.n); N[k + "_bracket"] = int(r.bracket); N[k + "_ratio"] = float(r.ratio_med)
        N[k + "_shift"] = float(r.onset_shift_med); N[k + "_shiftmax"] = float(r.onset_shift_maxabs)
    ic = []
    for f in glob.glob(os.path.join(RES, "rev_webs", "ic", "*.json")):
        d = json.load(open(f))
        net, m, g = os.path.basename(f)[:-5].split("__")
        for r in d["ic"]:
            ic.append(dict(net=net, model=m, gamma=float(g), a_ext=r["a_ext"], a_cl=d["base"]["a_cl"], a_2g=d["base"]["a_2g"]))
    if ic:
        IC = pd.DataFrame(ic)
        IC["inside"] = (IC.a_ext >= IC.a_cl) & (IC.a_ext <= IC.a_2g)
        IC["below"] = IC.a_ext < IC.a_cl
        N["ic_runs"] = int(len(IC)); N["ic_inside"] = int(IC.inside.sum()); N["ic_below"] = int(IC.below.sum())
        N["ic_above"] = int((IC.a_ext > IC.a_2g).sum()); N["ic_noext"] = int(IC.a_ext.isna().sum())
        for m in ("glv", "ricker"):
            d = IC[IC.model == m]
            N[f"ic_runs_{m}"] = int(len(d)); N[f"ic_inside_{m}"] = int(d.inside.sum()); N[f"ic_below_{m}"] = int(d.below.sum())
        N["ic_below_at_window"] = int((IC.below & ((IC.a_cl - IC.a_ext) >= 0.0999)).sum())
        IC.to_csv(os.path.join(TAB, "web_ic.csv"), index=False)
    S6, _ = load_var("cap6"); S10, _ = load_var("cap10")
    mm = S6.merge(S10, on=["net", "model", "gamma"], suffixes=("_6", "_10"))
    N["cap6_vs_cap10_maxdiff"] = float(np.nanmax(np.abs(np.r_[mm.a_ext_6 - mm.a_ext_10, mm.a_2g_6 - mm.a_2g_10, mm.a_cl_6 - mm.a_cl_10])))
    fails = []
    for var in ("wtd", "ahet"):
        Sv, _ = load_var(var)
        Sv = Sv[(Sv.net != "BIP_60x90")]
        b = Sv[Sv.bracket == False]
        N[f"wv_{var}_fail_n"] = int(len(b)); N[f"wv_{var}_fail_above"] = int((b.a_ext > b.a_2g).sum())
        N[f"wv_{var}_fail_maxover"] = float((b.a_ext - b.a_2g).max()) if len(b) else 0.0
    json.dump(N, open(os.path.join(RES, "numbers_rev_C.json"), "w"), indent=1)
    S.to_csv(os.path.join(TAB, "webs_summary_rev.csv"), index=False)
    for k, v in N.items():
        print(k, v)


if __name__ == "__main__":
    main()
