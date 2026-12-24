import os, sys, json, glob
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets
import make_numbers as MN
RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables_rev")


def critical_obs(Y, g, norm):
    A = C.coupling_matrix(Y, g, norm)
    N = len(Y)
    w = C.gbb_weights(A)
    if norm == "deg":
        k = Y.sum(1)
        lam, Phi = np.linalg.eigh(Y / np.sqrt(np.outer(k, k)))
        r = Phi[:, 0] / np.sqrt(k)
        kap = (1 - g * lam) / (1 - g)
        kmax, knext = kap[0], kap[1]
    else:
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
        sq = np.sqrt(xh)
        lam, Phi = np.linalg.eigh(sq[:, None] * (np.eye(N) - A) * sq[None, :])
        r = sq * Phi[:, -1]
        kmax, knext = lam[-1], lam[-2]
    return float(kmax), float(knext), float(abs(w @ r) / (w @ np.abs(r)))


def preemption(N):
    NETS = nets.all_networks()
    G = MN.load_dir("gate")
    if "status" in G:
        G = G[G.status.isna()]
    G["norm"] = G["norm"].fillna("deg")
    G = MN.classify(G[G.red_extinct == 0])
    rows = []
    for (net, model, g, norm), d in G[G.gamma > 0].groupby(["net", "model", "gamma", "norm"]):
        if NETS[net]["cls"] == "web" or net == "BIP_60x90":
            continue
        kmax, knext, o_th = critical_obs(NETS[net]["Y"], g, norm)
        d = d.sort_values("alpha")
        first = d[d.obs == "desync"].iloc[0]
        o_m = float(np.sqrt(first.var_xeff) / first.node_sd_w) if (first.node_sd_w > 0 and first.n_ext == 0) else np.nan
        rows.append(dict(net=net, model=model, gamma=g, norm=norm, a_th=2 / kmax, a_next=2 / knext, a_obs=first.alpha,
                         o_th=o_th, o_m=o_m, single=(2 / knext - 2 / kmax) > 0.01, cls=NETS[net]["cls"]))
    U = pd.DataFrame(rows)
    U.to_csv(os.path.join(TAB, "mutualism_preemption_rev.csv"), index=False)
    d = U.dropna(subset=["o_m"])
    err = (d.o_m - d.o_th).abs()
    N["obs_uni_n"] = int(len(d)); N["obs_uni_med_err"] = float(err.median()); N["obs_uni_frac_small"] = 100 * float((err < 0.02).mean())
    N["obs_uni_med_o"] = float(U.o_th.median())
    N["obs_uni_med_err_single"] = float(err[d.single].median()); N["obs_uni_med_err_multi"] = float(err[~d.single].median())
    N["obs_uni_max_err_single"] = float(err[d.single].max()); N["obs_uni_max_err_multi"] = float(err[~d.single].max())


def mechanisms(N):
    rows = []
    for f in glob.glob(os.path.join(RES, "rev_bubble", "*__d.json")):
        r = json.load(open(f))
        nr = pd.DataFrame(r["net_runs"])
        rows.append(dict(net=r["net"], gamma=r["gamma"], norm=r["norm"], alpha=round(r["alpha"], 2), kc=r["kappa_crit"],
                         L8=float(np.max(r["lam_8e3"])), L6=float(np.mean(r["lam_1p024e6"])), L6sd=float(np.std(r["lam_1p024e6"])),
                         L5=float(np.mean(r["lam_1p28e5"])), ftle100=r["ftle100"], upo=r["upo_lam_max"], nupo=r["n_upo"],
                         nunst=r["upo_n_unstable"], desync_1e13=float((nr[nr.eps == 1e-13].delta_end > 1e-4).mean()),
                         desync_1e7=float((nr[nr.eps == 1e-7].delta_end > 1e-4).mean())))
    Bm = pd.DataFrame(rows)
    D = pd.read_csv(os.path.join(RES, "tables", "gate_disagreements.csv"))
    D["alpha"] = D.alpha.round(2)
    X = Bm.merge(D[["net", "gamma", "norm", "alpha", "obs", "lam_max", "d_trans"]], on=["net", "gamma", "norm", "alpha"])

    def cat(r):
        if abs(r.L6) < 2e-3:
            return "marginal"
        if (r.L6 > 0) == (r.obs == "desync"):
            return "finite_time"
        if r.L6 < 0 and r.obs == "desync" and r.upo > 0:
            return "bubbling"
        return "onoff"
    X["mechanism"] = X.apply(cat, axis=1)
    X.sort_values(["mechanism", "alpha"]).to_csv(os.path.join(TAB, "disagreement_mechanisms.csv"), index=False)
    for m in ("finite_time", "marginal", "bubbling", "onoff"):
        N[f"mech_{m if m != 'finite_time' else 'finite'}"] = int((X.mechanism == m).sum())
    N["mech_marg"] = N.pop("mech_marginal")
    on = X[X.mechanism == "onoff"]
    N["mech_onoff_lam"] = float(on.L6.iloc[0]) if len(on) else np.nan
    bb = X[X.mechanism == "bubbling"]
    N["bub_lam_lo"] = float(bb.L6.min()); N["bub_lam_hi"] = float(bb.L6.max()); N["bub_sd_max"] = float(bb.L6sd.max())
    b310 = bb[bb.alpha == 3.10]
    N["bub_n310"] = int(len(b310)); N["bub_n_upo"] = int(b310.nupo.min()); N["bub_all_unstable"] = bool((b310.nunst == b310.nupo).all())
    N["bub_upo_max"] = float(bb.upo.max()); N["bub_ftle_max"] = float(bb.ftle100.max())
    N["bub_desync_1e13"] = float(bb.desync_1e13.mean())
    nrun = {}
    for f in glob.glob(os.path.join(RES, "rev_bubble", "*__d.json")):
        r = json.load(open(f))
        key = (r["net"], r["gamma"], r["norm"], round(r["alpha"], 2))
        nrun[key] = pd.DataFrame(r["net_runs"])
    tot = {1e-13: [0, 0], 1e-7: [0, 0]}
    for _, r in bb.iterrows():
        d = nrun[(r.net, r.gamma, r.norm, round(r.alpha, 2))]
        for eps in tot:
            x = d[np.isclose(d.eps, eps)]
            tot[eps][0] += int((x.delta_end > 1e-4).sum()); tot[eps][1] += int(len(x))
    N["bub_runs_desync_13"], N["bub_runs_13"] = tot[1e-13]
    N["bub_runs_desync_7"], N["bub_runs_7"] = tot[1e-7]


def continuation(N):
    CT = pd.DataFrame(json.load(open(os.path.join(RES, "rev_misc", "cont.json"))))
    d = CT[CT.model == "ricker"]
    f, b = d[d.dir == "fwd"], d[d.dir == "bwd"]
    N["cont_rk_fwd"] = float(f[(f.disp > 1e-4) | (f.n_dead > 0)].alpha.min())
    N["cont_rk_bwd"] = float(b[(b.disp > 1e-4) & (b.n_dead == 0)].alpha.min())


def basin_keys(N):
    S = pd.read_csv(os.path.join(TAB, "basin_summary.csv"))
    def frac(regs, cls, par):
        d = S[S.regime.isin(regs) & (S.cls == cls) & np.isclose(S.par, par)]
        return d.n_sync.sum() / d.n.sum() if d.n.sum() else np.nan
    N["basin_fp_eps1"] = f"{100 * frac(['fixed', 'periodic'], 'eps', 0.1):.0f}\\%"
    N["basin_fp_local"] = f"{100 * frac(['fixed', 'periodic'], 'local', 0.5):.0f}\\%"
    N["basin_fp_broad"] = f"{100 * frac(['fixed', 'periodic'], 'broad', 0.0):.0f}\\%"
    N["basin_ch_eps7"] = f"{100 * frac(['chaotic'], 'eps', 1e-7):.0f}\\%"
    N["basin_ch_local"] = f"{100 * frac(['chaotic'], 'local', 0.5):.0f}\\%"


def derived(N):
    FU = pd.read_csv(os.path.join(TAB, "flip_unipartite.csv"))
    ok = FU.slope.between(0.4, 0.6)
    N["flip_uni_nobelow"] = int(((FU.below < 1e-6) & FU.p2).sum())
    N["flip_uni_bad_lo"] = float(FU[~ok].slope.min()) if (~ok).any() else float("nan")
    N["flip_uni_bad_hi"] = float(FU[~ok].slope.max()) if (~ok).any() else float("nan")
    N["upo_bubbling_ok_pct"] = 100.0 * (1 - N["upo_bubbling_fail"] / N["upo_pred_sync_bubbling"])
    R = pd.read_csv(os.path.join(TAB, "agreement_by_regime.csv"))
    lab = {"glv": "Lotka--Volterra", "ricker": "Ricker"}
    order = {"fixed": 0, "periodic": 1, "chaotic": 2}
    R = R.assign(o=R.regime.map(order)).sort_values(["model", "o"])
    N["regime_table"] = "\n".join(f"{lab[r.model]} & {r.regime} & {r.decisive:,} & {r.pct:.3f} & {r.pred_sync:,} & {r.pred_sync_fail}\\\\"
                                  for r in R.itertuples())
    V = pd.read_csv(os.path.join(TAB, "web_robustness.csv"))
    nm = {"base": "baseline ($x_q=10^{-6}$)", "xq4": "$x_q=10^{-4}$", "xq8": "$x_q=10^{-8}$", "cap6": "cap $10^{6}$",
          "cap10": "cap $10^{10}$", "Tlong": "horizon $2.2\\times10^4$", "wtd": "visit-weighted", "ahet": "mismatch $10^{-3}$"}
    V = V[V.variant.isin(nm)]
    V["o"] = V.variant.map(list(nm).index)
    V = V.sort_values(["o", "model"])
    N["webrob_table"] = "\n".join(f"{nm[r.variant]} & {lab[r.model]} & {r.n} & {r.bracket}/{r.bracket_defined} & {r.ratio_med:.2f} & ${r.onset_shift_med:+.2f}$\\\\"
                                  for r in V.itertuples())
    nb = V[V.variant != "base"]
    N["webrob_bracket_ok"] = int(nb.bracket.sum()); N["webrob_bracket_n"] = int(nb.bracket_defined.sum())
    N["web_onset_var_pct"] = 100 * N["web_onset_var_explained_by_map_gamma"]
    sds = [N[k] for k in N if k.startswith("web_onset_sd_")]
    N["web_onset_sd_min"] = float(min(sds)); N["web_onset_sd_max"] = float(max(sds))
    N["tasks_scored_all"] = N["tasks_total"] - N["tasks_infeasible"]
    N["het_small_foagree_pct"] = 100 * N["het_comp_small_foagree"]
    N["het_mut_adv_pct"] = 100 * N["het_mut_advance_frac"]
    N["mean_ricker_static_err_pct"] = 100 * N["mean_ricker_static_err_max"]
    N["mean_glv_shift_pct"] = 100 * N["mean_glv_shift_med"]
    mm = {}
    for reg, key in (("fixed", "mm_fp_ratio"),):
        mm[key] = N.get(f"mm_in_fixed_1e-03_ratio_med", np.nan)
    N.update(mm)
    N["mm_ch_big"] = 100 * N.get("mm_in_chaotic_1e-03_frac_big", np.nan)


def main():
    N = json.load(open(os.path.join(RES, "numbers.json")))
    for p in ("A", "B", "C", "D"):
        f = os.path.join(RES, f"numbers_rev_{p}.json")
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} is missing: run make_numbers_rev_{p}.py first")
        N.update(json.load(open(f)))
    for fn in (preemption, mechanisms, continuation, basin_keys, derived):
        try:
            fn(N)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", fn.__name__, e)
    json.dump(N, open(os.path.join(RES, "numbers_rev.json"), "w"), indent=1, default=float)
    print(len(N))


if __name__ == "__main__":
    main()
