import os, sys, json, glob
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_numbers_rev as MR
import exp_rev_bubble as B
import nets
RES = MR.RES; TAB = MR.TAB


def load_msf():
    T = {}
    for f in glob.glob(os.path.join(RES, "rev_msfconv", "*.npz")):
        d = np.load(f)
        m = os.path.basename(f).split("__")[0]
        T[(m, round(float(d["alpha"]), 2))] = (d["lam"], d["le"], d["kgrid"])
    return T


def main():
    N = {}
    NETS = nets.all_networks()
    g, a, st = MR.load_atlas()
    KP = pd.read_csv(os.path.join(TAB, "kappa_partition.csv"))
    a = a.merge(KP[["net", "model", "gamma", "norm", "cls"]], on=["net", "model", "gamma", "norm"], how="left")
    b = a[(a.red_extinct == 0) & (a.cls.isin(["stable", "unstable"]))].copy()
    T = load_msf()
    cache = os.path.join(TAB, "conv_rescored_cache.csv")
    if os.path.exists(cache):
        O = pd.read_csv(cache, index_col=0)
    else:
        out = []
        for (net, model, gam, norm), d in b.groupby(["net", "model", "gamma", "norm"]):
            _, _, kt = B.transverse_kappas(NETS[net]["Y"], float(gam), norm)
            ku = np.unique(kt.round(9))
            for idx, al in zip(d.index, d.alpha.values):
                L, LE, kg = T[(model, round(al, 2))]
                vals = np.vstack([np.interp(ku, kg, L[p]) for p in range(3)])
                out_of_grid = (ku < kg[0]) | (ku > kg[-1])
                if out_of_grid.any():
                    import ibe_core as C
                    mid = C.MODEL_ID[model]
                    v0 = 0.5 * al
                    _, Ld, esc = C.msf_orbit(mid, float(al), ku[out_of_grid].astype(float), 10000, 200000, float(v0))
                    for p in range(3):
                        vals[p, out_of_grid] = Ld
                Lm = vals.mean(axis=0)
                if not np.isfinite(Lm).any():
                    out.append((idx, np.nan, np.nan, float(np.nanmean(LE))))
                    continue
                j = int(np.nanargmax(Lm))
                out.append((idx, float(Lm[j]), float(np.std(vals[:, j])), float(np.nanmean(LE))))
        O = pd.DataFrame(out, columns=["idx", "lam_conv", "lam_conv_sd", "le_conv"]).set_index("idx")
        O.to_csv(cache)
    b = b.join(O)
    b[["net", "model", "gamma", "norm", "alpha", "lam_max", "lam_conv", "lam_conv_sd", "le_conv", "obs"]].to_csv(
        os.path.join(TAB, "conv_rescored.csv"), index=False)
    b["marg_conv"] = b.lam_conv.abs() < np.maximum(MR.MARG, 3 * b.lam_conv_sd)
    b["pred_conv"] = np.where(b.lam_conv < 0, "sync", "desync")
    dec = b[~b.marg_conv & (b.obs != "amb")]
    N["conv_decisive"] = int(len(dec)); N["conv_agree"] = int((dec.pred_conv == dec.obs).sum())
    N["conv_disagree"] = int((dec.pred_conv != dec.obs).sum()); N["conv_marg"] = int(b.marg_conv.sum())
    N["conv_sign_changes"] = int(((b.lam_conv < 0) != (b.lam_max < 0)).sum())
    N["conv_absdiff_med"] = float((b.lam_conv - b.lam_max).abs().median())
    N["conv_absdiff_p99"] = float((b.lam_conv - b.lam_max).abs().quantile(0.99))
    ch = b[b.le_conv > 0.01]
    N["conv_absdiff_chaotic_med"] = float((ch.lam_conv - ch.lam_max).abs().median())
    N["conv_absdiff_chaotic_p99"] = float((ch.lam_conv - ch.lam_max).abs().quantile(0.99))
    N["conv_sd_chaotic_med"] = float(ch.lam_conv_sd.median())
    dd = dec[dec.pred_conv != dec.obs]
    dd[["net", "model", "gamma", "norm", "alpha", "lam_max", "lam_conv", "lam_conv_sd", "obs", "d_trans"]].to_csv(os.path.join(TAB, "conv_disagreements.csv"), index=False)
    U = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, "rev_upo", "*.csv")) if os.path.getsize(f) > 5])
    U["alpha"] = U.alpha.round(2)
    bb = b.assign(alpha=b.alpha.round(2)).merge(U[["net", "model", "gamma", "norm", "alpha", "upo_lam_max", "upo_p", "upo_n_unstable", "n_upo"]],
                                                on=["net", "model", "gamma", "norm", "alpha"], how="inner")
    bb = bb[~bb.marg_conv & (bb.obs != "amb")]
    ps = bb[bb.pred_conv == "sync"]
    N["upo_pred_sync_n"] = int(len(ps))
    N["upo_pred_sync_strict"] = int((ps.upo_lam_max < 0).sum())
    N["upo_pred_sync_bubbling"] = int((ps.upo_lam_max >= 0).sum())
    N["upo_strict_fail"] = int(((ps.upo_lam_max < 0) & (ps.obs == "desync")).sum())
    N["upo_bubbling_fail"] = int(((ps.upo_lam_max >= 0) & (ps.obs == "desync")).sum())
    N["upo_n_orbits_med"] = float(bb.n_upo.median())
    ps[["net", "model", "gamma", "norm", "alpha", "lam_conv", "upo_lam_max", "upo_p", "obs"]].to_csv(os.path.join(TAB, "chaotic_pred_sync_upo.csv"), index=False)
    sc = b[(b.le_conv > 0.01) & (b.obs == "sync") & (~b.marg_conv)]
    N["syncchaos_points"] = int(len(sc)); N["syncchaos_tasks"] = int(sc.groupby(["net", "model", "gamma", "norm"]).ngroups)
    N["syncchaos_nets"] = int(sc.net.nunique()); N["syncchaos_all_comp"] = bool((sc.gamma < 0).all())
    sc2 = sc.assign(alpha=sc.alpha.round(2)).merge(U[["net", "model", "gamma", "norm", "alpha", "upo_lam_max"]], on=["net", "model", "gamma", "norm", "alpha"], how="left")
    N["syncchaos_strict"] = int((sc2.upo_lam_max < 0).sum()); N["syncchaos_bubbling"] = int((sc2.upo_lam_max >= 0).sum())
    json.dump(N, open(os.path.join(RES, "numbers_rev_B.json"), "w"), indent=1)
    for k, v in N.items():
        print(k, v)


if __name__ == "__main__":
    main()
