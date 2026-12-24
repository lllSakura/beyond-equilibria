import os, sys, json, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets
import make_numbers as MN
import exp_rev_bubble as B

OUT = os.path.join(HERE, "results", "rev_upo")
os.makedirs(OUT, exist_ok=True)


def main(wid, nw):
    g = MN.load_dir("gate")
    g["norm"] = g["norm"].fillna("deg")
    g = g[g.red_extinct == 0].copy()
    g = MN.classify(g)
    g = g[(g.obs != "amb") & (~g.marg) & (g.red_le > 0.01)]
    NETS = nets.all_networks()
    keys = sorted(set(zip(g.model, g.alpha)))
    keys = [k for i, k in enumerate(keys) if i % nw == wid]
    for (model, a) in keys:
        fn = os.path.join(OUT, f"{model}__{a:.2f}.csv")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        mid = C.MODEL_ID[model]
        orbits, (lo, hi) = B.find_upos(mid, float(a))
        sub = g[(g.model == model) & (g.alpha == a)]
        rows = []
        for (net, gam, norm), d in sub.groupby(["net", "gamma", "norm"]):
            _, _, kt = B.transverse_kappas(NETS[net]["Y"], float(gam), norm)
            ku = np.unique(kt.round(10))
            best, bp, bk, nunst, minp = -np.inf, -1, np.nan, 0, 99
            for p, orb in orbits:
                if mid == 0:
                    m = 1.0 + a - (1.0 + ku[:, None]) * orb[None, :]
                else:
                    m = np.exp(a - orb)[None, :] * (1.0 - ku[:, None] * orb[None, :])
                lt = np.mean(np.log(np.abs(m) + 1e-300), axis=1)
                j = int(np.argmax(lt))
                if lt[j] > 0:
                    nunst += 1
                    minp = min(minp, p)
                if lt[j] > best:
                    best, bp, bk = float(lt[j]), p, float(ku[j])
            r = d.iloc[0]
            rows.append(dict(net=net, model=model, gamma=gam, norm=norm, alpha=a, lam_max=r.lam_max, red_le=r.red_le,
                             obs=r.obs, pred=r.pred, n_upo=len(orbits), upo_lam_max=best, upo_p=bp, upo_kappa=bk,
                             upo_n_unstable=nunst, upo_min_p_unstable=minp if nunst else -1))
        pd.DataFrame(rows).to_csv(fn + ".tmp", index=False)
        os.replace(fn + ".tmp", fn)
        print(wid, model, a, len(orbits), f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
