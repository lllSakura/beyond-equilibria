import os, glob, json
import numpy as np
import pandas as pd

W = os.environ.get("CS_WORKDIR", ".")
SRC = os.path.join(W, ".cache", "ibe", "results", "rev_fss")


def load():
    F = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(os.path.join(SRC, "*.json")))])
    F = F[F.get("status", pd.Series("ok", index=F.index)).fillna("ok") != "infeasible"]
    return F[F.n_ext == 0].copy()


def published_slopes(F):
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
        rows.append(dict(fam=fam, model=mdl, gamma=g, n=len(d), slope=b, slope_neff=bh, lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5), R_med=float(d.ratio_R.median()), ac1_med=float(d.ac1.median())))
    return pd.DataFrame(rows)


def realization_spread(F):
    rows = []
    rng = np.random.default_rng(11)
    for (fam, mdl, g), d in F.groupby(["fam", "model", "gamma"]):
        if d.N.nunique() < 3:
            continue
        per = d.groupby("N").var_xeff
        cv = per.std(ddof=1) / per.mean()
        mm = per.max() / per.min()
        med = per.median()
        b_med = np.polyfit(np.log(med.index.values.astype(float)), np.log(med.values), 1)[0]
        x = np.log(d.N.values.astype(float)); y = np.log(d.var_xeff.values)
        groups = [np.where(d.N.values == n)[0] for n in sorted(d.N.unique())]
        bs = []
        for _ in range(2000):
            i = np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in groups])
            bs.append(np.polyfit(x[i], y[i], 1)[0])
        rows.append(dict(fam=fam, model=mdl, gamma=g, n=len(d), sizes=int(d.N.nunique()),
                         runs_per_size_min=int(d.groupby("N").size().min()), runs_per_size_max=int(d.groupby("N").size().max()),
                         cv_median=float(cv.median()), cv_max=float(cv.max()), maxmin_median=float(mm.median()),
                         maxmin_max=float(mm.max()), slope_median_fit=float(b_med),
                         strat_lo=float(np.percentile(bs, 2.5)), strat_hi=float(np.percentile(bs, 97.5))))
    return pd.DataFrame(rows)
