import os, sys, json, glob
import numpy as np

W = os.environ.get("CS_WORKDIR", ".")
CODE = os.path.join(W, ".cache", "ibe")
sys.path.insert(0, CODE)
import ibe_core as C
import ibe_rev as R
import exp_rev_webs as RW

BASE = os.path.join(CODE, "results", "rev_webs", "base")
OUT = os.path.join(W, ".cache", "rev3work", "webs_departure.json")


def guild_le(mid, a, g, traj):
    v = np.array([1.0, 0.3]); v /= np.linalg.norm(v); le = 0.0
    for xP, xA in traj:
        rP = a - xP + g * xA; rA = a - xA + g * xP
        if mid == 0:
            J = np.array([[1 + rP - xP, g * xP], [g * xA, 1 + rA - xA]])
        else:
            eP, eA = np.exp(rP), np.exp(rA)
            J = np.array([[eP * (1 - xP), g * xP * eP], [g * xA * eA, eA * (1 - xA)]])
        v = J @ v; n = np.linalg.norm(v); le += np.log(n); v /= n
    return le / len(traj)


def period(series, tol=1e-7, pmax=64):
    s = np.asarray(series)
    for p in range(1, pmax + 1):
        if np.max(np.abs(s[p:] - s[:-p])) <= tol * max(1.0, np.abs(s).max()):
            return p
    return 0


def iterate(mid, A, a, x, T, rec=0):
    traj = []
    for t in range(T):
        r = a - x + A @ x
        x = x * (1 + r) if mid == 0 else x * np.exp(r)
        x[x < 1e-6] = 0.0
        if t >= T - rec:
            traj.append(x.copy())
    return x, np.array(traj)


def describe(mid, A, a, x0, nP, T=7000):
    x, tr = iterate(mid, A, a, x0.copy(), T, rec=128)
    xP, xA = tr[:, :nP], tr[:, nP:]
    wdisp = max(np.std(x[:nP]) / max(x[:nP].mean(), 1e-300), np.std(x[nP:]) / max(x[nP:].mean(), 1e-300))
    p = period(tr.mean(1)) if not np.any(x == 0) else -1
    lev = lambda v: int(1 + np.sum(np.diff(np.sort(v)) > 1e-4 * max(v.max(), 1e-300)))
    return dict(within_disp=float(wdisp), n_ext=int(np.sum(x == 0)), period=int(p),
                levels_P=lev(x[:nP]), levels_A=lev(x[nP:]))


def main():
    T, WB = RW.tasks("base")
    res = []
    for j, (name, model, g) in enumerate(T):
        fn = os.path.join(BASE, f"{name}__{model}__{g:+.2f}.json")
        d = json.load(open(fn))
        sm = d["summary"]
        th = 2 * (1 - g) / (1 + g)
        post = [r for r in sorted(d["rows"], key=lambda r: r["alpha"]) if r["alpha"] > th + 0.01]
        hits = [r["alpha"] for r in post if r["within_disp"] > 1e-6 or r["n_ext"] > 0]
        a2o = min(hits) if hits else np.nan
        if not (np.isfinite(a2o) and a2o < sm["a_cl"] - 0.0201):
            continue
        a = a2o
        row = next(r for r in d["rows"] if abs(r["alpha"] - a) < 1e-9)
        Y, nP = WB[name]["Y"], WB[name]["nP"]
        mid = C.MODEL_ID[model]
        A = g * Y / Y.sum(1)[:, None]
        N = len(Y)
        traj, t_ext, _ = R.guild_orbit_c(mid, a, g, 1e-3, 3000, 4000, 1e-6, 1e8)
        gp = period(traj[:, 0])
        gle = guild_le(mid, a, g, traj)
        rng = np.random.default_rng(5000 + j); xi = rng.standard_normal(N)
        xs = a / (1 - g)
        U = describe(mid, A, a, xs * (1 + 1e-7 * xi), nP)
        x0 = np.empty(N); x0[:nP] = traj[-1, 0]; x0[nP:] = traj[-1, 1]
        S = describe(mid, A, a, x0 * (1 + 1e-7 * xi), nP)
        rb = np.random.default_rng(777 + j); k2g = 0; kother = 0; kext = 0
        for _ in range(20):
            o = describe(mid, A, a, xs * (1 + 1e-7 * rb.standard_normal(N)), nP)
            if o["n_ext"] > 0: kext += 1
            elif o["within_disp"] < 1e-6: k2g += 1
            else: kother += 1
        res.append(dict(net=name, model=model, gamma=g, synthetic=name.startswith("BIP"), alpha_d=a,
                        alpha_perp=sm["alpha_perp_th"], a_cl=sm["a_cl"], cl_lam=row.get("cl_lam_max"),
                        guild_period=gp, guild_le=float(gle), U=U, S=S, basin_2g=k2g, basin_other=kother, basin_ext=kext))
        print(name, model, g, a, "guild p", gp, "le %.3f" % gle, "U", U, "S", S, "basin", k2g, kother, kext, flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("cases", len(res))


if __name__ == "__main__":
    main()
