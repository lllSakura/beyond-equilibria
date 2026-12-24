import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "rev_hetero")
os.makedirs(OUT, exist_ok=True)
GAMMAS = [-1.0, -0.5, -0.2, -0.05, 0.05, 0.2]
SIGMAS = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3]
NREP = 10


def parts(Y, g, norm, ahat):
    N = len(Y)
    k = Y.sum(1)
    A = C.coupling_matrix(Y, g, norm)
    B = np.eye(N) - A
    xh = np.linalg.solve(B, ahat)
    if norm == "deg":
        Dg, S0 = xh / k, np.diag(k) - g * Y
    else:
        Dg, S0 = xh.copy(), B
    return A, B, xh, Dg, S0


def spec(Dg, S0):
    s = np.sqrt(Dg)
    lam, Phi = np.linalg.eigh(s[:, None] * S0 * s[None, :])
    return lam, Phi, s[:, None] * Phi


def ipr(v):
    v = np.asarray(v)
    return float(len(v) * np.sum(v ** 4) / np.sum(v ** 2) ** 2)


def run_task(name, Y, norm, g, seed):
    N = len(Y)
    k = Y.sum(1)
    one = np.ones(N)
    A, B, xh0, Dg0, S0 = parts(Y, g, norm, one)
    base = dict(net=name, N=N, norm=norm, gamma=g)
    if np.any(xh0 <= 0):
        return [dict(base, status="infeasible_baseline")]
    lam0, Phi0, R0 = spec(Dg0, S0)
    if lam0[0] <= 0:
        return [dict(base, status="unstable_baseline", kappa_min=float(lam0[0]))]
    w = C.gbb_weights(A)
    ic = N - 1
    kc0 = lam0[ic]
    rc0 = R0[:, ic]
    lc0 = Phi0[:, ic] / np.sqrt(Dg0)
    gap = lam0[-1] - lam0[-2]
    e0, U0 = np.linalg.eigh(S0)
    S0h = (U0 * np.sqrt(np.maximum(e0, 0))) @ U0.T
    rows = [dict(base, status="ok", ens="none", sigma=0.0, rep=0, kappa0=float(kc0), gap=float(gap),
                 kappa_min0=float(lam0[0]), ipr_r=ipr(rc0), ipr_sym=ipr(Phi0[:, ic]), S0_pd=bool(e0.min() > 0),
                 a_c=float(2 / lam0[-1]))]
    BR = B @ R0
    rng = np.random.default_rng(seed)
    kz = (np.log(k) - np.log(k).mean()) / max(np.log(k).std(), 1e-12)
    ens = [("iid", r) for r in range(NREP)] + [("deg", 0)]
    for sig in SIGMAS:
        for (en, rep) in ens:
            xi = np.clip(rng.standard_normal(N), -2.5, 2.5) if en == "iid" else np.clip(kz, -2.5, 2.5)
            ahat = 1 + sig * xi
            row = dict(base, ens=en, sigma=sig, rep=rep, kappa0=float(kc0), gap=float(gap))
            _, _, xh, Dg, _ = parts(Y, g, norm, ahat)
            if np.any(ahat <= 0):
                rows.append(dict(row, status="nonpositive_alpha"))
                continue
            if np.any(xh <= 0):
                rows.append(dict(row, status="infeasible"))
                continue
            lam, Phi, Rr = spec(Dg, S0)
            if lam[0] <= 0:
                rows.append(dict(row, status="unstable"))
                continue
            kap = lam[-1]
            eta = (xh - xh0) / sig
            rho = xh / xh0
            Linv = (Phi0 / np.sqrt(Dg0)[:, None]).T
            rowv = (Linv[ic] * eta) @ BR
            colv = Linv @ (eta * BR[:, ic])
            k1 = rowv[ic]
            others = np.arange(N) != ic
            k2 = float(np.sum(rowv[others] * colv[others] / (kc0 - lam0[others])))
            if norm == "deg":
                Dl = eta / k
            else:
                Dl = eta
            Vn = float(np.max(np.abs(np.linalg.eigvalsh(S0h @ (Dl[:, None] * S0h))))) if e0.min() > 0 else np.nan
            rc = Rr[:, -1]
            ov = float(abs(rc @ rc0) / (np.linalg.norm(rc) * np.linalg.norm(rc0)))
            a_red = 2.0 / float(w @ ahat)
            rows.append(dict(row, status="ok", a_c=float(2 / kap), a_red=a_red,
                             a_first=float(2 / (kc0 + sig * k1)), a_second=float(2 / (kc0 + sig * k1 + sig ** 2 * k2)),
                             k1=float(k1), k2=k2, w_xi=float(w @ xi), kdeg_xi=float(k @ xi / k.sum()),
                             ost_lo=float(2 / (kc0 * rho.max())), ost_hi=float(2 / (kc0 * rho.min())),
                             a_varbound=float(2.0 / max(xh.max(), float((xh * (k if norm == "deg" else 1.0)) @ ahat
                                                             / (xh * (k if norm == "deg" else 1.0)).sum()))),
                             Vnorm=Vn, pert_ratio=float(sig * Vn / gap) if np.isfinite(Vn) else np.nan,
                             zeta=float(sig / gap), overlap=ov, ipr_r=ipr(rc), ipr_sym=ipr(Phi[:, -1]),
                             part=float(N / ipr(rc)), kappa_min=float(lam[0])))
    return rows


def main(wid, nw):
    NETS = nets.synthetic()
    NETS.update(nets.empirical_unipartite())
    T = [(n, norm, g) for n in sorted(NETS) for norm in ("deg", "raw") for g in GAMMAS]
    T.sort(key=lambda t: len(NETS[t[0]]["Y"]))
    for j, (name, norm, g) in enumerate(T):
        fn = os.path.join(OUT, f"{name}__{norm}__{g:+.2f}.json")
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(fn + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = run_task(name, NETS[name]["Y"], norm, g, seed=19000 + j)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(fn + ".lock")
        print(wid, name, norm, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
