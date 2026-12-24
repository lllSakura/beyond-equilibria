import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "hetero")
os.makedirs(OUT, exist_ok=True)
GAMMAS = [-1.0, -0.5, -0.2, -0.05]
SIGMAS = [0.05, 0.1, 0.2, 0.3]
NREP = 10


def parts(Y, g, norm, ahat):
    N = len(Y)
    k = Y.sum(1)
    A = C.coupling_matrix(Y, g, norm)
    B = np.eye(N) - A
    xh = np.linalg.solve(B, ahat)
    if norm == "deg":
        Dg = xh / k
        S0 = np.diag(k) - g * Y
    else:
        Dg = xh.copy()
        S0 = B
    return A, B, xh, Dg, S0


def spectrum(Dg, S0):
    s = np.sqrt(Dg)
    H = s[:, None] * S0 * s[None, :]
    lam, Phi = np.linalg.eigh(H)
    return lam, Phi


def run_task(name, Y, norm, g, seed):
    N = len(Y)
    rng = np.random.default_rng(seed)
    one = np.ones(N)
    A, B, xh0, Dg0, S0 = parts(Y, g, norm, one)
    rows = []
    base = dict(net=name, N=N, norm=norm, gamma=g)
    if np.any(xh0 <= 0):
        return [dict(base, status="infeasible")]
    lam0, Phi0 = spectrum(Dg0, S0)
    if lam0[0] <= 0:
        return [dict(base, status="unstable")]
    w = C.gbb_weights(A)
    s0 = np.sqrt(Dg0)
    R = s0[:, None] * Phi0
    Linv = (Phi0 / s0[:, None]).T
    k0 = lam0[-1]
    r0 = R[:, -1]
    l0 = Linv[-1]
    gap = lam0[-1] - lam0[-2]
    ipr0 = float(N * np.sum(r0 ** 4) / np.sum(r0 ** 2) ** 2)
    a_red0 = 2.0 / 1.0
    rows.append(dict(base, status="ok", sigma=0.0, rep=0, kappa0=float(k0), gap=float(gap), a_c=float(2 / k0),
                     a_red=a_red0, a_first=float(2 / k0), a_second=float(2 / k0), a_loc=2.0, ipr=ipr0,
                     kappa_min=float(lam0[0]), pi_w_l1=float(np.abs(l0 / l0.sum() - w).sum())))
    for sig in SIGMAS:
        for rep in range(NREP):
            xi = np.clip(rng.standard_normal(N), -2.5, 2.5)
            ahat = 1 + sig * xi
            _, _, xh, Dg, _ = parts(Y, g, norm, ahat)
            if np.any(xh <= 0):
                rows.append(dict(base, status="infeasible", sigma=sig, rep=rep))
                continue
            lam, Phi = spectrum(Dg, S0)
            if lam[0] <= 0:
                rows.append(dict(base, status="unstable", sigma=sig, rep=rep))
                continue
            kap = lam[-1]
            r = np.sqrt(Dg) * Phi[:, -1]
            ipr = float(N * np.sum(r ** 4) / np.sum(r ** 2) ** 2)
            eta = np.linalg.solve(B, xi)
            if norm == "deg":
                V_r0 = eta * (B @ r0)
                l0V = (l0 * eta) @ B
            else:
                V_r0 = eta * (B @ r0)
                l0V = (l0 * eta) @ B
            row0 = l0V @ R
            col0 = Linv @ V_r0
            k1 = row0[-1]
            k2 = np.sum(row0[:-1] * col0[:-1] / (k0 - lam0[:-1]))
            kw = xh * (Y.sum(1) if norm == "deg" else 1.0)
            a_bound = 2.0 / max(xh.max(), float(kw @ ahat / kw.sum()))
            rows.append(dict(base, status="ok", sigma=sig, rep=rep, kappa0=float(k0), gap=float(gap),
                             a_bound=float(a_bound), a_xmax=float(2.0 / xh.max()),
                             a_c=float(2 / kap), a_red=float(2 / (w @ ahat)), a_first=float(2 / (k0 + sig * k1)),
                             a_second=float(2 / (k0 + sig * k1 + sig ** 2 * k2)), a_loc=float(2 / ahat.max()),
                             ipr=ipr, kappa_min=float(lam[0]), k1=float(k1), k2=float(k2),
                             w_mean_xi=float(w @ xi), l_mean_xi=float(l0 @ xi / l0.sum()),
                             var_xi_l=float((l0 / l0.sum()) @ (xi - l0 @ xi / l0.sum()) ** 2)))
    return rows


def sim_check(Y, norm, g, sig, seed, model="glv"):
    N = len(Y)
    rng = np.random.default_rng(seed)
    xi = np.clip(rng.standard_normal(N), -2.5, 2.5)
    ahat = 1 + sig * xi
    A, B, xh, Dg, S0 = parts(Y, g, norm, ahat)
    lam, _ = spectrum(Dg, S0)
    ac = 2 / lam[-1]
    out = {}
    for f in (0.98, 1.02):
        a = f * ac
        xs = a * xh
        res = C.run_network(model, A, a * ahat, x0=xs * (1 + 1e-6 * rng.standard_normal(N)), T_trans=3000,
                            T_rec=500, seed=seed)
        out[f] = float(np.max(np.abs(res["xfinal"] - xs) / xs))
    return ac, out


def main(wid, nw):
    NETS = nets.synthetic()
    NETS.update(nets.empirical_unipartite())
    T = [(n, norm, g) for n in sorted(NETS) for norm in ("deg", "raw") for g in GAMMAS]
    for j, (name, norm, g) in enumerate(T):
        fn = os.path.join(OUT, f"{name}__{norm}__{g:+.2f}.json")
        lock = fn + ".lock"
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = run_task(name, NETS[name]["Y"], norm, g, seed=9000 + j)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, name, norm, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
