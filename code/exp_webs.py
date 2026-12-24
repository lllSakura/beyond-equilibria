import os, sys, json, time
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "webs")
os.makedirs(OUT, exist_ok=True)
GAMMAS = [0.1, 0.2, 0.3, 0.4]
MODELS = ["glv", "ricker"]
AGRID = {"glv": np.round(np.arange(0.30, 3.2001, 0.01), 4), "ricker": np.round(np.arange(0.30, 4.5001, 0.01), 4)}
XQ = 1e-6


@nb.njit(cache=True)
def guild_orbit(mid, alpha, gam, eps, T_trans, T_rec, xq):
    xs = alpha / (1.0 - gam)
    xP = xs * (1 + eps)
    xA = xs * (1 - eps)
    traj = np.zeros((T_rec, 2))
    for t in range(T_trans + T_rec):
        rP = alpha - xP + gam * xA
        rA = alpha - xA + gam * xP
        if mid == 0:
            nP = xP * (1 + rP)
            nA = xA * (1 + rA)
        else:
            nP = xP * np.exp(min(rP, 700.0))
            nA = xA * np.exp(min(rA, 700.0))
        if nP < xq or nA < xq or not np.isfinite(nP) or not np.isfinite(nA) or nP > 1e8 or nA > 1e8:
            return traj, t
        xP = nP
        xA = nA
        if t >= T_trans:
            traj[t - T_trans, 0] = xP
            traj[t - T_trans, 1] = xA
    return traj, -1


@nb.njit(cache=True)
def cluster_msf(mid, alpha, gam, traj, ps):
    T = traj.shape[0]
    out = np.zeros(ps.size)
    for k in range(ps.size):
        p = ps[k]
        u0 = 0.6
        u1 = 0.8
        acc = 0.0
        for t in range(T):
            xP = traj[t, 0]
            xA = traj[t, 1]
            rP = alpha - xP + gam * xA
            rA = alpha - xA + gam * xP
            if mid == 0:
                gP = 1 + rP
                gA = 1 + rA
                gpP = 1.0
                gpA = 1.0
            else:
                gP = np.exp(rP)
                gA = np.exp(rA)
                gpP = gP
                gpA = gA
            dP = gP - xP * gpP
            dA = gA - xA * gpA
            n0 = dP * u0 + gam * p * xP * gpP * u1
            n1 = gam * p * xA * gpA * u0 + dA * u1
            nr = np.sqrt(n0 * n0 + n1 * n1)
            if nr == 0.0:
                nr = 1e-300
            acc += np.log(nr)
            u0 = n0 / nr
            u1 = n1 / nr
        out[k] = acc / T
    return out


def run_task(name, model, g, Y, nP, seed):
    mid = C.MODEL_ID[model]
    A = C.coupling_matrix(Y, g, "deg")
    N = A.shape[0]
    w = C.gbb_weights(A)
    WP, WA = w[:nP].sum(), w[nP:].sum()
    p = nets.p_spectrum(Y)
    pin = p[np.abs(p) < 1 - 1e-9]
    pu = np.unique(np.round(pin, 10))
    ip, ix, dv = C.to_csr(A)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    rows = []
    for a in AGRID[model]:
        a = float(a)
        traj, t_ext = guild_orbit(mid, a, g, 1e-3, 3000, 4000, XQ)
        row = dict(net=name, model=model, gamma=g, alpha=a, WP=float(WP), WA=float(WA), nP=int(nP), N=int(N),
                   guild_ext=int(t_ext >= 0))
        if t_ext < 0:
            lam = cluster_msf(mid, a, g, traj, pu)
            row.update(cl_lam_max=float(lam.max()) if lam.size else -np.inf,
                       guild_amp=float(np.ptp(traj[-64:, 0]) + np.ptp(traj[-64:, 1])),
                       guild_ndist=int(C.n_distinct(traj[-128:, 0], 1e-7)))
        xs = a / (1 - g)
        x0 = xs * (1 + 1e-7 * xi)
        res = C.simulate(mid, ip, ix, dv, np.full(N, a), w, x0, 5000, 2000, 64, False, seed, XQ)
        xe_keep, m, var, vxe, n_ext, _, disp, xf, t_first, d_trans = res
        dP = np.std(xf[:nP]) / max(np.mean(xf[:nP]), 1e-300)
        dA = np.std(xf[nP:]) / max(np.mean(xf[nP:]), 1e-300)
        row.update(n_ext=int(n_ext), t_first_ext=int(t_first), within_disp=float(max(dP, dA)),
                   d_trans=float(d_trans), var_xeff=float(vxe), node_sd_w=float(w @ np.sqrt(var)),
                   xeff_mean=float(w @ m), net_ndist=int(C.n_distinct(xe_keep, 1e-7)))
        rows.append(row)
    return rows


def main(wid, nw):
    W = nets.webs()
    S = nets.synthetic()
    W["BIP_60x90"] = S["BIP_60x90"]
    T = [(n, m, g) for n in sorted(W) for m in MODELS for g in GAMMAS]
    for j, (name, model, g) in enumerate(T):
        fn = os.path.join(OUT, f"{name}__{model}__{g:+.2f}.json")
        lock = fn + ".lock"
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        rows = run_task(name, model, g, W[name]["Y"], W[name]["nP"], seed=5000 + j)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, name, model, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
