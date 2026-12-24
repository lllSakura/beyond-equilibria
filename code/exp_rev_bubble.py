import os, sys, json, time
import numpy as np
import numba as nb
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets

OUT = os.path.join(HERE, "results", "rev_bubble")
os.makedirs(OUT, exist_ok=True)
PMAX = 10


@nb.njit(cache=True)
def fmap(mid, a, v):
    return v * (1.0 + a - v) if mid == 0 else v * np.exp(a - v)


@nb.njit(cache=True)
def tmult(mid, a, v, kap):
    if mid == 0:
        return 1.0 + a - (1.0 + kap) * v
    return np.exp(a - v) * (1.0 - kap * v)


@nb.njit(cache=True)
def lam_T(mid, a, kap, v0, T_trans, T):
    v = v0
    for t in range(T_trans):
        v = fmap(mid, a, v)
    acc = 0.0
    for t in range(T):
        acc += np.log(abs(tmult(mid, a, v, kap)) + 1e-300)
        v = fmap(mid, a, v)
    return acc / T


@nb.njit(cache=True)
def ftle_max(mid, a, kap, v0, T_trans, T, W):
    v = v0
    for t in range(T_trans):
        v = fmap(mid, a, v)
    best = -np.inf
    acc = 0.0
    n = 0
    for t in range(T):
        acc += np.log(abs(tmult(mid, a, v, kap)) + 1e-300)
        n += 1
        if n == W:
            if acc / W > best:
                best = acc / W
            acc = 0.0
            n = 0
        v = fmap(mid, a, v)
    return best


@nb.njit(cache=True)
def hull(mid, a, T):
    v = 0.5 * a
    for t in range(5000):
        v = fmap(mid, a, v)
    lo = np.inf
    hi = -np.inf
    for t in range(T):
        v = fmap(mid, a, v)
        lo = min(lo, v)
        hi = max(hi, v)
    return lo, hi


@nb.njit(cache=True)
def fp_iter(mid, a, v, p):
    for k in range(p):
        v = fmap(mid, a, v)
    return v


@nb.njit(cache=True)
def fp_arr(mid, a, s, p):
    out = np.empty(s.size)
    for i in range(s.size):
        out[i] = fp_iter(mid, a, s[i], p) - s[i]
    return out


def find_upos(mid, a, pmax=PMAX, ngrid=400000):
    lo, hi = hull(mid, a, 200000)
    span = hi - lo
    lo2, hi2 = lo - 1e-9 * span, hi + 1e-9 * span
    s = np.linspace(lo2, hi2, ngrid)
    orbits = []
    seen = []
    for p in range(1, pmax + 1):
        F = fp_arr(mid, a, s, p)
        idx = np.where(np.sign(F[:-1]) * np.sign(F[1:]) <= 0)[0]
        for i in idx:
            x0, x1 = s[i], s[i + 1]
            f0 = F[i]
            for _ in range(80):
                xm = 0.5 * (x0 + x1)
                fm = fp_iter(mid, a, xm, p) - xm
                if np.sign(fm) == np.sign(f0):
                    x0, f0 = xm, fm
                else:
                    x1 = xm
            x = 0.5 * (x0 + x1)
            orb = [x]
            for k in range(p - 1):
                orb.append(fmap(mid, a, orb[-1]))
            orb = np.array(orb)
            mp = p
            for q in range(1, p):
                if p % q == 0 and abs(fp_iter(mid, a, x, q) - x) < 1e-8 * max(1.0, abs(x)):
                    mp = q
                    break
            if mp != p:
                continue
            key = round(float(np.min(orb)), 7)
            if any(abs(key - k2) < 1e-6 for k2 in seen):
                continue
            if np.min(orb) < lo2 or np.max(orb) > hi2:
                continue
            seen.append(key)
            orbits.append((p, orb))
    return orbits, (lo, hi)


def upo_lams(mid, a, orbits, kaps):
    res = []
    for p, orb in orbits:
        m = np.array([[tmult(mid, a, v, k) for v in orb] for k in kaps])
        lt = np.mean(np.log(np.abs(m) + 1e-300), axis=1)
        ll = np.mean(np.log(np.abs([tmult(mid, a, v, 1.0) for v in orb]) + 1e-300))
        res.append((p, float(lt.max()), float(kaps[np.argmax(lt)]), float(ll)))
    return res


def transverse_kappas(Y, g, norm):
    A = C.coupling_matrix(Y, g, norm)
    N = A.shape[0]
    if norm == "deg":
        xh = np.full(N, 1.0 / (1.0 - g))
    else:
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
    if norm == "deg":
        kap = (1 - g * nets.p_spectrum(Y)) / (1 - g)
    else:
        sq = np.sqrt(xh)
        kap = np.linalg.eigvalsh(sq[:, None] * (np.eye(N) - A) * sq[None, :])
    i1 = np.argmin(np.abs(kap - 1.0))
    return A, xh, np.delete(kap, i1)


def net_runs(mid, A, xh, a, v0, seed, eps_list=(1e-4, 1e-7, 1e-10, 1e-13), ndir=5, T=50000, seg=500):
    N = A.shape[0]
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    al = np.full(N, float(a))
    rng = np.random.default_rng(seed)
    out = []
    for d in range(ndir):
        xi = rng.standard_normal(N)
        for eps in eps_list:
            x = v0 * xh * (1 + eps * xi)
            traj = []
            n_ext = 0
            for k in range(T // seg):
                r = C.simulate(mid, ip, ix, dv, al, w, x, seg, 1, 1, False, seed, 1e-6)
                x = r[7]
                n_ext = max(n_ext, int(np.sum(x == 0)))
                z = x / xh
                zm = w @ z
                traj.append(float(np.sqrt(w @ (z - zm) ** 2) / zm) if zm > 0 else np.inf)
            traj = np.array(traj)
            out.append(dict(dir=d, eps=eps, delta_5000=float(traj[9]), delta_end=float(traj[-1]),
                            delta_max=float(traj.max()), frac_desync=float(np.mean(traj > 1e-4)),
                            first_desync=int((np.argmax(traj > 1e-4) + 1) * seg) if np.any(traj > 1e-4) else -1,
                            resync_end=int(traj[-1] < 1e-9), n_ext=n_ext))
    return out


def point_diag(net, model, g, norm, a, NETS, seed, with_net=True):
    mid = C.MODEL_ID[model]
    A, xh, kt = transverse_kappas(NETS[net]["Y"], g, norm)
    v0 = 0.5 * a
    for _ in range(20000):
        v0 = fmap(mid, a, v0)
    L8 = np.array([np.max([lam_T(mid, a, k, v0 * (1 + 0.01 * ph), 4000, 8000) for k in np.unique(kt.round(10))])
                   for ph in range(3)])
    kc = float(np.unique(kt.round(10))[np.argmax([lam_T(mid, a, k, v0, 4000, 8000) for k in np.unique(kt.round(10))])])
    row = dict(net=net, model=model, gamma=g, norm=norm, alpha=a, kappa_crit=kc,
               lam_8e3=L8.tolist(),
               lam_1p28e5=[lam_T(mid, a, kc, v0 * (1 + 0.01 * ph), 4000, 128000) for ph in range(3)],
               lam_1p024e6=[lam_T(mid, a, kc, v0 * (1 + 0.01 * ph), 4000, 1024000) for ph in range(3)],
               lam_red=lam_T(mid, a, 1.0, v0, 4000, 1024000),
               ftle50=ftle_max(mid, a, kc, v0, 4000, 1000000, 50),
               ftle100=ftle_max(mid, a, kc, v0, 4000, 1000000, 100),
               ftle500=ftle_max(mid, a, kc, v0, 4000, 1000000, 500))
    ku = np.unique(np.r_[kt.min(), kt.max(), kc])
    orbits, (lo, hi) = find_upos(mid, a)
    U = upo_lams(mid, a, orbits, np.unique(kt.round(10)))
    row.update(hull=[lo, hi], n_upo=len(U), upos=U,
               upo_lam_max=max([u[1] for u in U]) if U else np.nan,
               upo_n_unstable=int(sum(u[1] > 0 for u in U)),
               upo_min_period_unstable=int(min([u[0] for u in U if u[1] > 0], default=-1)))
    if with_net:
        row["net_runs"] = net_runs(mid, A, xh, a, v0, seed)
    return row


def main(wid, nw):
    NETS = nets.all_networks()
    D = pd.read_csv(os.path.join(HERE, "results", "tables", "gate_disagreements.csv"))
    T = list(D[["net", "model", "gamma", "norm", "alpha"]].itertuples(index=False, name=None))
    ctrl = []
    for (n, m, g, nm, a) in T:
        for da in (-0.01, 0.01):
            ctrl.append((n, m, g, nm, round(a + da, 4)))
    jobs = [(t, True) for t in T] + [(c, False) for c in ctrl]
    for j, ((n, m, g, nm, a), wn) in enumerate(jobs):
        if j % nw != wid:
            continue
        fn = os.path.join(OUT, f"{n}__{m}__{g:+.2f}__{nm}__{a:.2f}__{'d' if wn else 'c'}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        row = point_diag(n, m, float(g), nm, float(a), NETS, seed=777 + j, with_net=wn)
        row["kind"] = "disagreement" if wn else "neighbour"
        json.dump(row, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        print(wid, n, m, g, nm, a, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
