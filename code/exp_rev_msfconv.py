import os, sys, time
import numpy as np
import numba as nb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_gate as EG
import exp_rev_bubble as B
import msf_hist as MH

OUT = os.path.join(HERE, "results", "rev_msfconv")
os.makedirs(OUT, exist_ok=True)
KGRID = np.round(np.arange(-1.5, 3.0 + 1e-9, 1e-3), 6)
T_TR, T_REC = 10000, 1024000


@nb.njit(cache=True)
def lam_grid(mid, a, kg, v0, T_tr, T):
    v = v0
    for t in range(T_tr):
        v = v * (1.0 + a - v) if mid == 0 else v * np.exp(a - v)
        if not (v > 0.0 and v < 1e6):
            return np.full(kg.size, np.nan), np.nan
    acc = np.zeros(kg.size)
    le = 0.0
    for t in range(T):
        if mid == 0:
            c = 1.0 + a - v
            le += np.log(abs(1.0 + a - 2.0 * v) + 1e-300)
            for k in range(kg.size):
                acc[k] += np.log(abs(c - kg[k] * v) + 1e-300)
            v = v * c
        else:
            e = np.exp(a - v)
            le += np.log(abs(e * (1.0 - v)) + 1e-300)
            la = a - v
            for k in range(kg.size):
                acc[k] += la + np.log(abs(1.0 - kg[k] * v) + 1e-300)
            v = v * e
        if not (v > 0.0 and v < 1e6):
            return np.full(kg.size, np.nan), np.nan
    return acc / T, le / T


def main(wid, nw):
    jobs = [(m, float(a)) for m in ("glv", "ricker") for a in EG.AGRID[m]]
    for j, (m, a) in enumerate(jobs):
        if j % nw != wid:
            continue
        fn = os.path.join(OUT, f"{m}__{a:.2f}.npz")
        if os.path.exists(fn):
            continue
        mid = 0 if m == "glv" else 1
        t0 = time.time()
        L = []
        LE = []
        lo, hi = B.hull(mid, a, 200000)
        lo, hi = lo - 1e-9 * (1 + abs(lo)), hi + 1e-9 * (1 + abs(hi))
        for ph in range(3):
            v0 = 0.5 * a * (1 + 0.1 * ph) if a > 0 else 0.1
            H, S, le, esc = MH.hist_orbit(mid, a, v0, T_TR + 1013 * ph, 3400000, 50000, lo, hi)
            if esc or not np.isfinite(lo):
                L.append(np.full(KGRID.size, np.nan))
                LE.append(np.nan)
                continue
            L.append(MH.lam_from_hist(mid, a, H, S, KGRID))
            LE.append(le)
        np.savez_compressed(fn + ".tmp.npz", lam=np.array(L), le=np.array(LE), kgrid=KGRID, alpha=a)
        os.replace(fn + ".tmp.npz", fn)
        print(wid, m, a, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
