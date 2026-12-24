import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import nets
from exp_webs import guild_orbit, GAMMAS, MODELS, AGRID, XQ

OUT = os.path.join(HERE, "results", "webs2")
os.makedirs(OUT, exist_ok=True)
T1 = 5000


def run_task(name, model, g, Y, nP, seed):
    mid = C.MODEL_ID[model]
    A = C.coupling_matrix(Y, g, "deg")
    N = A.shape[0]
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    a_perp = 2 * (1 - g) / (1 + g)
    rows = []
    for a in AGRID[model]:
        a = float(a)
        if a <= a_perp + 0.005:
            continue
        traj, t_ext = guild_orbit(mid, a, g, 1e-3, 3000, 64, XQ)
        if t_ext >= 0:
            rows.append(dict(net=name, model=model, gamma=g, alpha=a, guild_ext=1))
            break
        xP, xA = traj[-1]
        x0 = np.empty(N)
        x0[:nP] = xP
        x0[nP:] = xA
        x0 *= (1 + 1e-7 * xi)
        r = C.simulate(mid, ip, ix, dv, np.full(N, a), w, x0, T1, 1, 2, False, seed, XQ)
        xf = r[7]
        n_ext = int(np.sum(xf == 0))
        dP = np.std(xf[:nP]) / max(np.mean(xf[:nP]), 1e-300)
        dA = np.std(xf[nP:]) / max(np.mean(xf[nP:]), 1e-300)
        rows.append(dict(net=name, model=model, gamma=g, alpha=a, guild_ext=0, n_ext=n_ext,
                         within=float(max(dP, dA)) if n_ext == 0 else np.inf))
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
        rows = run_task(name, model, g, W[name]["Y"], W[name]["nP"], seed=7000 + j)
        json.dump(rows, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(lock)
        print(wid, name, model, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
