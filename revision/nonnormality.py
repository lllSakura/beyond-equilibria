import numpy as np, pandas as pd
import ibe_core as C, nets


def factors(Y, g, norm):
    N = len(Y); A = C.coupling_matrix(Y, g, norm); k = Y.sum(1)
    if norm == "deg":
        xh = np.full(N, 1.0 / (1.0 - g)); Gd = xh / k; S = np.diag(k) - g * Y
    else:
        xh = np.linalg.solve(np.eye(N) - A, np.ones(N))
        if np.any(xh <= 0):
            return None
        Gd = xh.copy(); S = np.eye(N) - A
    sq = np.sqrt(Gd)
    lam, Q = np.linalg.eigh(sq[:, None] * S * sq[None, :])
    R = sq[:, None] * Q
    w = C.gbb_weights(A)
    sv = np.linalg.svd(np.sqrt(w)[:, None] * (R / xh[:, None]), compute_uv=False)
    return dict(condR=float(np.sqrt(Gd.max() / Gd.min())), K_W=float(sv.max() / sv.min()), kmin=float(lam.min()))


def main():
    NETS = nets.all_networks(); rows = []
    for name, d in NETS.items():
        for g in (-2.0, -1.0, -0.5, -0.2, 0.2, 0.4):
            rows.append(dict(net=name, cls=d["cls"], norm="deg", gamma=g, **factors(d["Y"], g, "deg")))
        if d["cls"] != "web":
            for g in (-0.5, -0.2, 0.2):
                f = factors(d["Y"], g, "raw")
                if f:
                    rows.append(dict(net=name, cls=d["cls"], norm="raw", gamma=g, **f))
    K = pd.DataFrame(rows); K.to_csv("nonnormality_factors.csv", index=False)
    print(len(K), "configurations; max K_W", K.K_W.max(), "median", K.K_W.median())
    Y = NETS["karate"]["Y"]; g = -0.5; N = len(Y); A = C.coupling_matrix(Y, g, "deg")
    M0 = np.full(N, 1 / (1 - g))[:, None] * (np.eye(N) - A)
    kap, Rv = np.linalg.eig(M0); kap = kap.real; Rv = Rv.real
    a = 3.0; s = 0.5 * a
    for _ in range(2000):
        s = s * np.exp(a - s)
    P = np.eye(N); D = np.ones(N)
    for _ in range(60):
        gr = np.exp(a - s); P = (gr * np.eye(N) - s * gr * M0) @ P; D = D * (gr * (1 - kap * s)); s = s * gr
    print("relative error:", np.linalg.norm(P - Rv @ np.diag(D) @ np.linalg.inv(Rv)) / np.linalg.norm(P))


if __name__ == "__main__":
    main()
