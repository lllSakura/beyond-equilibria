import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nets
import exp_hetero as EH

OUT = os.path.join(HERE, "results", "hetcheck.json")


def main(n=40, seed=2026):
    NETS = nets.synthetic()
    NETS.update(nets.empirical_unipartite())
    names = sorted(n_ for n_ in NETS if len(NETS[n_]["Y"]) <= 700)
    rng = np.random.default_rng(seed)
    rows = []
    tries = 0
    while len(rows) < n and tries < 400:
        tries += 1
        name = names[rng.integers(len(names))]
        norm = ["deg", "raw"][rng.integers(2)]
        g = [-1.0, -0.5, -0.2, -0.05][rng.integers(4)]
        sig = [0.05, 0.1, 0.2, 0.3][rng.integers(4)]
        s = int(rng.integers(1e6))
        Y = NETS[name]["Y"]
        N = len(Y)
        r0 = np.random.default_rng(s)
        xi = np.clip(r0.standard_normal(N), -2.5, 2.5)
        A, B, xh, Dg, S0 = EH.parts(Y, g, norm, 1 + sig * xi)
        if np.any(xh <= 0) or EH.spectrum(Dg, S0)[0][0] <= 0:
            continue
        for model in ("glv", "ricker"):
            ac, dev = EH.sim_check(Y, norm, g, sig, s, model)
            rows.append(dict(net=name, norm=norm, gamma=g, sigma=sig, seed=s, model=model, a_c=ac,
                             dev_below=dev[0.98], dev_above=dev[1.02],
                             ok=bool(dev[0.98] < 1e-6 and dev[1.02] > 1e-3)))
    json.dump(rows, open(OUT, "w"), indent=1)
    print(sum(r["ok"] for r in rows), len(rows))


if __name__ == "__main__":
    main()
