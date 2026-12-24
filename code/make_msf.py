import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibe_core as C
import exp_gate as EG


def main():
    out = {}
    kap = np.linspace(0.0, 2.6, 261)
    for mid, name, amax in [(0, "glv", 3.0), (1, "ricker", 4.0)]:
        ag = np.round(np.arange(0.3, amax + 1e-9, 0.01), 3)
        L = np.full((len(ag), len(kap)), np.nan)
        LE = np.full(len(ag), np.nan)
        for i, a in enumerate(ag):
            v, vmin = EG.reduced_point(name, a)
            if not np.isfinite(v):
                continue
            le, Lk, esc = C.msf_orbit(mid, float(a), kap, 4000, 8000, float(v))
            L[i], LE[i] = Lk, le
        out.update({f"{name}_alpha": ag, f"{name}_kappa": kap, f"{name}_L": L, f"{name}_LE": LE})
    np.savez_compressed(os.path.join(HERE, "results", "msf_grids.npz"), **out)


if __name__ == "__main__":
    main()
