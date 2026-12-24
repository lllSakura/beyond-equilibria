import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ibe_core as C, ibe_rev as R, nets
S = nets.synthetic()
for model in ("glv", "ricker"):
    for g, a in ((-0.5, 2.8), (0.2, 2.2), (-0.5, 3.3)):
        if model == "glv" and a > 3: continue
        A = C.coupling_matrix(S["ER_k12"]["Y"], g, "deg"); N = A.shape[0]
        w = C.gbb_weights(A); ip, ix, dv = C.to_csr(A)
        rng = np.random.default_rng(1); x0 = a / (1 - g) * (1 + 1e-3 * rng.standard_normal(N))
        r0 = C.simulate(C.MODEL_ID[model], ip, ix, dv, np.full(N, a), w, x0, 3000, 500, 8, False, 0, 1e-6)
        r1 = R.simulate_c(C.MODEL_ID[model], ip, ix, dv, np.full(N, a), w, x0, 3000, 500, 1e-6, 1e8)
        assert np.array_equal(r0[7], r1[0]), (model, g, a)
        assert r0[4] == r1[1] and r0[8] == r1[2]
print("simulate_c identical to simulate: OK")
