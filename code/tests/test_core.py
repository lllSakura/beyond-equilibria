import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ibe_core as C
import nets
import exp_rev_hetero as H
import exp_rev_webs as EW
import make_numbers_rev_C as MC
import exp_rev_bubble as B

rng = np.random.default_rng(0)
S = nets.synthetic()


def step(model, A, alpha, x):
    r = alpha - x + A @ x
    return x * ((1 + r) if model == "glv" else np.exp(r))


def test_invariant_line():
    for norm, g in (("deg", -0.5), ("deg", 0.3), ("raw", -0.2), ("raw", 0.2)):
        A = C.coupling_matrix(S["SF_g2.5"]["Y"], g, norm)
        xh = np.linalg.solve(np.eye(len(A)) - A, np.ones(len(A)))
        for model in ("glv", "ricker"):
            for s, a in ((0.7, 1.3), (2.1, 2.8)):
                x1 = step(model, A, a, s * xh)
                s1 = s * ((1 + a - s) if model == "glv" else np.exp(a - s))
                assert np.max(np.abs(x1 - s1 * xh)) < 1e-12 * max(1, s1)


def test_jacobian_fd():
    A = C.coupling_matrix(S["ER_k12"]["Y"], -0.5, "deg")
    n = len(A)
    x = rng.uniform(0.3, 1.0, n)
    for model in ("glv", "ricker"):
        a = 1.7
        r = a - x + A @ x
        g = (1 + r) if model == "glv" else np.exp(r)
        gp = np.ones(n) if model == "glv" else g
        J = np.diag(g) + (x * gp)[:, None] * (A - np.eye(n))
        h = 1e-6
        Jfd = np.column_stack([(step(model, A, a, x + h * e) - step(model, A, a, x - h * e)) / (2 * h) for e in np.eye(n)[:20]])
        assert np.max(np.abs(Jfd - J[:, :20])) < 1e-6


def test_spectra_two_symmetrizations():
    Y = S["SF_g2.5"]["Y"]
    for g in (-0.5, 0.2):
        A = C.coupling_matrix(Y, g, "deg")
        M0 = np.eye(len(A)) / (1 - g) @ (np.eye(len(A)) - A)
        k1 = np.sort(np.linalg.eigvals(M0).real)
        k2 = np.sort((1 - g * nets.p_spectrum(Y)) / (1 - g))
        assert np.max(np.abs(k1 - k2)) < 1e-9


def test_tangent_growth_matches_msf_at_fixed_point():
    Y = S["ER_k12"]["Y"]
    g, a = 0.2, 1.4
    A = C.coupling_matrix(Y, g, "deg")
    xh = np.ones(len(A)) / (1 - g)
    k = np.sort((1 - g * nets.p_spectrum(Y)) / (1 - g))
    J = np.eye(len(A)) - a * xh[:, None] * (np.eye(len(A)) - A)
    mult = np.sort(np.abs(np.linalg.eigvals(J)))
    assert np.max(np.abs(mult - np.sort(np.abs(1 - a * k)))) < 1e-9


def test_star_zero_mode():
    Bm = np.array([[1.0], [1.0]])
    Y = nets.bip_to_Y(Bm)
    assert EW.null_modes(Y, 2) == (1, 0)
    import ibe_rev as R
    traj, te, _ = R.guild_orbit_c(1, 1.75, 0.2, 1e-3, 3000, 4000, 1e-6, 1e8)
    p = EW.p_spec_w(Y)
    pu = np.unique(np.round(p[np.abs(p) < 1 - 1e-9], 10))
    assert EW.cluster_lams(1, 1.75, 0.2, traj, pu, 1, 0).max() < 0


def test_alpha_q():
    for xq in (1e-4, 1e-6, 1e-8):
        aq = MC.alpha_q_ricker(xq)
        found = None
        for a in np.round(np.arange(3.5, 4.6, 0.001), 3):
            v = a / 2
            hit = False
            for t in range(20000):
                v = v * np.exp(a - v)
                if v < xq:
                    hit = True
                    break
            if hit:
                found = a
                break
        assert abs(found - aq) < 0.01, (xq, found, aq)


def test_ostrowski_and_convexity():
    for _ in range(20):
        name = rng.choice(["ER_k6", "SF_g2.5", "WS_k6"])
        Y = S[name]["Y"]
        g = rng.choice([-0.5, -0.2])
        A, Bm, xh0, Dg0, S0 = H.parts(Y, g, "deg", np.ones(len(Y)))
        lam0, Phi0, R0 = H.spec(Dg0, S0)
        xi = np.clip(rng.standard_normal(len(Y)), -2.5, 2.5)
        for sig in (1e-3, 0.1):
            _, _, xh, Dg, _ = H.parts(Y, g, "deg", 1 + sig * xi)
            if np.any(xh <= 0):
                continue
            lam, _, _ = H.spec(Dg, S0)
            rho = xh / xh0
            assert lam0[-1] * rho.min() - 1e-10 <= lam[-1] <= lam0[-1] * rho.max() + 1e-10
            k = Y.sum(1)
            k1 = k @ xi / k.sum()
            assert lam[-1] >= 1 + sig * k1 - 1e-10


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed", name)
