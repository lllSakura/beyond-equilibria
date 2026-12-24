import os, sys, json, glob
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle
import ibe_core as C
import nets
import make_numbers as MN

RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables_rev")
FIG = os.path.join(HERE, "figs_rev")
os.makedirs(FIG, exist_ok=True)
W2 = figstyle.WIDTH_DOUBLE
C_NET, C_RED, C_HUB = "#1f5fa8", "0.45", "#d17a22"
C_COMP, C_MUT = "#1f5fa8", "#c4542b"
C_OBS = "#c6dbef"
C_GUILD = ("#2a8a5e", "#8a5a2a")
C_MECH = {"bubbling": "#7b3294", "finite_time": "#1f5fa8", "marginal": "0.5", "onoff": "#d17a22"}


def letter(ax, l, x=-0.14, y=1.03):
    ax.text(x, y, l, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


def spans(alpha, mask, step=0.01):
    out, start, prev = [], None, None
    for a, m in zip(alpha, mask):
        if m and start is None:
            start = a
        if (not m) and start is not None:
            out.append((start - step / 2, prev + step / 2))
            start = None
        prev = a
    if start is not None:
        out.append((start - step / 2, prev + step / 2))
    return out


def loadbif(n):
    return dict(np.load(os.path.join(RES, "bif", f"{n}.npz")))


def gate_task(net, model, g, tag=""):
    d = pd.DataFrame(json.load(open(os.path.join(RES, "gate", f"{net}__{model}__{g:+.2f}{tag}.json"))))
    if "norm" not in d:
        d["norm"] = "deg"
    return MN.classify(d[d.red_extinct == 0])


def bbox_check(fig):
    import matplotlib as mpl
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden, tick = set(), {}
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        tl = []
        for axis, lo, hi in ((ax.xaxis, x0, x1), (ax.yaxis, y0, y1)):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    tl.append(lab)
                    v = tk.get_loc()
                    if not (lo - 1e-9 * (abs(lo) + 1) <= v <= hi + 1e-9 * (abs(hi) + 1)) or not tk.get_visible():
                        hidden.add(lab)
        tick[ax] = set(tl)
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible() and t not in hidden]
    spines = [(s, s.get_window_extent(r)) for ax in fig.axes for s in ax.spines.values() if s.get_visible()]
    alltick = set().union(*tick.values()) if tick else set()
    out = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                out.append(("text-text", a.get_text()[:40], b.get_text()[:40]))
    for t, bt in texts:
        for s, bs in spines:
            if bt.overlaps(bs) and t not in alltick:
                out.append(("text-spine", t.get_text()[:40], s.axes.get_title()[:30]))
    return out


def save(fig, name):
    rep = os.path.join(FIG, "bbox_report.json")
    R = json.load(open(rep)) if os.path.exists(rep) else {}
    R[name] = bbox_check(fig)
    json.dump(R, open(rep, "w"), indent=1)
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


def msf_table():
    T = {}
    for f in glob.glob(os.path.join(RES, "rev_msfconv", "*.npz")):
        d = np.load(f)
        T[(os.path.basename(f).split("__")[0], round(float(d["alpha"]), 2))] = (np.nanmean(d["lam"], axis=0), float(np.nanmean(d["le"])), d["kgrid"])
    return T


def fig1():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.3), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.12, wspace=0.28))
    cases = [("ER_k12_glv_comp", -0.5, "Competition: $x_\\mathrm{eff}$ follows the reduced map"),
             ("ER_k12_glv_mut", 0.2, "Mutualism: nodes flip early, $x_\\mathrm{eff}$ barely")]
    for col, (bn, g, title) in enumerate(cases):
        b = loadbif(bn)
        al = b["alpha"]
        ax = axs[0, col]
        ok = b["n_ext"] == 0
        for s0, s1 in spans(al, ~ok, 0.005):
            ax.axvspan(s0, s1, color="0.9", lw=0, zorder=-5)
        ax.plot(np.repeat(al, b["red"].shape[1]), b["red"].ravel(), ",", color=C_RED, alpha=0.8, rasterized=True)
        if col == 1:
            ax.plot(np.repeat(al[ok], 64), b["hub"][ok].ravel(), ".", ms=0.7, color=C_HUB, alpha=0.7, rasterized=True)
        ax.plot(np.repeat(al[ok], 64), b["xe"][ok].ravel(), ".", ms=0.8, color=C_NET, rasterized=True)
        ax.set_title(title)
        ax.set_ylabel("abundance")
        gr = gate_task("ER_k12", "glv", g)
        ax2 = axs[1, col]
        for s0, s1 in spans(gr.alpha.values, (gr.obs == "desync").values):
            ax2.axvspan(s0, s1, color=C_OBS, lw=0, zorder=-4)
        ax2.plot(gr.alpha, gr.lam_max, color="k", lw=1)
        ax2.axhline(0, color="0.5", lw=0.6)
        ax2.set_ylim(-1.2, 0.65)
        ax2.set_xlabel("growth rate $\\alpha$")
        ax2.set_ylabel("$\\Lambda_\\perp$")
        for a_ in (ax, ax2):
            a_.set_xlim(0.6, 3.2)
            a_.axvline(2.0, color="0.6", lw=0.6, ls=":")
    axs[0, 0].text(0.03, 0.96, "$x_\\mathrm{eff}$ (network)", color=C_NET, transform=axs[0, 0].transAxes, va="top")
    axs[0, 0].text(0.03, 0.86, "reduced map", color=C_RED, transform=axs[0, 0].transAxes, va="top")
    axs[0, 0].text(0.03, 0.76, "grey: populations absorbed", color="0.45", transform=axs[0, 0].transAxes, va="top")
    axs[0, 1].text(0.03, 0.96, "highest-degree node", color=C_HUB, transform=axs[0, 1].transAxes, va="top")
    axs[1, 0].text(0.03, 0.93, "blue: desynchronized in simulation", color="#3a7fb5", transform=axs[1, 0].transAxes, va="top")
    for ax, l in zip(axs.ravel(), "abcd"):
        letter(ax, l)
    save(fig, "fig1_bifurcation")


def tkappas(name, g, NETS):
    p = nets.p_spectrum(NETS[name]["Y"])
    k = (1 - g * p) / (1 - g)
    return np.delete(k, np.argmin(np.abs(p - 1)))


def fig2(NETS, N):
    M = dict(np.load(os.path.join(RES, "msf_grids.npz")))
    FL = pd.read_csv(os.path.join(TAB, "first_loss_rev.csv"))
    R = pd.read_csv(os.path.join(TAB, "agreement_by_regime.csv"))
    fig = plt.figure(figsize=(W2, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.34)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    for j, (name, ttl) in enumerate((("glv", "Lotka–Volterra map"), ("ricker", "Ricker map"))):
        ax = fig.add_subplot(gs[0, j])
        al, ka, L = M[f"{name}_alpha"], M[f"{name}_kappa"], M[f"{name}_L"]
        im = ax.pcolormesh(al, ka, np.clip(L, -1, 1).T, cmap="RdBu_r", norm=norm, shading="auto", rasterized=True)
        sel = ka > 0.02
        ax.contour(al, ka[sel], np.nan_to_num(L[:, sel].T, nan=1.0), levels=[0], colors="k", linewidths=0.7)
        ax.axhline(1.0, color="k", ls="--", lw=0.7)
        for nm, g, c, lab in (("ER_k12", -0.5, C_COMP, "competition"), ("ER_k12", 0.2, C_MUT, "mutualism")):
            kt = tkappas(nm, g, NETS)
            ax.fill_between([al[0], al[-1]], kt.min(), kt.max(), color=c, alpha=0.2, lw=0)
            ax.text(al[0] + 0.05, (kt.min() + kt.max()) / 2, f"ER spectrum, {lab}", color=c, va="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_xlabel("growth rate $\\alpha$")
        ax.set_ylabel("transverse eigenvalue $\\kappa$")
        ax.set_title(ttl)
        ax.set_ylim(0, 2.6)
        letter(ax, "ab"[j])
        if j == 1:
            cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
            cb.set_label("$\\Lambda(\\alpha,\\kappa)$, clipped at $\\pm1$")
            cb.set_ticks([-1, 0, 1])
    ax = fig.add_subplot(gs[1, 0])
    for sg, c, lab in ((-1, C_COMP, "competitive"), (1, C_MUT, "mutualistic")):
        for nm, mk in (("deg", "o"), ("raw", "^")):
            d = FL[(np.sign(FL.gamma) == sg) & (FL.norm == nm)]
            ax.scatter(d.a_pred, d.a_obs, s=9, marker=mk, facecolor="none", edgecolor=c, lw=0.6,
                       label=f"{lab}, {'degree-norm.' if nm == 'deg' else 'strength-het.'}")
    ax.plot([0, 3.5], [0, 3.5], color="0.5", lw=0.6, zorder=-1)
    ax.set_xlabel("predicted first loss $\\alpha_\\mathrm{pred}$")
    ax.set_ylabel("observed first loss $\\alpha_\\mathrm{obs}$")
    ax.set_title(f"First loss within 0.01 in {N['fl_within_001']} of {N['fl_stable_n']} stable tasks")
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    ax.margins(0.04)
    letter(ax, "c")
    ax = fig.add_subplot(gs[1, 1])
    order = ["fixed", "periodic", "chaotic"]
    for i, (mdl, c) in enumerate((("glv", "0.35"), ("ricker", "#7b3294"))):
        d = R[R.model == mdl].set_index("regime").loc[order]
        x = np.arange(3) + (i - 0.5) * 0.25
        err = 100 - d.pct.values
        ax.bar(x, d.decisive.values, width=0.25, color=c, alpha=0.85, label="Lotka–Volterra" if mdl == "glv" else "Ricker")
        for xi, n, e in zip(x, d.decisive.values, d.decisive.values - d.agree.values):
            ax.text(xi, n * 1.15, f"{e} err.", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(1e3, 2e6)
    ax.set_xticks(range(3), ["fixed point", "periodic", "chaotic"])
    ax.set_ylabel("decisive points")
    ax.set_title("All disagreements are chaotic Ricker points")
    ax.legend(loc="upper right", fontsize=7)
    letter(ax, "d")
    save(fig, "fig2_msf_gate")


def delta_series(alpha=3.10, eps_list=(1e-13, 1e-7), T=20000, seg=50):
    NETS = nets.all_networks()
    Y = NETS["ER_k12"]["Y"]
    A = C.coupling_matrix(Y, -0.5, "deg")
    Nn = len(Y)
    w = C.gbb_weights(A)
    ip, ix, dv = C.to_csr(A)
    xh = np.full(Nn, 1 / 1.5)
    v = 0.5 * alpha
    for _ in range(20000):
        v = v * np.exp(alpha - v)
    out = {}
    rng = np.random.default_rng(5)
    xi = rng.standard_normal(Nn)
    for eps in eps_list:
        x = v * xh * (1 + eps * xi)
        tr = []
        for k in range(T // seg):
            r = C.simulate(1, ip, ix, dv, np.full(Nn, alpha), w, x, seg, 1, 1, False, 0, 1e-6)
            x = r[7]
            z = x / xh
            zm = w @ z
            tr.append(max(np.sqrt(w @ (z - zm) ** 2) / zm, 1e-17))
        out[eps] = np.array(tr)
    return np.arange(1, T // seg + 1) * seg, out


def fig3(NETS, N):
    fig = plt.figure(figsize=(W2, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    T = msf_table()
    import exp_rev_bubble as B
    _, _, kt = B.transverse_kappas(NETS["ER_k12"]["Y"], -0.5, "deg")
    ku = np.unique(kt.round(9))
    als = np.round(np.arange(2.6, 3.61, 0.01), 2)
    lam = [np.nanmax(np.interp(ku, T[("ricker", a)][2], T[("ricker", a)][0])) for a in als]
    U = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, "rev_upo", "ricker__*.csv")) if os.path.getsize(f) > 5])
    U = U[(U.net == "ER_k12") & (U.gamma == -0.5) & (U.norm == "deg")].sort_values("alpha")
    gr = gate_task("ER_k12", "ricker", -0.5)
    gr = gr[(gr.alpha >= 2.6) & (gr.alpha <= 3.6)]
    for s0, s1 in spans(gr.alpha.values, (gr.obs == "desync").values):
        ax.axvspan(s0, s1, color=C_OBS, lw=0, zorder=-4)
    ax.plot(als, lam, color="k", lw=1, label="typical orbit, $\\Lambda_\\perp$")
    ax.plot(U.alpha, U.upo_lam_max, ".", ms=2.5, color=C_MECH["bubbling"], label="embedded orbits, $\\Lambda_\\mathrm{UPO}$")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(3.10, color=C_MECH["bubbling"], lw=0.6, ls=":")
    ax.set_xlabel("growth rate $\\alpha$")
    ax.set_ylabel("transverse exponent")
    ax.set_title("Embedded orbits are unstable where $\\Lambda_\\perp<0$")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9, borderaxespad=0.2)
    ax.text(0.99, 0.02, "blue: desynchronized", transform=ax.transAxes, ha="right", va="bottom", color="#3a7fb5", fontsize=7)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    X = pd.read_csv(os.path.join(TAB, "disagreement_mechanisms.csv"))
    lab = {"bubbling": "bubbling", "finite_time": "finite-time sign error", "marginal": "marginal when converged", "onoff": "on–off intermittency"}
    for m, d in X.groupby("mechanism"):
        ax.scatter(d.lam_max, d.L6, s=14, color=C_MECH[m], label=f"{lab[m]} ({len(d)})", zorder=3)
    lim = [-0.1, 0.03]
    ax.plot(lim, lim, color="0.5", lw=0.6)
    ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
    ax.set_xlabel("$\\Lambda_\\perp$, $8\\times10^3$ steps (production)")
    ax.set_ylabel("$\\Lambda_\\perp$, $10^6$ steps")
    ax.set_title(f"The {N['atlas_disagree']} disagreements have two causes")
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.2)
    letter(ax, "b")
    ax = fig.add_subplot(gs[1, 0])
    t, tr = delta_series()
    for eps, c in ((1e-13, C_MECH["bubbling"]), (1e-7, "0.4")):
        ax.semilogy(t, tr[eps], color=c, lw=0.8, label=f"initial perturbation $10^{{{int(np.log10(eps))}}}$")
    lc = float(X[(X.net == "ER_k12") & (X.alpha == 3.10)].L6.iloc[0])
    ax.semilogy(t, 1e-13 * np.exp(lc * t), color="k", ls="--", lw=0.7, label=f"$e^{{\\Lambda_\\perp t}}$, $\\Lambda_\\perp={lc:.3f}$")
    ax.set_ylim(1e-17, 10)
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel("transverse dispersion $\\delta$")
    ax.set_title("Bubbling: bursts despite $\\Lambda_\\perp<0$ ($\\alpha=3.10$)")
    ax.legend(loc="lower right", fontsize=7)
    letter(ax, "c")
    ax = fig.add_subplot(gs[1, 1])
    S = pd.read_csv(os.path.join(TAB, "basin_summary.csv"))
    cls = [("eps", 1e-12, "$10^{-12}$"), ("eps", 1e-7, "$10^{-7}$"), ("eps", 1e-4, "$10^{-4}$"), ("eps", 1e-2, "$10^{-2}$"),
           ("eps", 1e-1, "$10^{-1}$"), ("local", 0.5, "$\\pm50\\%$"), ("broad", 0.0, "random")]
    for regs, c, lb in ((["fixed", "periodic"], C_COMP, "fixed point / periodic"), (["chaotic"], C_MECH["bubbling"], "chaotic")):
        f, lo, hi = [], [], []
        for cl, par, _ in cls:
            d = S[S.regime.isin(regs) & (S.cls == cl) & np.isclose(S.par, par)]
            k, n = d.n_sync.sum(), d.n.sum()
            f.append(k / n if n else np.nan)
            import make_numbers_rev as MR
            l, h = MR.wilson(k, n)
            lo.append(l); hi.append(h)
        x = np.arange(len(cls))
        ax.errorbar(x, f, yerr=[np.array(f) - np.array(lo), np.array(hi) - np.array(f)], fmt="o-", ms=3.5, color=c, lw=0.9, capsize=2, label=lb)
    ax.set_xticks(range(len(cls)), [c[2] for c in cls], rotation=30)
    ax.set_xlabel("initial condition (relative perturbation or random state)")
    ax.set_ylabel("fraction converging to $\\mathcal{R}$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Return to the line from finite perturbations")
    ax.legend(loc="lower left", fontsize=7)
    letter(ax, "d")
    save(fig, "fig3_gate_failures")


def fig4(N):
    U = pd.read_csv(os.path.join(TAB, "mutualism_preemption_rev.csv"))
    WSR = pd.read_csv(os.path.join(TAB, "webs_summary_rev.csv"))
    Rw = []
    for f in glob.glob(os.path.join(RES, "rev_webs", "base", "*.json")):
        Rw += json.load(open(f))["rows"]
    Rw = pd.DataFrame(Rw)
    fx = []
    for (net, m, g), d in Rw.groupby(["net", "model", "gamma"]):
        d = d.sort_values("alpha")
        fx.append(dict(net=net, model=m, gamma=g, th=2 * (1 - g) / (1 + g), obs=d[(d.d_trans > 1e-4) | (d.n_ext > 0)].alpha.min(),
                       nP=d.nP.iloc[0], N=d.N.iloc[0]))
    FX = pd.DataFrame(fx)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    for cl, mk, c, lab in (("emp", "o", C_GUILD[0], "empirical webs"), ("syn", "s", "0.3", "synthetic bipartite control")):
        d = FX[(FX.net != "BIP_60x90") if cl == "emp" else (FX.net == "BIP_60x90")]
        ax.scatter(d.th, d.obs, s=12, marker=mk, facecolor="none", edgecolor=c, lw=0.6, label=lab)
    for nm, mk, lab in (("deg", "o", "unipartite, degree-normalized"), ("raw", "^", "unipartite, strength-heterogeneous")):
        d = U[U.norm == nm]
        ax.scatter(d.a_th, d.a_obs, s=12, marker=mk, facecolor="none", edgecolor=C_MUT, lw=0.6, label=lab)
    ax.plot([0.2, 2.0], [0.2, 2.0], color="0.5", lw=0.6, zorder=-1)
    ax.axhline(2.0, color="0.6", ls=":", lw=0.6)
    ax.text(0.25, 2.02, "reduced flip $\\alpha=2$", va="bottom", color="0.35", fontsize=7)
    ax.set_xlabel("predicted transverse flip $2/\\kappa_{\\max}$")
    ax.set_ylabel("observed first instability")
    ax.set_title("Mutualism always flips before $\\alpha=2$")
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.2)
    ax.set_ylim(0.2, 2.25)
    letter(ax, "a")
    ax = axs[1]
    WS1 = pd.read_csv(os.path.join(RES, "tables", "webs_summary.csv"))
    emp = WS1[WS1.net != "BIP_60x90"]
    ax.scatter(emp.o_th, emp.o_meas, s=12, facecolor="none", edgecolor=C_GUILD[0], lw=0.6, label="empirical webs, $o=|n_A-n_P|/N$")
    d = U.dropna(subset=["o_m"])
    ax.scatter(d[d.single].o_th, d[d.single].o_m, s=12, facecolor="none", edgecolor=C_MUT, lw=0.6, label="unipartite, isolated critical mode")
    ax.scatter(d[~d.single].o_th, d[~d.single].o_m, s=12, marker="x", color="0.55", lw=0.6, label="unipartite, next mode within 0.01")
    ax.plot([0, 1], [0, 1], color="0.5", lw=0.6, zorder=-1)
    ax.set_xlabel("predicted observability $o$")
    ax.set_ylabel("amplitude ratio, $x_\\mathrm{eff}$ / nodes")
    ax.set_title("Observability predicts what $x_\\mathrm{eff}$ registers")
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2)
    ax.set_xlim(-0.02, 0.85); ax.set_ylim(-0.02, 0.85)
    letter(ax, "b")
    save(fig, "fig4_mutualism")


def guild_bif(model, g, agrid, K=48):
    import ibe_rev as R
    mid = C.MODEL_ID[model]
    out = np.full((len(agrid), K, 2), np.nan)
    for j, a in enumerate(agrid):
        traj, te, _ = R.guild_orbit_c(mid, float(a), g, 1e-3, 4000, K, 1e-6, 1e8)
        if te < 0:
            out[j] = traj
    return out


def phase(P, Q):
    P2, Q2 = P.copy(), Q.copy()
    for j in range(P.shape[0]):
        ev, od = np.nanmean(P[j, 0::2]), np.nanmean(P[j, 1::2])
        keep = slice(0, None, 2) if (ev >= od or not np.isfinite(od)) else slice(1, None, 2)
        m = np.ones(P.shape[1], bool)
        m[keep] = False
        P2[j, m] = np.nan
        Q2[j, m] = np.nan
    return P2, Q2


def fig5(N):
    S = pd.read_csv(os.path.join(TAB, "webs_summary_rev.csv"))
    S = S[S.cls == "empirical"]
    fig = plt.figure(figsize=(W2, 5.4))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.42, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, :2])
    b = loadbif("web_memmott_glv_mut")
    al = b["alpha"]
    gb = guild_bif("glv", 0.2, al)
    ok = b["n_ext"] == 0
    for s0, s1 in spans(al, ~ok, 0.005):
        ax.axvspan(s0, s1, color="0.9", lw=0, zorder=-5)
    Pp, Aa = phase(b["P"], b["Aan"])
    gP, gA = phase(gb[:, :, 0], gb[:, :, 1])
    ax.plot(np.repeat(al[ok], 64), Aa[ok].ravel(), ".", ms=1.0, color=C_GUILD[1], rasterized=True)
    ax.plot(np.repeat(al[ok], 64), Pp[ok].ravel(), ".", ms=1.0, color=C_GUILD[0], rasterized=True)
    ax.plot(np.repeat(al[ok], 64), b["xe"][ok].ravel(), ".", ms=0.6, color=C_NET, rasterized=True)
    ax.plot(np.repeat(al, gb.shape[1]), gP.ravel(), ",", color="k", rasterized=True)
    ax.plot(np.repeat(al, gb.shape[1]), gA.ravel(), ",", color="k", rasterized=True)
    r = S[(S.net == "memmott1999") & (S.model == "glv") & (S.gamma == 0.2)].iloc[0]
    for x, lab in ((r.alpha_perp_th, "$\\alpha_\\perp$"), (r.a_cl, "$\\alpha_\\mathrm{cl}$"), (r.a_2g, "$\\alpha_\\mathrm{2g}$"), (3.0, "$\\alpha_q$")):
        ax.axvline(x, color="0.5", lw=0.6, ls=":")
        ax.text(x, 1.01, lab, transform=ax.get_xaxis_transform(), va="bottom", ha="center", color="0.25", fontsize=7)
    ax.text(0.01, 0.96, "animal mean (same phase)", color=C_GUILD[1], transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.01, 0.86, "plant mean (one phase)", color=C_GUILD[0], transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.01, 0.76, "$x_\\mathrm{eff}$", color=C_NET, transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.01, 0.66, "two-guild map", color="k", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlim(0.6, 3.1)
    ax.set_xlabel("growth rate $\\alpha$")
    ax.set_ylabel("abundance")
    ax.set_title("Memmott web, Lotka–Volterra map, $\\gamma=0.2$", pad=12)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 2])
    d = S[(S.gamma == 0.2) & (S.model == "glv")].sort_values("a_ext").reset_index(drop=True)
    y = np.arange(len(d))
    ax.hlines(y, d.a_cl, d.a_2g, color="0.7", lw=2.5)
    ax.plot(d.a_ext, y, "|", color=C_MUT, ms=3.5, mew=1.2)
    ax.set_ylim(-5, len(d) + 3)
    ax.set_yticks([])
    ax.set_xlabel("growth rate $\\alpha$")
    ax.set_ylabel(f"{len(d)} empirical webs")
    ax.set_title("Onset inside the bracket")
    ax.text(0.02, 0.985, "Lotka–Volterra, $\\gamma=0.2$", transform=ax.transAxes, ha="left", va="top", fontsize=7, color="0.3")
    ax.text(0.98, 0.02, "grey: $[\\alpha_\\mathrm{cl},\\alpha_\\mathrm{2g}]$, red: $\\alpha_\\mathrm{ext}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    letter(ax, "b")
    ax = fig.add_subplot(gs[1, :2])
    import make_numbers_rev_C as MC
    var_xq = {"xq4": 1e-4, "base": 1e-6, "xq8": 1e-8}
    jit = np.random.default_rng(1)
    for mdl, c, off in (("glv", "0.3", -0.012), ("ricker", "#7b3294", 0.012)):
        dd = S[S.model == mdl]
        aq = 3.0 if mdl == "glv" else MC.alpha_q_ricker(1e-6)
        ax.scatter(dd.gamma + off + jit.uniform(-0.004, 0.004, len(dd)), dd.a_ext / aq, s=6, color=c, alpha=0.5, lw=0)
        med = dd.groupby("gamma").apply(lambda x: (x.a_ext / aq).median(), include_groups=False)
        ax.plot(med.index + off, med.values, "-", color=c, lw=1.2, label=("Lotka–Volterra" if mdl == "glv" else "Ricker, $x_q=10^{-6}$"))
        if mdl == "ricker":
            for var, ls in (("xq4", "--"), ("xq8", ":")):
                Sv, _ = MC.load_var(var)
                Sv = Sv[(Sv.net != "BIP_60x90") & (Sv.model == "ricker")]
                aqv = MC.alpha_q_ricker(var_xq[var])
                mv = Sv.groupby("gamma").apply(lambda x: (x.a_ext / aqv).median(), include_groups=False)
                ax.plot(mv.index + off, mv.values, ls, color=c, lw=0.9, label=f"Ricker, $x_q=10^{{{int(np.log10(var_xq[var]))}}}$")
    ax.set_xlabel("mutualistic coupling $\\gamma$")
    ax.set_ylabel("$\\alpha_\\mathrm{ext}/\\alpha_q$")
    ax.set_title("Quasi-extinction long before the reduced bound")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.set_ylim(0.2, 0.95)
    letter(ax, "c")
    ax = fig.add_subplot(gs[1, 2])
    RW = pd.read_csv(os.path.join(TAB, "rawwebs_first_loss.csv"))
    mu = RW[RW.gamma > 0]
    for g, c in ((0.1, "#74a9cf"), (0.2, "#0570b0")):
        d = mu[mu.gamma == g]
        ax.scatter(d.a_pred, d.a_obs, s=10, facecolor="none", edgecolor=c, lw=0.7, label=f"$\\gamma={g}$, first loss")
        ax.scatter(d.a_pred, d.a_ext, s=10, marker="x", color=c, lw=0.7, label=f"$\\gamma={g}$, extinction")
    ax.plot([0, 2], [0, 2], color="0.5", lw=0.6)
    ax.set_xlabel("predicted $2/\\kappa_{\\max}$")
    ax.set_ylabel("observed $\\alpha$")
    ax.set_title("Strength-heterogeneous webs")
    ax.set_ylim(-0.1, 4.4)
    ax.set_yticks([0, 1, 2, 3])
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.1, borderaxespad=0.2)
    letter(ax, "d")
    save(fig, "fig5_webs")


def fig6(N):
    H = pd.read_csv(os.path.join(TAB, "hetero_rows_rev.csv"))
    c = H[H.gamma < 0].copy()
    c["e"] = (c.a_red - c.a_c) / c.a_c
    c["fo"] = 2 * c.sigma * (c.k1 - c.w_xi) / c.a_c
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), gridspec_kw=dict(wspace=0.5))
    ax = axs[0]
    for en, col, lab in (("iid", C_COMP, "i.i.d. $\\xi$"), ("deg", C_MUT, "degree-correlated $\\xi$")):
        d = c[c.ens == en].groupby("sigma").apply(lambda x: (x.e > 0).mean(), include_groups=False)
        ax.plot(d.index, d.values, "o-", ms=3.5, color=col, label=lab)
    ax.set_xscale("log")
    ax.axhline(0.5, color="0.7", lw=0.6, ls=":")
    ax.set_xlabel("heterogeneity $\\sigma$")
    ax.set_ylabel("fraction with $a_\\mathrm{red}>a_c$")
    ax.set_title("Sign indefinite at small $\\sigma$")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=7)
    letter(ax, "a")
    ax = axs[1]
    d = c[(c.sigma == 1e-3) & (c.ens == "iid")]
    ax.scatter(1e4 * d.fo, 1e4 * d.e, s=4, color=C_COMP, alpha=0.5, lw=0, rasterized=True)
    lim = 1e4 * np.nanpercentile(np.abs(np.r_[d.fo, d.e]), 99.5)
    ax.plot([-lim, lim], [-lim, lim], color="0.4", lw=0.6)
    ax.axhline(0, color="0.8", lw=0.5); ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("first-order term $\\times10^{4}$")
    ax.set_ylabel("$(a_\\mathrm{red}-a_c)/a_c\\ \\times10^{4}$")
    ax.set_title("First order sets the sign")
    letter(ax, "b")
    ax = axs[2]
    d = c[c.pert_ratio.notna() & (c.ens == "iid") & (c.sigma >= 0.01)]
    sc = ax.scatter(d.pert_ratio, d.part / d.N, s=4, c=np.log10(d.N), cmap="viridis", lw=0, rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(0.5, color="0.6", ls=":", lw=0.6); ax.axvline(2, color="0.6", ls=":", lw=0.6)
    ax.set_xlabel("$\\sigma\\|V_s\\|_2/(1-\\kappa_2)$")
    ax.set_ylabel("participation fraction $(N/\\mathrm{IPR})/N$")
    ax.set_title("Localization beyond the gap")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("$\\log_{10}N$")
    letter(ax, "c")
    save(fig, "fig6_heterogeneity")


def fig7(N):
    M = pd.read_csv(os.path.join(TAB, "mean_law_rev.csv"))
    M = M[(M.status == "ok") & (M.model == "ricker") & (M.node_var_max > 1e-8)]
    F = pd.read_csv(os.path.join(TAB, "fss_runs.csv"))
    Fs = pd.read_csv(os.path.join(TAB, "fss_slopes.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), gridspec_kw=dict(wspace=0.5))
    ax = axs[0]
    Ts = [1000, 10000, 50000, 200000]
    import ast
    for _, r in M.iterrows():
        dv = r.dev_T if isinstance(r.dev_T, dict) else ast.literal_eval(r.dev_T)
        ax.loglog(Ts, [dv[str(t)] for t in Ts], color=C_COMP, lw=0.4, alpha=0.4)
    ax.loglog(Ts, 3e0 / np.array(Ts), color="k", ls="--", lw=0.8, label="$\\propto T^{-1}$")
    ax.set_xlabel("averaging time $T$")
    ax.set_ylabel("max$_i$ $|\\langle x_i\\rangle-x_i^*|/x_i^*$")
    ax.set_title(f"Ricker means $\\to x^*$ ($n={len(M)}$)")
    ax.legend(loc="upper right", fontsize=7)
    letter(ax, "a")
    ax = axs[1]
    d = F[(F.model == "ricker") & (F.fam == "ER")]
    jit = np.random.default_rng(2)
    for g, col in ((-0.05, "#74a9cf"), (-0.2, "#2b8cbe"), (-0.5, "#045a8d")):
        e = d[d.gamma == g]
        ax.scatter(e.N * np.exp(jit.uniform(-0.06, 0.06, len(e))), e.var_xeff, s=5, color=col, alpha=0.6, lw=0)
        med = e.groupby("N").var_xeff.median()
        ax.plot(med.index, med.values, "-", color=col, lw=1.1, label=f"$|\\gamma|={abs(g)}$")
    nn = np.array([200, 6400])
    ref = d[(d.gamma == -0.05) & (d.N == 200)].var_xeff.median()
    ax.plot(nn, ref * 200 / nn, color="k", ls="--", lw=0.7, label="$\\propto N^{-1}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("network size $N$")
    ax.set_ylabel("Var$(x_\\mathrm{eff})$")
    ax.set_title("Self-averaging only if weak")
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks([200, 800, 3200], ["200", "800", "3200"])
    ax.set_ylim(1e-3, 20)
    ax.legend(loc="lower left", fontsize=6.5, ncol=1, borderaxespad=0.2, handlelength=1.4)
    letter(ax, "b")
    ax = axs[2]
    for fam, mk, lab in (("ER", "o", "Erdős–Rényi"), ("SF2.5", "s", "scale-free")):
        e = Fs[(Fs.fam == fam) & (Fs.model == "ricker")].sort_values("gamma", key=np.abs)
        ax.errorbar(e.gamma.abs(), e.slope, yerr=[e.slope - e.lo, e.hi - e.slope], fmt=mk + "-", ms=3.5, lw=0.9, capsize=2,
                    color=C_COMP if fam == "ER" else C_MUT, label=lab)
    ax.axhline(-1, color="0.6", ls=":", lw=0.6); ax.axhline(0, color="0.6", ls=":", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("coupling strength $|\\gamma|$")
    ax.set_ylabel("exponent $b$ in Var $\\propto N^{b}$")
    ax.set_title("Crossover in $|\\gamma|$")
    ax.legend(loc="center left", fontsize=7)
    letter(ax, "c")
    save(fig, "fig7_beyond_gate")


def fig8(N):
    FL = pd.read_csv(os.path.join(TAB, "first_loss_rev.csv")).dropna(subset=["a_ext"])
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw=dict(wspace=0.3))
    import make_numbers_rev_C as MC
    for ax, (mdl, ttl, aq) in zip(axs, (("glv", "Lotka–Volterra map", 3.0), ("ricker", "Ricker map ($x_q=10^{-6}$)", MC.alpha_q_ricker(1e-6)))):
        d = FL[FL.model == mdl]
        for sg, c, lab in ((-1, C_COMP, "competitive"), (1, C_MUT, "mutualistic")):
            e = d[np.sign(d.gamma) == sg]
            ax.scatter(e.a_pred, e.a_ext, s=9, facecolor="none", edgecolor=c, lw=0.6, label=f"{lab} ({len(e)})")
        ax.plot([0, aq], [0, aq], color="0.5", lw=0.6)
        ax.axhline(aq, color="0.3", ls="--", lw=0.7)
        ax.text(0.05, aq + 0.04, "reduced bound $\\alpha_q$", va="bottom", fontsize=7, color="0.3")
        ax.set_xlabel("predicted gate failure $\\alpha_\\mathrm{pred}$")
        ax.set_ylabel("first quasi-extinction $\\alpha_\\mathrm{ext}$")
        ax.set_title(ttl)
        ax.legend(loc="lower right", fontsize=7)
        ax.set_xlim(0, aq + 0.1); ax.set_ylim(0, aq + 0.35)
    letter(axs[0], "a"); letter(axs[1], "b")
    save(fig, "fig8_extinction")


def figS1():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(wspace=0.3))
    cases = (("SF_glv_raw_comp", "Scale-free, strength-het.,\nLotka–Volterra, $\\gamma=-0.2$"),
             ("ER_k12_ricker_comp", "Erdős–Rényi,\nRicker, $\\gamma=-0.5$"),
             ("web_memmott_ricker_mut", "Memmott web,\nRicker, $\\gamma=0.2$"))
    for ax, (bn, ttl), l in zip(axs, cases, "abc"):
        b = loadbif(bn)
        al = b["alpha"]
        ok = b["n_ext"] == 0
        for s0, s1 in spans(al, ~ok, al[1] - al[0]):
            ax.axvspan(s0, s1, color="0.9", lw=0, zorder=-5)
        ax.plot(np.repeat(al, b["prof"].shape[1]), b["prof"].ravel(), ",", color=C_RED, rasterized=True)
        ax.plot(np.repeat(al[ok], 64), b["xe"][ok].ravel(), ".", ms=0.6, color=C_NET, rasterized=True)
        ax.set_title(ttl, fontsize=7.5)
        ax.set_xlabel("growth rate $\\alpha$")
        letter(ax, l)
    axs[0].set_ylabel("$x_\\mathrm{eff}$")
    axs[0].text(0.03, 0.96, "network", color=C_NET, transform=axs[0].transAxes, va="top")
    axs[0].text(0.03, 0.86, "exact line map, Eq. (3)", color=C_RED, transform=axs[0].transAxes, va="top")
    save(fig, "figS1_bifurcations")


def figS2():
    O = pd.read_csv(os.path.join(TAB, "conv_rescored.csv"))
    g = O
    ch = O.le_conv > 0.01
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    hb = ax.hexbin(g.lam_max[ch], O.lam_conv[ch], gridsize=70, bins="log", cmap="Greys", extent=(-0.8, 0.8, -0.8, 0.8), mincnt=1)
    ax.plot([-0.8, 0.8], [-0.8, 0.8], color=C_MUT, lw=0.6)
    ax.set_xlabel("$\\Lambda_\\perp$, $8\\times10^3$ steps")
    ax.set_ylabel("$\\Lambda_\\perp$, long-window estimate")
    ax.set_title("Chaotic points: short- vs long-window estimates")
    fig.colorbar(hb, ax=ax, fraction=0.05, pad=0.02).set_label("points (log)")
    letter(ax, "a")
    ax = axs[1]
    dd = (g.lam_max[ch] - O.lam_conv[ch]).abs()
    ax.hist(np.log10(dd[dd > 0]), bins=60, color=C_COMP)
    ax.axvline(np.log10(2e-3), color=C_MUT, ls="--", lw=0.8)
    ax.text(np.log10(2e-3), ax.get_ylim()[1] * 0.95, "marginal band ", color=C_MUT, va="top", ha="right", fontsize=7)
    ax.set_xlabel("$\\log_{10}$ |short-window $-$ long-window|")
    ax.set_ylabel("chaotic points")
    ax.set_title("Finite-time error can exceed the band")
    letter(ax, "b")
    save(fig, "figS2_msf_convergence")


def figS3():
    M = pd.read_csv(os.path.join(TAB, "mismatch_rows.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(wspace=0.3))
    for ax, mdl, l in zip(axs, ("glv", "ricker"), "ab"):
        d = M[(M.model == mdl) & (M.net == "ER_k12") & (M.gamma == -0.5)]
        for s, c in ((1e-4, "#bdd7e7"), (1e-3, "#6baed6"), (1e-2, "#08519c")):
            e = d[d.sigma == s].groupby("alpha")[["dmean", "dmax"]].median()
            ax.semilogy(e.index, e.dmax / s, color=c, lw=0.9, label=f"$\\sigma={s:g}$")
        lam = d.groupby("alpha").lam.first()
        for s0, s1 in spans(lam.index.values, (lam.values > 0), 0.02):
            ax.axvspan(s0, s1, color=C_OBS, lw=0, zorder=-4)
        ax.set_xlabel("growth rate $\\alpha$")
        ax.set_title(("Lotka–Volterra" if mdl == "glv" else "Ricker") + ", ER, $\\gamma=-0.5$")
        letter(ax, l)
    axs[0].set_ylabel("max dispersion $\\delta/\\sigma$")
    axs[0].legend(loc="upper left", fontsize=7)
    axs[0].text(0.99, 0.02, "blue: $\\Lambda_\\perp>0$", transform=axs[0].transAxes, ha="right", va="bottom", color="#3a7fb5", fontsize=7)
    save(fig, "figS3_mismatch")


def figS4():
    CT = pd.DataFrame(json.load(open(os.path.join(RES, "rev_misc", "cont.json"))))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(wspace=0.32))
    for ax, (mdl, g, ttl), l in zip(axs, (("glv", -0.5, "Lotka–Volterra, $\\gamma=-0.5$"), ("glv", 0.2, "Lotka–Volterra, $\\gamma=0.2$"),
                                         ("ricker", -0.5, "Ricker, $\\gamma=-0.5$")), "abc"):
        d = CT[(CT.model == mdl) & (CT.gamma == g)]
        for dr, c, mk in (("fwd", C_COMP, "."), ("bwd", C_MUT, ".")):
            e = d[d.dir == dr]
            ax.plot(np.repeat(e.alpha.values, 32), np.concatenate(e.xe.values), mk, ms=0.6, color=c, rasterized=True,
                    label="forward" if dr == "fwd" else "backward")
        ax.set_title(ttl)
        ax.set_xlabel("growth rate $\\alpha$")
        letter(ax, l)
    axs[0].set_ylabel("$x_\\mathrm{eff}$")
    axs[0].legend(loc="upper left", fontsize=7, markerscale=8)
    save(fig, "figS4_continuation")


def figS5():
    Fs = pd.read_csv(os.path.join(TAB, "fss_slopes.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    for fam, mk, c in (("ER", "o", C_COMP), ("SF2.5", "s", C_MUT)):
        e = Fs[(Fs.fam == fam) & (Fs.model == "glv")].sort_values("gamma", key=np.abs)
        ax.errorbar(e.gamma.abs(), e.slope, yerr=[e.slope - e.lo, e.hi - e.slope], fmt=mk + "-", ms=3.5, lw=0.9, capsize=2, color=c,
                    label="Erdős–Rényi" if fam == "ER" else "scale-free")
    ax.axhline(-1, color="0.6", ls=":", lw=0.6); ax.axhline(0, color="0.6", ls=":", lw=0.6)
    ax.set_xscale("log"); ax.set_xlabel("$|\\gamma|$"); ax.set_ylabel("exponent $b$ (Var $\\propto N^b$)")
    ax.set_title("Lotka–Volterra map, $\\alpha=2.7$"); ax.legend(fontsize=7); letter(ax, "a")
    ax = axs[1]
    for fam, mk, c in (("ER", "o", C_COMP), ("SF2.5", "s", C_MUT)):
        e = Fs[(Fs.fam == fam) & (Fs.model == "ricker")].sort_values("gamma", key=np.abs)
        ax.plot(e.gamma.abs(), e.slope_neff, mk + "-", ms=3.5, lw=0.9, color=c, label="Erdős–Rényi" if fam == "ER" else "scale-free")
    ax.axhline(-1, color="0.6", ls=":", lw=0.6); ax.axhline(0, color="0.6", ls=":", lw=0.6)
    ax.set_xscale("log"); ax.set_xlabel("$|\\gamma|$"); ax.set_ylabel("exponent in Var $\\propto N_\\mathrm{eff}^{b}$")
    ax.set_title("Ricker map, $\\alpha=3.6$, against $N_\\mathrm{eff}$"); ax.legend(fontsize=7); letter(ax, "b")
    for ax_ in fig.axes:
        ax_.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        lo_, hi_ = ax_.get_xlim()
        tv = [v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if lo_ <= v <= hi_]
        ax_.set_xticks(tv, [f"{v:g}" for v in tv])
    save(fig, "figS5_finite_size")


def figS6():
    H = pd.read_csv(os.path.join(TAB, "hetero_rows_rev.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    pos = (H.a_c - H.ost_lo) / (H.ost_hi - H.ost_lo)
    for comp, c, lab in ((True, C_COMP, "competitive"), (False, C_MUT, "mutualistic")):
        sel = (H.gamma < 0) == comp
        ax.hist(pos[sel].clip(0, 1), bins=40, color=c, alpha=0.6, label=lab, density=True)
    ax.set_xlabel("position of $a_c$ within the Ostrowski bounds")
    ax.set_ylabel("density")
    ax.set_title(f"Exact bounds hold in all {len(H):,} draws")
    ax.legend(fontsize=7)
    letter(ax, "a")
    ax = axs[1]
    d = H[(H.gamma < 0) & (H.kappa_min > 0)]
    ax.scatter(d.a_first, d.a_c, s=3, color=C_COMP, alpha=0.4, lw=0, rasterized=True)
    lo, hi = d[["a_first", "a_c"]].min().min(), d[["a_first", "a_c"]].max().max()
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.6)
    ax.set_xlabel("first-order flip $2/(1+\\sigma\\kappa^{(1)})$")
    ax.set_ylabel("exact flip $a_c$")
    ax.set_title("Convexity: $a_c$ never exceeds first order")
    letter(ax, "b")
    save(fig, "figS6_heterogeneity_bounds")


def figS7():
    from matplotlib.colors import FuncNorm
    M = dict(np.load(os.path.join(RES, "msf_grids.npz")))
    lo = min(float(np.min(M[f"{m}_L"])) for m in ("glv", "ricker"))
    hi = max(float(np.max(M[f"{m}_L"])) for m in ("glv", "ricker"))
    c = 0.02

    def fwd(x):
        x = np.asarray(x, float)
        return np.where(x >= 0, np.log1p(np.abs(x) / c) / np.log1p(hi / c), -np.log1p(np.abs(x) / c) / np.log1p(-lo / c))

    def inv(y):
        y = np.asarray(y, float)
        return np.where(y >= 0, c * np.expm1(y * np.log1p(hi / c)), -c * np.expm1(-y * np.log1p(-lo / c)))

    norm = FuncNorm((fwd, inv), vmin=lo, vmax=hi)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(wspace=0.3))
    for ax, (name, ttl), l in zip(axs, (("glv", "Lotka–Volterra map"), ("ricker", "Ricker map")), "ab"):
        al, ka, L = M[f"{name}_alpha"], M[f"{name}_kappa"], M[f"{name}_L"]
        im = ax.pcolormesh(al, ka, L.T, cmap="RdBu_r", norm=norm, shading="auto", rasterized=True)
        sel = ka > 0.02
        ax.contour(al, ka[sel], L[:, sel].T, levels=[0], colors="k", linewidths=0.7)
        ax.axhline(1.0, color="k", ls="--", lw=0.7)
        ax.set_xlabel("growth rate $\\alpha$")
        ax.set_ylabel("transverse eigenvalue $\\kappa$")
        ax.set_title(f"{ttl}: max $\\Lambda$ = {float(np.max(L)):.2f}")
        letter(ax, l)
    cb = fig.colorbar(im, ax=axs, fraction=0.04, pad=0.02)
    cb.set_ticks([-100, -10, -1, -0.1, 0, 0.1, 0.5, 1])
    cb.set_ticklabels(["$-100$", "$-10$", "$-1$", "$-0.1$", "0", "0.1", "0.5", "1"])
    cb.minorticks_off()
    cb.set_label("$\\Lambda(\\alpha,\\kappa)$, unclipped")
    save(fig, "figS7_msf_unclipped")

def make_all():
    figstyle.apply()
    NETS = nets.all_networks()
    N = json.load(open(os.path.join(RES, "numbers_rev.json")))
    for f, args in ((fig1, ()), (fig2, (NETS, N)), (fig3, (NETS, N)), (fig4, (N,)), (fig5, (N,)), (fig6, (N,)), (fig7, (N,)),
                    (fig8, (N,)), (figS1, ()), (figS2, ()), (figS3, ()), (figS4, ()), (figS5, ()), (figS6, ()), (figS7, ())):
        try:
            f(*args)
            print("ok", f.__name__, flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAILED", f.__name__, e, flush=True)


if __name__ == "__main__":
    which = sys.argv[1:]
    if which:
        figstyle.apply()
        NETS = nets.all_networks()
        N = json.load(open(os.path.join(RES, "numbers_rev.json")))
        for w in which:
            f = globals()[w]
            import inspect
            n = len(inspect.signature(f).parameters)
            f(*((NETS, N) if n == 2 else (N,) if n == 1 else ()))
            print("ok", w)
    else:
        make_all()
