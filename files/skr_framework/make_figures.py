"""Generate all figures for the interactive paper (used by notebook + HTML).

All figures are produced with NuGApy quadratic-space computations only.
Outputs PNG files into the figures/ folder next to this script.
"""
import math
import os

import numpy as np

import matplotlib.pyplot as plt

import nuga_mpl_style  # noqa: F401  (shared figure style of the interactive papers)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

from nuga import EuclideanQuadraticSpace  # noqa: E402

C1, C2, C3 = "#1f5aa6", "#c8323c", "#2a9d4b"  # palette


# ---------------------------------------------------------------------------
def fig_kirchhoff_geometry():
    """Fig 1: KV & KS + UKF in 3D (papers 1-2, Figs 2-4)."""
    sp = EuclideanQuadraticSpace.euclidean(3)
    mu = np.eye(3)
    k = np.ones(3)
    khat = k / np.sqrt(3)
    # UKF r_i = mu_i - k/3
    r = [mu[i] - k / 3 for i in range(3)]
    # KS plane basis: c1, c2 (from Hitzer GS on e1 = mu1-mu3, e2 = mu2-mu3)
    e1, e2 = mu[0] - mu[2], mu[1] - mu[2]
    c1 = e1 / np.sqrt(2)
    c2 = (2 * e2 - np.dot(e1, e2) * e1) / np.sqrt(6)

    fig = plt.figure(figsize=(9.5, 4.2), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    # KS plane (patch through origin with normal khat):
    xs = np.linspace(-1.2, 1.2, 2)
    X, Y = np.meshgrid(xs, xs)
    n = khat
    Z = -(n[0] * X + n[1] * Y) / n[2]
    ax.plot_surface(X, Y, Z, alpha=0.18, color=C1)
    ax.quiver(0, 0, 0, *khat, color=C2, lw=2.2, arrow_length_ratio=0.09)
    ax.text(*(khat * 1.18), r"$\hat{k}$ (Kirchhoff vector)", color=C2)
    for i, ri in enumerate(r):
        ax.quiver(0, 0, 0, *ri, color=C3, lw=2.0, arrow_length_ratio=0.09)
        ax.text(*(ri * 1.25), f"$r_{i+1}$", color=C3)
    for i in range(3):
        ax.quiver(0, 0, 0, *mu[i], color="0.45", lw=1.4, arrow_length_ratio=0.09,
                 linestyle="--")
        ax.text(*(mu[i] * 1.3), f"$\\mu_{i+1}$", color="0.35")
    ax.set_title("(a) Kirchhoff vector, KS plane and UKF $\\{r_i\\}$\n($120°$ apart, $\\|r_i\\|=\\sqrt{2/3}$)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=35)

    ax = fig.add_subplot(122, projection="3d")
    ax.plot_surface(X, Y, Z, alpha=0.18, color=C1)
    for v, lab, col in [(c1, "$c_1$", C2), (c2, "$c_2$", C2)]:
        ax.quiver(0, 0, 0, *v, color=col, lw=2.2, arrow_length_ratio=0.09)
        ax.text(*(v * 1.25), lab, color=col)
    c3 = khat
    ax.quiver(0, 0, 0, *c3, color="0.3", lw=2.0, arrow_length_ratio=0.09, linestyle="--")
    ax.text(*(c3 * 1.25), "$c_3=\\hat{k}$", color="0.3")
    ax.set_title("(b) Orthonormal $c$-frame from Gram–Schmidt\n(Clarke rotor $R_C$ maps $c_i\\mapsto\\mu_i$)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=35)
    fig.savefig(f"{OUT}/fig1_kirchhoff_geometry.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_skr_rotor():
    """Fig 2: SKR rotor action in 3D (paper 1, Figs 5-7)."""
    sp = EuclideanQuadraticSpace.euclidean(3)
    phi = -math.acos(1 / math.sqrt(3))
    C = np.zeros((3, 3))
    C[0, 2] = C[1, 2] = phi / math.sqrt(2)
    C[2, 0] = C[2, 1] = -phi / math.sqrt(2)
    S = sp.similitude_from_bivector_coefficients_matrix(C)
    M = S.get_isometry_matrix()
    khat = np.ones(3) / math.sqrt(3)
    mu = np.eye(3)
    r = [mu[i] - np.ones(3) / 3 for i in range(3)]
    h = [M @ ri for ri in r]

    fig = plt.figure(figsize=(9.5, 4.2), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    ax.quiver(0, 0, 0, *khat, color=C2, lw=2.4, arrow_length_ratio=0.08)
    ax.text(*(khat * 1.2), "$\\hat{k}$", color=C2)
    ax.quiver(0, 0, 0, 0, 0, 1, color="0.4", lw=2.0, linestyle="--", arrow_length_ratio=0.08)
    ax.text(0.02, 0.02, 1.22, "$\\mu_3$", color="0.4")
    for ri in r:
        ax.quiver(0, 0, 0, *ri, color=C1, lw=1.8, arrow_length_ratio=0.08)
    for hi in h:
        ax.quiver(0, 0, 0, *hi, color=C3, lw=1.8, arrow_length_ratio=0.08)
    ax.set_title("(a) SKR $R_3=1\\angle(-54.74°)|B_3$: rotates $\\hat{k}\\mapsto\\mu_3$;\nUKF $r_i$ (blue) $\\mapsto$ hyper-space frame $h_i$ (green)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=16, azim=40)

    ax = fig.add_subplot(122)
    n_vals = np.arange(2, 17)
    angles = np.degrees(np.arccos(1 / np.sqrt(n_vals)))
    ax.plot(n_vals, angles, "o-", color=C1, lw=2)
    for n, a in [(3, 54.74), (4, 60), (7, 67.79), (15, 75.6)]:
        ax.annotate(f"n={n}: {a:.2f}°", (n, math.degrees(math.acos(1 / math.sqrt(n)))),
                    textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("number of phases $n$")
    ax.set_ylabel("rotation angle $|\\varphi_n| = \\cos^{-1}(1/\\sqrt{n})$ (deg)")
    ax.set_title("(b) SKR rotor angle vs. phase count")
    ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig2_skr_rotor.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_power_decomposition():
    """Fig 3: geometric power & current decomposition (paper 2, Figs 8-9, Example 1)."""
    U, G = 230.0, 1.0 / 50.0
    w = 2 * math.pi * 50
    t = np.linspace(0, 40e-3, 800)
    va = math.sqrt(2) * U * np.cos(w * t)
    vb = math.sqrt(2) * U * np.cos(w * t - 2 * math.pi / 3)
    vc = math.sqrt(2) * U * np.cos(w * t + 2 * math.pi / 3)
    ia = math.sqrt(2) * G * U * np.cos(w * t)
    ib = math.sqrt(2) * G * U * np.cos(w * t - 2 * math.pi / 3)
    ic = math.sqrt(2) * G * U * np.cos(w * t + 2 * math.pi / 3)
    p = va * ia + vb * ib + vc * ic
    # q = (v1 i2 - v2 i1) etc: q12 for balanced = √3 U²G sin? compute directly:
    v = np.stack([va, vb, vc])
    i = np.stack([ia, ib, ic])
    Cq = np.einsum("it,jt->ijt", v, i) - np.einsum("jt,it->ijt", v, i)
    q12 = Cq[0, 1]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(t * 1e3, va, color=C1, lw=1.6, label="$v_a$")
    ax.plot(t * 1e3, vb, color=C1, lw=1.6, ls="--", label="$v_b$")
    ax.plot(t * 1e3, vc, color=C1, lw=1.6, ls=":", label="$v_c$")
    ax.set_title("(a) symmetric supply $v_a,v_b,v_c$ ($U=230$ V)")
    ax.set_xlabel("t (ms)")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t * 1e3, p, color=C3, lw=1.8, label="$p = \\langle vi\\rangle_0$")
    ax.plot(t * 1e3, q12, color=C2, lw=1.8, label="$q_{12}$ (bivector part)")
    ax.set_title("(b) geometric power $M = vi = p + q$:\nconstant $p=3U^2G$, $q$ plane coefficient")
    ax.set_xlabel("t (ms)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # current decomposition (projection/rejection):
    ax = axes[1, 0]
    ip = np.zeros_like(v)
    for k in range(len(t)):
        vk, ik = v[:, k], i[:, k]
        ip[:, k] = vk * (np.dot(vk, ik) / np.dot(vk, vk))
    iq = i - ip
    ax.plot(t * 1e3, ia, color="0.4", lw=1.4, ls=":", label="$i$ (original)")
    ax.plot(t * 1e3, ip[0], color=C3, lw=2.0, label="$i_{p,a}$ (active)")
    ax.plot(t * 1e3, iq[0], color=C2, lw=1.8, label="$i_{q,a}$ (non-active)")
    ax.set_title("(c) balanced resistive load: $i_q = 0$ (pure $\\cos\\varphi=1$)")
    ax.set_xlabel("t (ms)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # locus diagram (αβ trajectory):
    ax = axes[1, 1]
    c1 = np.array([1.0, 0, -1.0]) / math.sqrt(2)
    c2 = np.array([-1.0, 2.0, -1.0]) / math.sqrt(6)
    a = v.T @ c1
    b = v.T @ c2
    ax.plot(a, b, color=C1, lw=2.2)
    ax.plot(a[: 1], b[: 1], "o", color=C2, ms=7)
    th = np.linspace(0, 2 * math.pi, 100)
    ax.plot(np.sqrt(3) * U * np.cos(th), np.sqrt(3) * U * np.sin(th), "--", color="0.5",
            lw=1.2, label="nominal circle $\\sqrt{3}U$")
    ax.set_title("(d) Clarke trajectory $v_1,v_2$: balanced & sinusoidal $\\Rightarrow$ circle")
    ax.set_xlabel("$v_1$")
    ax.set_ylabel("$v_2$")
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig3_power_decomposition.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_compensation():
    """Fig 4: paper 2 Example 2 — compensation strategies & losses (Tables 1-2)."""
    v = np.array([-3.0, 9.0, -2.0])
    i = np.array([-9.0, 2.0, -5.0])
    p = float(np.dot(v, i))
    ip = v * p / np.dot(v, v)                     # FBD 3D (Compens. #1)
    # Clarke path (Compens. #2):
    mu = np.eye(3)
    c1 = (mu[0] - mu[2]) / math.sqrt(2)
    c2 = (-mu[0] + 2 * mu[1] - mu[2]) / math.sqrt(6)
    c3 = np.ones(3) / math.sqrt(3)
    S0 = c1[0] + c2[1] + c3[2]
    B12, B13, B23 = c1[1] - c2[0], c1[2] - c3[0], c2[2] - c3[1]
    nrm = math.sqrt((1 + S0) ** 2 + B12**2 + B13**2 + B23**2)
    b = np.array([B12, B13, B23]) / nrm
    f = 0.5 * np.sum(b * b)
    theta = 2 * math.asin(min(1.0, math.sqrt(f)))
    C = np.zeros((3, 3))
    C[0, 1], C[0, 2], C[1, 2] = theta * b
    C = C - C.T
    sp = EuclideanQuadraticSpace.euclidean(3)
    SC = sp.similitude_from_bivector_coefficients_matrix(C)
    M_C = SC.get_isometry_matrix()
    vR = M_C @ v
    pR = float(np.dot(vR, M_C @ i))
    vRnew = vR.copy()
    vRnew[2] = 0.0
    ipR = vRnew * pR / np.dot(vRnew, vRnew)
    ip_phase = M_C.T @ ipR                    # Compens. #2
    # 4D FBD path:
    vnN = -(v.sum()) / 4.0
    v4 = np.array([v[0] + vnN, v[1] + vnN, v[2] + vnN, vnN])
    i4 = np.array([i[0], i[1], i[2], -(i.sum())])
    p4 = float(np.dot(v4, i4))
    ip4 = v4 * p4 / np.dot(v4, v4)            # Compens. 4D

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    ax = axes[0]
    names = ["original", "FBD 3D\n(#1)", "p–q/Clarke\n(#2)", "FBD 4D\n(minimal)"]
    currents = [np.append(i, -i.sum()), np.append(ip, -ip.sum()),
                np.append(ip_phase, -ip_phase.sum()), ip4]
    losses = [np.sum(c * c) for c in currents]
    cols = ["0.55", C1, C2, C3]
    bars = ax.bar(names, losses, color=cols, width=0.62)
    for rect, lv in zip(bars, losses):
        ax.text(rect.get_x() + rect.get_width() / 2, lv + 3, f"{lv:.2f}",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("losses $\\sum i_x^2$ (A²)")
    ax.set_title("(a) transmission losses of the compensation strategies\n(same active power $p=55$ W in all cases)")
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(0, 285)

    ax = axes[1]
    labels = ["$i_a$", "$i_b$", "$i_c$", "$i_n$"]
    x = np.arange(4)
    wdt = 0.19
    for j, (cv, col, nm) in enumerate(zip(currents, cols, names)):
        ax.bar(x + (j - 1.5) * wdt, np.abs(cv), wdt, color=col, label=nm.replace("\n", " "))
    ax.set_xticks(x, labels)
    ax.set_ylabel("|current| (A)")
    ax.set_title("(b) wire currents before/after compensation\n(neutral current allowed for 4D/FBD strategies)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.savefig(f"{OUT}/fig4_compensation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_benchmark():
    """Fig 5: SKR vs Clarke timing (paper 1, Table 1 & Fig 8) using our own benchmark."""
    import time

    rng = np.random.default_rng(42)
    dims = [3, 5, 7, 10, 15]
    reps = 200
    skr_ms, mat_ms = [], []
    for n in dims:
        sp = EuclideanQuadraticSpace.euclidean(n)
        phi = -math.acos(1 / math.sqrt(n))
        C = np.zeros((n, n))
        for i in range(n - 1):
            C[i, n - 1] = phi / math.sqrt(n - 1)
            C[n - 1, i] = -phi / math.sqrt(n - 1)
        S = sp.similitude_from_bivector_coefficients_matrix(C)
        X = rng.standard_normal((reps, n))
        # generalized Clarke (Willems) matrix:
        Hw = np.zeros((n - 1, n))
        for r in range(1, n):
            Hw[r - 1, r - 1] = math.sqrt((n - r) / (n - r + 1))
            for j in range(r + 1, n + 1):
                Hw[r - 1, j - 1] = -1 / math.sqrt((n - r) * (n - r + 1))
        t0 = time.perf_counter()
        for _ in range(3):
            Y1 = np.array([S.map_vector(x) for x in X])
        t1 = time.perf_counter()
        for _ in range(3):
            Y2 = X @ Hw.T
        t2 = time.perf_counter()
        skr_ms.append((t1 - t0) / 3 * 1e3)
        mat_ms.append((t2 - t1) / 3 * 1e3)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(dims, skr_ms, "o-", color=C1, lw=2, label="SKR rotor (NuGApy similitude, per-vector)")
    ax.plot(dims, mat_ms, "s--", color=C2, lw=2, label="generalized Clarke matrix (vectorized)")
    ax.set_xlabel("number of phases $n$")
    ax.set_ylabel("time for 200 vectors (ms)")
    ax.set_title("Indicative single-thread timing (this Python reproduction)\nPaper 1 reports SKR 128% faster at n=3 and 1133% faster at n=15 in C#")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig5_benchmark.png")
    plt.close(fig)
    return dims, skr_ms, mat_ms


if __name__ == "__main__":
    fig_kirchhoff_geometry()
    fig_skr_rotor()
    fig_power_decomposition()
    fig_compensation()
    fig_benchmark()
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(f"{OUT}/{f}"))
    # verify non-blank:
    from PIL import Image
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".png"):
            im = Image.open(f"{OUT}/{f}").convert("L")
            h = im.histogram()
            print(f, im.size, "non-white ratio", round(1 - h[255] / sum(h), 4))
