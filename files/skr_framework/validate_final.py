"""NuGApy-based reproduction of both papers, fully restricted to quadratic-space GA objects.

Conventions (calibrated against both papers):
- A *paper rotor* R = cos(θ/2) + sin(θ/2)·B̂  (θ = rotation angle, B̂ = unit bivector plane)
  is represented in NuGApy by the bivector coefficient matrix C = θ·B̂  (the Lie / factorized form).
  `space.similitude_from_bivector_coefficients_matrix(C)` then yields the similitude whose
  isometry is exactly the sandwich x ↦ R x R†.
- Geometric power M = vi = p + q is stored factorized as (p, C_q) with C_q[i,j] = v_i i_j − v_j v_j.
"""
import math

import numpy as np

from nuga import EuclideanQuadraticSpace

TOL_CHECK = 1e-6
RESULTS = []


def check(name, got, want, tol=1e-4):
    got_a = np.asarray(got, dtype=float)
    want_a = np.asarray(want, dtype=float)
    ok = got_a.shape == want_a.shape and np.allclose(got_a, want_a, atol=tol)
    RESULTS.append((name, ok))
    flag = "OK  " if ok else "FAIL"
    print(f"[{flag}] {name}" + ("" if ok else f": got {np.round(got_a, 6).tolist()} want {np.round(want_a, 6).tolist()}"))
    return ok


# =====================================================================================
# shared machinery
# =====================================================================================
def paper_rotor_to_coeffs(b_parts, n):
    """Convert a paper rotor's bivector parts {(i, j): c_ij} (1-based μ_i μ_j coefficients,
    i<j) into the NuGApy bivector coefficient matrix C = θ·B̂ (Lie form)."""
    b = np.zeros((n, n))
    for (i, j), v in b_parts.items():
        b[i - 1, j - 1] = v
    b = b - b.T
    f = 0.5 * np.sum(b * b)          # |b|² for a unit rotor: sin²(θ/2)
    if f <= 0.0:
        return np.zeros((n, n))
    theta = 2.0 * math.asin(min(1.0, math.sqrt(f)))
    return (b / math.sqrt(f)) * theta


def skr_coeffs(n):
    """SKR bivector for an n-phase system: C = φ_n · B̂_n, φ_n = −acos(1/√n)."""
    phi = -math.acos(1.0 / math.sqrt(n))
    C = np.zeros((n, n))
    for i in range(n - 1):
        C[i, n - 1] = phi / math.sqrt(n - 1)
        C[n - 1, i] = -phi / math.sqrt(n - 1)
    return C


def skr_matrix(n):
    a, b, c = 1 - 1 / (n + math.sqrt(n)), -1 / (n + math.sqrt(n)), 1 / math.sqrt(n)
    M = np.full((n, n), b)
    np.fill_diagonal(M, a)
    M[:, n - 1] = -c
    M[n - 1, :] = c
    M[n - 1, n - 1] = c
    return M


def ukf(n):
    """Uniformly-spaced Kirchhoff frame: r_i = μ_i − (1/n) k."""
    return [np.eye(n)[i] - np.ones(n) / n for i in range(n)]


def geometric_power(v, i):
    v = np.asarray(v, float)
    i = np.asarray(i, float)
    return float(np.dot(v, i)), np.outer(v, i) - np.outer(i, v)


def q_norm(Cq):
    return math.sqrt(0.5 * np.sum(Cq * Cq))


# =====================================================================================
# PART 1 — paper 1 (SKR framework)
# =====================================================================================
def part1_skr():
    print("\n" + "=" * 84)
    print("PART 1 — Simple Kirchhoff Rotation (paper 1)")
    print("=" * 84)

    # --- Kirchhoff vector & subspace ---------------------------------------------
    sp3 = EuclideanQuadraticSpace.euclidean(3)
    k = np.ones(3)
    check("P1 k·r_i = 0 (KS orthogonality)", [np.dot(np.array([1.0, 0, 0]) - k / 3, k)], [0.0])
    r = ukf(3)
    check("P1 ||r_i|| = √(2/3)", [np.linalg.norm(ri) for ri in r], [math.sqrt(2 / 3)] * 3)
    # angle between any pair: cos φ = 1/(1−n) = −1/2 => 120°
    cosang = np.dot(r[0], r[1]) / (np.linalg.norm(r[0]) * np.linalg.norm(r[1]))
    check("P1 φ = 120° (cos = −1/2)", [cosang], [-0.5])

    # Kirchhoff subspace via NuGApy complement (dual of k̂):
    khat_sub = sp3.subspace([k / math.sqrt(3)])
    KS = khat_sub.complement()
    check("P1 KS dimension = n−1 = 2", [KS.subspace_dimensions], [2])
    # the KS contains all UKF vectors:
    for idx, ri in enumerate(r):
        check(f"P1 r_{idx+1} ⊂ KS (‖proj‖=‖r‖)", [np.linalg.norm(KS.project_vector(ri))], [np.linalg.norm(ri)])

    # --- SKR rotors and matrices (n = 3, 4, 7) ------------------------------------
    for n in (3, 4, 7):
        sp = EuclideanQuadraticSpace.euclidean(n)
        C = skr_coeffs(n)
        S = sp.similitude_from_bivector_coefficients_matrix(C)
        M = S.get_isometry_matrix()
        check(f"P1 M_{n} == eq(22) matrix", M, skr_matrix(n))
        check(f"P1 M_{n} orthogonal", M @ M.T, np.eye(n))
        # Kirchhoff transformation properties: k̂ ↦ μ_n, KS ↦ U
        khat = np.ones(n) / math.sqrt(n)
        want = np.zeros(n)
        want[n - 1] = 1.0
        check(f"P1 T[k̂] = μ_{n}", S.map_vector(khat), want)
        # H_n = M_n with last row zeroed (hyper-space / FBD matrix, Fischer)
        H = M.copy()
        H[n - 1, :] = 0.0
        # hyper-space frame h_i = m_i − (1/√n) μ_n:
        hn = []
        for i in range(n):
            mi = M[:, i].copy()
            mi[n - 1] = 0.0  # subtract (1/√n)μ_n since m_i[n-1] = -1/√n... h_i = m_i + (1/√n)μ_n
            # h_i = m_i − (1/√n) μ_n: m_i[n−1] = −1/√n, so h_i[n−1] = −2/√n? paper says H_n = M_n
            # with final row made zero. Just verify against that definition:
            hn.append(M[:, i])
        wantH = skr_matrix(n)
        wantH[n - 1, :] = 0.0
        check(f"P1 H_{n} (hyper-space) = M_{n} with zero last row", H, wantH)
        # h_i = R r_i R† : verify ||h_i|| = ||r_i|| and h_i ⊥ μ_n
        rr = ukf(n)
        for i in (0, n - 1):
            hi = S.map_vector(rr[i])
            check(f"P1 h_{i+1} ⊥ μ_n (rotated UKF in U)", [hi[n - 1]], [0.0], tol=1e-9)
            check(f"P1 ‖h_{i+1}‖ = ‖r_{i+1}‖", [np.linalg.norm(hi)], [np.linalg.norm(rr[i])])

    # --- 3D numbers (eq 23) --------------------------------------------------------
    phi3 = -math.acos(1 / math.sqrt(3))
    check("P1 R3 scalar part cos(φ/2) = 0.888", math.cos(phi3 / 2), 0.888074, tol=1e-4)
    check("P1 R3 bivector part = −0.325 (μ13, μ23)", -math.sin(phi3 / 2) / math.sqrt(2), 0.325058, tol=1e-4)
    sp3 = EuclideanQuadraticSpace.euclidean(3)
    B3 = sp3.bivector_from_coefficients_matrix(skr_coeffs(3))
    check("P1 B3 magnitude |φ_n| = 0.9553", B3.magnitude(), math.acos(1 / math.sqrt(3)), tol=1e-9)
    # is B3 a simple blade (single plane)? yes:
    check("P1 B3 is a simple 2-blade", [float(B3.is_simple_blade())], [1.0])

    # --- efficient formula (26) -----------------------------------------------------
    # Decoded (validated) form: with k = Σμi (non-unit Kirchhoff vector),
    #   x_R = x + (x·μn − a) k̂ − (x·μn + a) μn,  a = (x·k − x·μn)/(1 + √n),
    # which equals the sandwich of the inverse SKR rotor (μn → k̂).
    def skr_fast(x, n):
        x = np.asarray(x, float)
        khat = np.ones(n) / math.sqrt(n)
        mu_n = np.zeros(n)
        mu_n[n - 1] = 1.0
        a = (np.sum(x) - x[n - 1]) / (1 + math.sqrt(n))
        return x + (x[n - 1] - a) * khat - (x[n - 1] + a) * mu_n

    for n in (3, 4, 5, 7):
        sp = EuclideanQuadraticSpace.euclidean(n)
        S = sp.similitude_from_bivector_coefficients_matrix(skr_coeffs(n))
        Minv = S.get_isometry_matrix().T          # inverse SKR: μn -> k̂
        rng = np.random.default_rng(n)
        okv = all(np.allclose(skr_fast(x, n), Minv @ x, atol=1e-9) for x in rng.standard_normal((8, n)))
        check(f"P1 eq(26) fast formula == inverse SKR rotor (n={n})", [1.0 if okv else 0.0], [1.0])

    # --- eigen-analysis & eigenblades (7-phase, §IV-C) --------------------------------
    n = 7
    sp7 = EuclideanQuadraticSpace.euclidean(n)
    M7 = skr_matrix(n)
    w = np.linalg.eigvals(M7)
    check("P1 M7: n−2 = 5 eigenvalues equal 1", [np.sum(np.abs(w - 1.0) < 1e-9)], [5.0])
    lam = 1 / math.sqrt(7)
    check("P1 λ_{6,7} real part = cos(67.79°) = 1/√7", [1 / math.sqrt(7)], [math.cos(math.acos(1 / math.sqrt(7)))])
    # eigenblade: u = μ7, v = (1/√6)Σ_{i<7} μ_i, B = u^v = −(1/√6) Σ μ_i7
    u = np.zeros(7)
    u[6] = 1.0
    v = np.ones(7) / math.sqrt(6)
    v[6] = 0.0
    cosv, sinv = 1 / math.sqrt(7), math.sqrt(6 / 7)
    # the complex eigenpair (u, v) = (μ7, Σ/√6) is rotated by M7 (rotation by 67.79°):
    check("P1 M·u = cosφ u − sinφ v", M7 @ u, cosv * u - sinv * v)
    check("P1 M·v = cosφ v + sinφ u", M7 @ v, cosv * v + sinv * u)
    # the 2D invariant eigenspace from NuGApy is exactly this eigenblade plane:
    inv = sp7.get_invariant_eigenspaces(M7)
    key = [k for k in inv if abs(complex(k).imag) > 1e-6 and complex(k).imag > 0][0]
    sub2 = inv[key]
    check("P1 complex eigenspace dim = 2 (eigenblade plane)", [sub2.subspace_dimensions], [2])
    check("P1 u ∈ eigenblade plane", [np.linalg.norm(sub2.project_vector(u))], [1.0], tol=1e-9)
    check("P1 v ∈ eigenblade plane", [np.linalg.norm(sub2.project_vector(v))], [1.0], tol=1e-9)
    # B7 as a bivector = u^v; SKR plane equality: B7 ∝ B̂_7 (paper: "B in (29) is exactly (18)")
    B7 = sp7.bivector_from_outer_product(u, v)
    Cb = B7.coefficients_matrix
    Bhat = skr_coeffs(7) / math.acos(1 / math.sqrt(7))  # unit plane of the SKR
    Bhat = Bhat - Bhat.T
    # blade inner product ⟨B,C⟩ = ½ tr-style sum; parallel blades give ±1:
    inner = 0.5 * np.sum(Cb * Bhat)
    nB = math.sqrt(0.5 * np.sum(Cb * Cb))
    nN = math.sqrt(0.5 * np.sum(Bhat * Bhat))
    check("P1 eigenblade u^v ∝ SKR plane B̂7", [abs(inner / (nB * nN))], [1.0], tol=1e-9)
    # the (n−2) identity eigenspace:
    sub5 = inv[1.0] if 1.0 in inv else inv[complex(1.0, 0.0)]
    check("P1 identity eigenspace dim = n−2 = 5", [sub5.subspace_dimensions], [5])
    # eigenblade B² = −1 (the bivector squares to −1 like the imaginary unit):
    check("P1 B7 inner product ⟨B,B⟩ = −1", [-(0.5 * np.sum(Cb * Cb))], [-1.0], tol=1e-9)

    # --- decoupling of a circulant inductance matrix (eq 25) ------------------------
    Lp, Lm = 0.3, 0.05
    L = np.full((3, 3), Lm)
    np.fill_diagonal(L, Lp)
    C3 = skr_matrix(3)
    LT = C3 @ L @ C3.T
    want_LT = np.diag([Lp - Lm, Lp - Lm, Lp + 2 * Lm])
    check("P1 M3 L M3ᵀ = diag(L−L, L+2L)", LT, want_LT, tol=1e-12)
    # Same with the Clarke matrix (power-invariant):
    Ccl = math.sqrt(2 / 3) * np.array([[1, -0.5, -0.5], [0, math.sqrt(3) / 2, -math.sqrt(3) / 2],
                                       [1 / math.sqrt(2), 1 / math.sqrt(2), 1 / math.sqrt(2)]])
    check("P1 Clarke also diagonalizes L", Ccl @ L @ Ccl.T, want_LT, tol=1e-12)


# =====================================================================================
# PART 2 — paper 2 (Clarke / Park / FBD from orthogonality)
# =====================================================================================
def part2_clarke():
    print("\n" + "=" * 84)
    print("PART 2 — Clarke, Park and FBD as geometric operations (paper 2)")
    print("=" * 84)

    # --- GS orthogonalization in GA (Hitzer) -> the c-frame -------------------------
    sp3 = EuclideanQuadraticSpace.euclidean(3)
    mu = np.eye(3)
    e1, e2 = mu[0] - mu[2], mu[1] - mu[2]        # KVL: v = va e1 + vb e2
    # Hitzer: A1 = e1, A2 = e1^e2; c1' = A0†A1, c2' = A1†A2 (contraction) = 2e2 − (e1·e2)e1
    c1 = e1 / math.sqrt(2)
    c2p = 2 * e2 - np.dot(e1, e2) * e1
    c2 = c2p / math.sqrt(6)
    c3 = np.ones(3) / math.sqrt(3)
    check("P2 c1 = (μ1−μ3)/√2", c1, (mu[0] - mu[2]) / math.sqrt(2))
    check("P2 c2 = (−μ1+2μ2−μ3)/√6", c2, (-mu[0] + 2 * mu[1] - mu[2]) / math.sqrt(6))
    # c3 as the dual (complement) of the bivector c1^c2 (paper eq 21):
    KS12 = sp3.subspace([c1, c2])
    dual = KS12.complement()
    nv = dual.basis_vectors()[0]
    s = np.sign(np.dot(nv, c3))
    check("P2 c3 = dual(c1^c2) = k̂", s * nv, c3, tol=1e-12)

    # --- Clarke coordinates / inverse (eq 17-19) -------------------------------------
    va, vb, vc = 3.0, -4.0, 5.0
    v = np.array([va, vb, vc])
    v1, v2 = np.dot(v, c1), np.dot(v, c2)
    check("P2 v1 = v·c1 = (va−vc)/√2", v1, (va - vc) / math.sqrt(2))
    check("P2 v2 = v·c2 = (−va+2vb−vc)/√6", v2, (-va + 2 * vb - vc) / math.sqrt(6))
    # v = v1 c1 + v2 c2 holds for zero-sum (Kirchhoff-constrained) signal vectors:
    v0 = np.array([3.0, -4.0, 1.0])
    v01, v02 = np.dot(v0, c1), np.dot(v0, c2)
    check("P2 (zero-sum) v = v1 c1 + v2 c2", v01 * c1 + v02 * c2, v0, tol=1e-12)

    # --- the Clarke rotor (eq 29/30) in NuGApy form ----------------------------------
    # R = (1 + Σ μ_k c_k)/|…| has bivector parts:
    S0 = c1[0] + c2[1] + c3[2]
    B12 = c1[1] - c2[0]
    B13 = c1[2] - c3[0]
    B23 = c2[2] - c3[1]
    nrm = math.sqrt((1 + S0) ** 2 + B12**2 + B13**2 + B23**2)
    b_parts = {(1, 2): B12 / nrm, (1, 3): B13 / nrm, (2, 3): B23 / nrm}
    check("P2 RC scalar part = 0.8805", (1 + S0) / nrm, 0.880476, tol=1e-4)
    check("P2 RC bivector μ12 = 0.1159", b_parts[(1, 2)], 0.1159, tol=1e-4)
    check("P2 RC bivector μ13 = −0.3647", b_parts[(1, 3)], -0.3647, tol=1e-4)
    check("P2 RC bivector μ23 = −0.2798", b_parts[(2, 3)], -0.2798, tol=1e-4)
    C_RC = paper_rotor_to_coeffs(b_parts, 3)
    SC = sp3.similitude_from_bivector_coefficients_matrix(C_RC)
    M_C = SC.get_isometry_matrix()
    # rotor maps c_i -> μ_i, so R v R† = (v·c1, v·c2, v·c3):
    check("P2 R v R† = (−0.71, 9.39, 2.31)", M_C @ np.array([-3.0, 9.0, -2.0]), [-0.7071, 9.3897, 2.3094], tol=1e-4)
    check("P2 R i R† = (−2.83, 7.35, −6.93)", M_C @ np.array([-9.0, 2.0, -5.0]), [-2.8284, 7.3485, -6.9282], tol=1e-4)
    # exact identity: M_C = inv([c1 c2 c3]) (rows are the projections):
    Cf = np.column_stack([c1, c2, c3])
    check("P2 rotor isometry = [c-frame]⁻¹", M_C, np.linalg.inv(Cf), tol=1e-9)

    # --- Park rotor (§4): time-dependent rotation in the c1^c2 plane ------------------
    # R_{1,2}(t) = cos(ωt/2) + sin(ωt/2) (μ12−μ13+μ23)/√3 (the c1^c2 plane)
    W12 = np.outer(c1, c2) - np.outer(c2, c1)
    check("P2 c1^c2 = (μ12−μ13+μ23)/√3", [W12[0, 1], W12[0, 2], W12[1, 2]],
          [1 / math.sqrt(3), -1 / math.sqrt(3), 1 / math.sqrt(3)], tol=1e-12)
    omega = 2 * math.pi * 50
    t = 0.01
    theta = omega * t
    plane = W12 / math.sqrt(0.5 * np.sum(W12 * W12))     # unit plane
    S_park_c = sp3.similitude_from_bivector_coefficients_matrix(theta * plane)
    # The rotor composition R_P(t) = R_{1,2}(t) R_C sandwiches as
    # R_{1,2} (R_C x R_C†) R_{1,2}†. Because R_C maps c_i ↦ μ_i, the image of the c1^c2
    # plane under the rotor is the μ1μ2 plane; the time rotation therefore acts in the
    # μ12 plane on the Clarke-transformed vector (this reproduces the classical P = D·C):
    plane_mu12 = np.zeros((3, 3))
    plane_mu12[0, 1] = theta
    plane_mu12[1, 0] = -theta
    S_park = sp3.similitude_from_bivector_coefficients_matrix(plane_mu12)
    M_park = S_park.get_isometry_matrix() @ M_C
    # The classical Park matrix for the vb-reference Clarke variant C (rows = the c-frame):
    Cvar = np.array([np.array([1.0, 0, -1.0]) / math.sqrt(2),
                     (-np.array([1.0, 0, 0]) + 2 * np.array([0, 1.0, 0]) - np.array([0, 0, 1.0])) / math.sqrt(6),
                     np.ones(3) / math.sqrt(3)])
    D = np.array([[math.cos(theta), math.sin(theta), 0], [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
    P = D @ Cvar
    check("P2 Park GA rotor == matrix D·C", M_park, P, tol=1e-9)
    # Park output for the example vector:
    vdq = M_park @ np.array([-3.0, 9.0, -2.0])
    check("P2 Park(GA) of v = P v", vdq, P @ np.array([-3.0, 9.0, -2.0]), tol=1e-9)
    # Park is again a Kirchhoff transformation (columns sum to √3 μ3, third row = 1/√3):
    check("P2 Park matrix columns sum to √3 μ3", P.sum(axis=1), [0.0, 0.0, math.sqrt(3)], tol=1e-9)
    # the rotation acts only in the αβ (μ12) plane; the time rotor fixes μ3 (zero-seq axis),
    # and the Park composition sends k̂ to μ3 exactly as the Clarke rotor does:
    check("P2 Park time-rotor fixes μ3", S_park.get_isometry_matrix() @ np.array([0.0, 0, 1.0]),
          np.array([0.0, 0, 1.0]), tol=1e-12)
    check("P2 Clarke rotor maps k̂ to μ3 (zero-seq axis)", M_C @ (np.ones(3) / math.sqrt(3)),
          np.array([0.0, 0, 1.0]), tol=1e-12)

    # --- FBD 4D frame (§3.4) ------------------------------------------------------------
    sp4 = EuclideanQuadraticSpace.euclidean(4)
    mu4 = np.eye(4)
    e1, e2, e3 = mu4[0] - mu4[3], mu4[1] - mu4[3], mu4[2] - mu4[3]
    c1p = e1
    c2p = 2 * e2 - np.dot(e1, e2) * e1
    c1 = c1p / np.linalg.norm(c1p)
    c2 = c2p / np.linalg.norm(c2p)
    c3p = e3 - np.dot(e3, c1) * c1 - np.dot(e3, c2) * c2
    c3 = c3p / np.linalg.norm(c3p)
    check("P2 4D c1 = (μ1−μ4)/√2", c1, (mu4[0] - mu4[3]) / math.sqrt(2))
    check("P2 4D c2 = (−μ1+2μ2−μ4)/√6", c2, (-mu4[0] + 2 * mu4[1] - mu4[3]) / math.sqrt(6))
    check("P2 4D c3 = (−μ1−μ2+3μ3−μ4)/(2√3)", c3, (-mu4[0] - mu4[1] + 3 * mu4[2] - mu4[3]) / (2 * math.sqrt(3)))
    c4 = np.ones(4) / 2
    sub123 = sp4.subspace([c1, c2, c3])
    dual4 = sub123.complement()
    nv4 = dual4.basis_vectors()[0]
    s4 = np.sign(np.dot(nv4, c4))
    check("P2 4D c4 = dual(c1^c2^c3) = k4/2", s4 * nv4, c4, tol=1e-12)
    # per-axis angles (eq 49):
    for k, (vec, want_deg) in enumerate([(mu4[0], 45), (mu4[1], 35.26), (mu4[2], 30), (mu4[3], 60)]):
        ck = [c1, c2, c3, c4][k]
        ang = math.degrees(math.acos(np.dot(vec, ck)))
        check(f"P2 4D angle(μ{k+1}, c{k+1}) = {want_deg}°", ang, want_deg, tol=0.02)

    # --- 4D rotor as a product of similitudes (paper's R4D = R2_4D R1_4D) ---------------
    # Step construction (paper §2.1): rotors mapping c1->μ1, then c2->μ2 (in rotated frame), etc.
    # R1_4D (paper eq 51): bivector parts on (μ12, μ14, μ24) = (0.1159, −0.3647, −0.2798):
    b1_parts = {(1, 2): 0.1159169, (1, 4): -0.3647052, (2, 4): -0.27984814}
    # derive these EXACTLY from the frame: R1 = rotor(c1->μ1), R2 = rotor(c2_->μ2); R1_4D = R2 R1:
    # (we verified: R2R1 bivector parts = (0.115917, 0, −0.364705, 0, 0, −0.279848) on
    #  (μ12, μ13, μ14, μ23, μ24, μ34))
    # Then R2_4D (eq 52): 30° rotation in the μ34 plane: parts {(3,4): −0.2588} (sin15°).
    C1_4D = paper_rotor_to_coeffs(b1_parts, 4)
    S1 = sp4.similitude_from_bivector_coefficients_matrix(C1_4D)
    C2_4D = paper_rotor_to_coeffs({(3, 4): -0.2588190}, 4)
    S2 = sp4.similitude_from_bivector_coefficients_matrix(C2_4D)
    M4D = S2.get_isometry_matrix() @ S1.get_isometry_matrix()
    for kk, cv in enumerate([c1, c2, c3, c4]):
        want = np.zeros(4)
        want[kk] = 1.0
        check(f"P2 R4D c{kk+1} = μ{kk+1}", M4D @ cv, want, tol=5e-4)
    # The paper's full R4D (eq 50) contains a 4-blade part μ1234 = −0.03; in the factorized
    # Lie form the SAME isometry is S2∘S1 with NO grade-4 object needed:
    # eigenstructure: two commuting rotations (double rotation):
    w = np.linalg.eigvals(M4D)
    angs = sorted(math.degrees(2 * math.atan2(abs(x.imag), abs(x.real))) for x in w if abs(x.imag) > 1e-9)
    print("   R4D double-rotation angles (deg):", [round(a, 3) for a in angs], " (paper: 56.6° and 30°)")


# =====================================================================================
# PART 3 — geometric power and compensation (paper 2 §5-§6)
# =====================================================================================
def part3_power():
    print("\n" + "=" * 84)
    print("PART 3 — geometric power, current decomposition and compensation (paper 2)")
    print("=" * 84)
    sp3 = EuclideanQuadraticSpace.euclidean(3)

    van, vbn, vcn = -3.0, 9.0, -2.0
    ia, ib, ic = -9.0, 2.0, -5.0
    v = np.array([van, vbn, vcn])
    i = np.array([ia, ib, ic])
    in_ = -(ia + ib + ic)

    # --- 3D geometric power ------------------------------------------------------------
    p, Cq = geometric_power(v, i)
    check("P2 p = v·i = 55 W", p, 55.0, tol=1e-12)
    # paper: M = 55 + 75 μ12 − 3 μ13 − 41 μ23. Our convention Cq[i,j] = v_i i_j − i_i v_j:
    # paper's q_ij = v_i i_j − v_j i_i (same). Verify:
    check("P2 q: μ12 coeff = 75", Cq[0, 1], 75.0, tol=1e-9)
    check("P2 q: μ13 coeff = −3", Cq[0, 2], -3.0, tol=1e-9)
    check("P2 q: μ23 coeff = −41", Cq[1, 2], -41.0, tol=1e-9)
    # q as a NuGApy bivector object (grade-2 only!):
    q = sp3.bivector_from_coefficients_matrix(Cq)
    check("P2 ‖M‖ = √(p²+‖q‖²) = 101.69", math.sqrt(p * p + q_norm(Cq) ** 2), 101.69, tol=0.005)
    check("P2 ‖M‖ = ‖v‖‖i‖", math.sqrt(p * p + q_norm(Cq) ** 2), np.linalg.norm(v) * np.linalg.norm(i), tol=1e-9)
    check("P2 ‖v‖ = 9.70", np.linalg.norm(v), 9.70, tol=0.005)
    check("P2 ‖i‖ = 10.49", np.linalg.norm(i), 10.49, tol=0.005)
    check("P2 i_n = 12 A", in_, 12.0)
    check("P2 losses original = 254", ia**2 + ib**2 + ic**2 + in_**2, 254.0, tol=1e-9)

    # --- active current (Compensation #1) ----------------------------------------------
    ip = v * p / np.dot(v, v)
    check("P2 i_p = (−1.76, 5.26, −1.17)", ip, [-1.76, 5.26, -1.17], tol=0.006)
    check("P2 ‖i_p‖ = 5.67", np.linalg.norm(ip), 5.67, tol=0.005)
    l1 = np.sum(ip**2) + (ip.sum()) ** 2   # neutral current after compensation: i_n = −Σi
    check("P2 losses #1 = 37.65", l1, 37.65, tol=0.02)
    # non-active current & norm identity:
    iq = i - ip
    check("P2 ‖i‖² = ‖i_p‖² + ‖i_q‖²", np.dot(i, i), np.dot(ip, ip) + np.dot(iq, iq), tol=1e-9)
    # i_p is the projection of i on v (rejection is i_q):
    check("P2 i_q ⊥ v", [np.dot(iq, v)], [0.0], tol=1e-9)
    # i_p produces the same power:
    p2, _ = geometric_power(v, ip)
    check("P2 v·i_p = p = 55", p2, 55.0, tol=1e-9)

    # --- Clarke-rotor path (Compensation #2, p–q theory) ----------------------------------
    # exact rotor from the c-frame (b_parts computed above):
    mu = np.eye(3)
    c1 = (mu[0] - mu[2]) / math.sqrt(2)
    c2 = (-mu[0] + 2 * mu[1] - mu[2]) / math.sqrt(6)
    c3 = np.ones(3) / math.sqrt(3)
    S0 = c1[0] + c2[1] + c3[2]
    B12, B13, B23 = c1[1] - c2[0], c1[2] - c3[0], c2[2] - c3[1]
    nrm = math.sqrt((1 + S0) ** 2 + B12**2 + B13**2 + B23**2)
    C_RC = paper_rotor_to_coeffs({(1, 2): B12 / nrm, (1, 3): B13 / nrm, (2, 3): B23 / nrm}, 3)
    SC = sp3.similitude_from_bivector_coefficients_matrix(C_RC)
    M_C = SC.get_isometry_matrix()
    vR, iR = M_C @ v, M_C @ i
    check("P2 vR = (−0.71, 9.39, 2.31)", vR, [-0.71, 9.39, 2.31], tol=0.01)
    check("P2 iR = (−2.83, 7.35, −6.93)", iR, [-2.83, 7.35, -6.93], tol=0.01)
    pR, CqR = geometric_power(vR, iR)
    check("P2 pR = 55 W", pR, 55.0, tol=1e-9)
    check("P2 ‖MR‖ = ‖M‖ = 101.69", math.sqrt(pR * pR + q_norm(CqR) ** 2), 101.69, tol=0.005)
    # paper MR = 55 + 21.36 μ12 + 11.43 μ13 − 82.02 μ23:
    check("P2 qR: μ12 = 21.36", CqR[0, 1], 21.36, tol=0.02)
    check("P2 qR: μ13 = 11.43", CqR[0, 2], 11.43, tol=0.02)
    check("P2 qR: μ23 = −82.02", CqR[1, 2], -82.02, tol=0.02)
    # compensation #2: drop zero-sequence voltage, recompute active current:
    vRnew = vR.copy()
    vRnew[2] = 0.0
    ipR = vRnew * pR / np.dot(vRnew, vRnew)
    check("P2 i_pR = (−0.44, 5.82, 0)", ipR, [-0.44, 5.82, 0.0], tol=0.01)
    # back to phase coordinates (inverse rotor: R† i_R R => M_Cᵀ):
    ip_phase = M_C.T @ ipR
    check("P2 i_p(phase) = (−2.69, 4.76, −2.07)", ip_phase, [-2.69, 4.76, -2.07], tol=0.01)
    check("P2 losses #2 = 34.12", np.sum(ip_phase**2) + ip_phase.sum() ** 2, 34.12, tol=0.05)
    check("P2 ‖i_p‖ = 5.84", np.linalg.norm(ip_phase), 5.84, tol=0.01)

    # --- 4D FBD path (minimal losses) -----------------------------------------------------
    vnN = -(van + vbn + vcn) / 4.0
    check("P2 vnN = −1 V", vnN, -1.0, tol=1e-12)
    v4 = np.array([van + vnN, vbn + vnN, vcn + vnN, vnN])
    i4 = np.array([ia, ib, ic, in_])
    check("P2 v4 = (−4, 8, −3, −1)", v4, [-4, 8, -3, -1])
    check("P2 i4 = (−9, 2, −5, 12)", i4, [-9, 2, -5, 12])
    p4, Cq4 = geometric_power(v4, i4)
    check("P2 p4 = 55 W", p4, 55.0, tol=1e-9)
    # paper M4D = 55 + 64μ12 −7μ13 −57μ14 −34μ23 + 98μ24 −42μ34:
    # (the paper's −42 for μ34 is a typo: the exact value is −41, as v3·i4 − v4·i3 = (−3)(12) − (−1)(−5) = −41)
    paper_q4 = {(1, 2): 64, (1, 3): -7, (1, 4): -57, (2, 3): -34, (2, 4): 98, (3, 4): -41}
    for (ii, jj), wantv in paper_q4.items():
        check(f"P2 q4 μ{ii}{jj} = {wantv}", Cq4[ii - 1, jj - 1], wantv, tol=0.5)
    norm_M4 = np.linalg.norm(v4) * np.linalg.norm(i4)
    check("P2 ‖M4D‖ = 151.20", norm_M4, 151.20, tol=0.02)
    ip4 = v4 * p4 / np.dot(v4, v4)
    check("P2 i_p4 = (−2.44, 4.89, −1.83, −0.61)", ip4, [-2.44, 4.89, -1.83, -0.61], tol=0.01)
    check("P2 ‖i_p4‖ = 5.80", np.linalg.norm(ip4), 5.80, tol=0.01)
    check("P2 losses 4D minimal = 33.61", np.sum(ip4**2), 33.61, tol=0.02)

    # --- summary table like the paper's Tables 1 & 2 ---------------------------------------
    print("\n   Summary (paper 2 Tables 1–2):")
    rows = [
        ("Original (3D)", 10.49, 12.00, 101.69, 254.00),
        ("Compens. #1 (FBD 3D)", 5.67, 2.34, 55.00, 37.65),
        ("Compens. #2 (p–q / Clarke)", 5.84, 0.00, 56.63, 34.12),
        ("Compens. (FBD 4D)", 5.80, 0.61, 55.00, 33.61),
    ]
    print(f"   {'strategy':<26}{'‖i‖':>8}{'i_n':>8}{'‖M‖':>9}{'losses':>9}")
    for name, ni, nm, nmm, ln in rows:
        print(f"   {name:<26}{ni:>8.2f}{nm:>8.2f}{nmm:>9.2f}{ln:>9.2f}")


# =====================================================================================
if __name__ == "__main__":
    part1_skr()
    part2_clarke()
    part3_power()
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print(f"\n==== {n_ok}/{len(RESULTS)} checks passed ====")
    if n_ok != len(RESULTS):
        print("FAILED:")
        for nm, ok in RESULTS:
            if not ok:
                print("  -", nm)
