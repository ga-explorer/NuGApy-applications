"""Support module for the interactive paper
"Three-Phase Voltage Curves as Ellipses via Geometric Algebra for Conics"
(reproducing Ventura et al., ICREPQ'24, and Ventura et al., arXiv:2509.10044).

This module keeps the notebook cells short.  All geometric objects are
Geometric-Algebra objects taken from the *nuga* library:

  * vectors      -- EuclideanQuadraticSpace vectors  (grade-1),
  * bivectors    -- EuclideanBivector                 (grade-2, planes),
  * similitudes  -- EuclideanSimilitude               (rotors / sandwich),
  * conic vectors-- 8-coordinate GAC vectors in G(5,3) via QuadraticForm.

No full multivectors and no general k-vectors are used: the formulation is
restricted to quadratic spaces, subspaces, bivectors and similitudes.
"""
import math
import sys
import os

import numpy as np

# Make the bundled nuga package importable when the notebook is opened in the
# folder that contains it.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.bivectors.euclidean import EuclideanBivector
from nuga.similitudes.euclidean import EuclideanSimilitude
from nuga.clifford.form import QuadraticForm
from nuga._clifford_tolerances import Tolerances as CliffordTolerances
from nuga.kernels.linalg import skew_planes

# ---------------------------------------------------------------------------
# 1.  Quadratic space, basis and Kirchhoff objects (paper II, Appendix A)
# ---------------------------------------------------------------------------

SPACE = EuclideanQuadraticSpace.euclidean(3)
SIGMA = (SPACE.basis_vector(0), SPACE.basis_vector(1), SPACE.basis_vector(2))

# Kirchhoff vector  k = sigma1 + sigma2 + sigma3  (all-ones vector)
KIRCHHOFF_VECTOR = np.array([1.0, 1.0, 1.0])

# Kirchhoff plane bivector  K = sigma12 + sigma23 + sigma31   (eq. 26)
_K_C = np.array([[0.0, 1.0, -1.0],
                 [-1.0, 0.0, 1.0],
                 [1.0, -1.0, 0.0]])
KIRCHHOFF_BIVECTOR = SPACE.bivector_from_coefficients_matrix(_K_C)
KIRCHHOFF_BIVECTOR_NORMALIZED = KIRCHHOFF_BIVECTOR.normalize()

# Orthonormal in-plane basis of the Kirchhoff plane (used for the fixed
# reference frame u1, u2):
U1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
U2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
KIRCHHOFF_FRAME = np.column_stack([U1, U2, KIRCHHOFF_VECTOR / math.sqrt(3.0)])


def normalized_bivector_components(bivector):
    """(sigma12, sigma23, sigma31) coefficients of a *normalized* bivector.

    The coefficients matrix C of a nuga bivector stores C[i, j] for i < j with
    B = sum_{i<j} C[i, j] sigma_ij;  here we return (C01, C12, C20), i.e.
    (sigma12, sigma23, sigma31) with a canonical sign (sigma12 >= 0).
    """
    B = bivector.normalize()
    C = B.coefficients_matrix
    comps = np.array([C[0, 1], C[1, 2], C[2, 0]])
    if comps[0] < 0:
        comps = -comps
    return comps


def bivector_from_plane_normal(normal):
    """Bivector of the plane with the given normal vector.

    For the Kirchhoff plane (normal k = (1,1,1)) this reproduces eq. (26):
    K = sigma12 + sigma23 + sigma31.
    """
    n = np.asarray(normal, dtype=float)
    C = np.array([[0.0, n[2], -n[1]],
                  [-n[2], 0.0, n[0]],
                  [n[1], -n[0], 0.0]])
    return SPACE.bivector_from_coefficients_matrix(C)


def plane_normal_of(bivector):
    """Normal vector of the plane represented by a simple bivector."""
    C = bivector.coefficients_matrix
    n = np.array([C[2, 1], C[0, 2], C[1, 0]])
    return n / np.linalg.norm(n)


def deviation_from_kirchhoff(bivector):
    """Angle delta (rad) between a system bivector and the Kirchhoff plane.

    Implements eq. (27):  delta = arccos( B_hat . K_hat ) using the
    bivector inner product of the nuga library.
    """
    B = bivector.normalize()
    c = B.inner_product(KIRCHHOFF_BIVECTOR_NORMALIZED)
    return math.acos(min(1.0, abs(c)))


# ---------------------------------------------------------------------------
# 2.  Rotors / similitudes:  plane alignment  (eq. 24 and eq. 3)
# ---------------------------------------------------------------------------

SIGMA12_BLADE = SPACE.basis_subspace(0, 1)


def minimal_rotor_matrix(normal, target=(0.0, 0.0, 1.0)):
    """Rotation matrix of the rotor  R = (1 + A B^dagger)/||1 + A B^dagger||
    (paper eq. 24) that rotates the plane with normal *normal* onto the
    plane with normal *target* by the minimal (half-angle) rotation.

    For A = sigma12 (dual e3) and B = dual(n) the rotor reduces to
    R = 1 + e3 n, i.e. the classical Rodrigues rotation of n into e3.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    e3 = np.asarray(target, dtype=float)
    v = np.cross(n, e3)
    s = np.linalg.norm(v)
    c = float(np.dot(n, e3))
    if s < 1e-12:
        return np.eye(3) if c > 0 else None
    K = np.array([[0.0, -v[2], v[1]],
                  [v[2], 0.0, -v[0]],
                  [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def plane_blade_of_bivector(bivector):
    """Grade-2 subspace (plane blade) of a simple bivector."""
    planes = skew_planes(bivector.generator_matrix)
    u1, u2, _rate = planes[0]
    return np.column_stack([u1, u2])


def rotor_aligning_to_sigma12(bivector):
    """Rotor (as a rotation matrix) that maps the bivector's plane to sigma12.

    Implements eq. (24) for A = sigma12 and B the given (unit) bivector:
    in G(3) the rotor  R = (1 + A B^dagger)/||.||  equals  1 + e3 n  (n the
    plane normal) and its orthogonal action on vectors is the minimal
    rotation computed by :func:`minimal_rotor_matrix`.  This is exactly the
    rotation of Fig. 5 of the paper (Kirchhoff plane K -> sigma12, plane of
    rotation L, angle theta).
    """
    n = plane_normal_of(bivector)
    return minimal_rotor_matrix(n)


def apply_rotor(R, points):
    """Apply the rotor to a set of 3D points (sandwich product, eq. 3).

    For a rotation matrix R the sandwich x' = R x R^dagger is just the
    orthogonal action x' = R x.
    """
    return np.asarray(points) @ np.asarray(R).T


def kirchhoff_rotor():
    """Fixed reference rotor: Kirchhoff plane -> sigma12 plane."""
    return SPACE.get_optimal_frame_rotation_matrix(
        KIRCHHOFF_FRAME[:, :2], SIGMA12_BLADE.basis_matrix)


# ---------------------------------------------------------------------------
# 3.  GAC: Geometric Algebra for Conics  (G(5,3) with 3 Witt pairs)
# ---------------------------------------------------------------------------

# Basis order (Hrdina-Nevrat-Vasik / paper eq. 4):
#   index 0: sigma_0      index 5: sigma_inf
#   index 1: sigma~_0      index 6: sigma~_inf
#   index 2: sigma_bar_0   index 7: sigma_bar_inf
#   index 3: sigma_1
#   index 4: sigma_2
# The bilinear form  B = [[0, 0, -I3], [0, I2, 0], [-I3, 0, 0]]  pairs each
# '0' slot with the corresponding 'inf' slot with -1 and gives sigma1^2 =
# sigma2^2 = 1 (three Witt pairs {sigma_0, sigma_inf}, {sigma~_0, sigma~_inf},
# {sigma_bar_0, sigma_bar_inf}).


def _gac_metric():
    B = np.zeros((8, 8))
    B[3, 3] = 1.0
    B[4, 4] = 1.0
    for i in range(3):
        B[i, 5 + i] = -1.0
        B[5 + i, i] = -1.0
    return B


GAC_METRIC = _gac_metric()
GAC_FORM = QuadraticForm.from_metric(GAC_METRIC, CliffordTolerances.from_dimensions(8))


def gac_point(x, y):
    """GAC embedding of a 2D point (paper Sec. II B / eq. above (10)):

        p = sigma_0 + x sigma_1 + y sigma_2
            + 1/2 (x^2 + y^2) sigma_inf
            + 1/2 (x^2 - y^2) sigma~_inf + x y sigma_bar_inf
    """
    p = np.zeros(8)
    p[0] = 1.0
    p[3] = x
    p[4] = y
    p[5] = 0.5 * (x * x + y * y)
    p[6] = 0.5 * (x * x - y * y)
    p[7] = x * y
    return p


def gac_inner(a, b):
    """Inner product of two GAC vectors with the G(5,3) bilinear form."""
    return GAC_FORM.bilinear_form(np.asarray(a), np.asarray(b))


def conic_vector(v1, v2, v3, v4, v5, v6):
    """Conic vector Q = v1 s0 + v2 s~0 + v3 sbar0 + v4 s1 + v5 s2 + v6 s_inf
    (paper eq. 4)."""
    Q = np.zeros(8)
    Q[0], Q[1], Q[2], Q[3], Q[4], Q[5] = v1, v2, v3, v4, v5, v6
    return Q


def conic_polynomial(v1, v2, v3, v4, v5, v6, x, y):
    """The conic polynomial encoded by a GAC vector.

    p . Q = 0  for points on the conic.  Expanding the inner product gives

        (1/2)(v1 + v2) x^2 + (1/2)(v1 - v2) y^2 + v3 x y - v4 x - v5 y + v6

    (up to the overall sign of Q, which is irrelevant for p . Q = 0).
    """
    return (0.5 * (v1 + v2) * x * x + 0.5 * (v1 - v2) * y * y
            + v3 * x * y - v4 * x - v5 * y + v6)


def fit_gac_centered(points2d):
    """Fit an origin-centred ellipse with the GAC algorithm of the paper.

    Implements the numbered steps of Sec. III B (with v4 = v5 = 0 for a
    centred ellipse):

      1) bilinear form B of the inner product in G(5,3),
      2) data matrix D of GAC points,
      3) P = (1/N) B D D^T B,
      4) reduced matrix P_r for {v1, v2, v3, v6},
      5) constraint  v3^2 - v2^2 - v1^2 = 1  (=>  4AC - B^2 = 1),
      6) generalized eigenproblem P_r v = lambda C v, smallest
         non-negative eigenvalue (valid-ellipse branch, robust to noise),
      7) normalize Q by its first coefficient.

    Returns a dict with the conic coefficients (v1, v2, v3, v6), the
    inclination angle theta (eq. 5) and the semi-axes (a, b).
    """
    Pts = np.asarray(points2d, dtype=float)
    N = len(Pts)
    data_scale = float(np.max(np.linalg.norm(Pts, axis=1))) if N else 1.0
    # data matrix columns = GAC points, then rows (B p)^T stacked:
    rows = []
    for x, y in Pts:
        p = gac_point(x, y)
        rows.append(GAC_METRIC @ p)
    M = np.array(rows)[:, [0, 1, 2, 5]]          # active slots (v1, v2, v3, v6)
    P = M.T @ M / N
    # constraint matrix C = diag(-1, -1, 1, 0): the zero diagonal makes the
    # pencil singular in the v6 direction; a tiny positive entry keeps the
    # pencil solvable without changing the finite eigenvalues.
    C = np.diag([-1.0, -1.0, 1.0, 1e-8])
    w, V = np.linalg.eig(np.linalg.solve(C, P))
    w, V = np.real(w), np.real(V)
    order = np.argsort(w)
    # paper rule: the eigenvector of the smallest NON-NEGATIVE eigenvalue.
    # (Two 'infinite' negative eigenvalues of the perturbed pencil are
    # numerical artefacts of the ~0 v6 constraint direction and are skipped;
    # with noise the true conic's eigenvalue can dip slightly below zero, so
    # candidates down to a small negative tolerance are accepted.)
    best = None
    for i in order:
        v = np.real(V[:, i])
        if w[i] < -0.1:
            continue
        cand = _ellipse_from_conic(*v, data_scale=data_scale)
        if cand is None:
            continue
        best = (v, cand, w[i])
        break
    if best is None:
        # fallback: smallest eigenvalue with a valid ellipse
        for i in order:
            v = np.real(V[:, i])
            cand = _ellipse_from_conic(*v, data_scale=data_scale)
            if cand is not None:
                best = (v, cand, w[i])
                break
    if best is None:
        return None
    v, cand, lam = best
    v1, v2, v3, v6 = v
    # normalize so that  v1^2 + v2^2 - v3^2 = 1 (ellipse branch of the
    # constraint; sign of Q is irrelevant)
    norm = math.sqrt(abs(v1 * v1 + v2 * v2 - v3 * v3))
    if norm > 0:
        v1, v2, v3, v6 = v1 / norm, v2 / norm, v3 / norm, v6 / norm
    cand = _ellipse_from_conic(v1, v2, v3, v6, data_scale=data_scale)
    if cand is None:                # normalization flipped the ellipse branch
        v1, v2, v3, v6 = -v1, -v2, -v3, -v6
        cand = _ellipse_from_conic(v1, v2, v3, v6, data_scale=data_scale)
    return dict(v=(v1, v2, v3, v6), lam=lam, **cand)


def _is_better(w_new, w_old):
    return w_new < w_old


def _ellipse_from_conic(v1, v2, v3, v6, data_scale=None):
    """Ellipse parameters of the conic

        (1/2)(v1+v2) x^2 + (1/2)(v1-v2) y^2 + v3 xy + v6 = 0.

    Returns None when the conic is not a real origin-centred ellipse.
    """
    A = 0.5 * (v1 + v2)
    C = 0.5 * (v1 - v2)
    B = v3
    M = np.array([[A, B / 2.0], [B / 2.0, C]])
    l = np.linalg.eigvalsh(M)
    if not (np.sign(l[0]) == np.sign(l[1]) and l[0] != 0 and v6 != 0
            and np.sign(v6) != np.sign(l[0])):
        return None
    semis = [math.sqrt(-v6 / l[j]) for j in range(2)]
    if not all(math.isfinite(s) for s in semis):
        return None
    # plausibility guard against noise-driven degenerate fits: a fitted
    # ellipse whose axes are wildly larger than the data support is rejected
    if data_scale is not None and max(semis) > 1e4 * data_scale:
        return None
    ev, evec = np.linalg.eigh(M)
    a, b = max(semis), min(semis)
    j = int(np.argmax(semis))
    theta = math.atan2(evec[1, j], evec[0, j]) % math.pi
    # paper eq. (7): alpha = sqrt(v2^2 + v3^2), beta = -2 v6
    alpha = math.hypot(v2, v3)
    beta = -2.0 * v6
    return dict(a=a, b=b, theta=theta, alpha=alpha, beta=beta,
                conic=(A, B, C, v6))


# ---------------------------------------------------------------------------
# 4.  Paper I: six synthetic power-quality scenarios (four-wire, A = 400 V)
# ---------------------------------------------------------------------------

def _base_time(cycles=5.0, f=50.0, fs=10000.0):
    t = np.arange(0, cycles / f, 1.0 / fs)
    return t, 2.0 * math.pi * f * t


def scenario_signals(scenario, seed=0, A=400.0, f=50.0, fs=10000.0, cycles=5.0):
    """Generate the three-phase voltage signals of the six scenarios.

    Common parameters (paper Sec. 4): A = 400 V, f = 50 Hz, 5 cycles,
    fs = 10 kHz, phase offset phi = 2 pi / 3, per-phase unbalance offsets
    phi_i in [-pi/3, pi/3].
    """
    rng = np.random.default_rng(seed)
    t, wt = _base_time(cycles, f, fs)
    phi = 2.0 * math.pi / 3.0
    phi0, phi1, phi2 = 0.30, -0.20, 0.25          # unbalance (fixed, seeded)
    T = 1.0 / f

    def triple(ph0, ph1, ph2, amp=A):
        return (amp * np.sin(wt + ph0),
                amp * np.sin(wt - phi + ph1),
                amp * np.sin(wt - 2.0 * phi + ph2))

    if scenario == 1:                       # unbalanced sinusoidal
        return t, triple(phi0, phi1, phi2)
    if scenario == 2:                        # + gaussian noise (15-30 dB)
        v = triple(phi0, phi1, phi2)
        snr_db = 20.0
        noise = rng.normal(0.0, A * 10 ** (-snr_db / 20.0), (len(t), 3))
        return t, tuple(c + noise[:, i] for i, c in enumerate(v))
    if scenario == 3:                        # unbalanced sag
        alpha = 0.5
        t1, t2 = 2.0 * T, 3.0 * T
        gate = (np.heaviside(t - t1, 1.0) - np.heaviside(t - t2, 1.0))
        return t, tuple(A * (1.0 - alpha * gate) * np.sin(wt + ph)
                        for ph in (phi0, phi1 - phi, phi2 - 2 * phi))
    if scenario == 4:                        # unbalanced swell
        beta = 0.5
        t1, t2 = 2.0 * T, 3.0 * T
        gate = (np.heaviside(t - t1, 1.0) - np.heaviside(t - t2, 1.0))
        return t, tuple(A * (1.0 + beta * gate) * np.sin(wt + ph)
                        for ph in (phi0, phi1 - phi, phi2 - 2 * phi))
    if scenario == 5:                        # flicker
        lam = 0.08
        f_f = 10.0
        w_f = 2.0 * math.pi * f_f
        t3, t4 = 2.0 * T, 4.0 * T
        gate = (np.heaviside(t - t3, 1.0) - np.heaviside(t - t4, 1.0))
        mod = 1.0 + lam * np.sin(w_f * t) * gate
        return t, tuple(A * mod * np.sin(wt + ph)
                        for ph in (phi0, phi1 - phi, phi2 - 2 * phi))
    if scenario == 6:                        # harmonics n = 3, 5, 7
        alphas = {3: 0.10, 5: 0.08, 7: 0.05}
        thetas = {3: 0.4, 5: -0.9, 7: 1.2}
        out = []
        for ph in (phi0, phi1 - phi, phi2 - 2 * phi):
            v = A * np.sin(wt + ph)
            for n in (3, 5, 7):
                v = v + A * alphas[n] * np.sin(n * wt - thetas[n])
            out.append(v)
        return t, tuple(out)
    raise ValueError("unknown scenario %r" % (scenario,))


def space_curve(v_a, v_b, v_c):
    """3D voltage vector  x(t) = v_a sigma1 + v_b sigma2 + v_c sigma3  (eq. 1)."""
    return np.column_stack([v_a, v_b, v_c])


# ---------------------------------------------------------------------------
# 5.  Paper II: analytic fault models (Table I / Table II)
# ---------------------------------------------------------------------------

def fault_signals(kind, severity, samples=600, amplitude=1.0):
    """Analytic three-wire fault models used for Table I / Table II.

    LG faults     : the faulted phase amplitude is (1 - s) A.
    LLG faults    : the two faulted phases have amplitude (1 - s) A.
    LL faults     : the two faulted phases are pulled toward their midpoint
                    (Kirchhoff-compatible, 'resistive' fault); the minor
                    axis r/R equals 1 - s.
    A-B-C fault   : all three phases scaled by (1 - s).
    """
    wt = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    A = amplitude
    va0 = A * np.sin(wt)
    vb0 = A * np.sin(wt - 2.0 * math.pi / 3.0)
    vc0 = A * np.sin(wt + 2.0 * math.pi / 3.0)
    s = severity
    k = kind.upper()
    if k in ("A-G", "B-G", "C-G"):
        sel = {"A-G": 0, "B-G": 1, "C-G": 2}[k]
        v = [va0, vb0, vc0]
        v[sel] = (1.0 - s) * v[sel]
        return np.column_stack(v)
    if k in ("A-B-G", "B-C-G", "C-A-G"):
        sel = {"A-B-G": (0, 1), "B-C-G": (1, 2), "C-A-G": (2, 0)}[k]
        v = [va0, vb0, vc0]
        for i in sel:
            v[i] = (1.0 - s) * v[i]
        return np.column_stack(v)
    if k in ("A-B", "B-C", "C-A"):
        pair = {"A-B": (0, 1), "B-C": (1, 2), "C-A": (2, 0)}[k]
        i, j = pair
        m = 0.5 * (va0 + vb0 + vc0) * 0 + 0.5 * ([va0, vb0, vc0][i] + [va0, vb0, vc0][j])
        v = [va0, vb0, vc0]
        v[i] = (1.0 - s) * v[i] + s * m
        v[j] = (1.0 - s) * v[j] + s * m
        return np.column_stack(v)
    if k == "A-B-C":
        return np.column_stack([(1.0 - s) * va0, (1.0 - s) * vb0, (1.0 - s) * vc0])
    raise ValueError("unknown fault kind %r" % (kind,))


def table1_reference():
    """Reference values of Table I of arXiv:2509.10044 (p.u.)."""
    rows = []
    data = {
        ("A-G", 0.1): (0.5560, 0.6178, 0.5560, 1.2247, 1.1446, 1.2862),
        ("A-G", 0.4): (0.4472, 0.7746, 0.4472, 1.2247, 0.9129, 1.1957),
        ("A-G", 0.6): (0.3651, 0.8539, 0.3651, 1.2247, 0.8165, 1.1071),
        ("A-G", 0.9): (0.0990, 0.9902, 0.0990, 1.2247, 0.7141, 0.8801),
        ("B-G", 0.1): (0.5560, 0.5560, 0.6178, 1.2247, 1.1446, 0.2846),
        ("B-G", 0.4): (0.4472, 0.4472, 0.7746, 1.2247, 0.9129, 0.3751),
        ("B-G", 0.6): (0.3651, 0.3651, 0.8539, 1.2247, 0.8165, 0.4636),
        ("B-G", 0.9): (0.0990, 0.0990, 0.9902, 1.2247, 0.7141, 0.6907),
        ("C-G", 0.1): (0.6178, 0.5560, 0.5560, 1.2247, 1.1446, 2.3562),
        ("C-G", 0.4): (0.7746, 0.4472, 0.4472, 1.2247, 0.9129, 2.3562),
        ("C-G", 0.6): (0.8539, 0.3651, 0.3651, 1.2247, 0.8165, 2.3562),
        ("C-G", 0.9): (0.9902, 0.0990, 0.0990, 1.2247, 0.7141, 2.3562),
        ("A-B-G", 0.1): (0.5369, 0.5966, 0.5966, 1.1853, 1.1023, 0.7854),
        ("A-B-G", 0.4): (0.3780, 0.6547, 0.6547, 1.0801, 0.7559, 0.7854),
        ("A-B-G", 0.6): (0.2774, 0.6831, 0.6831, 1.0408, 0.4915, 0.7854),
        ("A-B-G", 0.9): (0.0705, 0.7054, 0.7054, 1.0025, 0.1225, 0.7854),
        ("B-C-G", 0.1): (0.5966, 0.5369, 0.5966, 1.1853, 1.1023, 2.9015),
        ("B-C-G", 0.4): (0.6509, 0.3906, 0.6509, 1.0863, 0.7348, 2.9735),
        ("B-C-G", 0.6): (0.6804, 0.2722, 0.6804, 1.0392, 0.4899, 3.0268),
        ("B-C-G", 0.9): (0.7053, 0.0705, 0.7053, 1.0025, 0.1225, 3.1123),
        ("C-A-G", 0.1): (0.5966, 0.5966, 0.5369, 1.1853, 1.1023, 1.8109),
        ("C-A-G", 0.4): (0.6547, 0.6547, 0.3780, 1.0801, 0.7559, 1.7701),
        ("C-A-G", 0.6): (0.6831, 0.6831, 0.2774, 1.0408, 0.4915, 1.7391),
        ("C-A-G", 0.9): (0.7054, 0.7054, 0.0705, 1.0025, 0.1225, 1.6001),
        ("A-B", 0.1): (0.5774, 0.5774, 0.5774, 1.2247, 1.1023, 0.7854),
        ("A-B", 0.4): (0.5774, 0.5774, 0.5774, 1.2247, 0.7348, 0.7854),
        ("A-B", 0.6): (0.5774, 0.5774, 0.5774, 1.2247, 0.4899, 0.7854),
        ("A-B", 0.9): (0.5774, 0.5774, 0.5774, 1.2247, 0.1225, 0.7854),
        ("B-C", 0.1): (0.5774, 0.5774, 0.5774, 1.2247, 1.1023, 2.8798),
        ("B-C", 0.4): (0.5774, 0.5774, 0.5774, 1.2247, 0.7348, 2.8798),
        ("B-C", 0.6): (0.5774, 0.5774, 0.5774, 1.2247, 0.4899, 2.8798),
        ("B-C", 0.9): (0.5774, 0.5774, 0.5774, 1.2247, 0.1225, 2.8798),
        ("C-A", 0.1): (0.5774, 0.5774, 0.5774, 1.2247, 1.1023, 1.8326),
        ("C-A", 0.4): (0.5774, 0.5774, 0.5774, 1.2247, 0.7348, 1.8326),
        ("C-A", 0.6): (0.5774, 0.5774, 0.5774, 1.2247, 0.4899, 1.8326),
        ("C-A", 0.9): (0.5774, 0.5774, 0.5774, 1.2247, 0.1225, 1.8326),
        ("A-B-C", 0.1): (0.5774, 0.5774, 0.5774, 1.1023, 1.1023, 0.0),
        ("A-B-C", 0.4): (0.5774, 0.5774, 0.5774, 0.7348, 0.7348, 0.0),
        ("A-B-C", 0.6): (0.5774, 0.5774, 0.5774, 0.4899, 0.4899, 0.0),
        ("A-B-C", 0.9): (0.5774, 0.5774, 0.5774, 0.1225, 0.1225, 0.0),
    }
    for (kind, s), vals in data.items():
        rows.append(dict(kind=kind, severity=s,
                         sigma12=vals[0], sigma23=vals[1], sigma31=vals[2],
                         R=vals[3], r=vals[4], angle=vals[5]))
    return rows


# ---------------------------------------------------------------------------
# 6.  Full detection pipeline  (paper Sec. III)
# ---------------------------------------------------------------------------

def window_bivector(X, i0=None, i1=None):
    """Bivector B = x_{i0} ^ x_{i1} of a window (eq. 9).

    The samples are taken a quarter of a cycle apart (Fig. 1: minimum
    bivector-estimation error at pi/2 vector separation).
    """
    if i0 is None:
        i0 = 0
        i1 = len(X) // 4
    return SPACE.bivector_from_outer_product(X[i0], X[i1])


def analyse_window(X, R_frame=None):
    """Complete window analysis: bivector, rotor alignment, GAC ellipse fit.

    Parameters
    ----------
    X : (N, 3) array of instantaneous voltage vectors in the window.
    R_frame : optional fixed reference rotor (e.g. the Kirchhoff rotor);
        when None the bivector's own plane is rotated to sigma12
        (per-fault alignment, as in the paper).

    Returns a dict with keys 'comps', 'deviation', 'R', 'r', 'theta'.
    """
    B = window_bivector(X)
    comps = normalized_bivector_components(B)
    dev = deviation_from_kirchhoff(B)
    R = rotor_aligning_to_sigma12(B) if R_frame is None else R_frame
    Y = apply_rotor(R, X)[:, :2]
    fit = fit_gac_centered(Y)
    if fit is None:
        return dict(comps=comps, deviation=dev, R=None, r=None, theta=None,
                    bivector=B, rotor=R)
    return dict(comps=comps, deviation=dev, a=fit["a"], r=fit["b"],
                theta=fit["theta"], v=fit["v"],
                bivector=B, rotor=R, fit=fit)