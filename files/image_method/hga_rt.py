"""Homogeneous Geometric Algebra ray-tracing engine, multivector-free.

Implements the merged papers of Eid, Abuelenin & Soliman
("Ray-Tracing Propagation Modeling Based on Homogeneous Geometric Algebra",
IEEE Access 2019; "Efficient ray-tracing procedure for radio wave propagation
modeling using homogeneous geometric algebra", Electromagnetics 2020;
"Using Geometric Algebra for Formulating Electromagnetic Propagation
Ray-Tracing Preprocessing", Springer RAEMP 2020) using ONLY the blade /
subspace, bivector and similitude layers of NuGApy -- never full Clifford
multivectors or general k-vectors.

Every geometric object is a single-grade blade (k-subspace) of a 4-dimensional
euclidean quadratic space, exactly as in the papers' Tables II-III:

    point      Q = x e_x + y e_y + z e_z + e_w          (1-blade)
    direction  U = u_x e_x + u_y e_y + u_z e_z          (1-blade)
    line       L = Q1 ^ Q2                              (2-blade)
    plane      P = Q1 ^ Q2 ^ Q3                         (3-blade)

Versors (reflections) are NuGApy similitudes -- the factorized / Cartan
representation s * H(n_0) H(n_1) ... H(n_{k-1}) -- and rotor generators are
NuGApy bivectors (the Lie representation).  The geometric product of two
1-vectors is computed grade-wise as  v x = v | x + v ^ x  and the sandwich
v x v^{-1} as  (v|x) v^{-1} + (v^x) rcp v^{-1}, so only blade grades ever
appear.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from nuga.spaces.canonical import CanonicalQuadraticSpace

BASIS = ("x", "y", "z", "w")


class Hga:
    """The 4D homogeneous geometric algebra base space over NuGApy.

    ``space`` is a :class:`CanonicalQuadraticSpace` with signature (+,+,+,+);
    blades are its ``CanonicalSubspace`` objects and versors its
    ``CanonicalSimilitude`` objects.
    """

    def __init__(self):
        self.space = CanonicalQuadraticSpace.euclidean(4)
        # Pseudoscalar e_xyzw and its inverse, cached for the SD formulas.
        self.I4 = self.space.pseudoscalar()
        self.I4_inv = self.I4.ga_inverse()
        # e_xyw (2D pseudoscalar) and its inverse:
        E_xyw = self.space.subspace(self.space.basis_column_vectors(0, 1, 3), 1.0, assume_orthonormal=True)
        self.E_xyw = E_xyw
        self.E_xyw_inv = E_xyw.ga_inverse()

    # --------------------------------------------------------------- blades
    def point2(self, p):
        """2D point ``Q = x e_x + y e_y + e_w`` (paper Table II)."""
        return self.space.vector(np.array([p[0], p[1], 0.0, 1.0]))

    def point3(self, p):
        """3D point ``Q = x e_x + y e_y + z e_z + e_w`` (paper Table II)."""
        return self.space.vector(np.array([p[0], p[1], p[2], 1.0]))

    def direction(self, u, dim=3):
        """Direction vector with zero w coordinate (paper Table II)."""
        u = np.asarray(u, dtype=float)
        v = np.zeros(4)
        v[: len(u)] = u
        return self.space.vector(v)

    def line(self, q1, q2, dim=3):
        """Line ``L = Q1 ^ Q2`` through two points (paper Table II)."""
        P = (self.point2 if dim == 2 else self.point3)
        return P(q1).ga_op(P(q2))

    def plane(self, q1, q2, q3):
        """Plane ``P = Q1 ^ Q2 ^ Q3`` through three points (paper Table II)."""
        Q = [self.point3(q) for q in (q1, q2, q3)]
        return Q[0].ga_op(Q[1]).ga_op(Q[2])

    # ------------------------------------------------- grade-parts of the GP
    def gp_vector_parts(self, v, x):
        """Geometric product of two 1-vectors, kept as its two blade grades:

        ``v x = v lcp x + v ^ x``  (scalar part, bivector part).
        """
        return v.ga_lcp(x), v.ga_op(x)

    def sandwich_vxv_inv(self, v_vec, x_vec):
        """``v x v^{-1}`` for 1-vectors: ``(v|x) v^{-1} + (v^x) rcp v^{-1}``.

        Equals ``2 proj_v(x) - x``, i.e. the reflection of the direction x
        through the line (2D) / plane (3D) spanned by v.
        """
        V, X = self.space.vector(v_vec), self.space.vector(x_vec)
        Vinv = V.ga_inverse()
        scalar = V.ga_lcp(X)._weight
        biv = V.ga_op(X)
        return biv.ga_rcp(Vinv).to_vector() + scalar * Vinv.to_vector()

    # ------------------------------------------------------- paper Table III
    def reflect_point_on_line(self, a, q1, q2):
        """2D: ``B = Q1 + V (A - Q1) V^{-1}``, ``V = Q1 - Q2`` (Table III)."""
        q1 = np.asarray(q1, float)
        a = np.asarray(a, float)
        V = np.array([q1[0] - q2[0], q1[1] - q2[1], 0.0, 0.0])
        X = np.array([a[0] - q1[0], a[1] - q1[1], 0.0, 0.0])
        refl = self.sandwich_vxv_inv(V, X)
        return (np.array([q1[0], q1[1], 0.0, 1.0]) + refl)[:2]

    def reflect_point_on_plane(self, a, q1, q2, q3):
        """3D: ``B = Q1 + V (A - Q1) V^{-1}``, ``V = (Q1-Q2)^(Q2-Q3)``.

        The even versor V is a 2-blade; ``V X V^{-1}`` is evaluated with the
        blade-grade identity ``V X V^{-1} = X - 2 X_perp`` where ``X_perp`` is
        the component of X orthogonal to the plane blade V (computed with the
        blade projection kernel of the NuGApy subspace layer).
        """
        q1, q2, q3 = (np.asarray(q, float) for q in (q1, q2, q3))
        v1 = np.append(q1 - q2, 0.0)
        v2 = np.append(q2 - q3, 0.0)
        V = self.space.vector(v1).ga_op(self.space.vector(v2))  # 2-blade
        X = self.space.vector(np.append(np.asarray(a, float) - q1, 0.0))
        x = X.to_vector()
        x_par = V.project_vector(x)          # projection onto the plane blade
        refl = x - 2.0 * (x - x_par)         # reflect direction through plane
        B = np.append(q1, 1.0) + refl
        return B[:3]

    def sd_point_line(self, a, q1, q2, signed=True):
        """2D signed distance ``SD = (A ^ Q1 ^ Q2) lcp e_xyw^{-1}`` normalized.

        The raw trivector contraction gives the oriented double area
        ``det([a-q1; q2-q1])``; dividing by ``|q2 - q1|`` yields the signed
        point-line distance of the papers' VA column (sign convention: the
        det sign of ``((a - q1), (q2 - q1))``).
        """
        A, Q1, Q2 = self.point2(a), self.point2(q1), self.point2(q2)
        tri = A.ga_op(Q1).ga_op(Q2)
        raw = tri.ga_lcp(self.E_xyw_inv)._weight
        if not signed:
            return abs(raw)
        return float(raw) / float(np.linalg.norm(np.asarray(q2, float) - np.asarray(q1, float)))

    def sd_point_plane(self, a, q1, q2, q3):
        """3D signed distance ``SD = (A^Q1^Q2^Q3) lcp e_xyzw^{-1}`` normalized by |n|."""
        A, Q1, Q2, Q3 = (self.point3(p) for p in (a, q1, q2, q3))
        quad = A.ga_op(Q1).ga_op(Q2).ga_op(Q3)
        raw = quad.ga_lcp(self.I4_inv)._weight
        n = np.cross(np.asarray(q2, float) - np.asarray(q1, float), np.asarray(q3, float) - np.asarray(q1, float))
        return float(raw) / float(np.linalg.norm(n))

    def sd_line_line(self, p1, p2, q1, q2):
        """3D line-line signed distance ``SD = (P1^P2^Q1^Q2) lcp e_xyzw^{-1}`` normalized."""
        P1, P2, Q1, Q2 = (self.point3(p) for p in (p1, p2, q1, q2))
        quad = P1.ga_op(P2).ga_op(Q1).ga_op(Q2)
        raw = quad.ga_lcp(self.I4_inv)._weight
        n = np.cross(np.asarray(p1, float) - np.asarray(p2, float), np.asarray(q1, float) - np.asarray(q2, float))
        return float(raw) / float(np.linalg.norm(n))


# ====================================================================== 2D RT
@dataclass
class Segment2D:
    idx: int
    q1: np.ndarray
    q2: np.ndarray


@dataclass
class RayPath:
    points: list
    surfaces: list          # surface indices hit, in order
    length: float = 0.0


def intersect_segments(hga, p1, p2, q1, q2):
    """Paper 2D intersection of segments p1p2 and q1q2 via four point-line SDs.

    Returns (intersection_point, (a1, a2, b1, b2)) or (None, ...) if disjoint.
    """
    a1 = hga.sd_point_line(p1, q1, q2)
    a2 = hga.sd_point_line(p2, q1, q2)
    b1 = hga.sd_point_line(q1, p1, p2)
    b2 = hga.sd_point_line(q2, p1, p2)
    if np.sign(a1) == np.sign(a2) or np.sign(b1) == np.sign(b2):
        return None, (a1, a2, b1, b2)
    t = a1 / (a1 - a2)
    r = t * np.asarray(p2, float) + (1 - t) * np.asarray(p1, float)
    return r, (a1, a2, b1, b2)


def segment_contains(hga, seg_q1, seg_q2, r, eps=1e-9):
    """Point-on-segment test built from point-line SDs (paper's SD formulation)."""
    if abs(hga.sd_point_line(r, seg_q1, seg_q2)) > 1e-9:
        return False
    d = np.asarray(seg_q2, float) - np.asarray(seg_q1, float)
    t = float(np.dot(np.asarray(r, float) - np.asarray(seg_q1, float), d)) / float(np.dot(d, d))
    return -eps <= t <= 1.0 + eps


def lit_region_lines(hga, a_i, s_q1, s_q2):
    """The three boundary lines of the lit region G_i (paper Fig. 2).

    G_i is the region visible from the image point a_i through the finite
    surface s_i: the wedge (cone) between the two rays from a_i through the
    surface endpoints, intersected with the half-plane on the opposite side
    of the carrier line of s_i.  Boundary lines: l1 = carrier line of s_i,
    l2 = line through a_i and endpoint 1, l3 = line through a_i and endpoint 2.
    Returns the three lines as pairs of points ORDERED so that the lit region
    lies on the positive side of each (an SD computed with the pair as given
    is positive inside G_i, negative outside).
    """
    a = np.asarray(a_i, float)
    q1, q2 = np.asarray(s_q1, float), np.asarray(s_q2, float)
    # probes: points strictly inside G_i for orienting each line.
    mid = 0.5 * (q1 + q2)
    away = mid + (mid - a) * 0.1        # just past the surface, inside the cone
    lines = [
        ((q1, q2), away),   # l1: carrier line; probe on the far side of a_i
        ((a, q1), q2),      # l2: through a_i and endpoint 1; probe = endpoint 2
        ((a, q2), q1),      # l3: through a_i and endpoint 2; probe = endpoint 1
    ]
    oriented = []
    for (u, v), probe in lines:
        u, v = np.asarray(u, float), np.asarray(v, float)
        if hga.sd_point_line(probe, u, v) < 0.0:
            u, v = v, u                      # flip to put the lit side positive
        oriented.append((u, v))
    return oriented


def test_surface_inclusion_2d(hga, a_i, s_i, s_next):
    """Paper's TestSurfaceInclusion for 2D: is s_next (partly) inside lit G_i?

    The lit region is bounded by 3 oriented lines; for each line we compute the
    two endpoint SDs of s_next.  The test fails iff for SOME line both
    endpoints are strictly on the negative side.  Six SDs total.
    """
    lines = lit_region_lines(hga, a_i, s_i.q1, s_i.q2)
    sds = []
    for (lq1, lq2) in lines:
        d1 = hga.sd_point_line(s_next.q1, lq1, lq2)
        d2 = hga.sd_point_line(s_next.q2, lq1, lq2)
        sds += [d1, d2]
    for k in range(3):
        d1, d2 = sds[2 * k], sds[2 * k + 1]
        if d1 < 0.0 and d2 < 0.0:
            return False, sds
    return True, sds


def generate_sequences(n_surfaces, m, enabled=True):
    """Reflection sequences in the paper's reuse order (Q1=<1>, Q2=<1,2>, ...).

    A sequence is a list of surface indices with no two consecutive repeats.
    Order: depth-first, growing the current sequence before starting a new one.
    If ``enabled``, the caller is expected to prune with the lit-region test
    (the pruning itself happens in the tracing loop below).
    """
    seqs = []

    def grow(prefix):
        if len(prefix) >= 1:
            seqs.append(list(prefix))
        if len(prefix) == m:
            return
        for s in range(n_surfaces):
            if prefix and prefix[-1] == s:
                continue
            grow(prefix + [s])

    for s in range(n_surfaces):
        grow([s])
    return seqs


@dataclass
class Stats:
    """Counters replicating the paper's Table IV measurement categories."""
    inclusion_success: int = 0
    inclusion_failed: int = 0
    paths_accepted: int = 0
    paths_rejected: int = 0
    reflect_calls: int = 0
    test_intersection: int = 0
    compute_intersection: int = 0


def compute_ray_paths_2d(hga, pt, pr, surfaces, m, inclusion=True, stats=None):
    """Algorithm I of the papers, 2D case, fully blade/similitude based.

    surfaces: list of ((q1, q2)) tuples.  Returns list of RayPath.
    """
    if stats is None:
        stats = Stats()
    segs = [Segment2D(i, np.asarray(s[0], float), np.asarray(s[1], float)) for i, s in enumerate(surfaces)]
    L = []

    # --- direct ray (steps 2-5)
    R = np.asarray(pr, float) - np.asarray(pt, float)
    blocked = False
    for seg in segs:
        hit, _ = intersect_segments(hga, pt, pr, seg.q1, seg.q2)
        stats.test_intersection += 1
        if hit is not None:
            blocked = True
            break
    if not blocked:
        d = float(np.linalg.norm(R))
        L.append(RayPath([np.asarray(pt, float), np.asarray(pr, float)], [], d))
        stats.paths_accepted += 1

    # --- main loop (steps 6-21)
    for seq in generate_sequences(len(segs), m):
        n = len(seq)
        a = [np.asarray(pt, float)]
        b = [None] * (n + 1)
        b[n] = np.asarray(pr, float)
        skip = False
        for i, s_i in enumerate(seq, start=1):
            seg = segs[s_i]
            a_i = hga.reflect_point_on_line(a[i - 1], seg.q1, seg.q2)
            stats.reflect_calls += 1
            a.append(a_i)
            if inclusion and i < n:
                nxt = segs[seq[i]]
                ok, _ = test_surface_inclusion_2d(hga, a_i, seg, nxt)
                if inclusion:
                    stats.inclusion_success += 1 if ok else 0
                    stats.inclusion_failed += 0 if ok else 1
                if not ok:
                    skip = True
                    break
        if skip:
            stats.paths_rejected += 1
            continue
        Lk = RayPath([], list(seq))
        valid = True
        # Paper steps 11-17 in reverse: Y_i = (a[i+1], b[i+1]) intersected with
        # surface seq[i] gives the incidence point b[i]; pts = [pt, b_0..b_{n-1}, pr].
        b = [None] * n + [np.asarray(pr, float)]
        pts = [None] * n + [np.asarray(pr, float)]
        for i in range(n - 1, -1, -1):
            seg = segs[seq[i]]
            Yi = (a[i + 1], b[i + 1])
            r, _sd = intersect_segments(hga, Yi[0], Yi[1], seg.q1, seg.q2)
            stats.compute_intersection += 1
            if r is None:
                valid = False
                break
            b[i] = r
            pts[i] = r
        if not valid:
            stats.paths_rejected += 1
            continue
        # steps 15-17 + 18-21: validate every ray segment; segment j runs from
        # pts[j] to pts[j+1] with pts[j] on surface seq[j-1] and pts[j+1] on
        # surface seq[j]; BOTH adjacent reflecting surfaces are excluded from
        # the obstruction test (paper step 16: S - {s_{i+1}, s_{i+2}}).
        ptv = np.asarray(pt, float)
        seg_endpoints = [(ptv, pts[0])] + [(pts[i], pts[i + 1]) for i in range(n)]
        for j, (u, v) in enumerate(seg_endpoints):
            exclude = set()
            if j - 1 >= 0:
                exclude.add(segs[seq[j - 1]].idx)
            if j < n:
                exclude.add(segs[seq[j]].idx)
            obscured = False
            for seg2 in segs:
                if seg2.idx in exclude:
                    continue
                hit, _ = intersect_segments(hga, u, v, seg2.q1, seg2.q2)
                stats.test_intersection += 1
                if hit is not None:
                    obscured = True
                    break
            if obscured:
                valid = False
                break
        if not valid:
            stats.paths_rejected += 1
            continue
        pts = [ptv] + [p for p in pts]
        Lk.points = pts
        Lk.length = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
        L.append(Lk)
        stats.paths_accepted += 1
    return L


# ====================================================================== 3D RT
@dataclass
class Triangle3D:
    idx: int
    q1: np.ndarray
    q2: np.ndarray
    q3: np.ndarray


def intersect_segment_triangle(hga, p1, p2, tri):
    """Paper 3D intersection of segment p1p2 with triangle q1q2q3.

    Two point-plane SDs a1, a2 and three line-line SDs b1, b2, b3 (the SDs of
    the segment with the three edge carrier lines).  Intersection iff
    sign(a1) = -sign(a2) and sign(b1) = sign(b2) = sign(b3).  The intersection
    point is ``r = t p2 + (1-t) p1`` with ``t = a1 / (a1 - a2)``; it must also
    land inside the triangle (barycentric test, as in the papers' geometry).
    """
    a1 = hga.sd_point_plane(p1, tri.q1, tri.q2, tri.q3)
    a2 = hga.sd_point_plane(p2, tri.q1, tri.q2, tri.q3)
    if np.sign(a1) == np.sign(a2):
        return None
    b1 = hga.sd_line_line(p1, p2, tri.q2, tri.q3)
    b2 = hga.sd_line_line(p1, p2, tri.q3, tri.q1)
    b3 = hga.sd_line_line(p1, p2, tri.q1, tri.q2)
    # sign(b1) = sign(b2) = sign(b3) with zero treated as sign-compatible
    # (a boundary / parallel case is not a rejection; the barycentric test
    # below makes the final containment decision, exactly the role the three
    # edge-line SDs play in the papers' formulation).
    eps = 1e-12
    bs = [b for b in (b1, b2, b3)]
    pos = [b > eps for b in bs]
    neg = [b < -eps for b in bs]
    if all(pos) or all(neg):
        pass  # strictly same side: segment's projection may cross the triangle
    elif any(abs(b) <= eps for b in bs):
        pass  # boundary case: defer to the barycentric containment test
    else:
        return None
    t = a1 / (a1 - a2)
    r = t * np.asarray(p2, float) + (1 - t) * np.asarray(p1, float)
    # barycentric containment (the paper's equivalent "b" SD triple test)
    q = [np.asarray(tri.q1, float), np.asarray(tri.q2, float), np.asarray(tri.q3, float)]
    u, v = q[1] - q[0], q[2] - q[0]
    w = r - q[0]
    uu, uv, vv, wu, wv = (float(u @ u), float(u @ v), float(v @ v), float(w @ u), float(w @ v))
    denom = uu * vv - uv * uv
    if denom <= 0:
        return None
    s = (vv * wu - uv * wv) / denom
    tt = (uu * wv - uv * wu) / denom
    if s < -1e-9 or tt < -1e-9 or s + tt > 1.0 + 1e-9:
        return None
    return r


def segment_hits_any(hga, p1, p2, tris, exclude=()):
    """True if segment p1p2 intersects any triangle not in ``exclude``."""
    for tri in tris:
        if tri.idx in exclude:
            continue
        if intersect_segment_triangle(hga, p1, p2, tri) is not None:
            return True
    return False


def compute_ray_paths_3d(hga, pt, pr, triangles, m, inclusion=True, stats=None):
    """Algorithm I of the papers, 3D case (image method on triangles)."""
    if stats is None:
        stats = Stats()
    tris = [Triangle3D(i, np.asarray(t[0], float), np.asarray(t[1], float), np.asarray(t[2], float))
            for i, t in enumerate(triangles)]
    L = []
    pt, pr = np.asarray(pt, float), np.asarray(pr, float)

    if not segment_hits_any(hga, pt, pr, tris):
        L.append(RayPath([pt.copy(), pr.copy()], [], float(np.linalg.norm(pr - pt))))
        stats.paths_accepted += 1

    for seq in generate_sequences(len(tris), m):
        n = len(seq)
        a = [pt]
        skip = False
        for i, s_i in enumerate(seq, start=1):
            tri = tris[s_i]
            a_i = hga.reflect_point_on_plane(a[i - 1], tri.q1, tri.q2, tri.q3)
            stats.reflect_calls += 1
            a.append(a_i)
            if inclusion and i < n:
                ok = test_surface_inclusion_3d(hga, a_i, tri, tris[seq[i]])
                if ok:
                    stats.inclusion_success += 1
                else:
                    stats.inclusion_failed += 1
                if not ok:
                    skip = True
                    break
        if skip:
            stats.paths_rejected += 1
            continue
        # Paper steps 11-17 (reverse traversal): ray Y_i from image a[i+1] to
        # incidence b[i+1], intersected with surface seq[i]; the intersection
        # becomes b[i] -> pts[i].  pts = [pt, b_0, ..., b_{n-1}, pr].
        pts = [None] * n + [pr]
        valid = True
        for i in range(n - 1, -1, -1):
            tri = tris[seq[i]]
            r = intersect_segment_triangle(hga, a[i + 1], pts[i + 1], tri)
            stats.compute_intersection += 1
            if r is None:
                valid = False
                break
            pts[i] = r
        if not valid:
            stats.paths_rejected += 1
            continue
        # steps 15-17 + 18-21: validate each ray segment; segment j runs from
        # pts[j] to pts[j+1] where pts[j] lies on surface seq[j-1] and
        # pts[j+1] lies on surface seq[j].  The paper (step 16) tests R_{k,i}
        # against S - {s_{i+1}, s_{i+2}}: BOTH surfaces adjacent to the
        # segment are excluded, so a segment that merely starts/ends on its
        # own reflecting plane is not falsely reported as blocked.
        seg_endpoints = [(pt, pts[0])] + [(pts[i], pts[i + 1]) for i in range(n)]
        for j, (u, v) in enumerate(seg_endpoints):
            exclude = set()
            if j - 1 >= 0:
                exclude.add(tris[seq[j - 1]].idx)
            if j < n:
                exclude.add(tris[seq[j]].idx)
            stats.test_intersection += 1
            if segment_hits_any(hga, u, v, tris, exclude):
                valid = False
                break
        if not valid:
            stats.paths_rejected += 1
            continue
        full_pts = [pt] + pts
        Lk = RayPath(full_pts, list(seq),
                     sum(float(np.linalg.norm(full_pts[i + 1] - full_pts[i])) for i in range(len(full_pts) - 1)))
        L.append(Lk)
        stats.paths_accepted += 1
    return L


def test_surface_inclusion_3d(hga, a_i, tri, tri_next):
    """3D lit-region test: four planes bound the lit region (paper Section IV).

    Planes: the carrier plane of s_i, plus the three planes through a_i and
    each edge of s_i.  Each plane is ORIENTED so the lit region lies on its
    positive side: for the carrier plane the probe is the original source
    point (the mirror of a_i), for each edge plane the probe is the opposite
    vertex of s_i.  The next triangle fails the test iff all three of its
    vertices lie strictly on the negative side of some single bounding plane
    (12 point-plane SDs, as in the paper).
    """
    a_i = np.asarray(a_i, float)
    q1, q2, q3 = (np.asarray(v, float) for v in (tri.q1, tri.q2, tri.q3))
    # carrier plane, oriented by the source point (the mirror of a_i through
    # the plane of s_i lies in the lit half-space):
    mirrored = 2.0 * (q1 + q2 + q3) / 3.0 - a_i   # reflection of a_i through centroid-plane
    planes = [((q1, q2, q3), mirrored)]
    # cone planes through a_i and each edge, oriented by the opposite vertex:
    for (e1, e2), opposite in (((q1, q2), q3), ((q2, q3), q1), ((q3, q1), q2)):
        planes.append(((a_i, e1, e2), opposite))
    for (p1, p2, p3), probe in planes:
        if hga.sd_point_plane(probe, p1, p2, p3) < 0.0:
            p1, p2, p3 = p3, p2, p1        # flip orientation: lit side -> positive
        ds = [hga.sd_point_plane(v, p1, p2, p3) for v in (tri_next.q1, tri_next.q2, tri_next.q3)]
        if all(d < 0.0 for d in ds):
            return False
    return True


# ================================================================ EM field
def received_field(paths, wavelength=0.1, E0=1.0, Gamma=-0.7):
    """Eq. (1) of the papers: total E-field from all valid ray paths.

    Et = E0/dLOS * exp(-j k dLOS) + sum_paths Gamma^nr * E0/d * exp(-j k d),
    with k = 2*pi/lambda; each reflected path contributes the product of the
    reflection coefficients of the surfaces it hit (Gamma^nr here, one shared
    coefficient per wall as in the papers' simple scenario).
    """
    k = 2.0 * math.pi / wavelength
    Et = 0.0 + 0.0j
    details = []
    for path in paths:
        d = path.length
        if d <= 0:
            continue
        nr = len(path.surfaces)
        amp = (E0 / d) * (Gamma ** nr)
        ph = amp * np.exp(-1j * k * d)
        Et += ph
        details.append((d, nr, abs(amp), abs(ph)))
    return Et, details


def path_loss_db(paths, wavelength=0.1):
    """Received power / path loss under free-space + reflection amplitudes."""
    if not paths:
        return float("inf")
    k = 2.0 * math.pi / wavelength
    power = 0.0
    for path in paths:
        nr = len(path.surfaces)
        amp = (1.0 / path.length) * ((0.7) ** nr)
        power += (amp ** 2)
    return -10.0 * math.log10(4.0 * math.pi * power) if power > 0 else float("inf")


# ============================================================== compiled tier
# GMac-style "compiled" kernels: the blade expressions of Tables II-III expanded
# into inline scalar arithmetic, exactly the role of GMac's generated code in
# the papers (Listing II/IV).  Each kernel is validated against the blade tier
# above; use it for large sweeps (E-field heatmaps) where the general blade
# runtime would dominate the runtime.
def compiled_sd_point_line(a, q1, q2):
    """Inline expansion of SD = (A ^ Q1 ^ Q2) lcp e_xyw^{-1} / |q2 - q1|."""
    ax, ay = a[0], a[1]
    x1, y1 = q1[0], q1[1]
    x2, y2 = q2[0], q2[1]
    d = ax * (y1 - y2) - ay * (x1 - x2) + (x1 * y2 - y1 * x2)
    return d / np.hypot(x2 - x1, y2 - y1)


def compiled_reflect_point_on_line(a, q1, q2):
    """Inline expansion of B = Q1 + V(A - Q1)V^{-1}, V = Q1 - Q2 (Table III)."""
    ax, ay = a[0], a[1]
    x1, y1 = q1[0], q1[1]
    vx, vy = q1[0] - q2[0], q1[1] - q2[1]
    t = ((ax - x1) * vx + (ay - y1) * vy) / (vx * vx + vy * vy)
    return (2.0 * (x1 + t * vx) - ax, 2.0 * (y1 + t * vy) - ay)


def compiled_intersect_segments(p1, p2, q1, q2):
    """Inline expansion of the 4-SD segment intersection test."""
    a1 = compiled_sd_point_line(p1, q1, q2)
    a2 = compiled_sd_point_line(p2, q1, q2)
    if np.sign(a1) == np.sign(a2):
        return None
    b1 = compiled_sd_point_line(q1, p1, p2)
    b2 = compiled_sd_point_line(q2, p1, p2)
    if np.sign(b1) == np.sign(b2):
        return None
    t = a1 / (a1 - a2)
    return (t * p2[0] + (1 - t) * p1[0], t * p2[1] + (1 - t) * p1[1])


def _compiled_inclusion(a_i, s_q1, s_q2, n_q1, n_q2):
    """Inline 2D lit-region test (three oriented boundary lines, six SDs)."""
    def sd(p, u, v):
        return (p[0] * (u[1] - v[1]) - p[1] * (u[0] - v[0]) + (u[0] * v[1] - u[1] * v[0])) / np.hypot(v[0] - u[0], v[1] - u[1])
    a = a_i
    mid = (0.5 * (s_q1[0] + s_q2[0]), 0.5 * (s_q1[1] + s_q2[1]))
    away = (mid[0] + (mid[0] - a[0]) * 0.1, mid[1] + (mid[1] - a[1]) * 0.1)
    lines = [((s_q1, s_q2), away), ((a, s_q1), s_q2), ((a, s_q2), s_q1)]
    for (u, v), probe in lines:
        if sd(probe, u, v) < 0.0:
            u, v = v, u
        d1 = sd(n_q1, u, v)
        d2 = sd(n_q2, u, v)
        if d1 < 0.0 and d2 < 0.0:
            return False
    return True


def compiled_compute_ray_paths_2d(pt, pr, walls, m, inclusion=True):
    """Algorithm I with GMac-style compiled kernels (validated vs blade tier)."""
    walls = [(tuple(map(float, w[0])), tuple(map(float, w[1]))) for w in walls]
    pt, pr = tuple(map(float, pt)), tuple(map(float, pr))
    L = []
    if all(compiled_intersect_segments(pt, pr, q1, q2) is None for q1, q2 in walls):
        L.append(RayPath([np.asarray(pt), np.asarray(pr)], [],
                         float(np.hypot(pr[0] - pt[0], pr[1] - pt[1]))))

    def gen(prefix):
        if prefix:
            yield tuple(prefix)
        if len(prefix) == m:
            return
        for s in range(len(walls)):
            if prefix and prefix[-1] == s:
                continue
            yield from gen(prefix + [s])

    for seq in gen([]):
        n = len(seq)
        a = [pt]
        skip = False
        for i, s_i in enumerate(seq, start=1):
            a.append(compiled_reflect_point_on_line(a[i - 1], *walls[s_i]))
            if inclusion and i < n:
                if not _compiled_inclusion(a[i], walls[s_i][0], walls[s_i][1],
                                            walls[seq[i]][0], walls[seq[i]][1]):
                    skip = True
                    break
        if skip:
            continue
        b = [None] * n + [pr]
        good = True
        for i in range(n - 1, -1, -1):
            r = compiled_intersect_segments(a[i + 1], b[i + 1], *walls[seq[i]])
            if r is None:
                good = False
                break
            b[i] = r
        if not good:
            continue
        pts = [pt] + b[:n] + [pr]
        blocked = False
        for j in range(len(pts) - 1):
            for w, (q1, q2) in enumerate(walls):
                if j - 1 >= 0 and w == seq[j - 1]:
                    continue
                if j < n and w == seq[j]:
                    continue
                if compiled_intersect_segments(pts[j], pts[j + 1], q1, q2) is not None:
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            continue
        L.append(RayPath([np.asarray(p) for p in pts], list(seq),
                         sum(float(np.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
                             for i in range(len(pts) - 1))))
    return L
