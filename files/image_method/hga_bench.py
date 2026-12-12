"""Benchmark: GA (NuGApy blade/similitude) formulations vs hand-written VA code.

Replicates the papers' performance study (Figs. 4/6/7, Tables IV and the ~130%
speedup factor of the Springer chapter): the same four geometric-processing
steps -- test surface inclusion, reflect point on surface, test ray-surface
intersection, compute ray-surface intersection -- implemented with the
papers' HGA expressions (blade grade products of NuGApy) vs the papers' VA
expressions (last column of their Table III).
"""

from __future__ import annotations

import time

import numpy as np

from hga_rt import Hga, compute_ray_paths_2d, Stats, generate_sequences
from hga_rt import intersect_segments, test_surface_inclusion_2d


# ----------------------------------------------------------------- VA kernels
def va_reflect_point_line(a, q1, q2):
    """Paper Table III VA column: b = 2 (q1 + ((a - q1).v)/(v.v) v) - a."""
    a, q1, q2 = np.asarray(a), np.asarray(q1), np.asarray(q2)
    v = q2 - q1
    return 2.0 * (q1 + ((a - q1) @ v / (v @ v)) * v) - a


def va_sd_point_line(a, q1, q2):
    """Paper Table III VA column (2D signed distance)."""
    a, q1, q2 = np.asarray(a), np.asarray(q1), np.asarray(q2)
    v = q2 - q1
    return float((a[0] * v[1] - a[1] * v[0]) - (q1[0] * q2[1] - q1[1] * q2[0])) / float(np.hypot(v[0], v[1]))


def va_intersect_segments(p1, p2, q1, q2):
    """Paper Listing III-style VA intersection of two 2D segments."""
    a1 = va_sd_point_line(p1, q1, q2)
    a2 = va_sd_point_line(p2, q1, q2)
    if np.sign(a1) == np.sign(a2):
        return None
    b1 = va_sd_point_line(q1, p1, p2)
    b2 = va_sd_point_line(q2, p1, p2)
    if np.sign(b1) == np.sign(b2):
        return None
    t = a1 / (a1 - a2)
    return t * np.asarray(p2) + (1 - t) * np.asarray(p1)


def va_test_inclusion(a_i, s_q1, s_q2, n_q1, n_q2):
    """VA version of the 2D lit-region test (three oriented boundary lines)."""
    a = np.asarray(a_i)
    q1, q2 = np.asarray(s_q1), np.asarray(s_q2)
    n1, n2 = np.asarray(n_q1), np.asarray(n_q2)
    mid = 0.5 * (q1 + q2)
    away = mid + (mid - a) * 0.1
    lines = [((q1, q2), away), ((a, q1), q2), ((a, q2), q1)]
    for (u, v), probe in lines:
        u, v = np.asarray(u), np.asarray(v)
        if va_sd_point_line(probe, u, v) < 0.0:
            u, v = v, u
        d1 = va_sd_point_line(n1, u, v)
        d2 = va_sd_point_line(n2, u, v)
        if d1 < 0.0 and d2 < 0.0:
            return False
    return True


# --------------------------------------------------------------- benchmarking
def _bench(fn, n_iter, args_list):
    """Run fn over args_list repeatedly; return total seconds."""
    t0 = time.perf_counter()
    for _ in range(n_iter):
        for args in args_list:
            fn(*args)
    return time.perf_counter() - t0


def benchmark_geometry(rng, n_samples=2000, n_iter=3):
    """Random-points benchmark of the four geometric processing steps (2D).

    Returns dict: step -> (GA seconds, VA seconds, speedup %).
    """
    hga = Hga()

    # random scene data
    pts_a = rng.uniform(-5, 5, (n_samples, 2))
    q1s = rng.uniform(-5, 5, (n_samples, 2))
    q2s = rng.uniform(-5, 5, (n_samples, 2))
    q3s = rng.uniform(-5, 5, (n_samples, 2))
    scenes = list(zip(pts_a, q1s, q2s, q3s))

    def ga_reflect(a, q1, q2, q3):
        return hga.reflect_point_on_line(a, q1, q2)

    def ga_intersect(a, q1, q2, q3):
        return intersect_segments(hga, a, q3, q1, q2)

    def ga_test_inclusion(a, q1, q2, q3):
        from hga_rt import Segment2D
        seg = Segment2D(0, np.asarray(q1), np.asarray(q2))
        seg2 = Segment2D(1, np.asarray(q3), np.asarray(a))
        return test_surface_inclusion_2d(hga, a, seg, seg2)

    def ga_test_intersection(a, q1, q2, q3):
        r, _ = intersect_segments(hga, a, q3, q1, q2)
        return r is not None

    def va_reflect_(a, q1, q2, q3):
        return va_reflect_point_line(a, q1, q2)

    def va_intersect_(a, q1, q2, q3):
        return va_intersect_segments(a, q3, q1, q2)

    def va_test_inclusion_(a, q1, q2, q3):
        return va_test_inclusion(a, q1, q2, q3, a)

    def va_test_intersection_(a, q1, q2, q3):
        return va_intersect_segments(a, q3, q1, q2) is not None

    steps = {
        "reflect point on surface": (ga_reflect, va_reflect_),
        "compute ray-surface intersection": (ga_intersect, va_intersect_),
        "test surface inclusion in lit region": (ga_test_inclusion, va_test_inclusion_),
        "test ray-surface intersection": (ga_test_intersection, va_test_intersection_),
    }
    results = {}
    for name, (ga_fn, va_fn) in steps.items():
        # correctness cross-check on the same random data
        for a, q1, q2, q3 in scenes[:50]:
            ga_r = ga_fn(a, q1, q2, q3)
            va_r = va_fn(a, q1, q2, q3)
            if isinstance(ga_r, np.ndarray) and isinstance(va_r, np.ndarray):
                assert np.allclose(ga_r, va_r, atol=1e-9), (name, ga_r, va_r)
        tg = _bench(ga_fn, n_iter, scenes)
        tv = _bench(va_fn, n_iter, scenes)
        results[name] = (tg, tv, (tv / tg - 1.0) * 100.0 if tg > 0 else float("inf"))
    return results


def benchmark_full_procedure(room, pt, pr, m_values=(1, 2, 3), inclusion=True):
    """Full ComputeRayPaths timing: GA vs VA implementation, per max-reflection m."""
    hga = Hga()

    def run_ga(m):
        return compute_ray_paths_2d(hga, pt, pr, room, m, inclusion=inclusion)

    def run_va(m):
        return va_compute_ray_paths(pt, pr, room, m, inclusion=inclusion)

    out = {}
    for m in m_values:
        t0 = time.perf_counter(); paths_ga = run_ga(m); tg = time.perf_counter() - t0
        t0 = time.perf_counter(); paths_va = run_va(m); tv = time.perf_counter() - t0
        ga_set = sorted((tuple(p.surfaces), round(p.length, 6)) for p in paths_ga)
        va_set = sorted((tuple(s), round(float(l), 6)) for s, l in paths_va)
        assert ga_set == va_set, "GA and VA procedures disagree!"
        out[m] = (tg, tv, (tv / tg - 1.0) * 100.0 if tg > 0 else float("inf"), len(paths_ga))
    return out


def va_compute_ray_paths(pt, pr, walls, m, inclusion=True):
    """Complete VA (hand-coded) implementation of Algorithm I for the comparison."""
    walls = [(np.asarray(w[0], float), np.asarray(w[1], float)) for w in walls]
    pt, pr = np.asarray(pt, float), np.asarray(pr, float)

    def orient_lines(a, q1, q2):
        mid = 0.5 * (q1 + q2)
        away = mid + (mid - a) * 0.1
        lines = [((q1, q2), away), ((a, q1), q2), ((a, q2), q1)]
        out = []
        for (u, v), probe in lines:
            if va_sd_point_line(probe, u, v) < 0.0:
                u, v = v, u
            out.append((u, v))
        return out

    def inclusion_ok(a, s_i, s_next):
        for (u, v) in orient_lines(a, s_i[0], s_i[1]):
            d1 = va_sd_point_line(s_next[0], u, v)
            d2 = va_sd_point_line(s_next[1], u, v)
            if d1 < 0.0 and d2 < 0.0:
                return False
        return True

    L = []
    if all(va_intersect_segments(pt, pr, q1, q2) is None for q1, q2 in walls):
        L.append(((), float(np.linalg.norm(pr - pt))))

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
            a.append(va_reflect_point_line(a[i - 1], *walls[s_i]))
            if inclusion and i < n:
                if not inclusion_ok(a[i], walls[s_i], walls[seq[i]]):
                    skip = True
                    break
        if skip:
            continue
        b = [None] * n + [pr]
        good = True
        for i in range(n - 1, -1, -1):
            r = va_intersect_segments(a[i + 1], b[i + 1], *walls[seq[i]])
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
                if va_intersect_segments(pts[j], pts[j + 1], q1, q2) is not None:
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            continue
        L.append((tuple(seq), sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))))
    return L
