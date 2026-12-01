"""Searches for the critical slip surface.

* :func:`grid_search_circle`      regular grid of centres and radii
* :func:`optimise_circle`         Nelder-Mead on centre and radius
* :func:`random_search_polyline`  random vertex perturbation for a non-circular surface
                                  (after Greco 1996)
"""
import math
import random

import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Point

from .analysis import analyse


def grid_search_circle(slope, n, xrange, yrange, n_radii=15, methods=("Bishop",),
                       min_span=0.05, max_ratio=0.4, bottom=None):
    """Critical circle by a grid of centres and radii.

    Parameters
    ----------
    slope : openlem.Slope
    n : int
        Number of slices used in every analysis.
    xrange, yrange : (min, max, count)
        Grid of centre coordinates.
    n_radii : int
        Radii per centre, from just outside the ground surface to the model bottom.
    methods : sequence of str
        The first method is used for the search (its minimum is returned for each method
        in ``methods`` independently).  "OMS" is always evaluated to reject surfaces on
        which Bishop's value is more than ``max_ratio`` away from the ordinary value.
    min_span : float
        Smallest accepted length of the surface as a fraction of the grid width.
    bottom : float, optional
        Elevation of the bottom of the model (default: lowest point of the exterior).

    Returns
    -------
    dict ``{method: (F, xc, yc, R, xL, xR)}`` and the number of circles evaluated.
    """
    x0, x1, nx = xrange
    y0, y1, ny = yrange
    ybot = min(p[1] for p in slope.rec["exterior"]) if bottom is None else bottom
    run_methods = tuple(dict.fromkeys(("OMS",) + tuple(methods)))
    best = {m: (math.inf,) for m in methods}
    count = 0
    for xc in np.linspace(x0, x1, nx):
        for yc in np.linspace(y0, y1, ny):
            d = slope.face.distance(Point(xc, yc))
            rmax = yc - ybot - 0.5
            if rmax <= d + 0.3:
                continue
            for R in np.linspace(d + 0.3, rmax, n_radii):
                try:
                    r = analyse(slope, dict(type="circle", xc=xc, yc=yc, r=R), n, methods=run_methods)
                except Exception:
                    continue
                if r["xR"] - r["xL"] < min_span * (x1 - x0):
                    continue
                count += 1
                if any(not np.isfinite(r[m]) for m in methods) or abs(r[methods[0]] / r["OMS"] - 1) > max_ratio:
                    continue
                for m in methods:
                    if r[m] < best[m][0]:
                        best[m] = (r[m], xc, yc, R, r["xL"], r["xR"])
    return best, count


def optimise_circle(slope, method, n, start, starts_scale=((1, 1, 1), (1.03, 0.97, 0.95), (0.97, 1.04, 1.06))):
    """Critical circle by Nelder-Mead from several starting circles.

    Parameters
    ----------
    start : (xc, yc, R)
        Starting circle; two more are made from it with ``starts_scale``.

    Returns
    -------
    dict with ``F``, ``xc``, ``yc``, ``R``, ``xL``, ``xR``, ``area`` (of the sliding mass)
    and ``evals``.
    """
    scale = np.array(start, dtype=float)

    def F(p):
        xc, yc, R = p
        try:
            r = analyse(slope, dict(type="circle", xc=float(xc), yc=float(yc), r=float(R)), n, methods=(method,))
            v = r[method]
            return float(v) if np.isfinite(v) and r["xR"] - r["xL"] >= 1e-3 else 1e3
        except Exception:
            return 1e3

    best, evals = None, 0
    for k in starts_scale:
        s = scale * np.array(k) / scale
        res = minimize(lambda q: F(q * scale), s, method="Nelder-Mead",
                       options=dict(xatol=2e-5, fatol=1e-8, maxfev=600))
        evals += res.nfev
        res = minimize(lambda q: F(q * scale), res.x, method="Nelder-Mead",
                       options=dict(xatol=1e-6, fatol=1e-10, maxfev=400))
        evals += res.nfev
        if best is None or res.fun < best.fun:
            best = res
    xc, yc, R = best.x * scale
    xL, xR = slope.circle_entry_exit(xc, yc, R)
    xs = np.linspace(xL, xR, 4001)
    yb = yc - np.sqrt(np.maximum(R * R - (xs - xc) ** 2, 0))
    h = slope.ytop(xs) - yb
    area = float(np.sum(0.5 * (h[1:] + h[:-1]) * np.diff(xs)))
    return dict(F=float(best.fun), xc=float(xc), yc=float(yc), R=float(R), xL=float(xL), xR=float(xR),
                area=area, evals=evals)


def random_search_polyline(slope, n, entry, exit_, n_vertices, xlimits, method="Spencer", seed=1,
                           iterations=1200, restarts=3, min_segment=0.5, max_angle=70.0, angle_tolerance=3.0):
    """Critical non-circular surface by random vertex perturbation (after Greco 1996).

    Starting from a shallow arc, one vertex at a time is moved by a random step and the
    move is kept if the factor of safety decreases.  The step shrinks after a run of
    failures.  A surface is admissible if its vertices are inside the soil, the base
    angle is below ``max_angle`` and the base inclination does not decrease from the toe
    to the crest by more than ``angle_tolerance`` degrees (concave-upward surface).

    Parameters
    ----------
    entry, exit_ : float
        Approximate abscissae of the toe and of the crest end of the surface.
    n_vertices : int
        Number of vertices including the two on the ground.
    xlimits : (xmin, xmax)
        Horizontal limits of the model for the vertices.
    seed : int
        Seed of the random generator.

    Returns
    -------
    ``(F, vertices)`` and the number of analyses.
    """
    xmin, xmax = xlimits
    ybot = min(p[1] for p in slope.rec["exterior"])
    rng = random.Random(seed)

    def admissible(pts):
        xs = [p[0] for p in pts]
        if any(xs[i + 1] - xs[i] < min_segment for i in range(len(xs) - 1)):
            return False
        if xs[0] < xmin + 0.5 or xs[-1] > xmax - 0.5:
            return False
        for i, (x, y) in enumerate(pts[1:-1], start=1):
            if y > slope.ytop(x) - 0.2 or y < ybot + 0.2:
                return False
        angs = [math.degrees(math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0]))
                for i in range(len(pts) - 1)]
        if any(abs(a) > max_angle for a in angs):
            return False
        return all(angs[i + 1] >= angs[i] - angle_tolerance for i in range(len(angs) - 1))

    def evaluate(pts):
        p = [(pts[0][0], float(slope.ytop(pts[0][0])))] + pts[1:-1] + [(pts[-1][0], float(slope.ytop(pts[-1][0])))]
        try:
            F = analyse(slope, dict(type="poly", pts=p), n, methods=(method,))[method]
        except Exception:
            return math.inf, p
        return (F, p) if np.isfinite(F) and F > 0.05 else (math.inf, p)

    def initial():
        xl = entry + rng.uniform(-3, 3)
        xr = exit_ + rng.uniform(-3, 3)
        pts = []
        for x in np.linspace(xl, xr, n_vertices):
            t = (x - xl) / (xr - xl)
            depth = (0.15 + 0.25 * rng.random()) * (xr - xl) * math.sin(math.pi * t)
            pts.append((float(x), float(slope.ytop(x)) - depth))
        pts[0] = (xl, float(slope.ytop(xl)))
        pts[-1] = (xr, float(slope.ytop(xr)))
        return pts

    best, evals = (math.inf, None), 0
    for _ in range(restarts):
        pts = initial()
        while not admissible(pts):
            pts = initial()
        F, pts = evaluate(pts)
        evals += 1
        step = 0.08 * (exit_ - entry)
        stall = 0
        for _ in range(iterations):
            cand = list(pts)
            i = rng.randrange(len(pts))
            dx = rng.uniform(-step, step)
            dy = rng.uniform(-step, step)
            if i in (0, len(pts) - 1):
                cand[i] = (cand[i][0] + dx, float(slope.ytop(cand[i][0] + dx)))
            else:
                cand[i] = (cand[i][0] + dx, cand[i][1] + dy)
            if not admissible(cand):
                continue
            Fc, cand = evaluate(cand)
            evals += 1
            if Fc < F:
                F, pts, stall = Fc, cand, 0
            else:
                stall += 1
                if stall > 60:
                    step *= 0.7
                    stall = 0
            if step < 0.05:
                break
        if F < best[0]:
            best = (F, pts)
    return best, evals
