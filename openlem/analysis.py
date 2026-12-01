"""Analysis of a fixed slip surface, slice-number sweeps and Richardson extrapolation."""
import math
from collections import namedtuple

from ._checks import finite_float, positive_int
from .model import check_surface
from .solvers import ALL_METHODS, solve

Prepared = namedtuple("Prepared", "slices O xL xR ground_theta base")
Prepared.__doc__ = """Slices and geometry of a slip surface.

slices : list of dict (see :meth:`openlem.slope.Slope.build_slices`)
O : moment centre (centre of the circle, or of the circle through entry, lowest point and exit)
xL, xR : entry and exit abscissae
ground_theta : mean ground inclination between entry and exit (radians)
base : function y(x) of the slip surface
"""


def circle_through(p1, p2, p3):
    """Centre of the circle through three points."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return (0.5 * (ax + cx), max(ay, cy) + 1.0)
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    return (ux, uy)


def prepare(slope, surface, n, extra_breaks=("material", "polyline")):
    """Cut a slip surface into slices and attach the data the solvers need.

    Parameters
    ----------
    slope : openlem.Slope
    surface : dict
        ``{"type": "circle", "xc": .., "yc": .., "r": ..}`` or
        ``{"type": "poly", "pts": [(x, y), ...]}`` (first and last point on the ground).
    n : int
        Number of slices of equal width.  Extra boundaries are added at material
        interfaces and at the vertices of a polyline surface.
    """
    surface = check_surface(surface)
    n = positive_int(n, "number of slices")
    if surface["type"] == "circle":
        xc, yc, r = surface["xc"], surface["yc"], surface["r"]
        xL, xR = slope.circle_entry_exit(xc, yc, r)
        base = slope.base_circle(xc, yc, r)
        O = (xc, yc)
    else:
        pts = surface["pts"]
        xL, xR = float(pts[0][0]), float(pts[-1][0])
        base = slope.base_polyline(pts)
        O = circle_through(pts[0], min(pts, key=lambda p: p[1]), pts[-1])
    slices = slope.build_slices(base, xL, xR, n, extra_breaks=extra_breaks, poly_pts=surface.get("pts"))
    e = 1e-4
    for s in slices:
        xr = min(s["x2"] + e, xR)
        s["kh"], s["kv"] = slope.kh, slope.kv
        # inclinations of the ground and of the slip surface at the right face of the slice
        s["theta_face"] = math.atan2(slope.ytop(xr) - slope.ytop(s["x2"] - e), xr - s["x2"] + e)
        s["alpha_face"] = math.atan2(base(xr) - base(s["x2"] - e), xr - s["x2"] + e)
    ground_theta = math.atan2(slope.ytop(xR) - slope.ytop(xL), xR - xL)
    return Prepared(slices, O, xL, xR, ground_theta, base)


def reference_value(prep):
    """Bishop's factor of safety, used to select the physical root of the other methods.

    Returns None if it cannot be found.
    """
    try:
        oms = solve(prep.slices, "OMS", O=prep.O)
        return solve(prep.slices, "Bishop", O=prep.O, ref=oms)
    except Exception:
        return None


def solve_prepared(prep, method, ref=None):
    """Solve one method on prepared slices.  Returns a float, or ``(F, lambda)`` for Spencer and GLE."""
    return solve(prep.slices, method, O=prep.O, xL=prep.xL, xR=prep.xR, ground_theta=prep.ground_theta, ref=ref)


def analyse(slope, surface, n, methods=ALL_METHODS, extra_breaks=("material", "polyline")):
    """Factors of safety of one slip surface by several methods.

    Returns a dictionary ``{method: F}``.  For Spencer and GLE the interslice parameter is
    returned as ``"<method>_lambda"``.  A method that fails gives NaN and the message is
    stored as ``"<method>_err"``.  The entry and exit abscissae and the number of slices
    are returned as ``xL``, ``xR`` and ``nslices``.
    """
    prep = prepare(slope, surface, n, extra_breaks)
    ref = reference_value(prep)
    methods = tuple(methods)
    if not methods:
        raise ValueError("methods: expected at least one method name")
    out = {}
    for m in methods:
        try:
            r = solve_prepared(prep, m, ref=ref)
            out[m] = r[0] if isinstance(r, tuple) else r
            if isinstance(r, tuple):
                out[m + "_lambda"] = r[1]
        except Exception as e:
            out[m] = float("nan")
            out[m + "_err"] = str(e)
    out["xL"], out["xR"], out["nslices"] = prep.xL, prep.xR, len(prep.slices)
    return out


def richardson(F1, F2, n1, n2):
    """Extrapolated factor of safety from analyses with n1 < n2 slices (Richardson 1911).

    ``F_inf = F2 + (F2 - F1) / (q**2 - 1)`` with ``q = n2 / n1``.  The error of a fixed
    circle falls to about a quarter each time the number of slices doubles.

    Both slice counts must be positive integers with ``n2 > n1`` and both factors of
    safety finite: equal counts divide by zero and a decreasing pair silently
    extrapolates in the wrong direction, so either raises ``ValueError``.
    """
    n1 = positive_int(n1, "n1")
    n2 = positive_int(n2, "n2")
    if n2 <= n1:
        raise ValueError(f"richardson: the second slice count must be larger than the first, "
                         f"got n1={n1} and n2={n2}")
    F1 = finite_float(F1, "F1")
    F2 = finite_float(F2, "F2")
    q = n2 / n1
    return F2 + (F2 - F1) / (q * q - 1.0)


def slice_sweep(slope, surface, ns=(5, 10, 15, 20, 30, 50, 100, 200, 500, 1000),
                methods=("OMS", "Bishop", "Spencer"), reference_n=2000):
    """Factor of safety against the number of slices on a fixed surface.

    Returns a dictionary with ``n`` (list), ``F`` (``{method: [F, ...]}``), ``converged``
    (``{method: F at reference_n slices}``) and ``error_percent``
    (``{method: [100 (F - F_ref) / F_ref, ...]}``).  An entry of ``error_percent`` is NaN
    where the reference value is missing, so a method that failed at ``reference_n``
    slices does not turn the whole sweep into an exception.
    """
    ns = [positive_int(n, "n") for n in ns]
    if not ns:
        raise ValueError("ns: expected at least one number of slices")
    reference_n = positive_int(reference_n, "reference_n")
    methods = tuple(methods)
    if not methods:
        raise ValueError("methods: expected at least one method name")
    result = {"n": list(ns), "F": {m: [] for m in methods}}
    for n in ns:
        r = analyse(slope, surface, n, methods)
        for m in methods:
            result["F"][m].append(r[m])
    ref = analyse(slope, surface, reference_n, methods)
    result["reference_n"] = reference_n
    result["converged"] = {m: ref[m] for m in methods}
    result["error_percent"] = {
        m: [100.0 * (f - ref[m]) / ref[m] if (ref[m] and math.isfinite(ref[m])) else float("nan")
            for f in result["F"][m]]
        for m in methods}
    return result
