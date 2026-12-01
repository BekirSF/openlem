"""Equilibrium equations and solvers of the methods of slices.

Methods (the names are the keys used throughout the package)

=========  ==========================================================================
OMS        Ordinary method of slices (Fellenius), with the normal force of Turnbull
           and Hvorslev (1967) and the pore pressure subtracted from the normal force.
OMS_orig   Original form of the ordinary method: N' = W cos(a) - u l.  Static loads only.
Bishop     Bishop's simplified method (moment equilibrium, X = 0).
Janbu      Janbu's simplified method without correction (force equilibrium, X = 0).
JanbuC     Janbu's simplified method with the correction factor f0 (Janbu 1973).
JanbuR     Janbu's generalised procedure of slices (line of thrust at one third).
Corps      Corps of Engineers, first method: interslice inclination equal to the
           average ground slope between entry and exit.
Corps2     Corps of Engineers, second method: interslice inclination equal to the
           ground slope at the right face of each slice.
LK         Lowe and Karafiath: interslice inclination equal to the mean of the ground
           and base inclinations at the right face of each slice.
Spencer    Spencer: constant interslice inclination, force and moment equilibrium.
GLE        Morgenstern and Price (general limit equilibrium) with a half-sine function.
=========  ==========================================================================

Slice forces (slice i, left face L, right face R): weight W, vertical seismic force
kv W (downwards), horizontal seismic force kh W towards -x, the load of ponded water
(normal to the ground), the base normal force N, the base shear
S = (c l + (N - u l) tan(phi)) / F acting up the slope on the mass, and the interslice
forces (E_L, X_L) on the left face and (-E_R, -X_R) on the right face, with
X = lambda f(x) E.

The force equilibrium of a slice is solved for N and E_R.  Its determinant (the
generalisation of Bishop's m_alpha to an inclined interslice force) is zero when

    F = tan(theta - alpha) tan(phi)

(the *breakdown value* of the slice).  A solution is accepted only if the determinant
is positive on every slice.  The root finder therefore scans the factor of safety,
rejects sign changes that pass through such poles and keeps the admissible root
closest to a reference value.
"""
import math

import numpy as np
from scipy.optimize import brentq, least_squares

ALL_METHODS = ("OMS", "Bishop", "Janbu", "JanbuC", "JanbuR", "Spencer", "GLE", "Corps", "Corps2", "LK")


# ---- force equilibrium marches ---------------------------------------------
def _march_X(slices, F, Xs, kh, kv):
    """Force equilibrium march from the toe with prescribed interslice shear Xs[i] on each right face."""
    EL = XL = 0.0
    Ns, Es = [], []
    for i, s in enumerate(slices):
        a, l, c, phi, u, W = s["alpha"], s["l"], s["c"], s["phi"], s["u"], s["W"]
        tphi = math.tan(phi)
        sa, ca = math.sin(a), math.cos(a)
        A = (c * l - u * l * tphi) / F
        B = tphi / F
        XR = Xs[i]
        N = (W * (1 + kv) - XL + XR + s["Pv"] - A * sa) / (ca + B * sa)
        ER = -N * sa + (A + B * N) * ca - kh * W + EL + s["Ph"]
        Ns.append(N)
        Es.append(ER)
        EL, XL = ER, XR
    return EL, Ns, Es


def _march(slices, F, lam, fvals, kh, kv):
    """Force equilibrium march from the toe (left) to the crest with X = lam * f * E.

    Returns the interslice force E at the last right face, the base normal forces and the
    smallest determinant of the slice equations.  ``fvals`` holds f at each right face.
    """
    EL = XL = 0.0
    Ns = []
    mindet = None
    for i, s in enumerate(slices):
        a, l, c, phi, u, W = s["alpha"], s["l"], s["c"], s["phi"], s["u"], s["W"]
        tphi = math.tan(phi)
        sa, ca = math.sin(a), math.cos(a)
        A = (c * l - u * l * tphi) / F        # S = A + B N
        B = tphi / F
        fR = fvals[i]
        a11, a12 = -sa + B * ca, -1.0
        a21, a22 = ca + B * sa, -lam * fR
        r1 = -(EL - kh * W + s["Ph"]) - A * ca
        r2 = W * (1 + kv) - XL + s["Pv"] - A * sa
        det = a11 * a22 - a12 * a21
        N = (r1 * a22 - a12 * r2) / det
        ER = (a11 * r2 - a21 * r1) / det
        Ns.append(N)
        EL, XL = ER, lam * fR * ER
        mindet = det if mindet is None else min(mindet, det)
    return EL, Ns, mindet


def _admissible(march_out):
    """A trial F is physically admissible if the slice determinant is positive on every slice."""
    return march_out[2] > 0.0


def _moment_residual(slices, F, Ns, kh, kv, O):
    """Sum of the moments about O of all external forces on the whole mass (interslice forces cancel)."""
    xo, yo = O
    M = 0.0
    for s, N in zip(slices, Ns):
        l, c, phi, u, W = s["l"], s["c"], s["phi"], s["u"], s["W"]
        S = (c * l + (N - u * l) * math.tan(phi)) / F
        am = s["alpha_m"]
        forces = [((0.0, -W * (1 + kv)), (s["cx"], s["cy"])),
                  ((-kh * W, 0.0), (s["cx"], s["cy"])),
                  ((-N * math.sin(am), N * math.cos(am)), (s["xm"], s["ybm"])),
                  ((S * math.cos(am), S * math.sin(am)), (s["xm"], s["ybm"])),
                  ((s["Ph"], -s["Pv"]), (s["xm"], s["ytm"]))]
        for (fx, fy), (px, py) in forces:
            M += (px - xo) * fy - (py - yo) * fx
    return M


# ---- root finding -----------------------------------------------------------
def _root1d(g, lo=0.2, hi=6.0, ref=None, npts=60, adm=None):
    """Roots of g on [lo, hi]; return the one closest to ``ref`` (the first one if ref is None).

    A sign change through a pole is not a root (|g| must fall below both bracket ends),
    and roots for which ``adm(F)`` is False are discarded.
    """
    grid = np.linspace(lo, hi, npts)
    vals = []
    for x in grid:
        try:
            vals.append(g(x))
        except Exception:
            vals.append(np.nan)
    vals = np.array(vals)
    roots = []
    for i in range(len(grid) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            try:
                r = brentq(g, grid[i], grid[i + 1], xtol=1e-8)
            except Exception:
                continue
            if not abs(g(r)) < min(abs(vals[i]), abs(vals[i + 1])):
                continue
            if adm is not None and not adm(r):
                continue
            roots.append(r)
            if ref is None:
                break
    if not roots:
        raise RuntimeError("no root bracket")
    if ref is None:
        return roots[0]
    return min(roots, key=lambda r: abs(r - ref))


# ---- Janbu's generalised procedure -----------------------------------------
def janbu_rigorous(slices, kh, kv, ref=None, thrust=1.0 / 3.0):
    """Janbu's generalised procedure of slices (Janbu 1973).

    The line of thrust is at a fixed fraction ``thrust`` of the interslice height above
    the base.  The interslice shears X_1..X_(n-1) and F are solved together by the
    Levenberg-Marquardt method from the moment equilibrium of every slice about its base
    midpoint and the horizontal force closure.  Starts from Janbu's simplified solution.
    Returns NaN when the iteration fails.
    """
    n = len(slices)
    if n < 3:
        return float("nan")
    X0 = np.zeros(n)
    F0 = _root1d(lambda F: _march_X(slices, F, X0, kh, kv)[0], ref=ref)

    def residuals(p):
        Xs = np.concatenate((p[:-1], [0.0]))
        F = p[-1]
        Eend, _, Es = _march_X(slices, F, Xs, kh, kv)
        res = np.zeros(n)
        EL = XL = 0.0
        for i, s in enumerate(slices[:-1]):
            ER, XR = Es[i], Xs[i]
            xm, ybm, W = s["xm"], s["ybm"], s["W"]
            M = (s["cx"] - xm) * (-W * (1 + kv)) - (s["cy"] - ybm) * (-kh * W)
            M += -(s["ytm"] - ybm) * s["Ph"]
            M += (s["x1"] - xm) * XL - (s["yb1"] + thrust * s["h1"] - ybm) * EL
            M += -(s["x2"] - xm) * XR + (s["yb2"] + thrust * s["h2"] - ybm) * ER
            res[i] = M / max(s["b"], 1e-9)
            EL, XL = ER, XR
        res[-1] = Eend
        return res

    p0 = np.concatenate((X0[:-1], [F0]))
    sol = least_squares(residuals, p0, method="lm", xtol=1e-10, ftol=1e-10, max_nfev=200 * n)
    if not sol.success and np.max(np.abs(sol.fun)) > 1e-3 * max(1.0, abs(sol.x[-1])):
        return float("nan")
    F = float(sol.x[-1])
    return F if 0.05 < F < 20 else float("nan")


# ---- Spencer and GLE --------------------------------------------------------
def _spencer_gle(slices, fvals, kh, kv, O, ref):
    """Solve force and moment equilibrium together by branch continuation in lambda.

    At lambda = 0 the force root nearest the reference is Janbu's simplified value and the
    moment root nearest it is Bishop's value.  Each is followed continuously in lambda
    (nearest genuine root to the previous one, poles rejected) until F_force = F_moment.
    This returns the physical solution when a continuous branch exists and avoids the
    spurious (F, lambda) pairs that appear when tan(theta - alpha) tan(phi) approaches -F
    on a steep slice.  Returns ``(F, lambda)``.
    """
    guess = ref if ref else 1.5

    def adm(lam):
        return lambda F: _admissible(_march(slices, F, lam, fvals, kh, kv))

    def Ff(lam, prev):
        return _root1d(lambda F: _march(slices, F, lam, fvals, kh, kv)[0], ref=prev, adm=adm(lam))

    def Fm(lam, prev):
        return _root1d(lambda F: _moment_residual(slices, F, _march(slices, F, lam, fvals, kh, kv)[1], kh, kv, O),
                       ref=prev, adm=adm(lam))

    def follow(direction):
        f0 = Ff(0.0, guess)
        m0 = Fm(0.0, guess)
        h0 = f0 - m0
        step = 0.1 * direction
        lam = 0.0
        for _ in range(16):
            lam1 = lam + step
            try:
                f1 = Ff(lam1, f0)
                m1 = Fm(lam1, m0)
            except Exception:
                return None
            if abs(f1 - f0) > 0.35 * f0 or abs(m1 - m0) > 0.35 * m0:
                return None                      # branch lost (a pole was crossed)
            h1 = f1 - m1
            if h0 * h1 <= 0:                     # bracketed: refine by bisection in lambda
                a, b, fa, ma, ha = lam, lam1, f0, m0, h0
                for _ in range(30):
                    c = 0.5 * (a + b)
                    fc = Ff(c, fa)
                    mc = Fm(c, ma)
                    hc = fc - mc
                    if ha * hc <= 0:
                        b = c
                    else:
                        a, fa, ma, ha = c, fc, mc, hc
                    if abs(b - a) < 1e-6:
                        break
                c = 0.5 * (a + b)
                return Ff(c, fa), c
            lam, f0, m0, h0 = lam1, f1, m1, h1
        return None

    res = follow(+1)
    if res is None:
        res = follow(-1)
    if res is None:
        raise RuntimeError("no continuous Spencer/GLE branch")
    return res


def interslice_function(method, slices, xL, xR, ground_theta):
    """Return ``(lam, fvals)`` for the methods with a prescribed interslice function.

    ``X = lam * f * E`` with ``lam = 0`` for Bishop and Janbu, ``lam = 1`` and
    ``f = tan(theta)`` for the Corps of Engineers and Lowe-Karafiath methods.
    """
    n = len(slices)
    if method in ("Bishop", "Janbu"):
        return 0.0, np.zeros(n)
    if method == "Corps":
        return 1.0, np.full(n, math.tan(ground_theta))
    if method == "Corps2":
        return 1.0, np.array([math.tan(s["theta_face"]) for s in slices])
    if method == "LK":
        return 1.0, np.array([math.tan(0.5 * (s["theta_face"] + s["alpha_face"])) for s in slices])
    raise ValueError(f"the method {method!r} does not have a prescribed interslice function; "
                     f"expected one of Bishop, Janbu, Corps, Corps2, LK")


def solve(slices, method, O=None, xL=None, xR=None, ground_theta=0.0, ref=None):
    """Factor of safety of a set of slices by the given method.

    Parameters
    ----------
    slices : list of dict
        From :func:`openlem.analysis.prepare` (they carry ``kh``, ``kv`` and the face angles).
    method : str
        One of :data:`ALL_METHODS` or ``"OMS_orig"``.
    O : (x, y)
        Moment centre (centre of the circle).
    xL, xR : float
        Entry and exit abscissae (needed by GLE).
    ground_theta : float
        Mean ground inclination between entry and exit (needed by Corps).
    ref : float, optional
        Reference factor of safety (usually Bishop's) used to pick the physical root.

    Returns
    -------
    float, or ``(F, lambda)`` for Spencer and GLE.
    """
    if not slices:
        raise ValueError("solve: no slices; the slip surface encloses no sliding mass")
    kh = slices[0].get("kh", 0.0)
    kv = slices[0].get("kv", 0.0)
    n = len(slices)
    if O is None and method in ("OMS", "Bishop", "Spencer", "GLE"):
        raise ValueError(f"method {method!r} needs the moment centre O (the centre of the "
                         f"circle, for a polyline the circle through entry, lowest point and exit)")
    if method == "OMS":
        num = den = 0.0
        xo, yo = O
        for s in slices:
            a, l, W = s["alpha"], s["l"], s["W"]
            Wt = W * (1 + kv)
            Np = (Wt + s["Pv"] - s["u"] * s["b"]) * math.cos(a) - kh * W * math.sin(a)
            num += (s["c"] * l + Np * math.tan(s["phi"])) * math.hypot(s["xm"] - xo, s["ybm"] - yo)
            for (fx, fy), (px, py) in [((0.0, -Wt), (s["cx"], s["cy"])), ((-kh * W, 0.0), (s["cx"], s["cy"])),
                                       ((s["Ph"], -s["Pv"]), (s["xm"], s["ytm"]))]:
                den += (px - xo) * fy - (py - yo) * fx
        if abs(den) == 0.0:
            raise ValueError("OMS: the weight of the slices has no moment about the moment "
                             f"centre ({xo:g}, {yo:g}), so the driving moment is zero and F is "
                             "undefined (check the centre of the circle)")
        return float(num / abs(den))
    if method == "OMS_orig":
        if kh or kv or any(s["Pv"] or s["Ph"] for s in slices):
            raise ValueError("OMS_orig is defined for static loads without ponded water")
        num = den = 0.0
        for s in slices:
            Np = s["W"] * math.cos(s["alpha"]) - s["u"] * s["l"]
            num += s["c"] * s["l"] + Np * math.tan(s["phi"])
            den += s["W"] * math.sin(s["alpha"])
        if abs(den) == 0.0:
            raise ValueError("OMS_orig: the weight of the slices has no component along the base, "
                             "so the driving force is zero and F is undefined")
        return float(num / abs(den))
    if method in ("Bishop", "Janbu", "Corps", "Corps2", "LK"):
        lam, fvals = interslice_function(method, slices, xL, xR, ground_theta)
        adm = lambda F: _admissible(_march(slices, F, lam, fvals, kh, kv))
        if method == "Bishop":
            g = lambda F: _moment_residual(slices, F, _march(slices, F, lam, fvals, kh, kv)[1], kh, kv, O)
        else:
            g = lambda F: _march(slices, F, lam, fvals, kh, kv)[0]
        return _root1d(g, ref=ref, adm=adm)
    if method == "JanbuR":
        return janbu_rigorous(slices, kh, kv, ref=ref)
    if method == "JanbuC":
        # Janbu (1973): F = f0 * F_simplified, f0 = 1 + b (d/L - 1.4 (d/L)^2)
        zeros = np.zeros(n)
        Fs = _root1d(lambda F: _march(slices, F, 0.0, zeros, kh, kv)[0], ref=ref,
                     adm=lambda F: _admissible(_march(slices, F, 0.0, zeros, kh, kv)))
        xs0, ys0 = slices[0]["x1"], slices[0]["yb1"]
        xs1, ys1 = slices[-1]["x2"], slices[-1]["yb2"]
        L = math.hypot(xs1 - xs0, ys1 - ys0)
        d = 0.0                                   # largest distance from the entry-exit chord to the surface
        for s in slices:
            for (x, y) in ((s["x1"], s["yb1"]), (s["x2"], s["yb2"])):
                d = max(d, abs((ys1 - ys0) * x - (xs1 - xs0) * y + xs1 * ys0 - ys1 * xs0) / L)
        has_c = any(s["c"] > 0 for s in slices)
        has_phi = any(s["phi"] > 0 for s in slices)
        # b = 0.69 for c-only soils, 0.31 for phi-only soils, 0.50 for c-phi soils
        b = 0.50 if (has_c and has_phi) else (0.31 if has_phi else 0.69)
        return float(Fs * (1 + b * (d / L - 1.4 * (d / L) ** 2)))
    if method in ("Spencer", "GLE"):
        if method == "Spencer":
            fvals = np.ones(n)
        else:
            xr = np.array([s["x2"] for s in slices])
            fvals = np.sin(math.pi * (xr - xL) / (xR - xL))
            fvals[-1] = 0.0
        return _spencer_gle(slices, fvals, kh, kv, O, ref)
    raise ValueError(f"unknown method {method!r}; choose from {', '.join(ALL_METHODS)} or 'OMS_orig'")
