"""Breakdown values of the slice equations and classical iteration schemes.

On every slice the determinant of the force equilibrium equations vanishes when the
factor of safety equals the *breakdown value*

    F_b = tan(theta - alpha) tan(phi'),

where alpha is the base inclination, theta the inclination of the force between slices
and phi' the friction angle (Whitman and Bailey 1967; Chowdhury and Zhang 1990).  A
solution is valid only if F is above the highest breakdown value of the surface.
Iterations that start below it can converge to a false root on which the base normal
force of a slice has changed its sign.

This module computes the breakdown values, the limit left by the usual exit-angle rule
and two classical solution schemes (successive substitution and Newton's iteration) so
that their results can be compared with the valid solution.
"""
import math

import numpy as np

from . import solvers as S
from .analysis import reference_value, solve_prepared


def breakdown_values(prep, method="Bishop"):
    """Breakdown value F_b of every slice for a method with a prescribed interslice direction.

    ``method`` is one of "Bishop", "Janbu" (horizontal forces, theta = 0), "Corps",
    "Corps2" or "LK" (inclined forces).  Returns an array (one value per slice).
    """
    lam, fv = S.interslice_function(method, prep.slices, prep.xL, prep.xR, prep.ground_theta)
    return np.array([-math.tan(s["alpha"] - math.atan(lam * fv[i])) * math.tan(s["phi"])
                     for i, s in enumerate(prep.slices)])


def highest_breakdown(prep, method="Bishop"):
    """Highest breakdown value of a prepared slip surface (a valid F must be above it)."""
    return float(breakdown_values(prep, method).max())


def exit_angle_cap(phi_deg, theta_deg=0.0):
    """Highest breakdown value left by the exit-angle limit 45 - phi/2 (Ching and Fredlund 1983).

    ``F_cap = tan(45 deg - phi/2 + theta) tan(phi)``; theta is the inclination of the
    force between slices (0 for horizontal forces).
    """
    phi = math.radians(phi_deg)
    return math.tan(math.pi / 4 - phi / 2 + math.radians(theta_deg)) * math.tan(phi)


def _residual(method, prep, lam, fv):
    kh, kv = prep.slices[0]["kh"], prep.slices[0]["kv"]
    if method == "Bishop":
        return lambda F: S._moment_residual(prep.slices, F, S._march(prep.slices, F, lam, fv, kh, kv)[1], kh, kv, prep.O)
    return lambda F: S._march(prep.slices, F, lam, fv, kh, kv)[0]


def _substitution_step(method, prep, lam, fv):
    """One step of successive substitution: normal forces from the slice equations at F,
    then a new F from the overall moment (Bishop) or force equilibrium."""
    slices = prep.slices
    kh, kv = slices[0]["kh"], slices[0]["kv"]
    xo, yo = prep.O

    def step(F):
        Ns = S._march(slices, F, lam, fv, kh, kv)[1]
        if method == "Bishop":
            num = Mo = 0.0
            for s, N in zip(slices, Ns):
                T = s["c"] * s["l"] + (N - s["u"] * s["l"]) * math.tan(s["phi"])
                am, W = s["alpha_m"], s["W"]
                num += T * ((s["xm"] - xo) * math.sin(am) - (s["ybm"] - yo) * math.cos(am))
                for (fx, fy), (px, py) in [((0.0, -W * (1 + kv)), (s["cx"], s["cy"])),
                                           ((-kh * W, 0.0), (s["cx"], s["cy"])),
                                           ((-N * math.sin(am), N * math.cos(am)), (s["xm"], s["ybm"])),
                                           ((s["Ph"], -s["Pv"]), (s["xm"], s["ytm"]))]:
                    Mo += (px - xo) * fy - (py - yo) * fx
            return -num / Mo
        num = den = 0.0
        for s, N in zip(slices, Ns):
            T = s["c"] * s["l"] + (N - s["u"] * s["l"]) * math.tan(s["phi"])
            num += T * math.cos(s["alpha"])
            den += N * math.sin(s["alpha"]) + kh * s["W"] - s["Ph"]
        return num / den

    return step


def successive_substitution(step, F0, tol=1e-5, maxit=200):
    """Bishop's iteration F <- step(F).  Returns ``(F, iterations, status)``."""
    F = F0
    for k in range(1, maxit + 1):
        try:
            Fn = step(F)
        except Exception:
            return float("nan"), k, "error"
        if not math.isfinite(Fn) or Fn <= 0 or Fn > 1e3:
            return Fn, k, "diverged"
        if abs(Fn - F) < tol:
            return Fn, k, "converged"
        F = Fn
    return F, maxit, "not converged"


def newton(g, F0, tol=1e-6, maxit=60):
    """Newton's iteration on the unbalanced force (or moment) g(F), numerical derivative.

    Returns ``(F, iterations, status)``.
    """
    F = F0
    for k in range(1, maxit + 1):
        try:
            h = 1e-6 * max(F, 0.1)
            g0 = g(F)
            d = (g(F + h) - g(F - h)) / (2 * h)
        except Exception:
            return float("nan"), k, "error"
        if d == 0 or not math.isfinite(g0) or not math.isfinite(d):
            return F, k, "error"
        Fn = F - g0 / d
        if not math.isfinite(Fn) or Fn <= 0 or Fn > 1e3:
            return Fn, k, "diverged"
        if abs(Fn - F) < tol:
            return Fn, k, "converged"
        F = Fn
    return F, maxit, "not converged"


def safeguarded_newton(g, F0, lo, hi, tol=1e-6, maxit=100):
    """Newton's iteration kept inside the bracket [lo, hi].

    If g changes sign between lo and hi, a Newton step that leaves the current bracket, or
    that does not halve the residual, is replaced by bisection.  If g has the same sign at
    both ends, the step is halved until the new value stays in [lo, hi] and the absolute
    residual decreases.  With lo just above the highest breakdown value, the iteration
    cannot reach a false root.  Returns ``(F, iterations, status)``.
    """
    try:
        glo, ghi = g(lo), g(hi)
    except Exception:
        return float("nan"), 0, "error"
    if not (math.isfinite(glo) and math.isfinite(ghi)):
        return float("nan"), 0, "error"
    if glo == 0:
        return lo, 0, "converged"
    if ghi == 0:
        return hi, 0, "converged"
    x = min(max(F0, lo), hi)
    if glo * ghi < 0:
        a, b, ga, gprev = lo, hi, glo, None
        for k in range(1, maxit + 1):
            h = 1e-6 * max(x, 0.1)
            gx = g(x)
            d = (g(x + h) - g(x - h)) / (2 * h)
            if gx == 0:
                return x, k, "converged"
            if (gx > 0) == (ga > 0):
                a, ga = x, gx
            else:
                b = x
            xn = x - gx / d if (d != 0 and math.isfinite(d)) else float("nan")
            if (not math.isfinite(xn)) or xn <= a or xn >= b or (gprev is not None and abs(gx) > 0.5 * abs(gprev)):
                xn = 0.5 * (a + b)
            if abs(xn - x) < tol or (b - a) < tol:
                return xn, k, "converged"
            gprev, x = gx, xn
        return x, maxit, "not converged"
    for k in range(1, maxit + 1):
        h = 1e-6 * max(x, 0.1)
        try:
            gx = g(x)
            d = (g(x + h) - g(x - h)) / (2 * h)
        except Exception:
            return float("nan"), k, "error"
        if gx == 0:
            return x, k, "converged"
        if d == 0 or not math.isfinite(d):
            return x, k, "stalled"
        dx, t = -gx / d, 1.0
        for _ in range(40):
            xn = x + t * dx
            if lo <= xn <= hi and abs(g(xn)) < abs(gx):
                break
            t *= 0.5
        else:
            return x, k, "stalled"
        if abs(xn - x) < tol:
            return xn, k, "converged"
        x = xn
    return x, maxit, "not converged"


def _false_root_or_breakdown(F, g, poles, dmax=1e-5):
    """A converged value F below the highest breakdown value is a false root if g changes sign
    on [F - d, F + d], where d is at most half the distance to the nearest breakdown value on
    each side (so that g is continuous there); otherwise the iteration stopped next to a
    breakdown value."""
    below, above = poles[poles < F], poles[poles > F]
    d = dmax
    if below.size:
        d = min(d, 0.5 * (F - below.max()))
    if above.size:
        d = min(d, 0.5 * (above.min() - F))
    if d <= 0:
        return "pole"
    return "false" if g(F - d) * g(F + d) <= 0 else "pole"


def iterate(prep, method, scheme, F0):
    """Run a classical iteration scheme on prepared slices and classify the outcome.

    Parameters
    ----------
    method : "Bishop", "Janbu", "Corps", "Corps2" or "LK"
    scheme : "substitution", "newton" (undamped) or "safeguarded" (Newton in the bracket
        [highest breakdown value + 0.01, 6] with bisection fallback)
    F0 : float
        Starting factor of safety (customary choices are 1.0 and the ordinary-method value).

    Returns
    -------
    dict with ``F`` (value returned by the scheme), ``iterations``, ``status``,
    ``valid`` (the valid solution of the admissibility-tested solver),
    ``highest_breakdown`` and ``outcome``: "valid" if the scheme found the valid
    solution, "valid(other)" for another admissible root, "false" for a root below the
    highest breakdown value (the function changes sign there, away from any breakdown value),
    "pole" if the iteration stopped next to a breakdown value without a change of sign, or
    the failure status ("diverged", "error", "not converged").
    """
    lam, fv = S.interslice_function(method, prep.slices, prep.xL, prep.xR, prep.ground_theta)
    ref = reference_value(prep)
    try:
        valid = solve_prepared(prep, method, ref=ref)
    except Exception:
        valid = float("nan")
    poles = breakdown_values(prep, method)
    if scheme == "substitution":
        F, it, status = successive_substitution(_substitution_step(method, prep, lam, fv), F0)
    elif scheme == "newton":
        F, it, status = newton(_residual(method, prep, lam, fv), F0)
    elif scheme == "safeguarded":
        F, it, status = safeguarded_newton(_residual(method, prep, lam, fv), F0,
                                           max(float(poles.max()), 0.0) + 0.01, 6.0)
    else:
        raise ValueError(scheme)
    if status != "converged":
        outcome = status
    elif valid == valid and abs(F - valid) < 2e-3 * max(valid, 1e-9):
        outcome = "valid"
    else:
        kh, kv = prep.slices[0]["kh"], prep.slices[0]["kv"]
        try:
            adm = S._march(prep.slices, F, lam, fv, kh, kv)[2] > 0
        except Exception:
            adm = False
        if adm:
            outcome = "valid(other)"
        else:
            outcome = _false_root_or_breakdown(F, _residual(method, prep, lam, fv), poles)
    return dict(F=F, iterations=it, status=status, valid=valid,
                highest_breakdown=float(poles.max()), outcome=outcome)
