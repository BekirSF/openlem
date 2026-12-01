"""Generic unit tests of OpenLEM."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import openlem


def simple_slope(c=15.0, phi=25.0, **kw):
    return openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=c, phi=phi, gamma=18.0, **kw)


CIRCLE = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}


def test_methods_agree_on_a_simple_dry_slope():
    r = openlem.analyse(simple_slope(), CIRCLE, 40, ("OMS", "Bishop", "Janbu", "Spencer", "GLE"))
    assert r["Bishop"] == pytest.approx(r["Spencer"], rel=0.03)
    assert r["Bishop"] == pytest.approx(r["GLE"], rel=0.03)
    assert r["Bishop"] == pytest.approx(r["OMS"], rel=0.05)
    assert r["Bishop"] == pytest.approx(r["Janbu"], rel=0.05)


def test_bishop_equals_ordinary_method_when_friction_is_zero():
    r = openlem.analyse(simple_slope(c=40.0, phi=0.0), CIRCLE, 30, ("OMS", "Bishop"))
    assert r["Bishop"] == pytest.approx(r["OMS"], rel=1e-6)


def test_richardson_recovers_a_quadratic_error():
    f_inf = 1.5
    f1, f2 = f_inf + 0.04, f_inf + 0.01     # error falls to a quarter when n doubles
    assert openlem.richardson(f1, f2, 15, 30) == pytest.approx(f_inf)


def test_richardson_on_a_synthetic_sequence():
    f = lambda n: 2.0 + 3.0 / n ** 2
    assert openlem.richardson(f(10), f(30), 10, 30) == pytest.approx(2.0)


def test_exit_angle_cap_formula():
    phi = 20.0
    expected = math.tan(math.radians(45 - phi / 2)) * math.tan(math.radians(phi))
    assert openlem.exit_angle_cap(phi) == pytest.approx(expected)


def test_breakdown_value_of_a_hand_computed_slice():
    # Bishop: F_b = -tan(alpha) tan(phi) for a slice with base angle alpha.
    alpha, phi = math.radians(-12.0), math.radians(22.0)
    prep = SimpleNamespace(slices=[{"alpha": alpha, "phi": phi}], xL=0.0, xR=1.0, ground_theta=0.0)
    fb = openlem.breakdown_values(prep, "Bishop")
    assert fb[0] == pytest.approx(math.tan(math.radians(12.0)) * math.tan(math.radians(22.0)))
    assert openlem.highest_breakdown(prep, "Bishop") == pytest.approx(fb[0])


def test_solver_returns_a_root_with_positive_denominators():
    prep = openlem.prepare(simple_slope(), CIRCLE, 30)
    F = openlem.solve_prepared(prep, "Bishop", ref=openlem.reference_value(prep))
    assert F > openlem.highest_breakdown(prep, "Bishop")
    for s in prep.slices:                     # m_alpha = cos(alpha) + sin(alpha) tan(phi) / F > 0
        assert math.cos(s["alpha"]) + math.sin(s["alpha"]) * math.tan(s["phi"]) / F > 0


def test_newton_from_above_the_breakdown_value_finds_the_valid_solution():
    prep = openlem.prepare(simple_slope(), CIRCLE, 30)
    r = openlem.iterate(prep, "Bishop", "newton", 1.0)
    assert r["outcome"] == "valid"
    assert r["F"] == pytest.approx(r["valid"], rel=2e-3)


def test_safeguarded_newton_on_a_simple_function():
    g = lambda F: F * F - 2.0
    F, it, status = openlem.safeguarded_newton(g, 1.0, 0.5, 6.0)
    assert status == "converged"
    assert F == pytest.approx(math.sqrt(2.0), rel=1e-5)


def test_optimised_circle_is_not_worse_than_a_trial_circle():
    slope = simple_slope()
    f_trial = openlem.analyse(slope, CIRCLE, 20, ("Bishop",))["Bishop"]
    best = openlem.optimise_circle(slope, "Bishop", 20, (12.0, 24.0, 20.0))
    assert best["F"] <= f_trial + 1e-6


def test_factor_of_safety_decreases_with_pore_pressure():
    dry = openlem.analyse(simple_slope(), CIRCLE, 30, ("Bishop",))["Bishop"]
    wet = openlem.analyse(simple_slope(ru=0.3), CIRCLE, 30, ("Bishop",))["Bishop"]
    assert wet < dry


# ---- Fredlund and Krahn (1977), published input data and published results -----
def fredlund_krahn(**kw):
    return openlem.homogeneous_slope([(0, 20), (60, 20), (140, 60), (200, 60)], c=600.0, phi=20.0,
                                     gamma=120.0, bottom=0.0, gamma_w=62.4, **kw)


@pytest.mark.parametrize("method,published", [("Bishop", 2.080), ("Spencer", 2.073), ("GLE", 2.076)])
def test_fredlund_krahn_1977_dry(method, published):
    surface = {"type": "circle", "xc": 80.0, "yc": 90.0, "r": 80.0}
    r = openlem.analyse(fredlund_krahn(), surface, 30, (method,))
    assert r[method] == pytest.approx(published, rel=0.0025)
