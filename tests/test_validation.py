"""Argument validation and the degenerate inputs that used to fail silently.

Every test here pins a behaviour that was wrong before: an `n` of zero returned NaN with
"list index out of range", a Richardson extrapolation with equal slice counts divided by
zero, a grid search that found nothing returned one-element tuples, an optimisation with a
zero radius produced a numpy warning and then an unrelated shapely error, and a polyline
search with the entry right of the exit hung forever.
"""
import math
import time

import pytest

import openlem


def simple_slope(**kw):
    return openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0,
                                     gamma=18.0, **kw)


CIRCLE = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}


# ---- number of slices ------------------------------------------------------
@pytest.mark.parametrize("n", [0, -3, -20])
def test_the_number_of_slices_must_be_positive(n):
    with pytest.raises(ValueError) as info:
        openlem.analyse(simple_slope(), CIRCLE, n, ("Bishop",))
    assert "number of slices" in str(info.value)


@pytest.mark.parametrize("n", [2.5, "30", None])
def test_the_number_of_slices_must_be_an_integer(n):
    with pytest.raises(ValueError) as info:
        openlem.analyse(simple_slope(), CIRCLE, n, ("Bishop",))
    assert "number of slices" in str(info.value)


def test_a_boolean_number_of_slices_is_refused():
    with pytest.raises(ValueError) as info:
        openlem.prepare(simple_slope(), CIRCLE, True)
    assert "number of slices" in str(info.value)


def test_one_slice_is_enough_for_oms():
    result = openlem.analyse(simple_slope(), CIRCLE, 1, ("OMS",))
    assert math.isfinite(result["OMS"])


def test_a_numpy_integer_is_accepted():
    np = pytest.importorskip("numpy")
    result = openlem.analyse(simple_slope(), CIRCLE, np.int64(20), ("Bishop",))
    assert math.isfinite(result["Bishop"])


def test_empty_methods_are_refused():
    with pytest.raises(ValueError) as info:
        openlem.analyse(simple_slope(), CIRCLE, 20, ())
    assert "methods" in str(info.value)


# ---- Richardson extrapolation ---------------------------------------------
def test_richardson_still_recovers_a_quadratic_error():
    assert openlem.richardson(1.54, 1.51, 10, 20) == pytest.approx(1.50)


@pytest.mark.parametrize("n1,n2", [(10, 10), (40, 20), (20, 10)])
def test_richardson_refuses_a_second_count_that_is_not_larger(n1, n2):
    with pytest.raises(ValueError) as info:
        openlem.richardson(1.5, 1.4, n1, n2)
    assert "larger than the first" in str(info.value)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "1.5"])
def test_richardson_refuses_a_missing_factor_of_safety(bad):
    with pytest.raises(ValueError):
        openlem.richardson(bad, 1.4, 10, 20)


@pytest.mark.parametrize("n1,n2", [(0, 20), (10, 0), (-5, 20)])
def test_richardson_refuses_a_zero_slice_count(n1, n2):
    with pytest.raises(ValueError):
        openlem.richardson(1.5, 1.4, n1, n2)


# ---- circles ---------------------------------------------------------------
@pytest.mark.parametrize("r", [0.0, -20.0, float("nan"), float("inf")])
def test_a_circle_needs_a_positive_finite_radius(r):
    with pytest.raises(ValueError) as info:
        simple_slope().circle_entry_exit(12.0, 24.0, r)
    assert "radius" in str(info.value)


def test_a_circle_that_misses_the_ground_says_so():
    with pytest.raises(ValueError) as info:
        openlem.analyse(simple_slope(), {"type": "circle", "xc": 12.0, "yc": 60.0, "r": 5.0}, 10, ("Bishop",))
    message = str(info.value)
    assert "does not cut the ground surface" in message
    assert "(12, 60) r 5" in message


def test_a_negative_radius_is_no_longer_accepted_silently():
    with pytest.raises(ValueError):
        openlem.analyse(simple_slope(), {"type": "circle", "xc": 12.0, "yc": 24.0, "r": -20.0},
                        10, ("Bishop",))


def test_entry_and_exit_are_plain_floats():
    result = openlem.analyse(simple_slope(), CIRCLE, 10, ("Bishop",))
    assert type(result["xL"]) is float
    assert type(result["xR"]) is float


def test_a_polyline_surface_with_a_vertex_in_the_air_is_refused():
    surface = {"type": "poly", "pts": [(4.0, 2.0), (14.0, -2.0), (24.0, 9.0)]}
    with pytest.raises(ValueError) as info:
        openlem.analyse(simple_slope(), surface, 20, ("Bishop",))
    message = str(info.value)
    assert "above the ground" in message and "sliding mass is empty" in message


def test_a_polyline_surface_that_stays_below_the_ground_solves():
    surface = {"type": "poly", "pts": [(4.0, 0.0), (14.0, -2.0), (24.0, 9.0)]}
    result = openlem.analyse(simple_slope(), surface, 20, ("Bishop", "Spencer"))
    assert 0.5 < result["Bishop"] < 3.0
    assert math.isfinite(result["Spencer"])


# ---- grid search -----------------------------------------------------------
def test_a_grid_without_an_admissible_circle_raises_instead_of_returning_a_stub():
    with pytest.raises(ValueError) as info:
        openlem.grid_search_circle(simple_slope(), 10, (0, 0, 1), (0, 0, 1))
    assert "no admissible circle" in str(info.value)


@pytest.mark.parametrize("grid", [(5, 25), (5, 25, 0), (25, 5, 3), "5:25:3"])
def test_a_bad_grid_specification_names_the_argument(grid):
    with pytest.raises(ValueError) as info:
        openlem.grid_search_circle(simple_slope(), 10, grid, (15, 35, 2), n_radii=2)
    assert "xrange" in str(info.value)


def test_the_best_circle_is_a_six_tuple_for_every_method():
    best, count = openlem.grid_search_circle(simple_slope(), 12, (5, 25, 3), (15, 35, 3), n_radii=3)
    assert count > 0
    for F, xc, yc, R, xL, xR in best.values():
        assert math.isfinite(F) and R > 0 and xL < xR
        assert all(type(v) is float for v in (F, xc, yc, R, xL, xR))


# ---- Nelder-Mead -----------------------------------------------------------
def test_optimise_circle_refuses_a_zero_radius():
    with pytest.raises(ValueError) as info:
        openlem.optimise_circle(simple_slope(), "Bishop", 10, (12.0, 24.0, 0.0))
    assert "radius > 0" in str(info.value)


@pytest.mark.parametrize("start", [(12.0, 24.0), (12.0, 24.0, 20.0, 1.0), "start"])
def test_optimise_circle_refuses_a_malformed_start(start):
    with pytest.raises(ValueError) as info:
        openlem.optimise_circle(simple_slope(), "Bishop", 10, start)
    assert "start" in str(info.value)


def test_optimise_circle_returns_a_finite_result():
    best = openlem.optimise_circle(simple_slope(), "Bishop", 12, (12.0, 24.0, 20.0))
    assert math.isfinite(best["F"]) and best["F"] > 0
    assert best["R"] > 0 and best["area"] > 0 and best["evals"] > 0


# ---- polyline random search -----------------------------------------------
def test_a_reversed_entry_and_exit_raises_instead_of_hanging():
    started = time.monotonic()
    with pytest.raises(ValueError) as info:
        openlem.random_search_polyline(simple_slope(), 10, 24.0, 6.0, 5, (0, 40), iterations=5, restarts=1)
    assert time.monotonic() - started < 5.0
    assert "entry < exit_" in str(info.value)


@pytest.mark.parametrize("kwargs,message", [
    ({"n_vertices": 2}, "n_vertices"),
    ({"iterations": 0}, "iterations"),
    ({"restarts": 0}, "restarts"),
    ({"xlimits": (10, 20)}, "xlimits"),
    ({"max_angle": 95.0}, "max_angle"),
    ({"min_segment": 0.0}, "min_segment"),
])
def test_random_polyline_search_validates_its_arguments(kwargs, message):
    args = dict(n=10, entry=4.0, exit_=26.0, n_vertices=5, xlimits=(0, 40), iterations=5, restarts=1)
    args.update(kwargs)
    with pytest.raises(ValueError) as info:
        openlem.random_search_polyline(simple_slope(), **args)
    assert message in str(info.value)


# ---- solvers ---------------------------------------------------------------
def test_solve_without_slices_says_so():
    with pytest.raises(ValueError) as info:
        openlem.solve([], "Bishop", O=(0.0, 0.0))
    assert "no slices" in str(info.value)


def test_solve_without_a_moment_centre_names_the_method():
    prep = openlem.prepare(simple_slope(), CIRCLE, 10)
    with pytest.raises(ValueError) as info:
        openlem.solve(prep.slices, "Bishop")
    assert "Bishop" in str(info.value) and "moment centre" in str(info.value)


def test_solve_of_an_unknown_method_lists_the_known_ones():
    prep = openlem.prepare(simple_slope(), CIRCLE, 10)
    with pytest.raises(ValueError) as info:
        openlem.solve(prep.slices, "Bishup", O=(12.0, 24.0))
    message = str(info.value)
    assert "Bishup" in message and "Bishop" in message and "Spencer" in message


def test_interslice_function_names_the_expected_methods():
    from openlem.solvers import interslice_function

    prep = openlem.prepare(simple_slope(), CIRCLE, 10)
    with pytest.raises(ValueError) as info:
        interslice_function("OMS", prep.slices, prep.xL, prep.xR, 0.0)
    message = str(info.value)
    assert "OMS" in message and "Corps2" in message and "LK" in message


def test_oms_runs_without_an_interslice_function():
    prep = openlem.prepare(simple_slope(), CIRCLE, 10)
    assert math.isfinite(openlem.solve(prep.slices, "OMS", O=(12.0, 24.0)))


# ---- slice sweeps ----------------------------------------------------------
def test_a_sweep_at_the_reference_count_has_zero_error():
    result = openlem.slice_sweep(simple_slope(), CIRCLE, ns=(10, 20), methods=("Bishop",), reference_n=20)
    assert result["reference_n"] == 20
    assert result["error_percent"]["Bishop"][1] == pytest.approx(0.0)


def test_a_sweep_survives_a_method_that_failed_at_the_reference():
    result = openlem.slice_sweep(simple_slope(), CIRCLE, ns=(10,), methods=("OMS_orig",), reference_n=20)
    assert math.isfinite(result["converged"]["OMS_orig"])


@pytest.mark.parametrize("kwargs", [{"ns": ()}, {"ns": (0,)}, {"reference_n": 0}, {"methods": ()}])
def test_a_sweep_validates_its_arguments(kwargs):
    args = dict(ns=(10,), methods=("Bishop",), reference_n=20)
    args.update(kwargs)
    with pytest.raises(ValueError):
        openlem.slice_sweep(simple_slope(), CIRCLE, **args)


def test_the_sweep_converges_monotonically_in_the_square():
    result = openlem.slice_sweep(simple_slope(), CIRCLE, ns=(10, 20, 40), methods=("Bishop",),
                                 reference_n=160)
    errors = [abs(e) for e in result["error_percent"]["Bishop"]]
    assert errors[0] > errors[1] > errors[2]
