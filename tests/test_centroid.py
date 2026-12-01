"""Exact slice areas and centroids on a homogeneous slope."""
import pytest
from shapely.geometry import Polygon

import openlem
from openlem.slope import area_centroid


def simple_slope():
    return openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0, gamma=18.0)


CIRCLE = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}


def test_triangle_centroid_is_one_third_of_the_width_from_the_high_side():
    # top rises from 0 to 3 over a width of 3, base level: a right triangle with its high side at x = 3
    A, cx, cy = area_centroid([0.0, 3.0], [0.0, 3.0], [0.0, 0.0])
    assert A == pytest.approx(4.5)
    assert cx == pytest.approx(2.0)
    assert cy == pytest.approx(1.0)


def test_trapezoid_centroid_matches_the_analytic_value():
    # heights 1 and 3 over a width of 2, level base
    A, cx, cy = area_centroid([0.0, 2.0], [1.0, 3.0], [0.0, 0.0])
    assert A == pytest.approx(4.0)
    assert cx == pytest.approx(2.0 * (1.0 + 2.0 * 3.0) / (3.0 * (1.0 + 3.0)))
    assert cy == pytest.approx((1.0 + 1.0 * 3.0 + 9.0) / (3.0 * (1.0 + 3.0)))


def test_triangular_end_slice_of_a_slope():
    # base from (8, -2) to (10, 0) below a level ground: centroid at one third of the width from x = 8
    W, (cx, cy) = simple_slope().slice_weight(8.0, 10.0, -2.0, 0.0)
    assert W == pytest.approx(18.0 * 2.0)
    assert cx == pytest.approx(8.0 + 2.0 / 3.0)
    assert cy == pytest.approx(-2.0 / 3.0)


@pytest.mark.parametrize("n", [3, 5, 10])
def test_end_slice_centroids_lie_strictly_inside_and_match_the_polygon(n):
    slope = simple_slope()
    prep = openlem.prepare(slope, CIRCLE, n)
    for s in prep.slices:
        assert s["x1"] < s["cx"] < s["x2"]
        xs = [s["x1"]] + [x for x in slope.top_x if s["x1"] < x < s["x2"]] + [s["x2"]]
        poly = Polygon([(x, float(slope.ytop(x))) for x in xs] + [(s["x2"], s["yb2"]), (s["x1"], s["yb1"])])
        assert s["W"] == pytest.approx(18.0 * poly.area, rel=1e-9)
        assert s["cx"] == pytest.approx(poly.centroid.x, rel=1e-9, abs=1e-9)
        assert s["cy"] == pytest.approx(poly.centroid.y, rel=1e-9, abs=1e-9)
