"""Validation of slope records and slip surfaces, and reading models from JSON."""
import json
import math
import os

import pytest

import openlem
from openlem.model import ModelError, check_model, check_surface

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "..", "examples", "example_model.json")


def straight_model():
    """A minimal valid record: flat ground on a 10 m deep block of one material."""
    return {
        "exterior": [[0, -10], [40, -10], [40, 0], [0, 0]],
        "vertices": {"1": [0, -10], "2": [40, -10], "3": [40, 0], "4": [0, 0]},
        "cells": [{"v": [1, 2, 3, 4], "mat": "soil"}],
        "materials": {"soil": {"c": 10.0, "phi": 25.0, "gamma": 18.0}},
        "slope_face": [[0, 0], [40, 0]],
        "water_table": None,
        "kh": 0.0,
        "kv": 0.0,
    }


# ---- check_model -----------------------------------------------------------
def test_example_model_validates_and_fills_the_defaults():
    rec = check_model(json.load(open(EXAMPLE)))
    assert sorted(rec["materials"]) == ["clay", "sand"]
    assert rec["kh"] == 0.0 and rec["kv"] == 0.0
    assert rec["gamma_w"] == pytest.approx(9.81)
    # every coordinate is a plain float, so the record survives json.dumps
    assert all(isinstance(v, float) for p in rec["exterior"] for v in p)
    assert json.dumps(rec)


def test_check_model_normalises_integers_and_string_vertex_keys():
    rec = straight_model()
    rec["vertices"] = {1: [0, -10], 2: [40, -10], 3: [40, 0], 4: [0, 0]}
    rec["exterior"] = [[0, -10], [40, -10], [40, 0], [0, 0]]
    out = check_model(rec)
    assert out["vertices"]["1"] == [0.0, -10.0]
    assert out["cells"][0]["v"] == [1, 2, 3, 4]
    assert openlem.Slope(out) is not None


@pytest.mark.parametrize("drop", ["exterior", "materials", "vertices", "cells", "slope_face"])
def test_a_missing_key_is_named(drop):
    rec = straight_model()
    rec.pop(drop)
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert any(drop in p for p in info.value.problems)


def test_every_problem_is_reported_at_once():
    rec = straight_model()
    rec["materials"]["soil"]["phi"] = 120.0
    rec["materials"]["soil"]["gamma"] = 0.0
    rec["materials"]["soil"]["c"] = -5.0
    rec["slope_face"] = [[0, 0], [50, 0]]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    problems = " ".join(info.value.problems)
    assert len(info.value.problems) >= 3
    assert "phi" in problems and "gamma" in problems and "c" in problems
    assert "slope_face" in problems


def test_unknown_material_of_a_cell_lists_the_known_names():
    rec = straight_model()
    rec["cells"][0]["mat"] = "grvel"
    with pytest.raises(ModelError) as info:
        check_model(rec)
    message = str(info.value)
    assert "'grvel'" in message and "soil" in message


def test_cell_referring_to_a_missing_vertex_is_rejected():
    rec = straight_model()
    rec["cells"][0]["v"] = [1, 2, 9]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert "vertex 9" in str(info.value)


def test_exterior_without_area_is_rejected():
    rec = straight_model()
    rec["exterior"] = [[0, 0], [10, 0], [20, 0]]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert "area" in str(info.value)


def test_ground_outside_the_model_is_rejected():
    rec = straight_model()
    rec["slope_face"] = [[0, 0], [60, 0]]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert "outside the model" in str(info.value)


def test_a_non_numeric_coordinate_says_where_it_is():
    rec = straight_model()
    rec["slope_face"] = [[0, 0], ["ten", 0]]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert "slope_face[1][0]" in str(info.value)


def test_single_point_water_table_is_rejected():
    rec = straight_model()
    rec["water_table"] = [[0, -2]]
    with pytest.raises(ModelError) as info:
        check_model(rec)
    assert "water_table" in str(info.value)


@pytest.mark.parametrize("bad", [[1, 2, 3], "exterior", 7])
def test_model_that_is_not_an_object(bad):
    with pytest.raises(ModelError) as info:
        check_model(bad)
    assert "object" in str(info.value)


# ---- load_model ------------------------------------------------------------
def test_load_model_reads_the_example(tmp_path):
    rec = openlem.load_model(EXAMPLE)
    assert len(rec["materials"]) == 2
    assert openlem.Slope(rec).gamma_w == pytest.approx(9.81)


def test_load_model_missing_file_names_the_file(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(ModelError) as info:
        openlem.load_model(str(missing))
    assert "nope.json" in str(info.value) and "cannot read" in str(info.value)


def test_load_model_reports_the_json_position(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{\n  "exterior": [[0, 0], [1, 0],\n}\n')
    with pytest.raises(ModelError) as info:
        openlem.load_model(str(path))
    message = str(info.value)
    assert "not valid JSON" in message and "line 3" in message


def test_load_model_rejects_a_json_array(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]")
    with pytest.raises(ModelError) as info:
        openlem.load_model(str(path))
    assert "object at the top level" in str(info.value)


def test_load_model_keeps_the_file_name_on_validation_problems(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"exterior": [[0, 0], [1, 0]]}))
    with pytest.raises(ModelError) as info:
        openlem.load_model(str(path))
    assert str(path) in str(info.value)
    assert len(info.value.problems) >= 2


# ---- slip surfaces ---------------------------------------------------------
def test_circle_surface_normalises_its_numbers_to_floats():
    s = openlem.circle_surface(12, 24, 20)
    assert s == {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}
    assert all(type(v) is float for v in (s["xc"], s["yc"], s["r"]))


def test_circle_surface_refuses_text_instead_of_numbers():
    with pytest.raises(ModelError) as info:
        openlem.circle_surface("12", 24.0, "20")
    assert "surface.xc" in str(info.value)


@pytest.mark.parametrize("r", [0, -1, -20.5])
def test_circle_surface_refuses_a_bad_radius(r):
    with pytest.raises(ModelError) as info:
        openlem.circle_surface(12.0, 24.0, r)
    assert "radius" in str(info.value)


def test_circle_surface_refuses_a_non_finite_radius():
    with pytest.raises(ModelError) as info:
        openlem.circle_surface(12.0, 24.0, float("nan"))
    assert "surface.r" in str(info.value)


def test_poly_surface_needs_increasing_x():
    with pytest.raises(ModelError) as info:
        openlem.poly_surface([(24, 9), (14, -2), (4, 0)])
    assert "increase from left to right" in str(info.value)


def test_parse_surface_reads_both_forms():
    assert openlem.parse_surface("12,24,20")["type"] == "circle"
    poly = openlem.parse_surface("4,0; 14,-2;24,9")
    assert poly["type"] == "poly" and poly["pts"] == [[4.0, 0.0], [14.0, -2.0], [24.0, 9.0]]


@pytest.mark.parametrize("text", ["12,24", "a,b,c", "1,2,3,4", ""])
def test_parse_surface_refuses_other_text(text):
    with pytest.raises(ModelError):
        openlem.parse_surface(text)


def test_check_surface_names_the_type():
    with pytest.raises(ModelError) as info:
        check_surface({"type": "ellipse"})
    assert "surface.type" in str(info.value)


def test_surface_area_of_a_triangle():
    slope = openlem.homogeneous_slope([(0, 10), (40, 10)], c=10.0, phi=25.0, gamma=18.0)
    area = openlem.surface_area(slope, {"type": "poly", "pts": [[0, 10], [20, 0], [40, 10]]})
    assert area == pytest.approx(200.0, rel=1e-6)


# ---- the checks the classes apply themselves -------------------------------
def test_slope_refuses_a_ground_that_does_not_increase():
    rec = straight_model()
    rec["slope_face"] = [[40, 0], [0, 0]]
    with pytest.raises(ValueError) as info:
        openlem.Slope(rec)
    assert "increase from left to right" in str(info.value)


def test_homogeneous_slope_needs_two_ground_points():
    with pytest.raises(ValueError) as info:
        openlem.homogeneous_slope([(0, 0)], c=1.0, phi=20.0, gamma=18.0)
    assert "two ground points" in str(info.value)


def test_a_model_without_cells_is_refused():
    rec = straight_model()
    rec["cells"] = []
    with pytest.raises(ValueError) as info:
        openlem.Slope(rec)
    assert "cells" in str(info.value)


@pytest.mark.parametrize("table", [[[(0, -2)]], [[(10, -2), (5, -1)]]])
def test_a_bad_water_table_is_refused(table):
    with pytest.raises(ValueError) as info:
        openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0,
                                  gamma=18.0, water_table=table[0])
    assert "water_table" in str(info.value)


def test_water_table_can_be_removed_with_none():
    slope = openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0,
                                      gamma=18.0, water_table=[[0, -1], [40, 1]])
    assert slope.ywater(20.0) == pytest.approx(0.0)
    slope.set_water_table(None)
    assert slope.ywater(20.0) is None


def test_gamma_w_is_kept_from_the_record():
    slope = openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=1.0, phi=20.0,
                                      gamma=18.0, gamma_w=62.4)
    assert slope.gamma_w == pytest.approx(62.4)
    F = openlem.analyse(slope, {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}, 20, ("Bishop",))["Bishop"]
    assert math.isfinite(F)
