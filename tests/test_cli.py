"""The command line interface: tables, JSON, exit codes and the installed script."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import openlem
from openlem import cli

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "..", "examples", "example_model.json")
CIRCLE = ["--circle", "12,24,20"]


def run(capsys, *args):
    code = cli.main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_no_command_prints_the_help(capsys):
    code, out, err = run(capsys)
    assert code == 0
    assert "usage: openlem" in out and "analyse" in out


def test_version_exits_through_argparse(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0
    assert openlem.__version__ in capsys.readouterr().out


def test_methods_lists_every_method(capsys):
    code, out, _ = run(capsys, "methods")
    assert code == 0
    for method in openlem.ALL_METHODS:
        assert method in out
    assert "OMS_orig" in out


def test_methods_as_json(capsys):
    code, out, _ = run(capsys, "methods", "--json")
    assert code == 0
    rows = json.loads(out)
    assert {r["name"] for r in rows} == set(openlem.ALL_METHODS) | {"OMS_orig"}
    assert all(r["description"] for r in rows)


def test_info_summarises_the_example(capsys):
    code, out, _ = run(capsys, "info", EXAMPLE)
    assert code == 0
    assert "2 materials" in out and "clay" in out and "sand" in out


def test_info_as_json(capsys):
    code, out, _ = run(capsys, "info", EXAMPLE, "--json")
    assert code == 0
    data = json.loads(out)
    assert data["height"] == pytest.approx(10.0)
    assert data["extent"] == [0.0, 40.0]
    assert [m["name"] for m in data["materials"]] == ["clay", "sand"]
    assert data["gamma_w"] == pytest.approx(9.81)


def test_check_accepts_the_example(capsys):
    code, out, err = run(capsys, "check", EXAMPLE)
    assert code == 0
    assert "OK" in out


def test_check_reports_every_problem_and_exits_2(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"exterior": [[0, 0], [1, 0]], "materials": {}}))
    code, out, err = run(capsys, "check", str(path))
    assert code == 2
    assert "invalid slope model" in err
    assert "exterior" in err and "materials" in err


def test_analyse_prints_a_table(capsys):
    code, out, err = run(capsys, "analyse", EXAMPLE, *CIRCLE, "--n", "12",
                        "--methods", "Bishop,Spencer")
    assert code == 0, err
    assert "Bishop" in out and "Spencer" in out
    assert "surface circle (12, 24) r 20" in out


def test_analyse_as_json_carries_numbers(capsys):
    code, out, err = run(capsys, "analyse", EXAMPLE, *CIRCLE, "--n", "12",
                        "--methods", "Bishop,Spencer", "--json")
    assert code == 0, err
    data = json.loads(out)
    assert data["n"] == 12
    assert data["nslices"] >= 12
    assert data["surface"] == {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}
    assert set(data["methods"]) == {"Bishop", "Spencer"}
    assert all(isinstance(v, float) for v in data["methods"].values())
    assert 0.5 < data["methods"]["Bishop"] < 5.0
    assert data["errors"] == {}
    assert isinstance(data["xL"], float) and isinstance(data["xR"], float)


def test_analyse_of_a_polyline(capsys):
    code, out, err = run(capsys, "analyse", EXAMPLE, "--poly", "4,0 14,-4 24,9", "--n", "10",
                        "--methods", "Bishop", "--json")
    assert code == 0, err
    data = json.loads(out)
    assert data["surface"]["type"] == "poly"
    assert data["methods"]["Bishop"] > 0


def test_analyse_needs_exactly_one_surface(capsys):
    code, _, err = run(capsys, "analyse", EXAMPLE)
    assert code == 2
    assert "give a slip surface" in err
    code, _, err = run(capsys, "analyse", EXAMPLE, *CIRCLE, "--poly", "4,0 14,-4 24,9")
    assert code == 2
    assert "only one" in err


@pytest.mark.parametrize("args,message", [
    (["--n", "0"], "must be >= 1"),
    (["--n", "abc"], "expected an integer"),
    (["--methods", "Bishops"], "unknown method"),
])
def test_analyse_refuses_bad_arguments(capsys, args, message):
    code, _, err = run(capsys, "analyse", EXAMPLE, *CIRCLE, *args)
    assert code == 2
    assert message in err


def test_a_surface_above_the_ground_exits_1(capsys):
    code, _, err = run(capsys, "analyse", EXAMPLE, "--poly", "4,2 14,-2 24,9")
    assert code == 1
    assert "above the ground" in err


def test_analyse_reports_a_failing_method_and_exits_1(tmp_path, capsys):
    # OMS_orig is defined for static loads only, so a pseudo-static model makes it fail
    record = json.load(open(EXAMPLE))
    record["kh"] = 0.15
    path = tmp_path / "pseudostatic.json"
    path.write_text(json.dumps(record))
    code, out, err = run(capsys, "analyse", str(path), *CIRCLE, "--n", "10",
                        "--methods", "Bishop,OMS_orig", "--json")
    data = json.loads(out)
    assert code == 1
    assert "static loads" in data["errors"]["OMS_orig"]
    assert data["methods"]["OMS_orig"] is None
    assert data["methods"]["Bishop"] > 0
    code, out, err = run(capsys, "analyse", str(path), *CIRCLE, "--n", "10",
                        "--methods", "Bishop,OMS_orig")
    assert code == 1
    assert "OMS_orig: failed" in err


def test_search_returns_a_best_circle(capsys):
    code, out, err = run(capsys, "search", EXAMPLE, "--grid-x", "5:25:3", "--grid-y", "15:35:3",
                        "--radii", "3", "--n", "10", "--json")
    assert code == 0, err
    data = json.loads(out)
    assert data["circles"] > 0
    best = data["best"]["Bishop"]
    assert best["F"] > 0 and best["R"] > 0
    assert best["xL"] < best["xR"]


def test_search_with_refinement(capsys):
    code, out, err = run(capsys, "search", EXAMPLE, "--grid-x", "8:20:2", "--grid-y", "16:28:2",
                        "--radii", "2", "--n", "10", "--refine", "--json")
    assert code == 0, err
    data = json.loads(out)
    refined = data["refined"]["Bishop"]
    assert refined["F"] <= data["best"]["Bishop"]["F"] + 1e-6
    assert refined["evals"] > 0


def test_search_with_an_empty_grid_exits_1(capsys):
    code, _, err = run(capsys, "search", EXAMPLE, "--grid-x", "0:0:1", "--grid-y", "0:0:1")
    assert code == 1
    assert "no admissible circle" in err


def test_extrapolate_needs_a_larger_second_count(capsys):
    code, out, err = run(capsys, "extrapolate", EXAMPLE, *CIRCLE, "--n1", "20", "--n2", "40", "--json")
    assert code == 0, err
    data = json.loads(out)
    assert data["F"]["Bishop"]["extrapolated"] == pytest.approx(data["F"]["Bishop"]["n2"], abs=0.05)
    code, _, err = run(capsys, "extrapolate", EXAMPLE, *CIRCLE, "--n1", "40", "--n2", "20")
    assert code == 1
    assert "larger than the first" in err


def test_sweep_shows_zero_error_at_the_reference(capsys):
    code, out, err = run(capsys, "sweep", EXAMPLE, *CIRCLE, "--methods", "Bishop",
                        "--slices", "10 20", "--reference-n", "20", "--json")
    assert code == 0, err
    data = json.loads(out)
    assert data["n"] == [10, 20]
    assert data["error_percent"]["Bishop"][1] == pytest.approx(0.0)
    assert data["reference_n"] == 20


def test_sweep_accepts_the_counts_as_separate_arguments(capsys):
    code, out, err = run(capsys, "sweep", EXAMPLE, *CIRCLE, "--methods", "Bishop",
                        "--slices", "10", "20", "--reference-n", "20", "--json")
    assert code == 0, err
    assert json.loads(out)["n"] == [10, 20]


def test_sweep_refuses_a_non_numeric_count(capsys):
    code, _, err = run(capsys, "sweep", EXAMPLE, *CIRCLE, "--slices", "ten")
    assert code == 2
    assert "--slices" in err


def test_an_unknown_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["frobnicate"])
    assert info.value.code == 2


# ---- the entry points themselves -------------------------------------------
def _python():
    return sys.executable


def test_python_dash_m_openlem_runs():
    env = dict(os.environ, PYTHONPATH=os.path.abspath(os.path.join(HERE, "..")))
    res = subprocess.run([_python(), "-m", "openlem", "--version"], capture_output=True, text=True,
                         env=env, timeout=120)
    assert res.returncode == 0
    assert openlem.__version__ in res.stdout


def test_the_installed_console_script_runs():
    candidates = [shutil.which("openlem"), os.path.join(os.path.dirname(sys.executable), "openlem")]
    script = next((c for c in candidates if c and os.path.exists(c)), None)
    assert script is not None, "the openlem console script is not installed"
    res = subprocess.run([script, "--version"], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0
    assert openlem.__version__ in res.stdout
