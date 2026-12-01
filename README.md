# OpenLEM

OpenLEM is a small Python library for two-dimensional limit-equilibrium slope stability analysis by the methods of slices.

Author: Bekir Salih Firincioglu (ORCID 0000-0002-8679-9313).

## What it does

- Computes the factor of safety of a given circular or non-circular (polyline) slip surface.
- Handles layered soils, a water table, ponded water on the slope, a pore-pressure ratio, and pseudo-static loads (horizontal and vertical).
- Solves the equilibrium equations with a bracketing reference solver, successive substitution, Newton's iteration and a safeguarded Newton iteration.
- Computes the breakdown values of the slice equations and the exit-angle limit.
- Searches for critical slip surfaces: grid search and Nelder-Mead for circles, random vertex search (Monte Carlo) for polylines.
- Provides a Richardson extrapolation helper for results obtained with two numbers of slices, and a slice-number sweep.

## Methods implemented

| Name in the code | Method |
|---|---|
| `OMS` | Ordinary method of slices (Fellenius), with the normal force of Turnbull and Hvorslev (1967) |
| `OMS_orig` | Ordinary method in its original form (static loads only) |
| `Bishop` | Bishop's simplified method |
| `Janbu` | Janbu's simplified method |
| `JanbuC` | Janbu's simplified method with the correction factor f0 |
| `JanbuR` | Janbu's generalised procedure of slices |
| `Corps` | Corps of Engineers, first method (average ground slope) |
| `Corps2` | Corps of Engineers, second method (ground slope at each slice) |
| `LK` | Lowe and Karafiath |
| `Spencer` | Spencer |
| `GLE` | Morgenstern and Price (half-sine function) |

The slope always moves towards the left (toe on the left, minus x). Units are free but must be consistent (for example kPa, degrees, kN/m3 and metres).

## Install

You need Python 3.9 or newer.

```
git clone <repository-url>
cd openlem
pip install .
```

The dependencies are numpy, scipy and shapely, and they are installed automatically. To run the tests, use `pip install ".[test]"` and then `pytest`.

Installing the package also installs the `openlem` command; `python -m openlem` runs the same command from a checkout without installing anything.

## Quick start

```python
import openlem

# Invented example: flat ground, a 1:1 slope, a flat crest (metres, kPa, kN/m3, degrees).
slope = openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0, gamma=18.0)
surface = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}

result = openlem.analyse(slope, surface, n=30, methods=("OMS", "Bishop", "Spencer"))
print(result["Bishop"], result["Spencer"])

# Critical circle: coarse grid search, then Nelder-Mead.
best, count = openlem.grid_search_circle(slope, n=20, xrange=(5, 25, 5), yrange=(15, 35, 5), n_radii=6)
F, xc, yc, R, xL, xR = best["Bishop"]
print(openlem.optimise_circle(slope, "Bishop", 20, (xc, yc, R)))
```

The complete script is `examples/quick_start.py`. For layered soils, build the slope from a dictionary with the keys described in `openlem/slope.py` (outer polygon, materials, material zones, ground surface, water table, `kh`, `kv`). A surface is either `{"type": "circle", "xc": ..., "yc": ..., "r": ...}` or `{"type": "poly", "pts": [(x, y), ...]}`.

## Command line

`examples/example_model.json` is a two-layer slope with a water table, and every command below runs on it:

```
openlem info examples/example_model.json
openlem check examples/example_model.json
openlem analyse examples/example_model.json --circle 12,24,20 --n 30
openlem analyse examples/example_model.json --poly "4,0 14,-4 24,9" --methods Bishop,Spencer
openlem search examples/example_model.json --grid-x 5:25:5 --grid-y 15:35:5 --radii 6 --refine
openlem extrapolate examples/example_model.json --circle 12,24,20 --n1 20 --n2 40
openlem sweep examples/example_model.json --circle 12,24,20 --slices "10 20 40" --reference-n 80
openlem methods
```

The output is a table, or one JSON object with `--json` (a factor of safety that a method could not find is written as `null`). The exit status is 0 on success, 2 for a model, surface or option that does not validate, and 1 when a method failed to solve. `openlem info` prints the materials and the extent of the model, and `openlem check` reports every problem it finds in a model:

```
$ openlem check broken.json
broken.json: invalid slope model (2 problems):
  - materials['soil'].phi: must be <= 90.0, got 120.0
  - slope_face[2]: x=30 is followed by x=20 (x must increase from left to right)
```

## Slope models as JSON

A model file is the slope record itself: `exterior` (outer polygon), `materials`, `vertices` and `cells` (the material zones), `slope_face` (the ground surface, from left to right), and optionally `water_table`, `kh`, `kv` and `gamma_w`. `examples/example_model.json` is a complete example, and `openlem/slope.py` documents each key.

Read a model in Python with `openlem.load_model`, which validates it and converts every coordinate to `float`:

```python
import openlem

slope = openlem.load_model("examples/example_model.json")
result = openlem.analyse(slope, {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}, 30,
                         methods=("Bishop", "Spencer", "GLE"))
print(result["Bishop"], result["Spencer"])
```

`openlem.check_model(record)` does the same for a dictionary you built yourself, and raises `openlem.ModelError` listing every problem at once. The checks are what the analysis needs anyway: a polygon with area, materials with `c >= 0`, `0 <= phi <= 90` and `gamma > 0`, cells whose vertex numbers and material names exist, a ground surface whose x increases from left to right and stays inside the model, and a water table with at least two points. A slip surface is checked the same way with `openlem.check_surface` (a circle needs `r > 0`, a polyline at least two points with increasing x), and the analysis refuses a surface that runs above the ground, where the sliding mass would be empty.

## Package layout

- `openlem/slope.py`: geometry, materials, water, slicing
- `openlem/solvers.py`: equilibrium equations and all methods of slices
- `openlem/analysis.py`: analysis of one slip surface, slice sweeps, Richardson extrapolation
- `openlem/breakdown.py`: breakdown values and iteration schemes
- `openlem/search.py`: critical surface searches
- `openlem/model.py`: validation of models and slip surfaces, JSON input
- `openlem/cli.py`: the `openlem` command
- `openlem/data.py`: helper to build a homogeneous slope

## Limitations

OpenLEM is a research code and not a replacement for a checked commercial design program. It has no reinforcement, no anisotropic strength, no tension cracks and no probabilistic analysis. Janbu's generalised procedure may fail to converge on some surfaces, and then returns NaN.

## How to cite

If you use OpenLEM in published work, please cite the software.

Firincioglu, B.S. (2026). OpenLEM (version 1.0.0) [Software]. Zenodo. [Zenodo DOI]

The file `CITATION.cff` can be used by GitHub and reference managers.

## Licence

MIT. See the file `LICENSE`. Copyright (c) 2026 Bekir Salih Firincioglu.
