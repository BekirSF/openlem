# OpenLEM

OpenLEM is a small Python library for two-dimensional limit-equilibrium slope stability analysis by the methods of slices.

Author: Bekir Salih Fırıncıoğlu (ORCID 0000-0002-8679-9313).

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

## Package layout

- `openlem/slope.py`: geometry, materials, water, slicing
- `openlem/solvers.py`: equilibrium equations and all methods of slices
- `openlem/analysis.py`: analysis of one slip surface, slice sweeps, Richardson extrapolation
- `openlem/breakdown.py`: breakdown values and iteration schemes
- `openlem/search.py`: critical surface searches
- `openlem/data.py`: helper to build a homogeneous slope

## Limitations

OpenLEM is a research code and not a replacement for a checked commercial design program. It has no reinforcement, no anisotropic strength, no tension cracks and no probabilistic analysis. Janbu's generalised procedure may fail to converge on some surfaces, and then returns NaN.

## How to cite

If you use OpenLEM in published work, please cite the software.

Fırıncıoğlu, B.S. (2026). OpenLEM (version 1.0.0) [Software]. https://github.com/BekirSF/openlem

The file `CITATION.cff` can be used by GitHub and reference managers.

## Licence

MIT. See the file `LICENSE`. Copyright (c) 2026 Bekir Salih Fırıncıoğlu.
