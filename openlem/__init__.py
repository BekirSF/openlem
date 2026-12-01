"""OpenLEM: two-dimensional limit-equilibrium slope stability by the methods of slices.

Typical use::

    import openlem
    slope = openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15, phi=25, gamma=18)
    surface = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}
    result = openlem.analyse(slope, surface, n=30, methods=("Bishop", "Spencer"))

A model stored as JSON is read and validated with :func:`openlem.load_model`, and
``python -m openlem`` (or the ``openlem`` command) runs the same analyses from a shell.
"""
from .analysis import Prepared, analyse, circle_through, prepare, reference_value, richardson, slice_sweep, solve_prepared
from .breakdown import (breakdown_values, exit_angle_cap, highest_breakdown, iterate, newton,
                        safeguarded_newton, successive_substitution)
from .data import homogeneous_slope
from .model import (ModelError, check_model, check_surface, circle_surface, load_model,
                    parse_surface, poly_surface, surface_area)
from .search import grid_search_circle, optimise_circle, random_search_polyline
from .slope import GAMMA_W, Slope
from .solvers import ALL_METHODS, solve

__version__ = "1.1.0"

__all__ = [
    "Slope", "GAMMA_W", "ALL_METHODS", "solve", "prepare", "analyse", "solve_prepared", "reference_value",
    "Prepared", "circle_through", "richardson", "slice_sweep", "breakdown_values", "highest_breakdown",
    "exit_angle_cap", "iterate", "newton", "safeguarded_newton", "successive_substitution", "grid_search_circle",
    "optimise_circle", "random_search_polyline", "homogeneous_slope", "ModelError", "check_model",
    "load_model", "check_surface", "circle_surface", "poly_surface", "parse_surface", "surface_area",
]
