"""Small helper for building slope records."""
from .slope import Slope


def homogeneous_slope(points, c, phi, gamma, bottom=None, **kwargs):
    """Build a :class:`~openlem.slope.Slope` of one homogeneous soil from the ground surface.

    Parameters
    ----------
    points : list of (x, y)
        Ground surface as a polyline from left to right (toe side on the left).
    c, phi, gamma : float
        Cohesion, friction angle (degrees) and unit weight of the soil.
    bottom : float, optional
        Elevation of the model bottom.  Default: lowest ground point minus the slope height.
    **kwargs
        Passed to :class:`~openlem.slope.Slope` (``kh``, ``kv``, ``water_table``, ``ru``, ...).
        ``gamma_w`` is stored in the record.
    """
    pts = [tuple(map(float, p)) for p in points]
    ys = [p[1] for p in pts]
    if bottom is None:
        bottom = min(ys) - (max(ys) - min(ys))
    x0, x1 = pts[0][0], pts[-1][0]
    exterior = [(x1, bottom), (x0, bottom)] + pts
    rec = {
        "materials": {"soil": {"c": c, "phi": phi, "gamma": gamma}},
        "vertices": {str(i + 1): list(p) for i, p in enumerate(exterior)},
        "cells": [{"v": list(range(1, len(exterior) + 1)), "mat": "soil"}],
        "exterior": [list(p) for p in exterior],
        "slope_face": [list(p) for p in pts],
        "water_table": None,
        "kh": 0.0,
        "kv": 0.0,
    }
    if "gamma_w" in kwargs:
        rec["gamma_w"] = kwargs.pop("gamma_w")
    return Slope(rec, **kwargs)
