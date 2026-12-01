"""Validation of slope models and slip surfaces, and reading models from JSON.

A slope *record* is a plain dictionary (see :mod:`openlem.slope`).  :func:`check_model`
turns one into a normalised copy with plain ``float`` coordinates or raises
:class:`ModelError` listing **every** problem it found, so a typo does not surface later
as a shapely or numpy traceback.  :func:`load_model` reads the record from a JSON file.

:func:`check_surface` does the same for a slip surface, and :func:`circle_surface` /
:func:`poly_surface` / :func:`parse_surface` build one from numbers or from the compact
text form used by the command line (``"12,24,20"``, ``"4,0 14,-2 24,9"``).
"""
import json
import math
import numbers

import numpy as np
from shapely.geometry import Polygon

__all__ = ["ModelError", "check_model", "load_model", "check_surface", "circle_surface",
           "poly_surface", "parse_surface"]

SURFACE_TYPES = ("circle", "poly")


class ModelError(ValueError):
    """Raised when a slope model or a slip surface is not usable.

    ``problems`` holds one message per defect, ``source`` the file the model came from
    (when it was read from one).
    """

    def __init__(self, problems, source=None, what="slope model"):
        problems = [problems] if isinstance(problems, str) else list(problems)
        self.problems = problems
        self.source = source
        self.what = what
        head = f"{source}: " if source else ""
        count = len(problems)
        plural = "s" if count != 1 else ""
        body = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"{head}invalid {what} ({count} problem{plural}):\n{body}")


# ---- primitives ------------------------------------------------------------
def _number(value, path, problems, minimum=None, maximum=None):
    """Return ``value`` as a finite float, or record a problem and return None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        problems.append(f"{path}: expected a number, got {value!r}")
        return None
    v = float(value)
    if not math.isfinite(v):
        problems.append(f"{path}: must be finite, got {v!r}")
        return None
    if minimum is not None and v < minimum:
        problems.append(f"{path}: must be >= {minimum}, got {v!r}")
        return None
    if maximum is not None and v > maximum:
        problems.append(f"{path}: must be <= {maximum}, got {v!r}")
        return None
    return v


def _point(value, path, problems):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        problems.append(f"{path}: expected a pair [x, y], got {value!r}")
        return None
    x = _number(value[0], f"{path}[0]", problems)
    y = _number(value[1], f"{path}[1]", problems)
    if x is None or y is None:
        return None
    return [x, y]


def _polyline(value, path, problems, minimum, increasing=True):
    """Validate a list of points; return them as ``[[x, y], ...]`` or None."""
    if not isinstance(value, (list, tuple)):
        problems.append(f"{path}: expected a list of points, got {value!r}")
        return None
    pts = []
    for i, p in enumerate(value):
        q = _point(p, f"{path}[{i}]", problems)
        if q is None:
            return None
        pts.append(q)
    if len(pts) < minimum:
        problems.append(f"{path}: needs at least {minimum} points, got {len(pts)}")
        return None
    if increasing:
        for i in range(len(pts) - 1):
            if pts[i + 1][0] <= pts[i][0]:
                problems.append(f"{path}[{i + 1}]: x must increase from left to right "
                                f"(x={pts[i][0]:g} then x={pts[i + 1][0]:g})")
                return None
    return pts


# ---- slope model -----------------------------------------------------------
def check_model(record):
    """Validate a slope record and return a normalised copy.

    Every coordinate and material property is converted to ``float``, the defaults
    ``kh = kv = 0`` and ``water_table = None`` are filled in, and unknown keys are
    dropped.  All defects are collected into one :class:`ModelError`, so a model with
    three typos reports three problems rather than one per run.
    """
    if not isinstance(record, dict):
        raise ModelError("the model must be a JSON object (dictionary), "
                         f"got {type(record).__name__}")
    problems = []
    out = {}

    exterior = _polyline(record.get("exterior"), "exterior", problems, 3, increasing=False)
    if exterior is not None:
        poly = Polygon(exterior)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0:
            problems.append("exterior: the outer polygon has no area "
                            f"(got {len(exterior)} points, x {min(p[0] for p in exterior):g}"
                            f"..{max(p[0] for p in exterior):g})")
            exterior = None
    out["exterior"] = exterior

    materials = record.get("materials")
    mats = {}
    if not isinstance(materials, dict) or not materials:
        problems.append("materials: expected a non-empty object "
                        "'name -> {c, phi, gamma}'")
    else:
        for name, props in materials.items():
            path = f"materials[{name!r}]"
            if not isinstance(props, dict):
                problems.append(f"{path}: expected an object with c, phi and gamma")
                continue
            c = _number(props.get("c"), f"{path}.c", problems, minimum=0.0)
            phi = _number(props.get("phi"), f"{path}.phi", problems, minimum=0.0, maximum=90.0)
            gamma = _number(props.get("gamma"), f"{path}.gamma", problems)
            if gamma is not None and gamma <= 0.0:
                problems.append(f"{path}.gamma: the unit weight must be > 0, got {gamma!r}")
                gamma = None
            if None not in (c, phi, gamma):
                mats[str(name)] = {"c": c, "phi": phi, "gamma": gamma}
    out["materials"] = mats

    vertices = record.get("vertices")
    verts = {}
    if not isinstance(vertices, dict) or len(vertices) < 3:
        problems.append("vertices: expected an object with at least three numbered points")
    else:
        for key, value in vertices.items():
            try:
                number = int(key)
            except (TypeError, ValueError):
                problems.append(f"vertices[{key!r}]: the key must be an integer vertex number")
                continue
            p = _point(value, f"vertices[{key!r}]", problems)
            if p is not None:
                verts[str(number)] = p
    out["vertices"] = verts

    cells = record.get("cells")
    out_cells = []
    if not isinstance(cells, (list, tuple)) or not cells:
        problems.append("cells: expected a non-empty list of {v, mat} objects")
    elif verts:
        for i, cell in enumerate(cells):
            path = f"cells[{i}]"
            if not isinstance(cell, dict):
                problems.append(f"{path}: expected an object with 'v' and 'mat'")
                continue
            ids = cell.get("v")
            if not isinstance(ids, (list, tuple)) or len(ids) < 3:
                problems.append(f"{path}.v: expected at least three vertex numbers, got {ids!r}")
                continue
            ok = True
            for vid in ids:
                if isinstance(vid, bool) or not isinstance(vid, numbers.Integral):
                    problems.append(f"{path}.v: vertex numbers must be integers, got {vid!r}")
                    ok = False
                    break
                if str(int(vid)) not in verts:
                    problems.append(f"{path}.v: vertex {vid} is not in 'vertices'")
                    ok = False
                    break
            mat = cell.get("mat")
            if mats and mat not in mats:
                problems.append(f"{path}.mat: material {mat!r} is not in 'materials' "
                                f"(known: {', '.join(sorted(mats))})")
                ok = False
            if ok and len(set(ids)) < 3:
                problems.append(f"{path}.v: needs at least three distinct vertex numbers")
                ok = False
            if ok:
                poly = Polygon([verts[str(int(v))] for v in ids])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty or poly.area <= 0:
                    problems.append(f"{path}: the material zone has no area")
                    ok = False
            if ok:
                out_cells.append({"v": [int(v) for v in ids], "mat": str(mat)})
    out["cells"] = out_cells

    face = _polyline(record.get("slope_face"), "slope_face", problems, 2, increasing=True)
    if face is not None and exterior is not None:
        xmin = min(p[0] for p in exterior)
        xmax = max(p[0] for p in exterior)
        span = max(xmax - xmin, 1.0)
        tol = 1e-9 * span
        for i, (x, _) in enumerate(face):
            if x < xmin - tol or x > xmax + tol:
                problems.append(f"slope_face[{i}]: x={x:g} is outside the model "
                                f"(exterior spans {xmin:g}..{xmax:g})")
                face = None
                break
    out["slope_face"] = face

    water = record.get("water_table")
    if water is None:
        out["water_table"] = None
    else:
        out["water_table"] = _polyline(water, "water_table", problems, 2, increasing=False)

    out["kh"] = _number(record.get("kh", 0.0), "kh", problems)
    out["kv"] = _number(record.get("kv", 0.0), "kv", problems)
    gamma_w = record.get("gamma_w")
    if gamma_w is None:
        out.pop("gamma_w", None)
    else:
        gw = _number(gamma_w, "gamma_w", problems, minimum=0.0)
        if gw is not None and gw <= 0.0:
            problems.append(f"gamma_w: must be > 0, got {gw!r}")
        else:
            out["gamma_w"] = gw

    if problems:
        raise ModelError(problems)
    return out


def load_model(path):
    """Read a slope model from a JSON file and validate it.

    A missing file, invalid JSON (the message names the offending line) or a model that
    is not an object all raise :class:`ModelError` with the file name in the message.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        raise ModelError(f"cannot read the file ({exc.strerror or exc})", source=str(path)) from None
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelError(f"not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}",
                         source=str(path)) from None
    if not isinstance(record, dict):
        raise ModelError(f"expected a JSON object at the top level, got {type(record).__name__}",
                         source=str(path))
    try:
        return check_model(record)
    except ModelError as exc:
        raise ModelError(exc.problems, source=str(path)) from None


# ---- slip surfaces ---------------------------------------------------------
def circle_surface(xc, yc, r):
    """Slip surface of a circle, ``{"type": "circle", "xc": .., "yc": .., "r": ..}``."""
    return check_surface({"type": "circle", "xc": xc, "yc": yc, "r": r})


def poly_surface(points):
    """Polyline slip surface from its vertices, the first and last on the ground."""
    return check_surface({"type": "poly", "pts": [list(map(float, p)) for p in points]})


def parse_surface(text):
    """Build a slip surface from the compact text form used on the command line.

    A circle is ``"xc,yc,r"`` (for example ``"12,24,20"``); a polyline is its vertices
    separated by spaces or semicolons (``"4,0 14,-2 24,9"``).  A vertex list is detected
    by its three or more comma-separated numbers in the first group.
    """
    if not isinstance(text, str):
        raise ModelError(f"surface: expected text, got {text!r}", what="slip surface")
    groups = [g for g in text.replace(";", " ").split() if g]
    try:
        numbers_ = [[float(v) for v in g.split(",")] for g in groups]
    except ValueError:
        raise ModelError(f"surface {text!r}: every value must be a number, "
                         "use 'xc,yc,r' for a circle or 'x,y x,y ...' for a polyline",
                         what="slip surface") from None
    if len(numbers_) == 1 and len(numbers_[0]) == 3:
        return circle_surface(*numbers_[0])
    if len(numbers_) >= 2 and all(len(n) == 2 for n in numbers_):
        return poly_surface(numbers_)
    raise ModelError(f"surface {text!r}: use 'xc,yc,r' for a circle or 'x,y x,y ...' "
                     "for a polyline", what="slip surface")


def check_surface(surface):
    """Validate a slip surface dictionary and return a normalised copy.

    Circles need a finite centre and a strictly positive radius; polylines need at least
    two points with increasing x (the first and the last must lie on the ground).
    """
    if not isinstance(surface, dict):
        raise ModelError(f"surface: expected an object with a 'type' key, "
                         f"got {type(surface).__name__}", what="slip surface")
    problems = []
    kind = surface.get("type")
    if kind not in SURFACE_TYPES:
        problems.append(f"surface.type: must be one of {', '.join(SURFACE_TYPES)}, got {kind!r}")
        raise ModelError(problems, what="slip surface")
    if kind == "circle":
        xc = _number(surface.get("xc"), "surface.xc", problems)
        yc = _number(surface.get("yc"), "surface.yc", problems)
        r = _number(surface.get("r"), "surface.r", problems)
        if r is not None and r <= 0.0:
            problems.append(f"surface.r: the radius must be > 0, got {r!r}")
        if problems:
            raise ModelError(problems, what="slip surface")
        return {"type": "circle", "xc": xc, "yc": yc, "r": r}
    pts = _polyline(surface.get("pts"), "surface.pts", problems, 2, increasing=True)
    if problems:
        raise ModelError(problems, what="slip surface")
    return {"type": "poly", "pts": pts}


def surface_area(slope, surface):
    """Area of the sliding mass above ``surface``, between its entry and exit points (m2)."""
    from .analysis import prepare

    prep = prepare(slope, surface, 200, extra_breaks=())
    xs = np.linspace(prep.xL, prep.xR, 4001)
    yb = np.array([prep.base(x) for x in xs])
    h = slope.ytop(xs) - yb
    return float(np.sum(0.5 * (h[1:] + h[:-1]) * np.diff(xs)))
