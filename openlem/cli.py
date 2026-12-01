"""Command line interface of OpenLEM.

::

    openlem info slope.json
    openlem analyse slope.json --circle 12,24,20 --n 30 --methods Bishop,Spencer
    openlem search slope.json --grid-x 5:25:5 --grid-y 15:35:5 --radii 6 --refine
    openlem extrapolate slope.json --circle 12,24,20 --n1 20 --n2 40
    openlem check slope.json

Every command accepts ``--json`` and then writes one JSON object to stdout with plain
``float`` values (a NaN is written as ``null``), so the output can be piped into
anything.  A model or a surface that does not validate prints its problems and exits 2;
a method that fails to solve exits 1.
"""
import argparse
import json
import math
import sys

from . import model as _model
from .analysis import analyse, richardson, slice_sweep
from .search import grid_search_circle, optimise_circle
from .slope import Slope
from .solvers import ALL_METHODS

METHOD_NOTES = {
    "OMS": "ordinary method of slices (Fellenius)",
    "OMS_orig": "ordinary method, original static form",
    "Bishop": "Bishop's simplified method",
    "Janbu": "Janbu's simplified method",
    "JanbuC": "Janbu's simplified method with the f0 correction",
    "JanbuR": "Janbu's generalised procedure",
    "Corps": "Corps of Engineers, first method",
    "Corps2": "Corps of Engineers, second method",
    "LK": "Lowe and Karafiath",
    "Spencer": "Spencer (force and moment)",
    "GLE": "Morgenstern and Price, half-sine function",
}
DEFAULT_METHODS = ("OMS", "Bishop", "Janbu", "Spencer")


class UsageError(Exception):
    """A problem with the command line arguments (exit status 2)."""


# ---- small helpers ---------------------------------------------------------
def _number(text, what):
    try:
        return float(text)
    except (TypeError, ValueError):
        raise UsageError(f"{what}: expected a number, got {text!r}") from None


def _int(text, what, minimum=1):
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise UsageError(f"{what}: expected an integer, got {text!r}") from None
    if value < minimum:
        raise UsageError(f"{what}: must be >= {minimum}, got {value}")
    return value


def _methods(text):
    """Parse ``--methods``: comma or space separated names, or ``all``."""
    if text is None:
        return list(DEFAULT_METHODS)
    names = [n for n in text.replace(",", " ").split() if n]
    if not names:
        raise UsageError("--methods: expected at least one method name")
    if len(names) == 1 and names[0].lower() == "all":
        return list(ALL_METHODS)
    known = sorted(list(ALL_METHODS) + ["OMS_orig"])
    unknown = [n for n in names if n not in known]
    if unknown:
        raise UsageError(f"--methods: unknown method {', '.join(map(repr, unknown))}; "
                         f"choose from {', '.join(known)} or 'all'")
    return names


def _row(cells, widths):
    """One table row: left-aligned columns with the given widths."""
    return "".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip()


def _fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _clean(value):
    """Replace NaN and inf by None and numpy scalars by Python ones, for JSON output."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _clean(value.item())
    return value


def _summary(rec):
    """One line describing a validated model."""
    xs = [p[0] for p in rec["slope_face"]]
    ys = [p[1] for p in rec["slope_face"]]
    water = ("no water table" if rec["water_table"] is None
             else f"{len(rec['water_table'])}-point water table")
    return (f"{len(rec['materials'])} material{'s' if len(rec['materials']) != 1 else ''}, "
            f"{len(rec['slope_face'])} ground points, x {min(xs):g}..{max(xs):g}, "
            f"height {max(ys) - min(ys):g}, {water}")


def _surface_from_args(args):
    given = [name for name in ("surface", "circle", "poly") if getattr(args, name, None)]
    if not given:
        raise UsageError("give a slip surface: --circle xc,yc,r, --poly 'x,y x,y ...' or --surface")
    if len(given) > 1:
        raise UsageError(f"give only one slip surface, got --{given[0]} and --{given[1]}")
    return _model.parse_surface(getattr(args, given[0]))


def _describe_surface(surface):
    if surface["type"] == "circle":
        return f"circle ({surface['xc']:g}, {surface['yc']:g}) r {surface['r']:g}"
    pts = " ".join(f"({x:g}, {y:g})" for x, y in surface["pts"])
    return f"polyline {len(surface['pts'])} vertices: {pts}"


def _parse_grid(text, what):
    """Parse ``start:stop:count`` (or ``start,stop,count``) into a tuple."""
    parts = text.replace(",", ":").split(":")
    if len(parts) != 3:
        raise UsageError(f"{what}: expected 'start:stop:count', got {text!r}")
    start = _number(parts[0], what)
    stop = _number(parts[1], what)
    count = _int(parts[2], what)
    if stop < start:
        raise UsageError(f"{what}: the stop value {stop:g} is below the start value {start:g}")
    return (start, stop, count)


# ---- commands --------------------------------------------------------------
def cmd_info(args):
    rec = _model.load_model(args.model)
    slope = Slope(rec)
    xs = [p[0] for p in rec["slope_face"]]
    ys = [p[1] for p in rec["slope_face"]]
    mats = [{"name": n, "c": p["c"], "phi": p["phi"], "gamma": p["gamma"]}
            for n, p in sorted(rec["materials"].items())]
    if args.json:
        print(json.dumps(_clean({
            "model": args.model, "materials": mats, "cells": len(rec["cells"]),
            "ground_points": len(rec["slope_face"]), "extent": [min(xs), max(xs)],
            "height": max(ys) - min(ys), "water_table": rec["water_table"],
            "kh": rec["kh"], "kv": rec["kv"], "gamma_w": slope.gamma_w}), indent=2))
        return 0
    print(f"model {args.model}: {_summary(rec)}")
    print(f"  cells {len(rec['cells'])}, kh {rec['kh']:g}, kv {rec['kv']:g}, "
          f"unit weight of water {slope.gamma_w:g}")
    print()
    widths = (14, 11, 11, 14)
    print(_row(("material", "c [kPa]", "phi [deg]", "gamma [kN/m3]"), widths))
    for m in mats:
        print(_row((m["name"], _fmt(m["c"], 3), _fmt(m["phi"], 3), _fmt(m["gamma"], 3)), widths))
    return 0


def cmd_analyse(args):
    rec = _model.load_model(args.model)
    slope = Slope(rec)
    surface = _surface_from_args(args)
    methods = _methods(args.methods)
    n = _int(args.n, "--n")
    extra = () if args.no_breaks else ("material", "polyline")
    result = analyse(slope, surface, n, methods, extra_breaks=extra)
    errors = {m: result[m + "_err"] for m in methods if m + "_err" in result}
    if args.json:
        print(json.dumps(_clean({
            "model": args.model, "surface": surface, "n": n, "nslices": result["nslices"],
            "xL": result["xL"], "xR": result["xR"],
            "methods": {m: result[m] for m in methods},
            "lambda": {m: result[m + "_lambda"] for m in methods if m + "_lambda" in result},
            "errors": errors}), indent=2))
        return 0 if not errors else 1
    print(f"model {args.model}: {_summary(rec)}")
    print(f"surface {_describe_surface(surface)}; entry {_fmt(result['xL'], 3)}, "
          f"exit {_fmt(result['xR'], 3)}")
    print(f"slices {n} requested, {result['nslices']} built")
    print()
    widths = (10, 9, 8)
    print(_row(("method", "F", "lambda"), widths))
    for m in methods:
        lam = result.get(m + "_lambda")
        print(_row((m, _fmt(result[m]), _fmt(lam, 4) if lam is not None else ""), widths))
    for m, message in errors.items():
        print(f"{m}: failed: {message}", file=sys.stderr)
    return 0 if not errors else 1


def cmd_search(args):
    rec = _model.load_model(args.model)
    slope = Slope(rec)
    methods = _methods(args.methods)
    n = _int(args.n, "--n")
    xr = _parse_grid(args.grid_x, "--grid-x")
    yr = _parse_grid(args.grid_y, "--grid-y")
    n_radii = _int(args.radii, "--radii")
    best, count = grid_search_circle(slope, n, xr, yr, n_radii=n_radii, methods=methods)
    out = {"model": args.model, "n": n, "circles": count,
           "grid": {"x": list(xr), "y": list(yr), "radii": n_radii}, "best": {}, "refined": {}}
    for m in methods:
        F, xc, yc, R, xL, xR = best[m]
        out["best"][m] = {"F": F, "xc": xc, "yc": yc, "R": R, "xL": xL, "xR": xR}
    if args.refine:
        for m in methods:
            F, xc, yc, R = best[m][:4]
            out["refined"][m] = optimise_circle(slope, m, n, (xc, yc, R))
    if args.json:
        print(json.dumps(_clean(out), indent=2))
        return 0
    print(f"model {args.model}: {_summary(rec)}")
    print(f"grid {xr[2]} x {yr[2]} centres, {n_radii} radii, {count} circles evaluated")
    print()
    widths = (9,) * 7
    print(_row(("method", "F", "xc", "yc", "R", "xL", "xR"), widths))
    for m in methods:
        b = out["best"][m]
        print(_row((m, _fmt(b["F"]), _fmt(b["xc"], 3), _fmt(b["yc"], 3), _fmt(b["R"], 3),
                    _fmt(b["xL"], 3), _fmt(b["xR"], 3)), widths))
    if args.refine:
        print()
        print("refined by Nelder-Mead:")
        widths = (9, 9, 9, 9, 9, 7)
        print(_row(("method", "F", "xc", "yc", "R", "evals"), widths))
        for m in methods:
            r = out["refined"][m]
            print(_row((m, _fmt(r["F"]), _fmt(r["xc"], 3), _fmt(r["yc"], 3), _fmt(r["R"], 3),
                        r["evals"]), widths))
    return 0


def cmd_extrapolate(args):
    rec = _model.load_model(args.model)
    slope = Slope(rec)
    surface = _surface_from_args(args)
    methods = _methods(args.methods)
    n1 = _int(args.n1, "--n1")
    n2 = _int(args.n2, "--n2")
    f1 = analyse(slope, surface, n1, methods)
    f2 = analyse(slope, surface, n2, methods)
    out = {"model": args.model, "surface": surface, "n1": n1, "n2": n2, "F": {}}
    for m in methods:
        out["F"][m] = {"n1": f1[m], "n2": f2[m], "extrapolated": richardson(f1[m], f2[m], n1, n2)}
    if args.json:
        print(json.dumps(_clean(out), indent=2))
        return 0
    print(f"surface {_describe_surface(surface)}; slices {n1} and {n2}")
    widths = (9, 10, 10, 10)
    print(_row(("method", f"F({n1})", f"F({n2})", "F_inf"), widths))
    for m in methods:
        v = out["F"][m]
        print(_row((m, _fmt(v["n1"]), _fmt(v["n2"]), _fmt(v["extrapolated"])), widths))
    return 0


def cmd_sweep(args):
    rec = _model.load_model(args.model)
    slope = Slope(rec)
    surface = _surface_from_args(args)
    methods = _methods(args.methods)
    ns = [_int(v, "--slices") for v in " ".join(args.slices).replace(",", " ").split()]
    if not ns:
        raise UsageError("--slices: expected at least one number of slices")
    reference_n = _int(args.reference_n, "--reference-n")
    result = slice_sweep(slope, surface, ns=ns, methods=methods, reference_n=reference_n)
    if args.json:
        print(json.dumps(_clean({"model": args.model, "surface": surface, **result}), indent=2))
        return 0
    widths = (6,) + (10,) * (len(methods) + 1)
    print(_row(("n",) + tuple(methods) + (f"err % @ {reference_n}",), widths))
    for i, n in enumerate(result["n"]):
        cells = (n,) + tuple(_fmt(result["F"][m][i]) for m in methods) + \
                (_fmt(result["error_percent"][methods[0]][i], 3),)
        print(_row(cells, widths))
    return 0


def cmd_check(args):
    rec = _model.load_model(args.model)
    if args.json:
        print(json.dumps(_clean({"model": args.model, "ok": True, "summary": _summary(rec)}), indent=2))
        return 0
    print(f"model {args.model}: OK ({_summary(rec)})")
    return 0


def cmd_methods(args):
    names = list(ALL_METHODS) + ["OMS_orig"]
    if args.json:
        print(json.dumps([{"name": m, "description": METHOD_NOTES.get(m, "")} for m in names], indent=2))
        return 0
    width = max(len(m) for m in names) + 2
    for m in names:
        print(f"{m.ljust(width)}{METHOD_NOTES.get(m, '')}")
    return 0


# ---- argument parsing ------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="openlem",
        description="Limit-equilibrium slope stability analysis by the methods of slices.",
        epilog="Run 'openlem methods' for the list of methods and "
               "'openlem check slope.json' to validate a model.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    def add_surface_flags(p):
        p.add_argument("--surface", help="'xc,yc,r' for a circle or 'x,y x,y ...' for a polyline")
        p.add_argument("--circle", metavar="XC,YC,R", help="circular slip surface")
        p.add_argument("--poly", metavar="PTS", help="polyline slip surface, 'x,y x,y ...'")

    p = sub.add_parser("info", help="summarise a slope model")
    p.add_argument("model", help="slope model as a JSON file")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("check", help="validate a slope model and report every problem")
    p.add_argument("model", help="slope model as a JSON file")
    p.add_argument("--json", action="store_true", help="write JSON instead of text")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("analyse", help="factors of safety of one slip surface")
    p.add_argument("model", help="slope model as a JSON file")
    add_surface_flags(p)
    p.add_argument("--n", default="30", help="number of slices (default 30)")
    p.add_argument("--methods", help=f"comma separated or 'all' (default {','.join(DEFAULT_METHODS)})")
    p.add_argument("--no-breaks", action="store_true",
                   help="do not insert extra slice boundaries at material interfaces "
                        "and polyline vertices")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_analyse)

    p = sub.add_parser("search", help="critical circle by a grid search, optionally refined")
    p.add_argument("model", help="slope model as a JSON file")
    p.add_argument("--grid-x", default="5:25:5", metavar="X0:X1:N",
                   help="grid of centres in x (default 5:25:5)")
    p.add_argument("--grid-y", default="15:35:5", metavar="Y0:Y1:N",
                   help="grid of centres in y (default 15:35:5)")
    p.add_argument("--radii", default="6", metavar="N", help="radii per centre (default 6)")
    p.add_argument("--n", default="20", help="number of slices (default 20)")
    p.add_argument("--methods", default="Bishop", help="comma separated or 'all' (default Bishop)")
    p.add_argument("--refine", action="store_true", help="refine the best circle of every method")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("extrapolate", help="Richardson extrapolation from two slice counts")
    p.add_argument("model", help="slope model as a JSON file")
    add_surface_flags(p)
    p.add_argument("--n1", default="20", help="first number of slices (default 20)")
    p.add_argument("--n2", default="40", help="second number of slices (default 40)")
    p.add_argument("--methods", help="comma separated or 'all'")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_extrapolate)

    p = sub.add_parser("sweep", help="factor of safety against the number of slices")
    p.add_argument("model", help="slope model as a JSON file")
    add_surface_flags(p)
    p.add_argument("--slices", nargs="+", default=["5 10 20 40 80"],
                   help="numbers of slices, '10 20 40' or 10 20 40 (default 5 10 20 40 80)")
    p.add_argument("--reference-n", default="400", help="number of slices taken as converged (default 400)")
    p.add_argument("--methods", help="comma separated or 'all'")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("methods", help="list the methods of slices")
    p.add_argument("--json", action="store_true", help="write JSON instead of a table")
    p.set_defaults(func=cmd_methods)
    return parser


def _version():
    from . import __version__

    return __version__


def main(argv=None):
    """Entry point of the ``openlem`` command.  Returns the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except (_model.ModelError, UsageError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"openlem {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
