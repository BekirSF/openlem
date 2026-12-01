"""Slope geometry, materials, water and slicing.

A slope is described by a *record* (a plain dictionary, see :func:`openlem.data.load_slope`):

``exterior``
    outer polygon of the model, list of ``[x, y]``;
``materials``
    dictionary ``name -> {"c": kPa, "phi": degrees, "gamma": kN/m3}``;
``vertices`` and ``cells``
    the material zones, given as polygons (``cells[i]["v"]`` is a list of vertex
    numbers and ``cells[i]["mat"]`` a material name);
``slope_face``
    ground surface as a polyline from left to right;
``water_table``
    polyline or ``None``; where it lies above the ground it is treated as
    ponded water;
``kh``, ``kv``
    pseudo-static coefficients (horizontal towards -x, vertical downwards);
``gamma_w`` (optional)
    unit weight of water, default 9.81 kN/m3.

All slopes are analysed with the sliding mass moving towards -x (toe on the left).
"""
import math

import numpy as np
from scipy.optimize import brentq
from shapely.geometry import LineString, Point, Polygon

from ._checks import positive_int

GAMMA_W = 9.81


def area_centroid(xs, yt, yb):
    """Exact area and centroid ``(A, cx, cy)`` of the region between two piecewise linear lines
    ``yt(x) >= yb(x)`` given at the common points ``xs`` (both lines linear between successive points)."""
    xs = np.asarray(xs, float)
    yt = np.asarray(yt, float)
    yb = np.asarray(yb, float)
    h = yt - yb
    dx = np.diff(xs)
    h1, h2 = h[:-1], h[1:]
    a, b = xs[:-1], xs[1:]
    area = float(np.sum(0.5 * (h1 + h2) * dx))
    if area <= 0:
        return area, float("nan"), float("nan")
    cx = float(np.sum(dx / 6.0 * (h1 * (2 * a + b) + h2 * (a + 2 * b)))) / area
    cy = float(np.sum(dx / 6.0 * ((yt[:-1] ** 2 + yt[:-1] * yt[1:] + yt[1:] ** 2)
                                  - (yb[:-1] ** 2 + yb[:-1] * yb[1:] + yb[1:] ** 2)))) / area
    return area, cx, cy


class Slope:
    """A 2D slope with layered materials, a water table and pseudo-static loads.

    Parameters
    ----------
    rec : dict
        Slope record (see the module docstring).
    kh, kv : float, optional
        Override the pseudo-static coefficients stored in the record.
    water_table : "record", None or list of (x, y), optional
        ``"record"`` (default) uses the water table of the record, ``None`` removes
        it (dry slope) and a polyline replaces it.
    ru : float, optional
        Pore-pressure ratio.  When given, the pore pressure at the base of every
        slice is ``ru * W / b`` (slice weight over slice width) and the water table
        is ignored.
    gamma_w : float, optional
        Unit weight of water.  Defaults to the value in the record, or 9.81.
    base_material : {"above", "below", "weaker"}
        Material whose strength is used for a slice base that lies on a material
        interface.
    """

    def __init__(self, rec, kh=None, kv=None, water_table="record", ru=None, gamma_w=None,
                 base_material="above"):
        self.rec = rec
        face = rec["slope_face"]
        if len(face) < 2:
            raise ValueError(f"slope_face: needs at least two ground points, got {len(face)}")
        for i in range(len(face) - 1):
            if float(face[i + 1][0]) <= float(face[i][0]):
                raise ValueError(f"slope_face: x must increase from left to right, but "
                                 f"x={face[i][0]} is followed by x={face[i + 1][0]} "
                                 f"(ground points {i} and {i + 1})")
        self.ext = Polygon(rec["exterior"])
        if not self.ext.is_valid:
            self.ext = self.ext.buffer(0)
        self.mats = rec["materials"]
        verts = {int(k): tuple(v) for k, v in rec["vertices"].items()}
        if not rec["cells"]:
            raise ValueError("the model has no material cells, so no soil carries weight")
        self.cells = [(Polygon([verts[i] for i in c["v"]]), c["mat"]) for c in rec["cells"]]
        self.face = LineString(rec["slope_face"])
        self.top_x = np.array([p[0] for p in rec["slope_face"]], dtype=float)
        self.top_y = np.array([p[1] for p in rec["slope_face"]], dtype=float)
        self.kh = rec["kh"] if kh is None else kh
        self.kv = rec["kv"] if kv is None else kv
        self.ru = ru
        self.gamma_w = gamma_w if gamma_w is not None else rec.get("gamma_w", GAMMA_W)
        self.base_material = base_material
        # tolerance for "the slip surface lies above the ground": floating point noise only
        self._above_tol = 1e-9 * max(1.0, float(self.top_x[-1] - self.top_x[0]))
        self.set_water_table(rec.get("water_table") if water_table == "record" else water_table)
        gs = {self.mats[m]["gamma"] for _, m in self.cells}
        self._homogeneous = next(iter(gs)) if len(gs) == 1 else None

    # ---- water ------------------------------------------------------------
    def set_water_table(self, polyline):
        """Set the water table (list of (x, y)) or remove it with ``None``."""
        if polyline is None:
            self.wt = None
            return
        pts = [(float(p[0]), float(p[1])) for p in polyline]
        if len(pts) < 2:
            raise ValueError(f"water_table: needs at least two points, got {len(pts)}")
        for i in range(len(pts) - 1):
            if pts[i + 1][0] < pts[i][0]:
                raise ValueError(f"water_table: x must not decrease, but x={pts[i][0]:g} is "
                                 f"followed by x={pts[i + 1][0]:g}")
        self.wt = pts
        top = {}
        for x, y in self.wt:           # a vertical segment keeps its highest point
            top[x] = max(top.get(x, -1e9), y)
        xs = sorted(top)
        self.wt_x = np.array(xs, dtype=float)
        self.wt_y = np.array([top[x] for x in xs], dtype=float)

    def ytop(self, x):
        """Ground surface elevation at x."""
        return np.interp(x, self.top_x, self.top_y)

    def ywater(self, x):
        """Water table elevation at x (None when there is no water table)."""
        if not self.wt:
            return None
        return float(np.interp(x, self.wt_x, self.wt_y))

    # ---- materials and weight ---------------------------------------------
    def material_at(self, x, y):
        """Material dictionary at a point (nearest cell if the point is outside all cells)."""
        p = Point(x, y)
        for poly, m in self.cells:
            if poly.contains(p) or poly.touches(p):
                return self.mats[m]
        return self.mats[min(self.cells, key=lambda cm: cm[0].distance(p))[1]]

    def slice_weight(self, x1, x2, yb1, yb2):
        """Weight and centroid ``(W, (cx, cy))`` of a slice with straight base (x1, yb1)-(x2, yb2)."""
        mid = (0.5 * (x1 + x2), 0.5 * (yb1 + yb2))
        if self._homogeneous is not None:
            # exact integration with the ground vertices inserted: the top and the base are linear
            # between successive points, so the area and both first moments are integrated exactly
            xs = np.concatenate(([x1], self.top_x[(self.top_x > x1) & (self.top_x < x2)], [x2]))
            yt = self.ytop(xs)
            yb = yb1 + (yb2 - yb1) * (xs - x1) / (x2 - x1)
            area, cx, cy = area_centroid(xs, yt, yb)
            if area <= 0:
                return 0.0, mid
            return self._homogeneous * area, (float(cx), float(cy))
        xs = np.linspace(x1, x2, 9)
        poly = Polygon([(x, self.ytop(x)) for x in xs] + [(x2, yb2), (x1, yb1)])
        if not poly.is_valid:
            poly = poly.buffer(0)
        W = mx = my = 0.0
        for cell, m in self.cells:
            inter = poly.intersection(cell)
            if inter.is_empty or inter.area <= 0:
                continue
            g = self.mats[m]["gamma"]
            W += g * inter.area
            c = inter.centroid
            mx += g * inter.area * c.x
            my += g * inter.area * c.y
        if W == 0:
            return 0.0, mid
        return W, (mx / W, my / W)

    # ---- slip surfaces ----------------------------------------------------
    def circle_entry_exit(self, xc, yc, r):
        """Intersections ``(xL, xR)`` of a circle with the ground surface."""
        for value, name in ((xc, "the centre x"), (yc, "the centre y"), (r, "the radius")):
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"circle: {name} must be a finite number, got {value!r}")
        if float(r) <= 0.0:
            raise ValueError(f"circle: the radius must be > 0, got {r!r}")
        xc, yc, r = float(xc), float(yc), float(r)
        pts = []
        for i in range(len(self.top_x) - 1):
            x1, y1, x2, y2 = self.top_x[i], self.top_y[i], self.top_x[i + 1], self.top_y[i + 1]
            dx, dy = x2 - x1, y2 - y1
            fx, fy = x1 - xc, y1 - yc
            a = dx * dx + dy * dy
            b = 2 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - r * r
            disc = b * b - 4 * a * c
            if disc < 0 or a == 0:
                continue
            for sign in (-1, 1):
                t = (-b + sign * math.sqrt(disc)) / (2 * a)
                if -1e-9 <= t <= 1 + 1e-9:
                    pts.append(x1 + t * dx)
        pts = sorted(set(round(float(p), 9) for p in pts))
        if len(pts) < 2:
            raise ValueError(f"circle ({xc:g}, {yc:g}) r {r:g} does not cut the ground surface "
                             f"twice, so it is not a slip surface (it has to start and end on "
                             f"the ground, x {self.top_x[0]:g}..{self.top_x[-1]:g})")
        return pts[0], pts[-1]

    @staticmethod
    def base_circle(xc, yc, r):
        """Function y(x) of the lower arc of a circle."""
        return lambda x: yc - math.sqrt(max(r * r - (x - xc) ** 2, 0.0))

    @staticmethod
    def base_polyline(pts):
        """Function y(x) of a polyline slip surface."""
        px = np.array([p[0] for p in pts])
        py = np.array([p[1] for p in pts])
        return lambda x: float(np.interp(x, px, py))

    # ---- slicing ----------------------------------------------------------
    def base_breaks(self, base_fn, xL, xR, kinds=("material",), poly_pts=None):
        """x-positions where extra slice boundaries are inserted.

        ``kinds`` may contain "material" (crossings of the slip surface with material
        interfaces), "polyline" (vertices of a polyline slip surface), "topo" (ground
        vertices) and "water" (crossings with the water table).
        """
        xs = []
        if "material" in kinds:
            edge_mats = {}
            for poly, m in self.cells:
                cs = list(poly.exterior.coords)
                for i in range(len(cs) - 1):
                    a, b = cs[i], cs[i + 1]
                    if a[0] > b[0]:
                        a, b = b, a
                    key = (tuple(round(v, 9) for v in a), tuple(round(v, 9) for v in b))
                    edge_mats.setdefault(key, set()).add(m)
            edges = [e for e, ms in edge_mats.items() if len(ms) >= 2]   # interfaces only
            for (x1, y1), (x2, y2) in edges:
                lo, hi = max(x1, xL), min(x2, xR)
                if hi - lo <= 1e-9 or abs(x2 - x1) < 1e-12:
                    continue
                f = lambda x, x1=x1, y1=y1, x2=x2, y2=y2: base_fn(x) - (y1 + (y2 - y1) * (x - x1) / (x2 - x1))
                grid = np.linspace(lo, hi, 400)
                vals = np.array([f(x) for x in grid])
                if np.all(np.abs(vals) < 1e-9):
                    xs += [lo, hi]                  # the base runs along this interface
                    continue
                for i in range(len(grid) - 1):
                    if abs(vals[i]) < 1e-9 and abs(vals[i + 1]) >= 1e-9:
                        xs.append(grid[i])
                    elif abs(vals[i]) >= 1e-9 and abs(vals[i + 1]) < 1e-9:
                        xs.append(grid[i + 1])
                    elif vals[i] * vals[i + 1] < 0:
                        xs.append(brentq(f, grid[i], grid[i + 1], xtol=1e-10))
        if "polyline" in kinds and poly_pts:
            xs += [p[0] for p in poly_pts if xL < p[0] < xR]
        if "topo" in kinds:
            xs += [x for x in self.top_x if xL < x < xR]
        if "water" in kinds and self.wt:
            f = lambda x: base_fn(x) - self.ywater(x)
            grid = np.linspace(xL, xR, 400)
            vals = np.array([f(x) for x in grid])
            for i in range(len(grid) - 1):
                if vals[i] * vals[i + 1] < 0:
                    xs.append(brentq(f, grid[i], grid[i + 1], xtol=1e-10))
        return [x for x in xs if xL + 1e-9 < x < xR - 1e-9]

    def build_slices(self, base_fn, xL, xR, n, extra_breaks=("material",), poly_pts=None):
        """Cut the mass above ``base_fn`` between xL and xR into ``n`` slices of equal width.

        Extra boundaries are added where ``extra_breaks`` asks for them (see
        :meth:`base_breaks`), so the final number of slices can be larger than ``n``.
        Returns a list of dictionaries, one per slice, from the toe (left) to the crest.

        Raises ``ValueError`` when the number of slices is not a positive integer or when
        the slip surface runs above the ground, where the sliding mass would be empty.
        """
        n = positive_int(n, "number of slices")
        if xR <= xL:
            raise ValueError(f"the slip surface has no width: entry x={xL:g}, exit x={xR:g}")
        xs = list(np.linspace(xL, xR, n + 1))
        if extra_breaks:
            xs += self.base_breaks(base_fn, xL, xR, extra_breaks, poly_pts)
        xs = np.array(sorted(set(np.round(xs, 10))))
        slices = []
        for i in range(len(xs) - 1):
            x1, x2 = xs[i], xs[i + 1]
            yb1, yb2 = base_fn(x1), base_fn(x2)
            b = x2 - x1
            alpha = math.atan2(yb2 - yb1, b)          # base angle, positive when rising to the right
            l = b / math.cos(alpha)
            xm = 0.5 * (x1 + x2)
            ybm = base_fn(xm)                          # point on the true surface
            ytm = float(self.ytop(xm))
            if ybm > ytm + self._above_tol:
                raise ValueError(
                    f"the slip surface lies above the ground at x={xm:.6g} "
                    f"(surface y={ybm:.6g}, ground y={ytm:.6g}); the sliding mass is empty "
                    f"there, so the surface is not a mechanism")
            W, (cx, cy) = self.slice_weight(x1, x2, yb1, yb2)
            # pore pressure at the base midpoint
            u = 0.0
            if self.ru is not None:
                u = self.ru * W / b
            elif self.wt:
                u = max(self.gamma_w * (self.ywater(xm) - ybm), 0.0)
            # ponded water: the water table is above the ground, pressure acts normal to the ground
            Pv = Ph = 0.0
            if self.wt and self.ru is None:
                d1 = max(self.ywater(x1) - self.ytop(x1), 0.0)
                d2 = max(self.ywater(x2) - self.ytop(x2), 0.0)
                p = self.gamma_w * 0.5 * (d1 + d2)
                if p > 0:
                    theta = math.atan2(self.ytop(x2) - self.ytop(x1), b)
                    Pv = p * b                         # downward
                    Ph = p * b * math.tan(theta)       # towards +x when the ground rises to the right
            ma = self.material_at(xm, ybm + 1e-6)
            mb = self.material_at(xm, ybm - 1e-6)
            if self.base_material == "above":
                mat = ma
            elif self.base_material == "below":
                mat = mb
            else:                                      # "weaker"
                mat = min((ma, mb), key=lambda m: m["c"] + 100.0 * math.tan(math.radians(m["phi"])))
            # tangent inclination of the true surface at the midpoint (moment arms)
            eps = 1e-5 * max(b, 1e-6)
            alpha_m = math.atan2(base_fn(xm + eps) - base_fn(xm - eps), 2 * eps)
            slices.append(dict(x1=x1, x2=x2, xm=xm, b=b, alpha=alpha, alpha_m=alpha_m, l=l, W=W, cx=cx, cy=cy,
                               h1=float(self.ytop(x1) - yb1), h2=float(self.ytop(x2) - yb2),
                               u=u, c=mat["c"], phi=math.radians(mat["phi"]), Pv=Pv, Ph=Ph,
                               ytm=ytm, ybm=ybm, yb1=yb1, yb2=yb2))
        return slices
