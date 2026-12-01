"""Quick start: define a slope, run several methods on one circle, and search for a critical circle.

The slope and soil values below are invented for illustration.
Units: metres, kPa, kN/m3, degrees.
"""
import openlem

# Ground surface from left to right (toe on the left): flat ground, a 1:1 slope, a flat crest.
slope = openlem.homogeneous_slope([(0, 0), (10, 0), (20, 10), (40, 10)], c=15.0, phi=25.0, gamma=18.0)

# One trial circle: centre (xc, yc) and radius r.
surface = {"type": "circle", "xc": 12.0, "yc": 24.0, "r": 20.0}

result = openlem.analyse(slope, surface, n=30, methods=("OMS", "Bishop", "Janbu", "Spencer"))
for method in ("OMS", "Bishop", "Janbu", "Spencer"):
    print(f"{method:8s} F = {result[method]:.3f}")

# Critical circle by a grid search (Bishop) refined with Nelder-Mead.
best, count = openlem.grid_search_circle(slope, n=20, xrange=(5, 25, 5), yrange=(15, 35, 5), n_radii=6)
F, xc, yc, R, xL, xR = best["Bishop"]
print(f"grid search: F = {F:.3f} at centre ({xc:.1f}, {yc:.1f}), radius {R:.1f} ({count} circles)")

refined = openlem.optimise_circle(slope, "Bishop", 20, (xc, yc, R))
print(f"Nelder-Mead: F = {refined['F']:.3f} at centre ({refined['xc']:.1f}, {refined['yc']:.1f}), radius {refined['R']:.1f}")
