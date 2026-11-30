"""Clip the existing physical CPM geometry, without changing its scale."""
import numpy as np


def clip_polygon(points, bounds):
    points = [np.asarray(p, dtype=float) for p in points]
    for axis, limit, sign in ((0, bounds[0], 1), (0, bounds[1], -1),
                              (1, bounds[2], 1), (1, bounds[3], -1)):
        result = []
        if not points:
            break
        for a, b in zip(points, points[1:] + points[:1]):
            inside_a, inside_b = sign * (a[axis] - limit) >= -1e-12, sign * (b[axis] - limit) >= -1e-12
            if inside_a:
                result.append(a)
            if inside_a != inside_b:
                p = a + (b - a) * (limit - a[axis]) / (b[axis] - a[axis])
                p[axis] = limit
                result.append(p)
        points = result
    return points


def clip_line(points, bounds):
    """One contiguous passage through a convex crop; reject reentry routes."""
    parts, current = [], []
    for a, b in zip(np.asarray(points)[:-1], np.asarray(points)[1:]):
        d, lo, hi = b - a, 0., 1.
        for axis in (0, 1):
            lower, upper = bounds[2 * axis:2 * axis + 2]
            if abs(d[axis]) < 1e-12:
                if not lower - 1e-10 <= a[axis] <= upper + 1e-10:
                    hi = -1.
                    break
            else:
                t = sorted(((lower - a[axis]) / d[axis], (upper - a[axis]) / d[axis]))
                lo, hi = max(lo, t[0]), min(hi, t[1])
        if hi > lo + 1e-10:
            start, end = a + lo * d, a + hi * d
            if current and np.linalg.norm(current[-1] - start) > 1e-7:
                parts.append(current)
                current = []
            if not current:
                current.append(start.tolist())
            if np.linalg.norm(end - current[-1]) > 1e-10:
                current.append(end.tolist())
    if current:
        parts.append(current)
    if len(parts) > 1:
        raise ValueError("A deployment route re-enters the crop; choose one passage explicitly")
    return parts[0] if parts else []


def apply_crop(data, bounds):
    bounds = list(map(float, bounds))
    if len(bounds) != 4 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
        raise ValueError("Invalid CPM crop bounds")
    data["crop_bounds"] = bounds
    data["active_routes"] = {"intersection": []}
    for route in data["routes"]["intersection"]:
        item = dict(route)
        item["center_line"] = clip_line(route["center_line"], bounds)
        data["active_routes"]["intersection"].append(item)
    return data
