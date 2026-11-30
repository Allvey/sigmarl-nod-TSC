"""Physical road paint, kept separate from canonical routing/boundary geometry."""
import numpy as np


def canonical_markings(data):
    if "markings" in data:
        return data["markings"]
    markings, seen = [], set()
    for lane in data["lanelets"]:
        for side in ("left", "right"):
            points, style = lane[side+"_boundary"], lane[side+"_marking"]
            coordinates = tuple(tuple(round(c, 7) for c in p) for p in points)
            key = (style, min(coordinates, coordinates[::-1]))
            if key not in seen:
                seen.add(key)
                markings.append({"points": points, "style": style})
    return markings


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _road_edges(data):
    """All strip edges including end caps, for exact intersection splitting."""
    edges, seen = [], set()
    for lane in data["lanelets"]:
        left, right = lane["left_boundary"], lane["right_boundary"]
        pairs = [p for line in (left, right) for p in zip(line, line[1:])]
        pairs += [(left[0], right[0]), (left[-1], right[-1])]
        for a, b in pairs:
            if np.linalg.norm(np.subtract(b, a)) < 1e-9:
                continue
            key = tuple(sorted((tuple(np.round(a, 8)), tuple(np.round(b, 8)))))
            if key not in seen:
                seen.add(key)
                edges.append([a, b])
    return np.asarray(edges, dtype=float)


def road_perimeter(data):
    """Extract exposed edges of the lanelet union; do not paint crop exits.

    Split edges at crossings/overlaps before testing the union on both sides.
    No rasterization, geometry replacement, or new physics boundaries.
    """
    if __package__:
        from .cpm_crop import clip_line
        from .cpm_road import CPMRoad
    else:
        from cpm_crop import clip_line
        from cpm_road import CPMRoad
    edges = _road_edges(data)
    road = CPMRoad(data)
    lower, upper = edges.min(1), edges.max(1)
    crop = data["crop_bounds"]
    result, seen = [], set()
    for raw_a, raw_b in edges:
        clipped = clip_line([raw_a, raw_b], crop)
        if not clipped:
            continue
        a, b = np.asarray(clipped)
        # A rectangular crop is an open entrance/exit, not a curb.
        if any(abs(a[axis]-limit) < 1e-8 and abs(b[axis]-limit) < 1e-8
               for axis, limit in ((0, crop[0]), (0, crop[1]), (1, crop[2]), (1, crop[3]))):
            continue
        r = b-a
        length = np.linalg.norm(r)
        if length < 1e-8:
            continue
        candidates = ((upper >= np.minimum(a, b)-1e-9) & (lower <= np.maximum(a, b)+1e-9)).all(1)
        others = edges[candidates]
        q, s = others[:, 0]-a, others[:, 1]-others[:, 0]
        denominator = _cross(r, s)
        valid = np.abs(denominator) > 1e-12
        t = _cross(q[valid], s[valid])/denominator[valid]
        u = _cross(q[valid], r)/denominator[valid]
        cuts = [0., 1., *t[(t > 1e-9) & (t < 1-1e-9) & (u >= -1e-9) & (u <= 1+1e-9)]]
        collinear = ~valid & (np.abs(_cross(q, r)) < 1e-10)
        if collinear.any():
            cuts.extend(((others[collinear]-a) @ r/(r @ r)).ravel())
        cuts = sorted(set(round(float(c), 10) for c in cuts if -1e-9 <= c <= 1+1e-9))
        normal = np.array([-r[1], r[0]])/length*1e-4
        for lo, hi in zip(cuts, cuts[1:]):
            if (hi-lo)*length < 1e-7:
                continue
            middle = a+r*(lo+hi)/2
            if road.contains(middle+normal) == road.contains(middle-normal):
                continue
            start, end = a+r*lo, a+r*hi
            key = tuple(sorted((tuple(np.round(start, 7)), tuple(np.round(end, 7)))))
            if key not in seen:
                seen.add(key)
                result.append({"points": [start.tolist(), end.tolist()], "style": "solid", "role": "road_perimeter"})
    return result


def physical_markings(data, options):
    mode = options.get("marking_style", "canonical")
    original = canonical_markings(data)
    if mode == "canonical":
        return original
    if mode != "sparse_junction":
        raise ValueError("Unknown road marking style: " + str(mode))
    if data.get("scenario") != "CPM_mixed" or "crop_bounds" not in data:
        raise ValueError("Sparse junction paint requires the cropped canonical CPM map")
    crop = data["crop_bounds"]
    cutoff = float(options.get("divider_end_m", 1.25))
    if not np.isfinite(cutoff) or not 0 < cutoff < min(-crop[0], crop[1], -crop[2], crop[3]):
        raise ValueError("Divider endpoint must lie between the junction centre and crop edges")
    result = [dict(marking, role="yellow_guidance") for marking in original if marking["style"] == "dashed"]
    result.extend(road_perimeter(data))
    for a, b in [([0, cutoff], [0, crop[3]]), ([0, -cutoff], [0, crop[2]]),
                 ([cutoff, 0], [crop[1], 0]), ([-cutoff, 0], [crop[0], 0])]:
        result.append({"points": [a, b], "style": "solid", "role": "approach_divider"})
    return result
