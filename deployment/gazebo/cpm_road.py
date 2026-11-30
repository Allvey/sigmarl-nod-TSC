"""Containment in the union of the canonical CPM lanelet strips."""
import numpy as np


class CPMRoad:
    def __init__(self, geometry):
        self.crop = geometry.get("crop_bounds")
        triangles = []
        for lane in geometry["lanelets"]:
            left, right = np.asarray(lane["left_boundary"]), np.asarray(lane["right_boundary"])
            for i in range(len(left) - 1):
                triangles.extend(((left[i], right[i], left[i + 1]),
                                  (right[i], right[i + 1], left[i + 1])))
        t = np.asarray(triangles)
        area = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        self.triangles = t[np.abs(area) > 1e-12]
        self.lo, self.hi = self.triangles.min(1), self.triangles.max(1)

    def contains(self, point, tolerance=0.):
        p = np.asarray(point)
        if self.crop is not None and not (self.crop[0] - tolerance <= p[0] <= self.crop[1] + tolerance and
                                          self.crop[2] - tolerance <= p[1] <= self.crop[3] + tolerance):
            return False
        candidates = ((p >= self.lo - tolerance) & (p <= self.hi + tolerance)).all(1)
        t = self.triangles[candidates]
        if not len(t):
            return False
        edges = np.roll(t, -1, axis=1) - t
        cross = np.cross(edges, p - t)
        margin = tolerance * np.linalg.norm(edges, axis=-1) + 1e-10
        return bool((((cross >= -margin).all(1)) | ((cross <= margin).all(1))).any())

    def violating_point(self, corners, tolerance=0., spacing=.01):
        # Sampling the full footprint also detects a curb crossing between
        # corners at a non-convex junction; checking only its centre is unsafe.
        corners = np.asarray(corners)
        samples = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            samples.extend(np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1)))
        p = np.asarray(samples)
        if self.crop is not None:
            lo, hi = np.array(self.crop)[[0, 2]], np.array(self.crop)[[1, 3]]
            valid = ((p >= lo - tolerance) & (p <= hi + tolerance)).all(1)
            if not valid.all():
                return p[np.flatnonzero(~valid)[0]].tolist()
        candidates = ((self.hi >= p.min(0) - tolerance) & (self.lo <= p.max(0) + tolerance)).all(1)
        t = self.triangles[candidates]
        if not len(t):
            return p[0].tolist()
        edges = np.roll(t, -1, axis=1) - t
        cross = np.cross(edges[None], p[:, None, None] - t[None])
        margin = tolerance * np.linalg.norm(edges, axis=-1) + 1e-10
        inside = (((cross >= -margin).all(2)) | ((cross <= margin).all(2))).any(1)
        if not inside.all():
            return p[np.flatnonzero(~inside)[0]].tolist()
        return None
