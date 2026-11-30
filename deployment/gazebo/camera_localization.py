"""Image-only planar Tag localization using known camera calibration.

No ROS, model-state or command inputs. Tag height is relative to map ground;
the camera extrinsics are supplied independently (known in Gazebo).
"""
from collections import deque
import math
import cv2
import numpy as np


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class CalibratedCamera:
    def __init__(self, definition, matrix, distortion):
        self.definition = definition
        self.matrix = np.asarray(matrix, dtype=float).reshape(3, 3)
        self.distortion = np.asarray(distortion, dtype=float)
        self.position = np.asarray(definition["optical_pose"]["xyz"], dtype=float)
        self.rotation = rotation(definition["optical_pose"]["quaternion_xyzw"])
        if not np.isfinite(self.matrix).all() or min(self.matrix[0, 0], self.matrix[1, 1]) <= 0:
            raise ValueError("Invalid camera intrinsics")

    def onto_plane(self, pixels, height):
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(pixels, self.matrix, self.distortion).reshape(-1, 2)
        rays = np.column_stack((rays, np.ones(len(rays)))) @ self.rotation.T
        if (np.abs(rays[:, 2]) < 1e-6).any():
            raise ValueError("Tag ray is parallel to its plane")
        distances = (height - self.position[2]) / rays[:, 2]
        if (distances <= 0).any():
            raise ValueError("Tag lies behind the camera")
        return self.position + distances[:, None] * rays

    def project(self, world):
        rvec, _ = cv2.Rodrigues(self.rotation.T)
        tvec = -self.rotation.T @ self.position
        return cv2.projectPoints(np.asarray(world, dtype=float), rvec, tvec,
                                 self.matrix, self.distortion)[0].reshape(-1, 2)

    def tag_pose(self, corners, size, height):
        pixels = np.asarray(corners, dtype=float).reshape(4, 2)
        if not np.isfinite(pixels).all():
            raise ValueError("Nonfinite Tag corners")
        if ((pixels[:, 0] < 2) | (pixels[:, 0] >= self.definition["width"] - 2) |
            (pixels[:, 1] < 2) | (pixels[:, 1] >= self.definition["height_pixels"] - 2)).any():
            raise ValueError("Tag touches the image border")
        points = self.onto_plane(pixels, height)[:, :2]
        center = points.mean(0)
        # Decoded corner order is TL, TR, BR, BL; right is local Tag +X.
        right = ((points[1] - points[0]) + (points[2] - points[3])) / 2
        yaw = math.atan2(right[1], right[0])
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * size / 2
        fitted = local @ np.array([[c, s], [-s, c]]) + center
        residual = float(np.sqrt(np.mean(np.sum((points - fitted)**2, axis=1))))
        if residual > .02:
            raise ValueError("Tag corners are inconsistent with its known size/height")
        area = abs(float(cv2.contourArea(pixels.astype(np.float32))))
        weight = area / (1 + (residual / .003)**2)
        return {"pose": [float(center[0]), float(center[1]), yaw],
                "weight": weight, "corner_fit_rms_m": residual, "pixel_area": area}


def fuse_poses(observations):
    if not observations:
        return None
    best = max(observations, key=lambda o: o["weight"])
    # Do not average inconsistent cameras into a plausible but wrong pose.
    if any(math.dist(o["pose"][:2], best["pose"][:2]) > .08 or
           abs(wrap(o["pose"][2] - best["pose"][2])) > .2 for o in observations):
        return None
    weights = np.array([o["weight"] for o in observations], dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        return None
    weights /= weights.sum()
    poses = np.array([o["pose"] for o in observations])
    xy = weights @ poses[:, :2]
    yaw = math.atan2(weights @ np.sin(poses[:, 2]), weights @ np.cos(poses[:, 2]))
    return [float(xy[0]), float(xy[1]), yaw]


def synchronize_states(histories):
    """Interpolate image estimates to a common past time; never extrapolate."""
    if not histories or any(not h for h in histories.values()):
        return None
    common = min(h[-1][0] for h in histories.values())
    if max(h[-1][0] for h in histories.values())-common > .25:
        return None
    states = {}
    for name, history in histories.items():
        if history[0][0] > common:
            return None
        for stamp, state in history:
            if abs(stamp-common) < 1e-8:
                states[name] = list(state)
                break
        if name in states:
            continue
        for (ta, a), (tb, b) in zip(history, list(history)[1:]):
            if ta <= common <= tb:
                state = np.array(a)+(np.array(b)-a)*((common-ta)/(tb-ta))
                state[2] = wrap(a[2]+wrap(b[2]-a[2])*((common-ta)/(tb-ta)))
                states[name] = state.tolist()
                break
        if name not in states:
            return None
    return common, states


class ImageTrack:
    """Estimate velocity from timestamped fused positions, never from commands."""
    def __init__(self, window=.16):
        self.history = deque(maxlen=12)
        self.window = window

    def update(self, stamp, pose):
        pose = np.asarray(pose, dtype=float)
        if not math.isfinite(stamp) or not np.isfinite(pose).all():
            return None
        if self.history:
            dt = stamp - self.history[-1][0]
            if dt <= 0:
                return None
            if dt > .35:
                self.history.clear()
            elif (np.linalg.norm(pose[:2] - self.history[-1][1][:2]) > max(.025, 1.2 * dt) or
                  abs(wrap(pose[2] - self.history[-1][1][2])) > max(.04, 3 * dt)):
                return None
        self.history.append((stamp, pose))
        while len(self.history) > 3 and stamp - self.history[1][0] > self.window:
            self.history.popleft()
        if len(self.history) < 3 or stamp - self.history[0][0] < .07:
            return None
        t = np.array([a[0] for a in self.history]); t -= t.mean()
        p = np.array([a[1] for a in self.history]); p[:, 2] = np.unwrap(p[:, 2])
        velocity = (t[:, None] * p).sum(0) / (t @ t)
        if np.linalg.norm(np.ptp(p[:, :2], axis=0)) < .002:
            velocity[:2] = 0
        if np.ptp(p[:, 2]) < .006:
            velocity[2] = 0
        if np.linalg.norm(velocity[:2]) > 1. or abs(velocity[2]) > 2.5:
            return None
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return [float(pose[0]), float(pose[1]), float(pose[2]),
                float(c * velocity[0] + s * velocity[1]),
                float(-s * velocity[0] + c * velocity[1]), float(velocity[2])]
