"""Camera poses shared by the renderer and ROS optical-frame transforms."""
import math


def quaternion(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def definitions(config):
    result = []
    for entry in config.get("cameras", [{"name": "overhead_camera"}]):
        camera = dict(config["camera"], **entry)
        name = camera["name"]
        position = [camera.get("x", 0.), camera.get("y", 0.), camera["height"]]
        if "target" in camera:
            dx, dy, dz = [b - a for a, b in zip(position, camera["target"])]
            if math.sqrt(dx*dx + dy*dy + dz*dz) < 1e-8:
                raise ValueError("Camera target must differ from its position")
            rpy = [0., math.atan2(-dz, math.hypot(dx, dy)), math.atan2(dy, dx)]
        else:
            rpy = [0., math.pi / 2, math.pi / 2]
        camera["gazebo_pose"] = position + rpy
        camera["frame"] = name + "_optical"
        camera["optical_pose"] = {"xyz": position,
            "quaternion_xyzw": (multiply(quaternion(*rpy), quaternion(-math.pi / 2, 0., -math.pi / 2))
                                if "target" in camera else [1, 0, 0, 0])}
        result.append(camera)
    if len({c["name"] for c in result}) != len(result) or not result:
        raise ValueError("Camera names must be unique and nonempty")
    return result
