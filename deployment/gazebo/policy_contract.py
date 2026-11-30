"""ROS/Torch independent units, wire format and simulation guard checks."""
import json
import math
import hashlib

PROTOCOL = 2
MAX_PACKET = 1024 * 1024


def json_sha256(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def send_packet(stream, packet):
    data = (json.dumps(packet, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if len(data) > MAX_PACKET:
        raise ValueError("Policy packet too large")
    stream.write(data)
    stream.flush()


def receive_packet(stream):
    data = stream.readline(MAX_PACKET + 1)
    if not data or len(data) > MAX_PACKET or not data.endswith(b"\n"):
        raise ConnectionError("Policy connection closed or packet exceeds limit")
    packet = json.loads(data, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if not isinstance(packet, dict) or packet.get("protocol") != PROTOCOL:
        raise ValueError("Policy protocol mismatch")
    return packet


def bicycle_twist(speed, steering, space_scale, time_scale, limits, speed_limit, lf=0.08, lr=0.08):
    """Ideal derivative for comparison; the actuator uses native_world_velocity."""
    if not all(math.isfinite(v) for v in (speed, steering, space_scale, time_scale, speed_limit)):
        raise ValueError("Nonfinite action or scaling")
    if min(space_scale, time_scale, speed_limit, lf, lr) <= 0:
        raise ValueError("Scales, speed limit and virtual wheelbase must be positive")
    beta = math.atan(lr / (lf + lr) * math.tan(steering))
    velocity = speed * space_scale / time_scale
    command = [velocity * math.cos(beta), velocity * math.sin(beta),
               speed * math.cos(beta) * math.tan(steering) / ((lf + lr) * time_scale)]
    factor = min(1.0, speed_limit / max(abs(velocity), 1e-12))
    for value, key in zip(command, ("max_speed", "max_lateral_speed", "max_yaw_rate")):
        factor = min(factor, limits[key] / max(abs(value), 1e-12))
    return [value * factor for value in command]


def previous_action(command, space_scale, time_scale, lf=0.08, lr=0.08):
    """Inverse of the ideal derivative only; not valid for damped native targets."""
    vx, vy, _ = command
    speed = math.copysign(math.hypot(vx, vy), vx) * time_scale / space_scale
    steering = math.atan((lf + lr) / lr * vy / vx) if abs(vx) > 1e-8 else 0.0
    return [speed, steering]


def body_twist(world_velocity, heading):
    """Keep a discrete VMAS world velocity constant as the robot rotates."""
    vx, vy, wz = world_velocity
    c, s = math.cos(heading), math.sin(heading)
    return [c * vx + s * vy, -s * vx + c * vy, wz]


def resolve_speed_limit(requested, metadata):
    """Use the active scene's policy speed, within its loaded actuator limit."""
    value = metadata.get("policy", {}).get("speed_limit", .2) if requested is None else requested
    if not math.isfinite(value) or not 0 < value <= .5:
        raise ValueError("Policy speed limit must be in (0, 0.5] m/s")
    if value > metadata["vehicle"]["max_speed"] + 1e-9:
        raise ValueError("Requested speed exceeds the loaded Gazebo actuator limit; restart with the updated profile")
    return float(value)


def native_world_velocity(speed, steering, state, space_scale, time_scale,
                          model_dt, drag, limits, speed_limit, lf=0.08, lr=0.08):
    """One collision-free VMAS RK4 + World integration update, in physical units.

    VMAS computes force from the old velocity, then applies drag before force.
    Consequently v_next = RK4_delta / dt - drag * v_old, not ideal bicycle v.
    The result is a WORLD-frame velocity held for one policy interval.
    """
    values = [speed, steering, *state, space_scale, time_scale, model_dt, drag, speed_limit]
    if not all(math.isfinite(v) for v in values) or min(space_scale, time_scale, model_dt, speed_limit) <= 0 or not 0 <= drag <= 1:
        raise ValueError("Invalid native dynamics state, action or scaling")
    heading, vx, vy, wz = state[2:6]
    beta = math.atan(lr / (lf + lr) * math.tan(steering))
    omega = speed * math.cos(beta) * math.tan(steering) / (lf + lr)
    angle = heading + beta
    phase = omega * model_dt
    c = (math.cos(angle) + 4 * math.cos(angle + phase / 2) + math.cos(angle + phase)) / 6
    s = (math.sin(angle) + 4 * math.sin(angle + phase / 2) + math.sin(angle + phase)) / 6
    hc, hs = math.cos(heading), math.sin(heading)
    scale = space_scale / time_scale
    target = [scale * speed * c - drag * (hc * vx - hs * vy),
              scale * speed * s - drag * (hs * vx + hc * vy),
              omega / time_scale - drag * wz]
    # World clamps translational speed to the agent's max_speed=1 model m/s.
    factor = min(1.0, scale / max(math.hypot(*target[:2]), 1e-12))
    target[:2] = [v * factor for v in target[:2]]
    command = body_twist(target, heading)
    factor = min(1.0, speed_limit / max(math.hypot(*target[:2]), 1e-12))
    for value, key in zip(command, ("max_speed", "max_lateral_speed", "max_yaw_rate")):
        factor = min(factor, limits[key] / max(abs(value), 1e-12))
    return [v * factor for v in target]


def footprint(state, length, width, padding=0):
    c, s = math.cos(state[2]), math.sin(state[2])
    return [(state[0] + c * dx - s * dy, state[1] + s * dx + c * dy)
            for dx, dy in ((length / 2 + padding, width / 2 + padding),
                           (-length / 2 - padding, width / 2 + padding),
                           (-length / 2 - padding, -width / 2 - padding),
                           (length / 2 + padding, -width / 2 - padding))]


def rectangles_overlap(a, b):
    for points in (a, b):
        for p, q in zip(points[:2], points[1:3]):
            axis = (p[1] - q[1], q[0] - p[0])
            pa = [x * axis[0] + y * axis[1] for x, y in a]
            pb = [x * axis[0] + y * axis[1] for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)
