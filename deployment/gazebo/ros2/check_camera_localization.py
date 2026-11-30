#!/usr/bin/python3
"""Read-only scoring: truth is used here only, never fed to camera odometry."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera_localization import wrap
from policy_contract import atomic_json


def unpack(message):
    stamp = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
    p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    return stamp, np.array([p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z])


class CameraScore(Node):
    def __init__(self):
        super().__init__("sigmarl_camera_score")
        metadata = json.loads((ROOT / "generated/ros2/arena_metadata.json").read_text())
        self.names = [c["name"] for c in metadata["cars"]]
        self.history = {n: deque(maxlen=100) for n in self.names}
        self.pending = {n: deque(maxlen=100) for n in self.names}
        self.samples = {n: [] for n in self.names}
        self.clock = None
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        for name in self.names:
            self.create_subscription(Odometry, f"/{name}/ground_truth", lambda m, n=name: self.truth(n, m), qos_profile_sensor_data)
            self.create_subscription(Odometry, f"/{name}/camera_odometry", lambda m, n=name: self.estimate(n, m), qos_profile_sensor_data)

    def on_clock(self, message):
        self.clock = message.clock.sec + message.clock.nanosec*1e-9

    def truth(self, name, message):
        self.history[name].append(unpack(message))
        self.compare(name)

    def estimate(self, name, message):
        t, state = unpack(message)
        self.pending[name].append((t, state, None if self.clock is None else self.clock-t))
        self.compare(name)

    def compare(self, name):
        history, pending = self.history[name], self.pending[name]
        while pending and len(history) > 1:
            t, state, age = pending[0]
            if t > history[-1][0]:
                return
            pending.popleft()
            if t < history[0][0]:
                continue
            for (ta, a), (tb, b) in zip(history, list(history)[1:]):
                if ta <= t <= tb and tb-ta > 0:
                    target = a+(b-a)*(t-ta)/(tb-ta)
                    target[2] = a[2]+wrap(b[2]-a[2])*(t-ta)/(tb-ta)
                    error = state-target
                    error[2] = wrap(error[2])
                    self.samples[name].append({"stamp": t, "state": state.tolist(), "truth": target.tolist(),
                                               "error": error.tolist(), "age_sim_s": age})
                    break

    def result(self):
        cars = {}
        for name, samples in self.samples.items():
            if not samples:
                cars[name] = {"samples": 0}
                continue
            error = np.array([s["error"] for s in samples])
            xy = np.linalg.norm(error[:, :2], axis=1)
            ages = [s["age_sim_s"] for s in samples if s["age_sim_s"] is not None]
            cars[name] = {"samples": len(samples), "position_rmse_m": float(np.sqrt(np.mean(xy**2))),
                          "position_max_m": float(xy.max()), "yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(error[:, 2]**2)))),
                          "velocity_rmse_mps": float(np.sqrt(np.mean(np.sum(error[:, 3:5]**2, axis=1)))),
                          "yaw_rate_rmse_radps": float(np.sqrt(np.mean(error[:, 5]**2))),
                          "age_mean_sim_s": float(np.mean(ages)) if ages else None,
                          "age_max_sim_s": max(ages) if ages else None}
            moving = np.linalg.norm(np.array([s["truth"][3:5] for s in samples]), axis=1) > .05
            cars[name]["moving_samples"] = int(moving.sum())
            if moving.any():
                cars[name]["moving_position_rmse_m"] = float(np.sqrt(np.mean(xy[moving]**2)))
                cars[name]["moving_velocity_rmse_mps"] = float(np.sqrt(np.mean(np.sum(error[moving, 3:5]**2, axis=1))))
        return {"role": "independent read-only validation; timestamp-interpolated truth", "cars": cars}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=20, help="Wall seconds; scoring does not move vehicles")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/ros2/camera_accuracy.json")
    args = parser.parse_args()
    rclpy.init()
    node = CameraScore()
    try:
        deadline = time.monotonic()+args.duration
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.02)
        result = node.result()
        atomic_json(args.output, result)
        atomic_json(args.output.with_suffix(".samples.json"), node.samples)
        print(json.dumps(result, indent=2))
        if any(c["samples"] < 5 for c in result["cars"].values()):
            raise SystemExit("Insufficient camera odometry for one or more cars")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
