#!/usr/bin/python3
"""Bounded ROS2 actuator endpoint for the frozen host Actor/NOD worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time
import uuid

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_srvs.srv import SetBool
from std_msgs.msg import String
from rclpy.qos import DurabilityPolicy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_junction import inside_road, project_route, route_length
from policy_contract import (PROTOCOL, atomic_json, body_twist, native_world_velocity, footprint, json_sha256,
                             receive_packet, rectangles_overlap, send_packet, resolve_speed_limit)


class PolicyBridge(Node):
    def __init__(self, args):
        super().__init__("sigmarl_policy_bridge")
        self.args = args
        metadata_path = ROOT / "generated/ros2/arena_metadata.json"
        self.config = json.loads(metadata_path.read_text())
        self.args.speed_limit = resolve_speed_limit(args.speed_limit, self.config)
        self.manifest = json.loads((ROOT / "runtime/ros2/policy_manifest.json").read_text())
        if self.manifest["state_source"] != args.state_source:
            raise ValueError("Policy worker and ROS2 state sources disagree")
        self.clock = None
        self.create_subscription(Clock, "/clock", self.on_clock,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.state_fault_ages = None
        if hashlib.sha256(metadata_path.read_bytes()).hexdigest() != self.manifest["scene_sha256"]:
            raise ValueError("Inference worker and ROS2 scene configurations disagree")
        geometry = json.loads((ROOT / "generated/ros2/cpm_map.json").read_text())
        if json_sha256(geometry) != self.manifest["geometry_sha256"]:
            raise ValueError("ROS2 and policy worker loaded different reference geometry")
        self.routes = geometry["routes"]["intersection"]
        self.cpm_road = None
        if self.config.get("scenario") == "CPM_mixed":
            from cpm_road import CPMRoad
            self.cpm_road = CPMRoad(geometry)
            for name, index in self.manifest["route_indices"].items():
                self.routes[index]["center_line"] = self.manifest["reference_paths_world_m"][name]
        self.names = [c["name"] for c in self.config["cars"]]
        self.controlled = set(args.cars or self.names)
        if not self.controlled <= set(self.names):
            raise ValueError("Unknown controlled car")
        self.session = uuid.uuid4().hex
        self.states, self.stamps, self.received, self.publishers_by_car = {}, {}, {}, {}
        self.camera_batches = {}
        self.commands = {name: [0.0, 0.0, 0.0] for name in self.names}
        if self.manifest["protocol"] != PROTOCOL or self.manifest["dynamics"]["substeps"] != 1:
            raise ValueError("Unsupported native dynamics contract")
        self.world_targets = {name: [0.0, 0.0, 0.0] for name in self.names}
        self.previous_actions = {name: [0.0, 0.0] for name in self.names}
        self.completed, self.progress = set(), {}
        self.seq, self.frames, self.future, self.pending = 0, 0, None, None
        self.started_wall, self.start_stamp, self.last_request_stamp = time.monotonic(), None, None
        self.last_reply_wall = None
        self.fault, self.reason, self.exit_requested = None, None, False
        self.guard_details = None
        self.last_status, self.max_coordinate, self.min_separation = 0.0, 0.0, None
        self.max_command_speed = 0.0
        self.last_response = None
        self.io_pool = ThreadPoolExecutor(max_workers=1)
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(0.8)
        self.connection.connect(str(ROOT / "runtime/ros2/policy.sock"))
        self.stream = self.connection.makefile("rwb")
        self.trace = (ROOT / "runtime/ros2/policy_trace.jsonl").open("w", buffering=1)
        self.create_service(SetBool, "/policy_bridge/set_enabled", self.set_enabled)
        self.input_display = self.create_publisher(
            String, "/policy_bridge/model_input", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for name in self.names:
            suffix = "camera_odometry" if args.state_source == "camera" else "ground_truth"
            self.create_subscription(Odometry, f"/{name}/{suffix}", lambda msg, name=name: self.receive(name, msg), qos_profile_sensor_data)
            self.publishers_by_car[name] = self.create_publisher(Twist, f"/{name}/{self.config['interfaces']['command_topic']}", 1)
        self.create_timer(0.05, self.tick)

    def on_clock(self, message):
        self.clock = message.clock.sec + message.clock.nanosec * 1e-9

    def receive(self, name, message):
        p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
        heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        state = [p.x, p.y, heading, v.linear.x, v.linear.y, v.angular.z]
        if message.header.frame_id != "map" or message.child_frame_id != name + "/base_footprint" or not all(math.isfinite(value) for value in state):
            self.fail("Invalid odometry frame or nonfinite state: " + name)
            return
        stamp_ns = message.header.stamp.sec*1000000000 + message.header.stamp.nanosec
        received = time.monotonic()
        if self.args.state_source == "camera":
            batch = self.camera_batches.setdefault(stamp_ns, {})
            batch[name] = (state, received)
            if len(batch) == len(self.names):
                if not self.stamps or stamp_ns/1e9 > min(self.stamps.values()):
                    self.states = {n: item[0] for n, item in batch.items()}
                    self.stamps = {n: stamp_ns/1e9 for n in self.names}
                    self.received = {n: item[1] for n, item in batch.items()}
                self.camera_batches = {t: b for t, b in self.camera_batches.items() if t > stamp_ns}
            # Bound incomplete packets if one stream is missing. The usual
            # startup/freshness watchdogs will stop instead of mixing times.
            for old in sorted(self.camera_batches)[:-10]:
                del self.camera_batches[old]
        else:
            self.states[name] = state
            self.stamps[name] = stamp_ns/1e9
            self.received[name] = received

    def publish(self, commands):
        if self.args.dry_run:
            return
        for name, command in commands.items():
            if self.config.get("actuator", {}).get("world_velocity_commands"):
                command = self.world_targets[name]
            message = Twist()
            message.linear.x, message.linear.y, message.angular.z = map(float, command)
            self.publishers_by_car[name].publish(message)

    def stop(self):
        self.world_targets = {name: [0.0, 0.0, 0.0] for name in self.names}
        self.previous_actions = {name: [0.0, 0.0] for name in self.names}
        self.commands = {name: [0.0, 0.0, 0.0] for name in self.names}
        self.publish(self.commands)

    def fail(self, reason):
        self.fault = self.fault or reason
        self.reason, self.exit_requested = "fault", True
        self.stop()

    def set_enabled(self, request, response):
        response.success = not request.data
        response.message = "Policy stopped" if not request.data else "Start a new policy run with launch_jetauto.sh policy"
        if not request.data:
            self.reason, self.exit_requested = "operator_stop", True
            self.stop()
        return response

    def exchange(self, request):
        send_packet(self.stream, request)
        return receive_packet(self.stream)

    def guard(self):
        vehicle, layout = self.config["vehicle"], self.config["map"]
        tolerance = self.config.get("road_guard_tolerance", .025)
        for name, state in self.states.items():
            corners = footprint(state, vehicle["length"], vehicle["width"])
            if self.cpm_road is not None:
                bad = self.cpm_road.violating_point(corners, tolerance)
                points = [] if bad is None else [bad]
            else:
                points = [p for p in corners if not inside_road(p, self.config["lane_width"] + tolerance,
                           layout["approach_extent"] + tolerance, layout["corner_radius"])]
            for point in points:
                self.guard_details = {"kind": "road_exit", "car": name,
                                      "position_m": state[:2], "yaw_rad": state[2],
                                      "violating_corner_m": list(point),
                                      "road_half_width_m": self.config["lane_width"], "tolerance_m": tolerance,
                                      "stamp": self.stamps[name]}
                return name + " footprint left the road"
        # Account for the existing acceleration-limited stopping transient.
        # This is a simulation stop guard, not a learned safety filter.
        horizon = max(math.hypot(*state[3:5]) / vehicle["max_acceleration"] + 0.1 for state in self.states.values())
        horizon = min(1.2, max(0.3, horizon))
        for step in range(7):
            elapsed = step * horizon / 6
            shapes = {}
            for name, state in self.states.items():
                command = self.commands[name]
                velocity = command if math.hypot(*command[:2]) > math.hypot(*state[3:5]) else state[3:6]
                x, y, angle = state[:3]
                c, s = math.cos(angle), math.sin(angle)
                predicted = [x + (c * velocity[0] - s * velocity[1]) * elapsed,
                             y + (s * velocity[0] + c * velocity[1]) * elapsed,
                             angle + velocity[2] * elapsed]
                shapes[name] = footprint(predicted, vehicle["length"], vehicle["width"], padding=0.01)
            for i, a in enumerate(self.names):
                for b in self.names[i + 1:]:
                    if rectangles_overlap(shapes[a], shapes[b]):
                        self.guard_details = {"kind": "predicted_contact", "cars": [a, b], "lookahead_s": elapsed}
                        return "Predicted vehicle contact: " + a + "/" + b
        return None

    def status(self, force=False):
        if not force and time.monotonic() - self.last_status < 0.25:
            return
        self.last_status = time.monotonic()
        data = {"enabled": not self.exit_requested, "dry_run": self.args.dry_run,
                "controller": "frozen Actor/NOD", "checkpoint": self.manifest["checkpoint"],
                "n_agents": len(self.names),
                "state_source": self.args.state_source, "frames": self.frames, "fault": self.fault,
                "state_age_sim_s": ({n: self.clock-t for n, t in self.stamps.items()} if self.clock is not None else {}),
                "state_fault_ages_sim_s": self.state_fault_ages,
                "guard_details": self.guard_details,
                "stop_reason": self.reason, "completed": sorted(self.completed),
                "controlled": sorted(self.controlled), "route_indices": self.manifest["route_indices"],
                "vehicle_routes": self.manifest["vehicle_routes"],
                "space_scale": self.manifest["space_scale"], "time_scale": self.manifest["time_scale"],
                "control_interval_sim_s": self.manifest["control_interval_sim_s"],
                "commands": self.commands, "states": self.states, "progress_m": self.progress,
                "elapsed_sim_s": (min(self.stamps.values()) - self.start_stamp
                                  if self.stamps and self.start_stamp is not None else 0.0),
                "world_velocity_targets": self.world_targets,
                "max_abs_coordinate_m": self.max_coordinate, "min_pair_separation_m": self.min_separation,
                "max_command_speed_mps": self.max_command_speed,
                "stop_verified": len(self.states) == len(self.names) and all(
                    time.monotonic() - self.received[name] < 0.5 and
                    math.hypot(*s[3:5]) < 0.01 and abs(s[5]) < 0.02 for name, s in self.states.items()),
                "last_response": self.last_response}
        atomic_json(ROOT / "runtime/ros2/policy_status.json", data)

    def tick(self):
        self.status()
        if self.exit_requested:
            return
        now = time.monotonic()
        if len(self.states) != len(self.names):
            if now - self.started_wall > 10:
                self.fail("Timed out waiting for all configured odometry streams")
            return
        if any(now - self.received[name] > 0.5 for name in self.names):
            self.fail("Odometry is stale or Gazebo is paused")
            return
        if self.clock is None:
            return
        ages = {n: self.clock-t for n, t in self.stamps.items()}
        # DDS image/odometry and /clock callbacks can be delivered in either
        # order. Wait briefly for /clock rather than declaring a valid new
        # camera sample invalid as soon as its callback runs.
        if any(a < 0 for a in ages.values()):
            if any(a < -.1 or (a < 0 and now-self.received[n] > .1) for n, a in ages.items()):
                self.state_fault_ages = ages
                self.fail("State source timestamps are ahead of the simulation clock")
            return
        if any(a > .35 for a in ages.values()):
            self.state_fault_ages = ages
            self.fail("State source timestamps are stale")
            return
        stamp = min(self.stamps.values())
        if max(self.stamps.values()) - stamp > 0.11:
            self.fail("Odometry streams are not synchronized")
            return
        if self.start_stamp is None:
            self.start_stamp = stamp
        if self.last_request_stamp is not None and stamp < self.last_request_stamp - 0.1:
            self.fail("Simulation reset during policy run; start a new run")
            return
        if stamp - self.start_stamp >= self.args.duration:
            self.reason, self.exit_requested = "duration", True
            self.stop()
            return
        if now - self.started_wall > self.args.duration * 5 + 30:
            self.fail("Simulation is too slow to finish the bounded policy run")
            return
        positions = [self.states[name][:2] for name in self.names]
        self.max_coordinate = max(self.max_coordinate, max(abs(v) for point in positions for v in point))
        separation = min(math.dist(a, b) for i, a in enumerate(positions) for b in positions[i + 1:])
        self.min_separation = separation if self.min_separation is None else min(self.min_separation, separation)
        for name in self.controlled:
            route = self.routes[self.manifest["route_indices"][name]]["center_line"]
            self.progress[name] = project_route(self.states[name][:2], route)
            if self.progress[name] >= route_length(route) - self.config["traffic"]["exit_margin"] - 0.025:
                self.completed.add(name)
                self.commands[name] = [0.0, 0.0, 0.0]
                self.world_targets[name] = [0.0, 0.0, 0.0]
                self.previous_actions[name] = [0.0, 0.0]
        if self.future is not None and self.future.done():
            try:
                result = self.future.result()
                if (result["session"], result["seq"], result["stamp"]) != (self.session, self.pending["seq"], self.pending["stamp"]):
                    raise ValueError("Response does not match the pending state snapshot")
                if set(result["actions"]) != set(self.names) or now - self.pending["sent_wall"] > 0.6:
                    raise ValueError("Incomplete or stale inference response")
                if result["checkpoint"] != self.manifest["checkpoint"]:
                    raise ValueError("Inference checkpoint changed")
                for name, action in result["actions"].items():
                    if len(action) != 2 or not all(math.isfinite(value) for value in action) or abs(action[0]) > 1.0001 or abs(action[1]) > math.radians(35) + 1e-5:
                        raise ValueError("Invalid policy action")
                    active = name in self.controlled - self.completed
                    self.world_targets[name] = (native_world_velocity(
                        *action, self.pending["states"][name], self.manifest["space_scale"],
                        self.manifest["time_scale"], self.manifest["model_dt"],
                        self.manifest["dynamics"]["drag"], self.config["vehicle"], self.args.speed_limit)
                        if active else [0.0, 0.0, 0.0])
                    self.previous_actions[name] = list(action) if active else [0.0, 0.0]
                    self.commands[name] = body_twist(self.world_targets[name], self.states[name][2])
                self.frames += 1
                self.last_reply_wall = now
                self.last_response = result
                snapshot = {"session": self.session, "seq": self.pending["seq"], "stamp": self.pending["stamp"],
                            "state_source": self.args.state_source, "checkpoint": self.manifest["checkpoint"],
                            "scene_sha256": self.manifest["scene_sha256"], "geometry_sha256": self.manifest["geometry_sha256"],
                            "states": self.pending["states"], "observations": result["observations"],
                            "reference_points_model": result["reference_points_model"],
                            "space_scale": self.manifest["space_scale"], "time_scale": self.manifest["time_scale"],
                            "model_origin": self.manifest["model_origin"],
                            "vehicle_size_m": self.manifest["vehicle_size_m"]}
                atomic_json(ROOT / "runtime/ros2/model_input_snapshot.json", snapshot)
                display_message = String()
                display_message.data = json.dumps(snapshot, allow_nan=False)
                self.input_display.publish(display_message)
                self.trace.write(json.dumps({"request": self.pending, "response": result,
                                             "commands": self.commands, "world_velocity_targets": self.world_targets}, allow_nan=False) + "\n")
                self.max_command_speed = max(self.max_command_speed, max(math.hypot(*v[:2]) for v in self.commands.values()))
            except Exception as error:
                self.fail("Inference failed: " + str(error))
                return
            self.future = None
        interval = self.manifest["control_interval_sim_s"]
        if self.last_reply_wall is not None and now - self.last_reply_wall > max(2.0, interval * 4):
            self.fail("Policy response watchdog expired")
            return
        # VMAS integrates a constant world velocity for this discrete interval.
        # Refresh body Twist on heartbeat instead of bending that velocity with yaw.
        for name in self.names:
            self.commands[name] = body_twist(self.world_targets[name], self.states[name][2])
        reason = self.guard()
        if reason:
            self.fail(reason)
            return
        if self.completed == self.controlled:
            self.reason, self.exit_requested = "all_routes_complete", True
            self.stop()
            return
        if self.future is None and (self.last_request_stamp is None or stamp - self.last_request_stamp >= interval):
            self.seq += 1
            self.pending = {"protocol": PROTOCOL, "session": self.session, "seq": self.seq, "stamp": stamp,
                            "states": {name: state[:] for name, state in self.states.items()},
                            "previous_commands": {name: command[:] for name, command in self.commands.items()}, "sent_wall": now}
            self.pending["previous_actions"] = {name: action[:] for name, action in self.previous_actions.items()}
            self.last_request_stamp = stamp
            self.future = self.io_pool.submit(self.exchange, self.pending)
        if self.last_reply_wall is not None:
            self.publish(self.commands)

    def finish(self):
        self.exit_requested = True
        self.reason = self.reason or "process_exit"
        started, last_publish = time.monotonic(), 0.0
        while time.monotonic() - started < 10:
            now = time.monotonic()
            if now - last_publish >= 0.05:
                self.stop()
                last_publish = now
            rclpy.spin_once(self, timeout_sec=0.01)
            if now - started > 0.5 and len(self.states) == len(self.names) and all(
                    math.hypot(*s[3:5]) < 0.01 and abs(s[5]) < 0.02 for s in self.states.values()):
                break
        self.status(force=True)
        self.connection.close()
        self.io_pool.shutdown(wait=True)
        self.stream.close()
        self.trace.close()
        self.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60, help="Bounded simulation seconds")
    parser.add_argument("--speed-limit", type=float, default=None, help="Defaults to the scene policy speed")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cars", nargs="+")
    parser.add_argument("--state-source", choices=("camera", "ground_truth"), default="camera")
    args = parser.parse_args()
    if not (0 < args.duration <= 600) or (args.speed_limit is not None and not 0 < args.speed_limit <= .5):
        parser.error("Duration must be in (0,600], speed limit in (0,0.5]")
    rclpy.init()
    node = PolicyBridge(args)
    try:
        while rclpy.ok() and not node.exit_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        if rclpy.ok():
            rclpy.shutdown()
    if node.fault:
        raise SystemExit(node.fault)


if __name__ == "__main__":
    main()
