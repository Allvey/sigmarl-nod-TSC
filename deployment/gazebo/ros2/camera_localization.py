#!/usr/bin/python3
"""Image-only vehicle odometry. No vehicle truth/odom/command subscriptions."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import SetBool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera_localization import CalibratedCamera, ImageTrack, fuse_poses, synchronize_states
from policy_contract import atomic_json
from tag_detection import detect_tags


def stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


class CameraLocalization(Node):
    def __init__(self):
        super().__init__("sigmarl_camera_localization")
        config = json.loads((ROOT / "generated/ros2/arena_metadata.json").read_text())
        self.cameras = config["camera_definitions"]
        # Deliberately copy identities only: spawn poses cannot enter localization.
        self.identities = {c["tag_id"]: c["name"] for c in config["cars"]}
        self.size, self.height = config["vehicle"]["tag_size"], config["vehicle"]["tag_height"]
        self.tracks = {name: ImageTrack() for name in self.identities.values()}
        self.histories = {name: deque(maxlen=20) for name in self.identities.values()}
        self.published_stamp = -1.
        self.publishers_by_car = {name: self.create_publisher(Odometry, f"/{name}/camera_odometry", 1)
                                  for name in self.identities.values()}
        self.images, self.infos, self.received = {}, {}, {}
        self.clock = None
        self.last_poses = {}
        self.last_seen = {}
        self.processed_stamps = {}
        self.enabled, self.future = True, None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stats = {"state_source": "camera", "calibration": "known Gazebo CameraInfo + optical extrinsics",
                      "vehicle_truth_subscriptions": [], "frames": 0, "published": {}, "states": {}, "errors": []}
        self.last_status = 0.
        self.trace = (ROOT / "runtime/ros2/camera_trace.jsonl").open("w", buffering=1)
        self.create_subscription(Clock, "/clock", self.on_clock,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        for camera in self.cameras:
            name = camera["name"]
            self.create_subscription(Image, f"/{name}/image_raw", lambda m, n=name: self.on_image(n, m), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, f"/{name}/camera_info", lambda m, n=name: self.infos.update({n: m}), qos_profile_sensor_data)
        self.create_service(SetBool, "/camera_localization/set_enabled", self.set_enabled)
        self.create_timer(.01, self.tick)

    def on_clock(self, message):
        self.clock = message.clock.sec + message.clock.nanosec * 1e-9

    def on_image(self, name, message):
        self.images[name] = message
        self.received[name] = time.monotonic()

    def set_enabled(self, request, response):
        response.success = not request.data
        response.message = "Camera localization stopped" if not request.data else "Start a new camera process"
        if not request.data:
            self.enabled = False
        return response

    def detect(self, images, infos, previous):
        observations = {name: [] for name in self.identities.values()}
        views, errors = {}, []
        started = time.monotonic()
        for definition in self.cameras:
            name = definition["name"]
            if name not in images:
                continue
            source, info = images[name], infos[name]
            if (source.header.frame_id != definition["frame"] or info.header.frame_id != definition["frame"] or
                    (source.width, source.height) != (info.width, info.height) or
                    (source.width, source.height) != (definition["width"], definition["height_pixels"]) or
                    info.distortion_model not in ("plumb_bob", "rational_polynomial", "")):
                raise ValueError("Inconsistent camera frames, dimensions or distortion model: " + name)
            image = np.frombuffer(source.data, np.uint8).reshape(source.height, source.step)
            if source.encoding in ("rgb8", "bgr8"):
                image = image[:, :source.width * 3].reshape(source.height, source.width, 3)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY if source.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)
            elif source.encoding == "mono8":
                image = image[:, :source.width]
            else:
                raise ValueError("Unsupported image encoding: " + source.encoding)
            camera = CalibratedCamera(definition, info.k, info.d)
            if len(previous) != len(self.identities):
                corners, ids = detect_tags(image, scales=(1.,))
            else:
                # Search ROIs come only from previous image detections. No pose
                # is published without decoding its Tag again in this frame.
                found = {}
                for tag, name_car in self.identities.items():
                    x, y, _ = previous[name_car]
                    pixels = camera.project([[x+dx, y+dy, self.height] for dx, dy in
                                             [(-.30, -.30), (.30, -.30), (.30, .30), (-.30, .30)]])
                    lo = np.maximum(np.floor(pixels.min(0)).astype(int), [0, 0])
                    hi = np.minimum(np.ceil(pixels.max(0)).astype(int), [source.width, source.height])
                    if (hi-lo).min() < 16:
                        continue
                    roi_corners, roi_ids = detect_tags(image[lo[1]:hi[1], lo[0]:hi[0]], scales=(1.,))
                    if roi_ids is not None:
                        for marker, decoded in zip(roi_corners, roi_ids.flatten()):
                            if int(decoded) == tag:
                                found[tag] = marker + lo.astype(np.float32)
                ids = np.array(sorted(found), dtype=np.int32).reshape(-1, 1)
                corners = [found[int(i)] for i in ids.flatten()]
            views[name] = [] if ids is None else [int(i) for i in ids.flatten()]
            if ids is not None:
                for tag, pixels in zip(ids.flatten(), corners):
                    if int(tag) not in self.identities:
                        continue
                    try:
                        observation = camera.tag_pose(pixels, self.size, self.height)
                        observation["stamp"] = stamp(source)
                        observations[self.identities[int(tag)]].append(observation)
                    except ValueError as error:
                        errors.append(f"{name}/Tag{tag}: {error}")
        poses = {}
        for name, obs in observations.items():
            if not obs:
                continue
            newest = max(o["stamp"] for o in obs)
            # Renderers need not expose both cameras at the same instant. Only
            # fuse simultaneous views; otherwise use the freshest actual image.
            pose = fuse_poses([o for o in obs if abs(o["stamp"]-newest) < 1e-6])
            if pose is not None:
                poses[name] = {"pose": pose, "stamp": newest}
        return {"poses": poses,
                "views": views, "errors": errors, "processing_ms": (time.monotonic()-started)*1000}

    def tick(self):
        now = time.monotonic()
        if self.future is not None and self.future.done():
            if self.clock is not None and self.clock < self.pending_stamp and now-self.pending_wall < .1:
                return
            try:
                result = self.future.result()
                age = None if self.clock is None else self.clock - self.pending_stamp
                self.stats.update({k: v for k, v in result.items() if k != "poses"})
                self.stats.update(image_stamp=self.pending_stamp, image_age_sim_s=age)
                # Reject delayed results, even if the detector/node is still alive.
                if age is not None and -.02 <= age <= .25 and now-self.pending_wall <= .35:
                    for name, observation in result["poses"].items():
                        pose, image_stamp = observation["pose"], observation["stamp"]
                        if self.clock-image_stamp > .25 or image_stamp <= self.last_seen.get(name, -1):
                            continue
                        self.last_poses[name] = pose
                        self.last_seen[name] = image_stamp
                        state = self.tracks[name].update(image_stamp, pose)
                        if state is None:
                            continue
                        history = self.histories[name]
                        if history and image_stamp-history[-1][0] > .35:
                            history.clear()
                        history.append((image_stamp, state))
                    synchronized = synchronize_states(self.histories)
                    if synchronized is not None:
                        image_stamp, states = synchronized
                        if image_stamp > self.published_stamp and self.clock-image_stamp <= .25:
                            self.publish_states(image_stamp, states)
                else:
                    self.last_poses.clear()
                    self.stats["errors"] = ["Stale camera result rejected"]
                self.stats["frames"] += 1
            except Exception as error:
                self.stats["errors"] = [str(error)]
                self.get_logger().error(str(error))
            self.future = None
        if now-self.last_status > .25:
            self.stats["enabled"] = self.enabled
            self.stats["last_observed_stamps"] = dict(self.last_seen)
            self.stats["published_stamp"] = self.published_stamp
            atomic_json(ROOT / "runtime/ros2/camera_status.json", self.stats)
            self.last_status = now
        if self.future is not None or self.clock is None:
            return
        images = {n: m for n, m in self.images.items() if n in self.infos and
                  stamp(m) > self.processed_stamps.get(n, -1) and
                  -.02 <= self.clock-stamp(m) <= .15 and now-self.received[n] <= .2}
        if not images:
            return
        self.pending_stamp = min(stamp(m) for m in images.values())
        self.processed_stamps.update({n: stamp(m) for n, m in images.items()})
        self.pending_wall = now
        previous = {n: p for n, p in self.last_poses.items() if self.clock-self.last_seen[n] < .35}
        self.future = self.pool.submit(self.detect, images, dict(self.infos), previous)

    def publish_states(self, image_stamp, states):
        self.published_stamp = image_stamp
        for name, state in states.items():
            msg = Odometry()
            msg.header.stamp = Time(nanoseconds=round(image_stamp*1e9)).to_msg()
            msg.header.frame_id, msg.child_frame_id = "map", name + "/base_footprint"
            msg.pose.pose.position.x, msg.pose.pose.position.y = state[:2]
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(state[2]/2), math.cos(state[2]/2)
            msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z = state[3:]
            self.publishers_by_car[name].publish(msg)
            self.stats["states"][name] = state
            self.stats["published"][name] = self.stats["published"].get(name, 0)+1
            self.trace.write(json.dumps({"car": name, "stamp": image_stamp, "state": state,
                                         "age_sim_s": self.clock-image_stamp})+"\n")

    def finish(self):
        self.enabled = False
        self.pool.shutdown(wait=True)
        self.stats["enabled"] = False
        atomic_json(ROOT / "runtime/ros2/camera_status.json", self.stats)
        self.trace.close()
        self.destroy_node()


def stop():
    node = Node("sigmarl_stop_camera_localization")
    client = node.create_client(SetBool, "/camera_localization/set_enabled")
    try:
        if client.wait_for_service(timeout_sec=2):
            request = SetBool.Request()
            request.data = False
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=3)
            if not future.done() or not future.result().success:
                raise RuntimeError("Camera stop service did not acknowledge")
    finally:
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--max-wall", type=float, default=600)
    args = parser.parse_args()
    rclpy.init()
    if args.stop:
        stop()
        rclpy.shutdown()
        return
    lock = (ROOT / "runtime/ros2/camera_localization.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cv2.setNumThreads(1)
    node = CameraLocalization()
    deadline = time.monotonic() + args.max_wall
    try:
        while rclpy.ok() and node.enabled and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
