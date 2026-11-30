#!/usr/bin/python3
"""Read-only live camera, ground-plane warp and exact policy-input dashboard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from rosgraph_msgs.msg import Clock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera_view import SceneView
from policy_contract import atomic_json, json_sha256


class CameraInputDisplay(Node):
    def __init__(self, args):
        super().__init__("sigmarl_camera_input_display")
        self.args = args
        self.metadata_path = ROOT / "generated/ros2/arena_metadata.json"
        self.metadata = json.loads(self.metadata_path.read_text())
        self.geometry = json.loads((ROOT / "generated/ros2/cpm_map.json").read_text())
        self.scene_hash = hashlib.sha256(self.metadata_path.read_bytes()).hexdigest()
        self.geometry_hash = json_sha256(self.geometry)
        self.metadata_mtime = self.metadata_path.stat().st_mtime_ns
        self.view = SceneView(self.metadata, self.geometry, args.size)
        self.images, self.infos, self.image_stamps = {}, {}, {}
        self.snapshot, self.manifest, self.clock = None, None, None
        self.status, self.snapshot_mtime = {}, None
        self.selected = self.view.names[0]
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for definition in self.metadata["camera_definitions"]:
            name = definition["name"]
            self.create_subscription(Image, f"/{name}/image_raw", lambda m, n=name: self.image(n, m), sensor_qos)
            self.create_subscription(CameraInfo, f"/{name}/camera_info", lambda m, n=name: self.info(n, m), sensor_qos)
        self.create_subscription(Clock, "/clock", self.on_clock, sensor_qos)
        self.create_subscription(String, "/policy_bridge/model_input", lambda m: self.accept_snapshot(json.loads(m.data)),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.frames, self.last_save = 0, 0.
        self.create_timer(1/args.fps, self.render)
        self.quit = False
        self.window = "SigMARL - Cameras | Bird's-eye | Actual model input"
        if not args.headless:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, min(args.size*3, 1720), 980)
        self.get_logger().info("Read-only display: Q/Esc closes; keys 1-4 select a vehicle's exact 32-D observation")

    def image(self, name, message):
        definition = next(c for c in self.metadata["camera_definitions"] if c["name"] == name)
        if message.header.frame_id != definition["frame"]:
            return
        buffer = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        if message.encoding in ("rgb8", "bgr8"):
            image = buffer[:, :message.width*3].reshape(message.height, message.width, 3)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if message.encoding == "rgb8" else image.copy()
        elif message.encoding == "mono8":
            image = cv2.cvtColor(buffer[:, :message.width], cv2.COLOR_GRAY2BGR)
        else:
            return
        self.images[name] = image
        self.image_stamps[name] = message.header.stamp.sec+message.header.stamp.nanosec*1e-9

    def info(self, name, message):
        definition = next(c for c in self.metadata["camera_definitions"] if c["name"] == name)
        if (message.header.frame_id == definition["frame"] and
                (message.width, message.height) == (definition["width"], definition["height_pixels"])):
            self.infos[name] = (list(message.k), list(message.d))

    def on_clock(self, message):
        self.clock = message.clock.sec+message.clock.nanosec*1e-9

    def accept_snapshot(self, snapshot):
        if snapshot["scene_sha256"] != self.scene_hash or snapshot["geometry_sha256"] != self.geometry_hash:
            return
        if set(snapshot["states"]) != set(self.view.names):
            return
        self.snapshot = snapshot

    def refresh_files(self):
        # Atomic files let the display recover the last exact input after the
        # short-lived policy endpoint exits. Never substitute spawn/true poses.
        modified = self.metadata_path.stat().st_mtime_ns
        if modified != self.metadata_mtime:
            self.metadata = json.loads(self.metadata_path.read_text())
            self.scene_hash = hashlib.sha256(self.metadata_path.read_bytes()).hexdigest()
            self.metadata_mtime = modified
            self.snapshot, self.snapshot_mtime = None, None
        runtime = ROOT / "runtime/ros2"
        try:
            self.status = json.loads((runtime / "policy_status.json").read_text())
            self.status["_recent"] = time.time()-(runtime / "policy_status.json").stat().st_mtime < 1
        except (FileNotFoundError, json.JSONDecodeError):
            self.status = {}
        try:
            mtime = (runtime / "model_input_snapshot.json").stat().st_mtime_ns
            if mtime != self.snapshot_mtime:
                self.accept_snapshot(json.loads((runtime / "model_input_snapshot.json").read_text()))
                self.snapshot_mtime = mtime
            manifest = json.loads((runtime / "policy_manifest.json").read_text())
            self.manifest = manifest if manifest["scene_sha256"] == self.scene_hash else None
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def render(self):
        self.refresh_files()
        active = (bool(self.snapshot) and self.status.get("enabled", False) and self.status.get("_recent", False)
                  and self.status.get("state_source") == self.snapshot["state_source"])
        reason = self.status.get("fault") or self.status.get("stop_reason")
        output = self.view.dashboard(self.images, self.infos, self.metadata["camera_definitions"], self.snapshot,
                                     self.manifest, self.selected, self.image_stamps, self.clock, active, reason)
        self.frames += 1
        if time.monotonic()-self.last_save > 1:
            self.args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.args.output.with_name(self.args.output.stem+".tmp.png")
            if not cv2.imwrite(str(temporary), output):
                raise RuntimeError("Unable to save camera display")
            os.replace(temporary, self.args.output)
            if active and self.snapshot:
                # Keep a live-policy example after a short run has stopped.
                live = self.args.output.with_name("camera_input_live.png")
                live_temporary = live.with_name("camera_input_live.tmp.png")
                if not cv2.imwrite(str(live_temporary), output):
                    raise RuntimeError("Unable to save live camera display")
                os.replace(live_temporary, live)
                atomic_json(live.with_suffix(".json"), self.snapshot)
            atomic_json(self.args.output.with_suffix(".json"),
                        {"frames": self.frames, "image_stamps": self.image_stamps, "clock": self.clock,
                         "model_input_seq": self.snapshot["seq"] if self.snapshot else None,
                         "model_input_stamp": self.snapshot["stamp"] if self.snapshot else None,
                         "state_source": self.snapshot["state_source"] if self.snapshot else None,
                         "policy_active": active, "selected": self.selected,
                         "vehicle_truth_subscriptions": []})
            self.last_save = time.monotonic()
        if not self.args.headless:
            cv2.imshow(self.window, output)
            key = cv2.waitKey(1) & 0xff
            # GTK does not implement WND_PROP_VISIBLE (always -1). AUTOSIZE
            # is supported by both GTK and Qt and detects a destroyed window.
            try:
                closed = cv2.getWindowProperty(self.window, cv2.WND_PROP_AUTOSIZE) < 0
            except cv2.error:
                closed = True
            if key in (27, ord('q')) or closed:
                self.get_logger().info(f"Display closed: key={key}, window_destroyed={closed}")
                self.quit = True
            if ord('1') <= key < ord('1')+len(self.view.names):
                self.selected = self.view.names[key-ord('1')]

    def finish(self):
        if not self.args.headless:
            cv2.destroyAllWindows()
        self.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Save previews without an X11 window")
    parser.add_argument("--duration", type=float, default=0, help="Wall seconds; 0 keeps the display open")
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--size", type=int, default=540, help="Pixels per column")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/ros2/camera_input_display.png")
    args = parser.parse_args()
    if not 400 <= args.size <= 800 or not 0 < args.fps <= 10 or args.duration < 0:
        parser.error("size must be 400..800, fps 0..10 and duration >= 0")
    if not args.headless and not os.environ.get("DISPLAY"):
        parser.error("No DISPLAY; use --headless or start Gazebo with gui")
    cv2.setNumThreads(1)
    rclpy.init()
    node = CameraInputDisplay(args)
    deadline = time.monotonic()+args.duration if args.duration else float("inf")
    try:
        while rclpy.ok() and not node.quit and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.02)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
