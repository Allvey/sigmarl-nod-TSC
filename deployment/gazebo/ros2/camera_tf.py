#!/usr/bin/python3
"""Publish each simulated camera's actual optical frame, including tilt."""
import json
from pathlib import Path
import rclpy
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster


def main():
    config = json.loads((Path(__file__).resolve().parents[1] / "generated/ros2/arena_metadata.json").read_text())
    rclpy.init()
    node = rclpy.create_node("simulated_camera_frames")
    broadcaster = StaticTransformBroadcaster(node)
    transforms = []
    for camera in config["camera_definitions"]:
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "map", camera["frame"]
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, camera["optical_pose"]["xyz"])
        q = camera["optical_pose"]["quaternion_xyzw"]
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = map(float, q)
        transforms.append(t)
    broadcaster.sendTransform(transforms)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
