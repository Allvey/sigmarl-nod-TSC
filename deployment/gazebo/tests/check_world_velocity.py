#!/usr/bin/env python3
"""Bounded live ROS2/Gazebo check; run only in an isolated scaled-scene server."""
import argparse
import json
import math
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.metadata.read_text())
    assert config["actuator"]["world_velocity_commands"]
    rclpy.init()
    node = rclpy.create_node("check_uniform_scale_world_velocity")
    states = []
    def receive(msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        p, v = msg.pose.pose.position, msg.twist.twist
        states.append([msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                       p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z])
    subscription = node.create_subscription(Odometry, "/car_0/ground_truth", receive, qos_profile_sensor_data)
    publisher = node.create_publisher(Twist, "/car_0/" + config["interfaces"]["command_topic"], 1)
    deadline = time.monotonic() + 25
    while len(states) < 3 or publisher.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=.05)
        if time.monotonic() > deadline:
            raise TimeoutError("No Gazebo ground truth/controller")
    command = Twist()
    command.linear.x, command.linear.y, command.angular.z = .08, .04, .22
    initial_index = len(states)
    started = time.monotonic()
    while time.monotonic() - started < 1.8:
        publisher.publish(command)
        rclpy.spin_once(node, timeout_sec=.025)
    # Drop transition samples; verify a held world vector while heading changes.
    moving = states[initial_index + 4:-2]
    assert len(moving) > 10
    first, last = moving[0], moving[-1]
    elapsed = last[0] - first[0]
    error = max(abs(last[1] - first[1] - .08 * elapsed),
                abs(last[2] - first[2] - .04 * elapsed),
                abs(last[3] - first[3] - .22 * elapsed))
    measured_velocity_error = 0.
    for _, x, y, yaw, vx, vy, wz in moving:
        world_x = math.cos(yaw) * vx - math.sin(yaw) * vy
        world_y = math.sin(yaw) * vx + math.cos(yaw) * vy
        measured_velocity_error = max(measured_velocity_error, abs(world_x - .08), abs(world_y - .04), abs(wz - .22))
    assert error < .004, error
    assert measured_velocity_error < .004, measured_velocity_error
    # Stop sending; the wall-clock watchdog must bring measured velocity to 0.
    stopped_at = len(states)
    while time.monotonic() - started < 2.6:
        rclpy.spin_once(node, timeout_sec=.025)
    assert len(states) > stopped_at and math.hypot(*states[-1][4:6]) < 1e-4
    report = {"live_gazebo": True, "held_world_velocity": [.08, .04, .22],
              "measured_interval_s": elapsed, "pose_error_max_m_or_rad": error,
              "velocity_error_max_mps_or_radps": measured_velocity_error,
              "watchdog_stopped": True, "samples": len(moving)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    node.destroy_subscription(subscription)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
