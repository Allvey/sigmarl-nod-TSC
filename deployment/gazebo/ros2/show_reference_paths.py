#!/usr/bin/python3
"""Show the frozen worker's actual world-frame reference paths in Gazebo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy_contract import json_sha256

MODEL = "policy_reference_paths"
COLORS = ((0.05, 0.8, 1, 1), (1, 0.15, 0.65, 1), (0, 1, 0, 1), (0.7, 0.3, 1, 1))


def reference_model(manifest):
    """Only visual line segments: no collision geometry, sensors or controller."""
    sdf = ET.Element("sdf", version="1.6")
    model = ET.SubElement(sdf, "model", name=MODEL)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="paths")
    for (name, points), color in zip(manifest["reference_paths_world_m"].items(), COLORS):
        for i, (a, b) in enumerate(zip(points, points[1:])):
            if len(a) != 2 or len(b) != 2 or not all(math.isfinite(x) for x in a + b):
                raise ValueError("Invalid world-frame reference coordinates")
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 1e-8:
                continue
            visual = ET.SubElement(link, "visual", name=name + "_segment_" + str(i))
            ET.SubElement(visual, "pose").text = "%s %s 0.002 0 0 %s" % ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, math.atan2(dy, dx))
            ET.SubElement(ET.SubElement(ET.SubElement(visual, "geometry"), "box"), "size").text = "%s 0.012 0.001" % length
            material = ET.SubElement(visual, "material")
            for key in ("ambient", "diffuse", "emissive"):
                ET.SubElement(material, key).text = " ".join(map(str, color))
            ET.SubElement(visual, "cast_shadows").text = "false"
    return ET.tostring(sdf, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()
    xml = None
    if not args.clear:
        metadata_path = ROOT / "generated/ros2/arena_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        if metadata["map"].get("marking_style") == "sparse_junction":
            raise ValueError("Sparse junction keeps reference paths out of camera images. Use camera-view; references --clear remains available.")
        manifest = json.loads((ROOT / "runtime/ros2/policy_manifest.json").read_text())
        geometry = json.loads((ROOT / "generated/ros2/cpm_map.json").read_text())
        if hashlib.sha256(metadata_path.read_bytes()).hexdigest() != manifest["scene_sha256"] or json_sha256(geometry) != manifest["geometry_sha256"]:
            raise ValueError("Reference display and running policy scene do not match")
        xml = reference_model(manifest)
    import rclpy
    from gazebo_msgs.srv import DeleteEntity, SpawnEntity
    rclpy.init()
    node = rclpy.create_node("policy_reference_display")
    def call(service, kind, request):
        client = node.create_client(kind, service)
        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("Gazebo service unavailable: " + service)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        if not future.done():
            raise RuntimeError("Gazebo reference display timed out")
        return future.result()
    try:
        request = DeleteEntity.Request()
        request.name = MODEL
        call("/delete_entity", DeleteEntity, request)
        if xml is not None:
            request = SpawnEntity.Request()
            request.name, request.xml = MODEL, xml
            request.initial_pose.orientation.w = 1.0
            response = call("/spawn_entity", SpawnEntity, request)
            if not response.success:
                raise RuntimeError(response.status_message)
            print("Actual policy references: " + ", ".join(
                name + "=" + color for name, color in zip(manifest["reference_paths_world_m"], ("cyan", "magenta", "lime", "violet"))))
        else:
            print("Policy reference display cleared")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
