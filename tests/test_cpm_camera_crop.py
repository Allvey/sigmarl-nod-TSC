"""Cropping preserves physical scale and the old policy's native geometry."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from configuration import load_config
from cpm_map import prepare, read_map, write_mesh
from cpm_crop import clip_line
from cpm_road import CPMRoad
from policy_contract import footprint
from camera_setup import definitions


def scene():
    return prepare(load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json"))


def test_crop_mesh_routes_and_spawns_stay_in_five_meter_arena(tmp_path):
    import xml.etree.ElementTree as ET
    config, geometry = scene()
    original = read_map(3.)
    assert config["arena_size"] == [5., 5.]
    assert config["lane_width"] == pytest.approx(.45)
    assert config["vehicle"]["length"] == .302
    assert geometry["lanelets"] == original["lanelets"]
    assert geometry["routes"] == original["routes"]
    for path in geometry["active_routes"]["intersection"]:
        points = np.array(path["center_line"])
        assert len(points) >= 2 and (np.abs(points) <= 2.5 + 1e-8).all()
        assert np.max(np.abs(points[0])) == pytest.approx(2.5)
        assert np.max(np.abs(points[-1])) == pytest.approx(2.5)
    road = CPMRoad(geometry)
    for c in config["cars"]:
        assert road.violating_point(footprint([c["x"], c["y"], c["yaw"]], .302, .26)) is None
        assert max(abs(c["x"]), abs(c["y"])) < 2.5
    assert not road.contains([3., 0])  # Paved in the original, outside this crop.
    path = tmp_path / "road.dae"
    assert all(n > 0 for n in write_mesh(geometry, config["map"], path).values())
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    source = ET.parse(path).find('.//c:source[@id="positions"]/c:float_array', ns)
    vertices = np.fromstring(source.text, sep=" ").reshape(-1, 3)
    assert (np.abs(vertices[:, :2]) <= 2.5 + 1e-8).all()


def test_tilted_camera_optical_axis_points_to_target_and_height_is_physical():
    config, _ = scene()
    cameras = definitions(config)
    assert len(cameras) == 2
    for c in cameras:
        assert c["height"] == 2.5
        position = np.array(c["optical_pose"]["xyz"])
        x, y, z, w = c["optical_pose"]["quaternion_xyzw"]
        axis = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
        expected = np.array(c["target"]) - position
        np.testing.assert_allclose(axis, expected / np.linalg.norm(expected), atol=1e-12)
    legacy = definitions(load_config(ROOT / 'deployment/gazebo/config/vmas_cpm_mixed.json'))[0]
    np.testing.assert_allclose(np.abs(legacy["optical_pose"]["quaternion_xyzw"]), [1, 0, 0, 0], atol=1e-12)


def test_frozen_cpm_policy_runs_on_cropped_execution_paths():
    from policy_worker import ExternalPolicy
    model = ROOT / "checkpoints/nod_error_scale_repeat/seed5080868027432654403/02_control"
    if not model.is_dir():
        pytest.skip("Original CPM checkpoint required")
    config, geometry = scene()
    policy = ExternalPolicy(model, config, geometry)
    try:
        request = {"protocol": 2, "session": "crop-check", "seq": 1, "stamp": 1.,
                   "states": {c["name"]: [c["x"], c["y"], c["yaw"], 0, 0, 0] for c in config["cars"]},
                   "previous_actions": {c["name"]: [0, 0] for c in config["cars"]}}
        result = policy.infer(request)
        assert result["observation_shape"] == [1, 4, 32]
        assert policy.manifest["time_scale"] == 6.
        for path in policy.manifest["reference_paths_world_m"].values():
            assert (np.abs(path) <= 2.5 + 1e-8).all()
        assert policy.manifest["crop_bounds"] == [-2.5, 2.5, -2.5, 2.5]
    finally:
        policy.env.close()


def test_os05a10_visible_body_is_aligned_with_sensor_without_occluding_it(tmp_path):
    import xml.etree.ElementTree as ET
    from generate_world import generate
    config = load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json")
    # No CAD dependency is needed to check camera construction.
    config["robot_type"] = "vmas_box"
    path = generate(config, tmp_path)
    world = ET.parse(path).find("world")
    metadata = json.loads((tmp_path / "arena_metadata.json").read_text())
    for camera in metadata["camera_definitions"]:
        model = world.find("model[@name='%s']" % camera["model_name"])
        assert model is not None and model.findtext("static") == "true"
        np.testing.assert_allclose(np.fromstring(model.findtext("pose"), sep=" "), camera["gazebo_pose"], atol=1e-8)
        assert model.findtext("link/sensor/pose") == "0 0 0 0 0 0"
        assert model.findtext("link/sensor/plugin/camera_name") == camera["name"]
        assert model.findtext("link/sensor/plugin/frame_name") == camera["frame"]
        link = model.find("link")
        pcb = link.find("visual[@name='pcb_25mm']")
        np.testing.assert_allclose(np.fromstring(pcb.findtext("geometry/box/size"), sep=" "), [.0016, .025, .025])
        assert link.find("visual[@name='lens_glass']") is not None
        assert link.find("visual[@name='usb_type_c_shell']") is not None
        assert not link.findall("collision")
        # All visual centres are behind the +X looking aperture. Keep nearby
        # body geometry out of the image rather than moving the sensor away.
        assert all(float(v.findtext("pose").split()[0]) < 0 for v in link.findall("visual"))
