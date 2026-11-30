"""Camera geometry/velocity tests independent of ROS and Gazebo truth."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from camera_setup import definitions
from camera_localization import CalibratedCamera, ImageTrack, fuse_poses, synchronize_states, wrap
from configuration import load_config
from tag_detection import detect_tags


def cameras():
    config = load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json")
    result = []
    for definition in definitions(config):
        f = definition["width"] / (2 * math.tan(definition["horizontal_fov"]/2))
        k = [[f, 0, definition["width"]/2], [0, f, definition["height_pixels"]/2], [0, 0, 1]]
        result.append(CalibratedCamera(definition, k, np.zeros(5)))
    return result


def square(x, y, yaw, height=.35):
    local = np.array([[-.1, .1], [.1, .1], [.1, -.1], [-.1, -.1]])
    c, s = math.cos(yaw), math.sin(yaw)
    xy = local @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.column_stack((xy, np.full(4, height)))


@pytest.mark.parametrize("yaw", [0., .9, -2., math.pi-.01])
def test_oblique_projection_recovers_pose_at_roof_height(yaw):
    for camera in cameras():
        pixels = camera.project(square(.4, -.2, yaw))
        observation = camera.tag_pose(pixels, .2, .35)
        np.testing.assert_allclose(observation["pose"][:2], [.4, -.2], atol=1e-12)
        assert abs(wrap(observation["pose"][2]-yaw)) < 1e-12
        # Using the ground plane for a roof marker introduces a large bias.
        wrong = camera.onto_plane(pixels, 0).mean(0)
        assert np.linalg.norm(wrong[:2]-[.4, -.2]) > .2


def test_decoded_bitmap_corner_order_matches_vehicle_heading():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = (cv2.aruco.generateImageMarker(dictionary, 10, 200) if hasattr(cv2.aruco, "generateImageMarker")
              else cv2.aruco.drawMarker(dictionary, 10, 200))
    for camera in cameras():
        for yaw in (-2.8, -.3, 1.4, 3.1):
            destination = camera.project(square(.1, .2, yaw)).astype(np.float32)
            transform = cv2.getPerspectiveTransform(np.array([[0, 0], [200, 0], [200, 200], [0, 200]], np.float32), destination)
            frame = cv2.warpPerspective(marker, transform, (2592, 1944), borderValue=255)
            corners, ids = detect_tags(frame, scales=(1.,))
            assert ids.flatten().tolist() == [10]
            pose = camera.tag_pose(corners[0], .2, .35)["pose"]
            assert np.linalg.norm(np.array(pose[:2])-[.1, .2]) < .004
            assert abs(wrap(pose[2]-yaw)) < .015


def test_camera_fusion_wraps_heading_and_rejects_disagreement():
    a = {"pose": [0, 0, math.pi-.01], "weight": 1}
    b = {"pose": [.002, 0, -math.pi+.01], "weight": 1}
    assert abs(abs(fuse_poses([a, b])[2])-math.pi) < 1e-8
    assert fuse_poses([a, dict(b, pose=[.2, 0, 0])]) is None
    assert fuse_poses([]) is None


def test_velocity_comes_from_images_in_body_frame_with_wrap_and_gaps():
    track = ImageTrack()
    for t in np.arange(0., .61, 1/15):
        yaw = math.pi-.03+.1*t
        state = track.update(float(t), [.2*t, -.1*t, wrap(yaw)])
    c, s = math.cos(yaw), math.sin(yaw)
    np.testing.assert_allclose(state[3:], [c*.2-s*.1, -s*.2-c*.1, .1], atol=1e-10)
    assert track.update(float(t), [0, 0, 0]) is None  # duplicate timestamp
    assert track.update(float(t+.067), [2, 0, 0]) is None  # impossible teleport
    assert track.update(2., [0, 0, 0]) is None  # reacquisition warms up velocity again
    assert track.update(2.067, [0, 0, 0]) is None
    assert track.update(2.134, [0, 0, 0])[3:] == [0, 0, 0]


def test_bad_tag_geometry_is_rejected():
    camera = cameras()[0]
    pixels = camera.project(square(0, 0, 0))
    pixels[0] += [80, 40]
    with pytest.raises(ValueError, match="inconsistent"):
        camera.tag_pose(pixels, .2, .35)
    with pytest.raises(ValueError, match="border"):
        camera.tag_pose(np.array([[0, 0], [10, 0], [10, 10], [0, 10]]), .2, .35)


def test_async_views_interpolate_to_common_time_without_extrapolation():
    histories = {
        "a": [(1., [0, 0, math.pi-.1, .2, 0, 0]), (1.2, [.04, 0, -math.pi+.1, .2, 0, 0])],
        "b": [(1.05, [1, 0, 0, 0, 0, 0]), (1.1, [1, 0, 0, 0, 0, 0])],
    }
    stamp, states = synchronize_states(histories)
    assert stamp == 1.1
    assert states["a"][0] == pytest.approx(.02)
    assert abs(abs(states["a"][2])-math.pi) < 1e-8
    assert synchronize_states(dict(histories, b=[])) is None
    assert synchronize_states(dict(histories, b=[(.8, [0]*6)])) is None
    assert synchronize_states(dict(histories, b=[(1.4, [0]*6)])) is None
