"""Check the display's coordinate transforms and exact-input provenance."""
import copy
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from camera_localization import CalibratedCamera
from camera_setup import definitions
from camera_view import SceneView, native_states
from configuration import load_config
from cpm_map import prepare


@pytest.fixture
def scene():
    metadata, geometry = prepare(load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json"))
    metadata["camera_definitions"] = definitions(metadata)
    return metadata, geometry


def snapshot(metadata):
    names = [c["name"] for c in metadata["cars"]]
    states = {name: [-.7+i*.4, -.2+i*.2, .3, .2, -.03, .1] for i, name in enumerate(names)}
    return {"states": states, "space_scale": 3., "time_scale": 6., "model_origin": [2.25, 2.],
            "vehicle_size_m": [.302, .26], "state_source": "camera", "seq": 7, "stamp": 12.,
            "observations": {name: list(np.linspace(-1., 1., 32)) for name in names},
            "reference_points_model": {name: [[2.25, 2.], [2.3, 2.]] for name in names}}


def test_native_state_display_matches_worker_units(scene):
    data = snapshot(scene[0])
    data["states"]["car_0"] = [1.5, -1.5, math.pi/2, .2, .1, -.3]
    result = native_states(data)["car_0"]
    np.testing.assert_allclose(result, [2.75, 1.5, math.pi/2, -.2, .4, -1.8], atol=1e-12)


def test_warp_reprojects_actual_ground_pixels_to_map_locations(scene):
    metadata, geometry = scene
    view = SceneView(metadata, geometry, size=400)
    images, infos = {}, {}
    world = np.array([[.6, -.5, 0.], [-.5, .6, 0.]])
    colors = [(20, 20, 240), (20, 240, 20)]
    for definition in metadata["camera_definitions"]:
        f = definition["width"]/(2*math.tan(definition["horizontal_fov"]/2))
        matrix = np.array([[f, 0, definition["width"]/2], [0, f, definition["height_pixels"]/2], [0, 0, 1.]])
        camera = CalibratedCamera(definition, matrix, np.zeros(5))
        image = np.zeros((definition["height_pixels"], definition["width"], 3), np.uint8)
        for pixel, color in zip(camera.project(world), colors):
            cv2.circle(image, tuple(pixel.round().astype(int)), 15, color, -1)
        images[definition["name"]] = image
        infos[definition["name"]] = (matrix.ravel().tolist(), [0.]*5)
    warped = view.birdseye(images, infos, metadata["camera_definitions"])
    for pixel, color in zip(view.pixels(world[:, :2]), colors):
        np.testing.assert_allclose(warped[pixel[1], pixel[0]], color, atol=2)


def test_model_input_schematic_never_uses_spawn_poses(scene):
    metadata, geometry = scene
    data = snapshot(metadata)
    view = SceneView(metadata, geometry, 400)
    original = view.schematic(data, None, "car_0")
    poisoned = copy.deepcopy(metadata)
    for car in poisoned["cars"]:
        car.update(x=99., y=-99., yaw=2.)
    other = SceneView(poisoned, geometry, 400).schematic(data, None, "car_0")
    np.testing.assert_array_equal(original, other)
    # Moving only the actually supplied input moves its displayed vehicle.
    changed = copy.deepcopy(data)
    changed["states"]["car_0"][0] += 1.
    assert np.count_nonzero(original != view.schematic(changed, None, "car_0")) > 100


@pytest.mark.parametrize("size", [400, 540, 800])
def test_three_panels_fit_full_camera_images_and_observations(scene, size):
    metadata, geometry = scene
    images = {c["name"]: np.zeros((480, 640, 3), np.uint8) for c in metadata["camera_definitions"]}
    view = SceneView(metadata, geometry, size)
    output = view.dashboard(images, {}, metadata["camera_definitions"], snapshot(metadata), selected="car_3", clock=12.1)
    assert output.shape[1] == size*3 and output.shape[0] >= size+370
    assert output.dtype == np.uint8
