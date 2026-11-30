"""Single-camera four-corner-Tag and route visibility at fixed 2.5m height."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from camera_localization import CalibratedCamera
from camera_setup import definitions
from configuration import load_config
from cpm_map import prepare, read_map
from cpm_road import CPMRoad
from policy_contract import footprint


def scene():
    return prepare(load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop_4m_single.json"))


def camera(config):
    definition, = definitions(config)
    focal = definition["width"]/(2*math.tan(definition["horizontal_fov"]/2))
    k = [[focal, 0, definition["width"]/2], [0, focal, definition["height_pixels"]/2], [0, 0, 1]]
    return CalibratedCamera(definition, k, np.zeros(5))


def margin(pixels, definition):
    return min(pixels[:, 0].min(), pixels[:, 1].min(),
               (definition["width"]-1-pixels[:, 0]).min(),
               (definition["height_pixels"]-1-pixels[:, 1]).min())


def test_four_meter_crop_retains_scale_and_valid_random_spawns():
    config, geometry = scene()
    assert config["arena_size"] == [4., 4.]
    assert geometry["crop_bounds"] == [-2., 2., -2., 2.]
    assert config["lane_width"] == pytest.approx(.45)
    assert geometry["lanelets"] == read_map(3.)["lanelets"]
    assert config["camera"]["height"] == 2.5
    assert config["camera"]["horizontal_fov"] == 1.455759306  # No wider simulated lens.
    assert len(config["cameras"]) == 1
    assert not config["map"]["show_policy_references"]
    assert {(t["x"], t["y"]) for t in config["ground_tags"]} == {(x, y) for x in (-1.75, 1.75) for y in (-1.75, 1.75)}
    road = CPMRoad(geometry)
    for car in config["cars"]:
        assert road.violating_point(footprint([car["x"], car["y"], car["yaw"]], .302, .26)) is None


def test_single_camera_sees_full_ground_tags_and_entire_four_meter_floor():
    config, _ = scene()
    cam = camera(config)
    for tag in config["ground_tags"]:
        # Quiet zone included; checking the Tag centre alone is insufficient.
        half = tag["size"]*1.25/2
        world = [[tag["x"]+dx, tag["y"]+dy, .0008] for dx, dy in
                 [(-half, half), (half, half), (half, -half), (-half, -half)]]
        pixels = cam.project(world)
        assert margin(pixels, cam.definition) > 180
        black_side = np.linalg.norm(np.roll(pixels, -1, axis=0)-pixels, axis=1)*.8
        assert black_side.min() > 35
    pixels = cam.project([[-2, -2, 0.], [2, -2, 0.], [2, 2, 0.], [-2, 2, 0.]])
    assert margin(pixels, cam.definition) > 80


def test_complete_vehicle_tags_fit_on_all_intersection_routes():
    config, geometry = scene()
    cam = camera(config)
    for route in geometry["active_routes"]["intersection"]:
        points = np.array(route["center_line"])
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        arc = np.r_[0, lengths.cumsum()]
        for distance in np.arange(.25, arc[-1]-.25, .04):
            i = min(np.searchsorted(arc, distance, side="right")-1, len(lengths)-1)
            direction = delta[i]/lengths[i]
            centre = points[i]+(distance-arc[i])*direction
            transform = np.array([[direction[0], direction[1]], [-direction[1], direction[0]]])
            xy = np.array([[-.125, .125], [.125, .125], [.125, -.125], [-.125, -.125]])@transform+centre
            pixels = cam.project(np.c_[xy, np.full(4, .35)])
            assert margin(pixels, cam.definition) > 20
            assert (np.linalg.norm(np.roll(pixels, -1, axis=0)-pixels, axis=1)*.8).min() > 30
