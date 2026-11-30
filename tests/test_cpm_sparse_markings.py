"""Sparse paint changes camera appearance, not canonical policy geometry."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from configuration import load_config
from cpm_map import prepare, write_mesh
from cpm_markings import canonical_markings, physical_markings, road_perimeter
from cpm_road import CPMRoad
from generate_world import generate
from policy_contract import json_sha256


def scene():
    return prepare(load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json"))


def test_sparse_paint_preserves_yellow_and_canonical_geometry():
    config, geometry = scene()
    before = json_sha256(geometry)
    markings = physical_markings(geometry, config["map"])
    assert json_sha256(geometry) == before
    original = [m for m in canonical_markings(geometry) if m["style"] == "dashed"]
    yellow = [{k: v for k, v in m.items() if k != "role"} for m in markings if m["style"] == "dashed"]
    assert yellow == original
    assert not config["map"]["show_policy_references"]
    road = CPMRoad(geometry)
    for m in markings:
        if m["style"] != "solid":
            continue
        assert m["role"] in ("road_perimeter", "approach_divider")
        points = np.array(m["points"])
        a, b = points
        if m["role"] == "approach_divider":
            assert np.max(np.abs(points), axis=1).min() >= 1.25-1e-7
        if m["role"] == "road_perimeter":
            direction = b-a
            normal = np.array([-direction[1], direction[0]])/np.linalg.norm(direction)*1e-4
            middle = (a+b)/2
            assert road.contains(middle+normal) != road.contains(middle-normal)
            # No closing bar across rectangular field exits.
            assert not any(abs(a[i]-limit) < 1e-8 and abs(b[i]-limit) < 1e-8
                           for i, limit in ((0, -2.5), (0, 2.5), (1, -2.5), (1, 2.5)))


def test_union_perimeter_splits_partly_hidden_edges():
    geometry = {"crop_bounds": [-.5, 2.5, -1.5, 2.5], "lanelets": [
        {"left_boundary": [[0, 1], [2, 1]], "right_boundary": [[0, 0], [2, 0]]},
        {"left_boundary": [[1, -1], [1, 2]], "right_boundary": [[1.5, -1], [1.5, 2]]},
    ]}
    edges = road_perimeter(geometry)
    assert sum(np.linalg.norm(np.subtract(*edge["points"])) for edge in edges) == pytest.approx(10.)
    for edge in edges:
        midpoint = np.mean(edge["points"], axis=0)
        assert not (1 < midpoint[0] < 1.5 and 0 < midpoint[1] < 1)


def group_triangles(path, group):
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    mesh = ET.parse(path).find("c:library_geometries/c:geometry/c:mesh", ns)
    positions = np.fromstring(mesh.find("c:source[@id='positions']/c:float_array", ns).text, sep=" ").reshape(-1, 3)
    indices = np.fromstring(mesh.find("c:triangles[@material='%s']/c:p" % group, ns).text,
                            sep=" ", dtype=int).reshape(-1, 2)[:, 0]
    return positions[indices].reshape(-1, 3, 3)


def test_export_changes_only_solid_paint(tmp_path):
    config, geometry = scene()
    old_options = dict(config["map"], marking_style="canonical")
    old, new = tmp_path / "old.dae", tmp_path / "new.dae"
    old_counts = write_mesh(geometry, old_options, old)
    new_counts = write_mesh(geometry, config["map"], new)
    for group in ("road", "dashed"):
        np.testing.assert_array_equal(group_triangles(old, group), group_triangles(new, group))
    assert new_counts["solid"] < old_counts["solid"]
    assert new_counts["road"] == old_counts["road"] and new_counts["dashed"] == old_counts["dashed"]


def test_world_exports_physical_paint_separately_from_routing(tmp_path):
    config = load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_camera_crop.json")
    config["robot_type"] = "vmas_box"  # Avoid vendor CAD for a paint export check.
    generate(config, tmp_path)
    metadata = json.loads((tmp_path / "arena_metadata.json").read_text())
    geometry = json.loads((tmp_path / "cpm_map.json").read_text())
    assert metadata["map"]["marking_style"] == "sparse_junction"
    assert metadata["physical_markings"] == physical_markings(geometry, metadata["map"])
    assert "markings" not in geometry and len(geometry["lanelets"]) == 104
    expected_config, expected = scene()
    assert geometry["routes"] == expected["routes"]
    assert geometry["lanelets"] == expected["lanelets"]


def test_sparse_paint_rejects_invalid_config():
    config, geometry = scene()
    with pytest.raises(ValueError, match="endpoint"):
        physical_markings(geometry, dict(config["map"], divider_end_m=3.))
    with pytest.raises(ValueError, match="cropped"):
        physical_markings({k: v for k, v in geometry.items() if k != "crop_bounds"}, config["map"])
