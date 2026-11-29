"""The Gazebo debug overlay displays world-frame worker paths, without contacts."""
import importlib.util
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("reference_display", ROOT / "ros2/show_reference_paths.py")
display = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display)


class ReferenceDisplayTest(unittest.TestCase):
    def test_widened_straight_path_is_drawn_at_new_lane_center(self):
        xml = display.reference_model({"reference_paths_world_m": {"car_2": [[-2.5, -.3375], [2.5, -.3375]]}})
        model = ET.fromstring(xml)
        self.assertFalse(model.findall(".//collision"))
        self.assertFalse(model.findall(".//sensor"))
        self.assertFalse(model.findall(".//plugin"))
        position = list(map(float, model.findtext(".//visual/pose").split()))
        self.assertEqual(position[:2], [0, -.3375])
        self.assertEqual(float(model.findtext(".//visual/geometry/box/size").split()[0]), 5)


if __name__ == "__main__":
    unittest.main()
