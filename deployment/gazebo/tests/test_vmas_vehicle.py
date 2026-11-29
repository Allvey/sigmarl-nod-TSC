"""Training-size profile: physical collision, observations and route alignment."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configuration import load_config
from generate_world import generate


class VMASVehicleTest(unittest.TestCase):
    def test_generated_collision_matches_scaled_training_vehicle(self):
        trained = runpy.run_path(str(ROOT.parents[1] / "utilities/constants.py"))["AGENTS"]
        config = load_config(ROOT / "config/vmas_local_junction.json")
        with tempfile.TemporaryDirectory() as directory:
            path = generate(config, Path(directory))
            world = ET.parse(path).find("world")
            metadata = json.loads((Path(directory) / "arena_metadata.json").read_text())
            self.assertEqual([c["route_index"] for c in metadata["cars"]], [1, 5, 6])
            self.assertEqual(metadata["robot_type"], "vmas_box")
            self.assertEqual(metadata["lane_width"], 0.675)
            self.assertEqual(metadata["vehicle"]["length"] / 3, trained["length"])
            self.assertEqual(metadata["vehicle"]["width"] / 3, trained["width"])
            for car in metadata["cars"]:
                model = world.find("model[@name='%s']" % car["name"])
                collisions = model.findall("link/collision")
                self.assertEqual(len(collisions), 1)
                sizes = list(map(float, collisions[0].findtext("geometry/box/size").split()))
                self.assertEqual(sizes[:2], [0.48, 0.24])
                self.assertEqual(collisions[0].findtext("surface/friction/ode/mu"), "0")
                self.assertIsNone(model.find(".//mesh"), "No JetAuto CAD in the training vehicle")
                self.assertEqual(model.findtext("plugin/base_frame"), car["name"] + "/base_footprint")
                self.assertEqual(model.findtext("plugin/command_topic"), "controller/cmd_vel")


if __name__ == "__main__":
    unittest.main()
