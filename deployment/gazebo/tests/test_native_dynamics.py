"""Compare the adapter to actual VMAS World integration, not another formula."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from policy_contract import native_world_velocity


@unittest.skipUnless(importlib.util.find_spec("vmas"), "Requires the sigmarl environment")
class NativeDynamicsTest(unittest.TestCase):
    def test_action_sequences_match_vmas_pose_and_velocity(self):
        import torch
        from vmas.simulator.core import World, Agent, Box
        from utilities.kinematic_bicycle import KinematicBicycle
        limits = {"max_speed": 10, "max_lateral_speed": 10, "max_yaw_rate": 10}
        for heading in (0.0, 1.7, -2.4):
            world = World(batch_dim=1, device="cpu", dt=0.05)
            agent = Agent(name="probe", shape=Box(length=0.16, width=0.08),
                          max_speed=1, collide=False,
                          dynamics=KinematicBicycle(world, 0.08, 0.08, 0.08, math.radians(35)))
            world.add_agent(agent)
            agent.set_pos(torch.tensor([[0.2, -0.3]]), batch_index=None)
            agent.set_rot(torch.tensor([[heading]]), batch_index=None)
            agent.set_vel(torch.tensor([[0.17, -0.09]]), batch_index=None)
            agent.state.ang_vel[:] = 0.3
            for speed, delta in [(1, 0)] * 15 + [(0.7, 0.2)] * 15 + [(-0.5, -0.4)] * 15 + [(0, 0)] * 5:
                yaw = float(agent.state.rot[0, 0])
                vx, vy = agent.state.vel[0].tolist()
                c, s = math.cos(yaw), math.sin(yaw)
                state = [0, 0, yaw, (c * vx + s * vy) * 3 / 15,
                         (-s * vx + c * vy) * 3 / 15, float(agent.state.ang_vel[0, 0]) / 15]
                target = native_world_velocity(speed, delta, state, 3, 15, 0.05, world._drag, limits, 1)
                old_pos, old_rot = agent.state.pos.clone(), agent.state.rot.clone()
                agent.action.u = torch.tensor([[speed, delta]])
                agent.dynamics.process_action()
                world.step()
                actual = [*(agent.state.vel[0] * 3 / 15).tolist(), float(agent.state.ang_vel[0, 0]) / 15]
                for a, b in zip(target, actual):
                    self.assertAlmostEqual(a, b, delta=2e-6)
                expected_pos = old_pos + torch.tensor([target[:2]]) * (0.05 * 15 / 3)
                torch.testing.assert_close(agent.state.pos, expected_pos, atol=2e-6, rtol=0)
                self.assertAlmostEqual(float(agent.state.rot[0, 0]), float(old_rot[0, 0]) + target[2] * 0.75, delta=2e-6)


if __name__ == "__main__":
    unittest.main()
