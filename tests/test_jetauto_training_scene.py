"""JetAuto scene geometry, CPM_mixed sampling, and actuator contracts."""
import math
import torch
import pytest
from torchrl.envs.libs.vmas import VmasEnv

from scenarios.road_traffic import ScenarioRoadTraffic
from utilities.helper_training import Parameters
from utilities.constants import AGENTS, SCENARIOS
from utilities.parse_gazebo_junction import ParseGazeboJunction
from utilities.gazebo_planar_bicycle import GazeboPlanarBicycle, GazeboActuatorWorld


def environment(batch=4, reward_version="jetauto_reward_v2"):
    p = Parameters(n_agents=3, scenario_type="CPM_mixed_jetauto", frames_per_batch=64,
                   max_steps=16, is_testing_mode=True, is_challenging_initial_state_buffer=False,
                   is_add_noise=False)
    scenario = ScenarioRoadTraffic()
    scenario.jetauto_reward_version = reward_version
    scenario.parameters = p
    return VmasEnv(scenario=scenario, num_envs=batch, continuous_actions=True, max_steps=16, device="cpu")


def test_geometry_is_current_gazebo_and_agent_defaults_are_unchanged():
    parser = ParseGazeboJunction()
    assert len(parser.reference_paths) == 12
    assert parser.config["lane_width"] == .675
    assert parser.config["vehicle"]["length"] == .302
    assert AGENTS["length"] == .16 and AGENTS["width"] == .08
    straight = parser.reference_paths[6]["center_line"]
    torch.testing.assert_close(straight[:, 1], torch.full_like(straight[:, 1], -.3375 / 3))
    assert {r["maneuver"] for r in parser.reference_paths} == {"left", "right", "straight"}


def test_cpm_mixed_random_spawns_routes_velocity_and_clearance():
    env = environment()
    scenario = env.scenario
    routes = set()
    positions = []
    try:
        env.set_seed(123)
        for _ in range(20):
            td = env.reset()
            assert td["agents", "observation"].shape == (4, 3, 32)
            refs = scenario.ref_paths_agent_related
            positions.append(torch.stack([a.state.pos.clone() for a in scenario.world.agents], 1))
            for batch in range(4):
                for index, agent in enumerate(scenario.world.agents):
                    route = int(refs.path_id[batch, index])
                    point = int(refs.point_id[batch, index])
                    path = scenario.map.parser.reference_paths[route]
                    routes.add(route)
                    assert 6 <= point < len(path["center_line"]) // 2
                    torch.testing.assert_close(agent.state.pos[batch], path["center_line"][point])
                    torch.testing.assert_close(agent.state.rot[batch, 0], path["center_line_yaw"][point])
                    assert agent.state.vel[batch].norm() <= scenario.max_speed + 1e-6
                    assert agent.shape.length == pytest.approx(.302 / 3)
                    assert agent.shape.width == pytest.approx(.26 / 3)
            pos = positions[-1]
            distances = torch.cdist(pos, pos) + torch.eye(3)[None] * 100
            assert distances.min() >= scenario.constants.reset_agent_min_distance - 1e-6
        assert routes == set(range(12))
        assert not torch.equal(positions[0], positions[-1])
        agent = scenario.world.agents[0]
        before = scenario.nod_agent_generation.clone()
        scenario.reset_world_at(env_index=0, agent_index=torch.tensor(0))
        assert scenario.nod_agent_generation[0, 0] == before[0, 0] + 1
        torch.testing.assert_close(scenario.nod_agent_generation[:, 1:], before[:, 1:])
    finally:
        env.close()


def test_actuator_startup_and_stop_include_jetauto_acceleration():
    from vmas.simulator.core import Agent, Box
    parser = ParseGazeboJunction()
    world = GazeboActuatorWorld(batch_dim=1, device="cpu", dt=.05)
    dynamics = GazeboPlanarBicycle(world, parser.config["vehicle"])
    agent = Agent(name="probe", shape=Box(length=.302/3, width=.26/3),
                  collide=False, max_speed=2.5, drag=0., dynamics=dynamics)
    world.add_agent(agent)
    agent.set_pos(torch.zeros(1, 2), batch_index=None)
    agent.set_rot(torch.zeros(1, 1), batch_index=None)
    agent.set_vel(torch.zeros(1, 2), batch_index=None)
    agent.action.u = torch.tensor([[1., 0.]])
    dynamics.process_action()
    world.step()
    # Desired physical v=.2 m/s, accel=.4: 0.5 s ramp + .25 s cruise.
    assert float(agent.state.pos[0, 0]) * 3 == pytest.approx(.10, abs=5e-4)
    assert float(agent.state.vel[0, 0]) * 3/15 == pytest.approx(.2, abs=1e-6)
    agent.action.u.zero_()
    dynamics.process_action(); world.step()
    assert torch.isfinite(agent.state.pos).all()
    assert float(agent.state.vel.norm()) * 3/15 <= .05 + 1e-6
    # A reversal takes longer than one .75 s physical control interval.
    # Pose uses average velocity; the next observation needs terminal velocity.
    agent.set_pos(torch.zeros(1, 2), batch_index=None)
    agent.set_vel(torch.tensor([[.8, 0.]]), batch_index=None)
    agent.state.ang_vel.zero_()
    agent.action.u = torch.tensor([[-.8, 0.]])
    dynamics.process_action(); world.step()
    assert float(agent.state.pos[0, 0]) * 3 == pytest.approx(.0075, abs=5e-4)
    assert float(agent.state.vel[0, 0]) * 3/15 == pytest.approx(-.14, abs=1e-6)


def test_exit_respawns_one_car_without_whole_scene_road_collision():
    env = environment(batch=1)
    try:
        td = env.reset()
        scene = env.scenario
        path = scene.map.parser.reference_paths[6]
        scene._reset_agent_related_ref_path(0, 0, path, 6, scene.ref_paths_map_related.point_extended_intersection)
        for agent, pos in zip(scene.world.agents, ((2.49, -.3375), (-1.8, -.3375), (-.3375, 1.8))):
            agent.set_pos(torch.tensor([pos]) / 3, batch_index=None)
            agent.set_vel(torch.zeros(1, 2), batch_index=None)
            agent.set_rot(torch.zeros(1, 1), batch_index=None)
            agent.state.ang_vel.zero_()
        generation = scene.nod_agent_generation.clone()
        td["agents", "action"] = torch.zeros(1, 3, 2)
        step = env.step(td)
        assert not step["next", "done"].any()
        assert scene.nod_agent_generation[0, 0] == generation[0, 0] + 1
        torch.testing.assert_close(scene.nod_agent_generation[0, 1:], generation[0, 1:])
    finally:
        env.close()


def test_full_rollout_uses_terminal_velocities_and_is_finite():
    env = environment()
    try:
        td = env.reset()
        for _ in range(24):
            generation = env.scenario.nod_agent_generation.clone()
            td["agents", "action"] = torch.tensor([.6, .1]).expand(4, 3, 2).clone()
            step = env.step(td)
            assert torch.isfinite(step["next", "agents", "observation"]).all()
            assert torch.isfinite(step["next", "agents", "reward"]).all()
            for i, agent in enumerate(env.scenario.world.agents):
                unchanged = generation[:, i] == env.scenario.nod_agent_generation[:, i]
                torch.testing.assert_close(agent.state.vel[unchanged], agent.dynamics.terminal_velocity[unchanged])
            td = env.reset() if step["next", "done"].any() else step["next"]
    finally:
        env.close()
