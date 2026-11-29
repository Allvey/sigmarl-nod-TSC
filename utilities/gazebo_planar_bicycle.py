"""Vectorized model of the existing Gazebo policy adapter and planar actuator.

The Actor still emits [virtual CG speed, steering]. Native RK4/drag creates
one world-velocity setpoint; the JetAuto actuator tracks it with component
acceleration limits. Coordinates are S=3, time is T=15 by default.
"""
import math
import torch
from vmas.simulator.dynamics.common import Dynamics
from vmas.simulator.core import World


class GazeboActuatorWorld(World):
    def step(self):
        super().step()
        # Installed VMAS has no scenario post_step hook.
        for agent in self.agents:
            agent.dynamics.finish_step()


class GazeboPlanarBicycle(Dynamics):
    def __init__(self, world, vehicle, space_scale=3., time_scale=15., lf=.08, lr=.08,
                 max_speed=1., max_steering=35., substeps=15):
        super().__init__()
        self.space_scale, self.time_scale = space_scale, time_scale
        self.dt, self.l_f, self.l_r = world.dt, lf, lr
        self.width = vehicle["width"] / space_scale
        self.speed_limit, self.steering_limit = max_speed, math.radians(max_steering)
        self.substeps = substeps
        self.native_drag = world._drag
        self.acceleration = vehicle["max_acceleration"] * time_scale**2 / space_scale
        self.angular_acceleration = vehicle["max_yaw_acceleration"] * time_scale**2
        self.max_x = vehicle["max_speed"] * time_scale / space_scale
        self.max_y = vehicle["max_lateral_speed"] * time_scale / space_scale
        self.max_w = vehicle["max_yaw_rate"] * time_scale

    @property
    def needed_action_size(self):
        return 2

    def process_action(self):
        agent = self.agent
        speed = agent.action.u[:, 0].clamp(-self.speed_limit, self.speed_limit)
        steering = agent.action.u[:, 1].clamp(-self.steering_limit, self.steering_limit)
        heading = agent.state.rot[:, 0]
        old_heading = heading
        angular = agent.state.ang_vel[:, 0]
        velocity = agent.state.vel
        beta = torch.atan(self.l_r / (self.l_f + self.l_r) * torch.tan(steering))
        omega = speed * torch.cos(beta) * torch.tan(steering) / (self.l_f + self.l_r)
        phase = omega * self.dt
        angle = heading + beta
        average_x = (torch.cos(angle) + 4 * torch.cos(angle + phase / 2) + torch.cos(angle + phase)) / 6
        average_y = (torch.sin(angle) + 4 * torch.sin(angle + phase / 2) + torch.sin(angle + phase)) / 6
        target = speed[:, None] * torch.stack((average_x, average_y), -1) - self.native_drag * velocity
        target *= (self.speed_limit / target.norm(dim=-1).clamp_min(1e-12)).clamp_max(1)[:, None]
        target_w = omega - self.native_drag * angular
        c, s = torch.cos(heading), torch.sin(heading)
        vx = c * velocity[:, 0] + s * velocity[:, 1]
        vy = -s * velocity[:, 0] + c * velocity[:, 1]
        tx, ty = c * target[:, 0] + s * target[:, 1], -s * target[:, 0] + c * target[:, 1]
        factor = torch.minimum(torch.ones_like(speed), self.max_x / tx.abs().clamp_min(1e-12))
        factor = torch.minimum(factor, self.max_y / ty.abs().clamp_min(1e-12))
        factor = torch.minimum(factor, self.max_w / target_w.abs().clamp_min(1e-12))
        target, target_w = target * factor[:, None], target_w * factor
        delta = torch.zeros_like(velocity)
        dt = self.dt / self.substeps
        for _ in range(self.substeps):
            c, s = torch.cos(heading), torch.sin(heading)
            tx, ty = c * target[:, 0] + s * target[:, 1], -s * target[:, 0] + c * target[:, 1]
            nx = vx + (tx - vx).clamp(-self.acceleration * dt, self.acceleration * dt)
            ny = vy + (ty - vy).clamp(-self.acceleration * dt, self.acceleration * dt)
            nw = angular + (target_w - angular).clamp(-self.angular_acceleration * dt, self.angular_acceleration * dt)
            new_heading = heading + (angular + nw) * .5 * dt
            nc, ns = torch.cos(new_heading), torch.sin(new_heading)
            before = torch.stack((c * vx - s * vy, s * vx + c * vy), -1)
            after = torch.stack((nc * nx - ns * ny, ns * nx + nc * ny), -1)
            delta += (before + after) * .5 * dt
            vx, vy, angular, heading = nx, ny, nw, new_heading
        self.terminal_velocity = after
        self.terminal_angular = angular[:, None]
        # World integrates these mean velocities to obtain the correct pose.
        # GazeboActuatorWorld restores terminal velocities before observations.
        mean_velocity = delta / self.dt
        mean_angular = (heading - old_heading) / self.dt
        agent.state.force = agent.mass * (mean_velocity - velocity) / self.dt
        agent.state.torque = agent.moment_of_inertia * (mean_angular[:, None] - agent.state.ang_vel) / self.dt

    def finish_step(self):
        self.agent.state.vel = self.terminal_velocity
        self.agent.state.ang_vel = self.terminal_angular
