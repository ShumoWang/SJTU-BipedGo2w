"""Closed loop between the planner and the tracker: a motion command whose reference is replanned while it runs.

Every environment owns a short reference buffer (one chunk). The tracker reads it through the unchanged reference
accessors. After `execute_frames` frames a new chunk is generated from the measured state and replaces the buffer;
its frame 0 is the reference the tracker sees together with that measured state, exactly as in the training windows.

Import this module only after the simulator has been launched.
"""

import math

import torch

from whole_body_tracking.tasks.tracking.hoi_mdp.general_commands import GeneralMotionCommand, GeneralMotionCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_mul

from planner_dataset import LEG_JOINTS, WORLD_DIM, WORLD_LAYOUT, front_towards_robot, planning_frame, split, to_local, to_world
from planner_model import MotionPlanner

TRACKER_LOOKAHEAD_S = 0.6  # the residual policy reads the reference up to this far ahead


class DiffusionPlanner:
    """Generates chunks from measured states and the box goal; it never sees the reference clip."""

    def __init__(self, checkpoint, device):
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model = MotionPlanner(**state["config"]).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(state["planner"])
        self.stats, self.joint_names, self.fps, self.step = state["stats"], state["joint_names"], state["fps"], state["step"]
        self.history, self.horizon = state["config"]["history"], state["config"]["horizon"]

    def __call__(self, command, env_ids):
        history, goal = command.history[env_ids], command.goal[env_ids]
        now = split(history[:, -1], WORLD_LAYOUT)
        origin, rotation = planning_frame(now["base_pos"], now["base_quat"])
        s = self.stats
        history = (to_local(history, origin, rotation) - s["history_mean"]) / s["history_std"]
        goal = (to_local(goal[:, None], origin, rotation)[:, 0, -len(s["goal_mean"]):] - s["goal_mean"]) / s["goal_std"]
        plan = self.model.generate(history, goal) * s["target_std"] + s["target_mean"]
        return to_world(plan, origin, rotation)


class ReferencePlanner:
    """Returns the recorded clip instead of a plan, through the same coordinate conversion.

    This is the upper bound for a planner, and a test of everything around the network.
    """

    history, horizon = 3, 64

    def __call__(self, command, env_ids):
        chunk = command.clip_frames(command.clip_ids[env_ids], command.episode_frames[env_ids], self.horizon)
        now = split(command.history[env_ids, -1], WORLD_LAYOUT)
        origin, rotation = planning_frame(now["base_pos"], now["base_quat"])
        return to_world(to_local(chunk, origin, rotation), origin, rotation)


class _PlanBuffer:
    """Per-environment reference chunks, laid out like a motion library with one clip per environment."""

    def __init__(self, library, num_envs, horizon):
        self.fps, self.horizon = library.fps, horizon
        device = library.lengths.device
        self.lengths = torch.full((num_envs,), horizon, dtype=torch.long, device=device)
        self.offsets = torch.arange(num_envs, device=device) * horizon
        self.names = [name for name in vars(library) if name.startswith(("joint_", "body_", "object_"))]
        for name in self.names:
            setattr(self, name, torch.zeros(num_envs * horizon, *getattr(library, name).shape[1:], device=device))

    def frames(self, env_ids):
        return self.offsets[env_ids][:, None] + torch.arange(self.horizon, device=env_ids.device)


class PlannedMotionCommand(GeneralMotionCommand):
    """Start from frame 0 of a clip (robot, box, and its final box pose as the goal), then follow a planner."""

    cfg: "PlannedMotionCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.planner, self.execute_frames = cfg.planner, cfg.execute_frames
        self.clips = self.motion
        fps, names = float(self.clips.fps), self.robot.joint_names
        lookahead = round(TRACKER_LOOKAHEAD_S * fps)
        if not 1 <= self.execute_frames <= self.planner.horizon - lookahead:
            raise ValueError(f"execute_frames must be between 1 and {self.planner.horizon - lookahead}")
        if any("wheel" in n for n in names[:LEG_JOINTS]) or not all("wheel" in n for n in names[LEG_JOINTS:]):
            raise ValueError(f"expected {LEG_JOINTS} leg joints followed by the wheels, got {names}")
        if getattr(self.planner, "joint_names", names) != names or getattr(self.planner, "fps", fps) != fps:
            raise ValueError("the planner was trained for another joint order or frame rate")

        self.motion = _PlanBuffer(self.clips, self.num_envs, self.planner.horizon)
        self.motion_ids = torch.arange(self.num_envs, device=self.device)
        self.time_steps = self.motion.offsets.clone()
        self.clip_ids = self.motion_ids % len(self.clips.files)
        self.episode_frames = torch.zeros_like(self.motion_ids)
        self.goal = torch.zeros(self.num_envs, WORLD_DIM, device=self.device)
        self.history = torch.zeros(self.num_envs, self.planner.history, WORLD_DIM, device=self.device)

    def measured_state(self):
        origins = self._env.scene.env_origins
        joints = self.robot.data
        return torch.cat([
            joints.root_pos_w - origins, joints.root_quat_w, joints.joint_pos[:, :LEG_JOINTS], joints.joint_vel[:, LEG_JOINTS:],
            self.box.data.root_pos_w - origins, self.box.data.root_quat_w,
        ], dim=-1)

    def clip_frames(self, clip_ids, first, count):
        """Recorded frames first ... first + count - 1 in WORLD_LAYOUT; the last frame repeats."""
        c = self.clips
        frames = first[:, None] + torch.arange(count, device=self.device)
        i = c.offsets[clip_ids][:, None] + torch.minimum(frames, c.lengths[clip_ids][:, None] - 1)
        base = self.motion_anchor_body_index
        return torch.cat([
            c.body_pos_w[i, base], c.body_quat_w[i, base], c.joint_pos[i, :LEG_JOINTS], c.joint_vel[i, LEG_JOINTS:],
            c.object_pos_w[i], c.object_quat_w[i],
        ], dim=-1)

    def _adaptive_sampling(self, env_ids):
        # Load the clip's first frames: the parent places the robot and the box according to frame 0.
        c, frames = self.clips, self.motion.frames(env_ids)
        clip = c.offsets[self.clip_ids[env_ids]][:, None] + torch.arange(self.motion.horizon, device=self.device)
        for name in self.motion.names:
            getattr(self.motion, name)[frames] = getattr(c, name)[clip]
        self.time_steps[env_ids] = self.motion.offsets[env_ids]
        if self.cfg.random_start_distance is not None:
            self._randomize_box_start(env_ids)

    def _randomize_box_start(self, env_ids):
        """Put the box on the ground at a random distance, direction and yaw around the robot's start pose."""
        n, (near, far) = len(env_ids), self.cfg.random_start_distance
        m, first = self.motion, self.motion.offsets[env_ids]
        distance = near + (far - near) * torch.rand(n, device=self.device)
        direction, yaw = (2 * math.pi * torch.rand(2, n, device=self.device) - math.pi).unbind(0)
        offset = distance[:, None] * torch.stack([direction.cos(), direction.sin()], dim=-1)
        m.object_pos_w[first, :2] = m.body_pos_w[first, self.motion_anchor_body_index, :2] + offset
        m.object_pos_w[first, 2] = self.cfg.object_half_extents[2]
        zero = torch.zeros_like(yaw)
        quat = torch.stack([(yaw / 2).cos(), zero, zero, (yaw / 2).sin()], dim=-1)
        m.object_quat_w[first] = front_towards_robot(quat, m.object_pos_w[first], m.body_pos_w[first, self.motion_anchor_body_index])
        m.object_lin_vel_w[first], m.object_ang_vel_w[first] = 0.0, 0.0

    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device)
        super()._resample_command(env_ids)
        self.episode_frames[env_ids] = 0
        last = self.clips.lengths[self.clip_ids[env_ids]] - 1
        self.goal[env_ids] = self.clip_frames(self.clip_ids[env_ids], last, 1)[:, 0]
        if self.cfg.random_goal_distance is not None:
            self._randomize_goal(env_ids)
        self.history[env_ids] = self.measured_state()[env_ids, None]  # no past yet: repeat the state, as in training
        self._replan(env_ids)

    def _randomize_goal(self, env_ids):
        """Upright goal on the ground, at a random distance and direction from the box start, with a random turn."""
        n, (near, far) = len(env_ids), self.cfg.random_goal_distance
        start = split(self.measured_state()[env_ids], WORLD_LAYOUT)
        distance = near + (far - near) * torch.rand(n, device=self.device)
        direction, turn = (2 * math.pi * torch.rand(2, n, device=self.device) - math.pi).unbind(0)
        goal = split(self.goal[env_ids], WORLD_LAYOUT)
        goal["box_pos"] = start["box_pos"].clone()
        goal["box_pos"][:, :2] += distance[:, None] * torch.stack([direction.cos(), direction.sin()], dim=-1)
        zero = torch.zeros_like(turn)
        goal["box_quat"] = quat_mul(torch.stack([(turn / 2).cos(), zero, zero, (turn / 2).sin()], dim=-1), start["box_quat"])
        self.goal[env_ids] = torch.cat(list(goal.values()), dim=-1)

    def _update_command(self):
        self.time_steps += 1
        self.episode_frames += 1
        self.history = torch.cat([self.history[:, 1:], self.measured_state()[:, None]], dim=1)
        self._replan((self.time_steps - self.motion.offsets >= self.execute_frames).nonzero().flatten())

    def _replan(self, env_ids):
        if len(env_ids) == 0:
            return
        plan = split(self.planner(self, env_ids), WORLD_LAYOUT)
        m, frames = self.motion, self.motion.frames(env_ids)
        leg_vel = torch.gradient(plan["leg_pos"], spacing=1.0 / float(m.fps), dim=1)[0]
        # Only what the tracker reads is planned. The rest is NaN so that nothing can silently use a stale value.
        for name in m.names:
            getattr(m, name)[frames] = torch.nan
        base = self.motion_anchor_body_index
        m.body_pos_w[frames, base], m.body_quat_w[frames, base] = plan["base_pos"], plan["base_quat"]
        m.joint_pos[frames] = torch.cat([plan["leg_pos"], torch.zeros_like(plan["wheel_vel"])], dim=-1)  # wheel angles are not observed
        m.joint_vel[frames] = torch.cat([leg_vel, plan["wheel_vel"]], dim=-1)
        m.object_pos_w[frames], m.object_quat_w[frames] = plan["box_pos"], plan["box_quat"]
        self.time_steps[env_ids] = m.offsets[env_ids]

    def _update_metrics(self):
        pass  # the parent compares every link with the reference; only the base is planned


@configclass
class PlannedMotionCommandCfg(GeneralMotionCommandCfg):
    class_type: type = PlannedMotionCommand
    planner: object = None
    execute_frames: int = 30
    playback_mode: bool = True
    random_goal_distance: tuple[float, float] | None = None  # metres from the box start; None uses the clip's goal
    random_start_distance: tuple[float, float] | None = None  # metres from the robot to the box; None uses the clip's start
