from __future__ import annotations

import math
from isaaclab.assets.rigid_object.rigid_object import RigidObject
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        self.fps = data["fps"]
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        self._object_pos_w = torch.tensor(data["object_pos_w"], dtype=torch.float32, device=device)
        self._object_quat_w = torch.tensor(data["object_quat_w"], dtype=torch.float32, device=device)
        self._object_lin_vel_w = torch.tensor(data["object_lin_vel_w"], dtype=torch.float32, device=device)
        self._object_ang_vel_w = torch.tensor(data["object_ang_vel_w"], dtype=torch.float32, device=device)
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w

    @property
    def object_ang_vel_w(self) -> torch.Tensor:
        return self._object_ang_vel_w

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.box: RigidObject = env.scene[cfg.object_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["reset_noise_applied"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)
        self._init_object_tracking()

    def _init_object_tracking(self):
        # Columns hold the box center error in meters and rotation error in radians.
        self._object_error_sum = torch.zeros(self.num_envs, 2, device=self.device)
        self.object_error_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.last_episode_object_errors = torch.zeros_like(self._object_error_sum)
        self.metrics["mean_object_position_error_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_object_orientation_error_deg"] = torch.zeros(self.num_envs, device=self.device)

    def record_object_tracking_step(self) -> torch.Tensor:
        """Accumulate the current physics sample before termination resets the scene."""
        pos_error = torch.linalg.vector_norm(self.box.data.root_pos_w - self.object_pos_w, dim=-1)
        orientation_error = quat_error_magnitude(self.box.data.root_quat_w, self.object_quat_w)
        self._object_error_sum += torch.stack((pos_error, orientation_error), dim=-1)
        self.object_error_count += 1
        return pos_error

    @property
    def mean_object_position_error(self) -> torch.Tensor:
        return self._object_error_sum[:, 0] / self.object_error_count.clamp_min(1)

    @property
    def command(self) -> torch.Tensor: 
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """Reset command state and per-episode object tracking accumulators."""

        if env_ids is None:
            env_ids = slice(None)
        errors = self._object_error_sum[env_ids] / self.object_error_count[env_ids, None].clamp_min(1)
        self.last_episode_object_errors[env_ids] = errors
        self.metrics["mean_object_position_error_m"][env_ids] = errors[:, 0]
        self.metrics["mean_object_orientation_error_deg"][env_ids] = torch.rad2deg(errors[:, 1])
        self._object_error_sum[env_ids] = 0.0
        self.object_error_count[env_ids] = 0

        return super().reset(env_ids)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self.motion.object_lin_vel_w[self.time_steps]

    @property
    def object_ang_vel_w(self) -> torch.Tensor:
        return self.motion.object_ang_vel_w[self.time_steps]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self.time_steps]
    

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    def future_anchor_pos_w(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.body_pos_w[index, self.motion_anchor_body_index] + self._env.scene.env_origins

    def future_anchor_quat_w(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.body_quat_w[index, self.motion_anchor_body_index]

    def future_joint_pos(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.joint_pos[index]

    def future_joint_vel(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.joint_vel[index]

    def future_object_pos_w(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.object_pos_w[index] + self._env.scene.env_origins

    def future_object_quat_w(self, time) -> torch.Tensor:
        offset = round(time * float(self.motion.fps))
        raw_index = self.time_steps + offset
        index = raw_index.clamp(max=self.motion.time_step_total - 1)
        return self.motion.object_quat_w[index]
    
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)


    def _adaptive_sampling(self, env_ids: Sequence[int]):
        if self.cfg.fixed_start_step is not None:
            self.time_steps[env_ids] = self.cfg.fixed_start_step
            return

        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)
        within_bin = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
        sampled_steps = (sampled_bins.float() + within_bin) / self.bin_count * self.motion.time_step_total
        self.time_steps[env_ids] = sampled_steps.long().clamp(max=self.motion.time_step_total - 1)

        # Metrics
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _object_clearance_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample points on the front wheels' collision discs (wheel frame) and the body each belongs to."""
        if not hasattr(self, "_clearance_points"):
            radius, inner, outer = 0.086, 0.025, 0.077  # go2w wheel collision mesh; the disc sits outboard
            angles = torch.linspace(0.0, 2.0 * math.pi, 13, device=self.device)[:-1]
            points, bodies = [], []
            for name, side in (("FL_wheel_link", 1.0), ("FR_wheel_link", -1.0)):
                index = self.cfg.body_names.index(name)
                for axial in (inner, 0.5 * (inner + outer), outer):
                    for fraction in (0.0, 0.5, 1.0):
                        ring = torch.stack(
                            (fraction * radius * torch.cos(angles), torch.full_like(angles, side * axial),
                             fraction * radius * torch.sin(angles)), dim=-1)
                        points.append(ring if fraction > 0.0 else ring[:1])
                        bodies += [index] * (len(angles) if fraction > 0.0 else 1)
            # front calves: points along the link toward the wheel, treated as 3 cm thick
            for calf, wheel in (("FL_calf", "FL_wheel_link"), ("FR_calf", "FR_wheel_link")):
                points.append(torch.zeros(1, 3, device=self.device))
                bodies.append(self.cfg.body_names.index(calf))
            self._clearance_points = torch.cat(points)
            self._clearance_bodies = torch.tensor(bodies, dtype=torch.long, device=self.device)
            self._calf_pairs = [
                (self.cfg.body_names.index(c), self.cfg.body_names.index(w))
                for c, w in (("FL_calf", "FL_wheel_link"), ("FR_calf", "FR_wheel_link"))
            ]
        return self._clearance_points, self._clearance_bodies

    def _perturb_resting_object(self, env_ids, pos, quat, lin_vel):
        """Shift and turn a box that rests on the ground, so the policy learns to grasp a misplaced box.

        Only boxes resting on the ground (reference height and speed) are moved, and only by an offset that keeps
        the box clear of the reference front wheels and calves; otherwise the offset is halved, then dropped.
        """
        ranges = self.cfg.object_pose_range
        if not ranges or len(env_ids) == 0:
            return pos, quat
        half = torch.tensor(self.cfg.object_half_extents, device=self.device)
        resting = (pos[:, 2] - self._env.scene.env_origins[env_ids, 2] < half[2] + 0.01) & (
            torch.linalg.vector_norm(lin_vel, dim=-1) < 0.05
        )
        lows = torch.tensor([ranges.get(k, (0.0, 0.0))[0] for k in ("x", "y", "yaw")], device=self.device)
        highs = torch.tensor([ranges.get(k, (0.0, 0.0))[1] for k in ("x", "y", "yaw")], device=self.device)
        sample = sample_uniform(lows, highs, (len(env_ids), 3), device=self.device) * resting[:, None]

        local, bodies = self._object_clearance_points()
        body_pos = self.body_pos_w[env_ids]
        body_quat = self.body_quat_w[env_ids]
        points = body_pos[:, bodies] + quat_apply(body_quat[:, bodies], local.expand(len(env_ids), -1, -1))
        for calf, wheel in self._calf_pairs:
            segment = torch.linspace(0.0, 1.0, 6, device=self.device)[None, :, None]
            points = torch.cat((points, body_pos[:, calf, None] + segment * (body_pos[:, wheel, None] - body_pos[:, calf, None])), 1)
        margin = torch.tensor([0.015, 0.015, 0.015], device=self.device)
        for _ in range(3):
            turn = quat_from_euler_xyz(torch.zeros_like(sample[:, 2]), torch.zeros_like(sample[:, 2]), sample[:, 2])
            new_quat = quat_mul(turn, quat)
            new_pos = pos.clone()
            new_pos[:, :2] += sample[:, :2]
            in_box = quat_apply_inverse(new_quat[:, None].expand(-1, points.shape[1], -1), points - new_pos[:, None])
            hits = (in_box.abs() < half + margin).all(-1).any(-1)
            if not hits.any():
                break
            sample[hits] *= 0.5
        else:
            sample[hits] = 0.0
        turn = quat_from_euler_xyz(torch.zeros_like(sample[:, 2]), torch.zeros_like(sample[:, 2]), sample[:, 2])
        pos = pos.clone()
        pos[:, :2] += sample[:, :2]
        return pos, quat_mul(turn, quat)

    def _box_free(self, env_ids, pos, quat, lin_vel) -> torch.Tensor:
        """True where the box rests on the ground and the reference front wheels/calves are at least
        ``robot_reset_noise_clearance`` from it, i.e. the robot is not yet holding or touching it."""
        half = torch.tensor(self.cfg.object_half_extents, device=self.device)
        resting = (pos[:, 2] - self._env.scene.env_origins[env_ids, 2] < half[2] + 0.01) & (
            torch.linalg.vector_norm(lin_vel, dim=-1) < 0.05
        )
        local, bodies = self._object_clearance_points()
        body_pos = self.body_pos_w[env_ids]
        body_quat = self.body_quat_w[env_ids]
        points = body_pos[:, bodies] + quat_apply(body_quat[:, bodies], local.expand(len(env_ids), -1, -1))
        for calf, wheel in self._calf_pairs:
            segment = torch.linspace(0.0, 1.0, 6, device=self.device)[None, :, None]
            points = torch.cat((points, body_pos[:, calf, None] + segment * (body_pos[:, wheel, None] - body_pos[:, calf, None])), 1)
        in_box = quat_apply_inverse(quat[:, None].expand(-1, points.shape[1], -1), points - pos[:, None])
        distance = torch.linalg.vector_norm((in_box.abs() - half).clamp_min(0.0), dim=-1).min(dim=-1).values
        return resting & (distance > self.cfg.robot_reset_noise_clearance)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        self._adaptive_sampling(env_ids)

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()
        object_ref_pos = self.object_pos_w.clone()
        object_ref_quat = self.object_quat_w.clone()
        object_ref_lin_vel = self.object_lin_vel_w.clone()
        object_ref_ang_vel = self.object_ang_vel_w.clone()
        object_ref_pos[env_ids], object_ref_quat[env_ids] = self._perturb_resting_object(
            env_ids, object_ref_pos[env_ids], object_ref_quat[env_ids], object_ref_lin_vel[env_ids]
        )

        # Robot reset noise (pose, velocity, joints) only while the box is free: moving the robot while the box
        # sits in its grip breaks the grasp at once and the episode is lost whatever the policy does.
        if self.cfg.robot_reset_noise_free_box_only:
            noise_scale = self._box_free(
                env_ids, object_ref_pos[env_ids], object_ref_quat[env_ids], object_ref_lin_vel[env_ids]
            ).float()[:, None]
        else:
            noise_scale = torch.ones(len(env_ids), 1, device=self.device)
        self.metrics["reset_noise_applied"][env_ids] = noise_scale[:, 0]

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device) * noise_scale
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device) * noise_scale
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos[env_ids] += (
            sample_uniform(*self.cfg.joint_position_range, joint_pos[env_ids].shape, joint_pos.device) * noise_scale
        )
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )
        self.box.write_root_state_to_sim(
            torch.cat([object_ref_pos[env_ids], object_ref_quat[env_ids], object_ref_lin_vel[env_ids], object_ref_ang_vel[env_ids]], dim=-1),
                        env_ids=env_ids,
        )

        num_bodies = len(self.cfg.body_names)
        anchor_pos_w = self.anchor_pos_w[env_ids, None, :].repeat(1, num_bodies, 1)
        anchor_quat_w = self.anchor_quat_w[env_ids, None, :].repeat(1, num_bodies, 1)
        reset_anchor_pos_w = root_pos[env_ids, None, :].repeat(1, num_bodies, 1)
        reset_anchor_quat_w = root_ori[env_ids, None, :].repeat(1, num_bodies, 1)
        reset_anchor_pos_w[..., 2] = anchor_pos_w[..., 2]
        delta_ori_w = yaw_quat(quat_mul(reset_anchor_quat_w, quat_inv(anchor_quat_w)))
        self.body_quat_relative_w[env_ids] = quat_mul(delta_ori_w, self.body_quat_w[env_ids])
        self.body_pos_relative_w[env_ids] = reset_anchor_pos_w + quat_apply(
            delta_ori_w, self.body_pos_w[env_ids] - anchor_pos_w
        )
    

    def _update_command(self):
        self.time_steps += 1
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])



@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING
    object_name: str = MISSING

    motion_file: str = MISSING
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    # Random xy shift (m) and yaw (rad) of a box resting on the ground at reset, kept clear of the front legs.
    object_pose_range: dict[str, tuple[float, float]] = {}
    # Apply pose_range / velocity_range / joint_position_range only while the box is free (resting on the ground and
    # at least this far (m) from the reference front wheels and calves).
    robot_reset_noise_free_box_only: bool = True
    robot_reset_noise_clearance: float = 0.12
    object_half_extents: tuple[float, float, float] = (0.12, 0.16, 0.13)

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    fixed_start_step: int | None = None

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
