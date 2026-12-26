"""Reference motion tracking over a local directory of Go2W trajectories."""

from __future__ import annotations

import math
from dataclasses import MISSING
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import CommandTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_inv, quat_mul, yaw_quat

from .commands import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _clip_fps(directory: str) -> float | None:
    """Return the frame rate of the first clip in a directory (all clips share it)."""
    files = sorted(Path(directory).expanduser().glob("*.npz"))
    if not files:
        return None
    with np.load(files[0], allow_pickle=False) as data:
        return float(np.asarray(data["fps"]).item())


class _MotionLibrary:
    """Pack clip frames together so reference lookups stay batched on the sim device."""

    def __init__(
        self, directory: str, body_indices: list[int], num_joints: int, device: str, end_hold_frames: int = 0
    ):
        path = Path(directory).expanduser()
        if not path.is_dir():
            raise ValueError(f"Motion directory does not exist: {path}")
        self.files = tuple(sorted(file for file in path.glob("*.npz") if file.is_file()))
        if not self.files:
            raise ValueError(f"No reference motion NPZ files found in {path}")

        field_widths = {"body_pos_w": 3, "body_quat_w": 4, "body_lin_vel_w": 3, "body_ang_vel_w": 3}
        arrays = {name: [] for name in ("joint_pos", "joint_vel", *field_widths)}
        lengths = []
        self.fps = None
        for file in self.files:
            with np.load(file, allow_pickle=False) as data:
                missing = {"fps", *arrays}.difference(data.files)
                if missing:
                    raise ValueError(f"{file}: missing motion fields {sorted(missing)}")
                fps = np.asarray(data["fps"])
                if fps.size != 1 or not np.isfinite(fps).all() or fps.item() <= 0:
                    raise ValueError(f"{file}: fps must be one positive scalar")
                if self.fps is None:
                    self.fps = fps.item()
                elif fps.item() != self.fps:
                    raise ValueError(f"{file}: expected {self.fps} fps, got {fps.item()}")

                joint_pos = data["joint_pos"]
                joint_vel = data["joint_vel"]
                if joint_pos.ndim != 2 or joint_pos.shape[1] != num_joints or joint_pos.shape[0] == 0:
                    raise ValueError(f"{file}: joint_pos must have shape (frames, {num_joints}) with at least one frame")
                if joint_vel.shape != joint_pos.shape:
                    raise ValueError(f"{file}: joint_vel shape must match joint_pos")
                lengths.append(joint_pos.shape[0])
                arrays["joint_pos"].append(joint_pos)
                arrays["joint_vel"].append(joint_vel)
                for name, width in field_widths.items():
                    body_data = data[name]
                    if (
                        body_data.ndim != 3
                        or body_data.shape[0] != lengths[-1]
                        or body_data.shape[1] <= max(body_indices)
                        or body_data.shape[2] != width
                    ):
                        raise ValueError(f"{file}: {name} does not match the frame count or tracked body layout")
                    arrays[name].append(body_data[:, body_indices])

        # Append a static hold of each clip's last frame (velocities zero) so the
        # policy learns to stay in the final pose instead of only ever seeing
        # one step of it before the clip restarts.
        self.source_lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        if end_hold_frames > 0:
            for name, clips in arrays.items():
                for index, clip in enumerate(clips):
                    if "vel" in name:
                        hold = np.zeros((end_hold_frames, *clip.shape[1:]), dtype=clip.dtype)
                    else:
                        hold = np.repeat(clip[-1:], end_hold_frames, axis=0)
                    clips[index] = np.concatenate((clip, hold))
            lengths = [length + end_hold_frames for length in lengths]
        for name, clips in arrays.items():
            setattr(self, name, torch.from_numpy(np.concatenate(clips, dtype=np.float32)).to(device))
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        self.offsets = self.lengths.cumsum(0) - self.lengths


class GeneralMotionCommand(MotionCommand):
    """Track one clip per environment and sample reset frames using failure statistics."""

    cfg: GeneralMotionCommandCfg

    def __init__(self, cfg: GeneralMotionCommandCfg, env: ManagerBasedRLEnv):
        # The parent constructor builds a single-file loader. Reuse its reference
        # accessors and robot reset logic with a packed library instead.
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        body_indices = self.robot.find_bodies(cfg.body_names, preserve_order=True)[0]
        self.body_indexes = torch.tensor(body_indices, dtype=torch.long, device=self.device)
        end_hold_frames = round(cfg.end_hold_s * fps) if (fps := _clip_fps(cfg.motion_dir)) else 0
        self.motion = _MotionLibrary(
            cfg.motion_dir, body_indices, self.robot.num_joints, self.device, end_hold_frames=end_hold_frames
        )

        if cfg.adaptive_kernel_size < 1 or cfg.adaptive_uniform_ratio <= 0:
            raise ValueError("Adaptive sampling requires a positive kernel size and uniform ratio")
        if cfg.fixed_start_step is not None and not 0 <= cfg.fixed_start_step < self.motion.lengths.min().item():
            raise ValueError("fixed_start_step must be valid for every clip")

        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Index the packed library using the inherited reference accessors.
        self.time_steps = torch.zeros_like(self.motion_ids)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[..., 0] = 1.0

        control_hz = 1.0 / (env.cfg.decimation * env.cfg.sim.dt)
        # Preserve the original bin density and keep at least one frame per bin.
        counts = (self.motion.lengths / control_hz).floor().long() + 1
        self._clip_bin_counts = torch.minimum(counts, self.motion.lengths)
        self._clip_bin_ends = self._clip_bin_counts.cumsum(0)
        self._clip_bin_starts = self._clip_bin_ends - self._clip_bin_counts
        self.bin_count = int(self._clip_bin_ends[-1].item())
        self._bin_motion_ids = torch.repeat_interleave(
            torch.arange(len(self.motion.files), device=self.device), self._clip_bin_counts
        )

        bins = torch.arange(self.bin_count, device=self.device)
        kernel_offsets = torch.arange(cfg.adaptive_kernel_size, device=self.device)
        clip_last_bins = self._clip_bin_ends[self._bin_motion_ids] - 1
        self._smoothing_bins = torch.minimum(bins[:, None] + kernel_offsets, clip_last_bins[:, None])
        self.kernel = torch.tensor(
            [cfg.adaptive_lambda**i for i in range(cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel /= self.kernel.sum()
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._current_bin_failed = torch.zeros_like(self.bin_failed_count)

        for name in (
            "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
            "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
            "error_joint_pos", "error_joint_vel", "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        return super().reset(env_ids)

    def _adaptive_sampling(self, env_ids):
        if self.cfg.playback_mode:
            reset_ids = env_ids[self.command_counter[env_ids] == 0]
            clip_ids = torch.randint(len(self.motion.files), (len(reset_ids),), device=self.device)
            self.motion_ids[reset_ids] = clip_ids
            self.time_steps[reset_ids] = self.motion.offsets[clip_ids]
            for env_id, clip_id in zip(reset_ids.tolist(), clip_ids.tolist()):
                print(f"[INFO] Env {env_id} playing: {self.motion.files[clip_id].name}", flush=True)
            return

        clip_ids = self.motion_ids[env_ids]
        frame_offsets = self.motion.offsets[clip_ids]
        lengths = self.motion.lengths[clip_ids]
        clip_bin_starts = self._clip_bin_starts[clip_ids]
        clip_bin_ends = self._clip_bin_ends[clip_ids]
        # The manager clears command_counter before an episode reset. Clip
        # restarts within the same episode keep the current clip.
        episode_reset = self.command_counter[env_ids] == 0
        local_frames = torch.minimum(self.time_steps[env_ids] - frame_offsets, lengths - 1)
        failed = episode_reset & self._env.termination_manager.terminated[env_ids]
        failure_bins = clip_bin_starts + local_frames * self._clip_bin_counts[clip_ids] // lengths
        self._current_bin_failed.scatter_add_(0, failure_bins, failed.to(self._current_bin_failed.dtype))

        weights = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / self.bin_count
        weights = (weights[self._smoothing_bins] * self.kernel).sum(dim=1)
        cdf = torch.nn.functional.pad(weights.cumsum(0, dtype=torch.float64), (1, 0))
        lower = torch.where(episode_reset, 0, clip_bin_starts)
        upper = torch.where(episode_reset, self.bin_count, clip_bin_ends)
        draw = torch.rand(len(env_ids), device=self.device, dtype=cdf.dtype)
        draw = cdf[lower] + draw * (cdf[upper] - cdf[lower])
        sampled_bins = torch.searchsorted(cdf[1:], draw, right=True)
        sampled_bins = torch.minimum(sampled_bins, upper - 1)

        clip_ids = self._bin_motion_ids[sampled_bins]
        local_bins = sampled_bins - self._clip_bin_starts[clip_ids]
        lengths = self.motion.lengths[clip_ids]
        counts = self._clip_bin_counts[clip_ids]
        # These integer boundaries are the inverse of the failure-bin mapping.
        first_frame = (local_bins * lengths + counts - 1) // counts
        end_frame = ((local_bins + 1) * lengths + counts - 1) // counts
        frame = first_frame + (torch.rand(len(env_ids), device=self.device) * (end_frame - first_frame)).long()
        if self.cfg.fixed_start_step is not None:
            frame.fill_(self.cfg.fixed_start_step)
        self.motion_ids[env_ids] = clip_ids
        self.time_steps[env_ids] = self.motion.offsets[clip_ids] + frame

        probabilities = weights / weights.sum()
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        top_probability, top_bin = probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = entropy / math.log(max(2, self.bin_count))
        self.metrics["sampling_top1_prob"][:] = top_probability
        self.metrics["sampling_top1_bin"][:] = top_bin.float() / self.bin_count

    def _update_command(self):
        self.time_steps += 1
        clip_ends = self.motion.offsets[self.motion_ids] + self.motion.lengths[self.motion_ids]
        if self.cfg.playback_mode:
            self.time_steps = torch.minimum(self.time_steps, clip_ends - 1)
        else:
            finished_ids = (self.time_steps >= clip_ends).nonzero().flatten()
            self._resample_command(finished_ids)

        anchor_pos = self.anchor_pos_w[:, None, :]
        robot_anchor_pos = self.robot_anchor_pos_w[:, None, :].clone()
        robot_anchor_pos[..., 2] = anchor_pos[..., 2]
        yaw = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        body_quat = self.body_quat_w
        yaw = yaw[:, None, :].expand_as(body_quat)
        self.body_quat_relative_w = quat_mul(yaw, body_quat)
        self.body_pos_relative_w = robot_anchor_pos + quat_apply(yaw, self.body_pos_w - anchor_pos)

        self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
        self._current_bin_failed.zero_()


@configclass
class GeneralMotionCommandCfg(MotionCommandCfg):
    """Use a sorted directory of NPZ clips with the existing motion command interface."""

    class_type: type = GeneralMotionCommand
    motion_file: str | None = None
    motion_dir: str = MISSING
    playback_mode: bool = False
    end_hold_s: float = 3.0
    """Seconds of static last-frame hold appended to every clip (0 disables)."""
