from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from whole_body_tracking.tasks.tracking.hoi_mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.hoi_mdp.rewards import _get_body_indexes


def bad_anchor_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold


def bad_anchor_ori(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, threshold: float
) -> torch.Tensor:
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    command: MotionCommand = env.command_manager.get_term(command_name)
    motion_projected_gravity_b = math_utils.quat_apply_inverse(command.anchor_quat_w, asset.data.GRAVITY_VEC_W)

    robot_projected_gravity_b = math_utils.quat_apply_inverse(command.robot_anchor_quat_w, asset.data.GRAVITY_VEC_W)

    return (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold


def bad_motion_body_pos(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return torch.any(error > threshold, dim=-1)


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    return torch.any(error > threshold, dim=-1)


def object_far(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """Check world-space box center error and record this step before success is evaluated."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.record_object_tracking_step() > threshold


def object_ori_far(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """Box orientation error (rad, world frame) above threshold, e.g. a box that turned over in the grip."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return math_utils.quat_error_magnitude(command.box.data.root_quat_w, command.object_quat_w) > threshold

def task_success(
    env: ManagerBasedRLEnv,
    command_name: str,
    object_threshold: float = 0.05,
) -> torch.Tensor:
    """Check the episode's mean world-space box center error at its time limit."""

    # Only judge success at the end of an episode.
    reached_episode_end = env.episode_length_buf >= env.max_episode_length

    # Configure after all failure terms, including object_far, which records the final sample.
    no_failure = ~env.termination_manager.terminated

    command: MotionCommand = env.command_manager.get_term(command_name)
    object_close = (command.object_error_count > 0) & (command.mean_object_position_error <= object_threshold)
    return reached_episode_end & no_failure & object_close


