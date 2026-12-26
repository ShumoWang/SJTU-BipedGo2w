from __future__ import annotations

import os
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


# ---------------------------------------------------------------------------------------------
# Wheel joint positions (same approach as robot_lab's joint_pos_rel_without_wheel).
#
# Wheels are continuous joints, so their absolute angle carries no physical meaning and keeps
# growing as the robot drives. Feeding it to the policy makes behaviour depend on how far the
# wheels have rolled so far (e.g. the 2nd carry of a stitched motion, or any real robot whose
# encoders were not reset), so the wheel entries of every joint-position observation are zeroed.
# Wheel velocities stay observed. Dimensions are unchanged.
#
# Policies trained before this change saw absolute wheel angles; evaluate or play them with
# WBT_LEGACY_WHEEL_OBS=1 in the environment to restore the old observations.
# ---------------------------------------------------------------------------------------------

WHEEL_JOINT_NAMES = [".*_wheel_joint"]


def wheel_pos_obs_masked() -> bool:
    """True unless WBT_LEGACY_WHEEL_OBS=1 asks for the old, unmasked observations."""
    return os.environ.get("WBT_LEGACY_WHEEL_OBS", "0").lower() not in ("1", "true", "yes")


def joint_pos_rel_without_wheel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
) -> torch.Tensor:
    """Joint positions relative to the defaults, with the wheel joints set to zero."""
    asset = env.scene[asset_cfg.name]
    joint_pos_rel = asset.data.joint_pos - asset.data.default_joint_pos
    joint_pos_rel[:, wheel_asset_cfg.joint_ids] = 0.0
    return joint_pos_rel[:, asset_cfg.joint_ids]


def command_without_wheel_pos(
    env: ManagerBasedEnv,
    command_name: str,
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
) -> torch.Tensor:
    """Motion command [reference joint_pos, reference joint_vel] with the wheel joint_pos zeroed."""
    command = env.command_manager.get_command(command_name).clone()
    command[:, wheel_asset_cfg.joint_ids] = 0.0  # first half is joint_pos, in robot joint order
    return command


def mask_wheel_pos_terms(group_cfg, future_joint_pos_func=None) -> None:
    """Swap an observation group's joint-position terms for their wheel-masked versions."""

    def wheel_cfg() -> SceneEntityCfg:
        return SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)

    term = getattr(group_cfg, "command", None)
    if term is not None:
        term.func = command_without_wheel_pos
        term.params["wheel_asset_cfg"] = wheel_cfg()
    term = getattr(group_cfg, "joint_pos", None)
    if term is not None:
        term.func = joint_pos_rel_without_wheel
        term.params["wheel_asset_cfg"] = wheel_cfg()
    term = getattr(group_cfg, "future_joint_pos_rel", None)
    if term is not None:
        if future_joint_pos_func is None:
            raise ValueError("future_joint_pos_rel present but no wheel-masked version was given")
        term.func = future_joint_pos_func
        term.params["wheel_asset_cfg"] = wheel_cfg()
