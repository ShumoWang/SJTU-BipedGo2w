from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import RigidObject
import isaaclab.utils.math as math_utils

from whole_body_tracking.tasks.tracking.hoi_mdp.commands import MotionCommand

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

def limit_box_distance(robot_pos_w: torch.Tensor, box_pos_w: torch.Tensor, max_distance: float | None) -> torch.Tensor:
    """Pull a box that is horizontally farther than max_distance from the robot in to that distance, same direction."""
    if max_distance is None:
        return box_pos_w
    offset = box_pos_w[:, :2] - robot_pos_w[:, :2]
    scale = (max_distance / offset.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
    return torch.cat([robot_pos_w[:, :2] + scale * offset, box_pos_w[:, 2:]], dim=-1)


def cube_root_pos_b(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("CarryCube"),
    max_distance: float | None = None,
) -> torch.Tensor:
    """Cube root position expressed in the robot root frame, optionally limited in distance (see limit_box_distance)."""
    robot: RigidObject = env.scene["robot"]
    cube: RigidObject = env.scene[asset_cfg.name]
    position_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        limit_box_distance(robot.data.root_pos_w, cube.data.root_pos_w, max_distance),
        cube.data.root_quat_w,
    )
    return position_b


def cube_root_quat_b(
    env: ManagerBasedEnv,
    make_quat_unique: bool = True,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("CarryCube"),
) -> torch.Tensor:
    """Cube root orientation expressed in the robot root frame."""
    robot: RigidObject = env.scene["robot"]
    cube: RigidObject = env.scene[asset_cfg.name]
    _, quaternion_b = subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        cube.data.root_pos_w,
        cube.data.root_quat_w,
    )
    return math_utils.quat_unique(quaternion_b) if make_quat_unique else quaternion_b

def future_motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str, times: list) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    future_pos_list = []

    for time in times:
        pos, _ = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.future_anchor_pos_w(time),
            command.future_anchor_quat_w(time),
        )
        future_pos_list.append(pos)

    return torch.cat(future_pos_list, dim=-1).view(env.num_envs, -1)

def future_motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str, times: list) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    future_ori_list = []

    for time in times:
        _, ori = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.future_anchor_pos_w(time),
            command.future_anchor_quat_w(time),
        )
        mat = matrix_from_quat(ori)
        ori_6d = mat[..., :2].reshape(mat.shape[0], -1)
        future_ori_list.append(ori_6d)

    return torch.cat(future_ori_list, dim=-1)

def future_object_pos_b(
    env: ManagerBasedEnv, command_name: str, times: list, max_distance: float | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot: RigidObject = env.scene["robot"]

    future_pos_list = []

    for time in times:
        pos, _ = subtract_frame_transforms(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
            limit_box_distance(robot.data.root_pos_w, command.future_object_pos_w(time), max_distance),
            command.future_object_quat_w(time),
        )
        future_pos_list.append(pos)

    return torch.cat(future_pos_list, dim=-1).view(env.num_envs, -1)

def future_object_ori_b(env: ManagerBasedEnv, command_name: str, times: list) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot: RigidObject = env.scene["robot"]

    future_ori_list = []

    for time in times:
        _, ori = subtract_frame_transforms(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
            command.future_object_pos_w(time),
            command.future_object_quat_w(time),
        )
        mat = matrix_from_quat(ori)
        ori_6d = mat[..., :2].reshape(mat.shape[0], -1)
        future_ori_list.append(ori_6d)

    return torch.cat(future_ori_list, dim=-1)

def future_joint_pos_rel(env: ManagerBasedEnv, command_name: str, times: list) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot: RigidObject = env.scene["robot"]

    future_pos_list = []

    for time in times:
        pos = command.future_joint_pos(time)
        pos = pos - robot.data.joint_pos
        future_pos_list.append(pos)

    return torch.cat(future_pos_list, dim=-1).view(env.num_envs, -1)

def future_joint_pos_rel_without_wheel(
    env: ManagerBasedEnv,
    command_name: str,
    times: list,
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*_wheel_joint"]),
) -> torch.Tensor:
    """future_joint_pos_rel with the wheel joints zeroed in every future step."""
    values = future_joint_pos_rel(env, command_name, times)
    values = values.view(env.num_envs, len(times), -1)
    values[:, :, wheel_asset_cfg.joint_ids] = 0.0
    return values.reshape(env.num_envs, -1)

def future_joint_vel_rel(env: ManagerBasedEnv, command_name: str, times: list) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    robot: RigidObject = env.scene["robot"]

    future_vel_list = []

    for time in times:
        vel = command.future_joint_vel(time)
        vel = vel - robot.data.joint_vel
        future_vel_list.append(vel)

    return torch.cat(future_vel_list, dim=-1).view(env.num_envs, -1)