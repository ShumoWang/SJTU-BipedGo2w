"""Append a smooth retreat-and-hold phase to a completed PedHOI reference.

The payload remains fixed after release.  The robot retreats along its final
heading, the rear-wheel phases are integrated consistently with that motion,
and all velocity/acceleration and rolling-audit fields are recomputed.  The
input file is never overwritten unless the caller explicitly chooses the same
output path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT.parent / "GMR/assets/unitree_go2w/go2w.xml"
WHEEL_RADIUS_M = 0.086
REAR_WHEEL_DOF_INDICES = (11, 15)


def _smoothstep5(x: np.ndarray) -> np.ndarray:
    """Quintic blend with zero velocity and acceleration at both ends."""
    return x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


def _velocities(model: mujoco.MjModel, qpos: np.ndarray, dt: float) -> np.ndarray:
    qvel = np.zeros((len(qpos), model.nv), dtype=np.float64)
    for i in range(len(qpos)):
        lo = max(i - 1, 0)
        hi = min(i + 1, len(qpos) - 1)
        mujoco.mj_differentiatePos(model, qvel[i], (hi - lo) * dt, qpos[lo], qpos[hi])
    return qvel


def _rolling_audit(model: mujoco.MjModel, qpos: np.ndarray, fps: float) -> np.ndarray:
    """Match the five-column rear-wheel audit used by the PedHOI pipeline."""
    data = mujoco.MjData(model)
    qvel = _velocities(model, qpos, 1.0 / fps)
    rows = []
    for frame, (q, v) in enumerate(zip(qpos, qvel)):
        data.qpos[:] = q
        data.qvel[:] = v
        mujoco.mj_forward(model, data)
        root_rotation = R.from_quat(q[[4, 5, 6, 3]])
        forward = root_rotation.apply([0.0, 0.0, -1.0])
        forward[2] = 0.0
        forward /= np.linalg.norm(forward)
        row = []
        for name in ("RL", "RR"):
            joint_id = model.joint(name + "_wheel_joint").id
            body_id = model.body(name + "_wheel_link").id
            axle_axis = data.xaxis[joint_id].copy()
            normal = np.array([0.0, 0.0, 1.0])
            lateral = axle_axis.copy()
            lateral[2] = 0.0
            lateral /= np.linalg.norm(lateral)
            rolling = np.cross(lateral, normal)
            radial = normal - axle_axis[2] * axle_axis
            radial = -WHEEL_RADIUS_M * radial / np.linalg.norm(radial)
            contact_point = data.xanchor[joint_id] + radial
            jacobian = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jacobian, None, contact_point, body_id)
            contact_velocity = jacobian @ qvel[frame]
            toe_angle = np.degrees(
                np.arctan2(
                    np.dot(rolling, np.cross(normal, forward)),
                    np.dot(rolling, forward),
                )
            )
            row.append(
                [
                    contact_velocity @ lateral,
                    contact_velocity @ rolling,
                    np.linalg.norm(contact_velocity[:2]),
                    contact_point[2],
                    toe_angle,
                ]
            )
        rows.append(row)
    return np.asarray(rows)


def _object_angular_velocity_w(object_quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    rotations = R.from_quat(object_quat_wxyz[:, [1, 2, 3, 0]])
    omega = np.zeros((len(rotations), 3), dtype=np.float64)
    if len(rotations) == 1:
        return omega
    omega[0] = (rotations[1] * rotations[0].inv()).as_rotvec() / dt
    omega[-1] = (rotations[-1] * rotations[-2].inv()).as_rotvec() / dt
    if len(rotations) > 2:
        omega[1:-1] = (rotations[2:] * rotations[:-2].inv()).as_rotvec() / (2.0 * dt)
    return omega


def extend_reference(
    input_path: str | Path,
    output_path: str | Path,
    robot_xml: str | Path = DEFAULT_MODEL,
    retreat_distance_m: float = 0.35,
    retreat_duration_s: float = 2.0,
    hold_duration_s: float = 1.5,
) -> dict:
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    robot_xml = Path(robot_xml).resolve()
    source = np.load(input_path, allow_pickle=False)
    motion = {key: source[key].copy() for key in source.files}

    required = {"fps", "qpos", "object_pos", "object_quat", "grip_blend", "jaw_gap"}
    missing = sorted(required.difference(motion))
    if missing:
        raise KeyError(f"Missing required PedHOI fields: {missing}")

    fps = float(np.asarray(motion["fps"]).item())
    qpos = np.asarray(motion["qpos"], dtype=np.float64)
    old_frames = len(qpos)
    if qpos.shape[1] != 23:
        raise ValueError(f"Expected Go2W qpos shape (T, 23), got {qpos.shape}")
    if float(motion["grip_blend"][-1]) > 1.0e-3:
        raise ValueError("The source reference still has an active grip at its final frame.")
    if retreat_distance_m <= 0 or retreat_duration_s <= 0 or hold_duration_s < 0:
        raise ValueError("Retreat distance/duration must be positive and hold duration non-negative.")

    retreat_frames = int(round(retreat_duration_s * fps))
    hold_frames = int(round(hold_duration_s * fps))
    appended_frames = retreat_frames + hold_frames
    if retreat_frames < 2:
        raise ValueError("Retreat duration is too short for the selected frame rate.")

    final_qpos = qpos[-1].copy()
    final_rotation = R.from_quat(final_qpos[[4, 5, 6, 3]])
    forward = final_rotation.apply([0.0, 0.0, -1.0])
    forward[2] = 0.0
    forward /= np.linalg.norm(forward)

    phase = np.arange(1, appended_frames + 1, dtype=np.float64)
    retreat_u = np.clip(phase / retreat_frames, 0.0, 1.0)
    retreat_blend = _smoothstep5(retreat_u)
    signed_travel = -retreat_distance_m * retreat_blend

    extension_qpos = np.repeat(final_qpos[None, :], appended_frames, axis=0)
    extension_qpos[:, :2] += signed_travel[:, None] * forward[None, :2]
    for dof_index in REAR_WHEEL_DOF_INDICES:
        extension_qpos[:, 7 + dof_index] += signed_travel / WHEEL_RADIUS_M
    qpos_extended = np.concatenate((qpos, extension_qpos), axis=0)
    new_frames = len(qpos_extended)

    def repeat_last(value: np.ndarray) -> np.ndarray:
        tail = np.repeat(value[-1:], appended_frames, axis=0)
        return np.concatenate((value, tail), axis=0)

    # Extend every time-indexed field conservatively first.  Dynamic and pose
    # fields are overwritten below with their physically consistent values.
    for key, value in list(motion.items()):
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == old_frames:
            motion[key] = repeat_last(value)

    dt = 1.0 / fps
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    qvel = _velocities(model, qpos_extended, dt)
    qacc = np.gradient(qvel, dt, axis=0)

    motion["qpos"] = qpos_extended
    motion["qvel"] = qvel
    motion["qacc"] = qacc
    motion["time"] = np.arange(new_frames, dtype=np.float64) / fps
    motion["root_pos"] = qpos_extended[:, :3]
    # Legacy root_rot is xyzw; explicit robot_root_quat_wxyz remains wxyz.
    motion["root_rot"] = qpos_extended[:, [4, 5, 6, 3]]
    motion["dof_pos"] = qpos_extended[:, 7:]
    if "robot_root_quat_wxyz" in motion:
        motion["robot_root_quat_wxyz"] = qpos_extended[:, 3:7]

    object_pos = np.asarray(motion["object_pos"], dtype=np.float64)
    object_quat = np.asarray(motion["object_quat"], dtype=np.float64)
    motion["object_lin_vel"] = np.gradient(object_pos, dt, axis=0)
    motion["object_ang_vel_world"] = _object_angular_velocity_w(object_quat, dt)
    if "object_quat_wxyz" in motion:
        motion["object_quat_wxyz"] = object_quat

    if "axle_xy" in motion:
        old_axle = np.asarray(source["axle_xy"], dtype=np.float64)
        extension_axle = np.repeat(old_axle[-1:], appended_frames, axis=0)
        extension_axle += signed_travel[:, None] * forward[None, :2]
        motion["axle_xy"] = np.concatenate((old_axle, extension_axle), axis=0)

    local_forward_speed = qvel[:, :2] @ forward[:2]
    motion["forward_speed"] = local_forward_speed
    motion["yaw_rate"] = np.zeros(new_frames, dtype=np.float64)
    if "yaw_rate" in source:
        motion["yaw_rate"][:old_frames] = source["yaw_rate"]
    motion["wheel_metrics"] = _rolling_audit(model, qpos_extended, fps)

    motion["grip_blend"][old_frames:] = 0.0
    motion["jaw_gap"][old_frames:] = max(float(source["jaw_gap"][-1]), 0.045)
    if "source_time" in motion:
        motion["source_time"][old_frames:] = source["source_time"][-1]

    post_action_phase = np.zeros(new_frames, dtype=np.int8)
    post_action_phase[old_frames : old_frames + retreat_frames] = 1
    post_action_phase[old_frames + retreat_frames :] = 2
    post_action_time = np.zeros(new_frames, dtype=np.float64)
    post_action_time[old_frames:] = np.arange(1, appended_frames + 1) / fps
    motion["post_action_phase"] = post_action_phase
    motion["post_action_time"] = post_action_time

    rolling = motion["wheel_metrics"]
    extension_metrics = rolling[old_frames:]
    max_planar_slip = float(np.max(extension_metrics[:, :, 2]))
    max_ground_gap = float(np.max(np.abs(extension_metrics[:, :, 3])))
    final_box_distance = float(np.linalg.norm(motion["object_pos"][-1, :2] - qpos_extended[-1, :2]))
    post_action_ready = bool(max_planar_slip < 0.003 and max_ground_gap < 1.0e-5)
    motion["post_action_kinematic_ready"] = np.asarray(post_action_ready)

    settings = {
        "retreat_distance_m": retreat_distance_m,
        "retreat_duration_s": retreat_duration_s,
        "hold_duration_s": hold_duration_s,
        "rear_wheel_radius_m": WHEEL_RADIUS_M,
        "object_behavior": "fixed at final released pose",
    }
    motion["post_action_json"] = np.asarray(json.dumps(settings))
    if "metadata_json" in motion:
        metadata = json.loads(str(np.asarray(motion["metadata_json"]).item()))
        metadata["post_action"] = settings
        motion["metadata_json"] = np.asarray(json.dumps(metadata))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".tmp.npz")
    np.savez(temporary_path, **motion)
    temporary_path.replace(output_path)

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "fps": fps,
        "original_frames": old_frames,
        "extended_frames": new_frames,
        "original_duration_s": (old_frames - 1) / fps,
        "extended_duration_s": (new_frames - 1) / fps,
        "final_robot_object_xy_distance_m": final_box_distance,
        "post_action_planar_slip_max_m_s": max_planar_slip,
        "post_action_ground_gap_max_m": max_ground_gap,
        "post_action_kinematic_ready": post_action_ready,
        **settings,
    }
    report_path = output_path.with_suffix(".post_action.json")
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="PedHOI reference.npz or episode.npz")
    parser.add_argument("--output", required=True, help="Extended NPZ output; input is not overwritten by default")
    parser.add_argument("--robot-xml", default=str(DEFAULT_MODEL))
    parser.add_argument("--retreat-distance", type=float, default=0.35)
    parser.add_argument("--retreat-duration", type=float, default=2.0)
    parser.add_argument("--hold-duration", type=float, default=1.5)
    args = parser.parse_args()
    report = extend_reference(
        input_path=args.input,
        output_path=args.output,
        robot_xml=args.robot_xml,
        retreat_distance_m=args.retreat_distance,
        retreat_duration_s=args.retreat_duration,
        hold_duration_s=args.hold_duration,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["post_action_kinematic_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
