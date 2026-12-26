"""Stitch PedHOI Go2W carry episodes into one reference that moves the same box several times.

Each later clip is moved by a planar rigid transform so that its box starts exactly where the
previous clip released it. Between clips the robot, balancing on its rear wheels, backs away from
the box, turns, drives, turns and approaches the next pick-up pose. The rear-wheel angles follow
that motion without slip and the box stays at rest. The output is a PedHOI-style episode NPZ
(input of pedhoi_to_npz.py) plus a JSON report.

    python scripts/stitch_multi_carry.py --episodes_dir ../BipedGo2w/PedHOI/runs/ground_carry_timescale2_consolidated74 \
        --clips sub8_largebox_026 sub3_largebox_004 ... --output motions/multi_carry/carry3.episode.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

PEDHOI = Path(__file__).resolve().parents[2] / "BipedGo2w" / "PedHOI"
sys.path.insert(0, str(PEDHOI))
from pedhoi.extend_reference import (  # noqa: E402
    DEFAULT_MODEL, REAR_WHEEL_DOF_INDICES, WHEEL_RADIUS_M, _object_angular_velocity_w, _rolling_audit, _smoothstep5,
)

WHEEL_DOFS = (3, 7, 11, 15)
LEG_DOFS = tuple(i for i in range(16) if i not in WHEEL_DOFS)
RL_WHEEL, RR_WHEEL = REAR_WHEEL_DOF_INDICES
FIELDS = ("qpos", "object_pos", "object_quat_wxyz", "contact_targets", "grip_blend", "jaw_gap")


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rz(angle):
    return R.from_euler("z", angle)


def heading(quat_wxyz):
    forward = R.from_quat(quat_wxyz[[1, 2, 3, 0]]).apply([0.0, 0.0, -1.0])
    return float(np.arctan2(forward[1], forward[0]))


def box_yaw(quat_wxyz):
    return float(R.from_quat(quat_wxyz[[1, 2, 3, 0]]).as_euler("zyx")[0])


def load_clip(directory: Path, name: str) -> dict:
    with np.load(directory / name / "episode.npz", allow_pickle=False) as source:
        clip = {key: np.asarray(source[key], dtype=np.float64) for key in FIELDS}
        clip["fps"] = float(source["fps"])
        clip["object_half_size"] = np.asarray(source["object_half_size"])
        clip["object_mass"] = np.asarray(source["object_mass"])
        clip["joint_names"] = np.asarray(source["joint_names"])
    clip["name"] = name
    return clip


def transform_clip(clip: dict, angle: float, shift: np.ndarray, box_flip: bool) -> dict:
    """Rotate a clip about the world z axis by angle, then translate it by shift (xy)."""
    rotation = rz(angle)
    out = {key: value.copy() for key, value in clip.items() if isinstance(value, np.ndarray)}
    out["name"], out["fps"] = clip["name"], clip["fps"]
    qpos = out["qpos"]
    qpos[:, :3] = rotation.apply(qpos[:, :3])
    qpos[:, :2] += shift
    qpos[:, 3:7] = (rotation * R.from_quat(qpos[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
    out["object_pos"] = rotation.apply(out["object_pos"])
    out["object_pos"][:, :2] += shift
    box = rotation * R.from_quat(out["object_quat_wxyz"][:, [1, 2, 3, 0]])
    if box_flip:  # the box is symmetric under a half turn about its own z axis
        box = box * rz(np.pi)
    out["object_quat_wxyz"] = box.as_quat()[:, [3, 0, 1, 2]]
    points = out["contact_targets"].reshape(-1, 3)
    points = rotation.apply(points)
    points[:, :2] += shift
    out["contact_targets"] = points.reshape(out["contact_targets"].shape)
    return out


def align(previous_end: dict, clip: dict) -> tuple[float, np.ndarray, bool]:
    """Transform that puts the clip's first box pose onto the previous clip's last box pose.

    Of the two box-symmetric choices, keep the one whose robot heading change is smaller.
    """
    target_yaw = box_yaw(previous_end["object_quat_wxyz"])
    source_yaw = box_yaw(clip["object_quat_wxyz"][0])
    best = None
    for flip in (False, True):
        angle = wrap(target_yaw - source_yaw - (np.pi if flip else 0.0))
        start_heading = heading(clip["qpos"][0, 3:7]) + angle
        cost = abs(wrap(start_heading - heading(previous_end["qpos"][3:7])))
        if best is None or cost < best[0]:
            best = (cost, angle, flip)
    _, angle, flip = best
    shift = previous_end["object_pos"][:2] - rz(angle).apply(clip["object_pos"][0])[:2]
    return angle, shift, flip


def plan_transition(start: np.ndarray, end: np.ndarray, standoff: float, speed: float, yaw_rate: float, fps: float):
    """Segments (kind, frames, start pose, amount) from robot pose start to end, both (x, y, heading)."""
    def frames_for(amount, rate, minimum):
        return max(int(np.ceil(max(1.875 * abs(amount) / rate, minimum) * fps)), 2)

    p0, h0 = start[:2], start[2]
    p1 = p0 - standoff * np.array([np.cos(h0), np.sin(h0)])
    p3, h3 = end[:2], end[2]
    p2 = p3 - standoff * np.array([np.cos(h3), np.sin(h3)])
    segments = [("drive", frames_for(standoff, speed, 1.2), (p0, h0), -standoff)]
    gap = p2 - p1
    distance = float(np.linalg.norm(gap))
    h1 = h0
    if distance > 1e-4:
        direction = float(np.arctan2(gap[1], gap[0]))
        forward_turn, backward_turn = wrap(direction - h0), wrap(direction + np.pi - h0)
        signed = distance
        if abs(backward_turn) < abs(forward_turn):
            direction, signed = direction + np.pi, -distance
        turn = wrap(direction - h0)
        segments.append(("turn", frames_for(turn, yaw_rate, 0.6), (p1, h0), turn))
        h1 = h0 + turn
        segments.append(("drive", frames_for(distance, speed, 0.8), (p1, h1), signed))
    turn = wrap(h3 - h1)
    segments.append(("turn", frames_for(turn, yaw_rate, 0.6), (p2, h1), turn))
    segments.append(("drive", frames_for(standoff, speed, 1.2), (p2, h1 + turn), standoff))

    # Direct option: after backing away, face the next pick-up pose, drive to it and finish with a
    # small turn beside the box. Used when it is shorter and that last turn stays small.
    direct = p3 - p1
    direction = float(np.arctan2(direct[1], direct[0]))
    first, last = wrap(direction - h0), wrap(h3 - direction)
    if abs(last) <= np.radians(20.0):
        option = [segments[0],
                  ("turn", frames_for(first, yaw_rate, 0.6), (p1, h0), first),
                  ("drive", frames_for(np.linalg.norm(direct), speed, 1.2), (p1, h0 + first), float(np.linalg.norm(direct))),
                  ("turn", frames_for(last, yaw_rate, 0.6), (p3, h0 + first), last)]
        if sum(f for _, f, _, _ in option) < sum(f for _, f, _, _ in segments):
            return option
    return segments


def pose_of(qpos):
    return np.array([qpos[0], qpos[1], heading(qpos[3:7])])


def build_transition(end_q: np.ndarray, next_q: np.ndarray, segments, half_track: float, turn_sign: float):
    """qpos frames strictly between end_q and next_q, following the planned segments."""
    tilt_from = rz(-heading(end_q[3:7])) * R.from_quat(end_q[[4, 5, 6, 3]])
    tilt_to = rz(-heading(next_q[3:7])) * R.from_quat(next_q[[4, 5, 6, 3]])
    tilt_slerp = Slerp([0.0, 1.0], R.concatenate([tilt_from, tilt_to]))
    blend_frames = segments[0][1]  # change posture while backing away from the box

    frames, wheels = [], end_q[7:][list(WHEEL_DOFS)].copy()
    rear = {RL_WHEEL: end_q[7 + RL_WHEEL], RR_WHEEL: end_q[7 + RR_WHEEL]}
    index = 0
    for kind, count, (origin, base_heading), amount in segments:
        for i in range(1, count + 1):
            u = float(_smoothstep5(np.array(i / count)))
            if kind == "drive":
                xy = origin + amount * u * np.array([np.cos(base_heading), np.sin(base_heading)])
                yaw, travel, turn = base_heading, amount * u, 0.0
            else:
                xy, yaw, travel, turn = origin, base_heading + amount * u, 0.0, amount * u
            b = min((index + 1) / blend_frames, 1.0)
            b = float(_smoothstep5(np.array(b)))
            q = end_q.copy()
            q[:2] = xy
            q[2] = (1 - b) * end_q[2] + b * next_q[2]
            q[3:7] = (rz(yaw) * tilt_slerp(b)).as_quat()[[3, 0, 1, 2]]
            q[7:][list(LEG_DOFS)] = (1 - b) * end_q[7:][list(LEG_DOFS)] + b * next_q[7:][list(LEG_DOFS)]
            q[7:][list(WHEEL_DOFS)] = wheels
            q[7 + RL_WHEEL] = rear[RL_WHEEL] + (travel - turn_sign * half_track * turn) / WHEEL_RADIUS_M
            q[7 + RR_WHEEL] = rear[RR_WHEEL] + (travel + turn_sign * half_track * turn) / WHEEL_RADIUS_M
            frames.append(q)
            index += 1
        rear = {RL_WHEEL: frames[-1][7 + RL_WHEEL], RR_WHEEL: frames[-1][7 + RR_WHEEL]}
    return np.asarray(frames)


def rear_half_track(model, qpos):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    left = data.xpos[model.body("RL_wheel_link").id]
    right = data.xpos[model.body("RR_wheel_link").id]
    return 0.5 * float(np.linalg.norm((left - right)[:2]))


def rear_contact_points(model, data, q):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    points = []
    for name in ("RL", "RR"):
        axle = data.xaxis[model.joint(name + "_wheel_joint").id]
        radial = np.array([0.0, 0.0, 1.0]) - axle[2] * axle
        points.append(data.xanchor[model.joint(name + "_wheel_joint").id] - WHEEL_RADIUS_M * radial / np.linalg.norm(radial))
    return np.asarray(points)


def roll_rear_wheels(model, previous_q, bridge):
    """Set rear-wheel angles from the forward travel of each wheel's ground contact point (no slip)."""
    data = mujoco.MjData(model)
    bridge = bridge.copy()
    last_q, last_points = previous_q, rear_contact_points(model, data, previous_q)
    for q in bridge:
        points = rear_contact_points(model, data, q)
        h = heading(q[3:7])
        forward = np.array([np.cos(h), np.sin(h), 0.0])
        for k, dof in enumerate(REAR_WHEEL_DOF_INDICES):
            q[7 + dof] = last_q[7 + dof] + (points[k] - last_points[k]) @ forward / WHEEL_RADIUS_M
        last_q, last_points = q, points
    return bridge


def settle_on_ground(model, qpos, fps):
    """Shift root height so both rear-wheel contact points sit on z = 0 on average."""
    audit = _rolling_audit(model, qpos, fps)
    qpos = qpos.copy()
    qpos[:, 2] -= audit[:, :, 3].mean(axis=1)
    return qpos


def stitch(clips, args, model, turn_sign):
    pieces = {key: [clips[0][key]] for key in FIELDS}
    segments_report, cursor = [], len(clips[0]["qpos"])
    segments_report.append({"kind": "carry", "clip": clips[0]["name"], "start": 0, "end": cursor})
    previous = {key: clips[0][key][-1] for key in FIELDS}
    fps = clips[0]["fps"]
    for clip in clips[1:]:
        angle, shift, flip = align(previous, clip)
        moved = transform_clip(clip, angle, shift, flip)
        plan = plan_transition(pose_of(previous["qpos"]), pose_of(moved["qpos"][0]),
                               args.standoff, args.speed, args.yaw_rate, fps)
        half_track = rear_half_track(model, previous["qpos"])
        bridge = build_transition(previous["qpos"], moved["qpos"][0], plan, half_track, turn_sign)
        # The last planned frame is the next clip's first frame; keep the wheel angles reached so far.
        last_wheels = bridge[-1, 7:][list(WHEEL_DOFS)].copy()
        bridge[-1] = moved["qpos"][0]
        bridge[-1, 7:][list(WHEEL_DOFS)] = last_wheels
        bridge = settle_on_ground(model, bridge, fps)
        bridge = roll_rear_wheels(model, previous["qpos"], bridge)
        # Continue the wheel angles of the next clip from the end of the transition.
        offset = bridge[-1, 7:][list(WHEEL_DOFS)] - moved["qpos"][0, 7:][list(WHEEL_DOFS)]
        moved["qpos"][:, 7:][:, list(WHEEL_DOFS)] += offset
        bridge = bridge[:-1]
        n = len(bridge)
        pieces["qpos"] += [bridge, moved["qpos"]]
        pieces["object_pos"] += [np.repeat(previous["object_pos"][None], n, 0), moved["object_pos"]]
        pieces["object_quat_wxyz"] += [np.repeat(previous["object_quat_wxyz"][None], n, 0), moved["object_quat_wxyz"]]
        pieces["contact_targets"] += [np.repeat(previous["contact_targets"][None], n, 0), moved["contact_targets"]]
        pieces["grip_blend"] += [np.zeros(n), moved["grip_blend"]]
        pieces["jaw_gap"] += [np.full(n, previous["jaw_gap"]), moved["jaw_gap"]]
        segments_report.append({"kind": "transition", "start": cursor, "end": cursor + n,
                                "plan": [(kind, frames, float(amount)) for kind, frames, _, amount in plan]})
        cursor += n
        segments_report.append({"kind": "carry", "clip": clip["name"], "start": cursor, "end": cursor + len(moved["qpos"]),
                                "rotation_deg": float(np.degrees(angle)), "shift_m": shift.tolist(), "box_half_turn": flip})
        cursor += len(moved["qpos"])
        previous = {key: moved[key][-1] for key in FIELDS}
    return {key: np.concatenate(value) for key, value in pieces.items()}, segments_report


def transition_cost(a, b, args):
    angle, shift, flip = align({key: a[key][-1] for key in FIELDS}, b)
    moved = transform_clip(b, angle, shift, flip)
    plan = plan_transition(pose_of(a["qpos"][-1]), pose_of(moved["qpos"][0]), args.standoff, args.speed, args.yaw_rate, a["fps"])
    return sum(frames for _, frames, _, _ in plan) / a["fps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes_dir", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", help="Clips in carry order. Omit to choose automatically.")
    parser.add_argument("--candidates", nargs="+", help="Clip names the automatic choice may use.")
    parser.add_argument("--carries", type=int, default=3)
    parser.add_argument("--standoff", type=float, default=0.3, help="Back-off distance from each pick/place pose (m).")
    parser.add_argument("--speed", type=float, default=0.25, help="Average transition speed bound (m/s).")
    parser.add_argument("--yaw_rate", type=float, default=0.6, help="Average transition yaw-rate bound (rad/s).")
    parser.add_argument("--robot_xml", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.robot_xml))
    if args.clips:
        names = args.clips
    else:
        pool = {name: load_clip(args.episodes_dir, name) for name in args.candidates}
        pair = {(a, b): transition_cost(pool[a], pool[b], args) for a, b in itertools.permutations(pool, 2)}
        best = None
        for order in itertools.permutations(pool, args.carries):
            cost = sum(pair[a, b] for a, b in zip(order, order[1:]))
            if best is None or cost < best[0]:
                best = (cost, order)
        names = list(best[1])
        print(f"Chosen order {names}, transitions {best[0]:.1f} s in total")
    clips = [load_clip(args.episodes_dir, name) for name in names]
    fps = clips[0]["fps"]
    if any(clip["fps"] != fps for clip in clips):
        raise ValueError("All clips must share one frame rate")

    # Pick the turning sign of the rear wheels that rolls without slip.
    results = []
    for turn_sign in (1.0, -1.0):
        motion, segments = stitch(clips, args, model, turn_sign)
        audit = _rolling_audit(model, motion["qpos"], fps)
        transition_frames = np.concatenate([np.arange(s["start"], s["end"]) for s in segments if s["kind"] == "transition"])
        slip = float(audit[transition_frames][:, :, 2].max())
        results.append((slip, turn_sign, motion, segments, audit, transition_frames))
    slip, turn_sign, motion, segments, audit, transition_frames = min(results, key=lambda item: item[0])

    dt = 1.0 / fps
    qpos = motion["qpos"]
    episode = {
        "fps": np.asarray(fps),
        "qpos": qpos,
        "root_pos": qpos[:, :3],
        "robot_root_quat_wxyz": qpos[:, 3:7],
        "root_rot": qpos[:, [4, 5, 6, 3]],
        "dof_pos": qpos[:, 7:],
        "object_pos": motion["object_pos"],
        "object_quat": motion["object_quat_wxyz"],
        "object_quat_wxyz": motion["object_quat_wxyz"],
        "object_lin_vel": np.gradient(motion["object_pos"], dt, axis=0),
        "object_ang_vel_world": _object_angular_velocity_w(motion["object_quat_wxyz"], dt),
        "object_half_size": clips[0]["object_half_size"],
        "object_mass": clips[0]["object_mass"],
        "joint_names": clips[0]["joint_names"],
        "contact_targets": motion["contact_targets"],
        "grip_blend": motion["grip_blend"],
        "jaw_gap": motion["jaw_gap"],
        "wheel_metrics": audit,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **episode)

    box_steps = [float(np.linalg.norm(np.diff(motion["object_pos"], axis=0), axis=1).max())]
    report = {
        "clips": names, "fps": fps, "frames": len(qpos), "duration_s": len(qpos) / fps,
        "rear_wheel_turn_sign": turn_sign,
        "transition_planar_slip_max_m_s": slip,
        "transition_ground_gap_max_m": float(np.abs(audit[transition_frames][:, :, 3]).max()),
        "max_box_step_per_frame_m": box_steps[0],
        "max_root_step_per_frame_m": float(np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=1).max()),
        "max_joint_step_per_frame_rad": float(np.abs(np.diff(qpos[:, 7:][:, list(LEG_DOFS)], axis=0)).max()),
        "segments": segments,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "segments"}, indent=2))
    for segment in segments:
        print(segment)


if __name__ == "__main__":
    main()
