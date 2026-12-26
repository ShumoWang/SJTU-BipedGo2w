"""Generate "approach, align, then carry" references for Go2W standing on its rear wheels.

Each reference starts somewhere away from the box, drives / turns / arcs until the robot reaches the
first frame of a real PedHOI carry episode, then plays that episode unchanged (grasp, lift, carry,
place). The box rests where that episode expects it during the whole approach, so its position
always means something: it is the thing being approached.

How a maneuver is placed: the approach is a smooth body-velocity profile (rows of target forward
speed and yaw rate, joined by quintic ramps), integrated for the midpoint of the two rear-wheel
contact points. The whole path is then moved rigidly so that it ends exactly at the carry episode's
first pose. The standing posture is that first frame's posture, so the seam is continuous. Rear-wheel
angles follow the contact travel (no slip) and are shifted so they arrive at the episode's own wheel
angles, which keeps the carry part identical to the training data.

    python scripts/make_approach_refs.py --output_dir motions/approach/episodes
    python scripts/make_approach_refs.py --set unseen --output_dir motions/approach_unseen/episodes
    python scripts/pedhoi_to_npz.py --batch_summary motions/approach/episodes/summary.json \
        --output_dir motions/approach --input_fps 120 --headless
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stitch_multi_carry import FIELDS, WHEEL_DOFS, heading, load_clip, rear_contact_points, roll_rear_wheels, rz  # noqa: E402
from pedhoi.extend_reference import DEFAULT_MODEL, _object_angular_velocity_w, _rolling_audit, _smoothstep5  # noqa: E402

TURN_90 = np.pi / 2 / 0.7    # seconds at 0.7 rad/s for a 90 deg turn (ramps add no net angle)
TURN_45 = np.pi / 4 / 0.7
TURN_30 = np.pi / 6 / 0.7
TURN_180 = np.pi / 0.8       # seconds at 0.8 rad/s

# name: (carry episode, maneuver rows). Each row is (seconds, forward speed m/s, yaw rate rad/s),
# held for that long; the change to the next row is a quintic ramp of RAMP_S seconds.
APPROACHES = {
    "approach_forward_short": ("sub10_largebox_084", [(0.5, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "approach_forward_far": ("sub7_largebox_016", [(0.5, 0, 0), (4.0, 0.5, 0), (1.5, 0, 0)]),
    "approach_back_out_then_in": ("sub3_largebox_003", [(0.5, 0, 0), (2.0, -0.25, 0), (1.0, 0, 0), (4.0, 0.3, 0), (1.5, 0, 0)]),
    "approach_turn_left_90": ("sub12_largebox_071", [(0.5, 0, 0), (TURN_90, 0, 0.7), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "approach_turn_right_90": ("sub10_largebox_084", [(0.5, 0, 0), (TURN_90, 0, -0.7), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "approach_turn_around_180": ("sub7_largebox_016", [(0.5, 0, 0), (TURN_180, 0, 0.8), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "approach_offset_left": ("sub3_largebox_003", [(0.5, 0, 0), (TURN_45, 0, 0.7), (0.5, 0, 0), (3.0, 0.3, 0), (0.5, 0, 0),
                                                   (TURN_45, 0, -0.7), (0.5, 0, 0), (1.5, 0.25, 0), (1.5, 0, 0)]),
    "approach_offset_right": ("sub12_largebox_071", [(0.5, 0, 0), (TURN_45, 0, -0.7), (0.5, 0, 0), (3.0, 0.3, 0), (0.5, 0, 0),
                                                     (TURN_45, 0, 0.7), (0.5, 0, 0), (1.5, 0.25, 0), (1.5, 0, 0)]),
    "approach_arc_left": ("sub10_largebox_084", [(0.5, 0, 0), (4.0, 0.3, 0.35), (1.0, 0.2, 0), (1.5, 0, 0)]),
    "approach_arc_right": ("sub7_largebox_016", [(0.5, 0, 0), (4.0, 0.3, -0.35), (1.0, 0.2, 0), (1.5, 0, 0)]),
    "approach_align_in_place": ("sub3_largebox_003", [(0.5, 0, 0), (TURN_30, 0, 0.7), (1.0, 0, 0), (1.5, 0.15, 0), (1.5, 0, 0)]),
    "approach_detour": ("sub12_largebox_071", [(0.5, 0, 0), (2.0, -0.25, 0), (0.5, 0, 0), (TURN_90, 0, 0.7), (0.5, 0, 0),
                                               (3.0, 0.3, 0), (0.5, 0, 0), (TURN_90, 0, -0.7), (0.5, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
}
# Validation set, never trained on. Two kinds of novelty:
#  - new approach geometry (angles, curves, speeds, reversing) on carry clips that are in the training
#    set but were not used by any training approach;
#  - training-style approaches onto carry clips that are outside the training set entirely
#    ("<run dir>/<clip>" picks an episode from another PedHOI run under the runs folder).
TURN_135 = 3 * np.pi / 4 / 0.7
TURN_60 = np.pi / 3 / 0.7
TURN_20 = np.radians(20) / 0.5
HELDOUT_058 = "ground_carry_timescale2_heldout/sub10_largebox_058"
HELDOUT_015P = "ground_carry_timescale2_heldout_turn/sub16_largebox_015_pause"
UNSEEN_APPROACHES = {
    "unseen_turn_left_135": ("sub7_largebox_025", [(0.5, 0, 0), (TURN_135, 0, 0.7), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "unseen_turn_right_45": ("sub10_largebox_085", [(0.5, 0, 0), (TURN_45, 0, -0.7), (0.8, 0, 0), (3.5, 0.3, 0), (1.5, 0, 0)]),
    "unseen_s_curve": ("sub7_largebox_027", [(0.5, 0, 0), (3.0, 0.3, 0.35), (3.0, 0.3, -0.35), (1.0, 0.2, 0), (1.5, 0, 0)]),
    "unseen_reverse_turn_creep": ("sub10_largebox_035", [(0.5, 0, 0), (2.0, -0.25, 0), (0.5, 0, 0), (TURN_180, 0, 0.8),
                                                         (0.5, 0, 0), (2.0, 0.2, 0), (1.5, 0, 0)]),
    "unseen_fast_far": ("sub7_largebox_028", [(0.5, 0, 0), (3.5, 0.6, 0), (1.5, 0, 0)]),
    "unseen_tight_arc_right": ("sub7_largebox_046", [(0.5, 0, 0), (3.5, 0.2, -0.5), (1.0, 0.15, 0), (1.5, 0, 0)]),
    "unseen_diagonal_left_60": ("sub10_largebox_081", [(0.5, 0, 0), (TURN_60, 0, 0.7), (0.5, 0, 0), (3.0, 0.3, 0), (0.5, 0, 0),
                                                       (TURN_60, 0, -0.7), (0.5, 0, 0), (1.5, 0.2, 0), (1.5, 0, 0)]),
    "unseen_wiggle_align": ("sub3_largebox_028", [(0.5, 0, 0), (TURN_20, 0, 0.5), (0.3, 0, 0), (2 * TURN_20, 0, -0.5), (0.3, 0, 0),
                                                  (TURN_20, 0, 0.5), (0.5, 0, 0), (1.5, 0.15, 0), (1.5, 0, 0)]),
    "unseen_heldout058_forward": (HELDOUT_058, [(0.5, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "unseen_heldout058_turn_left_90": (HELDOUT_058, [(0.5, 0, 0), (TURN_90, 0, 0.7), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "unseen_heldout015p_turn_right_90": (HELDOUT_015P, [(0.5, 0, 0), (TURN_90, 0, -0.7), (0.8, 0, 0), (3.0, 0.3, 0), (1.5, 0, 0)]),
    "unseen_heldout015p_arc_left": (HELDOUT_015P, [(0.5, 0, 0), (4.0, 0.3, 0.35), (1.0, 0.2, 0), (1.5, 0, 0)]),
}
SETS = {"train": APPROACHES, "unseen": UNSEEN_APPROACHES}
RAMP_S = 1.0
CLEARANCE_M = 0.05  # robot body origins must stay this far outside the box during the approach


def velocity_profile(rows, fps):
    """Per-frame (v, w): piecewise-constant targets joined by quintic ramps."""
    total = sum(r[0] for r in rows)
    t = np.arange(int(round(total * fps)) + 1) / fps
    v, w = np.zeros_like(t), np.zeros_like(t)
    start, prev_v, prev_w = 0.0, 0.0, 0.0
    for seconds, target_v, target_w in rows:
        u = _smoothstep5(np.clip((t - start) / RAMP_S, 0.0, 1.0))
        v += (target_v - prev_v) * u
        w += (target_w - prev_w) * u
        start += seconds
        prev_v, prev_w = target_v, target_w
    return v, w


def integrate(v, w, fps):
    dt = 1.0 / fps
    yaw = np.concatenate([[0.0], np.cumsum(w[:-1] * dt)])
    xy = np.zeros((len(v), 2))
    for i in range(1, len(v)):
        mid = yaw[i - 1] + 0.5 * w[i - 1] * dt
        xy[i] = xy[i - 1] + v[i - 1] * dt * np.array([np.cos(mid), np.sin(mid)])
    return xy, yaw


def approach_frames(clip, rows, model, fps):
    """qpos of the approach; its last frame equals the clip's first frame."""
    q0 = clip["qpos"][0]
    h0 = heading(q0[3:7])
    tilt = rz(-h0) * R.from_quat(q0[[4, 5, 6, 3]])
    data = mujoco.MjData(model)
    axle0 = rear_contact_points(model, data, q0).mean(axis=0)[:2]
    axle_local = rz(-h0).apply([*(axle0 - q0[:2]), 0.0])[:2]

    v, w = velocity_profile(rows, fps)
    xy, yaw = integrate(v, w, fps)
    turn = h0 - yaw[-1]
    xy_w = rz(turn).apply(np.c_[xy - xy[-1], np.zeros(len(xy))])[:, :2] + axle0
    yaw_w = yaw + turn

    qpos = np.repeat(q0[None], len(v), 0)
    for i in range(len(v)):
        qpos[i, :2] = xy_w[i] - rz(yaw_w[i]).apply([*axle_local, 0.0])[:2]
        qpos[i, 3:7] = (rz(yaw_w[i]) * tilt).as_quat()[[3, 0, 1, 2]]
    qpos[-1] = q0
    qpos[1:] = roll_rear_wheels(model, qpos[0], qpos[1:])
    # arrive at the clip's own wheel angles
    qpos[:, 7:][:, list(WHEEL_DOFS)] += q0[7:][list(WHEEL_DOFS)] - qpos[-1, 7:][list(WHEEL_DOFS)]
    return qpos, v, w


def box_clearance(model, qpos, box_pos, box_quat_wxyz, half_size):
    """Smallest per-axis margin of any robot body origin outside the box (negative = inside)."""
    data = mujoco.MjData(model)
    box_r = R.from_quat(box_quat_wxyz[[1, 2, 3, 0]])
    worst = np.inf
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        local = np.abs(box_r.inv().apply(data.xpos[1:] - box_pos)) - half_size
        worst = min(worst, float(local.max(axis=1).min()))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes_dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "BipedGo2w/PedHOI/runs/ground_carry_timescale2_consolidated74")
    parser.add_argument("--robot_xml", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--set", choices=sorted(SETS), default="train", help="train: the 12 training approaches; unseen: validation.")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    runs_root = args.episodes_dir.parent

    model = mujoco.MjModel.from_xml_path(str(args.robot_xml))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clips, rows, report = {}, [], {}
    for name, (clip_name, maneuver) in SETS[args.set].items():
        if clip_name not in clips:
            if "/" in clip_name:
                run, short = clip_name.split("/")
                clips[clip_name] = load_clip(runs_root / run, short)
            else:
                clips[clip_name] = load_clip(args.episodes_dir, clip_name)
        clip = clips[clip_name]
        fps = clip["fps"]
        dt = 1.0 / fps
        approach, v, w = approach_frames(clip, maneuver, model, fps)
        n = len(approach) - 1  # the last approach frame is the clip's first frame
        motion = {
            "qpos": np.concatenate([approach[:-1], clip["qpos"]]),
            "object_pos": np.concatenate([np.repeat(clip["object_pos"][:1], n, 0), clip["object_pos"]]),
            "object_quat_wxyz": np.concatenate([np.repeat(clip["object_quat_wxyz"][:1], n, 0), clip["object_quat_wxyz"]]),
            "contact_targets": np.concatenate([np.repeat(clip["contact_targets"][:1], n, 0), clip["contact_targets"]]),
            "grip_blend": np.concatenate([np.zeros(n), clip["grip_blend"]]),
            "jaw_gap": np.concatenate([np.full(n, clip["jaw_gap"][0]), clip["jaw_gap"]]),
        }
        qpos = motion["qpos"]
        audit = _rolling_audit(model, qpos, fps)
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
            "object_half_size": clip["object_half_size"],
            "object_mass": clip["object_mass"],
            "joint_names": clip["joint_names"],
            "contact_targets": motion["contact_targets"],
            "grip_blend": motion["grip_blend"],
            "jaw_gap": motion["jaw_gap"],
            "wheel_metrics": audit,
        }
        path = args.output_dir / f"{name}.episode.npz"
        np.savez(path, **episode)
        rows.append({"episode": str(path.resolve()), "status": "clips", "sequence_id": name})

        clearance = box_clearance(model, approach[:-1], clip["object_pos"][0], clip["object_quat_wxyz"][0],
                                  clip["object_half_size"])
        clearance_at_start = box_clearance(model, clip["qpos"][:1], clip["object_pos"][0], clip["object_quat_wxyz"][0],
                                           clip["object_half_size"])
        seam = slice(n - 2, n + 2)
        report[name] = {
            "carry_clip": clip_name,
            "approach_s": round(n / fps, 2), "total_s": round(len(qpos) / fps, 2),
            "approach_distance_m": round(float(np.sum(np.abs(v)) * dt), 2),
            "start_to_grasp_pose_m": round(float(np.linalg.norm(approach[0, :2] - approach[-1, :2])), 2),
            "approach_turn_deg": round(float(np.degrees(np.sum(w) * dt)), 1),
            "start_box_distance_m": round(float(np.linalg.norm(approach[0, :2] - clip["object_pos"][0, :2])), 2),
            "approach_rear_slip_max_m_s": round(float(audit[:n, :, 2].max()), 5),
            "approach_ground_gap_max_m": float(np.abs(audit[:n, :, 3]).max()),
            "approach_box_clearance_m": round(clearance, 3),
            "carry_start_box_clearance_m": round(clearance_at_start, 3),
            "seam_root_step_m": round(float(np.linalg.norm(np.diff(qpos[seam, :3], axis=0), axis=1).max()), 5),
            "seam_joint_step_rad": round(float(np.abs(np.diff(qpos[seam, 7:], axis=0)).max()), 5),
            "clear_of_box": bool(clearance >= min(CLEARANCE_M, clearance_at_start - 1e-3)),
        }
    (args.output_dir / "summary.json").write_text(json.dumps({"sequences": rows}, indent=2))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    for name, r in report.items():
        print(name, r)


if __name__ == "__main__":
    main()
