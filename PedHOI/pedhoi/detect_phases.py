"""Estimate ground-to-ground carry events from OmniRetarget original trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np


# OmniRetarget SMPL-H demo ordering, not the raw SMPL-X order in extract.py.
WRIST_INDICES = (17, 36)
DEFAULT_MESH = (
    Path(__file__).resolve().parents[3] / "OmniRetarget_Dataset/models/largebox/largebox.obj"
)
GROUND_TOLERANCE_M = 0.025
MIN_LIFT_M = 0.10
MAX_WRIST_OUTSIDE_M = 0.08
MAX_WRIST_DRIFT_M = 0.09
MIN_OPPOSING_OFFSET_M = 0.025
MIN_AIRBORNE_PROXIMITY_FRACTION = 0.90


def load_obj_vertices(path):
    with Path(path).open() as source:
        vertices = np.array(
            [line.split()[1:4] for line in source if line.lstrip().startswith("v ")],
            dtype=np.float64,
        )
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError(f"Expected finite OBJ vertices in {path}")
    if np.any(np.ptp(vertices, axis=0) <= 0):
        raise ValueError(f"Expected a three-dimensional box mesh in {path}")
    return vertices


def _rotation_matrices(quaternions):
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Found a zero object quaternion in qpos.")
    w, x, y, z = (quaternions / norms[:, None]).T
    return np.stack(
        (
            1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
            2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
            2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
        ),
        axis=-1,
    ).reshape(-1, 3, 3)


def _runs(mask):
    """Return half-open intervals for contiguous True samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _bridge_gaps(mask, max_gap):
    result = mask.copy()
    for start, end in _runs(~mask):
        if start > 0 and end < len(mask) and end - start <= max_gap:
            result[start:end] = True
    return result


def _box_bottom(position, rotation, vertices):
    bottom = np.empty(len(position))
    for start in range(0, len(position), 128):
        stop = start + 128
        bottom[start:stop] = (
            position[start:stop, 2] + (rotation[start:stop, 2] @ vertices.T).min(axis=1)
        )
    return bottom


def _edge_contact(wrists, near_box, anchor, max_gap_frames):
    """Compare each wrist to its own object-local anchor at one end of the carry."""
    drift = np.linalg.norm(wrists - anchor, axis=2)
    contact = near_box & np.all(drift <= MAX_WRIST_DRIFT_M, axis=1)
    return _bridge_gaps(contact, max_gap_frames)


def detect_phases(path, vertices, ground_z=0.0):
    """Return source-frame events and review reasons for one largebox sequence."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        missing = {"fps", "qpos", "human_joints"} - set(data.files)
        if missing:
            raise ValueError(f"Missing trajectory fields: {', '.join(sorted(missing))}")
        fps_array = np.asarray(data["fps"])
        if fps_array.size != 1:
            raise ValueError("fps must contain one value.")
        fps = float(fps_array.item())
        qpos = np.asarray(data["qpos"], dtype=np.float64)
        joints = np.asarray(data["human_joints"], dtype=np.float64)

    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(ground_z):
        raise ValueError("fps must be positive and ground_z must be finite.")
    if qpos.ndim != 2 or qpos.shape[1] != 43 or len(qpos) < 3:
        raise ValueError("Expected OmniRetarget qpos with shape (T, 43) and T >= 3.")
    if joints.shape != (len(qpos), 52, 3):
        raise ValueError("Expected aligned OmniRetarget SMPL-H human_joints with shape (T, 52, 3).")
    if not np.isfinite(qpos).all() or not np.isfinite(joints).all():
        raise ValueError("Trajectory contains non-finite positions.")

    rotation = _rotation_matrices(qpos[:, 36:40])
    position = qpos[:, 40:43]
    clearance = _box_bottom(position, rotation, vertices) - ground_z
    hold_frames = max(1, round(0.15 * fps))
    edge_frames = max(1, round(0.25 * fps))
    max_gap_frames = round(0.07 * fps)
    airborne = _bridge_gaps(clearance > GROUND_TOLERANCE_M, max_gap_frames)
    air_runs = [
        (int(start), int(end)) for start, end in _runs(airborne)
        if end - start >= hold_frames
    ]
    start_clearance = float(np.median(clearance[:edge_frames]))
    end_clearance = float(np.median(clearance[-edge_frames:]))
    report = {
        "schema": "pedhoi-ground-carry-phases-v1",
        "sequence_id": path.stem.removesuffix("_original"),
        "source": str(path.resolve()),
        "fps": fps,
        "frames": len(qpos),
        "ground_z_m": ground_z,
        "events": dict.fromkeys(("grasp", "liftoff", "touchdown", "release")),
        "airborne_runs_frames": air_runs,
        "diagnostics": {
            "start_clearance_m": start_clearance,
            "end_clearance_m": end_clearance,
            "peak_clearance_m": float(clearance.max()),
        },
        "review_reasons": [],
    }
    events = report["events"]
    reasons = report["review_reasons"]

    def set_event(name, frame):
        events[name] = {"frame": int(frame), "time_s": float(frame / fps)}

    if max(abs(start_clearance), abs(end_clearance)) > GROUND_TOLERANCE_M:
        reasons.append("non_ground_endpoint")
    if not air_runs or clearance.max() < MIN_LIFT_M:
        reasons.append("no_significant_lift")
    elif len(air_runs) > 1:
        reasons.append("multiple_airborne_intervals")
    if reasons:
        report["status"] = "unsupported"
        return report

    liftoff, touchdown = air_runs[0]
    on_ground = np.abs(clearance) <= GROUND_TOLERANCE_M
    if liftoff >= hold_frames and on_ground[liftoff - hold_frames:liftoff].all():
        set_event("liftoff", liftoff)
    else:
        reasons.append("missing_ground_support_before_lift")
    if touchdown + hold_frames <= len(qpos) and on_ground[touchdown:touchdown + hold_frames].all():
        set_event("touchdown", touchdown)
    else:
        reasons.append("missing_ground_support_after_lift")

    # Retargeted box poses and source wrists need not align at millimetre scale.
    # Use a box-envelope proximity gate plus motion relative to the box.
    box_min, box_max = vertices.min(axis=0), vertices.max(axis=0)
    center, half_size = (box_max + box_min) / 2, (box_max - box_min) / 2
    wrists = (joints[:, WRIST_INDICES] - position[:, None]) @ rotation - center
    outside = np.maximum(np.abs(wrists) - half_size, 0)
    near_box = np.all(np.linalg.norm(outside, axis=2) <= MAX_WRIST_OUTSIDE_M, axis=1)
    lift_anchor = np.median(wrists[liftoff:min(touchdown, liftoff + edge_frames)], axis=0)
    place_anchor = np.median(wrists[max(liftoff, touchdown - edge_frames):touchdown], axis=0)
    for name, anchor in (("lift", lift_anchor), ("place", place_anchor)):
        opposing = (
            (anchor.min(axis=0) <= -MIN_OPPOSING_OFFSET_M)
            & (anchor.max(axis=0) >= MIN_OPPOSING_OFFSET_M)
        ).any()
        if not opposing:
            reasons.append(f"weak_opposing_wrist_evidence_at_{name}")

    grasp_mask = _edge_contact(wrists, near_box, lift_anchor, max_gap_frames)
    release_mask = _edge_contact(wrists, near_box, place_anchor, max_gap_frames)
    for start, end in _runs(grasp_mask):
        if 0 < start <= liftoff and end > liftoff and end - start >= hold_frames:
            set_event("grasp", start)
            break
    if events["grasp"] is None:
        reasons.append("grasp_not_observed_before_lift")

    for start, end in _runs(release_mask):
        if (
            start < touchdown <= end
            and end - start >= hold_frames
            and end + hold_frames <= len(qpos)
            and not release_mask[end:end + hold_frames].any()
        ):
            set_event("release", end)
            break
    if events["release"] is None:
        reasons.append("release_not_observed_after_touchdown")

    near_fraction = float(near_box[liftoff:touchdown].mean())
    report["diagnostics"]["bilateral_near_box_fraction_airborne"] = near_fraction
    if near_fraction < MIN_AIRBORNE_PROXIMITY_FRACTION:
        reasons.append("weak_bilateral_proximity_during_lift")
    report["status"] = "review" if reasons else "detected"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", nargs="+", type=Path, help="OmniRetarget *_original.npz files")
    parser.add_argument("--box-mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--ground-z", type=float, default=0.0, help="Ground plane Z in source metres")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {
        path.resolve() for path in (*args.motions, args.box_mesh)
    }:
        parser.error("--output must differ from the input motion and box mesh paths.")
    try:
        vertices = load_obj_vertices(args.box_mesh)
        reports = []
        for path in args.motions:
            try:
                reports.append(detect_phases(path, vertices, args.ground_z))
            except (OSError, ValueError) as exc:
                reports.append({"source": str(path), "status": "invalid", "error": str(exc)})
        result = json.dumps(reports[0] if len(reports) == 1 else reports, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return int(any(report["status"] == "invalid" for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
