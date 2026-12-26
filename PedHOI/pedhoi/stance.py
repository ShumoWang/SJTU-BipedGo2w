"""Go2W rear support and collision-triggered approach corrections."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .phase_schedule import smoothstep


WHEEL_RADIUS = 0.086
TRACK_HALF_WIDTH = 0.142


def project_rear_rolling(model, qpos, fps):
    """Remove rear contact slip with small root XY and wheel phase corrections.

    Match the trajectory audit's centered differences and one-sided endpoints.
    Wheel phase can cancel longitudinal slip, while lateral slip needs a
    correction to the root path. The stance, heading and root height stay fixed.
    """
    from build_reference import audit

    count = len(qpos)
    frames = np.arange(count)
    previous = np.maximum(frames - 1, 0)
    following = np.minimum(frames + 1, count - 1)
    rate = fps / (following - previous)
    derivative = sparse.csr_matrix(
        (np.r_[-rate, rate], (np.tile(frames, 2), np.r_[previous, following])),
        shape=(count, count),
    )
    # Anchor the first frame and regularize adjacent corrections to suppress
    # the alternating-frame mode of the centered difference operator.
    derivative = derivative[:, 1:]
    smoothness = sparse.diags(
        (np.full(count - 1, fps), np.full(count - 2, -fps)),
        (0, -1),
        shape=(count - 1, count - 1),
        format="csr",
    )
    regularizer = sparse.block_diag([smoothness] * 4, format="csr")
    before = audit(model, qpos, fps)
    data = mujoco.MjData(model)
    joints = [model.joint(f"{name}_wheel_joint") for name in ("RL", "RR")]
    wheel_qpos = [int(joint.qposadr.item()) for joint in joints]
    axes = np.empty((count, 2, 3))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        axes[frame] = data.xaxis[[joint.id for joint in joints]]
    up = np.array([0., 0., 1.])
    lateral = axes[..., :2]
    lateral = lateral / np.linalg.norm(lateral, axis=-1, keepdims=True)
    forward = np.stack((lateral[..., 1], -lateral[..., 0]), axis=-1)
    radial = -up + axes[..., 2, None] * axes
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    # The optimization variable is wheel travel in meters, not joint angle.
    spin_gain = np.cross(axes, radial)[..., :2]

    rows = []
    empty = sparse.csr_matrix(derivative.shape)
    for wheel in range(2):
        for direction in (lateral[:, wheel], forward[:, wheel]):
            dx = derivative.multiply(direction[:, 0, None])
            dy = derivative.multiply(direction[:, 1, None])
            gain = np.einsum("ij,ij->i", direction, spin_gain[:, wheel])
            wheel_spin = [empty, empty]
            wheel_spin[wheel] = derivative.multiply(gain[:, None])
            rows.append(sparse.hstack([dx, dy, *wheel_spin]))
    system = sparse.vstack(rows, format="csr")
    slip = before[:, :, :2].transpose(1, 2, 0).ravel()
    normal = system.T @ system + sparse.eye(system.shape[1]) + 0.05**2 * (regularizer.T @ regularizer)
    correction = spsolve(normal.tocsc(), -(system.T @ slip)).reshape(4, count - 1).T
    corrected = qpos.copy()
    corrected[1:, :2] += correction[:, :2]
    corrected[1:, wheel_qpos] += correction[:, 2:] / WHEEL_RADIUS

    after = audit(model, corrected, fps)
    return corrected, {
        "slip_before_max_m_s": float(before[:, :, 2].max()),
        "slip_after_max_m_s": float(after[:, :, 2].max()),
        "root_xy_correction_max_m": float(np.linalg.norm(correction[:, :2], axis=1).max()),
        "wheel_phase_correction_max_rad": float(np.abs(correction[:, 2:]).max() / WHEEL_RADIUS),
    }


def project_rear_stance(root_offset, height, pitch, limits):
    """Project the planar rear IK onto joint bounds by moving the root, not the axle."""
    upper, lower, hip_offset = 0.213, 0.2264, 0.1934
    dx = -root_offset
    dz = WHEEL_RADIUS - height
    c, s = np.cos(pitch), np.sin(pitch)
    x = c * dx - s * dz + hip_offset
    z = s * dx + c * dz
    cosine = (x*x + z*z - upper**2 - lower**2) / (2 * upper * lower)
    knee = -np.arccos(np.clip(cosine, -1, 1))
    thigh = np.arctan2(-x, -z) - np.arctan2(lower*np.sin(knee), upper + lower*np.cos(knee))

    # Both sides share a planar stance. Use the intersection of their limits.
    shared_min = np.maximum(limits[[9, 10], 0], limits[[13, 14], 0]) + 1e-6
    shared_max = np.minimum(limits[[9, 10], 1], limits[[13, 14], 1]) - 1e-6
    raw = np.stack((thigh, knee), axis=-1)
    angles = np.clip(raw, shared_min, shared_max)
    corrected = np.any(angles != raw, axis=-1) | (np.abs(cosine) > 1)
    thigh, knee = angles.T

    # Forward kinematics gives the exact torso offset for the bounded angles.
    x = -upper*np.sin(thigh) - lower*np.sin(thigh + knee) - hip_offset
    z = -upper*np.cos(thigh) - lower*np.cos(thigh + knee)
    offset = np.where(corrected, -(c*x + s*z), root_offset)
    height = np.where(corrected, WHEEL_RADIUS - (-s*x + c*z), height)
    return offset, height, thigh, knee, corrected


def repair_approach_heading(model, data, qpos, axle_xy, source_time, grasp_time, box_position, box_rotation):
    """Search earlier alignment when immutable rear links collide with the resting box."""
    end = int(np.searchsorted(source_time, grasp_time))
    if end < 2 or end >= len(qpos):
        return qpos, {"applied": False}

    box = model.geom("payload_box").id
    excluded = {
        geom for geom, body in enumerate(model.geom_bodyid)
        if body == 0 or model.body(body).name.startswith(("FL_", "FR_"))
    }
    data.qpos[23:26] = box_position
    data.qpos[26:] = box_rotation.as_quat()[[3, 0, 1, 2]]

    def measure(poses):
        worst = 0.0
        for pose in poses[:end]:
            data.qpos[:23] = pose
            mujoco.mj_forward(model, data)
            for contact in data.contact:
                if box in (contact.geom1, contact.geom2):
                    other = contact.geom2 if contact.geom1 == box else contact.geom1
                    if other not in excluded:
                        worst = max(worst, -contact.dist)
        return float(worst)

    before = measure(qpos)
    report = {"applied": False, "before_m": before, "after_m": before}
    if before <= 0.001:
        return qpos, report

    base = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    forward = base.apply([0, 0, -1])
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    taper = smoothstep((grasp_time - source_time[:end]) / 0.25)
    best = qpos
    for fraction in (0.25, 0.50, 0.75, 1.0):
        delta = np.zeros(len(qpos))
        delta[:end] = fraction * (yaw[end] - yaw[:end]) * taper
        correction = Rotation.from_euler("z", delta[:end])
        candidate = qpos.copy()
        offset = np.column_stack((qpos[:end, :2] - axle_xy[:end], np.zeros(end)))
        candidate[:end, :2] = axle_xy[:end] + correction.apply(offset)[:, :2]
        candidate[:end, 3:7] = (correction * base[:end]).as_quat()[:, [3, 0, 1, 2]]
        # Integrated yaw adds opposite rolling travel to the two rear wheels.
        wheel_delta = TRACK_HALF_WIDTH / WHEEL_RADIUS * (delta - delta[0])
        candidate[:, 18] -= wheel_delta
        candidate[:, 22] += wheel_delta
        after = measure(candidate)
        if after < report["after_m"]:
            best = candidate
            report.update(applied=True, after_m=after, fraction=fraction,
                          max_heading_change_deg=float(np.degrees(np.abs(delta).max())))
        if after <= 0.001:
            break
    return best, report


def repair_departure_heading(model, data, qpos, axle_xy, source_time, touchdown_time, release_time,
                             box_position, box_rotation):
    """Keep the box fixed and search first after release, then from touchdown."""
    def search(boundary, poses):
        reversed_poses, report = repair_approach_heading(
            model, data, poses[::-1], axle_xy[::-1], -source_time[::-1],
            -boundary, box_position, box_rotation,
        )
        if not report["applied"]:
            return poses, report

        repaired = reversed_poses[::-1].copy()
        wheels = [18, 22]
        repaired[:, wheels] -= repaired[0, wheels] - poses[0, wheels]
        repaired[source_time <= boundary] = poses[source_time <= boundary]
        return repaired, report

    repaired, report = search(release_time, qpos)
    report["boundary"] = "release"
    if report.get("before_m", 0) <= 0.001 or report["after_m"] <= 0.001:
        return repaired, report

    # If the release pose is already aimed into the box, hold the safe
    # placement heading earlier. The box is grounded throughout this interval.
    earlier, fallback = search(touchdown_time, qpos)
    if fallback.get("applied") and fallback["after_m"] < report["after_m"]:
        fallback.update(boundary="touchdown", post_release_before_m=report["before_m"])
        return earlier, fallback
    return repaired, report


def repair_pickup_heading(model, data, qpos, axle_xy, source_time, grasp_time, lift_time,
                          box_position, box_rotation):
    """If grasp alignment still collides, try alignment to the liftoff heading."""
    args = (model, data, qpos, axle_xy, source_time)
    repaired, report = repair_approach_heading(*args, grasp_time, box_position, box_rotation)
    report["boundary"] = "grasp"
    if report.get("after_m", 0) > 0.001:
        alternative, fallback = repair_approach_heading(*args, lift_time, box_position, box_rotation)
        if fallback.get("applied") and fallback["after_m"] < report["after_m"]:
            fallback["boundary"] = "liftoff"
            return alternative, fallback
    return repaired, report
