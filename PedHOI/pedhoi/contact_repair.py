"""Refine the front-leg grasp while preserving the rear stance and grounded box poses."""

import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import object_outward_normal, pair_distance
from .phase_schedule import smoothstep


def _windows(failed_frames, time, edge_weight, taper_s):
    if not len(failed_frames):
        return
    for group in np.split(failed_frames, np.flatnonzero(np.diff(time[failed_frames]) > 2 * taper_s) + 1):
        distance = np.maximum(np.maximum(time[group[0]] - time, time - time[group[-1]]), 0.0)
        weight = np.minimum(smoothstep(1.0 - distance / taper_s), edge_weight)
        yield group, np.flatnonzero(weight > 0), weight


def refine_grasp(model, data, wheels, box, qpos, positions, rotations, heading,
                 prior, baseline, clearance, half, nominal_xy, position_limit, time,
                 carry, front_indices, bounds, rotation_limit):
    """Check every frame once, then refit only when contact or prior checks fail."""
    q = qpos.copy()
    pos = positions.copy()
    low, high = bounds

    def measure(frame, front, position, rotation, *, normals=True):
        data.qpos[:23] = qpos[frame]
        data.qpos[front_indices] = front
        data.qpos[23:26] = position
        data.qpos[26:] = rotation.as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(model, data)
        gap = np.array([pair_distance(model, data, wheel, box) for wheel in wheels])
        penetration = max(0.0, max((-c.dist for c in data.contact), default=0.0))
        side = 1.0
        if carry[frame] and normals:
            side = min(
                max((rotation.inv().apply(n)[1] * sign
                     for n in object_outward_normal(model, data, wheel, box)[0]), default=-1.0)
                for wheel, sign in zip(wheels, (1, -1))
            )
        return gap, penetration, side

    def valid(frame, metrics):
        gap, penetration, side = metrics
        return penetration < 0.002 and (not carry[frame] or (np.abs(gap).max() < 0.003 and side > 0.8))

    def fit_front(frame, initial, anchor, position, rotation, *, use_normals, yaw_search=False):
        def residual(front):
            gap, penetration, side = measure(frame, front, position, rotation, normals=use_normals)
            collision_cost = 80.0 * max(penetration - 5e-5, 0.0)
            gap_cost = np.r_[5.0 * (gap - 0.0001), 80.0 * np.minimum(gap + 1e-5, 0.0)]
            if yaw_search:
                return np.r_[gap_cost, collision_cost, 0.025 * (front - anchor)]
            costs = np.r_[collision_cost, 0.012 * (front - anchor)]
            if carry[frame]:
                return np.r_[costs, gap_cost, 0.04 * max(0.84 - side, 0.0)]
            return costs

        return least_squares(residual, np.clip(initial, low, high), bounds=bounds,
                             max_nfev=25 if yaw_search else 35, diff_step=None if yaw_search else 1e-5).x

    front = q[:, front_indices].copy()
    closed = np.flatnonzero(carry)
    taper = np.zeros_like(time)
    if len(closed) >= 3:
        taper = smoothstep(np.minimum(time - time[closed[0]], time[closed[-1]] - time) / 0.20)
    measurements = [measure(k, front[k], pos[k], rotations[k]) for k in range(len(q))]
    failed_side = [k for k in closed if measurements[k][2] <= 0.8]
    side_report = {"failed_frames_before": len(failed_side), "windows": []}

    def fit_window(frames, positions, candidate_rotations, *, yaw_search=False):
        joints = []
        for k, position, rotation in zip(frames, positions, candidate_rotations):
            seeds = (front[k],) if yaw_search else (
                front[k], front[max(0, k - 1)], front[min(len(q) - 1, k + 1)]
            )
            for seed in seeds:
                fit = fit_front(k, seed, front[k], position, rotation,
                                use_normals=not yaw_search, yaw_search=yaw_search)
                if valid(k, measure(k, fit, position, rotation)):
                    joints.append(fit)
                    break
            else:
                return None
        return np.asarray(joints)

    if failed_side:
        quaternions = rotations.as_quat().copy()
        angle_cap = np.maximum(rotation_limit, (heading.inv() * rotations).magnitude())
        for group, frames, weight in _windows(failed_side, time, taper, 0.20):
            entry = {"first_failed_frame": int(group[0]), "last_failed_frame": int(group[-1]), "applied": False}
            side_report["windows"].append(entry)
            if not np.all(weight[group] > 0):
                continue
            for angle in (-1., 1., -2., 2., -3., 3.):
                candidate = Rotation.from_euler("z", angle * weight[frames], degrees=True) * rotations[frames]
                if np.any((heading[frames].inv() * candidate).magnitude() > angle_cap[frames] + 1e-8):
                    continue
                fitted = fit_window(frames, pos[frames], candidate, yaw_search=True)
                if fitted is not None:
                    front[frames] = fitted
                    quaternions[frames] = candidate.as_quat()
                    for k, rotation in zip(frames, candidate):
                        measurements[k] = measure(k, front[k], pos[k], rotation)
                    entry.update(applied=True, yaw_adjustment_deg=angle,
                                 first_frame=int(frames[0]), last_frame=int(frames[-1]))
                    break
        rotations = Rotation.from_quat(quaternions)

    original = front.copy()
    failed = np.array([not valid(k, m) for k, m in enumerate(measurements)])
    good = np.flatnonzero(~failed)
    unresolved = []
    for k in np.flatnonzero(failed):
        before = np.searchsorted(good, k) - 1
        nearby = good[max(before, 0):min(before + 2, len(good))]
        seeds = [front[max(0, k - 1)], original[k], *original[nearby]]
        for seed in seeds:
            candidate = fit_front(k, seed, original[k], pos[k], rotations[k], use_normals=True)
            if valid(k, measure(k, candidate, pos[k], rotations[k])):
                front[k] = candidate
                break
        else:
            unresolved.append(int(k))

    # Prefer smoothing the joint corrections when the smoothed window still
    # passes the original geometry limits at every affected frame.
    changed = np.flatnonzero(np.any(front != original, axis=1))
    for window in np.split(changed, np.flatnonzero(np.diff(changed) > 4) + 1):
        if not len(window):
            continue
        frames = np.arange(max(0, window[0] - 4), min(len(q), window[-1] + 5))
        smoothed = original[frames] + gaussian_filter1d(front[frames] - original[frames], 1.0, axis=0)
        if (np.all((smoothed >= low) & (smoothed <= high))
                and all(valid(k, measure(k, x, pos[k], rotations[k])) for k, x in zip(frames, smoothed))):
            front[frames] = smoothed

    shift_windows = []
    if unresolved:
        # Small in-plane translations can restore bilateral reach where changing
        # the legs alone gets trapped at a box edge or a calf-body collision.
        box_x = rotations.as_matrix()[:, :2, 0].copy()
        box_x /= np.maximum(np.linalg.norm(box_x, axis=-1, keepdims=True), 1e-8)
        box_y = box_x[:, ::-1] * [-1, 1]
        directions = (box_x, -box_x, box_y, -box_y)
        initial_offset = heading.inv().apply(np.c_[pos[:, :2] - nominal_xy, np.zeros(len(pos))])[:, :2]
        position_cap = np.maximum(position_limit, np.abs(initial_offset))
        for group, frames, weight in _windows(unresolved, time, taper, 0.12):
            if not np.all(weight[group] > 0):
                continue
            for distance, direction_id in ((d, i) for d in (0.003, 0.006, 0.010) for i in range(len(directions))):
                shifted = pos[frames].copy()
                shifted[:, :2] += distance * weight[frames, None] * directions[direction_id][frames]
                offsets = heading[frames].inv().apply(
                    np.c_[shifted[:, :2] - nominal_xy[frames], np.zeros(len(frames))]
                )[:, :2]
                if np.any(np.abs(offsets) > position_cap[frames] + 1e-8):
                    continue
                fitted = fit_window(frames, shifted, rotations[frames])
                if fitted is not None:
                    pos[frames] = shifted
                    front[frames] = fitted
                    unresolved = [k for k in unresolved if k < frames[0] or k > frames[-1]]
                    shift_windows.append({"first_frame": int(frames[0]), "last_frame": int(frames[-1]),
                                          "direction": direction_id, "translation_m": distance})
                    break
    q[:, front_indices] = front
    report = {"failed_contact_frames_before": int(failed.sum()), "unresolved_contact_frames": unresolved,
              "box_translation_repairs": shift_windows, "rotation_prior_applied": False}
    if unresolved or len(closed) < 3:
        return q, pos, rotations, side_report, report
    baseline_error = np.mean((baseline[closed].inv() * prior[closed]).magnitude() ** 2)
    delta = (rotations.inv() * prior).as_rotvec()
    current_error = np.mean(np.sum(delta[closed] ** 2, axis=1))
    if current_error < baseline_error:
        return q, pos, rotations, side_report, report

    angle_cap = np.maximum(rotation_limit, (heading.inv() * rotations).magnitude())
    dt = time[1] - time[0]
    for fraction in (0.15, 0.35, 0.55, 0.75):
        available = taper.copy()
        for _ in range(3):
            candidate_rot = rotations * Rotation.from_rotvec(delta * (fraction * available[:, None]))
            error = np.mean((candidate_rot[closed].inv() * prior[closed]).magnitude() ** 2)
            if error >= baseline_error:
                break
            candidate_pos = pos.copy()
            candidate_front = front.copy()
            active = np.flatnonzero(available > 0)
            candidate_pos[active, 2] = np.abs(candidate_rot[active].as_matrix()[:, 2, :]) @ half + clearance[active]
            angles = (heading.inv() * candidate_rot).magnitude()
            invalid = angles > angle_cap + 1e-8
            for k in active:
                if invalid[k]:
                    continue
                rotation = candidate_rot[k]
                position = candidate_pos[k]
                candidate_front[k] = fit_front(k, front[k], front[k], position, rotation, use_normals=False)
                invalid[k] = not valid(k, measure(k, candidate_front[k], position, rotation))
            if not np.any(invalid):
                q[:, front_indices] = candidate_front
                report.update(rotation_prior_applied=True, rotation_prior_fraction=fraction,
                              rotation_prior_changed_frames=int(len(active)))
                return q, candidate_pos, candidate_rot, side_report, report
            # Keep the original pose at infeasible frames and taper the
            # rotation contribution across their neighboring frames.
            distance = distance_transform_edt(~invalid) * dt
            available = np.minimum(available, smoothstep(distance / 0.12))
    return q, pos, rotations, side_report, report
