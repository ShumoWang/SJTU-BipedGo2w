"""Generate approach-then-carry clips with random starts, to teach the planner to reach a box from anywhere.

Each clip starts at a random distance from the box, facing a random direction, with the box front up to
--max_facing_deg away from the robot. The robot turns to a point in front of its grasp pose, drives there, turns to
the box and drives in; then a recorded carry follows unchanged. Only carries from the training split of --dataset
that begin standing upright are used. Rear wheels roll without slip and the robot's links stay clear of the box.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from mirror_motions import BODIES, JOINTS, MJCF, kinematics_error

WHEEL_RADIUS = 0.086
BOX_HALF = np.array([0.12, 0.16, 0.13])
REAR = [JOINTS.index("RL_wheel_joint"), JOINTS.index("RR_wheel_joint")]
RAMP_S, MIN_RAMP_S = 0.8, 0.5
CLEARANCE_M = 0.10        # link origins stay this far outside the box; the wheel radius is 0.086 m
DIRECT_TURN = np.radians(20)  # drive straight to the grasp pose when the last turn is at most this


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def travel(amount, rate, fps):
    """Smooth progress from 0 to amount: quintic ramp up, constant rate, ramp down."""
    size = abs(amount)
    ramp = RAMP_S if size > rate * RAMP_S else max(MIN_RAMP_S, size / rate)
    hold = max(0.0, size / rate - ramp)
    t = np.arange(1, int(np.ceil((2 * ramp + hold) * fps)) + 1) / fps
    step = lambda x: (lambda u: u**3 * (10 - 15 * u + 6 * u**2))(np.clip(x, 0, 1))
    speed = step(t / ramp) - step((t - ramp - hold) / ramp)
    progress = np.cumsum(speed)
    return amount * progress / progress[-1]


def follow(start, segments, speed, yaw_rate, fps):
    """(frames, 3) poses x, y, heading of the point between the rear wheels, excluding the start pose."""
    poses, pose = [], np.asarray(start, dtype=float)
    for kind, amount in segments:
        if abs(amount) < 1e-3:
            continue
        s = travel(amount, yaw_rate if kind == "turn" else speed, fps)
        block = np.repeat(pose[None], len(s), 0)
        if kind == "turn":
            block[:, 2] += s
        else:
            block[:, :2] += s[:, None] * unit(pose[2])
        poses.append(block)
        pose = block[-1]
    return np.concatenate(poses)


def go_to(pose, point):
    """Turn and drive to a point; short distances may be driven backwards if that needs less turning."""
    gap = point - pose[:2]
    distance = np.linalg.norm(gap)
    if distance < 0.03:
        return [], pose
    turn, signed = wrap(np.arctan2(gap[1], gap[0]) - pose[2]), distance
    if distance < 0.5 and abs(turn) > np.pi / 2:
        turn, signed = wrap(turn + np.pi), -distance
    return [("turn", turn), ("drive", signed)], np.array([*point, pose[2] + turn])


def plans(start, end, standoff):
    """Candidate segment lists from start to end, preferred first."""
    gap = end[:2] - start[:2]
    direction = np.arctan2(gap[1], gap[0])
    if abs(wrap(end[2] - direction)) <= DIRECT_TURN:
        yield [("turn", wrap(direction - start[2])), ("drive", np.linalg.norm(gap)), ("turn", wrap(end[2] - direction))]
    for retreat in (0.0, -0.3, 0.3, -0.5, 0.5):  # leave a tight start first if turning there would hit the box
        away = np.array([*(start[:2] + retreat * unit(start[2])), start[2]])
        for distance in (standoff, 0.6, 0.8, 1.0):
            via, reached = go_to(away, end[:2] - distance * unit(end[2]))
            yield [("drive", retreat), *via, ("turn", wrap(end[2] - reached[2])), ("drive", distance)]


class Generator:
    def __init__(self, fps):
        self.fps = fps
        self.model = mujoco.MjModel.from_xml_path(str(MJCF))
        self.data = mujoco.MjData(self.model)
        self.qpos = [self.model.joint(n).qposadr[0] for n in JOINTS]
        self.bodies = [self.model.body(n).id for n in BODIES]
        self.wheels = [BODIES.index("RL_wheel_link"), BODIES.index("RR_wheel_link")]

    def links(self, base_pos, base_quat, joints):
        pos, quat = np.empty((len(joints), len(BODIES), 3)), np.empty((len(joints), len(BODIES), 4))
        for k in range(len(joints)):
            self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[self.qpos] = base_pos[k], base_quat[k], joints[k]
            mujoco.mj_kinematics(self.model, self.data)
            pos[k], quat[k] = self.data.xpos[self.bodies], self.data.xquat[self.bodies]
        return pos, quat

    def pivot(self, clip):
        """Pose of the point between the rear-wheel contacts in the carry's first frame, and half the track width."""
        self.links(clip["body_pos_w"][:1, 0], clip["body_quat_w"][:1, 0], clip["joint_pos"][:1])
        contacts = []
        for name in ("RL_wheel_joint", "RR_wheel_joint"):
            joint = self.model.joint(name).id
            axle = self.data.xaxis[joint]
            down = np.array([0, 0, 1.0]) - axle[2] * axle
            contacts.append((self.data.xanchor[joint] - WHEEL_RADIUS * down / np.linalg.norm(down))[:2])
        across = contacts[0] - contacts[1]  # points to the robot's left
        return np.array([*np.mean(contacts, axis=0), np.arctan2(-across[0], across[1])]), np.linalg.norm(across) / 2

    def clear(self, poses, pivot, points, box_pos, box_rot):
        """Smallest distance of link origins outside the box, per frame. The posture is rigid during the approach."""
        turn = poses[:, 2] - pivot[2]
        world = np.empty((len(poses), len(points), 3))
        world[..., :2] = rotate((points[:, :2] - pivot[:2])[None], turn[:, None]) + poses[:, None, :2]
        world[..., 2] = points[:, 2]
        return (np.abs((world - box_pos) @ box_rot) - BOX_HALF).max(-1).min(-1)

    def make(self, clip, rng, args):
        """One clip and its description, or None when no plan stays clear of the box."""
        pivot, half_track = self.pivot(clip)
        points = clip["body_pos_w"][0].astype(float)
        box_pos, box_quat = clip["object_pos_w"][0].astype(float), clip["object_quat_w"][0].astype(float)
        box_rot = R.from_quat(box_quat[[1, 2, 3, 0]]).as_matrix()
        front = np.arctan2(box_rot[1, 0], box_rot[0, 0])

        distance, facing = rng.uniform(*args.distance), np.radians(rng.uniform(-args.max_facing_deg, args.max_facing_deg))
        direction = rng.uniform(-np.pi, np.pi)  # of the box as seen by the robot
        seen = front - facing                   # world direction from the robot to the box
        heading = seen - direction
        base = box_pos[:2] - distance * unit(seen)
        start = np.array([*(base + rotate(pivot[:2] - points[0, :2], heading - pivot[2])), heading])
        about = {"distance_m": distance, "direction_deg": np.degrees(wrap(direction)), "facing_deg": np.degrees(facing)}

        if self.clear(start[None], pivot, points, box_pos, box_rot)[0] < CLEARANCE_M:
            return None, about
        speed, yaw_rate, standoff = rng.uniform(0.3, 0.5), rng.uniform(0.6, 0.9), rng.uniform(0.25, 0.5)
        own = self.clear(pivot[None], pivot, points, box_pos, box_rot)[0]
        for segments in plans(start, pivot, standoff):
            path = follow(start, segments, speed, yaw_rate, self.fps)
            gap = self.clear(path, pivot, points, box_pos, box_rot)
            final = np.linalg.norm(path[:, :2] - pivot[:2], axis=1) < 0.25  # moving in: only as close as the grasp pose
            if (gap[~final] >= CLEARANCE_M).all() and (gap[final] >= min(CLEARANCE_M, own - 0.01)).all():
                break
        else:
            return None, about
        if np.abs(path[-1, :2] - pivot[:2]).max() > 1e-6 or abs(wrap(path[-1, 2] - pivot[2])) > 1e-6:
            raise RuntimeError("the approach does not end at the carry's first pose")
        wait = lambda pose: np.repeat(pose[None], round(rng.uniform(0.2, 0.5) * self.fps), 0)
        path = np.concatenate([wait(start), path, wait(path[-1])])
        path[:, 2] += pivot[2] - path[-1, 2]

        n, turn = len(path), path[:, 2] - pivot[2]
        base_pos = np.c_[rotate(points[0, :2] - pivot[:2], turn) + path[:, :2], np.full(n, points[0, 2])]
        spin = R.from_euler("z", turn)
        first = clip["body_quat_w"][0, 0].astype(float)
        base_quat = (spin * R.from_quat(first[[1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
        joints = np.repeat(clip["joint_pos"][:1].astype(float), n, 0)
        step = np.diff(path, axis=0, append=path[-1:])
        ahead = (step[:, :2] * np.stack([np.cos(path[:, 2]), np.sin(path[:, 2])], -1)).sum(-1)
        for joint, side in zip(REAR, (-1, 1)):  # roll so that the angles arrive at the carry's own wheel angles
            roll = (ahead + side * half_track * step[:, 2]) / WHEEL_RADIUS
            joints[:, joint] -= roll[::-1].cumsum()[::-1]
        pos, quat = self.links(base_pos, base_quat, joints)

        velocity = lambda x: np.gradient(x, 1 / self.fps, axis=0)
        yaw_speed = np.zeros((n, len(BODIES), 3))
        yaw_speed[..., 2] = velocity(path[:, 2])[:, None]
        joint_vel = velocity(joints)
        for wheel, joint in zip(self.wheels, REAR):
            axle = R.from_quat(quat[:, wheel][:, [1, 2, 3, 0]]).apply([0.0, 1.0, 0.0])
            yaw_speed[:, wheel] += axle * joint_vel[:, [joint]]
        hold = lambda name: np.repeat(clip[name][:1], n, 0)
        approach = {"joint_pos": joints, "joint_vel": joint_vel, "body_pos_w": pos, "body_quat_w": quat,
                    "body_lin_vel_w": velocity(pos), "body_ang_vel_w": yaw_speed,
                    "object_pos_w": hold("object_pos_w"), "object_quat_w": hold("object_quat_w"),
                    "object_lin_vel_w": np.zeros((n, 3)), "object_ang_vel_w": np.zeros((n, 3)),
                    "contact_targets": hold("contact_targets"), "grip_blend": np.zeros(n), "jaw_gap": hold("jaw_gap")}
        if set(approach) | {"fps"} != set(clip):
            raise ValueError(f"unexpected fields {set(clip) ^ set(approach)}")
        out = {k: np.concatenate([v, clip[k]]).astype(np.float32) for k, v in approach.items()}
        out["fps"] = clip["fps"]
        about |= {"approach_s": n / self.fps, "total_s": len(out["joint_pos"]) / self.fps, "min_clearance_m": gap.min(),
                  "segments": [(k, round(float(a), 3)) for k, a in segments if abs(a) >= 1e-3]}
        return out, about


def upright(clip):
    w, x, y, z = clip["body_quat_w"][0, 0]
    return clip["body_pos_w"][0, 0, 2] > 0.545 and 2 * (x * z - w * y) > 0.98 and np.abs(clip["joint_vel"][0]).max() < 0.6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip_dirs", type=Path, nargs="+",
                        default=[Path("motions/train_60_approach12"), Path("motions/train_60_approach12_mirror")])
    parser.add_argument("--dataset", type=Path, default=Path("planner_data/planner_49000.pt"), help="Its training split names the usable carries.")
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--distance", type=float, nargs=2, default=(0.5, 3.0), help="Robot to box at the start, in metres.")
    parser.add_argument("--max_facing_deg", type=float, default=100.0, help="Beyond 90 the other side of the box is the front; a little margin.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} is not empty")

    dataset = torch.load(args.dataset, map_location="cpu", weights_only=True, mmap=True)
    usable = {n for n, held_out in zip(dataset["clip_names"], dataset["clip_is_val"].tolist()) if not held_out and not n.startswith("approach_")}
    carries = {}
    for path in sorted(p for directory in args.clip_dirs for p in directory.glob("*.npz") if p.stem in usable):
        with np.load(path) as source:
            clip = {k: source[k] for k in source.files}
        if upright(clip):
            carries[path.stem] = clip
    rng, names = np.random.default_rng(args.seed), list(carries)
    print(f"{len(names)} carries that start upright")
    generator = Generator(int(carries[names[0]]["fps"][0]))
    args.output.mkdir(parents=True, exist_ok=True)
    report, rejected, worst = {}, [], np.zeros(2)
    while len(report) < args.count:
        carry = names[len(report) % len(names)]
        clip, about = generator.make(carries[carry], rng, args)
        if clip is None:
            rejected.append(about)
            continue
        worst = np.maximum(worst, kinematics_error(generator.model, generator.data, clip, stride=25))
        name = f"approach_random_{len(report):04d}"
        np.savez(args.output / f"{name}.npz", **clip)
        report[name] = {"carry": carry, **about}
    if worst.max() > 1e-3:
        raise ValueError(f"links do not match the joint angles: {worst}")
    Path(f"{args.output}_report.json").write_text(json.dumps({"clips": report, "rejected": rejected}, indent=1, default=float))
    total = sum(r["total_s"] for r in report.values())
    print(f"{len(report)} clips, {total / 60:.0f} min, of which approach {sum(r['approach_s'] for r in report.values()) / 60:.0f} min")
    print(f"starts without a clear path and redrawn: {len(rejected)}; worst kinematics error {worst[0]:.1e} m, {worst[1]:.1e} rad")


if __name__ == "__main__":
    main()
