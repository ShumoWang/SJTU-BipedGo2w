"""Write left-right mirrored copies (<clip>_mirror.npz) of Go2W reference clips.

The world is reflected across its x-z plane (y -> -y) and left and right legs swap roles.
Every clip is checked against forward kinematics of the MJCF model before it is written.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

MJCF = Path(__file__).resolve().parents[2] / (
    "source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/go2w.xml"
)
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf", "wheel") for leg in LEGS]
BODIES = ["base_link"] + [f"{leg}_{part}" for part in ("hip", "thigh", "calf", "wheel_link") for leg in LEGS]


def swapped(names):
    other = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
    return [names.index(other[n[:2]] + n[2:]) if n[:2] in other else i for i, n in enumerate(names)]


JOINT_SWAP, BODY_SWAP = swapped(JOINTS), swapped(BODIES)
JOINT_SIGN = np.array([-1.0 if "hip" in name else 1.0 for name in JOINTS])  # hip axes point forward, others sideways
VECTOR, AXIAL, QUAT = np.array([1.0, -1, 1]), np.array([-1.0, 1, -1]), np.array([1.0, -1, 1, -1])


def mirror(clip):
    out = {}
    for name, x in clip.items():
        if name in ("fps", "grip_blend", "jaw_gap"):
            y = x
        elif name in ("joint_pos", "joint_vel"):
            y = x[:, JOINT_SWAP] * JOINT_SIGN
        elif name == "contact_targets":  # (frames, left/right, xyz)
            y = x[:, ::-1] * VECTOR
        else:
            y = x[:, BODY_SWAP] if name.startswith("body_") else x
            y = y * (QUAT if "quat" in name else AXIAL if "ang_vel" in name else VECTOR)
        out[name] = np.asarray(y, dtype=x.dtype)
    return out


def kinematics_error(model, data, clip, stride=10):
    """Largest link position (m) and rotation (rad) difference between the stored links and the joint angles."""
    qpos = [model.joint(name).qposadr[0] for name in JOINTS]
    bodies = [model.body(name).id for name in BODIES]
    position = rotation = 0.0
    for k in range(0, len(clip["joint_pos"]), stride):
        data.qpos[:3], data.qpos[3:7] = clip["body_pos_w"][k, 0], clip["body_quat_w"][k, 0]
        data.qpos[qpos] = clip["joint_pos"][k]
        mujoco.mj_kinematics(model, data)
        position = max(position, np.abs(data.xpos[bodies] - clip["body_pos_w"][k]).max())
        a, b = data.xquat[bodies], clip["body_quat_w"][k]
        chord = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
        rotation = max(rotation, 2 * chord.max())
    return position, rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = sorted(args.source.glob("*.npz"))
    if not files:
        parser.error(f"no clips in {args.source}")
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    args.output.mkdir(parents=True, exist_ok=True)
    worst = [0.0, 0.0]
    for path in files:
        with np.load(path) as source:
            clip = {name: source[name] for name in source.files}
        flipped = mirror(clip)
        error = kinematics_error(model, data, flipped)
        if max(error) > 1e-3:
            raise ValueError(f"{path.name}: mirrored links do not match the joint angles, error {error}")
        worst = np.maximum(worst, error)
        np.savez(args.output / f"{path.stem}_mirror.npz", **flipped)
    print(f"{len(files)} mirrored clips in {args.output}; worst kinematics error {worst[0]:.1e} m, {worst[1]:.1e} rad")


if __name__ == "__main__":
    main()
