"""Turn recorded tracker rollouts (eval_hoi.py --record_dir) into the planner's training file.

Failed rollouts are dropped, and so are clips the tracker cannot follow reliably (--min_success, only for clips with
at least 10 rollouts: fewer say little about the rate). Whole clips are held out for validation, never single windows:
neighbouring windows are nearly identical. Carries that approach clips reuse stay in the training split,
and a mirrored clip (<clip>_mirror) is always in the same split as its original.
Normalization statistics come from the training split only.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from planner_dataset import LEG_JOINTS, WORLD_DIM, PlannerWindows

APPROACH_CARRIES = {"sub10_largebox_084", "sub7_largebox_016", "sub3_largebox_003", "sub12_largebox_071"}


def world_states(data, prefix):
    fields = [data[f"{prefix}_{name}"] for name in ("base_pos_w", "base_quat_w", "joint_pos", "joint_vel", "object_pos_w", "object_quat_w")]
    fields[2], fields[3] = fields[2][..., :LEG_JOINTS], fields[3][..., LEG_JOINTS:]
    return torch.from_numpy(np.concatenate(fields, axis=-1).astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min_success", type=float, default=0.8, help="Drop clips below this tracker success rate.")
    parser.add_argument("--val_clips", type=int, default=6, help="Number of carry clips held out for validation.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = []
    for directory in args.rollout_dirs:
        found = sorted(directory.glob("*.npz"))
        if not found:
            parser.error(f"no rollouts in {directory}")
        files += found
    if len({path.stem for path in files}) != len(files):
        parser.error("the rollout directories contain clips with the same name")
    measured, reference, rollout_clip, clip_length, names = [], [], [], [], []
    joint_names, fps, dropped = None, None, 0
    for path in files:
        with np.load(path) as data:
            joints, rate = data["joint_names"].tolist(), float(data["fps"])
            if joint_names is None:
                joint_names, fps = joints, rate
                if any("wheel" in n for n in joints[:LEG_JOINTS]) or not all("wheel" in n for n in joints[LEG_JOINTS:]):
                    raise ValueError(f"expected {LEG_JOINTS} leg joints followed by the wheels, got {joints}")
            if (joints, rate) != (joint_names, fps):
                raise ValueError(f"{path}: joint order or frame rate differs from the other clips")
            success = data["success"]
            if not success.any() or (len(success) >= 10 and success.mean() < args.min_success):
                print(f"dropped clip {path.stem}: tracker success {success.mean():.0%}")
                continue
            states = world_states(data, "meas")[torch.from_numpy(success)]
            if not torch.isfinite(states).all():
                raise ValueError(f"{path}: non-finite measured states")
            dropped += int((~success).sum())
            reference.append(world_states(data, "ref"))
        clip_length.append(states.shape[1])
        rollout_clip += [len(names)] * len(states)
        names.append(path.stem)
        measured.append(states.reshape(-1, WORLD_DIM))

    originals = [n.removesuffix("_mirror") for n in names]
    candidates = sorted({n for n in originals if not n.startswith("approach_")} - APPROACH_CARRIES)
    val = set(random.Random(args.seed).sample(candidates, args.val_clips))
    rollout_clip, clip_length = torch.tensor(rollout_clip), torch.tensor(clip_length)
    rollout_length = clip_length[rollout_clip]
    dataset = {
        "measured": torch.cat(measured), "reference": torch.cat(reference),
        "rollout_clip": rollout_clip, "rollout_offset": rollout_length.cumsum(0) - rollout_length,
        "clip_length": clip_length, "clip_offset": clip_length.cumsum(0) - clip_length,
        "clip_is_val": torch.tensor([n in val for n in originals]),
        "clip_names": names, "joint_names": joint_names, "fps": fps, "stats": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, args.output)

    windows = PlannerWindows(args.output)
    index = torch.randperm(len(windows), generator=torch.Generator().manual_seed(args.seed))[:100_000]
    parts = [windows.raw(chunk) for chunk in index.split(5_000)]
    # Measured and reference states need separate statistics: some reference channels (rear hips, body roll)
    # are constant, while the measured ones move.
    for kind in ("history", "goal", "target"):
        x = torch.cat([p[kind].flatten(0, -2) for p in parts])
        dataset["stats"][f"{kind}_mean"] = x.mean(0)
        dataset["stats"][f"{kind}_std"] = x.std(0).clamp_min(0.01)
    torch.save(dataset, args.output)

    print(f"clips {len(names)} (validation: {', '.join(n for n, o in zip(names, originals) if o in val)})")
    print(f"rollouts kept {len(rollout_clip)}, failed and dropped {dropped}")
    print(f"windows: train {len(windows)}, val {len(PlannerWindows(args.output, 'val'))}")
    print(f"saved {args.output} ({args.output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
