"""Train the motion planner on the file written by prepare_data.py.

Validation generates full chunks for held-out clips and reports their error against the reference in physical
units, next to the same numbers on training clips. A growing gap between the two means memorization.
"""

import argparse
import copy
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from planner_dataset import STATE_LAYOUT, PlannerWindows, rot6d_to_matrix, split
from planner_model import MotionPlanner

# Errors are averaged within a group first, so weights do not depend on the number of channels.
LOSS_WEIGHTS = {"base_pos": 2.0, "base_rot6d": 1.0, "leg_pos": 2.0, "wheel_vel": 0.5, "box_pos": 2.0, "box_rot6d": 1.0}


def weighted_loss(prediction, answer):
    error = split(F.smooth_l1_loss(prediction, answer, reduction="none"), STATE_LAYOUT)
    return sum(weight * error[name].mean() for name, weight in LOSS_WEIGHTS.items()) / sum(LOSS_WEIGHTS.values())


def physical_errors(plan, answer):
    """Mean error per frame of the horizon: positions in cm, angles in degrees, wheels in rad/s."""
    a, b = split(plan, STATE_LAYOUT), split(answer, STATE_LAYOUT)

    def angle(name):
        relative = rot6d_to_matrix(a[name]).transpose(-1, -2) @ rot6d_to_matrix(b[name])
        cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
        return torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))

    errors = {
        "base_cm": 100 * (a["base_pos"] - b["base_pos"]).norm(dim=-1), "base_deg": angle("base_rot6d"),
        "leg_deg": torch.rad2deg((a["leg_pos"] - b["leg_pos"]).abs().mean(-1)),
        "wheel_rad_s": (a["wheel_vel"] - b["wheel_vel"]).abs()[..., 2:].mean(-1),  # the front wheels never turn
        "box_cm": 100 * (a["box_pos"] - b["box_pos"]).norm(dim=-1), "box_deg": angle("box_rot6d"),
    }
    return {name: value.mean(0) for name, value in errors.items()}


class Evaluator:
    """Fixed windows, noise levels and noise, so that every evaluation is comparable."""

    def __init__(self, windows, model, count, seed=0):
        generator = torch.Generator(windows.device).manual_seed(seed)
        self.windows = windows
        index = torch.randint(len(windows), (count,), device=windows.device, generator=generator)
        self.history, self.goal, self.target = windows.batch(index)
        self.level = torch.randint(1, model.levels + 1, (count,), device=windows.device, generator=generator)
        self.noise = torch.randn(self.target.shape, device=windows.device, generator=generator)

    @torch.no_grad()
    def __call__(self, model):
        noisy, answer = model.corrupt(self.target, self.level, self.noise)
        loss = weighted_loss(model(noisy, self.level, self.history, self.goal), answer).item()
        plan = model.generate(self.history, self.goal, self.noise)
        return loss, physical_errors(self.windows.denormalize(plan, "target"), self.windows.denormalize(self.target, "target"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--name", default="planner")
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--ema", type=float, default=0.9995)
    parser.add_argument("--eval_every", type=int, default=2000)
    parser.add_argument("--save_every", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep_waiting", action="store_true", help="Also train on windows at which the robot only waits; it then tends to stall at the box.")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run; continues in the same folder.")
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    train = PlannerWindows(args.dataset, "train", device, skip_waiting=not args.keep_waiting)
    val = PlannerWindows(args.dataset, "val", device)
    model = MotionPlanner().to(device)
    compiled = torch.compile(model)  # shares the parameters; about twice as fast
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)

    def schedule(step):
        progress = min(max(step - args.warmup, 0) / max(args.steps - args.warmup, 1), 1.0)
        return min((step + 1) / args.warmup, 1.0) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step, best = 0, math.inf
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["planner"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best = state["step"], state["best"]
        torch.manual_seed(args.seed + step)
        folder = args.resume.resolve().parent
    else:
        folder = Path("logs/planner") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.name}"
        folder.mkdir(parents=True)
    writer = SummaryWriter(folder, purge_step=step or None)
    evaluators = {"val": Evaluator(val, model, 2048), "train": Evaluator(train, model, 2048)}

    def save(name, resumable=False):
        state = {"planner": average.state_dict(), "config": model.config, "stats": train.stats, "joint_names": train.joint_names,
                 "fps": train.fps, "dataset": str(args.dataset), "step": step, "best": best}
        if resumable:
            state |= {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
        torch.save(state, folder / f"{name}.tmp")
        (folder / f"{name}.tmp").replace(folder / name)

    print(f"{folder}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{len(train)} training and {len(val)} validation windows", flush=True)
    running, since, start = torch.zeros((), device=device), 0, time.time()
    model.train()
    while step < args.steps:
        history, goal, target = train.sample(args.batch_size)
        level = torch.randint(1, model.levels + 1, (len(target),), device=device)
        noisy, answer = model.corrupt(target, level, torch.randn_like(target))
        with torch.autocast(device, dtype=torch.bfloat16):
            prediction = compiled(noisy, level, history, goal)
        loss = weighted_loss(prediction.float(), answer)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()
        step += 1
        decay = min(args.ema, (1 + step) / (10 + step))
        torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)
        running += loss.detach()
        since += 1

        if step % args.eval_every == 0 or step == args.steps:
            if not math.isfinite(running.item()):
                raise RuntimeError(f"loss is not finite at step {step}")
            speed = since / (time.time() - start)
            writer.add_scalar("loss/train", running.item() / since, step)
            writer.add_scalar("steps_per_second", speed, step)
            print(f"step {step}/{args.steps} loss {running.item() / since:.4f} "
                  f"({speed:.0f} steps/s, {(args.steps - step) / speed / 60:.0f} min left)", flush=True)
            for name, evaluate in evaluators.items():
                value, errors = evaluate(average)
                writer.add_scalar(f"loss/{name}_ema", value, step)
                for metric, frames in errors.items():
                    writer.add_scalar(f"{name}/{metric}", frames.mean().item(), step)
                # Frames 0, 33 and 63: first command, last executed command, end of the chunk.
                summary = "  ".join(f"{m} {'/'.join(f'{f[i].item():.1f}' for i in (0, 33, 63))}" for m, f in errors.items())
                print(f"  {name:5s} loss {value:.4f}  {summary}", flush=True)
                if name == "val" and value < best:
                    best = value
                    save("best.pt")
            save("last.pt", resumable=True)
            running.zero_()
            since, start = 0, time.time()
        if step % args.save_every == 0:
            save(f"planner_{step}.pt")
    writer.close()


if __name__ == "__main__":
    main()
