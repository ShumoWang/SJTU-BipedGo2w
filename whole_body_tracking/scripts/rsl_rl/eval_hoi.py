"""Evaluate a Go2W HOI residual checkpoint from frame zero on each reference.

The residual policy acts with its mean action, as it does when deployed (no exploration noise).
"""

import argparse
import csv
import math
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from secrets import randbelow

from isaaclab.app import AppLauncher


SINGLE_TASK = "Tracking-HOI-Go2w-v0"
GENERAL_TASK = "Tracking-HOI-Go2w-General-v0"
FLAT_SINGLE_TASK = "Tracking-Flat-Go2w-v0"
FLAT_GENERAL_TASK = "Tracking-Flat-Go2w-General-v0"
SUCCESS_TERMS = ("task_success_5cm", "task_success_10cm")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="Show the simulator. Headless by default.")
    # AppLauncher pre-parses the parser, so register required inputs afterward.
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--task", required=True, choices=(SINGLE_TASK, GENERAL_TASK, FLAT_SINGLE_TASK, FLAT_GENERAL_TASK))
    parser.add_argument("--checkpoint", type=Path, help="Local residual model_<iteration>.pt.")
    parser.add_argument("--base_policy_path", type=Path, required=True, help="Frozen TorchScript base policy.")
    parser.add_argument("--base_only", action="store_true", help="Evaluate frozen base robot tracking without the residual.")
    motions = parser.add_mutually_exclusive_group(required=True)
    motions.add_argument("--motion_file", type=Path, help="Reference NPZ for the single-motion task.")
    motions.add_argument("--motion_dir", type=Path, help="Directory of reference NPZ files for the general task.")
    parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel environments.")
    parser.add_argument("--trials_per_env", type=int, default=1, help="Independent episode resets per environment.")
    parser.add_argument("--push_robot", action="store_true", help="Keep the HOI training task's random robot pushes.")
    parser.add_argument("--output", type=Path, help="Per-attempt CSV path. Defaults to beside the checkpoint.")
    parser.add_argument("--box_pose_noise", action="store_true", help="Keep the training reset offset of a resting box (off by default).")
    parser.add_argument("--box_static_friction", type=float, default=0.6, help="Box static friction (default 0.6, the curriculum's final value).")
    parser.add_argument("--box_dynamic_friction", type=float, default=0.4, help="Box dynamic friction (default 0.4).")
    parser.add_argument("--box_mass", type=float, help="Box mass in kg (HOI tasks; default: the task's 2.0 kg).")
    parser.add_argument(
        "--box_obs_max_distance",
        type=float,
        help="Limit how far away the policy sees the box (m, direction kept). Policy 49000 was trained with a box beside "
        "or behind the robot only up to 1.2 m and falls when it is much farther; use 1.15 for clips with far starts.",
    )
    parser.add_argument(
        "--end_hold_s",
        type=float,
        default=0.0,
        help="Seconds the robot must also hold each clip's last frame (default 0: score at the original clip end).",
    )
    parser.add_argument(
        "--front_hip_effort_limit",
        type=float,
        help="Override the simulated effort limit (Nm) of FL/FR_hip_joint only; other joints keep their limits.",
    )
    parser.add_argument(
        "--record_dir",
        type=Path,
        help="Also save the measured robot/box states of every rollout, one NPZ per reference (planner training data).",
    )
    args = parser.parse_args()
    args.headless = args.headless or not args.gui

    if args.base_only == (args.checkpoint is not None):
        parser.error("Provide either --base_only or --checkpoint")
    if args.trials_per_env < 1:
        parser.error("--trials_per_env must be positive")
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.base_only != (args.task in (FLAT_SINGLE_TASK, FLAT_GENERAL_TASK)):
        parser.error("--base_only requires a Tracking-Flat-Go2w task; residual evaluation requires a Tracking-HOI-Go2w task")
    if args.task in (SINGLE_TASK, FLAT_SINGLE_TASK) and args.motion_file is None:
        parser.error(f"{args.task} requires --motion_file")
    if args.task in (GENERAL_TASK, FLAT_GENERAL_TASK) and args.motion_dir is None:
        parser.error(f"{args.task} requires --motion_dir")
    for name in ("checkpoint", "base_policy_path", "motion_file"):
        path = getattr(args, name)
        if path is not None:
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f"--{name}: file does not exist: {path}")
            setattr(args, name, path)
    if args.motion_dir is not None:
        args.motion_dir = args.motion_dir.expanduser().resolve()
        count = sum(path.is_file() for path in args.motion_dir.glob("*.npz"))
        if not count:
            parser.error(f"--motion_dir contains no reference NPZ files: {args.motion_dir}")
        if count > args.num_envs:
            parser.error(f"--num_envs must be at least {count} to evaluate every reference")

    if args.record_dir is not None:
        if args.base_only or args.motion_dir is None or args.trials_per_env != 1:
            parser.error("--record_dir requires the general HOI task and one trial per environment")
        args.record_dir = args.record_dir.expanduser().resolve()
        if args.record_dir.exists() and any(args.record_dir.iterdir()):
            parser.error(f"--record_dir is not empty: {args.record_dir}")

    if args.output is None:
        source = args.motion_file or args.motion_dir
        model = args.checkpoint or args.base_policy_path
        prefix = "base" if args.base_only else model.stem
        args.output = model.with_name(f"{prefix}_hoi_eval_{source.stem}.csv")
    args.output = args.output.expanduser().resolve()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv file")
    return args


class ReferenceHorizon:
    """Expose clip-specific episode lengths to the existing termination terms."""

    def __init__(self, env, lengths):
        self.env = env
        self.max_episode_length = lengths

    def __getattr__(self, name):
        return getattr(self.env, name)

    def wrap(self, term):
        @wraps(term)
        def evaluate(env, **params):
            return term(self, **params)

        return evaluate


class RolloutRecorder:
    """Record measured states at the moment the policy observes them, paired with the reference frame it sees then.

    Row k of a rollout is the state in which the policy receives reference frame k, so a planner called there
    has to produce reference frames k, k+1, ... Positions are relative to the environment origin, i.e. in the
    same world frame as the reference clip.
    """

    def __init__(self, motion, origins, max_steps):
        import torch

        self.motion, self.origins = motion, origins
        num_envs, num_joints = motion.num_envs, motion.robot.num_joints
        sizes = {"base_pos_w": 3, "base_quat_w": 4, "joint_pos": num_joints, "joint_vel": num_joints,
                 "object_pos_w": 3, "object_quat_w": 4}
        self.data = {name: torch.zeros(max_steps, num_envs, size) for name, size in sizes.items()}

    def _measured(self):
        m = self.motion
        return {
            "base_pos_w": m.robot_anchor_pos_w - self.origins, "base_quat_w": m.robot_anchor_quat_w,
            "joint_pos": m.robot_joint_pos, "joint_vel": m.robot_joint_vel,
            "object_pos_w": m.box.data.root_pos_w - self.origins, "object_quat_w": m.box.data.root_quat_w,
        }

    def record(self, step, active):
        m = self.motion
        frames = m.time_steps - m.motion.offsets[m.motion_ids]
        if not (frames[active] == step).all():
            raise RuntimeError(f"Reference frame does not match rollout step {step}")
        for name, value in self._measured().items():
            self.data[name][step] = value.cpu()

    def save(self, directory, steps, successes, checkpoint):
        import numpy as np
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        library = self.motion.motion
        anchor = self.motion.motion_anchor_body_index
        clip_ids = self.motion.assigned_clips.cpu()
        for clip, path in enumerate(library.files):
            envs = (clip_ids == clip).nonzero().flatten()
            start, length = library.offsets[clip].item(), library.lengths[clip].item()
            frames = slice(start, start + length)
            reference = {
                "base_pos_w": library.body_pos_w[frames, anchor], "base_quat_w": library.body_quat_w[frames, anchor],
                "joint_pos": library.joint_pos[frames], "joint_vel": library.joint_vel[frames],
                "object_pos_w": library.object_pos_w[frames], "object_quat_w": library.object_quat_w[frames],
            }
            rollouts = {name: values[:length, envs].transpose(0, 1).numpy() for name, values in self.data.items()}
            valid = torch.tensor(steps)[envs].numpy()
            for values in rollouts.values():  # states after the end of an episode belong to its reset
                values[np.arange(length)[None] >= valid[:, None]] = np.nan
            np.savez(
                directory / path.name, fps=np.asarray(library.fps), joint_names=np.array(self.motion.robot.joint_names),
                valid_steps=valid, success=torch.tensor(successes)[envs].numpy(), checkpoint=str(checkpoint),
                **{f"meas_{name}": values for name, values in rollouts.items()},
                **{f"ref_{name}": values.cpu().numpy() for name, values in reference.items()},
            )
        print(f"Measured rollouts written to {directory}", flush=True)


def write_results(output, seed, files, clip_ids, lengths, steps, term_names, term_flags, base_only=False, object_errors=None, trials_per_env=1):
    num_envs = len(steps) // trials_per_env
    metrics = ("base_success",) if base_only else SUCCESS_TERMS
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "seed", "env_id", "trial", "motion", "reference_frames", "steps", "end_frame",
        "early_termination", "termination_terms", *metrics,
    )
    if object_errors is not None:
        fields += ("mean_object_position_error_m", "mean_object_orientation_error_deg")
    counts = [[0] * (1 + len(metrics)) for _ in files]
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for attempt, (clip, frames, end, flags) in enumerate(zip(clip_ids, lengths, steps, term_flags, strict=True)):
            triggered = {name for name, flag in zip(term_names, flags, strict=True) if flag}
            reached_end = end == frames and "time_out" in triggered
            passed = [reached_end and name in triggered for name in SUCCESS_TERMS]
            if base_only:
                passed = [reached_end and triggered == {"time_out"}]
            result = {
                "seed": seed,
                "env_id": attempt % num_envs,
                "trial": attempt // num_envs + 1,
                "motion": files[clip].name,
                "reference_frames": frames,
                "steps": end,
                "end_frame": end - 1,
                "early_termination": end < frames,
                "termination_terms": ",".join(name for name in term_names if name in triggered),
                **dict(zip(metrics, passed, strict=True)),
            }
            if object_errors is not None:
                mean_pos_m, mean_ori_rad = object_errors[attempt]
                result["mean_object_position_error_m"] = mean_pos_m
                result["mean_object_orientation_error_deg"] = math.degrees(mean_ori_rad)
            writer.writerow(result)
            counts[clip][0] += 1
            for index, success in enumerate(passed, start=1):
                counts[clip][index] += success

    labels = ("Base",) if base_only else ("5 cm", "10 cm")
    print("\nSuccess rates by reference (passed/attempts)", flush=True)
    for path, (attempts, *success_counts) in zip(files, counts, strict=True):
        scores = " | ".join(
            f"{label}: {passed / attempts:.1%} ({passed}/{attempts})"
            for label, passed in zip(labels, success_counts, strict=True)
        )
        print(f"{path.name} | {scores}", flush=True)
    attempts, *success_counts = map(sum, zip(*counts, strict=True))
    for name, successes in zip(metrics, success_counts, strict=True):
        print(f"{name} = {successes}/{attempts} ({successes / attempts:.1%})")
    print(f"Per-attempt results written to {output}")


def main(args):
    # Import the simulation and registered tasks after launching Isaac Sim.
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")

    import gymnasium as gym
    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        handle_deprecated_rsl_rl_cfg,
        handle_deprecated_rsl_rl_checkpoint,
    )
    from isaaclab_tasks.utils import load_cfg_from_registry

    import whole_body_tracking.tasks  # noqa: F401
    if args.base_only:
        from whole_body_tracking.tasks.tracking.mdp.general_commands import GeneralMotionCommand
    else:
        from whole_body_tracking.tasks.tracking.hoi_mdp.general_commands import GeneralMotionCommand

    class EvaluationMotionCommand(GeneralMotionCommand):
        """Use the normal HOI reset with an explicitly selected clip."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            num_clips = len(self.motion.files)
            clip_order = torch.randperm(num_clips, device=self.device)
            assignments = clip_order[torch.arange(self.num_envs, device=self.device) % num_clips]
            self.assigned_clips = assignments[torch.randperm(self.num_envs, device=self.device)]

        def _adaptive_sampling(self, env_ids):
            reset_ids = env_ids[self.command_counter[env_ids] == 0]
            clip_ids = self.assigned_clips[reset_ids]
            self.motion_ids[reset_ids] = clip_ids
            self.time_steps[reset_ids] = self.motion.offsets[clip_ids]

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    installed_version = version("rsl-rl-lib")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    seed = randbelow(2**31 - 1)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = seed
    env_cfg.sim.device = args.device
    if not args.base_only:
        if not args.push_robot:
            env_cfg.events.push_robot = None
        for term in ("virtual_object_force", "box_friction_curriculum"):
            setattr(env_cfg.events, term, None)
        material = env_cfg.scene.CarryCube.spawn.physics_material
        material.static_friction = args.box_static_friction
        material.dynamic_friction = args.box_dynamic_friction

    # Keep evaluation comparable with earlier runs: the robot_lab-style dynamics randomization added on
    # 2026-12-19 (masses, actuator gains, box mass) is off.
    for term in ("base_mass", "link_masses", "actuator_gains", "box_mass"):
        if hasattr(env_cfg.events, term):
            setattr(env_cfg.events, term, None)

    if args.box_obs_max_distance is not None:
        for term in ("cube_pos_b", "future_object_pos_b"):
            getattr(env_cfg.observations.policy, term).params["max_distance"] = args.box_obs_max_distance

    if args.box_mass is not None:
        env_cfg.scene.CarryCube.spawn.mass_props.mass = args.box_mass
        print(f"[INFO] Box mass: {args.box_mass} kg", flush=True)
    if args.front_hip_effort_limit is not None:
        legs = env_cfg.scene.robot.actuators["legs"]
        default = float(legs.effort_limit_sim)
        legs.effort_limit_sim = {
            "F[LR]_hip_joint": args.front_hip_effort_limit,
            "R[LR]_hip_joint": default,
            ".*_thigh_joint": default,
        }
        print(f"[INFO] Front hip effort limit: {args.front_hip_effort_limit} Nm (other hip/thigh joints {default} Nm)", flush=True)

    motion_cfg = env_cfg.commands.motion
    motion_cfg.fixed_start_step = 0
    if not args.box_pose_noise and hasattr(motion_cfg, "object_pose_range"):
        motion_cfg.object_pose_range = {}
    motion_cfg.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    if args.motion_dir is not None:
        motion_cfg.motion_dir = str(args.motion_dir)
        motion_cfg.class_type = EvaluationMotionCommand
        motion_cfg.playback_mode = True
        motion_cfg.end_hold_s = args.end_hold_s
    else:
        motion_cfg.motion_file = str(args.motion_file)

    gym_env = gym.make(args.task, cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
        motion = env.unwrapped.command_manager.get_term("motion")
        if args.motion_dir is not None:
            files = motion.motion.files
            clip_ids = motion.assigned_clips
            lengths = motion.motion.lengths[clip_ids]
        else:
            files = (args.motion_file,)
            clip_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            lengths = torch.full_like(clip_ids, motion.motion.time_step_total)
        fps = float(np.asarray(motion.motion.fps).item())
        if not math.isclose(fps * env.unwrapped.step_dt, 1.0, rel_tol=1e-6):
            raise ValueError(f"Reference FPS {fps:g} does not match control rate {1 / env.unwrapped.step_dt:g} Hz")

        manager = env.unwrapped.termination_manager
        horizon = ReferenceHorizon(env.unwrapped, lengths)
        for name in (("time_out",) if args.base_only else ("time_out", *SUCCESS_TERMS)):
            term = manager.get_term_cfg(name)
            manager.set_term_cfg(name, term.replace(func=horizon.wrap(term.func)))
        term_names = manager.active_terms

        policy = None
        if not args.base_only:
            # The runner is only used to load the actor. Avoid allocating a PPO
            # rollout of training length for thousands of evaluation environments.
            agent_cfg.num_steps_per_env = 1
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
            checkpoint = handle_deprecated_rsl_rl_checkpoint(str(args.checkpoint), installed_version)
            runner.load(checkpoint, load_cfg={"actor": True}, map_location=env.device)
            policy = runner.get_inference_policy(device=env.device)
        base_policy = torch.jit.load(str(args.base_policy_path), map_location=env.device).eval()
        base_obs_dim = next(
            parameter.shape[1] for name, parameter in base_policy.named_parameters() if name.endswith("mlp.0.weight")
        )
        obs_dim = env.get_observations()["policy"].shape[-1]
        expected_dim = base_obs_dim if args.base_only else base_obs_dim + 207
        if obs_dim != expected_dim:
            raise ValueError(f"{args.task}: expected {expected_dim} policy observations, got {obs_dim}")

        max_steps = lengths.max().item()
        attempts = env.num_envs * args.trials_per_env
        print(f"Evaluating {attempts} attempts on {len(files)} references with random seed {seed} (mean residual actions)", flush=True)
        steps, outcomes = [], []
        recorder = None
        if args.record_dir is not None:
            recorder = RolloutRecorder(motion, env.unwrapped.scene.env_origins, max_steps)
        errors = None if args.base_only else []
        with torch.inference_mode():
            for trial in range(1, args.trials_per_env + 1):
                print(f"Trial {trial}/{args.trials_per_env}", flush=True)
                first_done = torch.zeros_like(lengths)
                flags = torch.zeros((env.num_envs, len(term_names)), dtype=torch.bool, device=env.device)
                object_errors = None if args.base_only else torch.zeros_like(motion.last_episode_object_errors)
                obs, _ = env.reset()
                if policy is not None:
                    policy.reset(torch.ones_like(lengths, dtype=torch.bool))
                for step in range(1, max_steps + 1):
                    if recorder is not None:
                        recorder.record(step - 1, first_done == 0)
                    actions = base_policy(obs["policy"][:, :base_obs_dim])
                    if policy is not None:
                        actions = actions + policy(obs)  # mean action, as deployed
                    obs, _, dones, _ = env.step(actions)
                    if policy is not None:
                        policy.reset(dones)
                    finished = dones.bool() & (first_done == 0)
                    # The manager keeps the current step's flags after auto-reset.
                    # Do not overwrite results for clones that have already finished.
                    first_done[finished] = step
                    flags[finished] = torch.stack([manager.get_term(name) for name in term_names], dim=1)[finished]
                    if object_errors is not None:
                        object_errors[finished] = motion.last_episode_object_errors[finished]
                    if first_done.all().item():
                        break
                    if step % 200 == 0:
                        print(f"Step {step}/{max_steps}: {first_done.count_nonzero().item()}/{env.num_envs} finished", flush=True)
                else:
                    raise RuntimeError("Some attempts did not terminate by the end of their references")

                steps.extend(first_done.tolist())
                outcomes.extend(flags.tolist())
                if errors is not None:
                    errors.extend(object_errors.tolist())

        write_results(
            args.output, seed, files, clip_ids.tolist() * args.trials_per_env,
            lengths.tolist() * args.trials_per_env, steps, term_names, outcomes,
            base_only=args.base_only, object_errors=errors, trials_per_env=args.trials_per_env,
        )
        if recorder is not None:
            reached_end = [end == frames for end, frames in zip(steps, lengths.tolist(), strict=True)]
            success = [
                done and row[term_names.index("time_out")] and row[term_names.index("task_success_10cm")]
                for done, row in zip(reached_end, outcomes, strict=True)
            ]
            recorder.save(args.record_dir, steps, success, args.checkpoint)
    finally:
        gym_env.close()


if __name__ == "__main__":
    options = parse_args()
    app = AppLauncher(options).app
    try:
        main(options)
    finally:
        app.close()
