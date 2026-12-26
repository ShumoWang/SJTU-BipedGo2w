"""Roll out a Go2W HOI residual checkpoint and compare joint torque, speed and range with the real Go2W limits.

Every reference starts at frame zero and runs until it ends or terminates, with the same environment
settings as eval_hoi.py (no pushes, no virtual object force, box friction 0.6/0.4). Torques are the
actuator model's PD efforts, recorded at every physics substep, before and after the simulator clip.
"""

import argparse
import csv
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from secrets import randbelow

from isaaclab.app import AppLauncher

TASK = "Tracking-HOI-Go2w-General-v0"

# Unitree go2w_description URDF (rl_sar_zoo/go2w_description/urdf/go2w_description.urdf).
# (pattern, peak torque Nm, max speed rad/s, lower rad, upper rad)
REAL_LIMITS = (
    ("hip", 23.7, 30.1, -1.0472, 1.0472),
    ("F._thigh", 23.7, 30.1, -1.5708, 3.4907),
    ("R._thigh", 23.7, 30.1, -0.5236, 4.5379),
    ("calf", 35.55, 20.07, -2.7227, -0.83776),
    ("wheel", 23.7, 30.1, None, None),
)
SUSTAINED_FRACTION = 0.8


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base_policy_path", type=Path, required=True)
    parser.add_argument("--motion_dir", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=600)
    parser.add_argument("--box_static_friction", type=float, default=0.6)
    parser.add_argument("--box_dynamic_friction", type=float, default=0.4)
    parser.add_argument("--stochastic", action="store_true", help="Sample residual actions instead of the mean.")
    parser.add_argument("--output", type=Path, required=True, help="Per-motion, per-joint CSV.")
    args = parser.parse_args()
    args.headless = True
    for name in ("checkpoint", "base_policy_path", "motion_dir", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def real_limit(joint_name):
    import re

    for pattern, torque, speed, lower, upper in REAL_LIMITS:
        if re.search(pattern, joint_name):
            return torque, speed, lower, upper
    raise KeyError(joint_name)


def main(args):
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg, handle_deprecated_rsl_rl_checkpoint
    from isaaclab_tasks.utils import load_cfg_from_registry

    import whole_body_tracking.tasks  # noqa: F401
    from whole_body_tracking.tasks.tracking.hoi_mdp.general_commands import GeneralMotionCommand

    class FixedClipCommand(GeneralMotionCommand):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            num_clips = len(self.motion.files)
            self.assigned_clips = torch.arange(self.num_envs, device=self.device) % num_clips

        def _adaptive_sampling(self, env_ids):
            reset_ids = env_ids[self.command_counter[env_ids] == 0]
            clip_ids = self.assigned_clips[reset_ids]
            self.motion_ids[reset_ids] = clip_ids
            self.time_steps[reset_ids] = self.motion.offsets[clip_ids]

    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = randbelow(2**31 - 1)
    env_cfg.sim.device = args.device
    env_cfg.events.push_robot = None
    env_cfg.events.virtual_object_force = None
    env_cfg.events.box_friction_curriculum = None
    # nominal dynamics: torque figures must not be scaled by randomized gains or masses
    for term in ("base_mass", "link_masses", "actuator_gains", "box_mass"):
        if hasattr(env_cfg.events, term):
            setattr(env_cfg.events, term, None)
    material = env_cfg.scene.CarryCube.spawn.physics_material
    material.static_friction, material.dynamic_friction = args.box_static_friction, args.box_dynamic_friction
    motion_cfg = env_cfg.commands.motion
    motion_cfg.fixed_start_step = 0
    motion_cfg.object_pose_range = {}
    motion_cfg.debug_vis = False
    motion_cfg.motion_dir = str(args.motion_dir)
    motion_cfg.class_type = FixedClipCommand
    motion_cfg.playback_mode = True
    motion_cfg.end_hold_s = 0.0
    env_cfg.scene.contact_forces.debug_vis = False

    gym_env = gym.make(TASK, cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
        base_env = env.unwrapped
        motion = base_env.command_manager.get_term("motion")
        files = motion.motion.files
        clip_ids = motion.assigned_clips
        lengths = motion.motion.lengths[clip_ids]

        # End each attempt with its own reference, as eval_hoi.py does.
        manager = base_env.termination_manager

        class ReferenceHorizon:
            def __init__(self, env, lengths):
                self.env, self.max_episode_length = env, lengths

            def __getattr__(self, name):
                return getattr(self.env, name)

        horizon = ReferenceHorizon(base_env, lengths)
        for name in ("time_out", "task_success_5cm", "task_success_10cm"):
            term = manager.get_term_cfg(name)
            func = term.func

            @wraps(func)
            def evaluate(env, _func=func, **params):
                return _func(horizon, **params)

            manager.set_term_cfg(name, term.replace(func=evaluate))
        term_names = manager.active_terms

        robot = base_env.scene["robot"]
        joint_names = robot.joint_names
        n_envs, n_joints, device = args.num_envs, len(joint_names), base_env.device
        limits = [real_limit(name) for name in joint_names]
        real_torque = torch.tensor([lim[0] for lim in limits], device=device)

        zeros = lambda: torch.zeros(n_envs, n_joints, device=device)  # noqa: E731
        stats = {
            "peak_torque": zeros(), "torque_sq_sum": zeros(), "saturated": zeros(), "sustained_run": zeros(),
            "longest_sustained": zeros(), "peak_speed": zeros(),
            "pos_min": torch.full((n_envs, n_joints), float("inf"), device=device),
            "pos_max": torch.full((n_envs, n_joints), float("-inf"), device=device),
        }
        substeps = torch.zeros(n_envs, device=device)
        active = torch.zeros(n_envs, dtype=torch.bool, device=device)
        sim_effort_limit = zeros()[0]

        for actuator in robot.actuators.values():
            indices = actuator.joint_indices
            if isinstance(indices, slice):
                indices = torch.arange(n_joints, device=device)[indices]
            indices = torch.as_tensor(indices, device=device)
            sim_effort_limit[indices] = actuator.effort_limit[0].to(device)
            original = actuator.compute

            def compute(control_action, joint_pos, joint_vel, _original=original, _actuator=actuator, _indices=indices):
                result = _original(control_action, joint_pos, joint_vel)
                effort = _actuator.computed_effort.abs()
                mask = active[:, None]
                peak = stats["peak_torque"][:, _indices]
                stats["peak_torque"][:, _indices] = torch.where(mask, torch.maximum(peak, effort), peak)
                stats["torque_sq_sum"][:, _indices] += torch.where(mask, effort.clamp(max=sim_effort_limit[_indices]) ** 2, 0)
                stats["saturated"][:, _indices] += (mask & (effort >= sim_effort_limit[_indices] - 1e-3)).float()
                above = mask & (effort.clamp(max=sim_effort_limit[_indices]) >= SUSTAINED_FRACTION * real_torque[_indices])
                run = (stats["sustained_run"][:, _indices] + 1) * above
                stats["sustained_run"][:, _indices] = run
                stats["longest_sustained"][:, _indices] = torch.maximum(stats["longest_sustained"][:, _indices], run)
                return result

            actuator.compute = compute

        runner = OnPolicyRunner(env, {**agent_cfg.to_dict(), "num_steps_per_env": 1}, log_dir=None, device=device)
        checkpoint = handle_deprecated_rsl_rl_checkpoint(str(args.checkpoint), version("rsl-rl-lib"))
        runner.load(checkpoint, load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        base_policy = torch.jit.load(str(args.base_policy_path), map_location=device).eval()
        base_obs_dim = next(p.shape[1] for n, p in base_policy.named_parameters() if n.endswith("mlp.0.weight"))
        physics_dt = base_env.physics_dt

        first_done = torch.zeros_like(lengths)
        flags = torch.zeros((n_envs, len(term_names)), dtype=torch.bool, device=device)
        with torch.inference_mode():
            obs, _ = env.reset()
            policy.reset(torch.ones_like(lengths, dtype=torch.bool))
            for step in range(1, lengths.max().item() + 1):
                active[:] = first_done == 0
                actions = base_policy(obs["policy"][:, :base_obs_dim]) + policy(obs, stochastic_output=args.stochastic)
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                substeps += active.float() * base_env.cfg.decimation
                # Joint state after the step, before any reset of a finished attempt is visible.
                speed = robot.data.joint_vel.abs()
                pos = robot.data.joint_pos
                still = active & ~dones.bool()
                stats["peak_speed"] = torch.where(still[:, None], torch.maximum(stats["peak_speed"], speed), stats["peak_speed"])
                stats["pos_min"] = torch.where(still[:, None], torch.minimum(stats["pos_min"], pos), stats["pos_min"])
                stats["pos_max"] = torch.where(still[:, None], torch.maximum(stats["pos_max"], pos), stats["pos_max"])
                finished = dones.bool() & active
                first_done[finished] = step
                flags[finished] = torch.stack([manager.get_term(name) for name in term_names], dim=1)[finished]
                if (first_done > 0).all():
                    break

        success = flags[:, term_names.index("task_success_10cm")]
        rms = (stats["torque_sq_sum"] / substeps.clamp_min(1)[:, None]).sqrt()
        saturated = stats["saturated"] / substeps.clamp_min(1)[:, None]
        sustained_s = stats["longest_sustained"] * physics_dt

        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for clip, path in enumerate(files):
            envs = (clip_ids == clip).nonzero().flatten()
            for j, name in enumerate(joint_names):
                torque, speed_limit, lower, upper = limits[j]
                rows.append({
                    "motion": path.name, "joint": name, "attempts": len(envs),
                    "success_10cm": success[envs].float().mean().item(),
                    "peak_torque_Nm": stats["peak_torque"][envs, j].max().item(),
                    "sim_clip_Nm": sim_effort_limit[j].item(), "real_peak_Nm": torque,
                    "saturated_time_pct": 100 * saturated[envs, j].mean().item(),
                    "rms_torque_Nm": rms[envs, j].mean().item(),
                    f"longest_above_{int(SUSTAINED_FRACTION * 100)}pct_real_s": sustained_s[envs, j].max().item(),
                    "peak_speed_rad_s": stats["peak_speed"][envs, j].max().item(), "real_speed_rad_s": speed_limit,
                    "pos_min_rad": stats["pos_min"][envs, j].min().item(), "pos_max_rad": stats["pos_max"][envs, j].max().item(),
                    "real_lower_rad": lower, "real_upper_rad": upper,
                })
        with args.output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Per-motion joint limits written to {args.output}", flush=True)
    finally:
        gym_env.close()


if __name__ == "__main__":
    options = parse_args()
    app = AppLauncher(options).app
    try:
        main(options)
    finally:
        app.close()
