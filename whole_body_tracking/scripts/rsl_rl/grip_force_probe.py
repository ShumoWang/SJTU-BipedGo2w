"""Measure how much of the front-hip torque a Go2W HOI policy actually needs to hold the box.

Rolls out a residual checkpoint with the eval_hoi.py settings (no pushes, no virtual object force, box
friction 0.6/0.4, nominal masses and gains). While the box is held (both front wheels touch it and it is
lifted off its start height), every policy step records, per front wheel:

* the normal force N and the friction force F_t between wheel and box (contact sensor, world frame),
* the effective static friction coefficient mu = (mu_wheel + mu_box) / 2 (PhysX "average" combine),
* the applied front-hip torque.

Friction utilization u = F_t / (mu * N) says how close the grip is to slipping: u = 1 means the normal
force is just enough. The torque that would give exactly that normal force is estimated as |tau| * u
(the hip torque that produces the clamp scales with N for a fixed pose).
"""

import argparse
import csv
from importlib.metadata import version
from pathlib import Path
from secrets import randbelow

from isaaclab.app import AppLauncher

TASK = "Tracking-HOI-Go2w-General-v0"


def main(args):
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg, handle_deprecated_rsl_rl_checkpoint
    from isaaclab_tasks.utils import load_cfg_from_registry

    import whole_body_tracking.tasks  # noqa: F401
    from whole_body_tracking.tasks.tracking.hoi_mdp.general_commands import GeneralMotionCommand

    class FixedClipCommand(GeneralMotionCommand):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.assigned_clips = torch.arange(self.num_envs, device=self.device) % len(self.motion.files)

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
    for term in ("push_robot", "virtual_object_force", "box_friction_curriculum", "base_mass", "link_masses",
                 "actuator_gains", "box_mass"):
        if hasattr(env_cfg.events, term):
            setattr(env_cfg.events, term, None)
    env_cfg.scene.CarryCube.spawn.mass_props.mass = args.box_mass
    material = env_cfg.scene.CarryCube.spawn.physics_material
    material.static_friction, material.dynamic_friction = 0.6, 0.4
    # one sensor per wheel: PhysX needs one filter match per sensor body
    for side in ("FL", "FR"):
        setattr(env_cfg.scene, f"grip_{side}", ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/base_link/{side}_wheel_link",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/CarryCube"],
            track_friction_forces=True,
            track_contact_points=True,
            max_contact_data_count_per_prim=8,
            history_length=1,
        ))
        # other front-limb links: do they touch the box too?
        for link in ("calf", "thigh", "hip"):
            setattr(env_cfg.scene, f"touch_{side}_{link}", ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/base_link/{side}_{link}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/CarryCube"],
                history_length=1,
            ))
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
        device, n = base_env.device, args.num_envs
        motion = base_env.command_manager.get_term("motion")
        files = motion.motion.files
        clip_ids = motion.assigned_clips
        lengths = motion.motion.lengths[clip_ids]
        robot, box = base_env.scene["robot"], base_env.scene["CarryCube"]
        sensors = [base_env.scene["grip_FL"], base_env.scene["grip_FR"]]
        hip_ids = [robot.joint_names.index(j) for j in ("FL_hip_joint", "FR_hip_joint")]

        # effective static friction per env and front wheel: PhysX average of wheel and box materials
        mats = robot.root_physx_view.get_material_properties().to(device)  # (N, shapes, 3)
        # shapes per body, as Isaac Lab's material randomization event computes them
        body_shape_counts = [
            robot._physics_sim_view.create_rigid_body_view(path).max_shapes for path in robot.root_physx_view.link_paths[0]
        ]
        link_names = [path.split("/")[-1] for path in robot.root_physx_view.link_paths[0]]
        starts = [sum(body_shape_counts[:i]) for i in range(len(body_shape_counts))]
        mu_wheel = torch.full((n, 2), float("nan"), device=device)
        for k, name in enumerate(("FL_wheel_link", "FR_wheel_link")):
            b = link_names.index(name)
            mu_wheel[:, k] = mats[:, starts[b] : starts[b] + body_shape_counts[b], 0].mean(1)
        mu_box = 0.6
        mu = (mu_wheel + mu_box) / 2.0
        print(f"[probe] wheel shapes/body {body_shape_counts}; mu_wheel range "
              f"{mu_wheel.nanmean():.2f} ({mu_wheel.min():.2f}-{mu_wheel.max():.2f})", flush=True)

        runner = OnPolicyRunner(env, {**agent_cfg.to_dict(), "num_steps_per_env": 1}, log_dir=None, device=device)
        checkpoint = handle_deprecated_rsl_rl_checkpoint(str(args.checkpoint), version("rsl-rl-lib"))
        runner.load(checkpoint, load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        base_policy = torch.jit.load(str(args.base_policy_path), map_location=device).eval()
        base_obs_dim = next(p.shape[1] for name, p in base_policy.named_parameters() if name.endswith("mlp.0.weight"))

        keys = ("held_steps", "N", "Ft", "u", "tau", "tau_needed", "u_max", "N_min")
        acc = {k: torch.zeros(n, device=device) for k in keys}
        acc["u_max"][:] = 0.0
        all_u, all_tau, all_need, all_ratio, all_N = [], [], [], [], []
        from isaaclab.utils.math import quat_apply_inverse
        wheel_body = [robot.body_names.index(b) for b in ("FL_wheel_link", "FR_wheel_link")]
        all_axial, all_radial, all_box_local = [], [], []
        touch = {f"{sd}_{ln}": base_env.scene[f"touch_{sd}_{ln}"] for sd in ("FL", "FR") for ln in ("calf", "thigh", "hip")}
        touch_steps = {k: 0 for k in touch}
        held_total = 0
        first_done = torch.zeros_like(lengths)
        with torch.inference_mode():
            obs, _ = env.reset()
            policy.reset(torch.ones_like(lengths, dtype=torch.bool))
            z0 = box.data.root_pos_w[:, 2].clone()
            for step in range(1, lengths.max().item() + 1):
                active = first_done == 0
                actions = base_policy(obs["policy"][:, :base_obs_dim]) + policy(obs, stochastic_output=False)
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                fn = torch.stack([sen.data.force_matrix_w[:, 0, 0, :] for sen in sensors], 1)  # (N, 2, 3)
                ff = torch.nan_to_num(torch.stack([sen.data.friction_forces_w[:, 0, 0, :] for sen in sensors], 1))
                N = fn.norm(dim=-1)  # (N, 2)
                Ft = ff.norm(dim=-1)
                tau = robot.data.applied_torque[:, hip_ids].abs()  # (N, 2)
                held = active & ~dones.bool() & (N > 5.0).all(1) & (box.data.root_pos_w[:, 2] > z0 + 0.05)
                u = Ft / (mu * N).clamp_min(1e-6)
                need = tau * u.clamp(max=1.0)
                h = held.float()
                acc["held_steps"] += h
                acc["N"] += h * N.mean(1)
                acc["Ft"] += h * Ft.mean(1)
                acc["u"] += h * u.mean(1)
                acc["tau"] += h * tau.mean(1)
                acc["tau_needed"] += h * need.mean(1)
                acc["N_min"] += h * (Ft / mu).mean(1)
                acc["u_max"] = torch.where(held, torch.maximum(acc["u_max"], u.max(1).values), acc["u_max"])
                if held.any():
                    held_total += int(held.sum())
                    for k, sen in touch.items():
                        touch_steps[k] += int(((sen.data.force_matrix_w[:, 0, 0, :].norm(dim=-1) > 1.0) & held).sum())
                    cp = torch.stack([sen.data.contact_pos_w[:, 0, 0, :] for sen in sensors], 1)  # (N, 2, 3)
                    wp = robot.data.body_pos_w[:, wheel_body]
                    wq = robot.data.body_quat_w[:, wheel_body]
                    local = quat_apply_inverse(wq.reshape(-1, 4), (cp - wp).reshape(-1, 3)).reshape(n, 2, 3)
                    ok = held[:, None] & torch.isfinite(local).all(-1)
                    all_axial.append(local[..., 1][ok].cpu())
                    all_radial.append(local[..., [0, 2]].norm(dim=-1)[ok].cpu())
                    bl = quat_apply_inverse(box.data.root_quat_w[:, None].expand(-1, 2, -1).reshape(-1, 4),
                                            (cp - box.data.root_pos_w[:, None]).reshape(-1, 3)).reshape(n, 2, 3)
                    all_box_local.append(bl[ok].cpu())
                    all_u.append(u[held].flatten().cpu())
                    all_tau.append(tau[held].flatten().cpu())
                    all_need.append(need[held].flatten().cpu())
                    all_ratio.append((Ft / N.clamp_min(1e-6))[held].flatten().cpu())
                    all_N.append(N[held].flatten().cpu())
                first_done[dones.bool() & active] = step
                if (first_done > 0).all():
                    break

        U, T, NEED = torch.cat(all_u), torch.cat(all_tau), torch.cat(all_need)
        q = torch.tensor([0.5, 0.9, 0.99])
        print(f"[probe] held wheel-steps: {U.numel()}", flush=True)
        R, NN = torch.cat(all_ratio), torch.cat(all_N)
        print(f"[probe] raw Ft/N: p50/p90/p99/max = {[round(x, 3) for x in R.quantile(torch.tensor([0.5, 0.9, 0.99, 1.0])).tolist()]}",
              flush=True)
        print(f"[probe] normal force per wheel N: mean {NN.mean():.1f}, p10/p50/p90 = "
              f"{[round(x, 1) for x in NN.quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()]}", flush=True)
        print(f"[probe] friction utilization u = Ft/(mu N): p50/p90/p99 = {[round(x, 3) for x in U.quantile(q).tolist()]}",
              flush=True)
        print(f"[probe] applied front-hip |tau| Nm: mean {T.mean():.1f}, p50/p90/p99 = "
              f"{[round(x, 1) for x in T.quantile(q).tolist()]}, share >= 23.4 Nm: {100 * (T >= 23.4).float().mean():.1f}%",
              flush=True)
        print(f"[probe] torque for just-enough grip (|tau|*u): mean {NEED.mean():.1f}, p50/p90/p99 = "
              f"{[round(x, 1) for x in NEED.quantile(q).tolist()]}", flush=True)

        AX, RA, BL = torch.cat(all_axial), torch.cat(all_radial), torch.cat(all_box_local)
        q3 = torch.tensor([0.1, 0.5, 0.9])
        print(f"[probe] contact point vs wheel centre: axial (along spin axis) p10/50/90 = "
              f"{[round(x, 4) for x in AX.quantile(q3).tolist()]} m; radial p10/50/90 = "
              f"{[round(x, 4) for x in RA.quantile(q3).tolist()]} m (wheel radius 0.086, half width ~0.026)", flush=True)
        half = torch.tensor(env_cfg.scene.CarryCube.spawn.size) / 2
        print(f"[probe] box half size {half.tolist()}; contact point in box frame p10/50/90: "
              f"x {[round(v, 3) for v in BL[:, 0].quantile(q3).tolist()]}, |y| {[round(v, 3) for v in BL[:, 1].abs().quantile(q3).tolist()]}, "
              f"z {[round(v, 3) for v in BL[:, 2].quantile(q3).tolist()]}", flush=True)
        print("[probe] other front links touching box (% of held steps): "
              + ", ".join(f"{k} {100 * v / max(held_total, 1):.1f}%" for k, v in touch_steps.items()), flush=True)

        rows = []
        steps = acc["held_steps"].clamp_min(1)
        for c, f in enumerate(files):
            envs = (clip_ids == c) & (acc["held_steps"] > 0)
            if not envs.any():
                continue
            mean = {k: (acc[k][envs] / steps[envs]).mean().item() for k in ("N", "Ft", "u", "tau", "tau_needed", "N_min")}
            rows.append({"motion": Path(f).name, "held_s": (acc["held_steps"][envs].mean() * base_env.step_dt).item(),
                         "normal_N": mean["N"], "friction_N": mean["Ft"], "needed_normal_N": mean["N_min"],
                         "utilization": mean["u"], "utilization_max": acc["u_max"][envs].max().item(),
                         "hip_torque_Nm": mean["tau"], "hip_torque_needed_Nm": mean["tau_needed"]})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[probe] per-motion grip written to {args.output}", flush=True)
    finally:
        gym_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base_policy_path", type=Path, required=True)
    parser.add_argument("--motion_dir", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=600)
    parser.add_argument("--box_mass", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    main(args)
    app.close()
