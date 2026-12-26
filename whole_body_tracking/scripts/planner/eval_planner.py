"""Closed-loop evaluation: the planner gets only the measured state and the box goal, the frozen tracker executes.

Each task is taken from a clip: its first frame places the robot and the box, its last box pose is the goal.
An attempt succeeds if the robot never falls and the box ends within 10 cm and 30 degrees of the goal. This does
not depend on the reference, so `--planner reference` (track the recorded clip) is scored by the same rule.
With --random_goals the clip only provides the start; the goal is drawn at random.
With --play the attempts are shown in a window at real speed, one after another, with the goal as a green box.
With --video they are saved to a file instead.
"""

import argparse
import csv
import sys
import time
from importlib.metadata import version
from pathlib import Path

from isaaclab.app import AppLauncher

TASK = "Tracking-HOI-Go2w-General-v0"
RUNS = Path("logs/rsl_rl")
TRACKER = RUNS / "go2w_hoi_residual/2026-12-21_02-26-40_hoi_residual_v3_gatedreset_from45000/model_49000.pt"
BASE_POLICY = RUNS / "go2w_flat/2026-12-20_07-49-59_go2w_general_72motions_v3_hold3s/exported/policy.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--planner", required=True, help="Planner checkpoint, or 'reference' to track the recorded clip.")
    parser.add_argument("--motion_dir", type=Path, default=Path("motions/train_60_approach12"))
    parser.add_argument("--checkpoint", type=Path, default=TRACKER, help="Residual tracker.")
    parser.add_argument("--base_policy_path", type=Path, default=BASE_POLICY)
    parser.add_argument("--dataset", type=Path, default=Path("planner_data/planner_49000.pt"), help="Tells which clips are held out.")
    parser.add_argument("--num_envs", type=int, help="Default 720, or 1 with --play.")
    parser.add_argument("--execute_frames", type=int, default=30, help="Frames of each chunk to execute before replanning.")
    parser.add_argument("--random_goals", type=float, nargs=2, metavar=("MIN_M", "MAX_M"),
                        help="Draw goals at this distance from the box start, in any direction and with any turn.")
    parser.add_argument("--random_starts", type=float, nargs=2, metavar=("MIN_M", "MAX_M"),
                        help="Also place the box at this distance from the robot, in any direction and with any yaw. "
                             "The robot starts standing. Needs --random_goals.")
    parser.add_argument("--box_obs_max_distance", type=float, default=1.15,
                        help="Limit how far away the tracker (not the planner) sees the box. Tracker 49000 never saw a box "
                             "beside or behind it beyond 1.2 m and falls when it is much farther.")
    parser.add_argument("--time_s", type=float, help="Same time limit for every attempt instead of clip length + extra_s.")
    parser.add_argument("--extra_s", type=float, default=3.0, help="Time on top of the clip length to finish the task.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gui", action="store_true", help="Show the simulator. Headless by default.")
    parser.add_argument("--play", action="store_true", help="Watch attempts from random start clips until the window is closed.")
    parser.add_argument("--video", type=Path, help="Like --play, but without a window: save the attempts to this MP4 file.")
    parser.add_argument("--attempts", type=int, default=5, help="Number of attempts in the --video file.")
    parser.add_argument("--motion", help="With --play: always start from this clip, e.g. sub8_largebox_046.")
    parser.add_argument("--output", type=Path, help="Per-attempt CSV.")
    args = parser.parse_args()
    if args.video:
        if args.attempts < 1 or args.video.suffix != ".mp4":
            parser.error("--video needs an .mp4 file name and at least one attempt")
        if args.video.exists():
            parser.error(f"{args.video} already exists")
        args.play = args.headless = args.enable_cameras = True
        args.num_envs = 1
    if args.random_goals and (args.planner == "reference" or (args.time_s is None and not args.play)):
        parser.error("--random_goals needs a planner checkpoint and, without --play, --time_s")
    if args.random_starts and not args.random_goals:
        parser.error("--random_starts needs --random_goals")
    args.num_envs = args.num_envs or (1 if args.play else 720)
    args.headless = args.headless or not (args.gui or args.play)
    return args


def start_clips(args, command):
    """Clips that may provide the start; with a random box position only those in which the robot stands upright."""
    from planner_dataset import WORLD_LAYOUT, quat_to_matrix, split
    import torch

    ids = torch.arange(len(command.clips.files), device=command.device)
    if args.random_starts:
        state = split(command.clip_frames(ids, torch.zeros_like(ids), 1)[:, 0], WORLD_LAYOUT)
        ids = ids[(state["base_pos"][:, 2] > 0.55) & (quat_to_matrix(state["base_quat"])[:, 2, 0] > 0.98)]
    return ids.tolist()


def play(args, app, env, command, act):
    """Show attempts at real speed until the window is closed."""
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab.utils.math import quat_error_magnitude
    from planner_dataset import WORLD_LAYOUT, split

    names = [path.stem for path in command.clips.files]
    if args.motion and args.motion not in names:
        raise ValueError(f"--motion {args.motion} is not in {args.motion_dir}")
    marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/box_goal", markers={"goal": sim_utils.CuboidCfg(
        size=tuple(2 * h for h in command.cfg.object_half_extents),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.2), opacity=0.35))}))
    choices = [names.index(args.motion)] if args.motion else start_clips(args, command)
    choices = torch.tensor(choices, device=env.device)
    dt, seconds = env.unwrapped.step_dt, args.time_s or 60.0
    video, attempt = None, 0
    if args.video:
        import imageio

        args.video.parent.mkdir(parents=True, exist_ok=True)
        video = imageio.get_writer(args.video, fps=round(1 / dt))
    while app.is_running() and not (video and attempt == args.attempts):
        attempt += 1
        command.clip_ids = choices[torch.randint(len(choices), command.clip_ids.shape, device=env.device)]
        obs, _ = env.reset()
        goal, state = split(command.goal, WORLD_LAYOUT), split(command.measured_state(), WORLD_LAYOUT)
        distance = (goal["box_pos"] - state["box_pos"]).norm(dim=-1)
        print(f"start {names[command.clip_ids[0]]}, box has to move {distance[0]:.2f} m", flush=True)
        if video:  # a fixed camera that keeps the robot, the box and the goal in view
            points = torch.stack([state["base_pos"][0], state["box_pos"][0], goal["box_pos"][0]]) + env.unwrapped.scene.env_origins[0]
            low, high = points.min(dim=0).values, points.max(dim=0).values
            target = (low + high) / 2
            target[2] = 0.3
            back = 1.4 + 0.75 * (high - low)[:2].norm()
            eye = target + back * torch.tensor([0.75, 0.75, 0.65], device=target.device)
            env.unwrapped.sim.set_camera_view(eye.tolist(), target.tolist())
            marker.visualize(goal["box_pos"] + env.unwrapped.scene.env_origins, goal["box_quat"])
            for _ in range(5):  # let the renderer settle on the new view
                env.unwrapped.render()
        lifted, resting = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device), 0
        for step in range(round(seconds / dt)):
            begin = time.time()
            marker.visualize(goal["box_pos"] + env.unwrapped.scene.env_origins, goal["box_quat"])
            obs, _, _, _ = env.step(act(obs))
            state = split(command.measured_state(), WORLD_LAYOUT)
            height = state["box_pos"][:, 2]
            error = (state["box_pos"] - goal["box_pos"]).norm(dim=-1)
            angle = torch.rad2deg(quat_error_magnitude(state["box_quat"], goal["box_quat"]))
            lifted |= height > 0.25
            done = lifted & (height < 0.15) & (error <= 0.10) & (angle <= 30)
            resting = resting + 1 if done.all() else 0
            if resting * dt >= 3.0 or (state["base_pos"][:, 2] < 0.3).any() or not app.is_running():
                break
            if video:
                video.append_data(env.unwrapped.render())
            else:
                time.sleep(max(0.0, dt - (time.time() - begin)))
        result = "fell" if state["base_pos"][0, 2] < 0.3 else "success" if done[0] else "still holding the box" if height[0] > 0.2 else "not at the goal"
        print(f"  {result} after {(step + 1) * dt:.0f} s, box error {100 * error[0]:.1f} cm, {angle[0]:.0f} deg", flush=True)
    if video:
        video.close()
        print(f"saved {args.video}", flush=True)


def main(args, app):
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")

    import gymnasium as gym
    import torch
    from dataclasses import fields
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.utils.math import quat_error_magnitude
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg, handle_deprecated_rsl_rl_checkpoint
    from isaaclab_tasks.utils import load_cfg_from_registry

    import whole_body_tracking.tasks  # noqa: F401
    from planned_motion import DiffusionPlanner, PlannedMotionCommandCfg, ReferencePlanner
    from planner_dataset import WORLD_LAYOUT, planning_frame, quat_to_matrix, split

    torch.manual_seed(args.seed)
    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    installed = version("rsl-rl-lib")
    agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), installed)
    env_cfg.scene.num_envs, env_cfg.seed, env_cfg.sim.device = args.num_envs, args.seed, args.device
    # Same conditions as eval_hoi.py: final friction, no pushes, no dynamics randomization, nominal box mass.
    for term in ("push_robot", "virtual_object_force", "box_friction_curriculum", "base_mass", "link_masses", "actuator_gains", "box_mass"):
        setattr(env_cfg.events, term, None)
    for term in ("cube_pos_b", "future_object_pos_b"):
        getattr(env_cfg.observations.policy, term).params["max_distance"] = args.box_obs_max_distance
    material = env_cfg.scene.CarryCube.spawn.physics_material
    material.static_friction, material.dynamic_friction = 0.6, 0.4
    env_cfg.scene.contact_forces.debug_vis = False
    # Rewards and early terminations compare the robot with the full reference; success is judged below instead.
    for group in (env_cfg.rewards, env_cfg.terminations):
        for term in list(vars(group)):
            if term != "time_out":
                setattr(group, term, None)
    env_cfg.episode_length_s = 1e4

    planner = ReferencePlanner() if args.planner == "reference" else DiffusionPlanner(args.planner, args.device)
    old = env_cfg.commands.motion
    kept = {f.name: getattr(old, f.name) for f in fields(old) if f.name != "class_type"}
    kept |= {"motion_dir": str(args.motion_dir), "object_pose_range": {}, "debug_vis": False, "end_hold_s": 0.0, "playback_mode": True}
    env_cfg.commands.motion = PlannedMotionCommandCfg(**kept, planner=planner, execute_frames=args.execute_frames,
                                                       random_goal_distance=tuple(args.random_goals) if args.random_goals else None,
                                                       random_start_distance=tuple(args.random_starts) if args.random_starts else None)

    if args.video:
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.resolution = (1280, 720)
    gym_env = gym.make(TASK, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    try:
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
        command = env.unwrapped.command_manager.get_term("motion")
        agent_cfg.num_steps_per_env = 1
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
        runner.load(handle_deprecated_rsl_rl_checkpoint(str(args.checkpoint), installed), load_cfg={"actor": True}, map_location=env.device)
        residual = runner.get_inference_policy(device=env.device)
        base = torch.jit.load(str(args.base_policy_path), map_location=env.device).eval()
        base_dim = next(p.shape[1] for n, p in base.named_parameters() if n.endswith("mlp.0.weight"))

        def act(obs):
            return base(obs["policy"][:, :base_dim]) + residual(obs)

        if args.play:
            with torch.inference_mode():
                play(args, app, env, command, act)
            return

        names = [path.stem for path in command.clips.files]
        choices = torch.tensor(start_clips(args, command), device=env.device)
        command.clip_ids = choices[torch.arange(env.num_envs, device=env.device) % len(choices)]
        limit = command.clips.lengths[command.clip_ids] + round(args.extra_s * float(command.clips.fps))
        if args.time_s is not None:
            limit = torch.full_like(limit, round(args.time_s * float(command.clips.fps)))
        fell_at, placed_at, lifted_again = (torch.zeros_like(limit) for _ in range(3))
        final, highest = torch.zeros(env.num_envs, 3, device=env.device), torch.zeros(env.num_envs, device=env.device)
        start = None
        with torch.inference_mode():
            obs, _ = env.reset()
            for step in range(1, limit.max().item() + 1):
                actions = act(obs)
                if start is None:
                    start = command.history[:, -1].clone()
                    if (error := (command.measured_state() - start).abs().max().item()) > 1e-3:
                        raise RuntimeError(f"the first plan did not use the state after the reset, difference {error}")
                if not torch.isfinite(actions).all():
                    raise RuntimeError(f"non-finite action at step {step}")
                obs, _, _, _ = env.step(actions)
                state = split(command.measured_state(), WORLD_LAYOUT)
                axes = quat_to_matrix(state["base_quat"])
                running = step <= limit
                # Far outside the range of every successful rollout (height >= 0.37, x up >= 0.54, |y up| <= 0.38).
                fallen = (state["base_pos"][:, 2] < 0.3) | (axes[:, 2, 0] < 0.3) | (axes[:, 2, 1].abs() > 0.6)
                fell_at[fallen & running & (fell_at == 0)] = step
                highest = torch.where(running, torch.maximum(highest, state["box_pos"][:, 2]), highest)
                goal = split(command.goal, WORLD_LAYOUT)
                now = torch.stack([(state["box_pos"] - goal["box_pos"]).norm(dim=-1),
                                   torch.rad2deg(quat_error_magnitude(state["box_quat"], goal["box_quat"]))], dim=-1)
                # First time the box stands at the goal after having been lifted, and whether it is lifted again later.
                at_goal = (now[:, 0] <= 0.10) & (now[:, 1] <= 30) & (state["box_pos"][:, 2] < 0.15) & (highest > 0.25)
                placed_at[at_goal & running & (placed_at == 0)] = step
                lifted_again[(state["box_pos"][:, 2] > 0.25) & running & (placed_at > 0)] = 1
                final = torch.where((step == limit)[:, None], torch.cat([now, state["box_pos"][:, 2:]], dim=-1), final)
                if step % 200 == 0:
                    print(f"step {step}/{limit.max().item()}: {(fell_at > 0).sum().item()}/{env.num_envs} fallen", flush=True)
        first, goal = split(start, WORLD_LAYOUT), split(command.goal, WORLD_LAYOUT)
        moved = (first["box_pos"] - goal["box_pos"]).norm(dim=-1)
        turn = torch.rad2deg(quat_error_magnitude(first["box_quat"], goal["box_quat"]))
        origin, rotation = planning_frame(first["base_pos"], first["base_quat"])
        seen = (rotation.transpose(-1, -2) @ (goal["box_pos"] - first["box_pos"])[..., None])[..., 0]
        direction = torch.rad2deg(torch.atan2(seen[:, 1], seen[:, 0]))
        box = (rotation.transpose(-1, -2) @ (first["box_pos"] - origin)[..., None])[..., 0]
        axis = (rotation.transpose(-1, -2) @ quat_to_matrix(first["box_quat"]))[..., 0]
        begin = torch.stack([box[:, :2].norm(dim=-1), torch.rad2deg(torch.atan2(box[:, 1], box[:, 0])),
                             torch.rad2deg(torch.atan2(axis[:, 1], axis[:, 0]))], dim=-1)
    finally:
        gym_env.close()

    data = torch.load(args.dataset, map_location="cpu", weights_only=True, mmap=True)
    status = {n: "held-out" if v else "training" for n, v in zip(data["clip_names"], data["clip_is_val"].tolist(), strict=True)}
    rows = []
    for env_id, clip in enumerate(command.clip_ids.tolist()):
        distance, angle, height, fall = *final[env_id].tolist(), fell_at[env_id].item()
        rows.append({
            "motion": names[clip], "split": status.get(names[clip], "unseen"), "goal_distance_m": moved[env_id].item(),
            **dict(zip(("start_distance_m", "start_direction_deg", "start_box_yaw_deg"), begin[env_id].tolist(), strict=True)),
            "goal_direction_deg": direction[env_id].item(), "goal_turn_deg": turn[env_id].item(),
            "limit_steps": limit[env_id].item(), "fell_at_step": fall or "", "box_max_height_m": highest[env_id].item(),
            "final_box_error_m": distance, "final_box_error_deg": angle, "final_box_height_m": height,
            "placed_at_step": placed_at[env_id].item() or "", "lifted_again": bool(lifted_again[env_id].item()),
            "survived": not fall, "success": not fall and distance <= 0.10 and angle <= 30,
            "success_15cm": not fall and distance <= 0.15 and angle <= 30,
        })
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def share(group, key):
        return f"{sum(r[key] for r in group) / len(group):6.1%}"

    print(f"RESULT planner={args.planner} execute={args.execute_frames} attempts={len(rows)}")
    for name in names:
        group = [r for r in rows if r["motion"] == name]
        if not group:
            continue
        error = sorted(r["final_box_error_m"] for r in group)[len(group) // 2]
        print(f"  {name:36s} {group[0]['split']:9s} goal {group[0]['goal_distance_m']:.2f} m  survived {share(group, 'survived')}"
              f"  success {share(group, 'success')}  median box error {100 * error:.0f} cm")
    for title in ("training", "held-out", "unseen"):
        # Clips whose box ends where it started can succeed without carrying anything.
        for label, near in (("", None), (" (box has to move > 30 cm)", 0.3)):
            group = [r for r in rows if r["split"] == title and (near is None or r["goal_distance_m"] > near)]
            if group:
                print(f"SUMMARY {title}{label}: n={len(group)} survived {share(group, 'survived')}  "
                      f"success 10cm {share(group, 'success')}  15cm {share(group, 'success_15cm')}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    options = parse_args()
    app = AppLauncher(options).app
    try:
        main(options, app)
    finally:
        app.close()
