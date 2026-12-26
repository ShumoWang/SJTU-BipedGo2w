"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import csv
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
motion_source = parser.add_mutually_exclusive_group()
motion_source.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")
motion_source.add_argument("--motion_dir", type=str, help="Directory of NPZ clips to sample at episode reset.")
motion_source.add_argument("--registry_name", type=str, default=None, help="W&B Registry motion artifact path.")
parser.add_argument(
    "--base_policy_path",
    type=str,
    default=None,
    help="Frozen TorchScript base policy to combine with a residual HOI policy.",
)
parser.add_argument("--policy_trace", type=str, default=None, help="Write env-0 observations and actions to CSV.")
parser.add_argument("--policy_trace_steps", type=int, default=500, help="Maximum number of policy trace rows.")
parser.add_argument(
    "--grasp_diagnostics",
    action="store_true",
    default=False,
    help="Record env-0 front-wheel/CarryCube contact forces, directions, friction, and penetration to CSV.",
)
parser.add_argument(
    "--grasp_diagnostics_file",
    type=str,
    default=None,
    help="CSV output path for --grasp_diagnostics. Defaults to <checkpoint_dir>/grasp_diagnostics.csv.",
)
parser.add_argument(
    "--grasp_diagnostics_print_interval",
    type=int,
    default=25,
    help="Print grasp diagnostics every N policy steps (default: 25).",
)
parser.add_argument(
    "--grasp_diagnostics_steps",
    type=int,
    default=0,
    help="Stop after N diagnostic steps; 0 records until playback is closed.",
)
parser.add_argument(
    "--box_pose_noise",
    action="store_true",
    default=False,
    help="Keep the training-time random xy/yaw offset of a resting box at reset (off by default).",
)
parser.add_argument(
    "--sim2sim_eval",
    action="store_true",
    default=False,
    help="Disable observation noise, random pushes, startup randomization, and virtual object force.",
)
parser.add_argument(
    "--stochastic",
    action="store_true",
    default=False,
    help="Sample the residual action from the policy distribution, as eval_hoi.py does (default: mean action).",
)
parser.add_argument(
    "--eval_settings",
    action="store_true",
    default=False,
    help="Match eval_hoi.py: turn off base/link mass, actuator gain and box mass randomization.",
)
parser.add_argument("--seed", type=int, default=None, help="Random seed (default: the training seed).")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video"

if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.asset.importer.mjcf")

"""Rest everything follows."""

import importlib.metadata as metadata
import json
import os
import pathlib
import re

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.sensors import ContactSensorCfg
from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import (
    attach_onnx_metadata,
    export_combined_residual_policy_as_jit,
    export_motion_policy_as_onnx,
)

installed_version = metadata.version("rsl-rl-lib")


class GraspContactDiagnostics:
    """Record detailed front-wheel contacts with the carried cube for env 0."""

    _SIDES = ("left", "right")

    def __init__(self, env, output_path: str | pathlib.Path, print_interval: int = 25):
        self.env = env
        self.sensors = {
            "left": env.scene.sensors["left_grip_contact"],
            "right": env.scene.sensors["right_grip_contact"],
        }
        self.motion_command = env.command_manager.get_term("motion")
        self.output_path = pathlib.Path(output_path).expanduser().resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.output_path.open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self._fieldnames())
        self.writer.writeheader()
        self.print_interval = max(int(print_interval), 1)
        self.step = 0
        self.bilateral_steps = 0
        self.contact_steps = {side: 0 for side in self._SIDES}
        self.max_penetration = {side: 0.0 for side in self._SIDES}
        self.max_normal_force = {side: 0.0 for side in self._SIDES}
        self.max_tangential_force = {side: 0.0 for side in self._SIDES}

    @classmethod
    def _fieldnames(cls) -> list[str]:
        fields = [
            "step",
            "time_s",
            "reference_frame",
            "reference_time_s",
            "bilateral_contact",
            "normal_direction_dot",
        ]
        for side in cls._SIDES:
            fields.extend(
                [
                    f"{side}_contact_count",
                    f"{side}_penetration_max_m",
                    f"{side}_separation_min_m",
                    f"{side}_normal_force_N",
                    f"{side}_normal_dir_x_w",
                    f"{side}_normal_dir_y_w",
                    f"{side}_normal_dir_z_w",
                    f"{side}_normal_force_x_w_N",
                    f"{side}_normal_force_y_w_N",
                    f"{side}_normal_force_z_w_N",
                    f"{side}_tangential_force_N",
                    f"{side}_tangential_force_x_w_N",
                    f"{side}_tangential_force_y_w_N",
                    f"{side}_tangential_force_z_w_N",
                ]
            )
        return fields

    def _read_side(self, side: str) -> dict[str, float | int | list[float]]:
        sensor = self.sensors[side]
        data = sensor.data

        # The filtered normal-force and friction-force tensors are already
        # aggregated over all contact patches for this wheel/cube pair.
        normal_force_w = data.force_matrix_w[0, 0, 0]
        tangential_force_w = data.friction_forces_w[0, 0, 0]
        normal_force = float(torch.linalg.vector_norm(normal_force_w).item())
        tangential_force = float(torch.linalg.vector_norm(tangential_force_w).item())
        if normal_force > 1.0e-8:
            normal_direction_w = normal_force_w / normal_force
        else:
            normal_direction_w = torch.zeros_like(normal_force_w)

        # Detailed PhysX contact data exposes signed separation per contact.
        # Negative separation means geometric penetration.
        _, _, _, separations, counts, starts = sensor.contact_physx_view.get_contact_data(
            dt=self.env.physics_dt
        )
        count = int(counts[0, 0].item())
        start = int(starts[0, 0].item())
        if count > 0:
            pair_separations = separations[start : start + count].reshape(-1)
            separation_min = float(pair_separations.min().item())
            penetration_max = max(-separation_min, 0.0)
        else:
            separation_min = float("nan")
            penetration_max = 0.0

        return {
            "contact_count": count,
            "penetration_max_m": penetration_max,
            "separation_min_m": separation_min,
            "normal_force_N": normal_force,
            "normal_direction_w": normal_direction_w.detach().cpu().tolist(),
            "normal_force_w_N": normal_force_w.detach().cpu().tolist(),
            "tangential_force_N": tangential_force,
            "tangential_force_w_N": tangential_force_w.detach().cpu().tolist(),
        }

    def record(self):
        values = {side: self._read_side(side) for side in self._SIDES}
        bilateral = all(values[side]["contact_count"] > 0 for side in self._SIDES)
        reference_frame = int(self.motion_command.time_steps[0].item())
        reference_fps = float(self.motion_command.motion.fps)
        direction_dot = sum(
            left * right
            for left, right in zip(
                values["left"]["normal_direction_w"], values["right"]["normal_direction_w"]
            )
        )
        row = {
            "step": self.step,
            "time_s": self.step * self.env.step_dt,
            "reference_frame": reference_frame,
            "reference_time_s": reference_frame / reference_fps,
            "bilateral_contact": int(bilateral),
            "normal_direction_dot": direction_dot,
        }
        for side in self._SIDES:
            value = values[side]
            row.update(
                {
                    f"{side}_contact_count": value["contact_count"],
                    f"{side}_penetration_max_m": value["penetration_max_m"],
                    f"{side}_separation_min_m": value["separation_min_m"],
                    f"{side}_normal_force_N": value["normal_force_N"],
                    f"{side}_normal_dir_x_w": value["normal_direction_w"][0],
                    f"{side}_normal_dir_y_w": value["normal_direction_w"][1],
                    f"{side}_normal_dir_z_w": value["normal_direction_w"][2],
                    f"{side}_normal_force_x_w_N": value["normal_force_w_N"][0],
                    f"{side}_normal_force_y_w_N": value["normal_force_w_N"][1],
                    f"{side}_normal_force_z_w_N": value["normal_force_w_N"][2],
                    f"{side}_tangential_force_N": value["tangential_force_N"],
                    f"{side}_tangential_force_x_w_N": value["tangential_force_w_N"][0],
                    f"{side}_tangential_force_y_w_N": value["tangential_force_w_N"][1],
                    f"{side}_tangential_force_z_w_N": value["tangential_force_w_N"][2],
                }
            )
            if value["contact_count"] > 0:
                self.contact_steps[side] += 1
            self.max_penetration[side] = max(self.max_penetration[side], value["penetration_max_m"])
            self.max_normal_force[side] = max(self.max_normal_force[side], value["normal_force_N"])
            self.max_tangential_force[side] = max(
                self.max_tangential_force[side], value["tangential_force_N"]
            )
        self.bilateral_steps += int(bilateral)
        self.writer.writerow(row)

        if self.step % self.print_interval == 0:
            left, right = values["left"], values["right"]
            print(
                "[GRASP] "
                f"t={row['time_s']:.2f}s bilateral={bilateral} | "
                f"L: pen={left['penetration_max_m'] * 1000:.2f}mm "
                f"Fn={left['normal_force_N']:.2f}N Ft={left['tangential_force_N']:.2f}N "
                f"dir={tuple(round(x, 3) for x in left['normal_direction_w'])} | "
                f"R: pen={right['penetration_max_m'] * 1000:.2f}mm "
                f"Fn={right['normal_force_N']:.2f}N Ft={right['tangential_force_N']:.2f}N "
                f"dir={tuple(round(x, 3) for x in right['normal_direction_w'])}"
            )
            self.file.flush()
        self.step += 1

    def close(self):
        if self.file.closed:
            return
        self.file.flush()
        self.file.close()
        denominator = max(self.step, 1)
        summary = {
            "steps": self.step,
            "duration_s": self.step * self.env.step_dt,
            "bilateral_contact_fraction": self.bilateral_steps / denominator,
            "left_contact_fraction": self.contact_steps["left"] / denominator,
            "right_contact_fraction": self.contact_steps["right"] / denominator,
            "left_penetration_max_m": self.max_penetration["left"],
            "right_penetration_max_m": self.max_penetration["right"],
            "left_normal_force_max_N": self.max_normal_force["left"],
            "right_normal_force_max_N": self.max_normal_force["right"],
            "left_tangential_force_max_N": self.max_tangential_force["left"],
            "right_tangential_force_max_N": self.max_tangential_force["right"],
        }
        summary_path = self.output_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"[INFO]: Grasp diagnostics CSV: {self.output_path}")
        print(f"[INFO]: Grasp diagnostics summary: {summary_path}")
        print(json.dumps(summary, indent=2))


def _find_motion_npz(download_dir: str) -> pathlib.Path:
    """Resolve a motion NPZ from an artifact without assuming its uploaded filename."""
    root = pathlib.Path(download_dir)
    preferred_path = root / "motion.npz"
    if preferred_path.is_file():
        return preferred_path

    candidates = list(root.rglob("*.npz"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No NPZ motion file was found in artifact directory: {root}")
    raise RuntimeError(f"Multiple NPZ files were found in artifact directory {root}: {candidates}")



def _get_base_policy_observations(base_policy, observations, num_actions: int) -> torch.Tensor:
    """Extract the flat-policy prefix from the full HOI observation."""
    policy_obs = observations["policy"]
    base_observation_dim = next(
        parameter.shape[1] for name, parameter in base_policy.named_parameters() if name.endswith("mlp.0.weight")
    )
    hoi_extra_observation_dim = 207
    expected_observation_dim = base_observation_dim + hoi_extra_observation_dim
    if policy_obs.shape[-1] != expected_observation_dim:
        raise ValueError(
            "Residual HOI policy observation size does not match the configured base + HOI features: "
            f"expected {expected_observation_dim}, got {policy_obs.shape[-1]}."
        )
    return policy_obs[:, :base_observation_dim]


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    if args_cli.grasp_diagnostics:
        if not hasattr(env_cfg.scene, "CarryCube"):
            raise ValueError("--grasp_diagnostics requires an HOI task with scene.CarryCube.")
        if args_cli.grasp_diagnostics_print_interval < 1:
            raise ValueError("--grasp_diagnostics_print_interval must be at least 1.")
        if args_cli.grasp_diagnostics_steps < 0:
            raise ValueError("--grasp_diagnostics_steps cannot be negative.")
        # Detailed PhysX contact buffers are recorded for env 0 only. Keeping a
        # single environment makes sensor/filter indexing explicit and avoids
        # allocating contact-patch buffers for thousands of playback envs.
        env_cfg.scene.num_envs = 1
        env_cfg.scene.left_grip_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link/FL_wheel_link",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/CarryCube"],
            track_friction_forces=True,
            max_contact_data_count_per_prim=16,
        )
        env_cfg.scene.right_grip_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link/FR_wheel_link",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/CarryCube"],
            track_friction_forces=True,
            max_contact_data_count_per_prim=16,
        )
        print("[INFO]: Enabled env-0 detailed front-wheel/CarryCube grasp diagnostics.")

    if args_cli.sim2sim_eval:
        env_cfg.scene.num_envs = 1
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.commands.motion.pose_range = {key: (0.0, 0.0) for key in env_cfg.commands.motion.pose_range}
        env_cfg.commands.motion.velocity_range = {key: (0.0, 0.0) for key in env_cfg.commands.motion.velocity_range}
        env_cfg.commands.motion.joint_position_range = (0.0, 0.0)
        if hasattr(env_cfg, "events"):
            env_cfg.events.physics_material = None
            env_cfg.events.add_joint_default_pos = None
            env_cfg.events.base_com = None
            for term in ("base_mass", "link_masses", "actuator_gains", "box_mass"):
                if hasattr(env_cfg.events, term):
                    setattr(env_cfg.events, term, None)
        print("[INFO]: Enabled deterministic sim2sim evaluation settings.")

    if args_cli.eval_settings and hasattr(env_cfg, "events"):
        for term in ("base_mass", "link_masses", "actuator_gains", "box_mass"):
            if hasattr(env_cfg.events, term):
                setattr(env_cfg.events, term, None)
        print("[INFO]: Disabled mass, actuator gain and box mass randomization (eval_hoi.py settings).")

    if hasattr(env_cfg, "events"):
        if hasattr(env_cfg.events, "push_robot"):
            env_cfg.events.push_robot = None
        env_cfg.events.virtual_object_force = None
        print("[INFO]: Disabled virtual object force for playback.")

    # Convert legacy policy/normalization fields to the installed RSL-RL format.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # Keep the simulation and policy on the requested devices and use the training seed by default.
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    wandb_run = None
    run_path = None
    if args_cli.wandb_path:
        import wandb

        wandb_path_parts = args_cli.wandb_path.rstrip("/").split("/")
        requested_checkpoint = None
        if re.fullmatch(r"model_\d+\.pt", wandb_path_parts[-1]):
            requested_checkpoint = wandb_path_parts[-1]
            run_path = "/".join(wandb_path_parts[:-1])
        else:
            run_path = "/".join(wandb_path_parts)

        api = wandb.Api()
        wandb_run = api.run(run_path)

        checkpoint_files = [
            file.name for file in wandb_run.files() if re.fullmatch(r"model_\d+\.pt", os.path.basename(file.name))
        ]
        if requested_checkpoint is not None:
            checkpoint_name = requested_checkpoint
        else:
            if not checkpoint_files:
                raise RuntimeError(f"No model_<iteration>.pt checkpoint was found in W&B run '{run_path}'.")
            checkpoint_name = max(
                checkpoint_files, key=lambda name: int(os.path.basename(name).split("_")[1].split(".")[0])
            )

        checkpoint_file = wandb_run.file(checkpoint_name)
        if checkpoint_file is None:
            raise FileNotFoundError(f"Checkpoint '{checkpoint_name}' was not found in W&B run '{run_path}'.")
        download_dir = os.path.join(log_root_path, "temp", wandb_run.id)
        downloaded_file = checkpoint_file.download(download_dir, replace=True)
        resume_path = downloaded_file.name
        downloaded_file.close()

        print(f"[INFO]: Downloaded model checkpoint from: {run_path}/{checkpoint_name}")

    else:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # Resolve the reference motion. Explicit CLI inputs take priority over W&B run lineage.
    motion_cfg = env_cfg.commands.motion
    if args_cli.motion_dir is not None:
        if not hasattr(motion_cfg, "motion_dir"):
            raise ValueError("--motion_dir requires a multi-motion task, such as Tracking-Flat-Go2w-General-v0.")
        motion_dir = pathlib.Path(args_cli.motion_dir).expanduser().resolve()
        if not motion_dir.is_dir():
            raise FileNotFoundError(f"Motion directory does not exist: {motion_dir}")
        motion_cfg.motion_dir = str(motion_dir)
        motion_cfg.playback_mode = True
        print(f"[INFO]: Sampling reference clips from: {motion_dir}")
    elif hasattr(motion_cfg, "motion_dir"):
        raise ValueError("The multi-motion task requires --motion_dir. Use the flat task for single-clip playback.")
    elif args_cli.motion_file is not None:
        motion_path = pathlib.Path(args_cli.motion_file).expanduser().resolve()
        if not motion_path.is_file():
            raise FileNotFoundError(f"Motion file does not exist: {motion_path}")
        env_cfg.commands.motion.motion_file = str(motion_path)
        print(f"[INFO]: Using motion file from CLI: {motion_path}")
    elif args_cli.registry_name is not None:
        import wandb

        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"
        motion_artifact = wandb.Api().artifact(registry_name)
        motion_path = _find_motion_npz(motion_artifact.download())
        env_cfg.commands.motion.motion_file = str(motion_path)
        print(f"[INFO]: Using motion artifact from Registry: {registry_name}")
    elif wandb_run is not None:
        motion_artifact = next((artifact for artifact in wandb_run.used_artifacts() if artifact.type == "motions"), None)
        if motion_artifact is None:
            raise RuntimeError(
                "The W&B run has no linked motion artifact. Pass --registry_name <artifact> or --motion_file <file>."
            )
        motion_path = _find_motion_npz(motion_artifact.download())
        env_cfg.commands.motion.motion_file = str(motion_path)
    elif not isinstance(env_cfg.commands.motion.motion_file, str):
        raise RuntimeError("A reference motion is required. Pass --registry_name <artifact> or --motion_file <file>.")

    # Training samples random reference frames for coverage. Playback must begin
    # at the first frame so the robot and interaction object replay the sequence.
    env_cfg.commands.motion.fixed_start_step = 0
    if not args_cli.box_pose_noise and hasattr(env_cfg.commands.motion, "object_pose_range"):
        env_cfg.commands.motion.object_pose_range = {}

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    base_env = env.unwrapped

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # load previously trained model
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    if args_cli.stochastic:
        if getattr(policy, "distribution", None) is None:
            raise ValueError("--stochastic needs a policy with an action distribution.")
        print(f"[INFO]: Sampling residual actions (seed {env_cfg.seed}).")
    base_policy = None
    if args_cli.base_policy_path is not None:
        # Keep the TorchScript normalizer and its input on CPU. In Kit, scripted
        # module buffers do not reliably migrate with ``.to(cuda)``.
        base_policy = torch.jit.load(args_cli.base_policy_path, map_location="cpu").eval()
        print(f"[INFO]: Loading frozen base policy from: {args_cli.base_policy_path}")

    # Export the deterministic policy and its reference motion for deployment.
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    if base_policy is None:
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
    else:
        runner.export_policy_to_jit(path=export_model_dir, filename="residual_policy.pt")
        export_combined_residual_policy_as_jit(
            base_policy,
            runner.alg.get_policy(),
            path=export_model_dir,
            num_actions=env.num_actions,
        )
    if args_cli.motion_dir is None:
        export_motion_policy_as_onnx(
            env.unwrapped,
            runner.alg.get_policy(),
            path=export_model_dir,
            filename="residual_policy.onnx" if base_policy is not None else "policy.onnx",
        )
        attach_onnx_metadata(
            env.unwrapped,
            run_path if run_path is not None else "none",
            export_model_dir,
            filename="residual_policy.onnx" if base_policy is not None else "policy.onnx",
        )
    traced_jit_policy = None
    if args_cli.policy_trace is not None:
        traced_jit_policy = torch.jit.load(os.path.join(export_model_dir, "policy.pt"), map_location="cpu").eval()

    # reset environment
    obs = env.get_observations()
    timestep = 0
    trace_file = None
    trace_writer = None
    trace_frame = 0
    grasp_diagnostics = None
    if args_cli.policy_trace is not None:
        trace_path = pathlib.Path(args_cli.policy_trace).expanduser().resolve()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = trace_path.open("w", newline="")
        print(f"[INFO]: Writing IsaacLab policy trace to: {trace_path}")
    if args_cli.grasp_diagnostics:
        diagnostics_path = (
            pathlib.Path(args_cli.grasp_diagnostics_file)
            if args_cli.grasp_diagnostics_file is not None
            else pathlib.Path(log_dir) / "grasp_diagnostics.csv"
        )
        grasp_diagnostics = GraspContactDiagnostics(
            base_env,
            diagnostics_path,
            print_interval=args_cli.grasp_diagnostics_print_interval,
        )
        print(f"[INFO]: Writing grasp diagnostics to: {grasp_diagnostics.output_path}")
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs, stochastic_output=True) if args_cli.stochastic else policy(obs)
            if base_policy is not None:
                base_obs = _get_base_policy_observations(base_policy, obs, env.num_actions).cpu()
                actions += base_policy(base_obs).to(actions.device)
            if trace_file is not None and trace_frame < args_cli.policy_trace_steps:
                policy_obs = obs["policy"][0].detach().cpu().tolist()
                policy_action = actions[0].detach().cpu().tolist()
                jit_action = traced_jit_policy(obs["policy"][0:1].detach().cpu())[0].tolist()
                if trace_writer is None:
                    header = ["frame", "time"]
                    header += [f"obs_{index}" for index in range(len(policy_obs))]
                    header += [f"action_{index}" for index in range(len(policy_action))]
                    header += [f"jit_action_{index}" for index in range(len(jit_action))]
                    trace_writer = csv.writer(trace_file)
                    trace_writer.writerow(header)
                trace_writer.writerow(
                    [trace_frame, trace_frame * env.unwrapped.step_dt, *policy_obs, *policy_action, *jit_action]
                )
                trace_file.flush()
                trace_frame += 1
            # env stepping
            obs, _, dones, _ = env.step(actions)
            policy.reset(dones)
            if grasp_diagnostics is not None:
                grasp_diagnostics.record()
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        if (
            grasp_diagnostics is not None
            and args_cli.grasp_diagnostics_steps > 0
            and grasp_diagnostics.step >= args_cli.grasp_diagnostics_steps
        ):
            break

    # close the simulator
    env.close()
    if trace_file is not None:
        trace_file.close()
    if grasp_diagnostics is not None:
        grasp_diagnostics.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
