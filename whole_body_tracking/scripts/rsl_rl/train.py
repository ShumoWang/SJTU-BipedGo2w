# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
motion_source = parser.add_mutually_exclusive_group()
motion_source.add_argument("--registry_name", type=str, help="W&B Registry motion artifact path.")
motion_source.add_argument("--motion_file", type=Path, help="Path to a local reference motion NPZ file.")
motion_source.add_argument("--motion_dir", type=Path, help="Directory of reference motion NPZ files for multi-motion tasks.")
parser.add_argument(
    "--base_policy_path",
    type=str,
    default=None,
    help="TorchScript flat-tracking policy to freeze and augment with residual actions.",
)
parser.add_argument("--motion_name", type=str, default=None, help="Name of the motion file to load from wandb registry.")
parser.add_argument("--disable_virtual_force", action="store_true", default=False, help="Disable virtual force during training.")
parser.add_argument(
    "--box_friction_curriculum",
    action="store_true",
    help="Train a fresh HOI residual with reset-only friction: 12k high, 5k ramp, 30k low by default.",
)
parser.add_argument(
    "--friction_high_iterations", type=int, default=None, help="Iterations at high box friction (default: 12000)."
)
parser.add_argument(
    "--friction_ramp_iterations", type=int, default=None, help="Iterations for the linear friction ramp (default: 5000)."
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.motion_dir is not None:
    args_cli.motion_dir = args_cli.motion_dir.expanduser().resolve()
    if not args_cli.motion_dir.is_dir():
        parser.error(f"--motion_dir must point to an existing directory: {args_cli.motion_dir}")
elif args_cli.motion_file is not None:
    args_cli.motion_file = args_cli.motion_file.expanduser().resolve()
    if args_cli.motion_file.suffix.lower() != ".npz" or not args_cli.motion_file.is_file():
        parser.error(f"--motion_file must point to an existing NPZ file: {args_cli.motion_file}")
elif args_cli.registry_name is None:
    parser.error("Provide --motion_file, --motion_dir, or --registry_name.")
elif args_cli.motion_name is None:
    parser.error("--registry_name requires --motion_name.")
if args_cli.friction_high_iterations is not None and args_cli.friction_high_iterations < 0:
    parser.error("--friction_high_iterations must be non-negative.")
if args_cli.friction_ramp_iterations is not None and args_cli.friction_ramp_iterations <= 0:
    parser.error("--friction_ramp_iterations must be positive.")
if not args_cli.box_friction_curriculum and (
    args_cli.friction_high_iterations is not None or args_cli.friction_ramp_iterations is not None
):
    parser.error("Friction phase lengths require --box_friction_curriculum.")

# always enable cameras to record video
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
import os
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import EventTermCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from whole_body_tracking.tasks.tracking.hoi_mdp.friction import BoxFrictionCurriculum
from whole_body_tracking.utils.my_on_policy_runner import ResidualMotionOnPolicyRunner

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

installed_version = metadata.version("rsl-rl-lib")


def _patch_wandb_settings_for_rsl_rl(wandb_module):
    """Ignore the removed W&B ``start_method`` setting still passed by RSL-RL 5.0.1."""
    settings_class = wandb_module.Settings
    settings_fields = getattr(settings_class, "model_fields", {})
    if "start_method" in settings_fields or getattr(wandb_module, "_rsl_rl_settings_compat_applied", False):
        return

    class CompatibleWandbSettings(settings_class):
        def __init__(self, *args, start_method=None, **kwargs):
            del start_method
            super().__init__(*args, **kwargs)

    wandb_module.Settings = CompatibleWandbSettings
    wandb_module._rsl_rl_settings_compat_applied = True


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    motion_cfg = env_cfg.commands.motion
    uses_motion_dir = hasattr(motion_cfg, "motion_dir")
    if uses_motion_dir and args_cli.motion_dir is None:
        raise ValueError(f"{args_cli.task} requires --motion_dir.")
    if not uses_motion_dir and args_cli.motion_dir is not None:
        raise ValueError(f"{args_cli.task} expects --motion_file or --registry_name instead of --motion_dir.")
    if uses_motion_dir and hasattr(motion_cfg, "object_name") and not args_cli.base_policy_path:
        raise ValueError(f"{args_cli.task} requires --base_policy_path for residual training.")

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    # Convert legacy policy/normalization fields to the format required by the
    # installed RSL-RL version before serializing the runner configuration.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    if args_cli.disable_virtual_force:
        env_cfg.events.virtual_object_force = None

    if args_cli.box_friction_curriculum:
        if not (hasattr(env_cfg.scene, "CarryCube") and hasattr(env_cfg.events, BoxFrictionCurriculum.event_name)):
            raise ValueError("--box_friction_curriculum requires the HOI environment with a CarryCube.")
        if not args_cli.base_policy_path or agent_cfg.resume:
            raise ValueError("--box_friction_curriculum requires a frozen --base_policy_path and a fresh residual run.")
        high_iterations = args_cli.friction_high_iterations
        if high_iterations is None:
            high_iterations = BoxFrictionCurriculum.high_iterations
        ramp_iterations = args_cli.friction_ramp_iterations
        if ramp_iterations is None:
            ramp_iterations = BoxFrictionCurriculum.ramp_iterations
        if args_cli.max_iterations is None:
            agent_cfg.max_iterations = high_iterations + ramp_iterations + BoxFrictionCurriculum.low_iterations
        env_cfg.events.box_friction_curriculum = EventTermCfg(
            func=BoxFrictionCurriculum,
            mode="reset",
            params={
                "asset_name": "CarryCube",
                "high_iterations": high_iterations,
                "ramp_iterations": ramp_iterations,
            },
        )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if agent_cfg.logger == "wandb" or args_cli.registry_name is not None:
        import wandb

        if agent_cfg.logger == "wandb":
            _patch_wandb_settings_for_rsl_rl(wandb)

    if args_cli.motion_dir is not None:
        motion_cfg.motion_dir = str(args_cli.motion_dir)
    elif args_cli.motion_file is not None:
        motion_cfg.motion_file = str(args_cli.motion_file)
    else:
        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"
        artifact = wandb.Api().artifact(registry_name)
        motion_cfg.motion_file = str(Path(artifact.download()).resolve() / f"{args_cli.motion_name}.npz")

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # Make the run directory available to environment managers.
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner_cls = ResidualMotionOnPolicyRunner if args_cli.base_policy_path else OnPolicyRunner
    runner_kwargs = {}
    if args_cli.base_policy_path:
        runner_kwargs["base_policy_path"] = args_cli.base_policy_path
    runner = runner_cls(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, **runner_kwargs)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # Convert pre-RSL-RL-5 checkpoints when required. This is a no-op for current checkpoints.
        resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
