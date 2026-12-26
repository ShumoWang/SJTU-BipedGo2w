"""This script replay a motion from a csv file and output it to a npz file

.. code-block:: bash

    # Usage
    python pkl_to_npz.py --input_file LAFAN/dance1_subject2.pkl --input_fps 30 --frame_range 122 722 \
    --output_file ./motions/dance1_subject2.npz --output_fps 50
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
from pathlib import Path
import numpy as np
import pickle

from isaaclab.app import AppLauncher

class NumpyCompatUnpickler(pickle.Unpickler):
    """Load NumPy 2.x pickles in an environment using NumPy 1.x."""

    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay motion from pkl file and output to npz file.")
inputs = parser.add_mutually_exclusive_group(required=True)
inputs.add_argument("--input_file", type=str, help="The input PedHOI episode.npz.")
inputs.add_argument("--batch_summary", type=Path, help="PedHOI summary.json listing exported episodes.")
parser.add_argument("--output_dir", type=Path, help="Output directory for batch conversion.")
parser.add_argument("--input_fps", type=int, default=30, help="The fps of the input motion.")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help=(
        "frame range: START END (both inclusive). The frame index starts from 1. If not provided, all frames will be"
        " loaded."
    ),
)
parser.add_argument(
    "--output_file",
    type=str,
    default="./motions/motion.npz",
)
parser.add_argument(
    "--output_name",
    type=str,
    default=None,
    help="W&B artifact name",
)
parser.add_argument("--output_fps", type=int, default=50, help="The fps of the output motion.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
if args_cli.batch_summary and (not args_cli.output_dir or args_cli.output_name or args_cli.frame_range):
    parser.error("--batch_summary requires --output_dir and cannot use --output_name or --frame_range.")

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension

# The MJCF importer is not loaded automatically by the headless app profile.
# It must be enabled before IsaacLab constructs the Go2W MjcfConverter.
enable_extension("isaacsim.asset.importer.mjcf")

"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp

##
# Pre-defined configs
##
from whole_body_tracking.robots.go2w import UNITREE_GO2W_CFG


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = UNITREE_GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        input_fps: int,
        output_fps: int,
        device: torch.device,
        frame_range: tuple[int, int] | None,
    ):
        self.motion_file = motion_file
        self.input_fps = input_fps
        self.output_fps = output_fps
        self.input_dt = 1.0 / self.input_fps
        self.output_dt = 1.0 / self.output_fps
        self.current_idx = 0
        self.device = device
        self.frame_range = frame_range
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self):
        """Loads the motion from the pkl file."""
        motion = np.load(self.motion_file, allow_pickle=False)

        self.motion_base_poss_input = torch.from_numpy(motion["root_pos"]).float().to(self.device)
        self.motion_base_rots_input = torch.from_numpy(motion["robot_root_quat_wxyz"]).float().to(self.device)
        self.motion_dof_poss_input = torch.from_numpy(motion["dof_pos"]).float().to(self.device)
        self.object_poss_input = torch.from_numpy(
            motion["object_pos"]
        ).float().to(self.device)

        self.object_rots_input = torch.from_numpy(
            motion["object_quat_wxyz"]
        ).float().to(self.device)

        self.object_lin_vels_input = torch.from_numpy(
            motion["object_lin_vel"]
        ).float().to(self.device)

        self.object_ang_vels_input = torch.from_numpy(
            motion["object_ang_vel_world"]
        ).float().to(self.device)

        self.contact_targets_input = torch.from_numpy(
            motion["contact_targets"]
        ).float().to(self.device)

        self.grip_blend_input = torch.from_numpy(
            motion["grip_blend"]
        ).float().to(self.device)

        self.jaw_gap_input = torch.from_numpy(
            motion["jaw_gap"]
        ).float().to(self.device)

        self.input_frames = self.motion_base_poss_input.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt

        print(f"Motion loaded ({self.motion_file}), duration: {self.duration} sec, frames: {self.input_frames}")

    def _interpolate_motion(self):
        """Interpolates the motion to the output fps."""
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        index_0, index_1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(
            self.motion_base_poss_input[index_0],
            self.motion_base_poss_input[index_1],
            blend.unsqueeze(1),
        )
        self.motion_base_rots = self._slerp(
            self.motion_base_rots_input[index_0],
            self.motion_base_rots_input[index_1],
            blend,
        )
        self.motion_dof_poss = self._lerp(
            self.motion_dof_poss_input[index_0],
            self.motion_dof_poss_input[index_1],
            blend.unsqueeze(1),
        )

        self.object_poss = self._lerp(
            self.object_poss_input[index_0],
            self.object_poss_input[index_1],
            blend.unsqueeze(1),
        )

        self.object_rots = self._slerp(
            self.object_rots_input[index_0],
            self.object_rots_input[index_1],
            blend,
        )

        self.object_lin_vels = self._lerp(
            self.object_lin_vels_input[index_0],
            self.object_lin_vels_input[index_1],
            blend.unsqueeze(1),
        )

        self.object_ang_vels = self._lerp(
            self.object_ang_vels_input[index_0],
            self.object_ang_vels_input[index_1],
            blend.unsqueeze(1),
        )
        self.contact_targets = self._lerp(
            self.contact_targets_input[index_0],
            self.contact_targets_input[index_1],
            blend[:, None, None],
        )
        self.grip_blend = self._lerp(
            self.grip_blend_input[index_0],
            self.grip_blend_input[index_1],
            blend,
        )
        self.jaw_gap = self._lerp(
            self.jaw_gap_input[index_0],
            self.jaw_gap_input[index_1],
            blend,
        )

        print(
            f"Motion interpolated, input frames: {self.input_frames}, input fps: {self.input_fps}, output frames:"
            f" {self.output_frames}, output fps: {self.output_fps}"
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between two tensors."""
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between two quaternions."""
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], blend[i])
        return slerped_quats

    def _compute_frame_blend(self, times: torch.Tensor) -> torch.Tensor:
        """Computes the frame blend for the motion."""
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend

    def _compute_velocities(self):
        """Computes the velocities of the motion."""
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        """Computes the derivative of a sequence of SO3 rotations.

        Args:
            rotations: shape (B, 4).
            dt: time step.
        Returns:
            shape (B, 3).
        """
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega

    def get_next_state(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gets the next state of the motion."""
        state = (
            self.motion_base_poss[self.current_idx : self.current_idx + 1],
            self.motion_base_rots[self.current_idx : self.current_idx + 1],
            self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
            self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
            self.motion_dof_poss[self.current_idx : self.current_idx + 1],
            self.motion_dof_vels[self.current_idx : self.current_idx + 1],
            self.object_poss[self.current_idx : self.current_idx + 1],
            self.object_rots[self.current_idx : self.current_idx + 1],
            self.object_lin_vels[self.current_idx : self.current_idx + 1],
            self.object_ang_vels[self.current_idx : self.current_idx + 1],
            self.contact_targets[self.current_idx : self.current_idx + 1],
            self.grip_blend[self.current_idx : self.current_idx + 1],
            self.jaw_gap[self.current_idx : self.current_idx + 1],
        )
        self.current_idx += 1
        reset_flag = False
        if self.current_idx >= self.output_frames:
            self.current_idx = 0
            reset_flag = True
        return state, reset_flag


def run_simulator(sim, scene, joint_names, input_file, input_fps, output_file, artifact_name=None):
    """Runs the simulation loop."""
    # Load motion
    motion = MotionLoader(
        motion_file=str(input_file),
        input_fps=input_fps,
        output_fps=args_cli.output_fps,
        device=sim.device,
        frame_range=args_cli.frame_range,
    )

    # Extract scene entities
    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(joint_names, preserve_order=True)[0]

    # ------- data logger -------------------------------------------------------
    log = {
        "fps": [args_cli.output_fps],
        "joint_pos": [],
        "joint_vel": [],
        "body_pos_w": [],
        "body_quat_w": [],
        "body_lin_vel_w": [],
        "body_ang_vel_w": [],
        "object_pos_w": [],
        "object_quat_w": [],
        "object_lin_vel_w": [],
        "object_ang_vel_w": [],
        "contact_targets": [],
        "grip_blend": [],
        "jaw_gap": [],
    }
    file_saved = False
    # --------------------------------------------------------------------------

    # Simulation loop
    while simulation_app.is_running():
        (
            (
                motion_base_pos,
                motion_base_rot,
                motion_base_lin_vel,
                motion_base_ang_vel,
                motion_dof_pos,
                motion_dof_vel,
                object_poss,
                object_quat,
                object_lin_vels,
                object_ang_vels,
                contact_targets,
                grip_blend,
                jaw_gap,
            ),
            reset_flag,
        ) = motion.get_next_state()

        # set root state
        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion_base_pos
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion_base_rot
        root_states[:, 7:10] = motion_base_lin_vel
        root_states[:, 10:] = motion_base_ang_vel
        robot.write_root_state_to_sim(root_states)

        # set joint state
        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion_dof_pos
        joint_vel[:, robot_joint_indexes] = motion_dof_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        sim.render()  # We don't want physic (sim.step())
        scene.update(sim.get_physics_dt())

        pos_lookat = root_states[0, :3].cpu().numpy()
        sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)

        if not file_saved:
            log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
            log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
            log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
            log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
            log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
            log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())
            log["object_pos_w"].append(object_poss[0].cpu().numpy().copy())
            log["object_quat_w"].append(object_quat[0].cpu().numpy().copy())
            log["object_lin_vel_w"].append(object_lin_vels[0].cpu().numpy().copy())
            log["object_ang_vel_w"].append(object_ang_vels[0].cpu().numpy().copy())
            log["contact_targets"].append(contact_targets[0].cpu().numpy().copy())
            log["grip_blend"].append(grip_blend[0].cpu().numpy().copy())
            log["jaw_gap"].append(jaw_gap[0].cpu().numpy().copy())

        if reset_flag and not file_saved:
            file_saved = True
            for k in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
                ):
                log[k] = np.stack(log[k], axis=0)
            for k in (
                "object_pos_w",
                "object_quat_w",
                "object_lin_vel_w",
                "object_ang_vel_w",
                "contact_targets",
                "grip_blend",
                "jaw_gap",
            ):
                log[k] = np.stack(log[k], axis=0)

            output_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(output_file, **log)
            print(f"[INFO]: Converted {input_file} -> {output_file}", flush=True)

            if artifact_name:
                import wandb

                with wandb.init(project="pedhoi_to_npz", name=artifact_name) as run:
                    artifact = run.log_artifact(str(output_file), name=artifact_name, type="motions")
                    run.link_artifact(artifact=artifact, target_path=f"wandb-registry-motions/{artifact_name}")
            return
    raise RuntimeError(f"Simulation stopped before converting {input_file}.")


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)
    # Design scene
    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    joint_names = [
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "FL_wheel_joint",
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "FR_wheel_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
            "RL_wheel_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
            "RR_wheel_joint",
    ]
    if args_cli.batch_summary:
        rows = json.loads(args_cli.batch_summary.read_text())["sequences"]
        for row in rows:
            if not row.get("episode"):
                continue
            source = Path(row["episode"])
            with np.load(source, allow_pickle=False) as episode:
                fps = float(episode["fps"].item())
            output = args_cli.output_dir / row["status"] / f"{row['sequence_id']}.npz"
            run_simulator(sim, scene, joint_names, source, fps, output)
    else:
        output = Path(args_cli.output_file)
        if args_cli.output_name and output == Path("./motions/motion.npz"):
            output = output.with_name(f"{args_cli.output_name}.npz")
        run_simulator(sim, scene, joint_names, args_cli.input_file, args_cli.input_fps, output, args_cli.output_name)
    


if __name__ == "__main__":
    # run the main function
    try:
        main()
    finally:
        simulation_app.close()
