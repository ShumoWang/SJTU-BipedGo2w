from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.tracking.hoi_mdp as mdp

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    # robots
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )

    CarryCube: RigidObjectCfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CarryCube",
            spawn=sim_utils.CuboidCfg(
                size=(0.24, 0.32, 0.26),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=2.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.6,
                    dynamic_friction=0.4,
                    restitution=0.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
            ),
        )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        object_name="CarryCube",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        # Misplace a resting box at reset (chained carries put the box down a few cm off the next reference).
        object_pose_range={"x": (-0.06, 0.06), "y": (-0.06, 0.06), "yaw": (-0.17, 0.17)},
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)
    wheel_vel = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=[".*_wheel_joint"], use_default_offset=False, scale=10)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)
        cube_pos_b = ObsTerm(func=mdp.cube_root_pos_b, noise=Unoise(n_min=-0.03, n_max=0.03))
        cube_quat_b = ObsTerm(func=mdp.cube_root_quat_b, noise=Unoise(n_min=-0.03, n_max=0.03))
        future_motion_anchor_pos_b = ObsTerm(
            func=mdp.future_motion_anchor_pos_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]})
        future_motion_anchor_ori_b = ObsTerm(
            func=mdp.future_motion_anchor_ori_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_object_pos_b = ObsTerm(
            func=mdp.future_object_pos_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_object_ori_b = ObsTerm(
            func=mdp.future_object_ori_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_joint_pos_rel = ObsTerm(
            func=mdp.future_joint_pos_rel, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_joint_vel_rel = ObsTerm(
            func=mdp.future_joint_vel_rel, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )


        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        cube_pos_b = ObsTerm(func=mdp.cube_root_pos_b)
        cube_quat_b = ObsTerm(func=mdp.cube_root_quat_b)
        future_motion_anchor_pos_b = ObsTerm(
            func=mdp.future_motion_anchor_pos_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]})
        future_motion_anchor_ori_b = ObsTerm(
            func=mdp.future_motion_anchor_ori_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_object_pos_b = ObsTerm(
            func=mdp.future_object_pos_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_object_ori_b = ObsTerm(
            func=mdp.future_object_ori_b, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_joint_pos_rel = ObsTerm(
            func=mdp.future_joint_pos_rel, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )
        future_joint_vel_rel = ObsTerm(
            func=mdp.future_joint_vel_rel, params={"command_name": "motion", "times": [0.1, 0.2, 0.4, 0.6]}
        )

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    box_friction_curriculum: EventTerm | None = None

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_(hip|thigh|calf)_joint"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},
        },
    )

    # ---- robot_lab-style dynamics randomization ----
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-0.5, 1.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    link_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!base_link$).*"),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.25),
            "damping_distribution_params": (0.8, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    box_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("CarryCube"),
            "mass_distribution_params": (1.5, 2.5),  # nominal 2.0 kg
            "operation": "abs",
            "recompute_inertia": True,
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )

    virtual_object_force = EventTerm(
        func=mdp.virtual_object_force,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=True,
        params={"asset_name": "CarryCube", "command_name": "motion"},
    )




@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_anchor_height = RewTerm(
        func=mdp.motion_anchor_height_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.1},
    )
    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)
    # Penalize only torque saturation: the part of the PD torque demand that is clipped at the effort limit.
    torque_saturation = RewTerm(
        func=mdp.torque_saturation,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    # Penalize sustained torque near the limit on the legs (e.g. front hips clamped at 23.5 Nm while
    # carrying): zero below 60% of the limit, 1 per joint held at the limit.
    torque_near_limit = RewTerm(
        func=mdp.torque_near_limit,
        weight=-0.25,
        params={"ratio": 0.6, "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_(hip|thigh|calf)_joint"])},
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "base_link",
                    "FL_hip", "FL_thigh", "FL_calf",
                    "FR_hip", "FR_thigh", "FR_calf",
                    "RL_hip", "RL_thigh", "RL_calf",
                    "RR_hip", "RR_thigh", "RR_calf",
                ],
            ),
            "threshold": 1.0,
        },
    )
    tracking_object_position = RewTerm(
        func=mdp.object_position_error_exp,
        weight=1.5,
        params={"command_name": "motion", "std": 0.1},
    )
    # Box orientation: without it a box that turns 90 deg over in the grip and is put down on its side
    # still counts as tracked (its center is only 1 cm lower), and chained carries then fail.
    tracking_object_orientation = RewTerm(
        func=mdp.object_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.5},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.12},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "FL_wheel_link",
                "FR_wheel_link",
                "RL_wheel_link",
                "RR_wheel_link",
            ],
        },
    )
    object_far = DoneTerm(
        func=mdp.object_far,
        params={"command_name": "motion", "threshold": 0.3},
    )
    # A lifted box normally pitches 20-40 deg in the two-wheel grip (more than the reference), so only
    # end the episode near a full 90 deg turn-over: 1.4 rad (80 deg) caught 94% of boxes that were put
    # down on their side and 1.4% of upright put-downs (model_39500, 72 training clips).
    object_ori = DoneTerm(
        func=mdp.object_ori_far,
        params={"command_name": "motion", "threshold": 1.4},
    )
    task_success_5cm = DoneTerm(
        func=mdp.task_success,
        time_out=True,
        params={
            "command_name": "motion",
            "object_threshold": 0.05,
        },
    )
    task_success_10cm = DoneTerm(
        func=mdp.task_success,
        time_out=True,
        params={
            "command_name": "motion",
            "object_threshold": 0.1,
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    pass


@configclass
class VirtualForceCfg:
    kp_start = 100.0
    kp_end = 0.0
    kd_start = 20.0
    kd_end = 0.0

    decay_steps = 240000
    max_force = 100.0
    max_torque = 20.0

    
##
# Environment configuration
##


@configclass
class TrackingEnvCfgHOI(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    virtual_force: VirtualForceCfg = VirtualForceCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 25.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # viewer settings
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        # wheel joint angles are zeroed in all joint-position observations (see mdp.WHEEL_JOINT_NAMES)
        if mdp.wheel_pos_obs_masked():
            for group in (self.observations.policy, self.observations.critic):
                mdp.mask_wheel_pos_terms(group, future_joint_pos_func=mdp.future_joint_pos_rel_without_wheel)
