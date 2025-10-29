"""UR5e Reacher task environment configuration."""

import math
from dataclasses import dataclass, field

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.manager_term_config import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewardTerm,
    TerminationTermCfg as DoneTerm,
    EventTermCfg as EventTerm,
    term,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from mjlab.asset_zoo.robots.ur5e_robotiq.ur5e_robotiq_constants import UR5E_ROBOTIQ_ROBOT_CFG
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.envs import mdp

# Scene configuration with robot and target ball
SCENE_CFG = SceneCfg(
    num_envs=64,
    env_spacing=3.0,
    extent=2.0,
    entities={"robot": UR5E_ROBOTIQ_ROBOT_CFG},
)

VIEWER_CONFIG = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    asset_name="robot",
    body_name="wrist_3_link",
    distance=2.0,
    elevation=-20.0,
    azimuth=135.0,
)


# Helper functions (must be defined before use in configs)
def get_gripper_tip_pos(env):
    """Get the position of the gripper tip site."""
    robot = env.scene["robot"]
    # Get the site ID for "gripper_tip"
    site_id = env.sim.mj_model.site("gripper_tip").id
    # Extract position for all environments
    return env.sim.data.site_xpos[:, site_id, :]


def compute_gripper_to_target(env):
    """Compute vector from gripper tip to target."""
    gripper_pos = get_gripper_tip_pos(env)
    return env.target_pos - gripper_pos


# MDP Configuration
@dataclass
class ActionCfg:
    """Joint position control for the arm (not the gripper)."""
    joint_pos: mdp.JointPositionActionCfg = term(
        mdp.JointPositionActionCfg,
        asset_name="robot",
        # Only control the 6 arm joints, not gripper
        actuator_names=["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"],
        scale=0.5,
        use_default_offset=True,
    )


@dataclass
class ObservationCfg:
    @dataclass
    class PolicyCfg(ObsGroup):
        # Joint positions (6 arm joints)
        joint_pos: ObsTerm = term(
            ObsTerm,
            func=lambda env: env.scene["robot"].data.joint_pos[:, :6],
        )
        # Joint velocities (6 arm joints)
        joint_vel: ObsTerm = term(
            ObsTerm,
            func=lambda env: env.scene["robot"].data.joint_vel[:, :6] * 0.1,
        )
        # Gripper tip position relative to target
        gripper_to_target: ObsTerm = term(
            ObsTerm,
            func=compute_gripper_to_target,
        )
        # Target position in world frame
        target_pos: ObsTerm = term(
            ObsTerm,
            func=lambda env: env.target_pos,
        )

    @dataclass
    class CriticCfg(PolicyCfg):
        pass

    policy: PolicyCfg = field(default_factory=PolicyCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)


def compute_distance_reward(env):
    """Reward for being close to the target."""
    gripper_pos = get_gripper_tip_pos(env)
    distance = torch.norm(env.target_pos - gripper_pos, dim=1)
    # Exponential reward for proximity
    return torch.exp(-5.0 * distance)


def compute_reach_bonus(env):
    """Bonus reward for reaching the target."""
    gripper_pos = get_gripper_tip_pos(env)
    distance = torch.norm(env.target_pos - gripper_pos, dim=1)
    reached = distance < 0.05  # Within 5cm
    return reached.float() * 10.0


def compute_effort_penalty(env):
    """Penalize large control efforts."""
    return -0.001 * torch.sum(env.sim.data.ctrl[:, :6] ** 2, dim=1)


def compute_velocity_penalty(env):
    """Penalize high velocities for smoother motion."""
    joint_vels = env.scene["robot"].data.joint_vel[:, :6]
    return -0.0001 * torch.sum(joint_vels ** 2, dim=1)


@dataclass
class RewardCfg:
    distance_to_target: RewardTerm = term(
        RewardTerm, func=compute_distance_reward, weight=5.0
    )
    reach_bonus: RewardTerm = term(
        RewardTerm, func=compute_reach_bonus, weight=1.0
    )
    effort_penalty: RewardTerm = term(
        RewardTerm, func=compute_effort_penalty, weight=1.0
    )
    velocity_penalty: RewardTerm = term(
        RewardTerm, func=compute_velocity_penalty, weight=1.0
    )


def randomize_target_position(env, env_ids):
    """Randomize target ball position within reachable workspace."""
    n = len(env_ids)
    # Randomize in spherical coordinates around robot base
    # Radius: 0.3 to 0.8 meters
    radius = torch.rand(n, device=env.device) * 0.5 + 0.3
    # Azimuth: full circle
    azimuth = torch.rand(n, device=env.device) * 2 * math.pi
    # Elevation: -45 to +45 degrees
    elevation = (torch.rand(n, device=env.device) - 0.5) * math.pi / 2

    # Convert to Cartesian
    env.target_pos[env_ids, 0] = radius * torch.cos(elevation) * torch.cos(azimuth)
    env.target_pos[env_ids, 1] = radius * torch.cos(elevation) * torch.sin(azimuth)
    env.target_pos[env_ids, 2] = 0.5 + radius * torch.sin(elevation)  # Offset from table height

    # Update mocap body position
    target_mocap_id = env.sim.mj_model.body("target").mocapid[0]
    env.sim.data.mocap_pos[env_ids, target_mocap_id] = env.target_pos[env_ids]


@dataclass
class EventCfg:
    reset_robot_joints: EventTerm = term(
        EventTerm,
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (-0.3, 0.3),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_target: EventTerm = term(
        EventTerm,
        func=randomize_target_position,
        mode="reset",
    )


def check_timeout(env):
    """Episode terminates after max_episode_length."""
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


@dataclass
class TerminationCfg:
    timeout: DoneTerm = term(DoneTerm, func=check_timeout, time_out=True)


# Simulation configuration
SIM_CFG = SimulationCfg(
    mujoco=MujocoCfg(
        timestep=0.002,  # 2ms timestep
        iterations=4,
    ),
)


@dataclass
class UR5ReacherEnvCfg(ManagerBasedRlEnvCfg):
    scene: SceneCfg = field(default_factory=lambda: SCENE_CFG)
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    actions: ActionCfg = field(default_factory=ActionCfg)
    rewards: RewardCfg = field(default_factory=RewardCfg)
    events: EventCfg = field(default_factory=EventCfg)
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    sim: SimulationCfg = field(default_factory=lambda: SIM_CFG)
    viewer: ViewerConfig = field(default_factory=lambda: VIEWER_CONFIG)
    decimation: int = 10  # Control frequency = 100Hz (2ms * 10 decimation / 0.002s)
    episode_length_s: float = 10.0


# RL training configuration
@dataclass
class RslRlCfg(RslRlOnPolicyRunnerCfg):
    policy: RslRlPpoActorCriticCfg = field(
        default_factory=lambda: RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_hidden_dims=(256, 256, 128),
            critic_hidden_dims=(256, 256, 128),
            activation="elu",
        )
    )
    algorithm: RslRlPpoAlgorithmCfg = field(
        default_factory=lambda: RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        )
    )
    experiment_name: str = "ur5_reacher"
    save_interval: int = 50
    num_steps_per_env: int = 24
    max_iterations: int = 500


# Custom environment class to add target_pos buffer
class UR5ReacherEnv(ManagerBasedRlEnv):
    """Custom UR5 Reacher environment with target position tracking."""

    cfg: UR5ReacherEnvCfg

    def __init__(self, cfg: UR5ReacherEnvCfg, device: str, render_mode: str | None = None, **kwargs):
        # Initialize target position buffer before calling super().__init__
        # Create buffer on the correct device
        self.target_pos = torch.zeros((cfg.scene.num_envs, 3), device=device)
        super().__init__(cfg=cfg, device=device, render_mode=render_mode, **kwargs)
