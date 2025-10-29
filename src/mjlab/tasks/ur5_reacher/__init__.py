"""UR5e Reacher task registration."""

import gymnasium as gym

gym.register(
    id="Mjlab-UR5-Reacher",
    entry_point=f"{__name__}.ur5_reacher_env_cfg:UR5ReacherEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ur5_reacher_env_cfg:UR5ReacherEnvCfg",
        "rl_cfg_entry_point": f"{__name__}.ur5_reacher_env_cfg:RslRlCfg",
    },
)

gym.register(
    id="Mjlab-UR5-Reacher-Play",
    entry_point=f"{__name__}.ur5_reacher_env_cfg:UR5ReacherEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ur5_reacher_env_cfg:UR5ReacherEnvCfg",
        "rl_cfg_entry_point": f"{__name__}.ur5_reacher_env_cfg:RslRlCfg",
    },
)
