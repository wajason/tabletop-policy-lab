import gymnasium as gym


gym.register(
    id="HCIS-ToyColorSequence-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_color_sequence_env_cfg:ToyColorSequenceEnvCfg",
    },
)
