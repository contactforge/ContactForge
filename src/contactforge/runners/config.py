from dataclasses import asdict, dataclass, fields


from contactforge.tasks.env_cfgs import RewardCfg

PEN_SUCCESS_DEFAULTS = dict(pen_position_m=0.02, pen_rotation_deg=30.0,
                            position_from_termination=False)


@dataclass
class LearningConfig:
    iterations: int = 1000
    buffer_steps: int = 1000
    replay_device: str | None = None
    replay_active_group_only: bool = False
    replay_pin_memory: bool = True
    replay_distance_dtype: str | None = None
    shared_replay_pool_steps: int = 0
    shared_replay_page_steps: int = 32
    shared_replay_replace_fraction: float = .25
    shared_replay_min_pages: int = 64
    policy_reference_fraction: float = .15
    policy_latest_fraction: float = .425
    pool_physics: bool = False
    collection_lanes: int = 1
    bound_ccd_workspace: bool = False
    batch_policy_references: bool = False
    wm_microbatch: int = 0
    pi_microbatch: int = 0
    critic_microbatch: int = 0
    release_cuda_cache_before_collect: bool = False
    utd: float = 0.4
    horizon: int = 32
    goal_frames: int = 10
    hist: int = 10
    hist_stride: int = 1
    policy_kind: str = "joint"
    joint_dim: int = 192
    joint_heads: int = 4
    joint_hidden: int = 512
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    critic_hidden: tuple[int, ...] = (256, 128)
    wm_window: int = 8
    wm_batches: int = 10
    wm_contact_weight: float = 1.0
    wm_batch: int = 2048
    pi_batch: int = 4096
    lr: float = 2e-4
    wm_betas: tuple[float, float] = (0.9, 0.999)
    pi_betas: tuple[float, float] = (0.9, 0.95)
    critic_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    grad_norm_clip: float = 1.0
    grad_value_clip: float = 0.1
    reset_sampling_weights: tuple[float, float, float] = (0.5, 0.4, 0.1)
    reset_difficulty_temperature: float = 25.0
    reset_history_decay: float = 0.999
    wm_error_floor: tuple[float, ...] = (0.003, 0.005, 0.02, 0.05, 0.003, 0.05)
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 0
    no_critic: bool = False
    warmup_steps: int = 64
    wm_only_iters: int = 500
    pi_ema: float = 0.0
    wm_full_graph: bool = False
    lr_decay_iters: int = 250_000
    lr_min_ratio: float = 0.03
    norm_max_count: float = 2e8
    wm_norm_continuous: bool = False
    norm_eps: float = 1e-2
    wm_output_norm_eps: float = 1e-4
    ckpt_every: int = 50
    log_every: int = 50
    log_backend: str = "tensorboard"
    seed: int = 0
    amp: str = "bf16"
    reuse_frozen_wm_weights: bool = False
    compile: bool = True
    compile_policy: bool | None = None
    checkpoint_policy_activations: bool = False
    policy_group_size: int = 4
    test_hidden_dims: tuple[int, ...] | None = None


TIME_SCALE = 8


@dataclass
class RunConfig(LearningConfig, RewardCfg):
    hand_motion_limits: bool = True
    hard_joint_limits: bool = True
    hard_velocity_limits: bool = True
    hand_velocity_scale: float = 0.8
    hand_torque_scale: float = 0.8
    hand_acceleration_time: float | None = None
    hand_acceleration_limit: float | None = None
    w_hand_velocity: float = 0.0
    w_hand_acceleration: float = 0.0
    reward_profile: str = "baseline"
    hand_weight: float = 1.0
    pen_weight: float = 2.0
    w_action_rate: float = -0.1
    action_rate_reference_dt: float = 1 / 400
    wrist_pos_multiplier: float = 1.0
    wrist_tracking_kernel: str = "exponential"
    wrist_velocity_tracking: bool = False
    wrist_linvel_std: float = 0.2
    wrist_angvel_std: float = 2.0
    finger_vel_std: float = 3.0
    w_wrist_linvel: float = 0.25
    w_wrist_angvel: float = 0.25
    w_finger_vel: float = 0.25
    contact_tracking: bool = False
    contact_surface: str = "body15"
    contact_hand_fraction: float = 0.2
    contact_gap_tolerance: float = 0.0005
    contact_gap_std: float = 0.005
    physical_constraints: bool = False
    collision_mode: str = "mesh"
    collision_batch_size: int = 0
    ignore_wrist_table_penetration: bool = False
    joint_limit_fraction: float = 0.9
    w_joint_limit: float = -2.0
    w_hard_joint_limit: float = -2.0
    w_penetration: float = -2.0
    penetration_tolerance: float = 0.0005
    penetration_scale: float = 0.005
    ckpt_every: int = 500
    replay_device: str | None = None
    wm_microbatch: int = 0
    pi_microbatch: int = 0
    critic_microbatch: int = 0
    release_cuda_cache_before_collect: bool = False
    reuse_frozen_wm_weights: bool = False
    wm_window: int = 8 * TIME_SCALE
    horizon: int = 32 * TIME_SCALE
    hist_stride: int = TIME_SCALE
    goal_stride: int = TIME_SCALE
    gamma: float = 0.99 ** (1 / TIME_SCALE)
    lam: float = 0.95 ** (1 / TIME_SCALE)
    warmup_steps: int = 64 * TIME_SCALE
    buffer_steps: int = 1000 * TIME_SCALE
    utd: float = 0.4 / TIME_SCALE
    from_start_fraction: float = 1.0
    start_frame: int = 0
    terminate_pen_only: bool = False
    max_episode_steps: int | None = None

    def reward_config(self):
        from contactforge.tasks.env_cfgs import RewardCfg

        return RewardCfg(**{
            field.name: self.reward_profile if field.name == "profile" else getattr(self, field.name)
            for field in fields(RewardCfg)
        })

    @classmethod
    def from_checkpoint(cls, args: dict):
        args = {key: value for key, value in args.items() if key not in ('hand_limits_file', 'z_dim', 'policy_hidden')}
        if args.pop('wm_spherical_invariant', False):
            raise ValueError('Checkpoint uses the removed rotation-invariant world model; start a new run')

        return cls(
            **{
                "hard_joint_limits": False,
                "hard_velocity_limits": False,
                "w_hand_velocity": -1000.0,
                "hand_motion_limits": False,
                "amp": "bf16",
                "hand_torque_scale": 1.0,
                "policy_contact": True,
                "relative_reference": False,
                "relative_pose": False,
                "policy_spherical_invariant": False,
                "hist_stride": 1,
                "goal_stride": 1,
                "from_start_fraction": 0.0,
                "max_episode_steps": 4000,
                **args,
            }
        )
