from dataclasses import dataclass
from contactforge.tasks.contact.state import DEFAULT_CUTOFF


@dataclass
class RewardCfg:
    hand_motion_limits: bool = False
    hard_joint_limits: bool = False
    hard_velocity_limits: bool = False
    hand_velocity_scale: float = 0.8
    hand_torque_scale: float = 0.8
    hand_acceleration_time: float | None = None
    hand_acceleration_limit: float | None = None
    w_hand_velocity: float = -1000.0
    w_hand_acceleration: float = 0.0
    profile: str = "baseline"
    finger_links_std: float = 0.03
    finger_tips_std: float = 0.02
    hand_weight: float = 1.0
    pen_weight: float = 2.0
    pen_position_fraction: float = 0.25
    pen_spherical_position_fraction: float = 0.5
    wrist_tracking_kernel: str = "exponential"
    wrist_pos_std: float = 0.03
    wrist_ori_std: float = 0.3
    finger_pos_std: float = 0.3
    finger_vel_std: float = 3.0

    pen_pos_kernel: str = "exponential"
    pen_pos_std: float = 0.03
    pen_axis_std: float = 0.3
    pen_vel_std: float = 0.5
    pen_axis_vel_std: float = 5.0
    w_action_rate: float = -0.1
    action_rate_reference_dt: float = 1 / 400
    wrist_budget: float | None = None
    wrist_pos_multiplier: float = 1.0
    wrist_velocity_tracking: bool = False
    wrist_linvel_std: float = 0.2
    wrist_angvel_std: float = 2.0
    w_wrist_linvel: float = 0.25
    w_wrist_angvel: float = 0.25
    w_finger_vel: float = 0.25
    wm_object_conditioning: bool = False
    wm_object_descriptor: bool = True
    policy_contact: bool = False
    relative_reference: bool = True
    relative_pose: bool = True
    policy_spherical_invariant: bool = True
    signed_contact: bool = False
    contact_sdf_resolution: int = 64
    contact_all_regions: bool = False
    contact_region_samples: int = 8
    wm_vertex_contact: bool = False
    contact_point_map: str | None = None
    contact_point_count: int = 2377
    wm_distance_scale_m: float = 0.005
    mhr_contact_labels_file: str = 'mhr_contact_labels2377.npz'
    unexpected_contact_distance: float = 0.003
    w_unexpected_contact: float = -1.0
    contact_penetration_scale: float = 0.001
    w_contact_penetration: float = -1.0
    contact_penalty_cap_fraction: float = 0.0
    contact_cutoff_m: float = DEFAULT_CUTOFF
    contact_tracking: bool = False
    no_contact_preserve_weights: bool = False
    contact_surface: str = "semantic20"
    contact_hand_fraction: float = 0.2
    contact_reference_penalty_fraction: float = 0.0
    contact_gap_tolerance: float = 0.0005
    contact_gap_std: float = 0.005
    w_joint_limit: float = -2.0
    physical_constraints: bool = False
    collision_mode: str = "mesh"
    collision_batch_size: int = 0
    collision_mesh_profile: str | None = None
    ignore_wrist_table_penetration: bool = False
    joint_limit_fraction: float = 0.9
    w_hard_joint_limit: float = -2.0
    w_penetration: float = -2.0
    penetration_tolerance: float = 0.0005
    penetration_scale: float = 0.005
    terminate_pen_only: bool = False
    soft_termination_width: float = 0.1
    observation_noise: tuple[float, ...] = (0.001, 0.01, 0.02, 0.05, 0.001, 0.01, 0.02, 0.1)
    term_pen_pos: float = 0.15
    position_error_curriculum: dict | None = None
    term_pen_axis: float = 1.0
    term_wrist_pos: float = 0.15
    term_wrist_ori: float = 1.0

    def __post_init__(self):
        from contactforge.tasks.position_curriculum import validate

        validate(self.position_error_curriculum)
        if self.wm_vertex_contact and (not self.contact_all_regions or self.policy_contact):
            raise ValueError(
                'Vertex WM requires all-region contact and contact-free policy observations'
            )
        if self.wm_vertex_contact and (
            self.contact_point_count < 1 or self.wm_distance_scale_m <= 0
        ):
            raise ValueError('Mapped point count and distance scale must be positive')
        if self.contact_surface != "semantic20":
            raise ValueError(
                "Only semantic20 IK contacts are supported; WM contacts use mapped points"
            )
        if self.contact_reference_penalty_fraction:
            if not (
                0 <= self.contact_reference_penalty_fraction <= 1
                and self.contact_tracking
                and self.contact_all_regions
                and getattr(self, 'reward_profile', self.profile) == 'finger_geometry'
            ):
                raise ValueError('Reference contact penalty requires all-region contact tracking')
        if self.contact_all_regions:
            if not self.signed_contact or self.contact_surface != 'semantic20':
                raise ValueError('All-region contact requires signed semantic20 contact')
            if (
                self.contact_region_samples < 1
                or self.contact_sdf_resolution < 2
                or self.unexpected_contact_distance <= 0
                or self.contact_penetration_scale <= 0
                or self.w_unexpected_contact > 0
                or self.w_contact_penetration > 0
            ):
                raise ValueError('Invalid all-region contact distances or penalty weights')
        if not (
            0 <= self.pen_position_fraction <= 1 and 0 <= self.pen_spherical_position_fraction <= 1
        ):
            raise ValueError("Object position reward fractions must be in [0, 1]")
        if self.pen_pos_kernel not in ("exponential", "cauchy"):
            raise ValueError(f"Unknown object position kernel: {self.pen_pos_kernel}")
        if self.wrist_tracking_kernel not in ("exponential", "cauchy"):
            raise ValueError(f"Unknown wrist tracking kernel: {self.wrist_tracking_kernel}")
