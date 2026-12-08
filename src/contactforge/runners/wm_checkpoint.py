from dataclasses import asdict
from pathlib import Path

import torch

SHARED_CHECKPOINT_FORMAT = "hand_mimic.shared_wm.v1"


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
    return path


def world_model_contract(learner):
    mdp, cfg = learner.mdp, learner.cfg
    task = mdp.checkpoint_contract()
    mesh_profile = task.get('collision_mesh_profile')
    for key in (
        'policy_contact',
        'policy_spherical_invariant',
        'curriculum_conditioning',
        'position_curriculum_conditioning',
    ):
        task.pop(key, None)
    physics = mdp.physics_signature
    if cfg.wm_object_conditioning:
        if getattr(mdp, 'num_objects', 1) != 1:
            raise ValueError('Object-conditioned shared WM requires single-object sequences')
        task = dict(
            task='conditioned_single_object_v1',
            state_version=task['state_version'],
            contact_regions=task['contact_regions'],
            relative_pose=mdp.relative_pose,
            relative_reference=cfg.relative_reference,
            condition_dim=mdp.object_condition.numel(),
        )
        physics = (
            'physical parameters and geometry supplied in wm_context'
            if cfg.wm_object_descriptor
            else 'fixed contact friction supplied in wm_context; no object descriptors'
        )
    vertex = (
        {
            'vertex_contact': dict(
                layout=mdp.vertex_contact_query().layout,
                signature=mdp.vertex_contact_query().signature,
                vertices=mdp.vertex_contact_query().count,
                encoding='mhr_mapped_body_local_points_to_collision_surface_metres_v1',
                distance_scale_m=cfg.wm_distance_scale_m,
                architecture='dual_input_three_layer_mlp_residual_distance_v1',
                auxiliary_regions=0,
            )
        }
        if getattr(cfg, 'wm_vertex_contact', False)
        else {}
    )
    return dict(
        **vertex,
        reference_goal_input=False,
        reference_contact_input=False,
        input_frame='current_wrist_relative_spatial_velocity_v2',
        reference_frame_input=False,
        contact_input=(
            'mapped_signed_distance_metres_v1'
            if vertex
            else 'signed_distance_and_derived_proximity_v1'
        ),
        scene={
            name: getattr(mdp, name).cpu().tolist()
            for name in ('floor_position', 'floor_normal', 'gravity')
        },
        friction_input='contact_pair_slide2_spin_roll2_v1',
        task=task,
        physics=physics,
        hand=mdp.hand.values['name'],
        num_joints=mdp.num_joints,
        num_actions=mdp.num_actions,
        num_objects=getattr(mdp, 'num_objects', 1),
        control_dt=mdp.control_dt,
        control={key: value.cpu().tolist() for key, value in mdp.control.state_dict().items()},
        hidden=list(cfg.test_hidden_dims or cfg.wm_hidden),
        settings={
            **({'collision_mesh_profile': mesh_profile} if mesh_profile else {}),
            **(
                {
                    "contact_observation": (
                        "mhr_mapped_points_collision_surface_metres_v1"
                        if vertex
                        else "all_regions_object_sdf_v1"
                    ),
                    **(
                        {"contact_region_samples": cfg.contact_region_samples} if not vertex else {}
                    ),
                }
                if cfg.contact_all_regions
                else {}
            ),
            **(
                {
                    "signed_contact": True,
                    **(
                        {"contact_sdf_resolution": cfg.contact_sdf_resolution} if not vertex else {}
                    ),
                }
                if cfg.signed_contact
                else {}
            ),
            **{
                key: getattr(cfg, key)
                for key in (
                    'relative_reference',
                    'relative_pose',
                    'contact_cutoff_m',
                    'hard_joint_limits',
                    'hard_velocity_limits',
                    'hand_velocity_scale',
                    'hand_torque_scale',
                    'norm_eps',
                    'norm_max_count',
                    'wm_output_norm_eps',
                )
            },
        },
    )


def world_model_checkpoint(learner):
    learner.sync_amp_stats()
    return dict(
        format='contactforge.world_model.v1',
        wm=learner.wm.state_dict(),
        opt_wm=learner.opt_wm.state_dict(),
        scaler=learner.scalers['wm'].state_dict(),
        contract=world_model_contract(learner),
        args=asdict(learner.cfg),
        iteration=learner.iteration,
        optimizer_attempts=learner.optimizer_attempts['wm'],
        optimizer_nonfinite_skips=learner.optimizer_nonfinite_skips['wm'],
        amp_skipped=learner.amp_skipped['wm'],
        wm_full_graph_skips=(
            int(learner._wm_full_graph_skips.item()) if learner.cfg.wm_full_graph else 0
        ),
    )


def restore_world_model(learner, checkpoint, restore_optimizer=True):
    saved_contract = checkpoint['contract']
    contract = world_model_contract(learner)
    if (
        saved_contract.get('scene', {}).get('floor_position')
        == 'per_sample_world_position_in_wm_context_v1'
    ):
        saved_contract = {
            **saved_contract,
            'scene': {
                **saved_contract['scene'],
                'floor_position': contract['scene']['floor_position'],
            },
        }
    if saved_contract != contract:
        raise ValueError('World-model dynamics, action coordinates or normalization differ')
    learner.wm.load_state_dict(checkpoint['wm'])
    learner._wm_full_graph_runner = None
    learner.opt_wm.zero_grad(set_to_none=True)
    if restore_optimizer:
        learner.opt_wm.load_state_dict(checkpoint['opt_wm'])
        for group in learner.opt_wm.param_groups:
            group.update(
                lr=learner.cfg.lr, betas=tuple(learner.cfg.wm_betas), eps=learner.cfg.optimizer_eps
            )
        from contactforge.learners.full_wm_graph import restore_optimizer_mode

        restore_optimizer_mode(learner, checkpoint.get('wm_full_graph_skips', 0))
        if checkpoint['scaler'] and learner.scalers['wm'].is_enabled():
            learner.scalers['wm'].load_state_dict(checkpoint['scaler'])
        for key in ('optimizer_attempts', 'optimizer_nonfinite_skips', 'amp_skipped'):
            getattr(learner, key)['wm'] = checkpoint[key]
        learner._amp_skipped_pending['wm'].zero_()


def read_world_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    return checkpoint.get('world_model', checkpoint)
