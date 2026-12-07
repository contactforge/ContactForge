from pathlib import Path
import math

import pypose as pp
import pypose.lietensor.operation as pp_ops
import torch


@torch.compile(dynamic=True)
def _se3_act(transforms: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    vector, scalar = transforms[..., 3:6], transforms[..., 6:7]
    cross = 2.0 * torch.linalg.cross(vector, points, dim=-1)
    return (
        transforms[..., :3]
        + points
        + scalar * cross
        + torch.linalg.cross(vector, cross, dim=-1)
    )


@torch.compile(dynamic=True)
def _se3_act_backward(
    transforms: torch.Tensor, output: torch.Tensor, gradient: torch.Tensor
):
    transform_grad = torch.cat(
        [
            gradient,
            torch.linalg.cross(output, gradient, dim=-1),
            torch.zeros_like(transforms[..., :1]),
        ],
        dim=-1,
    )
    vector, scalar = -transforms[..., 3:6], transforms[..., 6:7]
    cross = 2.0 * torch.linalg.cross(vector, gradient, dim=-1)
    point_grad = gradient + scalar * cross + torch.linalg.cross(vector, cross, dim=-1)
    return transform_grad, point_grad


class SE3ActFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, transforms: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        output = _se3_act(transforms.detach(), points.detach())
        ctx.save_for_backward(transforms, output)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        transforms, output = ctx.saved_tensors
        # Preserve PyPose's tangent cotangent without building a homogeneous
        # matrix from a CPU constant during CUDA graph capture.
        return _se3_act_backward(transforms, output, grad_output)


class EulerXYZToSO3Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, euler_angles: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(euler_angles)

        half_angles = 0.5 * euler_angles
        cr = torch.cos(half_angles[..., 0])
        sr = torch.sin(half_angles[..., 0])
        cp = torch.cos(half_angles[..., 1])
        sp = torch.sin(half_angles[..., 1])
        cy = torch.cos(half_angles[..., 2])
        sy = torch.sin(half_angles[..., 2])

        return torch.stack(
            [
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ],
            dim=-1,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor]:
        (euler_angles,) = ctx.saved_tensors

        # PyPose SO(3) ops propagate a left-trivialized tangent cotangent in
        # the first three quaternion storage slots. Pull it back to XYZ Euler.
        gx = grad_output[..., 0]
        gy = grad_output[..., 1]
        gz = grad_output[..., 2]
        pitch = euler_angles[..., 1]
        yaw = euler_angles[..., 2]
        cp = torch.cos(pitch)
        sp = torch.sin(pitch)
        cy = torch.cos(yaw)
        sy = torch.sin(yaw)

        grad = torch.stack(
            [gx * cp * cy + gy * cp * sy - gz * sp, -gx * sy + gy * cy, gz], dim=-1
        )

        return (grad,)


class BlendShapeModel(torch.nn.Module):
    def __init__(self, num_vertices: int, num_blend_parameters: int):
        super().__init__()

        self.num_vertices = num_vertices
        self.num_blend_parameters = num_blend_parameters

        self.register_buffer(
            "shape_vectors",
            torch.zeros((num_blend_parameters, num_vertices * 3), dtype=torch.float32),
        )  # [num_blend_parameters, num_vertices * 3]

    def forward(self, blend_parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            blend_parameters: [B, num_blend_parameters]
        Returns:
            vertex_offsets: [B, num_vertices, 3]
        """

        vertex_offsets = (blend_parameters @ self.shape_vectors).reshape(
            blend_parameters.shape[0], self.num_vertices, 3
        )  # [B, num_vertices, 3]

        return vertex_offsets


class PoseCorrectiveShapeModel(torch.nn.Module):
    def __init__(self, num_joints: int, num_vertices: int, num_hiddens: int):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices

        self.predictor = torch.nn.Sequential(
            torch.nn.Linear(num_joints * 6, num_hiddens, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(num_hiddens, num_vertices * 3, bias=False),
        )

        self.predictor.requires_grad_(False)

    def _joint_6d_rotations_from_joint_parameters(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joints * 6]
        Returns:
            joint_6d_rotations: [B, num_joints, 6]
        """

        r = joint_parameters.reshape(joint_parameters.shape[0], self.num_joints, 6)[
            ..., 3:6
        ]  # [B, num_joints, 3], XYZ Euler angles

        rc = torch.cos(r)
        rs = torch.sin(r)
        cx = rc[..., 0]
        cy = rc[..., 1]
        cz = rc[..., 2]
        sx = rs[..., 0]
        sy = rs[..., 1]
        sz = rs[..., 2]

        rots = torch.stack(
            [
                cy * cz,
                -cx * sz + sx * sy * cz,
                sx * sz + cx * sy * cz,
                cy * sz,
                cx * cz + sx * sy * sz,
                -sx * cz + cx * sy * sz,
                -sy,
                sx * cy,
                cx * cy,
            ],
            dim=-1,
        ).reshape(
            joint_parameters.shape[0], self.num_joints, 3, 3
        )  # [B, num_joints, 3, 3]

        rots_6d = torch.cat(
            [rots[..., :, 0], rots[..., :, 1]], dim=-1
        )  # [B, num_joints, 6]

        return rots_6d

    def _pose_features_from_joint_parameters(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joints * 6]
        Returns:
            pose_features: [B, num_joints * 6]
        """

        pose_features = self._joint_6d_rotations_from_joint_parameters(
            joint_parameters
        )  # [B, num_joints, 6]
        pose_features[..., 0] -= 1
        pose_features[..., 4] -= 1
        pose_features = pose_features.reshape(
            joint_parameters.shape[0], -1
        )  # [B, num_joints * 6]

        return pose_features

    def forward(self, joint_parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joints * 6]
        Returns:
            vertex_offsets: [B, num_vertices, 3]
        """

        pose_features = self._pose_features_from_joint_parameters(
            joint_parameters
        )  # [B, num_joints * 6]
        vertex_offsets = self.predictor(pose_features).reshape(
            pose_features.shape[0], -1, 3
        )  # [B, num_vertices, 3]

        return vertex_offsets


class LocalSkelStateToGlobalFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        local_skel_states: pp.LieTensor,
        prefix_mul_indices: list[torch.Tensor],
        save_intermediate_results: bool = True,
    ) -> tuple[pp.LieTensor, list[pp.LieTensor]]:
        """
        Args:
            local_skel_states: [B, num_joints, 7], SE(3)
            prefix_mul_indices: List of [child_index, parent_index] tensor pairs
        Returns:
            global_skel_states: [B, num_joints, 7], SE(3)
            intermediate_results: List of [B, num_mul, 7], SE(3) of intermediate skeleton states needed for backward pass
        """

        dtype = local_skel_states.dtype

        global_skel_states = (
            local_skel_states.clone().double()
        )  # [B, num_joints, 7], SE(3)
        intermediate_results: list[pp.LieTensor] = []
        for prefix_mul_index in prefix_mul_indices:
            child = prefix_mul_index[0]
            parent = prefix_mul_index[1]

            states_parent = global_skel_states.index_select(-2, parent)
            states_child = global_skel_states.index_select(-2, child)

            if save_intermediate_results:
                intermediate_results.append(
                    states_child.clone()
                )  # [B, num_mul, 7], SE(3)

            global_skel_states.index_copy_(-2, child, states_parent @ states_child)

        global_skel_states = global_skel_states.to(dtype)

        return global_skel_states, intermediate_results

    @staticmethod
    def setup_context(ctx, inputs, outputs):
        (_, prefix_mul_indices, _) = inputs
        (global_skel_states, intermediate_results) = outputs
        ctx.save_for_backward(
            global_skel_states.clone()  # Need to clone as it's modified in-place
        )
        ctx.intermediate_results = intermediate_results
        ctx.prefix_mul_indices = prefix_mul_indices

    @staticmethod
    def backward(
        ctx, grads_global_skel_state: torch.Tensor, _0
    ) -> tuple[torch.Tensor, None, None]:
        """
        Args:
            grads_global_skel_state: [B, num_joints, 7]
        Returns:
            grads_local_skel_state: [B, num_joints, 7]
        """

        (global_skel_states,) = ctx.saved_tensors  # [B, num_joints, 7], SE(3)
        intermediate_results = ctx.intermediate_results  # List of [B, num_mul, 7], SE(3) of intermediate skeleton states needed for backward pass
        prefix_mul_indices = (
            ctx.prefix_mul_indices
        )  # List of [child_index, parent_index] tensor pairs

        dtype = global_skel_states.dtype

        grads_local_skel_state = grads_global_skel_state.clone().double()
        global_skel_states = global_skel_states.clone().double()

        for prefix_mul_index, states_child_original in list(
            zip(prefix_mul_indices, intermediate_results)
        )[::-1]:
            child = prefix_mul_index[0]
            parent = prefix_mul_index[1]

            states_parent = global_skel_states.index_select(
                -2, parent
            )  # [B, num_mul, 7], SE(3)

            grads_state_child = grads_local_skel_state.index_select(
                -2, child
            )  # [B, num_mul, 7]

            zero = torch.zeros(
                grads_state_child.shape[:-1] + (1,),
                device=grads_state_child.device,
                dtype=grads_state_child.dtype,
            )
            grads_parent_accum = torch.cat([grads_state_child[..., :-1], zero], dim=-1)
            grads_child_original = torch.cat(
                [
                    (
                        grads_state_child[..., :-1].unsqueeze(-2)
                        @ pp_ops.SE3_Adj(states_parent.tensor())
                    ).squeeze(-2),
                    zero,
                ],
                dim=-1,
            )

            grads_local_skel_state.index_copy_(-2, child, grads_child_original)
            grads_local_skel_state.index_add_(-2, parent, grads_parent_accum)
            global_skel_states.index_copy_(-2, child, states_child_original)

        grads_local_skel_state = grads_local_skel_state.to(dtype)

        return grads_local_skel_state, None, None


class LocalSkelStateCompositionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, local_skel_translations: torch.Tensor, local_skel_rotations: torch.Tensor
    ) -> torch.Tensor:
        local_skel_states = torch.cat(
            [local_skel_translations, local_skel_rotations], dim=-1
        )  # [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        ctx.save_for_backward(local_skel_states)

        return local_skel_states

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (local_skel_states,) = ctx.saved_tensors

        zero_qw = torch.zeros(
            grad_output.shape[:-1] + (1,),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )

        identity_q = torch.zeros(
            grad_output.shape[:-1] + (4,),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )
        identity_q[..., 3] = 1

        grad_after_translation = (
            grad_output[..., :-1].unsqueeze(-2)
            @ pp_ops.SE3_Adj(
                torch.cat([local_skel_states[..., :3], identity_q], dim=-1)
            )
        ).squeeze(-2)

        grad_local_skel_translations = grad_output[..., :3]
        grad_local_skel_rotations = torch.cat(
            [grad_after_translation[..., 3:6], zero_qw], dim=-1
        )

        return grad_local_skel_translations, grad_local_skel_rotations


class KinematicsModel(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_pose_parameters: int,
        num_scaling_parameters: int,
        prefix_mul_indices: list[torch.Tensor],
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_pose_parameters = num_pose_parameters
        self.num_scaling_parameters = num_scaling_parameters

        self.register_buffer(
            "parameter_transforms",
            torch.zeros(
                (num_pose_parameters + num_scaling_parameters, num_joints * 6),
                dtype=torch.float32,
            ),
        )  # [num_model_parameters, num_joint_parameters]
        self.register_buffer(
            "joint_translation_offsets",
            torch.zeros((num_joints, 3), dtype=torch.float32),
        )  # [num_joints, 3]
        self.register_buffer(
            "joint_prerotations",
            pp.identity_SO3(num_joints, dtype=torch.float32).tensor(),
        )  # [num_joints, 4], (qx, qy, qz, qw)

        self.register_buffer(
            "prefix_mul_indices", torch.cat(prefix_mul_indices, dim=1).to(torch.int64)
        )
        self.prefix_mul_indices_split_sizes = [t.shape[1] for t in prefix_mul_indices]

    def model_parameters_to_joint_parameters(
        self, pose_parameters: torch.Tensor, scaling_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters]
        Returns:
            joint_parameters: [B, num_joints * 6]
        """

        joint_parameters = (
            torch.cat([pose_parameters, scaling_parameters], dim=-1)
            @ self.parameter_transforms
        )  # [B, num_joints * 6]

        return joint_parameters

    def joint_parameters_to_local_skel_states(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joints * 6]
        Returns:
            local_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        """

        joint_parameters = joint_parameters.reshape(
            joint_parameters.shape[0], self.num_joints, 6
        )  # [B, num_joints, 6]

        dtype = joint_parameters.dtype
        device = joint_parameters.device

        joint_translation_offsets = self.joint_translation_offsets[None, ...].to(
            device=device, dtype=dtype
        )  # [B, num_joints, 3]
        joint_prerotations = self.joint_prerotations[None, ...].to(
            device=device, dtype=dtype
        )  # [B, num_joints, 4], (qx, qy, qz, qw)

        local_skel_translations = (
            joint_parameters[..., :3] + joint_translation_offsets
        )  # [B, num_joints, 3]
        local_skel_rotations = (
            pp.SO3(joint_prerotations)
            @ pp.SO3(EulerXYZToSO3Function.apply(joint_parameters[..., 3:6]))
        ).tensor()  # [B, num_joints, 4], (qx, qy, qz, qw)

        local_skel_states = LocalSkelStateCompositionFunction.apply(
            local_skel_translations, local_skel_rotations
        )  # [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)

        return local_skel_states

    def local_skel_states_to_global(
        self, local_skel_states: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            local_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        Returns:
            global_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        """

        if self.training:
            global_skel_states, _ = LocalSkelStateToGlobalFunction.apply(
                pp.SE3(local_skel_states),
                torch.split(
                    self.prefix_mul_indices, self.prefix_mul_indices_split_sizes, dim=1
                ),
            )  # [B, num_joints, 7], SE(3)
        else:
            global_skel_states, _ = LocalSkelStateToGlobalFunction.forward(
                pp.SE3(local_skel_states),
                torch.split(
                    self.prefix_mul_indices, self.prefix_mul_indices_split_sizes, dim=1
                ),
                save_intermediate_results=False,
            )  # [B, num_joints, 7], SE(3)
        global_skel_states = global_skel_states.tensor()

        return global_skel_states

    def forward(
        self,
        pose_parameters: torch.Tensor,
        scaling_parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters]
        Returns:
            global_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
            joint_parameters (optional): [B, num_joints * 6]
        """

        joint_parameters = self.model_parameters_to_joint_parameters(
            pose_parameters, scaling_parameters
        )  # [B, num_joints * 6]
        local_skel_states = self.joint_parameters_to_local_skel_states(
            joint_parameters
        )  # [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        global_skel_states = self.local_skel_states_to_global(
            local_skel_states
        )  # [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)

        return global_skel_states, joint_parameters


class SE3ToMatrixFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, transforms: torch.Tensor) -> torch.Tensor:
        matrix = torch.cat(
            [pp_ops.SO3_Matrix(transforms[..., 3:]), transforms[..., :3, None]], dim=-1
        )
        ctx.save_for_backward(matrix)
        return matrix

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor]:
        (matrix,) = ctx.saved_tensors
        # Left SE(3) perturbations rotate every matrix column, including translation.
        rotation_grad = torch.linalg.cross(matrix, grad_output, dim=-2).sum(dim=-1)
        return (
            torch.cat(
                [
                    grad_output[..., 3],
                    rotation_grad,
                    torch.zeros_like(rotation_grad[..., :1]),
                ],
                dim=-1,
            ),
        )


@torch.compile(dynamic=True)
def _linear_blend_skinning(
    matrices: torch.Tensor,
    rest_vertices: torch.Tensor,
    skinning_indices_flattened: torch.Tensor,
    skinning_weights_flattened: torch.Tensor,
    vertex_indices_flattened: torch.Tensor,
) -> torch.Tensor:
    skinning_weights = skinning_weights_flattened.new_zeros(
        (rest_vertices.shape[-2], matrices.shape[-3])
    )
    skinning_weights.index_put_(
        (vertex_indices_flattened, skinning_indices_flattened),
        skinning_weights_flattened,
        accumulate=True,
    )
    batch_size, num_joints = matrices.shape[:2]
    blended_matrices = skinning_weights @ matrices.transpose(0, 1).reshape(
        num_joints, -1
    )
    blended_matrices = blended_matrices.reshape(-1, batch_size, 3, 4).transpose(0, 1)
    return (
        (blended_matrices[..., :3] * rest_vertices[..., None, :]).sum(-1)
        + blended_matrices[..., 3]
        + rest_vertices * (1.0 - skinning_weights.sum(-1))[None, :, None]
    )


class LinearBlendSkinning(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_vertices: int,
        skinning_indices_flattened: torch.Tensor,
        skinning_weights_flattened: torch.Tensor,
        vertex_indices_flattened: torch.Tensor,
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices

        self.register_buffer(
            "inv_bind_global_skel_states",
            pp.identity_SE3(num_joints, dtype=torch.float32).tensor(),
        )
        self.register_buffer(
            "skinning_indices_flattened", skinning_indices_flattened.to(torch.int64)
        )  # [num_influences,]
        self.register_buffer(
            "skinning_weights_flattened", skinning_weights_flattened.to(torch.float32)
        )  # [num_influences,]
        self.register_buffer(
            "vertex_indices_flattened", vertex_indices_flattened.to(torch.int64)
        )  # [num_influences,]

    def forward(self, global_skel_states: torch.Tensor, rest_vertices: torch.Tensor):
        """
        Args:
            global_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
            rest_vertices: [B, num_vertices, 3]
        Returns:
            vertices: [B, num_vertices, 3]
        """

        transforms = pp.SE3(global_skel_states) @ pp.SE3(
            self.inv_bind_global_skel_states
        )
        matrices = SE3ToMatrixFunction.apply(transforms.tensor())
        vertices = _linear_blend_skinning(
            matrices,
            rest_vertices,
            self.skinning_indices_flattened,
            self.skinning_weights_flattened,
            self.vertex_indices_flattened,
        )

        return vertices


class MHRHand(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_vertices: int,
        num_faces: int,
        num_pose_parameters: int,
        num_scaling_parameters: int,
        num_blend_parameters: int,
        num_pose_corrective_model_hiddens: int,
        prefix_mul_indices: list[torch.Tensor],
        skinning_indices_flattened: torch.Tensor,
        skinning_weights_flattened: torch.Tensor,
        vertex_indices_flattened: torch.Tensor,
        joint_names: list[str] | None = None,
        pose_parameter_names: list[str] | None = None,
        scaling_parameter_names: list[str] | None = None,
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices
        self.num_faces = num_faces
        self.num_pose_parameters = num_pose_parameters
        self.num_scaling_parameters = num_scaling_parameters
        self.num_blend_parameters = num_blend_parameters
        self.joint_names = joint_names or []
        self.pose_parameter_names = pose_parameter_names or []
        self.scaling_parameter_names = scaling_parameter_names or []
        self.hand_scaling_parameter_index = next(
            (
                index
                for index, name in enumerate(self.scaling_parameter_names)
                if name in {"scale_l_hands", "scale_r_hands"}
            ),
            None,
        )
        if self.hand_scaling_parameter_index is not None:
            self.register_buffer(
                "hand_scaling_weights", torch.ones(num_vertices, dtype=torch.float32)
            )  # [num_vertices,] Skinning weight of the wrist and its descendants.

        self.blend_shape_model = BlendShapeModel(num_vertices, num_blend_parameters)
        self.pose_corrective_model = PoseCorrectiveShapeModel(
            num_joints, num_vertices, num_pose_corrective_model_hiddens
        )
        self.kinematics_model = KinematicsModel(
            num_joints,
            num_pose_parameters,
            num_scaling_parameters,
            prefix_mul_indices=prefix_mul_indices,
        )
        self.linear_blend_skinning = LinearBlendSkinning(
            num_joints,
            num_vertices,
            skinning_indices_flattened,
            skinning_weights_flattened,
            vertex_indices_flattened,
        )

        self.register_buffer(
            "rest_vertices", torch.zeros((num_vertices, 3), dtype=torch.float32)
        )  # [num_vertices, 3]
        self.register_buffer(
            "faces", torch.zeros((num_faces, 3), dtype=torch.int64)
        )  # [num_faces, 3]

        self.register_buffer(
            "pose_parameter_limits",
            torch.zeros((num_pose_parameters, 2), dtype=torch.float32),
        )  # [num_pose_parameters, 2]
        self.register_buffer(
            "scaling_parameter_limits",
            torch.zeros((num_scaling_parameters, 2), dtype=torch.float32),
        )  # [num_scaling_parameters, 2]

    @property
    def device(self):
        return self.rest_vertices.device

    @classmethod
    def from_file(cls, ckpt_file: str, device: str | torch.device = "cpu"):
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
        self = cls(**ckpt["cfg"]).to(device)
        self.load_state_dict(ckpt["model"])

        return self

    def forward(
        self,
        pose_parameters: torch.Tensor,
        scaling_parameters: torch.Tensor,
        blend_parameters: torch.Tensor,
        global_pose_parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters] or [num_scaling_parameters,]
            blend_parameters: [B, num_blend_parameters] or [num_blend_parameters,]
            global_pose_parameters (optional): [B, 7], (tx, ty, tz, qx, qy, qz, qw)
        Returns:
            vertices: [B, num_vertices, 3]
            global_skel_states: [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw)
        """

        if scaling_parameters.ndim == 1:
            scaling_parameters = scaling_parameters[None, ...].expand(
                pose_parameters.shape[0], -1
            )
        if blend_parameters.ndim == 1:
            blend_parameters = blend_parameters[None, ...].expand(
                pose_parameters.shape[0], -1
            )

        # Compute vertices in rest pose
        rest_vertices_cm = self.rest_vertices[None, ...] + self.blend_shape_model(
            blend_parameters
        )  # [B, num_vertices, 3]

        # Compute joint parameters (local) and skeleton state (global)
        global_skel_states_cm, joint_parameters_cm = self.kinematics_model(
            pose_parameters, scaling_parameters
        )  # [B, num_joints, 7], (tx, ty, tz, qx, qy, qz, qw), [B, num_joints * 6]

        # Apply pose correctives
        rest_vertices_cm = rest_vertices_cm + self.pose_corrective_model(
            joint_parameters_cm
        )

        # Compute vertices
        vertices_cm = self.linear_blend_skinning(
            global_skel_states_cm, rest_vertices_cm
        )

        if self.hand_scaling_parameter_index is not None:
            # Factor the original log2 wrist scale out of the SE3 finger chain.
            # Forearm influences at the cut boundary remain unscaled.
            # exp2 can use PyTorch's NVRTC/Jiterator path, which rejects the
            # B300 architecture with the runtime compiler in this deployment.
            # Keep the same log2 scale on-device using ordinary real-valued
            # multiply/exp kernels; force_eager alone does not bypass Jiterator.
            hand_scale = torch.exp(
                scaling_parameters[:, self.hand_scaling_parameter_index] * math.log(2.0)
            )[:, None, None]
            vertices_cm = vertices_cm * hand_scale + (
                rest_vertices_cm
                * (1.0 - self.hand_scaling_weights[None, :, None])
                * (1.0 - hand_scale)
            )
            global_skel_states_cm = torch.cat(
                [
                    global_skel_states_cm[..., :3] * hand_scale,
                    global_skel_states_cm[..., 3:],
                ],
                dim=-1,
            )

        if global_pose_parameters is not None:
            global_pose_parameters_cm = torch.cat(
                [global_pose_parameters[:, :3] * 100.0, global_pose_parameters[:, 3:]],
                dim=-1,
            )  # [B, num_joints, 7], m to cm
            global_pose_cm = pp.SE3(global_pose_parameters_cm[:, None, ...])
            global_skel_states_cm = (
                global_pose_cm @ pp.SE3(global_skel_states_cm)
            ).tensor()
            vertices_cm = SE3ActFunction.apply(
                global_pose_cm.tensor().expand(*vertices_cm.shape[:-1], 7), vertices_cm
            )

        vertices = vertices_cm / 100.0  # cm to m
        global_skel_states = torch.cat(
            [global_skel_states_cm[..., :3] / 100.0, global_skel_states_cm[..., 3:]],
            dim=-1,
        )  # [B, num_joints, 7], cm to m

        return vertices, global_skel_states


def load_identity_params(
    identity_params_file: Path, device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    states = torch.load(identity_params_file, map_location=device, weights_only=True)
    scaling_params = states["scaling_params"].to(device=device, dtype=dtype)
    blend_params = states["blend_params"].to(device=device, dtype=dtype)

    return scaling_params, blend_params
