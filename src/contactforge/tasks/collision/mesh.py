import os

import mujoco
import numpy as np
import torch

from contactforge.utils.geometry import mat_to_quat


def collision_query_size(state_count, requested=0):
    if state_count < 1 or requested < 0:
        raise ValueError("state_count must be positive and collision_batch_size nonnegative")
    return min(state_count, requested or 4096)


class PenCollision:
    groups = ("hand_pen", "hand_self", "hand_table", "pen_table")

    def __init__(
        self, model, device, batch_size=0, ignore_wrist_table_penetration=False, hand=None
    ):
        assert hand is not None, "A hand configuration is required"
        self.model, self.device = model, torch.device(device)
        if batch_size < 0:
            raise ValueError("collision_batch_size must be nonnegative")
        self.batch_size = batch_size
        self._warp_contexts = {}

        self.compact_contacts = os.environ.get("PENLAB_COMPACT_CONTACTS") == "1"
        self.object_id = model.body(hand.values["object_body"]).id
        self.num_objects = int((model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).sum())
        if self.num_objects > 1:
            self.groups = (*self.groups, "object_object")
        self.num_groups = len(self.groups)
        self.body_ids = torch.tensor(model.geom_bodyid.copy(), device=device, dtype=torch.long)
        kind = np.full(model.ngeom, -1, dtype=np.int64)
        for g in range(model.ngeom):
            name = model.geom(g).name or ""
            if name.startswith(hand.values["hand_collision_prefix"]):
                kind[g] = 0
            elif name.startswith(hand.values["object_collision_prefix"]) and "visual" not in name:
                kind[g] = 1
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                kind[g] = 2
        pair_group = np.full((model.ngeom, model.ngeom), -1, dtype=np.int64)
        for a in range(model.ngeom):
            for b in range(model.ngeom):
                pair = tuple(sorted((kind[a], kind[b])))
                pairs = ((0, 1), (0, 0), (0, 2), (1, 2)) + (
                    ((1, 1),) if self.num_objects > 1 else ()
                )
                if pair in pairs and (
                    pair != (1, 1) or model.geom_bodyid[a] != model.geom_bodyid[b]
                ):
                    pair_group[a, b] = pairs.index(pair)
        if ignore_wrist_table_penetration:
            wrist_names = set(hand.values["wrist_collision_geoms"])
            for a in range(model.ngeom):
                if model.geom(a).name in wrist_names:
                    for b in np.flatnonzero(kind == 2):
                        pair_group[a, b] = pair_group[b, a] = -1
        self.pair_group = torch.tensor(pair_group, device=device)
        self.data = mujoco.MjData(model) if self.device.type == "cpu" else None
        self.warp_data = None
        self.graph = None
        self.use_cuda_graph = os.environ.get("PENLAB_DISABLE_CUDA_GRAPH") != "1"

    def _init_warp(self, nworld):
        import mujoco_warp as mjw
        import warp as wp

        self.wp, self.mjw = wp, mjw
        wp.init()
        if not hasattr(self, "torch_stream"):
            self.torch_stream = torch.cuda.Stream(device=self.device)
        if not hasattr(self, "stream"):
            self.stream = wp.stream_from_torch(self.torch_stream)

        with wp.ScopedDevice(str(self.device)):
            if not hasattr(self, "warp_model"):
                self.warp_model = mjw.put_model(self.model)
            self.warp_data = mjw.put_data(
                self.model,
                mujoco.MjData(self.model),
                nworld=nworld,
                nconmax=256,
                njmax=1,
                nccdmax=128,
            )
        if not self.compact_contacts:
            self.warp_groups = wp.from_torch(self.pair_group)
            dense_depth = wp.zeros(
                nworld * self.num_groups, dtype=wp.float32, device=str(self.device)
            )
            dense_selected = wp.empty(
                nworld * self.num_groups, dtype=wp.int32, device=str(self.device)
            )
        else:
            dense_depth = dense_selected = None
        self._warp_contexts[nworld] = [
            self.warp_data,
            None,
            torch.arange(self.warp_data.naconmax, device=self.device),
            dense_depth,
            dense_selected,
        ]

    @torch.no_grad()
    def _contacts(self, qpos):
        if self.device.type == "cpu":
            worlds, geoms, points, normals, distances = [], [], [], [], []
            for i, pose in enumerate(qpos.numpy()):
                self.data.qpos[:] = pose
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_collision(self.model, self.data)
                for c in self.data.contact:
                    if c.dist < 0:
                        worlds.append(i)
                        geoms.append(c.geom.copy())
                        points.append(c.pos.copy())
                        normals.append(c.frame[:3].copy())
                        distances.append(c.dist)
            return (
                torch.tensor(worlds, dtype=torch.long),
                torch.tensor(np.asarray(geoms).reshape(-1, 2), dtype=torch.long),
                torch.tensor(np.asarray(points).reshape(-1, 3), dtype=qpos.dtype),
                torch.tensor(np.asarray(normals).reshape(-1, 3), dtype=qpos.dtype),
                torch.tensor(distances, dtype=qpos.dtype),
            )
        nworld = collision_query_size(len(qpos), self.batch_size)
        if nworld not in self._warp_contexts:
            self._init_warp(nworld)
        context = self._warp_contexts[nworld]
        self.warp_data, self.graph, contact_ids, dense_depth, dense_selected = context
        wp, mjw, d = self.wp, self.mjw, self.warp_data
        current_stream = torch.cuda.current_stream(self.device)
        self.torch_stream.wait_stream(current_stream)
        stream = self.stream
        with torch.cuda.stream(self.torch_stream), wp.ScopedStream(stream):
            poses = wp.to_torch(d.qpos)
            poses[: len(qpos)].copy_(qpos)
            poses[len(qpos) :].copy_(qpos[:1].expand(nworld - len(qpos), -1))

            def query():
                mjw.kinematics(self.warp_model, d)
                mjw.collision(self.warp_model, d)
                if not self.compact_contacts:
                    from contactforge.tasks.collision.reduction import (
                        deepest_contacts,
                        first_deepest_witness,
                    )

                    dense_depth.zero_()
                    dense_selected.fill_(d.naconmax)
                    inputs = [
                        d.nacon,
                        d.contact.worldid,
                        d.contact.geom,
                        d.contact.dist,
                        self.warp_groups,
                        nworld,
                        self.num_groups,
                        dense_depth,
                    ]
                    wp.launch(deepest_contacts, dim=d.naconmax, inputs=inputs)
                    wp.launch(
                        first_deepest_witness, dim=d.naconmax, inputs=[*inputs, dense_selected]
                    )

            if self.use_cuda_graph:
                if self.graph is None:
                    from contactforge.utils.warp_graph import WarpGraph

                    self.graph = WarpGraph(
                        wp, str(self.device), stream, workspace=getattr(self, "workspace", None)
                    )
                    context[1] = self.graph

                self.graph.run(query)
            else:
                query()
            torch._assert_async(
                wp.to_torch(d.nacon)[0] <= d.naconmax, "Collision reward contact capacity exceeded"
            )
            from mujoco_warp._src.types import OverflowType

            torch._assert_async(
                ((wp.to_torch(d.overflow) & ~int(OverflowType.EPA_HORIZON)) == 0).all(),
                "Collision reward query capacity exceeded",
            )
            if not self.compact_contacts:
                selected = wp.to_torch(dense_selected).long()
                active = selected < d.naconmax
                selected = selected.clamp(max=d.naconmax - 1)

                geom = torch.where(active[:, None], wp.to_torch(d.contact.geom)[selected], 0)
                point = torch.where(active[:, None], wp.to_torch(d.contact.pos)[selected], 0)
                normal = torch.where(active[:, None], wp.to_torch(d.contact.frame)[selected, 0], 0)
                result = (wp.to_torch(dense_depth).clone(), geom.long(), point, normal)
            else:
                count = wp.to_torch(d.nacon)[0]
                world, dist = wp.to_torch(d.contact.worldid), wp.to_torch(d.contact.dist)
                mask = (contact_ids < count) & (world < len(qpos)) & (dist < 0)
                ids = torch.nonzero(mask).squeeze(-1)
                result = (
                    world[ids].long(),
                    wp.to_torch(d.contact.geom)[ids].long(),
                    wp.to_torch(d.contact.pos)[ids],
                    wp.to_torch(d.contact.frame)[ids, 0],
                    dist[ids],
                )
        current_stream.wait_stream(self.torch_stream)
        for tensor in result:
            tensor.record_stream(current_stream)
        return result

    @torch.compiler.disable
    def depths(self, state, kin, poses=None):
        p, r, _, _, q, _, _ = state
        shape = q.shape[:-1]
        q, p, r = (
            q.reshape(-1, q.shape[-1]),
            p.reshape(-1, self.num_objects, 3),
            r.reshape(-1, self.num_objects, 3, 3),
        )
        result, slots, all_worlds, all_bodies, all_points, all_normals = [], [], [], [], [], []
        needs_grad = torch.is_grad_enabled() and (
            q.requires_grad or p.requires_grad or r.requires_grad
        )

        batch_size = collision_query_size(len(q), self.batch_size)
        with torch.no_grad():
            all_poses = (
                torch.cat((q, torch.cat((p, mat_to_quat(r)), -1).flatten(-2)), -1).float()
                if self.device.type == "cuda" and not self.compact_contacts
                else None
            )
            for offset in range(0, len(q), batch_size):
                qc, pc, rc = (
                    q[offset : offset + batch_size],
                    p[offset : offset + batch_size],
                    r[offset : offset + batch_size],
                )
                pose = (
                    all_poses[offset : offset + batch_size]
                    if all_poses is not None
                    else torch.cat(
                        (qc, torch.cat((pc, mat_to_quat(rc)), -1).flatten(-2)), -1
                    ).float()
                )
                if self.device.type == "cuda" and not self.compact_contacts:
                    depth, geom, point, normal = self._contacts(pose)
                    result.append(depth.to(q.dtype))
                    if needs_grad:
                        active_slots = torch.arange(len(qc) * self.num_groups, device=q.device)
                        slots.append(active_slots + offset * self.num_groups)
                        all_worlds.append(active_slots // self.num_groups + offset)
                        all_bodies.append(self.body_ids[geom])
                        all_points.append(point)
                        all_normals.append(normal)
                    continue
                world, geom, point, normal, distance = self._contacts(pose)
                group = self.pair_group[geom[:, 0], geom[:, 1]]
                valid = torch.nonzero(group >= 0).squeeze(-1)
                world, geom, point, normal, distance, group = (
                    v[valid] for v in (world, geom, point, normal, distance, group)
                )
                slot = world * self.num_groups + group
                depths = q.new_zeros(len(qc) * self.num_groups)
                depths.scatter_reduce_(0, slot, -distance.to(q.dtype), reduce="amax")
                if needs_grad:
                    ids = torch.arange(len(slot), device=q.device)
                    sentinel = len(slot)
                    candidates = torch.where(-distance == depths[slot], ids, sentinel)
                    chosen = torch.full(
                        (len(qc) * self.num_groups,), sentinel, device=q.device, dtype=torch.long
                    )
                    chosen.scatter_reduce_(0, slot, candidates, reduce="amin")
                    active = torch.nonzero(chosen < sentinel).squeeze(-1)
                    selected = chosen[active]
                    slots.append(active + offset * self.num_groups)
                    all_worlds.append(world[selected] + offset)
                    all_bodies.append(self.body_ids[geom[selected]])
                    all_points.append(point[selected])
                    all_normals.append(normal[selected])
                result.append(depths)
        depths = torch.cat(result)
        if needs_grad:
            positions, rotations = kin(q) if poses is None else poses
            positions = torch.cat((positions.reshape(len(q), -1, 3), p), 1)
            rotations = torch.cat((rotations.reshape(len(q), -1, 3, 3), r), 1)
            worlds, bodies = torch.cat(all_worlds), torch.cat(all_bodies)
            points, normals = torch.cat(all_points), torch.cat(all_normals)
            body_p = positions[worlds[:, None], bodies]
            body_r = rotations[worlds[:, None], bodies]
            local = (
                body_r.detach().transpose(-1, -2) @ (points[:, None] - body_p.detach())[..., None]
            ).squeeze(-1)
            witnesses = body_p + (body_r @ local[..., None]).squeeze(-1)
            separation = ((witnesses[:, 1] - witnesses[:, 0]) * normals).sum(-1)
            depths = depths.index_add(0, torch.cat(slots), separation.detach() - separation)
        return depths.reshape(*shape, self.num_groups)
