from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import warp as wp

from contactforge.utils.geometry import quat_to_mat

from contactforge.tasks.contact.state import NAMES


wp.set_module_options({"enable_backward": False})


def swing_vectors(vectors, reference_axis, axis):
    cross = torch.linalg.cross(reference_axis, axis)
    cosine = (reference_axis * axis).sum(-1)
    k = cross[..., None, :].expand_as(vectors)
    first = torch.linalg.cross(k, vectors)
    regular = (
        vectors
        + first
        + torch.linalg.cross(k, first) / (1 + cosine).clamp_min(1e-6)[..., None, None]
    )

    basis = torch.nn.functional.one_hot(reference_axis.abs().argmin(-1), 3).to(vectors)
    turn = torch.nn.functional.normalize(torch.linalg.cross(reference_axis, basis), dim=-1)
    turn = turn[..., None, :]
    opposite = 2 * turn * (turn * vectors).sum(-1, keepdim=True) - vectors
    return torch.where((cosine < -1 + 1e-5)[..., None, None], opposite, regular)


@wp.kernel
def query_patches(
    positions: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.mat33],
    targets: wp.array2d[wp.vec3],
    active: wp.array2d[wp.int32],
    groups: wp.array2d[wp.int32],
    geoms: wp.array[wp.int32],
    meshes: wp.array[wp.uint64],
    cutoff: float,
    selected: wp.array2d[wp.int32],
    witnesses: wp.array2d[wp.vec3],
):
    world, region = wp.tid()
    selected[world, region] = -1
    witnesses[world, region] = wp.vec3(0.0)
    if active[world, region] == 0:
        return
    best = cutoff
    for j in range(groups.shape[1]):
        patch = groups[region, j]
        if patch >= 0:
            geom = geoms[patch]
            point = wp.transpose(rotations[world, geom]) * (
                targets[world, region] - positions[world, geom]
            )
            query = wp.mesh_query_point(meshes[patch], point, cutoff)
            if query.result:
                closest = wp.mesh_eval_position(meshes[patch], query.face, query.u, query.v)
                distance = wp.length(point - closest)
                if distance < best:
                    best = distance
                    selected[world, region] = geom
                    witnesses[world, region] = closest


class SemanticContact:
    names = NAMES
    label_filename = "contact_labels20"

    def __init__(self, model, data_dir, device, batch_size=0):
        self.model, self.device = model, torch.device(device)
        self.batch_size = batch_size
        self.body_ids = torch.tensor(model.geom_bodyid.copy(), device=device, dtype=torch.long)
        self.geom_p = torch.tensor(model.geom_pos.copy(), device=device, dtype=torch.float32)
        self.geom_r = quat_to_mat(
            torch.tensor(model.geom_quat.copy(), device=device, dtype=torch.float32)
        )
        wp.init()
        with np.load(Path(data_dir) / "semantic_surfaces20.npz") as archive:
            assert archive["names"].tolist() == list(NAMES)
            geoms = [model.geom(name).id for name in archive["geom_names"].tolist()]
            group_ids = archive["groups"]
            self.groups = [sorted({geoms[p] for p in group if p >= 0}) for group in group_ids]
            self.mesh_refs = []
            for i in range(len(geoms)):
                self.mesh_refs.append(
                    wp.Mesh(
                        points=wp.array(
                            archive[f"vertices_{i}"], dtype=wp.vec3, device=str(device)
                        ),
                        indices=wp.array(
                            archive[f"faces_{i}"].ravel(), dtype=int, device=str(device)
                        ),
                    )
                )
        self.patch_groups = wp.array(group_ids, dtype=int, device=str(device))
        self.patch_geoms = wp.array(geoms, dtype=int, device=str(device))
        self.patch_meshes = wp.array(
            [mesh.id for mesh in self.mesh_refs], dtype=wp.uint64, device=str(device)
        )

    @torch.compiler.disable
    @torch.no_grad()
    def query(self, positions, rotations, targets, active, cutoff):
        positions, rotations, targets = (
            x.detach().contiguous() for x in (positions, rotations, targets)
        )
        active = active.to(torch.int32).contiguous()
        selected = torch.zeros(active.shape, dtype=torch.int32, device=self.device)
        witnesses = torch.zeros_like(targets)
        scope = (
            wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))
            if self.device.type == "cuda"
            else nullcontext()
        )
        with scope:
            wp.launch(
                query_patches,
                dim=tuple(active.shape),
                inputs=[
                    wp.from_torch(positions, dtype=wp.vec3),
                    wp.from_torch(rotations, dtype=wp.mat33),
                    wp.from_torch(targets, dtype=wp.vec3),
                    wp.from_torch(active),
                    self.patch_groups,
                    self.patch_geoms,
                    self.patch_meshes,
                    cutoff,
                ],
                outputs=[wp.from_torch(selected), wp.from_torch(witnesses, dtype=wp.vec3)],
                device=str(self.device),
            )
        return selected.long(), witnesses

    def gaps(self, state, kin, active, targets, cutoff, poses=None):
        q = state[4]
        shape = q.shape[:-1]
        q, active, targets = (
            q.reshape(-1, q.shape[-1]),
            active.reshape(-1, 20),
            targets.reshape(-1, 20, 3),
        )
        p, r = kin(q) if poses is None else poses
        p = torch.cat((p.reshape(len(q), -1, 3), state[0].reshape(-1, 1, 3)), 1)
        r = torch.cat((r.reshape(len(q), -1, 3, 3), state[1].reshape(-1, 1, 3, 3)), 1)
        selections, locals_ = [], []

        with torch.no_grad():
            batch_size = self.batch_size or len(q)
            for start in range(0, len(q), batch_size):
                part = slice(start, start + batch_size)
                br = r[part, self.body_ids]
                gp = p[part, self.body_ids] + (br @ self.geom_p[..., None]).squeeze(-1)
                gr = br @ self.geom_r
                selected, local = self.query(gp, gr, targets[part], active[part], cutoff)
                selections.append(selected)
                locals_.append(local)
        selected, local = torch.cat(selections), torch.cat(locals_)
        found = selected >= 0
        selected = selected.clamp_min(0)
        world = torch.arange(len(q), device=self.device)[:, None]
        body = self.body_ids[selected]
        br = r[world, body]
        gp = p[world, body] + (br @ self.geom_p[selected, ..., None]).squeeze(-1)
        gr = br @ self.geom_r[selected]
        witness = gp + (gr @ local[..., None]).squeeze(-1)
        distance = torch.linalg.vector_norm(targets - witness, dim=-1)

        distance = torch.where(found, distance.clamp_max(cutoff), cutoff)
        return torch.where(active, distance, 0.0).reshape(*shape, 20)
