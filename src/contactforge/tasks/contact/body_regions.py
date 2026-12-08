import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from contactforge.utils.geometry import quat_to_mat

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
REGIONS = tuple(f"{finger}_{segment}" for finger in FINGERS for segment in (1, 2, 3))


def export_contact_labels(source, data_dir):
    source, data_dir = Path(source), Path(data_dir)
    with np.load(source) as labels, np.load(data_dir / "reference.npz") as reference:
        assert labels["names"].tolist() == list(REGIONS)
        np.testing.assert_array_equal(labels["frame_indices"], reference["frame_indices"])
        distance = labels["distance"].copy()
        positive = labels["contact"].astype(bool) & np.isfinite(distance) & (distance <= 0.003)
        np.savez_compressed(
            data_dir / "contact_labels.npz",
            names=labels["names"],
            contact=positive,
            raw_contact=labels["contact"],
            distance=distance,
            frame_indices=labels["frame_indices"],
        )
    report = {
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "export_sha256": hashlib.sha256((data_dir / "contact_labels.npz").read_bytes()).hexdigest(),
        "positive_rule": "MHR contact label AND finite surface distance <= 0.003 m",
        "negative_supervision": False,
        "frames": len(positive),
        "frames_with_positive": int(positive.any(-1).sum()),
        "positive_frames_by_region": dict(zip(REGIONS, positive.sum(0).tolist())),
    }
    (data_dir / "contact_labels.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def region_geoms(model, hand):
    regions = hand.values["contact_bodies"]
    if regions is None:
        raise ValueError("body15 contact requires contact_bodies in the hand configuration")
    groups = []
    for names in regions:
        bodies = {model.body(name).id for name in names}
        geoms = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] in bodies
            and (model.geom(g).name or "").startswith(hand.values["hand_collision_prefix"])
        ]
        assert geoms, names
        groups.append(geoms)
    return groups


class ContactGaps:
    names = REGIONS
    label_filename = "contact_labels"

    def __init__(self, model, device, batch_size=160, hand=None):
        assert hand is not None, "A hand configuration is required"
        self.model, self.device, self.batch_size = model, torch.device(device), batch_size
        self.groups = region_geoms(model, hand)
        objects = [
            g
            for g in range(model.ngeom)
            if (model.geom(g).name or "").startswith(hand.values["object_collision_prefix"])
            and (model.geom(g).name or "").rsplit("_", 1)[-1].isdigit()
        ]
        assert objects
        self.pairs = [(g, o) for group in self.groups for g in group for o in objects]
        self.regions = [i for i, group in enumerate(self.groups) for _ in group for _ in objects]
        assert all(
            model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for pair in self.pairs for g in pair
        )
        self.body_ids = torch.tensor(model.geom_bodyid.copy(), device=device, dtype=torch.long)
        self.geom_p = torch.tensor(model.geom_pos.copy(), device=device, dtype=torch.float32)
        self.geom_r = quat_to_mat(
            torch.tensor(model.geom_quat.copy(), device=device, dtype=torch.float32)
        )
        self.pair_ids = torch.tensor(self.pairs, device=device, dtype=torch.long)
        self.region_ids = torch.tensor(self.regions, device=device, dtype=torch.long)
        region_pairs = [np.flatnonzero(np.asarray(self.regions) == i).tolist() for i in range(15)]
        width = max(map(len, region_pairs))
        self.region_pairs = torch.tensor(
            [ids + [ids[0]] * (width - len(ids)) for ids in region_pairs], device=device
        )
        self.gpu = None

    @torch.no_grad()
    def query(self, q, p, r, positions, rotations, active):
        from contactforge.tasks.contact.warp_query import GapQuery

        if self.gpu is None:
            self.gpu = GapQuery(self.model, self.pairs, self.regions, self.device)
        body_r = rotations[:, self.body_ids]
        geom_r = body_r @ self.geom_r
        geom_p = positions[:, self.body_ids] + (body_r @ self.geom_p[..., None]).squeeze(-1)
        return self.gpu(geom_p, geom_r, active)

    def gaps(self, state, kin, active):
        p, r, _, _, q, _, _ = state
        shape = q.shape[:-1]
        q, p, r = q.reshape(-1, q.shape[-1]), p.reshape(-1, 3), r.reshape(-1, 3, 3)
        active = active.reshape(-1, 15)
        output = []
        for start in range(0, len(q), self.batch_size):
            qc, pc, rc = (
                q[start : start + self.batch_size],
                p[start : start + self.batch_size],
                r[start : start + self.batch_size],
            )
            positions, rotations = kin(qc)
            positions = torch.cat((positions, pc[:, None]), 1)
            rotations = torch.cat((rotations, rc[:, None]), 1)
            distances, witnesses = self.query(
                qc, pc, rc, positions, rotations, active[start : start + self.batch_size]
            )
            nearest = distances[:, self.region_pairs].argmin(-1)
            selected = (
                self.region_pairs[None]
                .expand(len(qc), -1, -1)
                .gather(-1, nearest[..., None])
                .squeeze(-1)
            )
            worlds = torch.arange(len(qc), device=self.device)[:, None]
            gap = distances[worlds, selected]
            if torch.is_grad_enabled() and (
                qc.requires_grad or pc.requires_grad or rc.requires_grad
            ):
                points = witnesses[worlds, selected]
                bodies = self.body_ids[self.pair_ids[selected]]
                bp = positions[worlds[..., None], bodies]
                br = rotations[worlds[..., None], bodies]
                local = (br.detach().transpose(-1, -2) @ (points - bp.detach())[..., None]).squeeze(
                    -1
                )
                moving = bp + (br @ local[..., None]).squeeze(-1)
                normal = torch.nn.functional.normalize(
                    points[..., 1, :] - points[..., 0, :], dim=-1
                )
                normal = normal * (gap > 1e-7)[..., None]
                separation = ((moving[..., 1, :] - moving[..., 0, :]) * normal).sum(-1)
                gap = gap + (separation - separation.detach())
            output.append(gap)
        return torch.cat(output).reshape(*shape, 15)
