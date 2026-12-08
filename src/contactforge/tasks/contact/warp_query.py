from contextlib import nullcontext

import numpy as np
import torch
import warp as wp
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import gjk

wp.set_module_options({"enable_backward": False})


@wp.kernel
def query_gaps(
    positions: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.mat33],
    active: wp.array2d[wp.int32],
    pairs: wp.array[wp.vec2i],
    regions: wp.array[int],
    dataid: wp.array[int],
    vertadr: wp.array[int],
    vertnum: wp.array[int],
    graphadr: wp.array[int],
    vertices: wp.array[wp.vec3],
    graph: wp.array[int],
    distances: wp.array2d[float],
    points: wp.array3d[wp.vec3],
):
    world, pair = wp.tid()
    distances[world, pair] = 0.0
    if active[world, regions[pair]] == 0:
        return
    g1, g2 = pairs[pair][0], pairs[pair][1]
    a, b = Geom(), Geom()
    a.pos = positions[world, g1]
    b.pos = positions[world, g2]
    a.rot = rotations[world, g1]
    b.rot = rotations[world, g2]
    m1, m2 = dataid[g1], dataid[g2]
    a.vertadr = vertadr[m1]
    b.vertadr = vertadr[m2]
    a.vertnum = vertnum[m1]
    b.vertnum = vertnum[m2]
    a.graphadr = graphadr[m1]
    b.graphadr = graphadr[m2]
    a.vert = vertices
    b.vert = vertices
    a.graph = graph
    b.graph = graph
    a.index = -1
    b.index = -1
    result = gjk(1e-7, 100, a, b, a.pos, b.pos, 7, 7, 1e30, True)
    distances[world, pair] = wp.max(0.0, result.dist)
    points[world, pair, 0] = result.x1
    points[world, pair, 1] = result.x2


class GapQuery:
    def __init__(self, model, pairs, regions, device):
        wp.init()
        self.device = str(device)
        self.count = len(pairs)
        self.arrays = [
            wp.array(np.asarray(pairs, dtype=np.int32), dtype=wp.vec2i, device=self.device),
            wp.array(np.asarray(regions, dtype=np.int32), dtype=int, device=self.device),
        ]
        for name, dtype in (
            ("geom_dataid", int),
            ("mesh_vertadr", int),
            ("mesh_vertnum", int),
            ("mesh_graphadr", int),
            ("mesh_vert", wp.vec3),
            ("mesh_graph", int),
        ):
            self.arrays.append(
                wp.array(getattr(model, name).copy(), dtype=dtype, device=self.device)
            )

    @torch.compiler.disable
    def __call__(self, positions, rotations, active):
        positions, rotations = positions.contiguous(), rotations.contiguous()
        active = active.to(dtype=torch.int32).contiguous()
        distances = positions.new_zeros((len(positions), self.count))
        points = positions.new_zeros((len(positions), self.count, 2, 3))
        scope = (
            wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(positions.device)))
            if positions.is_cuda
            else nullcontext()
        )
        with scope:
            wp.launch(
                query_gaps,
                dim=(len(positions), self.count),
                inputs=[
                    wp.from_torch(positions, dtype=wp.vec3),
                    wp.from_torch(rotations, dtype=wp.mat33),
                    wp.from_torch(active, dtype=wp.int32),
                    *self.arrays,
                    wp.from_torch(distances),
                    wp.from_torch(points, dtype=wp.vec3),
                ],
                device=self.device,
            )
        return distances, points
