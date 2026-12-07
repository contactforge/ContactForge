import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def deepest_contacts(
    count: wp.array(dtype=wp.int32),
    worlds: wp.array(dtype=wp.int32),
    geoms: wp.array(dtype=wp.vec2i),
    distances: wp.array(dtype=wp.float32),
    groups: wp.array2d(dtype=wp.int64),
    nworld: int,
    num_groups: int,
    depths: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    world = worlds[i]
    if world < 0 or world >= nworld or distances[i] >= 0.0:
        return
    geom = geoms[i]
    group = int(groups[geom[0], geom[1]])
    if group >= 0:
        wp.atomic_max(depths, world * num_groups + group, -distances[i])


@wp.kernel
def first_deepest_witness(
    count: wp.array(dtype=wp.int32),
    worlds: wp.array(dtype=wp.int32),
    geoms: wp.array(dtype=wp.vec2i),
    distances: wp.array(dtype=wp.float32),
    groups: wp.array2d(dtype=wp.int64),
    nworld: int,
    num_groups: int,
    depths: wp.array(dtype=wp.float32),
    selected: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    world = worlds[i]
    if world < 0 or world >= nworld or distances[i] >= 0.0:
        return
    geom = geoms[i]
    group = int(groups[geom[0], geom[1]])
    if group >= 0:
        slot = world * num_groups + group
        if -distances[i] == depths[slot]:
            wp.atomic_min(selected, slot, i)
