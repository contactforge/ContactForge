from itertools import zip_longest

import torch


def lanes(learners, count):
    scenes = {}
    for learner in learners:
        env = learner.env
        scenes.setdefault(env.mdp.physics_signature, []).append(learner)
    queues = [[] for _ in range(count)]
    for scene in sorted(scenes.values(), key=len, reverse=True):
        min(queues, key=len).extend(scene)
    return queues


@torch.no_grad()
def collect(learners, steps, count=2):
    from contactforge.utils.warp_graph import _Workspace

    if count != 2 or any(
        r.env.backend != 'warp' or r._bridged or r.mdp.collision is not None for r in learners
    ):
        raise ValueError('Two-lane collection requires Warp, shared device and signed contact')
    queues = lanes(learners, count)
    if not queues[1]:
        for learner in learners:
            learner.collect(steps)
        return
    device = learners[0].device
    current = torch.cuda.current_stream(device)

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    wp = learners[0].env.wp
    streams = [learners[0].env.torch_stream, torch.cuda.Stream(device=device)]
    workspaces = [learners[0].env.warp_workspace, _Workspace(wp, str(device), size_classes=True)]
    saved = []
    try:
        for lane, queue in enumerate(queues):
            streams[lane].wait_stream(current)
            for learner in queue:
                env = learner.env
                saved.append(
                    (
                        env,
                        env.torch_stream,
                        env.stream,
                        env.warp_workspace,
                        env.step_graphs,
                        env.reset_graph,
                        env.graph,
                    )
                )
                if lane:
                    env.torch_stream = streams[lane]
                    env.stream = wp.stream_from_torch(streams[lane])
                    env.warp_workspace = workspaces[lane]
                    env.step_graphs, env.reset_graph, env.graph = {}, None, None
        for pair in zip_longest(*queues):
            for _ in range(steps):
                pending, finished = [], []
                for lane, learner in enumerate(pair):
                    if learner is None:
                        continue
                    with torch.cuda.stream(streams[lane]):
                        action = learner.collection_action()
                        pending.append((lane, learner, learner.env.begin_step(action)))

                for lane, learner, token in pending:
                    with torch.cuda.stream(streams[lane]):
                        finished.append((lane, learner, learner.env.finish_step(*token)))
                for lane, learner, result in finished:
                    current.wait_stream(streams[lane])

                    learner.record_collection(result)
                for stream in streams:
                    stream.wait_stream(current)
    finally:
        torch.cuda.synchronize(device)
        for env, torch_stream, stream, workspace, graphs, reset_graph, graph in saved:
            env.torch_stream, env.stream, env.warp_workspace = torch_stream, stream, workspace
            env.step_graphs, env.reset_graph, env.graph = graphs, reset_graph, graph

        workspaces[1].buffers.clear()
        workspaces[1].free.clear()
