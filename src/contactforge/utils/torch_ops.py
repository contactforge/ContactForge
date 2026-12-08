import torch


def configure_compilation():
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)


def geometry_matmul(left, right):
    if torch.compiler.is_compiling():
        return (left.unsqueeze(-1) * right.unsqueeze(-3)).sum(-2)
    return left @ right


def scalar_sum(values):
    if not values:
        return 0.0

    return torch.stack([value.detach().reshape(()) for value in values]).sum(dtype=torch.float64)


def scalar_mean(values):
    return scalar_sum(values) / max(len(values), 1)


def scalars_to_host(metrics):
    result = dict(metrics)
    groups = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            groups.setdefault(value.device, []).append((key, value))
    for items in groups.values():
        packed = torch.stack([value.detach().reshape(()).to(torch.float64) for _, value in items])
        for (key, _), value in zip(items, packed.cpu().tolist()):
            result[key] = value
    return result


@torch.no_grad()
def clip_grad_norm(parameters, max_norm):
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return torch.tensor(0.0, dtype=torch.float64)

    norm = torch.stack([g.to(torch.float64).norm() for g in gradients]).norm()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for gradient in gradients:
        gradient.mul_(scale.to(gradient.dtype))
    return norm
