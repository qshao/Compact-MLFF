"""Development-only channel activity and causal ablations on validation data."""

import torch

from train_study import residuals


def audit(model, rows):
    outputs = {}
    handles = []
    mixture = model.blocks[0] if model.name == "moe" else None

    def observe(name, module):
        outputs[name] = []
        handles.append(
            module.register_forward_hook(
                lambda _, args, y: outputs[name].append(y.detach())
            )
        )

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.SiLU):
            observe(name, module)
    if mixture is not None:
        observe("routing", mixture.router)

    def errors():
        return torch.stack(
            [residuals(model, row, False, False)[1].detach() for row in rows]
        )

    try:
        base = errors()
    finally:
        for hook in handles:
            hook.remove()
    z = torch.cat([row[2] for row in rows])
    record = {"frames": len(rows), "channels": {}}
    for name, values in outputs.items():
        y = torch.cat(values)
        by_species = [y[z == k] for k in (0, 1)]
        std = torch.stack([t.std(0, unbiased=False) for t in by_species])
        record["channels"][name] = {
            "std_H": std[0].tolist(),
            "std_O": std[1].tolist(),
            "quiet_both": int((std.amax(0) < 1e-4).sum()),
            "width": y.shape[1],
        }
        if name == "routing":
            record["routing"] = {
                "mean": y.mean(0).tolist(),
                "by_species": [t.mean(0).tolist() for t in by_species],
                "top_fraction": torch.nn.functional.one_hot(y.argmax(1), 4)
                .double()
                .mean(0)
                .tolist(),
                "effective_experts": float(
                    (-(y * y.clamp_min(1e-30).log()).sum(1).mean()).exp()
                ),
            }
    record["base_force_rmse"] = float(base.square().mean().sqrt())
    record["ablation"] = {}

    def ablate(name, module, transform):
        hook = module.register_forward_hook(lambda _, args, y: transform(y))
        try:
            f = errors()
        finally:
            hook.remove()
        record["ablation"][name] = {
            "force_rmse": float(f.square().mean().sqrt()),
            "force_change": float((base - f).square().mean().sqrt()),
        }

    # Perturb matched groups to test whether low variance implies dispensability.
    stats = record["channels"]["encoder.1"]
    order = (
        base.new_tensor(stats["std_H"]) + base.new_tensor(stats["std_O"])
    ).argsort()
    count = max(1, len(order) // 10)
    for label, ids in (("low", order[:count]), ("high", order[-count:])):
        keep = base.new_ones(len(order))
        keep[ids] = 0
        ablate(f"encoder_{label}", model.encoder[1], lambda y, keep=keep: y * keep)
    if mixture is not None:
        ablate("uniform", mixture.router, lambda y: torch.full_like(y, 0.25))
        for idx in range(4):
            mask = base.new_ones(4)
            mask[idx] = 0

            def omit(weights, mask=mask):
                # Renormalize in log space so even highly peaked gates remain finite.
                return (
                    weights.clamp_min(1e-300).log().masked_fill(mask == 0, -torch.inf)
                ).softmax(-1)

            ablate(f"omit_{idx}", mixture.router, omit)
    if model.name != "xs":
        ablate("no_message", model.message, torch.zeros_like)
        ablate("no_block", model.blocks[-1], torch.zeros_like)
    return record
