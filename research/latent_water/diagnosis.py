"""Training-only intervention and independent development-set diagnostics."""

from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import save
from compact_mlff.study.storage import read, write

from hybrid import restore
from train_study import dataset, residuals

OUT = Path("runs/diagnosis")
BASE = Path("runs/hybrid-37123")
MODES = ("uniform", "focus", "readout")


def predict(model, rows, features=False):
    latent = []

    def hook(_, args):
        latent.append(args[0][:, :85].detach().float().cpu().numpy())

    if features:
        handle = model.energy.register_forward_pre_hook(hook)
    try:
        errors = np.stack(
            [residuals(model, r, False, False)[1].detach().numpy() for r in rows]
        )
    finally:
        if features:
            handle.remove()
    return errors, latent


def radial(row):
    x, c, z, i, j, s = [v.numpy() for v in row[:6]]
    r = np.linalg.norm(x[j] - x[i] + s @ c, axis=-1)
    distances = np.full((len(x), len(x)), 4.0)
    np.minimum.at(distances, (i, j), r)
    return np.hstack([np.sort(distances[:, z == k], axis=1)[:, :4] for k in (0, 1)])


def metrics(errors):
    norms = np.linalg.norm(errors, axis=2)
    return {
        "rmse": float(np.mean(errors**2) ** 0.5),
        "p99": float(np.percentile(norms, 99)),
        "worst": float(norms.max()),
        "worst_ten": float(np.mean(np.sort(norms, axis=1)[:, -10:] ** 2 / 3) ** 0.5),
    }


def summary(train, valid, hard, other, worst):
    return {
        "hard": metrics(train[hard]),
        "other": metrics(train[other]),
        "valid": metrics(valid),
        "original_spikes": float(np.linalg.norm(train[hard, worst], axis=1).mean()),
    }


def train_steps(mode, hard, n):
    random = np.random.default_rng(337)
    if mode == "uniform":
        return random.permutation(n)[:128]
    return np.concatenate([random.permutation(hard) for _ in range(8)])


def run():
    cache = Path("runs/full_cache")
    path = BASE / "model.pt"
    if sha256(path) != read(BASE / "fit.json")["model"]:
        raise ValueError("Invalid model")
    write(
        OUT / "protocol.json",
        {
            "source": sha256(__file__),
            "model": sha256(path),
            "cache": sha256(cache / "protocol.json"),
            "steps": 128,
            "hard_count": 16,
            "lr": 0.00024,
            "modes": list(MODES),
        },
    )
    sets, _, frames = dataset(cache, "cpu")
    train = sets["train"]
    valid = sets["valid"]
    if len(train) != 1270 or len(valid) != 158:
        raise ValueError("Unexpected split")
    for role, rows in (("train", train), ("valid", valid)):
        target = OUT / f"{role}.npz"
        if target.exists():
            continue
        model = restore(path).model.requires_grad_(False)
        errors, latent = predict(model, rows, True)
        tmp = OUT / f"{role}.tmp.npz"
        np.savez(
            tmp,
            error=errors,
            latent=np.stack(latent),
            radial=np.stack([radial(r) for r in rows]),
            species=np.stack([r[2].numpy() for r in rows]),
            forces=np.stack([r[8].numpy() for r in rows]),
            ids=[a.info["config_id"] for a in frames[role]],
        )
        tmp.replace(target)
        print(role, metrics(errors), flush=True)
    with np.load(OUT / "train.npz") as source:
        initial = source["error"]
    peaks = np.linalg.norm(initial, axis=2)
    hard = peaks.max(1).argsort()[-16:]
    worst = peaks[hard].argmax(1)
    other = np.random.default_rng(98).choice(
        np.setdiff1d(np.arange(len(train)), hard), 128, replace=False
    )
    with np.load(OUT / "valid.npz") as source:
        base = summary(initial, source["error"], hard, other, worst)
    write(
        OUT / "before.json",
        {
            "metrics": base,
            "hard": hard.tolist(),
            "atoms": worst.tolist(),
            "other": other.tolist(),
        },
    )
    for mode in MODES:
        if (OUT / f"{mode}.json").exists():
            continue
        model = restore(path).model.train()
        if mode == "readout":
            model.requires_grad_(False)
            model.energy.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=0.00024)
        sequence = train_steps(mode, hard, len(train))
        ck = OUT / f"{mode}.pt"
        start = 0
        if ck.exists():
            state = torch.load(ck, map_location="cpu", weights_only=True)
            model.load_state_dict(state["weights"])
            opt.load_state_dict(state["opt"])
            start = state["step"]
        for k in range(start, len(sequence)):
            opt.zero_grad(set_to_none=True)
            e, f = residuals(model, train[sequence[k]], True, False)
            # Exactly the original hybrid objective including the uncorrected training gauge.
            loss = 16 * e.square() + f.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            if (k + 1) % 32 == 0:
                save(
                    ck,
                    {
                        "weights": model.state_dict(),
                        "opt": opt.state_dict(),
                        "step": k + 1,
                    },
                )
                print(mode, k + 1, flush=True)
        model.requires_grad_(False).eval()
        errors = initial.copy()
        chosen = np.concatenate([hard, other])
        errors[chosen] = predict(model, [train[k] for k in chosen])[0]
        d = summary(errors, predict(model, valid)[0], hard, other, worst)
        write(
            OUT / f"{mode}.json",
            {
                "metrics": d,
                "fit_indices": sequence.tolist(),
                "parameters": sum(p.numel() for p in params),
            },
        )
        print(mode, d, flush=True)


if __name__ == "__main__":
    run()
