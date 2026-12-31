"""Train FFBA on prepared geometry. Launch with torchrun for multi-GPU training."""

import argparse
import fcntl
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ffba import FFBA
from ffba.data import CoverageSampler, load_stores
from ffba.io import atomic_output
from ffba.loss import reprojection_loss


def learning_rate(step, steps_per_epoch):
    """The rate for the next AdamW update, after `step` completed updates."""
    if step <= 5 * steps_per_epoch:
        progress = step / (5 * steps_per_epoch)
        return 1e-6 + progress * (2e-4 - 1e-6)
    if step <= 50 * steps_per_epoch:
        return 2e-4
    for first, last, high, min_factor in (
        (50, 600, 2e-4, 0.2),
        (600, 800, 4e-5, 0.1),
        (800, 1000, 4e-6, 0.1),
    ):
        if step < last * steps_per_epoch or (last == 1000 and step == last * steps_per_epoch):
            progress = (step - first * steps_per_epoch) / ((last - first) * steps_per_epoch)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            low = high * min_factor
            return low + (high - low) * cosine
    raise ValueError("The training schedule ends at epoch 1000")


def graph_loss(network, graph, device):
    height, width = graph["image_size_hw"].tolist()
    graph = {k: v.to(device, non_blocking=True) for k, v in graph.items() if torch.is_tensor(v)}
    predictions = network(
        M_t=graph["M_t"], S_init=graph["S_init"], V_init=graph["V_init"],
        O_t=graph["O_t"], H=height, W=width, K_init=graph["intrinsics"],
    )
    value = reprojection_loss(predictions, graph["M_t"], graph["O_t"], graph["image_sizes_hw"])
    if not torch.isfinite(value):
        raise FloatingPointError("Nonfinite FFBA loss")
    return value


@torch.no_grad()
def validate(network, loaders, quotas, device):
    """Each validation graph contributes once, including for uneven distributed splits."""
    network.eval()
    values = []
    for loader in loaders:
        total = torch.zeros(2, dtype=torch.float64, device=device)
        for graph in loader:
            total[0] += graph_loss(network, graph, device)
            total[1] += 1
        if dist.is_initialized():
            dist.all_reduce(total)
        loss_sum, count = total.tolist()
        if count != len(loader.dataset):
            raise RuntimeError(f"Incomplete validation: {int(count)}/{len(loader.dataset)} graphs")
        values.append(loss_sum / count)
    return sum(q * v for q, v in zip(quotas, values)) / sum(quotas)


@contextmanager
def ema_parameters(model, shadow):
    # Swap parameter storage temporarily so validation does not make a second model copy.
    with torch.no_grad():
        raw = {name: p.data for name, p in model.named_parameters()}
        try:
            for name, p in model.named_parameters():
                p.data = shadow[name]
            yield
        finally:
            for name, p in model.named_parameters():
                p.data = raw[name]


def save(payload, path):
    with atomic_output(path) as staged:
        torch.save(payload, staged)


def rank_zero_call(action):
    """Run shared-filesystem work once and report failures to every rank."""
    if not dist.is_initialized():
        return action()
    result, cause = None, None
    error = [None]
    if dist.get_rank() == 0:
        try:
            result = action()
        except Exception as exc:
            cause = exc
            error[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f"Rank 0 failed: {error[0]}") from cause
    return result


def open_training_directory(output, resume):
    """Hold an exclusive lock until training finishes, including on resume."""
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".training.lock"
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and any(path != lock_path for path in output.iterdir()):
            raise FileExistsError("Choose an empty --output directory or use --resume")
    except Exception:
        lock.close()
        raise
    return lock


def train(args, device, rank, world):
    dataset, validation, names, quotas, manifest = load_stores(args.data)
    sampler = CoverageSampler(dataset, names, quotas, rank, world, args.seed)
    if len(sampler) % args.accumulation:
        raise ValueError("The sum of per-rank quotas must be divisible by --accumulation")
    steps_per_epoch = len(sampler) // args.accumulation
    loader_opts = dict(batch_size=None, num_workers=args.workers, pin_memory=device.type == "cuda")
    loader = DataLoader(dataset, sampler=sampler, **loader_opts)
    val_loaders = [
        DataLoader(data, sampler=range(rank, len(data), world), **loader_opts) for data in validation
    ]
    model = FFBA().to(device)
    wrapped = model
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        wrapped = DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False,
                                          find_unused_parameters=True)
    # All three parameter groups in the published run used identical AdamW settings.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=1e-5, betas=(0.9, 0.999), eps=1e-8)
    shadow = {name: p.detach().clone() for name, p in model.named_parameters()}
    contract = {
        "data_sha256": manifest,
        "world_size": world,
        "seed": args.seed,
        "accumulation": args.accumulation,
        "per_rank_quotas": quotas,
    }
    latest = args.output / "latest.pt"
    best, best_ema = math.inf, math.inf
    start, step = 1, 0
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise ValueError("Resume requires the original data, world size, seed and accumulation")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        for name in shadow:
            shadow[name].copy_(state["ema"][name])
        best, best_ema = state["best"], state["best_ema"]
        start, step = state["epoch"] + 1, state["step"]
        if step != (start - 1) * steps_per_epoch:
            raise ValueError("Checkpoint step and epoch disagree")
        rng = state["rank_rng"][rank]
        torch.set_rng_state(rng["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
        del state
    if start > args.epochs:
        raise ValueError(f"Checkpoint already reached epoch {start - 1}")

    for epoch in range(start, args.epochs + 1):
        sampler.epoch = epoch
        wrapped.train()
        train_sum = torch.zeros((), device=device, dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        for microbatch, graph in enumerate(loader, start=1):
            value = graph_loss(wrapped, graph, device)
            train_sum += value.detach()
            (value / args.accumulation).backward()
            if microbatch % args.accumulation == 0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=10.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        shadow[name].mul_(0.9995).add_(p.detach(), alpha=1 - 0.9995)
                step += 1
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, steps_per_epoch)
        if world > 1:
            dist.all_reduce(train_sum)
        raw_loss = validate(model, val_loaders, quotas, device)
        ema_loss = None
        # Stopping early for a later resume must not add an EMA selection epoch.
        if epoch % 5 == 0:
            with ema_parameters(model, shadow):
                ema_loss = validate(model, val_loaders, quotas, device)
                if ema_loss < best_ema:
                    best_ema = ema_loss
                    rank_zero_call(lambda: save(
                        dict(model_state_dict=model.state_dict(), epoch=epoch, val_loss=ema_loss),
                        args.output / "best_ema.pt",
                    ))
        if raw_loss < best:
            best = raw_loss
            rank_zero_call(lambda: save(
                dict(model_state_dict=model.state_dict(), epoch=epoch, val_loss=raw_loss),
                args.output / "best.pt",
            ))
        rng = {"cpu": torch.get_rng_state()}
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(device)
        rank_rng = [rng]
        if world > 1:
            rank_rng = [None] * world
            dist.all_gather_object(rank_rng, rng)
        def save_epoch():
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": shadow,
                "epoch": epoch,
                "step": step,
                "best": best,
                "best_ema": best_ema,
                "rank_rng": rank_rng,
                "contract": contract,
            }
            save(checkpoint, latest)
            metrics = {
                "epoch": epoch,
                "step": step,
                "train_loss": train_sum.item() / (len(sampler) * world),
                "val_loss": raw_loss,
                "ema_val_loss": ema_loss,
            }
            print(json.dumps(metrics), flush=True)
        rank_zero_call(save_epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="JSON dataset configuration")
    parser.add_argument("--output", required=True, type=Path, help="Output checkpoint directory")
    parser.add_argument("--epochs", default=1000, type=int, help="Stop after this epoch of the full schedule")
    parser.add_argument("--accumulation", default=2, type=int)
    parser.add_argument("--workers", default=4, type=int, help="Data loader workers per rank")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", action="store_true", help="Restore the last complete epoch in --output")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000 or args.accumulation < 1 or args.workers < 0:
        parser.error("Require epochs in [1,1000], positive accumulation and nonnegative workers")
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    lock = None
    try:
        lock = rank_zero_call(lambda: open_training_directory(args.output, args.resume))
        train(args, device, rank, world)
    finally:
        if lock is not None:
            lock.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
