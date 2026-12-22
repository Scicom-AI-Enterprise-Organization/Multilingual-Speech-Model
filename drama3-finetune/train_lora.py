"""LoRA fine-tune of fishaudio/drama-3 on prepare_data.py's parquet. One GPU, or torchrun.

    python train_lora.py --base ckpt --data data --out runs/r32
    torchrun --nproc_per_node 2 train_lora.py --base ckpt --data data --out runs/r32
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

import lora
from drama3_style import SPEAKERS_FILE, prompt_text


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, help="fishaudio/drama-3 checkpoint directory")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--targets", choices=lora.TARGETS, default="all")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--codes-weight", type=float, default=1.0)
    p.add_argument("--eos-weight", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0, help="overrides --epochs")
    p.add_argument(
        "--batch-rows", type=int, default=4096, help="padded rows per micro-batch per GPU"
    )
    p.add_argument("--accum", type=int, default=2)
    p.add_argument(
        "--ref-prob",
        type=float,
        default=0.3,
        help="share of samples given another clip of the same speaker as a reference",
    )
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--keep-all", action="store_true", help="keep every eval's adapter, to merge")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", help="adapter to start from: same --r, --alpha and --targets")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last")
    p.add_argument("--wandb", help="W&B project")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


# ---------------------------------------------------------------- data


FRAMES_PER_SECOND = 44100 / 2048
# Broken renders: a whole sentence in a few frames would teach the model to stop early. Real
# clips end near 24 characters per second, then there is a gap.
MAX_CHARS_PER_SECOND = 25


def load_rows(folder: Path) -> dict[str, list[dict]]:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet in {folder}; run prepare_data.py first")
    splits, dropped = {"train": [], "val": [], "test": []}, 0
    test_ids = folder / "test_ids.txt"  # optional; these rows never train and never select
    test = set(test_ids.read_text().split()) if test_ids.exists() else set()
    for file in files:
        for row in pq.read_table(file).to_pylist():
            seconds = row["frames"] / FRAMES_PER_SECOND
            if len(row["transcription"]) > MAX_CHARS_PER_SECOND * seconds:
                dropped += 1
                continue
            codes = np.frombuffer(row["codes"], dtype=np.int16).reshape(
                -1, row["frames"]
            )
            row["codes"] = torch.from_numpy(codes.copy())
            splits["test" if row["id"] in test else row["split"]].append(row)
    print(f"dropped {dropped} clips too short for their text", flush=True)
    return splits


class Batches:
    """Length-bucketed micro-batches under a padded-row budget; same order on every rank."""

    def __init__(self, rows, pool, tokenizer, config, args) -> None:
        self.rows, self.tokenizer, self.config, self.args = rows, tokenizer, config, args
        self.by_speaker: dict[int, list[dict]] = {}
        for row in pool:  # references always come from the training split
            self.by_speaker.setdefault(row["speaker_id"], []).append(row)

    def epoch(self, epoch: int) -> list[list]:
        rng = random.Random(f"{self.args.seed}-{epoch}")
        samples = []
        for row in self.rows:
            references = []
            if rng.random() < self.args.ref_prob:
                ref = rng.choice(self.by_speaker[row["speaker_id"]])
                if ref["id"] != row["id"]:
                    # Plain words, as users transcribe a reference clip.
                    ref_text = prompt_text(ref["speaker_id"], ref["transcription"])
                    references = [(ref_text, ref["codes"])]
            text = prompt_text(row["speaker_id"], row["drama3_transcription"])
            samples.append(
                lora.build_rows(
                    text, row["codes"], self.tokenizer, self.config, references
                )
            )
        rng.shuffle(samples)
        batches, bucket = [], 2048
        for start in range(0, len(samples), bucket):
            batch, longest = [], 0
            for sample in sorted(
                samples[start : start + bucket], key=lambda s: len(s[0])
            ):
                longest = max(longest, len(sample[0]))
                if batch and longest * (len(batch) + 1) > self.args.batch_rows:
                    batches.append(batch)
                    batch, longest = [], len(sample[0])
                batch.append(sample)
            batches.append(batch)
        rng.shuffle(batches)
        return batches


# ---------------------------------------------------------------- train


def learning_rate(step: int, total: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, (step - args.warmup) / max(1, total - args.warmup))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)


def reduce_mean(tensor: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(tensor)
        tensor /= world
    return tensor


@torch.no_grad()
def evaluate(model, batches, rank, world, device) -> dict[str, float]:
    """Sample-weighted held-out losses."""
    model.eval()
    keys = ("main", "codes", "semantic", "eos")
    totals = torch.zeros(len(keys) + 1, dtype=torch.float64, device=device)
    for batch in batches[rank::world]:
        losses = lora.compute_losses(model, lora.collate(batch))
        for i, key in enumerate(keys):
            totals[i] += losses[key].double() * len(batch)
        totals[-1] += len(batch)
    if world > 1:
        dist.all_reduce(totals)
    model.train()
    return {f"val_{k}": (totals[i] / totals[-1]).item() for i, k in enumerate(keys)}


def train(model, splits, args, rank=0, world=1) -> dict[str, float]:
    """Trains model in place; returns the best validation metrics."""
    device = model.device
    torch.manual_seed(args.seed)  # the same LoRA init on every rank
    params = lora.inject_lora(
        model, r=args.r, alpha=args.alpha, dropout=args.dropout, targets=args.targets
    )
    if args.grad_checkpointing:
        lora.enable_gradient_checkpointing(model)
    torch.manual_seed(args.seed + 1 + rank)  # dropout differs per rank
    model.train()
    optimizer = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    pool = splits["train"]
    source = Batches(pool, pool, model.tokenizer, model.config, args)
    val = Batches(splits["val"], pool, model.tokenizer, model.config, args).epoch(0)
    group = args.accum * world
    batches = source.epoch(0)
    per_epoch = len(batches) // group
    if not per_epoch:
        raise SystemExit("fewer micro-batches than --accum x GPUs")
    total = args.max_steps or args.epochs * per_epoch
    meta = {
        "base_model": "fishaudio/drama-3",
        "r": args.r,
        "alpha": args.alpha,
        "targets": args.targets,
        "speakers": json.loads(SPEAKERS_FILE.read_text()),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    log = print if rank == 0 else lambda *a, **k: None
    log(
        f"{sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters in "
        f"{len(params) // 2} layers; {len(pool)} train / {len(splits['val'])} val rows; "
        f"{per_epoch} steps per epoch, {total} steps",
        flush=True,
    )
    step, epoch, cursor, best = 0, 0, 0, {"val_semantic": float("inf")}
    last = args.out / "last"
    if args.init and not args.resume:
        lora.load_lora_weights(model, args.init)
    if args.resume:
        lora.load_lora_weights(model, last)
        state = torch.load(last / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, cursor, best = (
            state[k] for k in ("step", "epoch", "cursor", "best")
        )
        batches = source.epoch(epoch)
        log(f"resumed at step {step}", flush=True)
    run = None
    if args.wandb and rank == 0:
        import wandb

        run = wandb.init(project=args.wandb, name=args.out.name, config=meta["args"])

    def record(metrics: dict) -> None:
        if rank == 0:
            print(json.dumps(metrics), flush=True)
            with open(args.out / "log.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")
            if run:
                run.log(metrics, step=metrics["step"])

    if step == 0:
        if rank == 0:  # left by a run that died before its first save
            (args.out / "log.jsonl").unlink(missing_ok=True)
        record({"step": 0, **evaluate(model, val, rank, world, device)})
    started, trained_rows = time.time(), 0
    while step < total:
        if cursor + group > len(batches):
            epoch, cursor = epoch + 1, 0
            batches = source.epoch(epoch)
        mine = batches[cursor : cursor + group][rank::world]
        cursor += group
        lr = learning_rate(step, total, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        logged = torch.zeros(3, device=device)
        for batch in mine:
            losses = lora.compute_losses(model, lora.collate(batch), args.eos_weight)
            loss = losses["main"] + args.codes_weight * losses["codes"]
            (loss / args.accum).backward()
            logged += (
                torch.stack([losses[k].detach() for k in ("semantic", "eos", "codes")])
                / args.accum
            )
            trained_rows += sum(len(r) for r, _ in batch)
        if world > 1:
            flat = torch.cat([p.grad.flatten() for p in params])
            reduce_mean(flat, world)
            for p, g in zip(params, flat.split([p.numel() for p in params])):
                p.grad.copy_(g.view_as(p))
        norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        if torch.isfinite(norm):
            optimizer.step()
        else:
            log(f"step {step}: non-finite gradient, update skipped", flush=True)
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0 or step == total:
            semantic, eos, codes = reduce_mean(logged, world).tolist()
            seconds = time.time() - started
            metrics = {
                "step": step,
                "epoch": round(epoch + cursor / len(batches), 3),
                "semantic": semantic,
                "eos": eos,
                "codes": codes,
                "grad_norm": norm.item(),
                "lr": lr,
                "rows_per_s": round(trained_rows * world / seconds, 1),
            }
            if device.type == "cuda":
                metrics["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            record(metrics)
        if step % args.eval_every == 0 or step == total:
            metrics = {"step": step, **evaluate(model, val, rank, world, device)}
            record(metrics)
            # Fish picked its own SFT recipe by held-out semantic NLL, not training loss.
            improved = metrics["val_semantic"] < best["val_semantic"]
            best = metrics if improved else best
            if rank == 0:
                if improved:
                    lora.save_adapter(model, args.out / "best", {**meta, **metrics})
                if args.keep_all:
                    lora.save_adapter(model, args.out / f"step-{step}", {**meta, **metrics})
                lora.save_adapter(model, last, {**meta, **metrics})
                torch.save(
                    {
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "epoch": epoch,
                        "cursor": cursor,
                        "best": best,
                    },
                    last / "trainer.pt",
                )
    log(f"best: {best}", flush=True)
    if run:
        run.finish()
    return best


def main() -> None:
    args = parse_args()
    if (args.out / "last").exists() and not args.resume:
        raise SystemExit(f"{args.out} already holds a run; pass --resume or a new --out")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = args.device
    if world > 1:
        device = f"cuda:{os.environ['LOCAL_RANK']}"
        dist.init_process_group("nccl")
    if torch.device(device).type == "cuda":
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    # The FP8 kernels have no backward; bf16 experts are the same values, ~73 GB in all.
    os.environ["FISH_DRAMA3_FP8_EXPERTS"] = "0"
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    model = FishOmniModel.from_pretrained(
        args.base, devices=[device], tower_device=device, dtype=torch.bfloat16
    )
    train(model, load_rows(args.data), args, rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
