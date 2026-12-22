"""Preference tuning (DPO) of a merged Drama 3 fine-tune, on pairs of its own takes.

    python train_dpo.py --base merged --pairs pairs/turns --out runs/dpo
    torchrun --nproc_per_node 4 train_dpo.py --base merged --pairs pairs/turns pairs/conversations --out runs/dpo

--base is the checkpoint the takes were sampled from (merge_lora.py's output). A new LoRA is trained
on it, and the same model with that LoRA switched off is the reference. Merge the result the same way.

Pair rows (parquet): expressive_transcription = the exact prompt, `<|speaker:N|> [style] text`, one line
per turn; accept_codes / reject_codes [10, frames]; split. Optional: accept_finish_reason /
reject_finish_reason ("length" = cut off, so no <|im_end|> is scored) and accept_made_with_reference_clips.

Licence: outputs of Drama 3 may tune Drama 3 and its derivatives, not other models.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F

import lora
from train_lora import learning_rate, reduce_mean


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True)
    p.add_argument("--pairs", type=Path, nargs="+", required=True, help="folders of parquet files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--targets", choices=lora.TARGETS, default="all")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument(
        "--codes-weight", type=float, default=0.1,
        help="weight of the residual codes in a take's log-probability; there are nine per frame",
    )
    p.add_argument(
        "--sft-weight", type=float, default=0.1,
        help="plain loss on the accepted take: stops both takes' probabilities from falling together",
    )
    p.add_argument("--skip-reference-made", action="store_true",
                   help="leave out pairs whose accepted take was made with reference clips")
    p.add_argument("--max-frames", type=int, default=4500, help="skip pairs with a longer take")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch-rows", type=int, default=2048, help="padded rows per micro-batch, both takes")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-pairs", type=int, default=400)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


# ---------------------------------------------------------------- pairs


RESIDUAL_CODES = 1024  # the codec's size for codebooks 1-9; the model's heads are wider
COLUMNS = ("expressive_transcription", "accept_codes", "reject_codes", "split")
OPTIONAL = ("accept_finish_reason", "reject_finish_reason", "accept_made_with_reference_clips")


def load_pairs(folders: list[Path], config, max_frames: int, skip_reference_made=False) -> dict:
    """{"train": [...], "test": [...]} of (prompt, accept, reject); accept = (codes, ended)."""
    books, size = config.audio_decoder.num_codebooks, config.audio_decoder.vocab_size
    splits, skipped = {"train": [], "test": []}, {"bad codes": 0, "too long": 0, "reference-made": 0}
    files = [f for folder in folders for f in sorted(folder.glob("*.parquet"))]
    if not files:
        raise SystemExit(f"no parquet in {folders}")
    for file in files:
        table = pq.ParquetFile(file)
        names = [c for c in COLUMNS + OPTIONAL if c in table.schema_arrow.names]  # never the audio
        for batch in table.iter_batches(64, columns=names):
            for row in batch.to_pylist():
                takes = []
                for side in ("accept", "reject"):
                    codes = torch.from_numpy(np.array(row[f"{side}_codes"], dtype=np.int64))
                    takes.append((codes.to(torch.int16), row.get(f"{side}_finish_reason") != "length"))
                if any(
                    c.ndim != 2 or len(c) != books or not c.shape[1] or c.min() < 0
                    or c[0].max() >= size or c[1:].max() >= min(size, RESIDUAL_CODES)
                    for c, _ in takes
                ):
                    skipped["bad codes"] += 1
                elif max(c.shape[1] for c, _ in takes) > max_frames:
                    skipped["too long"] += 1
                elif skip_reference_made and row.get("accept_made_with_reference_clips"):
                    skipped["reference-made"] += 1
                else:
                    split = "train" if row["split"] == "train" else "test"
                    splits[split].append((row["expressive_transcription"], *takes))
    print(f"{len(splits['train'])} train / {len(splits['test'])} test pairs; skipped {skipped}", flush=True)
    return splits


def pair_batches(pairs, batch_rows: int, seed: str) -> list[list]:
    """Micro-batches of pairs under a padded-row budget, pairs of like length together."""
    rng = random.Random(seed)
    # Frames + a safe guess at the prompt's tokens (it is mostly words of over two letters).
    size = [max(c.shape[1] for c, _ in p[1:]) + len(p[0]) // 2 + 40 for p in pairs]
    batches, batch = [], []
    for i in sorted(range(len(pairs)), key=lambda i: (size[i], rng.random())):
        if batch and size[i] * 2 * (len(batch) + 1) > batch_rows:
            batches.append(batch)
            batch = []
        batch.append(pairs[i])
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def build_batch(pairs, tokenizer, config) -> dict:
    """Rows of accept, reject, accept, reject, ..."""
    return lora.collate([
        lora.build_rows(prompt, codes, tokenizer, config, ended=ended)
        for prompt, *takes in pairs for codes, ended in takes
    ])


# ---------------------------------------------------------------- loss


def take_logps(model, batch: dict, codes_weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per take: log-probability of the whole take, and its mean NLL per frame."""
    samples = lora.token_losses(model, batch)
    nll = torch.stack([main.sum() + codes_weight * codes.sum() for main, _, codes in samples])
    return -nll, nll / torch.tensor([len(main) for main, _, _ in samples], device=nll.device)


def dpo_loss(policy: torch.Tensor, reference: torch.Tensor, beta: float):
    """(mean loss, margins). Takes alternate accept, reject."""
    gain = policy - reference
    margin = gain[0::2] - gain[1::2]
    return -F.logsigmoid(beta * margin).mean(), margin.detach()


def pair_losses(model, batch: list, args) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch = build_batch(batch, model.tokenizer, model.config)
    with torch.no_grad(), lora.adapter_off(model):
        reference, _ = take_logps(model, batch, args.codes_weight)
    policy, per_frame = take_logps(model, batch, args.codes_weight)
    dpo, margin = dpo_loss(policy, reference, args.beta)
    sft = per_frame[0::2].mean()
    gain = (policy - reference).detach()
    return dpo + args.sft_weight * sft, {
        "dpo": dpo.detach(),
        "right": (margin > 0).float().mean(),  # the accepted take gained more than the rejected one
        "margin": margin.mean(),
        "accept_gain": gain[0::2].mean(),
        "reject_gain": gain[1::2].mean(),
        "sft": sft.detach(),
    }


KEYS = ("dpo", "right", "margin", "accept_gain", "reject_gain", "sft")


@torch.no_grad()
def evaluate(model, batches, args, rank, world, device) -> dict[str, float]:
    totals = torch.zeros(len(KEYS) + 1, dtype=torch.float64, device=device)
    for batch in batches[rank::world]:
        _, metrics = pair_losses(model, batch, args)
        totals[:-1] += torch.stack([metrics[k].double() for k in KEYS]) * len(batch)
        totals[-1] += len(batch)
    if world > 1:
        dist.all_reduce(totals)
    return {f"test_{k}": (totals[i] / totals[-1]).item() for i, k in enumerate(KEYS)}


# ---------------------------------------------------------------- train


def train(model, splits, args, rank=0, world=1) -> dict[str, float]:
    device = model.device
    torch.manual_seed(args.seed)  # the same LoRA init on every rank
    # No dropout: at step 0 the policy must equal the reference exactly.
    params = lora.inject_lora(model, r=args.r, alpha=args.alpha, dropout=0.0, targets=args.targets)
    if args.grad_checkpointing:
        lora.enable_gradient_checkpointing(model)
    model.train()
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    make = lambda pairs, seed: pair_batches(pairs, args.batch_rows, seed)
    held_out = splits["test"]
    if len(held_out) > args.eval_pairs:
        held_out = random.Random(0).sample(held_out, args.eval_pairs)
    test = make(held_out, "test")
    group = args.accum * world
    per_epoch = len(make(splits["train"], "0")) // group
    if not per_epoch:
        raise SystemExit("fewer micro-batches than --accum x GPUs")
    total = args.max_steps or args.epochs * per_epoch
    meta = {"base_model": "fishaudio/drama-3", "r": args.r, "alpha": args.alpha, "targets": args.targets,
            "args": {k: str(v) for k, v in vars(args).items()}}

    def record(metrics: dict) -> None:
        if rank == 0:
            print(json.dumps(metrics), flush=True)
            with open(args.out / "log.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")

    step, epoch, metrics = 0, -1, {}
    if test:
        metrics = evaluate(model, test, args, rank, world, device)
        record({"step": 0, **metrics})
    batches = []
    while step < total:
        if len(batches) < group:
            epoch += 1
            batches = make(splits["train"], str(epoch))
        mine, batches = batches[:group][rank::world], batches[group:]
        for g in optimizer.param_groups:
            g["lr"] = learning_rate(step, total, args)
        logged = torch.zeros(len(KEYS), device=device)
        for batch in mine:
            loss, parts = pair_losses(model, batch, args)
            (loss / args.accum).backward()
            logged += torch.stack([parts[k].float() for k in KEYS]) / args.accum
        if world > 1:
            flat = torch.cat([p.grad.flatten() for p in params])
            reduce_mean(flat, world)
            for p, g in zip(params, flat.split([p.numel() for p in params])):
                p.grad.copy_(g.view_as(p))
        norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        if torch.isfinite(norm):
            optimizer.step()
        elif rank == 0:
            print(f"step {step}: non-finite gradient, update skipped", flush=True)
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0 or step == total:
            values = reduce_mean(logged, world).tolist()
            record({"step": step, **dict(zip(KEYS, values)), "grad_norm": norm.item()})
        if step % args.eval_every == 0 or step == total:
            if test:
                metrics = evaluate(model, test, args, rank, world, device)
                record({"step": step, **metrics})
            if rank == 0:  # every one is kept: the choice is made by listening tests, not by this loss
                lora.save_adapter(model, args.out / f"step-{step}", {**meta, "step": step, **metrics})
    return metrics


def main() -> None:
    args = parse_args()
    if (args.out / "log.jsonl").exists():
        raise SystemExit(f"{args.out} already holds a run")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = args.device
    if world > 1:
        device = f"cuda:{os.environ['LOCAL_RANK']}"
        dist.init_process_group("nccl")
    if torch.device(device).type == "cuda":
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["FISH_DRAMA3_FP8_EXPERTS"] = "0"  # the FP8 kernels have no backward
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    model = FishOmniModel.from_pretrained(
        args.base, devices=[device], tower_device=device, dtype=torch.bfloat16
    )
    pairs = load_pairs(args.pairs, model.config, args.max_frames, args.skip_reference_made)
    train(model, pairs, args, rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
