"""Merge an adapter into the released checkpoint, shard by shard, on the CPU.

    python merge_lora.py --base ckpt --adapter runs/r32/best --out merged

Only the bf16 tensors LoRA touched change. The FP8 experts, config, tokenizer and codec are
copied as they are, so vLLM-Omni, SGLang-Omni and fish-speech load the result like the original.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lora import adapter_deltas, checkpoint_key

NOTICE = """These Fish Audio Materials are licensed under the Fish Audio Community License, \
Version 1.0. Copyright © 39 AI, INC. All Rights Reserved.

Modified: LoRA fine-tune of fishaudio/drama-3 merged into the backbone and audio decoder.
Built with Fish Audio.
"""


def merge(base: Path, adapter: Path, out: Path, device: str = "cpu") -> int:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    deltas = {checkpoint_key(n): ba for n, ba in adapter_deltas(adapter).items()}
    pending = set(deltas)
    for file in sorted(p for p in base.iterdir() if p.is_file()):
        if file.suffix != ".safetensors":
            shutil.copy2(file, out / file.name)
            continue
        with safe_open(str(file), framework="pt") as f:
            touched = [k for k in f.keys() if k in deltas]
            if touched:
                tensors = {k: f.get_tensor(k) for k in f.keys()}
                metadata = f.metadata()
        if not touched:
            shutil.copy2(file, out / file.name)
            continue
        for key in touched:
            b, a = (t.to(device) for t in deltas[key])
            weight = tensors[key]
            merged = weight.to(device).float() + b @ a
            tensors[key] = merged.to(weight.dtype).cpu().contiguous()
            pending.discard(key)
        save_file(tensors, str(out / file.name), metadata=metadata)
        print(f"{file.name}: {len(touched)} tensors merged", flush=True)
    if pending:
        raise SystemExit(f"keys not in the checkpoint: {sorted(pending)[:4]}")
    (out / "NOTICE").write_text(NOTICE)
    meta = json.loads((adapter / "adapter_config.json").read_text())
    # The adapter's config holds the private speaker_name values: ship the tokens only.
    tokens = {
        f"<|speaker:{v['id']}|>": {k: x for k, x in v.items() if k != "id"}
        for v in meta["speakers"].values()
    }
    (out / "speakers.json").write_text(json.dumps(tokens, indent=2))
    return len(deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    with torch.no_grad():
        print(merge(a.base, a.adapter, a.out, a.device), "tensors merged into", a.out)
