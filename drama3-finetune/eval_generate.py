"""Render a line list with many adapters / merges / sampling settings from one loaded model.

    python eval_generate.py --base ckpt --lines dev.jsonl --configs configs.jsonl --out eval/dev

lines:   {"id", "speaker_id", "drama3_transcription", ...} per line
configs: {"name", "adapters": [[path, weight, regex?], ...], "temperature"?, "top_p"?, "seeds"?} per line;
         "adapters": [] is the released model, "codes": <data dir> plays the originals.
Start as many workers as fit: each config is taken by the first worker that creates its folder.
"""

import argparse
import json
import re
from pathlib import Path

import soundfile as sf
import torch

from drama3_style import prompt_text
from lora import adapter_deltas
from train_lora import load_rows


def file_id(line_id: str, seed: int) -> str:
    return f"{re.sub(r'[^A-Za-z0-9-]', '_', line_id)}.{seed}"


class Weights:
    """Adds weighted adapters to the released weights, in place, and takes them back out."""

    def __init__(self, model) -> None:
        self.model, self.released = model, {}

    @torch.no_grad()
    def set(self, adapters: list) -> None:
        for name, weight in self.released.items():
            self.model.get_submodule(name).weight.copy_(weight)
        total = {}
        for path, scale, *only in adapters:
            for name, (b, a) in adapter_deltas(path, *only).items():
                device = self.model.get_submodule(name).weight.device
                delta = (b.to(device) * scale) @ a.to(device)
                total[name] = total[name] + delta if name in total else delta
        for name, delta in total.items():
            weight = self.model.get_submodule(name).weight
            if name not in self.released:
                self.released[name] = weight.clone()
            weight.copy_((self.released[name].float() + delta).to(weight.dtype))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True)
    p.add_argument("--lines", type=Path, required=True)
    p.add_argument("--configs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    from fish_speech.models.dac.inference import load_model
    from fish_speech.models.text2semantic.fish_omni import generate as g
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    lines = [json.loads(x) for x in args.lines.read_text().splitlines()]
    codec = load_model("modded_dac_vq", f"{args.base}/codec.pth", device=args.device)
    model = weights = None

    def write(codes, path: Path) -> None:
        with torch.inference_mode():
            wave = codec.from_indices(codes.long().to(args.device)[None])[0, 0]
        sf.write(path, wave.float().cpu().numpy(), codec.sample_rate)

    for config in map(json.loads, args.configs.read_text().splitlines()):
        folder = args.out / config["name"]
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        finish = {}
        if "codes" in config:
            rows = {r["id"]: r for s in load_rows(Path(config["codes"])).values() for r in s}
            for line in lines:
                write(rows[line["id"]]["codes"], folder / f"{file_id(line['id'], 0)}.wav")
                finish[file_id(line["id"], 0)] = "-"
        else:
            if model is None:
                model = FishOmniModel.from_pretrained(
                    args.base, devices=[args.device], tower_device=args.device, dtype=torch.bfloat16
                )
                weights = Weights(model)
            weights.set(config["adapters"])
            for line in lines:
                text = prompt_text(line["speaker_id"], line["drama3_transcription"])
                prompt = g.build_drama3_prompt(text, model.tokenizer, model.config)
                for seed in range(config.get("seeds", 1)):
                    torch.manual_seed(seed)
                    frames, reason = g.generate_drama3(
                        model,
                        prompt,
                        max_new_tokens=640,  # 30 s; the longest original is far shorter
                        temperature=config.get("temperature", 0.7),
                        top_p=config.get("top_p", 0.7),
                    )
                    name = file_id(line["id"], seed)
                    finish[name] = reason if len(frames) else "empty"
                    if len(frames):
                        write(frames[:, 1:].T, folder / f"{name}.wav")
        (folder / "finish.json").write_text(json.dumps(finish))  # last: marks the config as done
        print("done", config["name"], flush=True)


if __name__ == "__main__":
    main()
