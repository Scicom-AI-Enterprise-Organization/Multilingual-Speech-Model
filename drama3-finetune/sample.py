"""Render held-out lines with and without the adapter, next to the ElevenLabs original.

    python sample.py --base ckpt --data data --adapter runs/r32/best --out samples --n 16

Writes <i>_{target,base,lora}.wav and index.tsv. "target" is the original through the codec, the
ceiling for both models.
"""

import argparse
import csv
import random
from pathlib import Path

import soundfile as sf
import torch

from drama3_style import load_speakers, prompt_text
from lora import apply_adapter
from train_lora import FRAMES_PER_SECOND, load_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--text", action="append", help='extra line, "speaker_name|[tag] words"')
    parser.add_argument("--text-file", type=Path, help="one --text per line")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from fish_speech.models.dac.inference import load_model
    from fish_speech.models.text2semantic.fish_omni import generate as g
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data)["val"]
    rows = random.Random(0).sample(rows, min(args.n, len(rows)))
    lines = [
        (prompt_text(r["speaker_id"], r["drama3_transcription"]), r["codes"]) for r in rows
    ]
    speakers = load_speakers()
    extras = args.text or []
    if args.text_file:
        extras += args.text_file.read_text().splitlines()
    for extra in extras:
        name, _, text = extra.partition("|")
        lines.append((prompt_text(speakers[name], text), None))

    codec = load_model("modded_dac_vq", f"{args.base}/codec.pth", device=args.device)

    def write(codes: torch.Tensor, name: str) -> None:
        with torch.inference_mode():
            wave = codec.from_indices(codes.long().to(args.device)[None])[0, 0]
        sf.write(args.out / name, wave.float().cpu().numpy(), codec.sample_rate)

    model = FishOmniModel.from_pretrained(
        args.base, devices=[args.device], tower_device=args.device, dtype=torch.bfloat16
    )
    index = [["file", "finish", "seconds", "text"]]
    for variant in ("target", "base", "lora"):
        if variant == "lora":
            apply_adapter(model, args.adapter)
        for i, (text, target) in enumerate(lines):
            name, finish = f"{i:03d}_{variant}.wav", "-"
            if variant == "target":
                if target is None:
                    continue
                codes = target
            else:
                torch.manual_seed(i)
                prompt = g.build_drama3_prompt(text, model.tokenizer, model.config)
                frames, finish = g.generate_drama3(
                    model,
                    prompt,
                    max_new_tokens=1024,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                if not len(frames):
                    index.append([name, "empty", 0, text])
                    continue
                codes = frames[:, 1:].T
            write(codes, name)
            index.append([name, finish, round(codes.shape[1] / FRAMES_PER_SECOND, 2), text])
    with open(args.out / "index.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(index)


if __name__ == "__main__":
    main()
