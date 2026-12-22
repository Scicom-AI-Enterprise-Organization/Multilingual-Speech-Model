"""Score rendered folders: words, tags, speaker similarity, MOS.

    python eval_score.py --lines dev.jsonl --speaker-ref eval/ref --metrics asr mos spk eval/dev/*

Writes <folder>/<metric>.json, {file: values}. Runs in its own environment (transformers 4).
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

ASR = {
    "stock": "openai/whisper-large-v3",
    "melati": "Scicom-intl/Melati-Tags-Whisper-Large-V3",
    "expressive": "Scicom-intl/Expressive-Tags-Whisper-Large-V3",
}


def file_id(line_id: str, seed: int) -> str:
    return f"{re.sub(r'[^A-Za-z0-9-]', '_', line_id)}.{seed}"


def load16(path: Path) -> torch.Tensor:
    wave, rate = sf.read(path, dtype="float32")
    return torchaudio.functional.resample(torch.from_numpy(wave), rate, 16000)


class Asr:
    def __init__(self, repo: str) -> None:
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = WhisperForConditionalGeneration.from_pretrained(repo, dtype=torch.bfloat16)
        self.model.cuda().eval()

    @torch.inference_mode()
    def __call__(self, files: list[Path], languages: list[str]) -> list[str]:
        out = []
        for i in range(0, len(files), 24):
            waves = [load16(f).numpy()[: 30 * 16000] for f in files[i : i + 24]]
            x = self.processor(waves, sampling_rate=16000, return_tensors="pt").input_features
            ids = self.model.generate(
                x.cuda().to(torch.bfloat16), language=languages[i : i + 24], task="transcribe",
                max_new_tokens=220, do_sample=False,
            )
            out += self.processor.batch_decode(ids, skip_special_tokens=True)
        return [t.strip() for t in out]


class Speaker:
    def __init__(self, reference: Path, lines: list[dict]) -> None:
        from titanet_vectors import load

        self.model = load().cuda().eval().to(torch.float16)
        self.centroids = {}
        for speaker in sorted({x["speaker_id"] for x in lines}):
            files = [reference / f"{file_id(x['id'], 0)}.wav" for x in lines if x["speaker_id"] == speaker]
            self.centroids[speaker] = np.mean([self.embed(f) for f in files], axis=0)

    @torch.inference_mode()
    def embed(self, path: Path) -> np.ndarray:
        wave = load16(path)[None].cuda().half()
        v = self.model(wave, torch.tensor([wave.shape[-1]]).cuda())[1].float().cpu().numpy()[0]
        return v / np.linalg.norm(v)

    def __call__(self, path: Path) -> dict[int, float]:
        v = self.embed(path)
        return {s: float(v @ c / np.linalg.norm(c)) for s, c in self.centroids.items()}


def tail_silence(path: Path) -> tuple[float, float]:
    """(seconds, seconds of dead air after the last sound)"""
    wave, rate = sf.read(path, dtype="float32")
    hop = rate // 50
    level = np.sqrt((wave[: len(wave) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    loud = np.nonzero(level > 0.005)[0]
    return len(wave) / rate, (len(level) - 1 - loud[-1]) / 50 if len(loud) else len(wave) / rate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--lines", type=Path, required=True)
    p.add_argument("--metrics", nargs="+", default=["asr", "mos", "spk", "length"])
    p.add_argument("--speaker-ref", type=Path)
    p.add_argument("--speaker-ref-lines", type=Path)
    p.add_argument("--mos-system", default="sota-mos/model/system.json")
    p.add_argument("--watch", action="store_true", help="keep polling the parent folders for new ones")
    args = p.parse_args()
    lines = {file_id(x["id"], s): x for x in map(json.loads, args.lines.read_text().splitlines()) for s in range(16)}
    scorers = {}

    def score(metric: str, files: list[Path]):
        if metric == "length":
            return [tail_silence(f) for f in files]
        if metric == "asr":
            languages = [{"malay": "ms", "english": "en"}[lines[f.stem]["language"]] for f in files]
            texts = {}
            for name, repo in ASR.items():
                scorers.setdefault(name, None)
                scorers[name] = scorers[name] or Asr(repo)
                texts[name] = scorers[name](files, languages)
            return [{n: t[i] for n, t in texts.items()} for i in range(len(files))]
        if metric == "spk":
            if metric not in scorers:
                ref = [json.loads(x) for x in args.speaker_ref_lines.read_text().splitlines()]
                scorers[metric] = Speaker(args.speaker_ref, ref)
            return [scorers[metric](f) for f in files]
        if metric == "mos":
            from sotamos.predict import SystemScorer, load_audio

            if metric not in scorers:
                scorers[metric] = SystemScorer(args.mos_system, "cuda")
            return [scorers[metric](*load_audio(str(f))) for f in files]
        raise ValueError(metric)

    while True:
        folders = args.folders
        if args.watch:
            folders = sorted(d for root in args.folders if root.exists() for d in root.iterdir())
        for folder in folders:
            if not (folder / "finish.json").exists():
                continue
            files = sorted(folder.glob("*.wav"))
            for metric in args.metrics:
                target = folder / f"{metric}.json"
                if target.exists():
                    continue
                started = time.time()
                values = score(metric, files)
                target.write_text(json.dumps({f.stem: v for f, v in zip(files, values)}, ensure_ascii=False))
                print(folder.name, metric, len(files), f"{time.time() - started:.0f}s", flush=True)
        if not args.watch:
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
