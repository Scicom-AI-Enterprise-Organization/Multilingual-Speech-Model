"""Standardize the transcripts to Drama 3 style and encode the audio with Drama 3's codec.

    export DATASET=org/name HF_TOKEN=...
    python prepare_data.py --out data --text-only                 # review the text, no GPU / codec
    python prepare_data.py --out data --codec ckpt/codec.pth      # + codes, needed for training

Writes <out>/<subset>.parquet; --text-only writes <out>/review.tsv (before / after) instead.
"""

import argparse
import collections
import csv
import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from drama3_style import load_speakers, strip_tags, to_drama3

SUBSETS = {"default": "data", "call_centre": "call_centre"}  # the ones that hold audio
TEXT_COLUMNS = [
    "transcription",
    "expressive_transcription",
    "speaker_name",
    "language",
]
VAL_PERMILLE = 20


def split_of(transcription: str) -> str:
    """By the words, so a line voiced by both speakers never straddles train and val."""
    digest = hashlib.sha1(transcription.encode()).digest()
    return "val" if int.from_bytes(digest[:4], "big") % 1000 < VAL_PERMILLE else "train"


def standardize(row: dict, speakers: dict[str, int]) -> dict:
    text = to_drama3(row["expressive_transcription"])
    words = " ".join(row["transcription"].split())
    if strip_tags(text) != words:
        raise ValueError(f"words changed: {row['expressive_transcription']!r} -> {text!r}")
    if row["speaker_name"] not in speakers:
        raise ValueError(f"{row['speaker_name']!r} is not in speakers.json")
    return {
        **{c: row[c] for c in TEXT_COLUMNS},
        "drama3_transcription": text,
        "speaker_id": speakers[row["speaker_name"]],
        "split": split_of(words),
    }


def trim_silence(wave: np.ndarray, rate: int) -> np.ndarray:
    """Cut dead air at both ends, keeping 50 ms before and 100 ms after the sound.

    Clips that end in silence teach the model to go on in silence: it says the line, then misses
    <|im_end|> for seconds.
    """
    hop = rate // 100
    level = np.sqrt((wave[: len(wave) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    loud = np.nonzero(level > 0.005)[0]  # about -46 dBFS; a whisper sits near 0.07
    if not len(loud):
        return wave
    return wave[max(0, loud[0] - 5) * hop : (loud[-1] + 11) * hop]


class Encoder:
    """Same path as fish-speech's reference encoding: mono, 44.1 kHz, no loudness change."""

    def __init__(self, path: str, device: str) -> None:
        import torch
        from fish_speech.models.dac.inference import load_model

        self.torch, self.device = torch, device
        self.seconds = self.cut = 0.0
        self.codec = load_model("modded_dac_vq", path, device=device)

    def __call__(self, audio_bytes: bytes) -> np.ndarray:
        import soundfile as sf
        import torchaudio

        torch = self.torch
        wave, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        kept = trim_silence(wave, rate)
        self.seconds += len(wave) / rate
        self.cut += (len(wave) - len(kept)) / rate
        wave = torch.from_numpy(kept.copy())[None]
        if rate != self.codec.sample_rate:
            wave = torchaudio.functional.resample(wave, rate, self.codec.sample_rate)
        lengths = torch.tensor([wave.shape[-1]], device=self.device)
        with torch.inference_mode():
            codes = self.codec.encode(wave[None].to(self.device), lengths)[0][0]
        codes = codes.cpu().numpy()
        assert codes.shape[0] == 10 and codes.shape[1] > 0, codes.shape
        assert codes.min() >= 0 and codes[0].max() < 4096 and codes[1:].max() < 1024
        return codes.astype(np.int16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", default=os.environ.get("DATASET"), help="or $DATASET")
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=SUBSETS)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--codec", help="codec.pth of fishaudio/drama-3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--limit", type=int, help="rows per subset, for a smoke test")
    args = parser.parse_args()
    if not args.repo:
        parser.error("give the dataset with --repo or $DATASET")
    if not args.text_only and not args.codec:
        parser.error("--codec is required unless --text-only")

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    speakers = load_speakers()
    args.out.mkdir(parents=True, exist_ok=True)
    encoder = None if args.text_only else Encoder(args.codec, args.device)
    review, tags = [], collections.Counter()
    for subset in args.subsets:
        pattern = f"datasets/{args.repo}@{args.revision}/{SUBSETS[subset]}/*.parquet"
        columns = TEXT_COLUMNS + ([] if args.text_only else ["audio"])
        rows, started = [], time.time()
        for file in sorted(fs.glob(pattern)):
            # The audio files are read whole; text-only pulls just the text column chunks.
            source = fs.open(file) if args.text_only else io.BytesIO(fs.cat_file(file))
            index = 0
            for batch in pq.ParquetFile(source).iter_batches(128, columns=columns):
                for row in batch.to_pylist():
                    if args.limit and len(rows) >= args.limit:
                        break
                    item = standardize(row, speakers)
                    item["id"] = f"{subset}/{Path(file).stem}:{index}"
                    index += 1
                    if encoder:
                        codes = encoder(row["audio"]["bytes"])
                        item["codes"] = codes.tobytes()  # int16 [10, frames], C order
                        item["frames"] = codes.shape[1]
                    rows.append(item)
            print(f"{subset}: {len(rows)} rows, {time.time() - started:.0f}s", flush=True)
            if args.limit and len(rows) >= args.limit:
                break
        if not rows:
            raise SystemExit(f"no rows under {pattern}")
        for row in rows:
            head = row["drama3_transcription"].split("]")[0]
            tags[head + "]" if head.startswith("[") else "(none)"] += 1
        review += [(subset, r) for r in rows]
        if encoder:
            pq.write_table(pa.Table.from_pylist(rows), args.out / f"{subset}.parquet")
    if encoder:
        print(f"{encoder.cut / 60:.0f} min of silence cut from {encoder.seconds / 3600:.1f} h")
    print(f"{len(review)} rows;", collections.Counter(r["split"] for _, r in review))
    for tag, count in tags.most_common():
        print(f"  {count:5d}  {tag}")
    if args.text_only:
        with open(args.out / "review.tsv", "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["subset", "split", "speaker", "before", "after"])
            for subset, r in review:
                after = f"<|speaker:{r['speaker_id']}|> {r['drama3_transcription']}"
                before = r["expressive_transcription"]
                writer.writerow([subset, r["split"], r["speaker_name"], before, after])


if __name__ == "__main__":
    main()
