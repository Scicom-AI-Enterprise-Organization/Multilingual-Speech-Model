"""One table from eval_score.py's files.

    python eval_report.py --lines dev.jsonl eval/dev

cer / wer   against the script, by the ASR model named in --asr
spk         TitaNet cosine to the speaker's centroid of training originals
mos         SOTA-MOS
tag         share of lines whose requested style or sound the tagger hears (scorable styles only)
false       share of lines without a style where the tagger hears an emotion anyway
over        share of clips with more than a second of dead air at the end, or never finished
score       mean of 1 - cer, spk, mos / 5 and tag: fixed before any result, picks between configs
"""

import argparse
import json
import re
from pathlib import Path

import jiwer
import numpy as np

# What counts as hearing a requested tag. Styles the taggers have no word for (warm, firm,
# reassuring, ...) are not scored.
ACCEPT = {
    "happy": "<happy> [laughs]", "excited": "<happy> <surprised>", "cheerful": "<happy>",
    "laughing": "[laughs] <happy>", "angry": "<angry>", "frustrated": "<angry>",
    "annoyed": "<angry>", "shouting": "<loud> <angry> [screams]", "sad": "<sad> [cries]",
    "crying": "[cries] <sad>", "disappointed": "<sad>", "scared": "<fearful>",
    "surprised": "<surprised>", "whisper": "<whisper> <soft>",
    "sighs": "[sighs] [breathes]", "laughs softly": "[laughs]", "clears throat": "[clears throat]",
}  # fmt: skip
EMOTIONS = "<happy> <sad> <angry> <surprised> <fearful> <disgusted>".split()

ONES = {
    "english": "zero one two three four five six seven eight nine".split(),
    "malay": "kosong satu dua tiga empat lima enam tujuh lapan sembilan".split(),
}


def number(n: int, language: str) -> str:
    ones = ONES[language]
    if n < 10:
        return ones[n]
    if language == "malay":
        if n == 10:
            return "sepuluh"
        if n < 20:
            return ("se" if n == 11 else ones[n - 10] + " ") + "belas"
        for size, word in ((1000000, "juta"), (1000, "ribu"), (100, "ratus"), (10, "puluh")):
            if n >= size:
                head = "se" + word if n // size == 1 and size < 1000000 else number(n // size, language) + " " + word
                return head + (" " + number(n % size, language) if n % size else "")
    teens = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
    if n < 20:
        return teens[n - 10]
    if n < 100:
        return tens[n // 10] + (" " + ones[n % 10] if n % 10 else "")
    for size, word in ((1000000, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{number(n // size, language)} {word}" + (" " + number(n % size, language) if n % size else "")


def words(text: str, language: str) -> str:
    """Lower case, no tags or punctuation, a word said twice in a row kept once, no 'and'."""
    text = re.sub(r"\[[^\]]*\]|</?[a-z ]+>|<\|[^|]*\|>", " ", text.lower())
    out = []
    for w in re.sub(r"[^\w\s]", " ", text).split():
        if w != "and" and not (out and out[-1] == w):
            out.append(w)
    return " ".join(out)


def best_reading(reference: str, heard: str, language: str) -> str:
    """The transcript with each number spelled as a value or digit by digit, whichever was read.

    Whisper writes 3722 for "three seven two two" and for "three thousand ...": the audio is right
    either way, so the reading nearer the script counts. A wrong digit is wrong in both.
    """
    text = re.sub(r"\brm\s*(\d[\d,.]*)", r"\1 ringgit", heard.lower())
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = text.replace("%", " percent " if language == "english" else " peratus ")
    pieces = re.split(r"(\d+)", text)
    for i in range(1, len(pieces), 2):
        digits = pieces[i]
        options = [" ".join(number(int(d), language) for d in digits)]
        if len(digits) < 8:
            options.append(number(int(digits), language))
        pieces[i] = min(
            options,
            key=lambda o: jiwer.cer(reference, words(" ".join([*pieces[:i], o, *pieces[i + 1 :]]), language) or "-"),
        )
    return words(" ".join(pieces), language)


def requested(text: str) -> list[str]:
    tags = [t.strip() for group in re.findall(r"\[([^\]]*)\]", text) for t in group.split(",")]
    return [t for t in tags if not t.endswith("accent")]


def file_id(line_id: str, seed: int) -> str:
    return f"{re.sub(r'[^A-Za-z0-9-]', '_', line_id)}.{seed}"


def swapped(similarity: dict[str, float], speaker: int) -> bool:
    """The clip is nearer another speaker than its own. The average similarity hides these."""
    return max(similarity, key=similarity.get) != str(speaker)


def summarize(folder: Path, lines: dict[str, dict], asr: str, tagger: str) -> dict:
    data = {m: json.loads((folder / f"{m}.json").read_text()) for m in ("finish", "asr", "spk", "mos", "length")}
    refs, hyps, hit, false, over = [], [], [], [], []
    for name, finish in data["finish"].items():
        line = lines[name]
        heard = data["asr"].get(name, {asr: "", tagger: ""})
        refs.append(words(line["transcription"], line["language"]))
        hyps.append(best_reading(refs[-1], heard[asr], line["language"]))
        tags = requested(line["drama3_transcription"])
        for tag in tags:
            if tag in ACCEPT:
                accept = re.findall(r"<[^>]+>|\[[^\]]+\]", ACCEPT[tag])
                hit.append(any(a in heard[tagger] for a in accept))
        if not tags:
            false.append(any(e in heard[tagger] for e in EMOTIONS))
        over.append(finish in ("length", "empty") or data["length"][name][1] > 1)
    spk = [data["spk"][n][str(lines[n]["speaker_id"])] for n in data["spk"]]
    swap = [swapped(data["spk"][n], lines[n]["speaker_id"]) for n in data["spk"]]
    out = {
        "cer": jiwer.cer(refs, hyps), "wer": jiwer.wer(refs, hyps), "spk": np.mean(spk),
        "mos": np.mean(list(data["mos"].values())), "tag": np.mean(hit) if hit else 0.0,
        "false": np.mean(false) if false else 0.0, "over": np.mean(over),
        "swap": np.mean(swap),
    }  # fmt: skip
    out["score"] = np.mean([1 - out["cer"], out["spk"], out["mos"] / 5, out["tag"]])
    return {k: float(v) for k, v in out.items()} | {"clips": len(refs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", type=Path)
    p.add_argument("--lines", type=Path, required=True)
    p.add_argument("--asr", default="melati")
    p.add_argument("--tagger", default="melati")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    lines = {file_id(x["id"], s): x for x in map(json.loads, args.lines.read_text().splitlines()) for s in range(16)}
    done = [d for d in args.root.iterdir() if all((d / f"{m}.json").exists() for m in ("finish", "asr", "spk", "mos", "length"))]
    table = {d.name: summarize(d, lines, args.asr, args.tagger) for d in done}
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))
    keys = ["score", "cer", "wer", "spk", "mos", "tag", "false", "over", "swap", "clips"]
    print(f"{'config':34s}" + "".join(f"{k:>8s}" for k in keys))
    for name, row in sorted(table.items(), key=lambda x: -x[1]["score"]):
        print(f"{name:34s}" + "".join(f"{row[k]:8d}" if k == "clips" else f"{row[k]:8.3f}" for k in keys))


if __name__ == "__main__":
    main()
