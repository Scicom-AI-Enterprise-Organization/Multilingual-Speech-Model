"""ElevenLabs v3 `expressive_transcription` -> Drama 3 prompt text.

ElevenLabs stacks one bracket per attribute; Drama 3 documents ONE free-form bracket per
delivery, comma-merged ("[calm, measured storyteller voice]"), and separate brackets for sound
events, written where the sound happens ("[sighs] Fine. ... [laughs] Well"):

    [Malaysian English accent, Manglish] [annoyed] Pak Cik ...  ->  [annoyed, Malaysian accent] Pak Cik ...
    [Malaysian English accent, Manglish] [sighs] Isnin lagi weh.  ->  [Malaysian accent] [sighs] Isnin lagi weh.
    [Malaysian English accent, Manglish] [warm] ... Mr Ahmad? [laughs softly]
                                        ->  [warm, Malaysian accent] ... Mr Ahmad? [laughs softly]

The words are never touched. A tag missing from the tables raises: a new ElevenLabs render must
extend them on purpose instead of leaking a foreign tag into training.
"""

import json
import re
from pathlib import Path

# The accent bracket was a rendering instruction, sent on the Malay lines too, so it names the
# accent only; the language is already in the words.
ACCENTS = {
    "Malaysian English accent, Manglish": "Malaysian accent",
    "strong Singaporean accent": "Singaporean accent",
}
# How the whole line is spoken. Fish's own examples use [whisper], [angry], [laughing].
STYLES = {"whispers": "whisper"} | {
    name: name
    for name in (
        "angry annoyed apologetic cheerful crying curious disappointed embarrassed empathetic "
        "excited firm frustrated happy hesitant laughing nervous reassuring relieved sad "
        "sarcastic scared shouting surprised warm"
    ).split()
}
# A sound at one point of the line.
EVENTS = {
    "sighs": "sighs",
    "laughs softly": "laughs softly",
    "clears throat": "clears throat",
}
BRACKET = re.compile(r"\[([^\[\]]*)\]")
# Not in git; copy speakers.example.json and fill in the dataset's speaker_name values.
SPEAKERS_FILE = Path(__file__).with_name("speakers.json")


def to_drama3(expressive: str) -> str:
    """Rewrite one ElevenLabs-tagged line; raises ValueError on anything unexpected."""
    styles, accents, body = [], [], []
    # split() with one group alternates text, tag, text, tag, ..., text
    for index, piece in enumerate(BRACKET.split(expressive)):
        if index % 2 == 0:
            if "[" in piece or "]" in piece or "<" in piece:
                raise ValueError(f"unbalanced bracket or markup in {expressive!r}")
            if piece.strip():
                body.append(" ".join(piece.split()))
        elif piece in EVENTS:
            body.append(f"[{EVENTS[piece]}]")
        elif piece in ACCENTS or piece in STYLES:
            if body:
                raise ValueError(f"[{piece}] is not at the start of {expressive!r}")
            (accents if piece in ACCENTS else styles).append(
                ACCENTS.get(piece) or STYLES[piece]
            )
        else:
            raise ValueError(f"unknown tag [{piece}] in {expressive!r}")
    if not any(not part.startswith("[") for part in body):
        raise ValueError(f"no words in {expressive!r}")
    direction = ", ".join(styles + accents)
    return " ".join(([f"[{direction}]"] if direction else []) + body)


def strip_tags(text: str) -> str:
    return " ".join(BRACKET.sub(" ", text).split())


def load_speakers(path: Path = SPEAKERS_FILE) -> dict[str, int]:
    """speaker_name -> N of <|speaker:N|>. Fixed on disk: the binding is what training learns."""
    speakers = {name: v["id"] for name, v in json.loads(Path(path).read_text()).items()}
    if len(set(speakers.values())) != len(speakers) or not all(
        0 <= i <= 15 for i in speakers.values()
    ):
        raise ValueError(f"{path}: ids must be unique and within 0..15")
    return speakers


def prompt_text(speaker_id: int, text: str) -> str:
    return f"<|speaker:{speaker_id}|> {text}"
