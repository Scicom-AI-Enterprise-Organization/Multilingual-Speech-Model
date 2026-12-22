# Drama 3 LoRA: Manglish / Malay

Released: [Scicom-intl/Drama-3-Malaysian](https://huggingface.co/Scicom-intl/Drama-3-Malaysian).

LoRA fine-tune of [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) (35B MoE, 3B active)
on a private expressive set: 10,899 clips, two voices, subsets `default` + `call_centre`. Fish publishes no training code; the
trainer runs on their own PyTorch model from `fish-speech`, pinned in `setup.sh`.

```bash
WORK=/data/drama3 bash setup.sh                    # venv, fish-speech, 41.5 GB of weights
cp speakers.example.json speakers.json             # then put in the real speaker_name values
DATASET=org/name HF_TOKEN=... WORK=/data/drama3 GPUS=0 bash run.sh  # tests, data, train, samples, merge
```

## Text: ElevenLabs style -> Drama 3 style (`drama3_style.py`)

Drama 3 takes one free-form bracket per delivery and separate brackets for sounds, placed where the
sound happens. The words never change; an unknown tag is an error.

| `expressive_transcription` | trained on |
|---|---|
| `[Malaysian English accent, Manglish] [annoyed] …` | `[annoyed, Malaysian accent] …` |
| `[Malaysian English accent, Manglish] …` | `[Malaysian accent] …` |
| `[Malaysian English accent, Manglish] [sighs] …` | `[Malaysian accent] [sighs] …` |
| `… [whispers] …` | `[whisper, Malaysian accent] …` |
| `… [hesitant] [clears throat] …` | `[hesitant, Malaysian accent] [clears throat] …` |
| `… [warm] … Mr Ahmad? [laughs softly]` | `[warm, Malaysian accent] … Mr Ahmad? [laughs softly]` |
| `[strong Singaporean accent] …` | `[Singaporean accent] …` |

`python prepare_data.py --out review --text-only` writes every line before / after to `review.tsv`.
Fish documents no accent tag, so the accent word is one the model learns here.

## Speaker

`speaker_name` becomes Drama 3's own speaker token through `speakers.json`, so a voice is picked with
no reference clip and no server change. `speakers.json` is not in git:

| `speaker_name` | prompt | |
|---|---|---|
| `MALE_VOICE_ID` | `<\|speaker:0\|> [warm, Malaysian accent] …` | male; also what an untagged request gets |
| `FEMALE_VOICE_ID` | `<\|speaker:1\|> [warm, Malaysian accent] …` | female |

30% of samples (`--ref-prob`) also get another clip of the same speaker as `[Reference 1]`, to keep
reference cloning in training.

## Training

- **Targets**: attention, Gated DeltaNet and shared-expert projections of the backbone, plus the audio
  decoder. Not the routed experts or the router: those stay FP8, so `merge_lora.py` rewrites bf16
  tensors only and the merged checkpoint loads in vLLM-Omni / SGLang-Omni like the original.
- **Loss**: CE on semantic code + `<|im_end|>`, plus mean CE over residual codebooks 1-9, equal weights
  (the report's 0.5 : 0.5). Assistant audio only; reference audio is context.
- **Memory**: the FP8 kernels have no backward, so experts load as bf16 (71 GB before activations), and
  activations take about 23 MB per row of `--batch-rows` (default 4096, two accumulated). Smaller GPUs:
  lower it and raise `--accum`, or add `--grad-checkpointing`.
- **Best adapter** = lowest held-out semantic NLL, the criterion Fish used for its SFT. Val is 2%, split
  by the words.
- **Silence**: `prepare_data.py` cuts dead air at both ends of every clip. Without that, 13% of generated
  clips said the line and then ran on in silence. `--eos-weight` counts the stop token more than once.
- `--keep-all` keeps every evaluation's adapter, `--init` starts from another adapter.
- AdamW, not the repo's SOAP: that sweep was full-weight pretraining, not low-rank factors.
- No MoE balancing loss (the router is frozen).
- Clips with more than 25 characters per second of audio are dropped: broken renders (13 of 10,899).

## Merging and scoring

The adapter moves the voice and accent, and flattens the acting. `lora.combine_adapters` sums adapters at
any strength, whole or by part (`"^backbone"`, `"^audio_decoder"`), into one adapter for `merge_lora.py`.

```bash
python eval_generate.py --base ckpt --lines dev.jsonl --configs configs.jsonl --out eval/dev
python eval_score.py eval/dev/* --lines dev.jsonl --speaker-ref eval/ref/ref --speaker-ref-lines ref.jsonl
python eval_report.py eval/dev --lines dev.jsonl
```

`eval_generate.py` renders many adapters, strengths and sampling settings from one loaded model.
`eval_score.py` runs in its own environment (transformers 4) and scores words, tags, speaker similarity
(TitaNet), SOTA-MOS and dead air. Pick on lines that were never voiced; `<data>/test_ids.txt` lists the
rows that neither train nor select, and those are only for the final comparison.

120 development lines, first run at step 700 (full strength: step 500):

| | CER | speaker | MOS | style heard | dead air |
|---|---|---|---|---|---|
| Drama 3 | 0.044 | 0.257 | 2.80 | 0.57 | 1% |
| audio decoder only | 0.036 | 0.358 | 2.90 | 0.54 | 0% |
| backbone only | 0.035 | 0.700 | 2.99 | 0.28 | 11% |
| 50% strength | 0.030 | 0.551 | 3.08 | 0.36 | 2% |
| 70% strength | 0.036 | 0.716 | 3.07 | 0.36 | 8% |
| full strength | 0.031 | 0.771 | 3.07 | 0.26 | 13% |

`Expressive-Tags-Whisper-Large-V3` heard clips like these in training, so `Melati-Tags` is the judge.
Style heard rests on 69 tags: a gap under about 0.1 is noise.

`test_finetune.py` runs on a CPU: the training loss equals the NLL of Fish's cached serving path, the
merged checkpoint equals the adapter with experts byte-identical, and resume is exact.

## Licence

The Fish Audio Community License covers research and non-commercial use, and commercial use only below
USD 500,000 annual revenue (affiliates included). Hosted TTS needs a separate licence at any size.
A distributed merge must keep the licence and `NOTICE`, and show "Built with Fish Audio".
