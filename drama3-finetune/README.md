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

30% of samples (`--ref-prob`) also get another clip of the same speaker as `[Reference 1]`. With two
speakers this does not keep voice cloning (see below).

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

**Strength**, 120 development lines, first run (`--r 32 --lr 1e-4`, untrimmed clips) at step 700:

| | CER | speaker | MOS | style heard | dead air | male lines in the female voice |
|---|---|---|---|---|---|---|
| Drama 3 | 0.044 | 0.257 | 2.80 | 0.57 | 1% | |
| audio decoder only | 0.036 | 0.358 | 2.90 | 0.54 | 0% | |
| 50% strength | 0.030 | 0.551 | 3.08 | 0.36 | 2% | 31 of 60 |
| 70% strength | 0.036 | 0.716 | 3.07 | 0.36 | 8% | 1 of 60 |
| full strength (step 500) | 0.031 | 0.771 | 3.07 | 0.26 | 13% | 0 of 60 |

Below about 70% the male voice slips into the female one. The average similarity hides it, so
`eval_report.py` counts it (`swap`).

**Runs**, the same lines, three takes each (360 clips), all but the last on trimmed clips with
`--eos-weight 5`:

| | CER | speaker | style heard | dead air | swaps of 360 |
|---|---|---|---|---|---|
| **`--r 64 --lr 2e-4`, 70%** (released) | 0.032 | 0.725 | 0.35 | 0.6% | 1 |
| `--r 32 --lr 3e-4`, 70% | 0.030 | 0.726 | 0.34 | 0% | 1 |
| `--r 64 --lr 2e-4`, 60%, audio decoder 100% | 0.030 | 0.700 | 0.38 | 0% | 12 |
| first run + 1 epoch on trimmed clips, 70% | 0.031 | 0.710 | 0.35 | 0.8% | 2 |
| first run, step 700, 70% | 0.035 | 0.702 | 0.37 | 11.9% | 6 |

**Final test** of the released merge, 50 held-out rows, three takes each:

| | CER | WER | speaker | MOS | style heard | dead air | swap |
|---|---|---|---|---|---|---|---|
| Drama 3 | 0.034 | 0.125 | 0.285 | 2.81 | 0.49 | 0% | |
| released | 0.031 | 0.108 | 0.730 | 3.10 | 0.37 | 0% | 0 of 150 |
| original recordings | 0.041 | 0.129 | 0.716 | 3.05 | 0.37 | 16% | 0 of 50 |

**The fine-tune does not clone.** Given a clip of an unseen speaker it answers in one of its two voices
(similarity to the clip 0.19-0.25; the original Drama 3 0.64), although `--ref-prob` showed it references:
they were always of the same two people. Cloning needs many speakers in training.

`Expressive-Tags-Whisper-Large-V3` heard clips like these in training, so `Melati-Tags` is the judge.
Style heard rests on 69 tags: a gap under about 0.1 is noise.

## Preference tuning (`train_dpo.py`)

DPO on pairs of the merged model's own takes, a new LoRA against the same model with that LoRA off:

```bash
python train_dpo.py --base merged --pairs pairs/turns --out runs/dpo
```

A pair row has the exact prompt, `accept_codes` / `reject_codes` `[10, frames]` and `split`; see the file's
header. A conversation is one prompt with several speaker lines, so it needs nothing special. Takes with a
residual code of 1,024 or more are skipped: the model can sample them, the codec has no such entry. Make
the pairs with the same weights as `--base`, and check that the server really loaded them.

Only a 30-step trial has run on the real model: it trains, and whether it helps is not known yet.

`test_finetune.py` runs on a CPU: the training loss equals the NLL of Fish's cached serving path, the
merged checkpoint equals the adapter with experts byte-identical, and resume is exact. DPO starts
equal to its reference and learns to prefer the accepted takes.

## Licence

The Fish Audio Community License covers research and non-commercial use, and commercial use only below
USD 500,000 annual revenue (affiliates included). Hosted TTS needs a separate licence at any size.
A distributed merge must keep the licence and `NOTICE`, and show "Built with Fish Audio".
