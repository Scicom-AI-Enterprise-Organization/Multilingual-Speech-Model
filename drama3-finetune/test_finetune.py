"""CPU tests on a tiny random model in the released checkpoint's format (FP8 experts included).

    pytest -q test_finetune.py                              # needs fish-speech importable
    DRAMA3_TOKENIZER=ckpt/tokenizer.json pytest -q ...      # + the real tokenizer
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers

import lora
import train_dpo
import train_lora
from drama3_style import prompt_text, to_drama3
from eval_generate import Weights
from eval_report import best_reading, swapped, words
from fish_speech.models.text2semantic.fish_omni import generate as g
from fish_speech.models.text2semantic.fish_omni import tower as tower_module
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from merge_lora import merge
from prepare_data import trim_silence

M = "[Malaysian English accent, Manglish]"
START, BOOK, BOOKS, EOS, HIDDEN = 32, 16, 4, 2, 128


@pytest.mark.parametrize(
    "before, after",
    [
        (f"{M} [annoyed] Aiyo, why?", "[annoyed, Malaysian accent] Aiyo, why?"),
        (f"{M} Okay lah.", "[Malaysian accent] Okay lah."),
        (f"{M} [sighs] Isnin lagi.", "[Malaysian accent] [sighs] Isnin lagi."),
        (f"{M} [whispers] Shh.", "[whisper, Malaysian accent] Shh."),
        (
            f"{M} [hesitant] [clears throat] Um, sir.",
            "[hesitant, Malaysian accent] [clears throat] Um, sir.",
        ),
        (
            f"{M} [warm] Anything else? [laughs softly]",
            "[warm, Malaysian accent] Anything else? [laughs softly]",
        ),
        ("[strong Singaporean accent] [sad] No lah.", "[sad, Singaporean accent] No lah."),
    ],
)
def test_style(before, after):
    assert to_drama3(before) == after


@pytest.mark.parametrize(
    "bad", [f"{M} [yodelling] hi", f"{M} hi [annoyed] there", f"{M} [sad", M, f"{M} [sighs]"]
)
def test_style_rejects(bad):
    with pytest.raises(ValueError):
        to_drama3(bad)


def tiny_checkpoint(path):
    """Random weights under the released names; experts as FP8 blocks + scales."""
    path.mkdir()
    text = dict(
        model_type="fish_omni_text",
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rope_parameters=dict(
            rope_type="default", rope_theta=1e4, partial_rotary_factor=0.5
        ),
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=32,
    )
    decoder = dict(
        dim=HIDDEN,
        intermediate_size=64,
        n_head=2,
        n_local_heads=1,
        head_dim=16,
        norm_eps=1e-6,
        rope_base=1e4,
        rotary_percent=0.5,
        vocab_size=BOOK,
        num_codebooks=BOOKS,
        shared_enrichment_layers=2,
        n_layer=2,
        vq_backbone_codebooks=1,
        vq_feature_placement="backbone_partial",
    )
    config = dict(
        model_type="fish_omni",
        speech_template_version="reference-bracket-v1",
        text_config=text,
        audio_decoder_config=decoder,
        eos_token_id=EOS,
        semantic_start_token_id=START,
        semantic_end_token_id=START + BOOK - 1,
        quantization_config=dict(quant_method="bsgemm-moe", weight_block_size=[128, 128]),
    )
    (path / "config.json").write_text(json.dumps(config))
    special = {"<|im_end|>": EOS}
    special |= {f"<|semantic:{i}|>": START + i for i in range(BOOK)}
    vocab = {f"w{i}": i for i in range(64) if i not in special.values()} | special
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path / "tokenizer.json"))

    parsed = FishOmniConfig.from_dict(config)
    backbone = FishOmniBackbone(parsed.text, dtype=torch.float32)
    tower = tower_module.FishOmniAudioDecoder(parsed, dtype=torch.float32)
    torch.manual_seed(0)
    tensors = {}
    for root, module in (("backbone", backbone), ("audio_decoder", tower)):
        for name, p in module.named_parameters():
            if ".experts." in name:
                continue
            value = torch.randn(p.shape) * (0.02 if p.ndim == 1 else 0.1)
            if name.endswith("norm.weight") and "linear_attn.norm" in name:
                value += 1
            key = lora.checkpoint_key(f"{root}.{name.removesuffix('.weight')}")
            tensors[key if name.endswith(".weight") else key.removesuffix(".weight")] = value
    for layer in range(2):
        for expert in range(4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight"
                tensors[key] = torch.randn(128, 128).to(torch.float8_e4m3fn)
                tensors[key + "_scale_inv"] = torch.full((1, 1), 0.1)
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    return path


def load(path):
    return FishOmniModel.from_pretrained(
        path, devices=["cpu"], tower_device="cpu", dtype=torch.float32
    )


@pytest.fixture(autouse=True)
def example_speakers(monkeypatch):
    """speakers.json is not in git."""
    example = train_lora.SPEAKERS_FILE.with_name("speakers.example.json")
    monkeypatch.setattr(train_lora, "SPEAKERS_FILE", example)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return tiny_checkpoint(tmp_path_factory.mktemp("base") / "ckpt")


def random_codes(frames, seed):
    return torch.randint(0, BOOK, (BOOKS, frames), generator=torch.Generator().manual_seed(seed))


def test_loss_matches_cached_inference(ckpt, monkeypatch):
    """Teacher-forced loss == NLL under the serving path: chunked prefill, then decode_step."""
    model = load(ckpt)
    reference = [("<|speaker:0|> w5 w6", random_codes(9, 1))]
    rows, start = lora.build_rows(
        "<|speaker:0|> w7 w8", random_codes(70, 2), model.tokenizer, model.config, reference
    )
    other = lora.build_rows("w9", random_codes(20, 3), model.tokenizer, model.config)
    with torch.no_grad():
        alone = lora.compute_losses(model, lora.collate([(rows, start)]))
        padded = lora.compute_losses(model, lora.collate([other]))
        both = lora.compute_losses(model, lora.collate([(rows, start), other]))
    # Padding and batching change nothing.
    for key, counts in (("main", (71, 21)), ("codes", (70, 20))):
        mean = (alone[key] * counts[0] + padded[key] * counts[1]) / sum(counts)
        assert torch.allclose(both[key], mean, atol=1e-5)

    backbone, tower = model.backbone, model.audio_decoder
    main, codes, forced = [], [], []

    def forced_sampler(logits, *args, **kwargs):
        """Record the NLL of the true code and return it, in place of sampling."""
        kind, target = forced.pop(0)
        if kind == "code":
            codes.append(F.cross_entropy(logits.float(), target))
        return target if kind == "code" else torch.zeros(1, dtype=torch.long)

    monkeypatch.setattr(tower_module, "sample_top_k_top_p", forced_sampler)
    g.ensure_drama3_caches(model, len(rows))
    positions = torch.arange(len(rows))
    with torch.inference_mode():
        for a in range(0, start, 32):
            b = min(a + 32, start)
            embeds = tower.embed_backbone(rows[a:b], backbone.embed(rows[a:b, 0]))
            hidden = backbone(inputs_embeds=embeds[None], input_pos=positions[a:b])[0]
            end = min(b, start - 1)
            tower.prefill(
                hidden[: end - a], positions[a:end], rows[a:end], rows[a + 1 : end + 1]
            )
        hidden = hidden[-1:]
        for p in range(start - 1, len(rows) - 1):
            following = rows[p + 1 : p + 2]
            logits = backbone.compute_logits(hidden)
            main.append(F.cross_entropy(logits.float(), following[:, 0]))
            if following[0, 0] == EOS:
                break
            # Both main-token draws return candidate 0; the forced main comes from the logits.
            pinned = torch.full_like(logits, -1e9)
            pinned[0, following[0, 0]] = 0
            forced += [("main", None), ("main", None)]
            forced += [("code", following[:, k]) for k in range(2, BOOKS + 1)]
            monkeypatch.setattr(
                tower, "main_candidates", following[:, 0].clone(), raising=False
            )
            sampled = tower.decode_step(
                pinned,
                hidden,
                positions[p : p + 1],
                rows[p : p + 1],
                rows[: p + 1, 0],
                temperature=1.0,
                top_k=1,
                top_p=1.0,
            )
            assert torch.equal(sampled, following)
            embeds = tower.embed_backbone(following, backbone.embed(following[:, 0]))
            hidden = backbone(
                inputs_embeds=embeds[None], input_pos=positions[p + 1 : p + 2]
            )[0]
    assert len(main) == 71 and len(codes) == 70 * (BOOKS - 1)
    assert torch.allclose(torch.stack(main).mean(), alone["main"], atol=1e-4)
    assert torch.allclose(torch.stack(codes).mean(), alone["codes"], atol=1e-4)


def data_rows():
    rows = []
    for i in range(12):
        rows.append(
            dict(
                id=str(i),
                speaker_id=i % 2,
                transcription=f"w{5 + i}",
                drama3_transcription=f"[sad] w{5 + i}",
                codes=random_codes(12 + i, i).to(torch.int16),
            )
        )
    return {"train": rows[:10], "val": rows[10:]}


def run_args(out, *extra):
    out.mkdir(exist_ok=True)
    return train_lora.parse_args(
        ["--base", "-", "--data", "-", "--out", str(out), "--device", "cpu"]
        + "--r 4 --alpha 8 --lr 1e-2 --warmup 2 --batch-rows 150 --accum 1 --log-every 1".split()
        + list(extra)
    )


def test_train_merge_serve(ckpt, tmp_path):
    out = tmp_path / "run"
    model = load(ckpt)
    frozen = {n: p.clone() for n, p in model.named_parameters()}
    train_lora.train(model, data_rows(), run_args(out, "--max-steps", "8", "--eval-every", "4"))
    log = [json.loads(line) for line in open(out / "log.jsonl")]
    steps = [m for m in log if "semantic" in m]
    assert steps[-1]["semantic"] < steps[0]["semantic"]
    assert steps[-1]["codes"] < steps[0]["codes"]
    for name, p in model.named_parameters():
        if ".lora_" not in name:
            assert torch.equal(p, frozen[name.replace(".base.weight", ".weight")]), name
    # Every adapter matrix trained, tower and linear attention included.
    assert all(p.any() for n, p in model.named_parameters() if n.endswith("lora_B"))

    model.eval()
    batch = lora.collate(
        [lora.build_rows("<|speaker:1|> w9", random_codes(15, 9), model.tokenizer, model.config)]
    )
    with torch.no_grad():
        expected = lora.compute_losses(model, batch)
        applied = load(ckpt)
        before = lora.compute_losses(applied, batch)
        lora.apply_adapter(applied, out / "last")
        merge(ckpt, out / "last", tmp_path / "merged")
        merged = lora.compute_losses(load(tmp_path / "merged"), batch)
        for key in ("main", "codes"):
            assert not torch.allclose(before[key], expected[key], atol=1e-2)
            assert torch.allclose(merged[key], expected[key], atol=1e-4)
            assert torch.allclose(
                lora.compute_losses(applied, batch)[key], expected[key], atol=1e-4
            )
    private = json.loads((out / "last" / "adapter_config.json").read_text())["speakers"]
    shipped = (tmp_path / "merged" / "speakers.json").read_text()
    assert "<|speaker:0|>" in shipped and not any(name in shipped for name in private)
    a, b = (load_file(str(d / "model.safetensors")) for d in (ckpt, tmp_path / "merged"))
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
        if ".experts." in key:
            assert torch.equal(a[key].view(torch.uint8), b[key].view(torch.uint8))


def test_resume_and_checkpointing_are_exact(ckpt, tmp_path):
    """6 steps == 3 steps + resume for 3 more, and checkpointing leaves gradients unchanged."""
    common = ["--dropout", "0", "--eval-every", "3", "--epochs", "1"]
    states = []
    for name, stages in (
        ("whole", [["--max-steps", "6"]]),
        ("ckpt", [["--max-steps", "6", "--grad-checkpointing"]]),
    ):
        for stage in stages:
            model = load(ckpt)
            train_lora.train(model, data_rows(), run_args(tmp_path / name, *common, *stage))
        states.append(lora.lora_state(model))
    # Resume from step 3 of the same 6-step schedule.
    real_save, saved = torch.save, SimpleNamespace(done=False)

    class Stop(Exception):
        pass

    def save_then_stop(*args, **kwargs):
        real_save(*args, **kwargs)
        raise Stop

    torch.save = save_then_stop
    try:
        with pytest.raises(Stop):
            train_lora.train(
                load(ckpt),
                data_rows(),
                run_args(tmp_path / "split", *common, "--max-steps", "6"),
            )
    finally:
        torch.save = real_save
    model = load(ckpt)
    train_lora.train(
        model,
        data_rows(),
        run_args(tmp_path / "split", *common, "--max-steps", "6", "--resume"),
    )
    states.append(lora.lora_state(model))
    for state in states[1:]:
        for key, value in states[0].items():
            assert torch.allclose(value, state[key], atol=1e-5), key


@pytest.mark.skipif("DRAMA3_TOKENIZER" not in os.environ, reason="real tokenizer not given")
def test_real_tokenizer():
    tokenizer = Tokenizer.from_file(os.environ["DRAMA3_TOKENIZER"])
    config = SimpleNamespace(
        audio_decoder=SimpleNamespace(num_codebooks=10, vocab_size=4096),
        semantic_start_token_id=248099,
        semantic_end_token_id=252194,
        eos_token_id=248046,
    )
    codes = torch.zeros((10, 3), dtype=torch.int16)
    for index in (0, 1):
        text = prompt_text(index, "[annoyed, Malaysian accent] Aiyo.")
        rows, start = lora.build_rows(text, codes, tokenizer, config)
        ids = rows[:start, 0].tolist()
        assert ids.count(tokenizer.token_to_id(f"<|speaker:{index}|>")) == 1
        assert text in tokenizer.decode(ids, skip_special_tokens=False)
        assert rows[start:, 0].tolist() == [248099] * 3 + [248046]


def test_combined_adapter_is_the_weighted_sum(ckpt, tmp_path):
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = load(ckpt)
        for p in lora.inject_lora(model, r=4, alpha=8, dropout=0.0, targets="all"):
            torch.nn.init.normal_(p, std=0.01)
        paths.append(tmp_path / f"a{seed}")
        lora.save_adapter(model, paths[-1], {"r": 4, "alpha": 8, "speakers": {}})
    lora.combine_adapters([(paths[0], 0.7), (paths[1], 0.5)], tmp_path / "sum")
    one, two, both = (lora.adapter_deltas(p) for p in (*paths, tmp_path / "sum"))
    assert both.keys() == one.keys()
    for name, (b, a) in both.items():
        want = 0.7 * one[name][0] @ one[name][1] + 0.5 * two[name][0] @ two[name][1]
        torch.testing.assert_close(b @ a, want)
    lora.combine_adapters([(paths[0], 1.0, r"^backbone")], tmp_path / "part")
    part = lora.adapter_deltas(tmp_path / "part")
    assert part.keys() == {n for n in one if n.startswith("backbone")} and len(part) < len(one)
    # The in-place switch used for scoring must land on the same weights and undo itself.
    model = load(ckpt)
    before = {n: p.clone() for n, p in model.named_parameters()}
    switch = Weights(model)
    switch.set([[paths[0], 0.7], [paths[1], 0.5]])
    merged = load(ckpt)
    lora.apply_adapter(merged, tmp_path / "sum")
    for (n, p), q in zip(model.named_parameters(), merged.parameters()):
        torch.testing.assert_close(p, q, msg=n)
    switch.set([])
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_init_starts_from_the_adapter(ckpt, tmp_path):
    first = run_args(tmp_path / "a", "--max-steps", "4", "--eval-every", "4", "--keep-all")
    train_lora.train(load(ckpt), data_rows(), first)
    assert (tmp_path / "a" / "step-4" / "adapter.safetensors").exists()
    end = json.loads((tmp_path / "a" / "log.jsonl").read_text().splitlines()[-1])
    second = run_args(tmp_path / "b", "--max-steps", "1", "--init", str(tmp_path / "a" / "last"))
    train_lora.train(load(ckpt), data_rows(), second)
    start = json.loads((tmp_path / "b" / "log.jsonl").read_text().splitlines()[0])
    assert start["step"] == 0 and abs(start["val_main"] - end["val_main"]) < 1e-5


def test_eos_weight(ckpt):
    model, rows = load(ckpt), data_rows()["train"][:3]
    batch = lora.collate(
        [lora.build_rows("hi there", r["codes"], model.tokenizer, model.config) for r in rows]
    )
    with torch.no_grad():
        plain, heavy = (lora.compute_losses(model, batch, w) for w in (1.0, 5.0))
    frames, ends = sum(r["codes"].shape[1] for r in rows), len(rows)
    for losses, w in ((plain, 1), (heavy, 5)):
        want = (losses["semantic"] * frames + w * losses["eos"] * ends) / (frames + w * ends)
        torch.testing.assert_close(losses["main"], want)


def test_test_rows_leave_the_training_pool(tmp_path):
    codes = torch.zeros(10, 50, dtype=torch.int16).numpy().tobytes()
    rows = [
        dict(id=f"s/{i}", split=s, transcription="hi", frames=50, codes=codes)
        for i, s in enumerate(["train", "val", "val"])
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "a.parquet")
    (tmp_path / "test_ids.txt").write_text("s/2\n")
    splits = train_lora.load_rows(tmp_path)
    assert {k: [r["id"] for r in v] for k, v in splits.items()} == {
        "train": ["s/0"], "val": ["s/1"], "test": ["s/2"]
    }


def test_trim_silence():
    rate = 1000
    sound = np.full(500, 0.1, dtype=np.float32)
    quiet = lambda n: np.zeros(n, dtype=np.float32)
    assert len(trim_silence(np.concatenate([quiet(300), sound, quiet(2000)]), rate)) == 650
    assert len(trim_silence(np.concatenate([quiet(20), sound, quiet(30)]), rate)) == 550
    assert len(trim_silence(quiet(400), rate)) == 400
    # A pause inside the line stays.
    assert len(trim_silence(np.concatenate([sound, quiet(900), sound]), rate)) == 1900


def test_numbers_are_scored_as_read():
    reference = words("My number is zero one three, nine two two, flat three hundred and nine.", "english")
    heard = best_reading(reference, "My number is 013922, flat 309.", "english")
    assert heard == reference
    assert best_reading(words("Baki seratus sembilan puluh lima", "malay"), "Baki 195", "malay") == (
        "baki seratus sembilan puluh lima"
    )
    # A wrong number stays wrong.
    assert best_reading(reference, "My number is 013, 921, flat 309.", "english") != reference


def test_adapter_off_and_cut_off_takes(ckpt):
    model = load(ckpt)
    full = lora.build_rows("w9", random_codes(20, 3), model.tokenizer, model.config)
    cut = lora.build_rows("w9", random_codes(20, 3), model.tokenizer, model.config, ended=False)
    with torch.no_grad():
        (main, is_end, codes), (main_cut, no_end, codes_cut) = lora.token_losses(
            model, lora.collate([full, cut])
        )
        assert is_end.sum() == 1 and not no_end.any()
        assert torch.allclose(main[:-1], main_cut, atol=1e-5)  # the same frames, minus the stop
        assert torch.allclose(codes, codes_cut, atol=1e-5)
        lora.inject_lora(model, r=4, alpha=8, dropout=0.0, targets="all")
        for n, p in model.named_parameters():
            if n.endswith("lora_B"):
                p.normal_(std=0.1)
        batch = lora.collate([full])
        with lora.adapter_off(model):
            assert torch.allclose(lora.token_losses(model, batch)[0][0], main, atol=1e-5)
        assert not torch.allclose(lora.token_losses(model, batch)[0][0], main, atol=1e-2)


def pair_file(folder, rows):
    folder.mkdir()
    for row in rows:
        for side in ("accept", "reject"):
            row[f"{side}_codes"] = row[f"{side}_codes"].tolist()
    pq.write_table(pa.Table.from_pylist(rows), folder / "a.parquet")


def test_dpo_prefers_the_accepted_takes(ckpt, tmp_path):
    rows = [
        dict(
            expressive_transcription=f"<|speaker:0|> w{5 + i % 3} w7\n<|speaker:1|> w8",  # two turns
            accept_codes=random_codes(12 + i, i),
            reject_codes=random_codes(16 + i, 50 + i),
            reject_finish_reason="length" if i == 1 else "eos",
            accept_made_with_reference_clips=i == 2,
            split="train" if i < 8 else "test",
        )
        for i in range(10)
    ]
    rows.append({**rows[0], "accept_codes": random_codes(12, 0).clone()})
    rows[-1]["accept_codes"][2, 3] = 4000  # not a code of that codebook
    pair_file(tmp_path / "pairs", rows)
    model = load(ckpt)
    pairs = train_dpo.load_pairs([tmp_path / "pairs"], model.config, 100)
    assert (len(pairs["train"]), len(pairs["test"])) == (8, 2)
    assert [e for _, _, (_, e) in pairs["train"]].count(False) == 1
    fewer = train_dpo.load_pairs([tmp_path / "pairs"], model.config, 100, skip_reference_made=True)
    assert len(fewer["train"]) == 7

    args = train_dpo.parse_args(
        ["--base", "-", "--pairs", "-", "--out", str(tmp_path), "--device", "cpu"]
        + "--r 4 --alpha 8 --lr 1e-2 --warmup 1 --batch-rows 600 --accum 1 --log-every 1".split()
        + "--max-steps 12 --eval-every 6 --sft-weight 0".split()
    )
    batches = train_dpo.pair_batches(pairs["train"], 600, "0")
    assert sorted(id(p) for b in batches for p in b) == sorted(id(p) for p in pairs["train"])
    train_dpo.train(model, pairs, args)
    log = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert abs(log[0]["test_margin"]) < 1e-3  # the policy starts as its reference
    assert log[0]["test_dpo"] == pytest.approx(np.log(2), abs=1e-3)
    steps = [m for m in log if "dpo" in m]
    assert steps[-1]["margin"] > 1 and steps[-1]["dpo"] < steps[0]["dpo"]
    assert (tmp_path / "step-12" / "adapter.safetensors").exists()


def test_swapped_voice():
    assert swapped({"0": 0.3, "1": 0.6}, 0) and not swapped({"0": 0.3, "1": 0.6}, 1)
