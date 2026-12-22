"""LoRA for Drama 3: injection, training forward, losses, adapter save / apply.

Built on fish-speech's own inference model (`fish_speech.models.text2semantic.fish_omni`): Fish
ships no training code. The backbone runs its cache-less path; the tower loss repeats
`FishOmniAudioDecoder.prefill` / `decode_step` with teacher forcing.
"""

import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt
from fish_speech.models.text2semantic.fish_omni.tower import TOWER_CHECKPOINT_PREFIXES

BACKBONE_TARGETS = (
    r"backbone\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate|up|down)_proj)"
)
TOWER_TARGETS = (
    r"audio_decoder\.(shared|residual)_layers\.\d+\.(eh_proj"
    r"|transformer_layer\.(attention\.(wqkv|wo)|feed_forward\.w[123]))"
)
# Never the routed experts or the router: experts are FP8 in the checkpoint, so leaving them
# alone is what lets merge.py write a checkpoint that still serves as block-FP8.
TARGETS = {
    "all": f"({BACKBONE_TARGETS})|({TOWER_TARGETS})",
    "backbone": BACKBONE_TARGETS,
}


class LoRALinear(nn.Module):
    """Frozen linear + fp32 low-rank delta."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        self.scaling = alpha / r
        self.enabled = True
        self.dropout = nn.Dropout(dropout)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    @property
    def weight(self) -> torch.Tensor:  # upstream reads .weight.dtype / .device
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(self.dropout(x.float()), self.lora_A), self.lora_B)
        return (out.float() + delta * self.scaling).to(out.dtype)


def inject_lora(
    model: nn.Module, *, r: int, alpha: float, dropout: float, targets: str
) -> list[nn.Parameter]:
    """Freeze model, wrap the target linears, return the trainable parameters."""
    model.requires_grad_(False)
    pattern = re.compile(TARGETS[targets])
    names = [n for n, m in model.named_modules() if pattern.fullmatch(n)]
    if not names:
        raise ValueError("no LoRA target matched")
    for name in names:
        parent, _, child = name.rpartition(".")
        module = model.get_submodule(name)
        assert isinstance(module, nn.Linear) and module.bias is None, name
        setattr(
            model.get_submodule(parent), child, LoRALinear(module, r, alpha, dropout)
        )
    return [p for p in model.parameters() if p.requires_grad]


@contextmanager
def adapter_off(model: nn.Module):
    """The model without its adapter: the reference model of a DPO run."""
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for layer in layers:
        layer.enabled = False
    try:
        yield
    finally:
        for layer in layers:
            layer.enabled = True


def enable_gradient_checkpointing(model: nn.Module) -> None:
    for layer in model.backbone.model.layers:
        inner = layer.forward
        layer.forward = lambda x, context, inner=inner: checkpoint(
            inner, x, context, use_reentrant=False
        )


# ---------------------------------------------------------------- data rows


def build_rows(
    text: str,
    codes: torch.Tensor,
    tokenizer,
    config,
    references: list[tuple[str, torch.Tensor]] = (),
    ended: bool = True,
) -> tuple[torch.Tensor, int]:
    """(rows [T, 1 + N], first supervised row): the serving prompt + audio frames + <|im_end|>.

    ended=False leaves <|im_end|> out: a take that was cut off never chose to stop.
    """
    prompt = build_drama3_prompt(
        text, tokenizer, config, [t for t, _ in references], [c for _, c in references]
    )
    codes = codes.long()
    audio = torch.cat((codes[:1] + config.semantic_start_token_id, codes)).T
    end = torch.zeros((1, prompt.shape[1]), dtype=torch.long)
    end[0, 0] = config.eos_token_id
    return torch.cat((prompt, audio, end) if ended else (prompt, audio)), len(prompt)


def collate(samples: list[tuple[torch.Tensor, int]]) -> dict:
    """Right-pad. Both mixers are causal, so padding cannot reach a real row."""
    rows = nn.utils.rnn.pad_sequence([r for r, _ in samples], batch_first=True)
    return {
        "rows": rows,
        "lengths": [len(r) for r, _ in samples],
        "starts": [s for _, s in samples],
    }


# ---------------------------------------------------------------- loss


def token_losses(model, batch: dict) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Per sample: NLL of each main token (semantic code or <|im_end|>), which of them are
    <|im_end|>, and NLL of residual codes [N - 1, frames]. Only the assistant turn is scored;
    reference audio is context."""
    backbone, tower = model.backbone, model.audio_decoder
    rows = batch["rows"].to(tower.device, non_blocking=True)
    size, length, width = rows.shape
    flat = rows.reshape(-1, width)
    with torch.no_grad():
        embeds = tower.embed_backbone(flat, backbone.embed(flat[:, 0]))
    hidden = backbone(inputs_embeds=embeds.view(size, length, -1)).to(tower.device)

    main_hidden, main_labels, code_losses = [], [], []
    for b, (end, start) in enumerate(zip(batch["lengths"], batch["starts"])):
        h, frames, following = hidden[b, : end - 1], rows[b, : end - 1], rows[b, 1:end]
        main_hidden.append(h[start - 1 :])
        main_labels.append(following[start - 1 :, 0])
        # Row p is labelled with frame p + 1; an <|im_end|> label has no codes.
        positions = torch.arange(end - 1, device=rows.device)
        semantic = tower.is_semantic(following[:, 0])
        state = tower.run_shared(h, following[:, 1], semantic, positions, frames)
        supervised = slice(start - 1, end - 1 - int(following[-1, 0] == tower.eos_id))
        per_book = []
        for k, (layer, head) in enumerate(
            zip(tower.residual_layers, tower.codebook_heads)
        ):
            state = layer(state, following[:, k + 1], semantic, positions)
            per_book.append(
                F.cross_entropy(
                    head(state[supervised]).float(),
                    following[supervised, k + 2],
                    reduction="none",
                )
            )
        code_losses.append(torch.stack(per_book))
    labels = torch.cat(main_labels)
    logits = backbone.compute_logits(torch.cat(main_hidden)).float()
    main = F.cross_entropy(logits, labels.to(logits.device), reduction="none")
    counts = [len(x) for x in main_labels]
    return list(zip(main.split(counts), (labels == tower.eos_id).split(counts), code_losses))


def compute_losses(model, batch: dict, eos_weight: float = 1.0) -> dict[str, torch.Tensor]:
    """Mean CE of the main token and of residual codes 1..N-1.

    eos_weight counts each <|im_end|> that many times: it is one token against ~100 frames.
    """
    samples = token_losses(model, batch)
    main, is_end, codes = (torch.cat(x, dim=-1) for x in zip(*samples))
    weights = torch.where(is_end, eos_weight, 1.0)
    return {
        "main": (main * weights).sum() / weights.sum(),
        "codes": codes.mean(),
        "semantic": main[~is_end].mean().detach(),
        "eos": main[is_end].mean().detach(),
    }


# ---------------------------------------------------------------- adapter files


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().contiguous().clone()
        for n, p in model.named_parameters()
        if ".lora_" in n
    }


def save_adapter(model: nn.Module, path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    save_file(lora_state(model), str(path / "adapter.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps(meta, indent=2))


def load_lora_weights(model: nn.Module, path: str | Path) -> None:
    """Restore a saved adapter into an already injected model (resume)."""
    state = load_file(str(Path(path) / "adapter.safetensors"))
    targets = {n: p for n, p in model.named_parameters() if ".lora_" in n}
    if state.keys() != targets.keys():
        raise ValueError("the adapter's targets differ from this model's")
    with torch.no_grad():
        for name, parameter in targets.items():
            parameter.copy_(state[name])


def adapter_deltas(
    path: str | Path, only: str = ""
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """module name -> (scaled B, A); the weight delta is their product.

    only: a regex the module name must contain, to take part of an adapter.
    """
    path = Path(path)
    meta = json.loads((path / "adapter_config.json").read_text())
    state = load_file(str(path / "adapter.safetensors"))
    scaling = meta["alpha"] / meta["r"]
    return {
        name[: -len(".lora_A")]: (state[name[:-1] + "B"] * scaling, state[name])
        for name in state
        if name.endswith(".lora_A") and re.search(only, name)
    }


def combine_adapters(parts: list[tuple], out: str | Path) -> None:
    """Weighted sum of adapters' deltas as one adapter: the ranks add up, nothing is approximated.

    parts: (path, weight) or (path, weight, only), see adapter_deltas.
    """
    loaded = [(adapter_deltas(path, *only), weight) for path, weight, *only in parts]
    names = sorted(set().union(*(deltas for deltas, _ in loaded)))
    state = {}
    for name in names:
        pairs = [(d[name], w) for d, w in loaded if name in d]
        state[f"{name}.lora_A"] = torch.cat([a for (_, a), _ in pairs]).contiguous()
        state[f"{name}.lora_B"] = torch.cat([b * w for (b, _), w in pairs], dim=1).contiguous()
    meta = json.loads((Path(parts[0][0]) / "adapter_config.json").read_text())
    meta |= {"r": 1, "alpha": 1, "combined": [[str(p), *rest] for p, *rest in parts]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "adapter.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps(meta, indent=2))


@torch.no_grad()
def apply_adapter(model: nn.Module, path: str | Path) -> None:
    """Add an adapter into a plain (not injected) model's weights, in memory."""
    for name, (b, a) in adapter_deltas(path).items():
        weight = model.get_submodule(name).weight
        delta = b.to(weight.device) @ a.to(weight.device)
        weight.copy_((weight.float() + delta).to(weight.dtype))


def checkpoint_key(module_name: str) -> str:
    """FishOmniModel module name -> the released checkpoint's weight key."""
    root, _, rest = (module_name + ".weight").partition(".")
    if root == "backbone":
        if rest.startswith("model."):
            return "model.language_model." + rest[len("model.") :]
        return rest  # lm_head
    for checkpoint_prefix, prefix in TOWER_CHECKPOINT_PREFIXES.items():
        if rest.startswith(prefix):
            return checkpoint_prefix + rest[len(prefix) :]
    raise ValueError(f"no checkpoint key for {module_name}")
