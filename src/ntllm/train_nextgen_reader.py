"""Next-generation discriminative readers: single-passage and multi-passage groups.

Architecture B (main) encodes each passage once with a causal backbone,
pools 6-8 depths with a learned softmax depth mix, then applies a 2-layer
bidirectional Set Transformer over 4 style tokens per passage with a
co-prompt attention bias ``beta * log(w_ij + eps)``.  Architecture A packs
``k`` passages of one group into a single causal sequence separated by
``eos + sep`` and pools each passage's own span (forward/reverse at
inference).  ``--mode single`` is the Stage-1 external reader and, with
``--stage2``, the strict 5-fold prompt-grouped OOF reader of Section 3.5.

Checkpoint format (``adapter_and_head.safetensors`` + ``config.json`` in one
directory): every trainable parameter keyed by its full module path
(``backbone...lora_A...``, ``pool...``, ``set_head...``).  Inference swaps
these tensors into a freshly built reader on a base loaded once, so many
checkpoints can be scored sequentially on H100 or on Kaggle 2xT4 (NF4).
Only trainable (LoRA + head) tensors are stored; the base is never saved.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

# Alphabetical 18-class order (official train.csv ``model`` values, sorted).
LABELS: tuple[str, ...] = (
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
)
KNOWN_BACKBONES = (
    "Qwen/Qwen3.8-27B", "google/gemma-4-12b", "google/gemma-4-31b",
    "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-32B",
)
# Desired LoRA targets; present-leaf intersection is used per backbone.
# The ``in_proj_*``/``out_proj`` names cover Qwen3.8 Gated DeltaNet layers.
LORA_TARGET_CANDIDATES: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
)
DEFAULT_POOL_FRACTIONS: tuple[float, ...] = (0.25, 0.40, 0.55, 0.70, 0.85, 1.0)
# Word-count length bins of Section 3.3 and their exposure shares.
LENGTH_BIN_SHARES: tuple[float, ...] = (0.25, 0.30, 0.25, 0.20)
GROUP_SIZES: tuple[int, ...] = (1, 2, 4, 6, 8)
GROUP_SIZE_WEIGHTS: tuple[float, ...] = (0.20, 0.20, 0.35, 0.15, 0.10)
# 65% pure / 15% hard intruder / 10% two-topic merge / 5% duplicate / 5% noisy.
GROUP_KIND_WEIGHTS: tuple[float, ...] = (0.65, 0.15, 0.10, 0.05, 0.05)
SWAP_WEIGHT, SET_WEIGHT, PROMPT_WEIGHT = 0.15, 0.10, 0.10
EMA_DECAY = 0.95
CHECKPOINT_FORMAT = "ntllm-nextgen-reader-v1"


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def length_bin(word_count: int) -> int:
    """[40,60) [60,100) [100,160) [160,250+) in words; <40 joins bin 0."""
    if word_count < 60:
        return 0
    if word_count < 100:
        return 1
    if word_count < 160:
        return 2
    return 3


def select_layer_indices(num_layers: int, fractions: Sequence[float]) -> list[int]:
    """Hidden-state indices (1..L) for depth fractions, de-duplicated."""
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    out: list[int] = []
    for frac in fractions:
        idx = min(num_layers, max(1, round(float(frac) * num_layers)))
        if idx not in out:
            out.append(idx)
    return out


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    recalls = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.any():
            recalls.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def gpu_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1e6


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_has_bos(tokenizer: Any, backbone_name: str | None,
                    boundary_tokens: bool, *, has_bos: bool | None = None) -> bool:
    """True iff boundary encoding should prepend a BOS token.

    Only Gemma backbones get a leading BOS (their tokenizers define one);
    other causal backbones (e.g. Qwen) encode as ``body + [eos]``.
    BOS requires both a BOS and an EOS id to be defined.  An explicit
    ``has_bos`` override (e.g. inherited from a checkpoint config, whose
    local ``--base`` path may not contain "gemma") wins over name-based
    detection; both the backbone name and the tokenizer's own
    ``name_or_path`` are checked for "gemma" otherwise.
    """
    if not boundary_tokens:
        return False
    bos_ok = (getattr(tokenizer, "bos_token_id", None) is not None
              and getattr(tokenizer, "eos_token_id", None) is not None)
    if has_bos is not None:
        return bool(has_bos) and bos_ok
    names = " ".join(str(x) for x in (backbone_name,
                                     getattr(tokenizer, "name_or_path", "")) if x).lower()
    return "gemma" in names and bos_ok


def encode_texts(tokenizer: Any, texts: Sequence[str], max_len: int, *,
                 boundary_tokens: bool = False,
                 backbone_name: str | None = None,
                 has_bos: bool | None = None) -> list[list[int]]:
    """Encode in chunks to bound temporary tokenizer objects (raw text kept).

    With ``boundary_tokens=True`` each passage becomes
    ``[bos] + body[:max_len-2] + [eos]`` for Gemma (see
    :func:`resolve_has_bos`, ``has_bos=True``) or
    ``body[:max_len-1] + [eos]`` for other backbones (``has_bos=False``);
    a missing EOS id degrades gracefully to plain body encoding.  The
    default ``boundary_tokens=False`` is the legacy tokenization.
    """
    has_bos = resolve_has_bos(tokenizer, backbone_name, boundary_tokens,
                              has_bos=has_bos)
    bos_id = getattr(tokenizer, "bos_token_id", None) if has_bos else None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    suffix = [int(eos_id)] if (boundary_tokens and eos_id is not None) else []
    prefix = [int(bos_id)] if (has_bos and bos_id is not None) else []
    overhead = len(prefix) + len(suffix)
    body_cap = max(0, int(max_len) - overhead)
    out: list[list[int]] = []
    texts = list(texts)
    for start in range(0, len(texts), 2048):
        chunk = texts[start:start + 2048]
        if body_cap <= 0:
            bodies: list[list[int]] = [[] for _ in chunk]
        else:
            bodies = list(map(list, tokenizer(
                chunk, truncation=True, max_length=body_cap,
                add_special_tokens=False)["input_ids"]))
        out.extend(prefix + list(b)[:body_cap] + suffix for b in bodies)
    return out


def ensure_pad_token(tokenizer: Any) -> int:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer needs a pad token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return int(tokenizer.pad_token_id)


def separator_ids(tokenizer: Any) -> tuple[int, int]:
    """(eos, sep) ids used between packed passages; sep falls back to eos."""
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = ensure_pad_token(tokenizer)
    sep = getattr(tokenizer, "sep_token_id", None)
    if sep is None:
        cand = tokenizer.convert_tokens_to_ids("<sep>")
        sep = cand if isinstance(cand, int) and cand >= 0 else eos
    return int(eos), int(sep)


def collate_token_batch(token_lists: Sequence[Sequence[int]], pad_id: int,
                        device: torch.device | str | None = None,
                        max_len: int | None = None,
                        dtype: torch.dtype = torch.long) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad token lists; returns (input_ids, attention_mask, lengths)."""
    rows = [list(map(int, t[:max_len])) if max_len else list(map(int, t)) for t in token_lists]
    if not rows or any(len(r) == 0 for r in rows):
        raise ValueError("cannot collate an empty batch or empty passage")
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), int(pad_id), dtype=dtype)
    mask = torch.zeros((len(rows), width), dtype=dtype)
    lengths = torch.empty(len(rows), dtype=torch.long)
    for i, row in enumerate(rows):
        input_ids[i, :len(row)] = torch.tensor(row, dtype=dtype)
        mask[i, :len(row)] = 1
        lengths[i] = len(row)
    if device is not None:
        input_ids, mask, lengths = input_ids.to(device), mask.to(device), lengths.to(device)
    return input_ids, mask, lengths


# --------------------------------------------------------------------------
# Backbone loading: inner text transformer, lm_head-free, NF4 or BF16
# --------------------------------------------------------------------------
def find_text_model(model: nn.Module) -> nn.Module:
    """Locate the inner text transformer of causal/VL wrappers.

    Handles ``model.language_model`` (Qwen3.8/Gemma-4 VL wrappers),
    ``model.model.language_model``, ``model.model`` and bare text models.
    """
    def is_text(mod: Any) -> bool:
        return hasattr(mod, "layers") and (
            hasattr(mod, "embed_tokens") or hasattr(mod, "embeddings")
            or hasattr(mod, "wte") or hasattr(mod, "get_input_embeddings"))

    queue: list[nn.Module] = [model]
    seen: set[int] = set()
    while queue:
        mod = queue.pop(0)
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        for attr in ("language_model", "model", "transformer", "text_model"):
            child = getattr(mod, attr, None)
            if isinstance(child, nn.Module):
                if is_text(child):
                    return child
                queue.append(child)
        if is_text(mod):
            return mod
        queue.extend(m for _, m in mod.named_children())
    raise ValueError(f"could not find an inner text transformer in {type(model).__name__}")


def detect_target_modules(module: nn.Module, wanted: Sequence[str] | None = None) -> list[str]:
    wanted_set = set(wanted or LORA_TARGET_CANDIDATES)
    found: set[str] = set()
    for name, child in module.named_modules():
        if name.rsplit(".", 1)[-1] in wanted_set and isinstance(child, nn.Module):
            # Linear-like leaves only (peft replaces these); keep any module
            # whose class name signals a projection to be permissive.
            if any(k in type(child).__name__.lower() for k in ("linear", "conv1d", "param")) \
                    or hasattr(child, "weight"):
                found.add(name.rsplit(".", 1)[-1])
    return sorted(found)


def _model_size(config: Any, inner: nn.Module) -> tuple[int, int]:
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    if hasattr(inner, "layers"):
        layers = layers or len(inner.layers)  # type: ignore[arg-type]
    if not hidden:
        emb = inner.get_input_embeddings()  # type: ignore[attr-defined]
        hidden = int(emb.embedding_dim)
    return hidden, layers


def _prepare_mm_cfg(_cfg: Any, keep_layers: int) -> bool:
    """Strip multimodal towers / truncate layers in a loaded HF config.

    For multimodal configs (``text_config`` present) the audio/vision
    sub-configs are nulled so ``from_pretrained`` never materializes the
    unused towers; the text config's ``num_hidden_layers``/``layer_types``
    are truncated to ``keep_layers`` when requested.  Returns True when
    the config was modified (caller should pass ``config=_cfg`` with
    ``low_cpu_mem_usage=True``).  Pure config-object manipulation.
    """
    modified = False
    _tcfg = getattr(_cfg, "text_config", None) or _cfg
    if getattr(_cfg, "text_config", None) is not None:
        _cfg.audio_config = None
        _cfg.vision_config = None
        modified = True
    kl = int(keep_layers or 0)
    if kl > 0 and int(getattr(_tcfg, "num_hidden_layers", 0) or 0) > kl:
        _tcfg.num_hidden_layers = kl
        layer_types = getattr(_tcfg, "layer_types", None)
        if layer_types is not None:
            _tcfg.layer_types = list(layer_types)[:kl]
        modified = True
    return modified


def load_backbone(backbone_name: str, *, quant: str = "none",
                  compute_dtype: torch.dtype = torch.bfloat16,
                  device: torch.device | str = "cuda:0",
                  device_map: Any = None, local_files_only: bool = False,
                  attn_implementation: str = "sdpa",
                  gradient_checkpointing: bool = False,
                  keep_layers: int = 0) -> tuple[nn.Module, nn.Module, int, int, list[int]]:
    """Load lm_head-free text backbone; returns (outer, inner, hidden, layers, indices)."""
    from transformers import AutoModel

    kwargs: dict[str, Any] = {"attn_implementation": attn_implementation,
                              "local_files_only": bool(local_files_only)}
    try:
        kwargs["dtype"] = compute_dtype
    except Exception:  # pragma: no cover - very old transformers
        kwargs["torch_dtype"] = compute_dtype
    is_prequant = False
    _cfg = None
    try:
        from transformers import AutoConfig
        _cfg = AutoConfig.from_pretrained(backbone_name, local_files_only=bool(local_files_only))
        is_prequant = getattr(_cfg, "quantization_config", None) is not None
    except Exception:
        is_prequant = False
        _cfg = None
    if _cfg is not None and _prepare_mm_cfg(_cfg, keep_layers):
        # Pre-stripped/truncated config: avoid loading unused towers.
        kwargs["config"] = _cfg
        kwargs["low_cpu_mem_usage"] = True
    if quant == "nf4" and not is_prequant:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True)
        kwargs.pop("dtype", None)
    elif quant == "nf4" and is_prequant:
        kwargs.pop("dtype", None)
    elif quant != "none":
        raise ValueError(f"unknown quant {quant!r}; expected 'none' or 'nf4'")
    kwargs["device_map"] = device_map if device_map is not None else {"": torch.device(device)}
    try:
        outer = AutoModel.from_pretrained(backbone_name, **kwargs)
    except ValueError as _exc:
        if "does not support an attention implementation" in str(_exc) and kwargs.get("attn_implementation") != "eager":
            kwargs_e = dict(kwargs, attn_implementation="eager")
            outer = AutoModel.from_pretrained(backbone_name, **kwargs_e)
        else:
            from transformers import AutoModelForCausalLM
            outer = AutoModelForCausalLM.from_pretrained(backbone_name, **kwargs)
    except TypeError:
        from transformers import AutoModelForCausalLM
        outer = AutoModelForCausalLM.from_pretrained(backbone_name, **kwargs)
    # Drop the LM head and multimodal vision/audio towers: text attribution
    # never uses them, freeing 2-4 GB VRAM on Gemma-4 / Qwen3.8 VL wrappers.
    for attr in ("lm_head", "embed_out", "vision_tower", "audio_tower",
                 "multi_modal_projector", "visual", "vision_model", "embed_vision",
                 "embed_audio", "audio_projector"):
        for container in (outer, getattr(outer, "model", None)):
            if container is not None and attr in getattr(container, "_modules", {}):
                try:
                    setattr(container, attr, nn.Identity())
                except Exception:
                    pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    inner = find_text_model(outer)
    inner.config.use_cache = False  # type: ignore[attr-defined]
    if attn_implementation and getattr(inner.config, "_attn_implementation", None) != attn_implementation:
        try:
            inner.config._attn_implementation = attn_implementation
        except Exception:
            pass
    if keep_layers and keep_layers > 0 and hasattr(inner, "layers"):
        layers_mod = inner.layers  # type: ignore[attr-defined]
        if keep_layers < len(layers_mod):
            inner.layers = nn.ModuleList(list(layers_mod)[:keep_layers])  # type: ignore[attr-defined]
            inner.config.num_hidden_layers = keep_layers  # type: ignore[attr-defined]
            layer_types = getattr(inner.config, "layer_types", None)
            if layer_types is not None:
                inner.config.layer_types = list(layer_types)[:keep_layers]
    hidden, num_layers = _model_size(inner.config, inner)
    indices = select_layer_indices(num_layers, DEFAULT_POOL_FRACTIONS)
    if gradient_checkpointing:
        inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return outer, inner, hidden, num_layers, indices


def load_tokenizer(backbone_name: str, tokenizer_name: str | None = None,
                   local_files_only: bool = False) -> Any:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name or backbone_name,
                                        local_files_only=local_files_only)
    ensure_pad_token(tok)
    return tok


def apply_peft(inner: nn.Module, *, r: int, alpha: int, dropout: float,
               targets: Sequence[str] | None,
               gradient_checkpointing: bool = False, kbit: bool = False) -> nn.Module:
    from peft import LoraConfig, get_peft_model
    if kbit:  # NF4 QLoRA: freeze base, upcast 1D norms only (keep huge 2D PLE/embed tables in fp16/bf16)
        for p in inner.parameters():
            p.requires_grad_(False)
            if p.ndim == 1 and p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.to(torch.float32)
        if gradient_checkpointing:
            try:
                inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                inner.enable_input_require_grads()
            except Exception:
                pass
    found = detect_target_modules(inner, targets)
    if not found:
        raise ValueError("no LoRA target linear modules found in backbone")
    cfg = LoraConfig(r=int(r), lora_alpha=int(alpha), lora_dropout=float(dropout),
                     bias="none", target_modules=found)
    # Guard against incompatible preinstalled torchao (e.g. 0.10.0 < 0.16.0 on Kaggle)
    try:
        import peft.import_utils as _piu
        _piu.is_torchao_available = lambda *a, **k: False
        import peft.tuners.lora.torchao as _ptao
        _ptao.is_torchao_available = lambda *a, **k: False
    except Exception:
        pass
    model = get_peft_model(inner, cfg, autocast_adapter_dtype=True)
    if gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        except Exception:
            pass
    return model


# --------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------
def _body_bounds(length: int, *, boundary_tokens: bool, has_bos: bool) -> tuple[int, int]:
    """(start, end) of the body-token span inside a passage of ``length``.

    Boundary mode excludes a leading BOS (Gemma only) and the trailing
    EOS from the mean pool, falling back to all non-pad tokens when the
    passage is too short (``length <= 2``).  Legacy mode keeps the
    historic exclude-position-0 span.
    """
    length = max(0, int(length))
    if length == 0:
        return (0, 0)
    if boundary_tokens and length <= 2:
        return (0, length)
    start = 0 if (boundary_tokens and not has_bos) else 1
    end = length - 1 if boundary_tokens else length
    if end <= start:
        return (0, length)
    return (start, end)


def _span_bounds_body(start: int, end: int) -> list[tuple[int, int]]:
    """Four style spans (global / first-quarter / middle-half / last) over a body span."""
    start, end = int(start), int(end)
    span_len = max(1, end - start)
    if span_len == 1:
        return [(start, end)] * 4
    q = max(1, span_len // 4)
    return [(start, end), (start, start + q),
            (start + q, start + max(q + 1, (3 * span_len) // 4)), (end - 1, end)]


def _parse_span(span: Sequence[int]) -> tuple[int, int, int, int]:
    """Normalise a span to ``(batch_row, body_start, body_end, eos_pos)``."""
    if len(span) == 4:
        b, s, e, eos_pos = (int(span[0]), int(span[1]), int(span[2]), int(span[3]))
    elif len(span) == 3:
        b, s, e = int(span[0]), int(span[1]), int(span[2])
        eos_pos = e - 1
    else:
        raise ValueError(f"span must be a 3- or 4-tuple, got {tuple(span)!r}")
    return b, s, e, eos_pos


class MultiLayerPoolingHead(nn.Module):
    """Per-depth LayerNorm + learned softmax depth mix + mean/last pooling.

    The depth mix is applied to the token sequence, then each passage is
    represented by masked mean-pooling (excluding position 0) concatenated
    with its last real token, projected to the style embedding ``h_i`` and
    classified into single-passage logits ``z_single``.  Four span style
    tokens (global / first-quarter / middle-half / last) come from the
    same mixed sequence for the Set Transformer head.
    """

    def __init__(self, hidden_size: int, layer_indices: Sequence[int], *,
                 num_classes: int = 18, embed_dim: int = 768, dropout: float = 0.1,
                 device: torch.device | str | None = None,
                 boundary_tokens: bool = False, has_bos: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.boundary_tokens = bool(boundary_tokens)
        self.has_bos = bool(has_bos)
        self.layer_indices = list(map(int, layer_indices))
        if not self.layer_indices:
            raise ValueError("layer_indices must be non-empty")
        dev = torch.device(device) if device is not None else None
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size, device=dev, dtype=torch.float32)
                                    for _ in self.layer_indices])
        self.depth_logits = nn.Parameter(torch.zeros(len(self.layer_indices), device=dev))
        self.proj = nn.Linear(2 * hidden_size, embed_dim, device=dev, dtype=torch.float32)
        self.classifier = nn.Linear(embed_dim, num_classes, device=dev, dtype=torch.float32)
        self.dropout = nn.Dropout(float(dropout))
        self.embed_dim = int(embed_dim)

    def mixed_sequence(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        if max(self.layer_indices) >= len(hidden_states):
            raise ValueError(f"layer index {max(self.layer_indices)} out of range for "
                             f"{len(hidden_states)} hidden states")
        weights = torch.softmax(self.depth_logits.float(), dim=0)
        mixed: torch.Tensor | None = None
        for w, idx, norm in zip(weights, self.layer_indices, self.norms):
            # device_map="auto" split backbones hold layers on several GPUs;
            # pull each selected hidden state onto the head's device.
            term = norm(hidden_states[idx].to(norm.weight.device).float()) * w
            mixed = term if mixed is None else mixed + term.to(mixed.device)
        assert mixed is not None
        return mixed

    @staticmethod
    def _span_bounds(length: int) -> list[tuple[int, int]]:
        """(start, end) of global / first-quarter / middle-half / last spans."""
        length = max(1, int(length))
        if length == 1:
            return [(0, 1)] * 4
        q = max(1, length // 4)
        return [(1, length), (1, 1 + q), (q, max(q + 1, (3 * length) // 4)), (length - 1, length)]

    def style_tokens_from(self, mixed: torch.Tensor, lengths: Sequence[int],
                          bounds: Sequence[tuple[int, int]] | None = None) -> torch.Tensor:
        rows = []
        for b, length in enumerate(lengths):
            spans = (_span_bounds_body(*bounds[b]) if bounds is not None
                     else self._span_bounds(int(length)))
            rows.append(torch.stack([mixed[b, s:e].mean(dim=0) for s, e in spans]))
        return torch.stack(rows)  # [B, 4, H]

    def embed_from_mean_last(self, mean_pool: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(torch.cat([mean_pool, last], dim=-1)))

    def forward(self, hidden_states: Sequence[torch.Tensor],
                attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        mixed = self.mixed_sequence(hidden_states)
        lengths = attention_mask.sum(dim=1).clamp(min=1)
        lengths_list = [int(x) for x in lengths.tolist()]
        bounds = [_body_bounds(ln, boundary_tokens=self.boundary_tokens,
                               has_bos=self.has_bos) for ln in lengths_list]
        mask = torch.zeros_like(attention_mask, dtype=torch.float32)
        for b, (s, e) in enumerate(bounds):
            if e > s:
                mask[b, s:e] = 1.0
        fallback = (mask.sum(dim=1) == 0)
        if bool(fallback.any()):
            mask[fallback, 0] = 1.0
        count = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean_pool = (mixed * mask.unsqueeze(-1)).sum(dim=1) / count
        # Last non-pad position: the EOS token in boundary mode, else the
        # last body token -- identical index either way.
        last_idx = (lengths - 1).clamp(min=0).long()
        last = mixed[torch.arange(mixed.shape[0], device=mixed.device), last_idx]
        h = self.embed_from_mean_last(mean_pool, last)
        return {"h": h, "logits_single": self.classifier(h),
                "style_tokens": self.style_tokens_from(
                    mixed, lengths_list,
                    bounds=bounds if self.boundary_tokens else None),
                "mean_pool": mean_pool, "last_token": last, "mixed": mixed}

    def embed_spans(self, mixed: torch.Tensor,
                    spans: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed packed spans ``(batch_row, body_start, body_end, eos_pos)``.

        Legacy 3-tuples ``(batch_row, start, end)`` are accepted with
        ``eos_pos = end - 1``.  Pooling is invariant to the batch row.
        """
        means, lasts = [], []
        width = mixed.shape[1]
        for span in spans:
            b, s, e, eos_pos = _parse_span(span)
            eos_pos = min(max(eos_pos, 0), width - 1)
            seg = mixed[b, s:e]
            if seg.shape[0] == 0:
                seg = mixed[b, eos_pos:eos_pos + 1]
            means.append(seg.mean(dim=0))
            lasts.append(mixed[b, eos_pos])
        mean_pool = torch.stack(means)
        last = torch.stack(lasts)
        h = self.dropout(self.proj(torch.cat([mean_pool, last], dim=-1)))
        return h, self.classifier(h)


class PerLayerPoolHead(nn.Module):
    """Per-layer pool-then-LayerNorm head (``head_type="per_layer_v2"``).

    For each selected layer ``l`` the body tokens are mean-pooled
    (``mean_l``) and the EOS (last non-pad) token taken (``eos_l``)
    directly from ``hidden_states[l]`` -- no per-token FP32 LayerNorm.
    Independent LayerNorms give ``mu_l``/``e_l`` and independent linear
    classifiers contribute ``z = bias + sum_l W_{l,mu}(drop(mu_l)) +
    W_{l,e}(drop(e_l))``.  The compact style embedding ``h`` and the
    4-span ``style_tokens`` come from a learned-softmax weighted sum of
    the pooled (LayerNormed) layer states/spans, so ``set_group`` mode
    works unchanged.
    """

    def __init__(self, hidden_size: int, layer_indices: Sequence[int], *,
                 num_classes: int = 18, embed_dim: int = 768, dropout: float = 0.1,
                 device: torch.device | str | None = None,
                 boundary_tokens: bool = False, has_bos: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.boundary_tokens = bool(boundary_tokens)
        self.has_bos = bool(has_bos)
        self.layer_indices = list(map(int, layer_indices))
        if not self.layer_indices:
            raise ValueError("layer_indices must be non-empty")
        dev = torch.device(device) if device is not None else None
        L = len(self.layer_indices)
        self.norms_mu = nn.ModuleList([nn.LayerNorm(hidden_size, device=dev, dtype=torch.float32)
                                       for _ in range(L)])
        self.norms_eos = nn.ModuleList([nn.LayerNorm(hidden_size, device=dev, dtype=torch.float32)
                                        for _ in range(L)])
        self.classifiers_mu = nn.ModuleList([
            nn.Linear(hidden_size, num_classes, bias=False, device=dev, dtype=torch.float32)
            for _ in range(L)])
        self.classifiers_eos = nn.ModuleList([
            nn.Linear(hidden_size, num_classes, bias=False, device=dev, dtype=torch.float32)
            for _ in range(L)])
        self.class_bias = nn.Parameter(torch.zeros(int(num_classes), device=dev))
        self.depth_logits = nn.Parameter(torch.zeros(L, device=dev))
        self.style_proj = nn.Linear(hidden_size, embed_dim, device=dev, dtype=torch.float32)
        self.dropout = nn.Dropout(float(dropout))
        self.embed_dim = int(embed_dim)

    def _check_layers(self, hidden_states: Sequence[torch.Tensor]) -> None:
        if max(self.layer_indices) >= len(hidden_states):
            raise ValueError(f"layer index {max(self.layer_indices)} out of range for "
                             f"{len(hidden_states)} hidden states")

    @staticmethod
    def _pool_layer(x: torch.Tensor, lengths_list: Sequence[int],
                    bounds: Sequence[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Body mean-pool and EOS-token extraction from one layer's sequence."""
        mask = torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=torch.float32)
        for b, (s, e) in enumerate(bounds):
            if e > s:
                mask[b, s:e] = 1.0
        fallback = mask.sum(dim=1) == 0
        if bool(fallback.any()):
            mask[fallback, 0] = 1.0
        count = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean_l = (x * mask.unsqueeze(-1)).sum(dim=1) / count
        last_idx = torch.tensor([max(0, ln - 1) for ln in lengths_list],
                                device=x.device, dtype=torch.long)
        eos_l = x[torch.arange(x.shape[0], device=x.device), last_idx]
        return mean_l, eos_l

    @staticmethod
    def _span_means(x: torch.Tensor, bounds: Sequence[tuple[int, int]]) -> torch.Tensor:
        rows = []
        for b, (s, e) in enumerate(bounds):
            spans = _span_bounds_body(s, e)
            rows.append(torch.stack([x[b, sp:ep].mean(dim=0) for sp, ep in spans]))
        return torch.stack(rows)  # [B, 4, H]

    def mixed_sequence(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Depth-weighted raw sum (no per-token LayerNorm); kept for interface parity."""
        self._check_layers(hidden_states)
        weights = torch.softmax(self.depth_logits.float(), dim=0)
        mixed: torch.Tensor | None = None
        for w, idx in zip(weights, self.layer_indices):
            term = hidden_states[idx].float() * w
            mixed = term if mixed is None else mixed + term.to(mixed.device)
        assert mixed is not None
        return mixed

    def forward(self, hidden_states: Sequence[torch.Tensor],
                attention_mask: torch.Tensor) -> dict[str, Any]:
        self._check_layers(hidden_states)
        lengths = attention_mask.sum(dim=1).clamp(min=1)
        lengths_list = [int(x) for x in lengths.tolist()]
        bounds = [_body_bounds(ln, boundary_tokens=self.boundary_tokens,
                               has_bos=self.has_bos) for ln in lengths_list]
        weights = torch.softmax(self.depth_logits.float(), dim=0)
        z = self.class_bias.float()
        pooled_list: list[torch.Tensor] = []
        mean_list: list[torch.Tensor] = []
        eos_list: list[torch.Tensor] = []
        span_list: list[torch.Tensor] = []
        for li, idx in enumerate(self.layer_indices):
            norm_mu, norm_eos = self.norms_mu[li], self.norms_eos[li]
            x = hidden_states[idx].to(norm_mu.weight.device).float()
            mean_l, eos_l = self._pool_layer(x, lengths_list, bounds)
            mu_l, e_l = norm_mu(mean_l), norm_eos(eos_l)
            w = weights[li]
            z = z + self.classifiers_mu[li](self.dropout(mu_l)) \
                + self.classifiers_eos[li](self.dropout(e_l))
            pooled_list.append(w * 0.5 * (mu_l + e_l))
            mean_list.append(w * mean_l)
            eos_list.append(w * eos_l)
            spans_l = self._span_means(x, bounds)
            span_list.append(w * norm_mu(spans_l.reshape(-1, spans_l.shape[-1]))
                             .reshape(spans_l.shape))
        pooled = sum(pooled_list)
        mean_pool = sum(mean_list)
        last = sum(eos_list)
        style_tokens = sum(span_list)
        h = self.dropout(self.style_proj(pooled))
        # "mixed" stays None: no caller reads it (checked in train/infer
        # readers), and materializing L FP32 [B, T, H] copies only burns VRAM.
        return {"h": h, "logits_single": z, "style_tokens": style_tokens,
                "mean_pool": mean_pool, "last_token": last, "mixed": None}

    def embed_spans(self, hidden_states: Sequence[torch.Tensor],
                    spans: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-layer pool-then-LN over packed spans (causal mode)."""
        self._check_layers(hidden_states)
        parsed = [_parse_span(span) for span in spans]
        weights = torch.softmax(self.depth_logits.float(), dim=0)
        z = self.class_bias.float()
        pooled_list: list[torch.Tensor] = []
        for li, idx in enumerate(self.layer_indices):
            norm_mu, norm_eos = self.norms_mu[li], self.norms_eos[li]
            x = hidden_states[idx].to(norm_mu.weight.device).float()
            width = x.shape[1]
            seg_means, eos_vecs = [], []
            for b, s, e, eos_pos in parsed:
                eos_pos = min(max(eos_pos, 0), width - 1)
                seg = x[b, s:e]
                if seg.shape[0] == 0:
                    seg = x[b, eos_pos:eos_pos + 1]
                seg_means.append(seg.mean(dim=0))
                eos_vecs.append(x[b, eos_pos])
            mu = norm_mu(torch.stack(seg_means))
            e_vec = norm_eos(torch.stack(eos_vecs))
            z = z + self.classifiers_mu[li](self.dropout(mu)) \
                + self.classifiers_eos[li](self.dropout(e_vec))
            pooled_list.append(weights[li] * 0.5 * (mu + e_vec))
        h = self.dropout(self.style_proj(sum(pooled_list)))
        return h, z


class BidirectionalSetTransformerHead(nn.Module):
    """Architecture B: 2-layer bidirectional Set Transformer over style tokens.

    Cross-passage attention carries the bias ``beta * log(w_ij + eps)``;
    tokens of the same passage attend freely.  Output adds a gated
    residual to the single logits:
    ``z = z_single + g * W[h, h-hbar_-i, h*hbar_-i, h_set]`` with
    ``g = sigmoid(a0 + a1 log n + a2 wbar_i + a3 log L_i)`` (forced to 0
    for singletons).  ``W`` is zero-initialised so training starts exactly
    at the single-passage reader.
    """

    def __init__(self, embed_dim: int, style_dim: int, *, set_dim: int = 512,
                 num_classes: int = 18, dropout: float = 0.1, num_layers: int = 2,
                 num_heads: int = 4, device: torch.device | str | None = None):
        super().__init__()
        dev = torch.device(device) if device is not None else None
        self.set_dim = int(set_dim)
        self.style_proj = nn.Linear(style_dim, set_dim, device=dev, dtype=torch.float32)
        self.token_type = nn.Embedding(4, set_dim, device=dev)
        self.h_proj = nn.Linear(embed_dim, set_dim, device=dev, dtype=torch.float32)
        layer = nn.TransformerEncoderLayer(
            d_model=set_dim, nhead=num_heads, dim_feedforward=4 * set_dim,
            dropout=float(dropout), activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers),
                                             enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(set_dim, device=dev, dtype=torch.float32)
        self.group_head = nn.Linear(4 * set_dim, num_classes, device=dev, dtype=torch.float32)
        nn.init.zeros_(self.group_head.weight)
        nn.init.zeros_(self.group_head.bias)
        self.pair_head = nn.Sequential(
            nn.Linear(2 * set_dim, set_dim, device=dev, dtype=torch.float32),
            nn.GELU(), nn.Dropout(float(dropout)),
            nn.Linear(set_dim, 1, device=dev, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(1.0, device=dev))
        self.gate_params = nn.Parameter(torch.zeros(4, device=dev))
        self.dropout = nn.Dropout(float(dropout))

    def pair_logits(self, h_proj: torch.Tensor) -> torch.Tensor:
        """Symmetric co-prompt pair logits [k, k] from projected embeddings."""
        x = h_proj.unsqueeze(1) * h_proj.unsqueeze(0)
        y = (h_proj.unsqueeze(1) - h_proj.unsqueeze(0)).abs()
        return self.pair_head(torch.cat([x, y], dim=-1)).squeeze(-1)

    def forward(self, h: torch.Tensor, style_tokens: torch.Tensor,
                token_lengths: Sequence[int] | torch.Tensor,
                group_lengths: Sequence[int],
                w_list: Sequence[torch.Tensor | None] | None,
                logits_single: torch.Tensor) -> dict[str, Any]:
        device = h.device
        lengths = torch.as_tensor(token_lengths, device=device, dtype=torch.float32).flatten()
        h_proj = self.h_proj(h.float())
        out_logits = logits_single.float().clone()
        h_set_all = torch.zeros((h.shape[0], self.set_dim), device=device, dtype=torch.float32)
        gate_all = torch.zeros(h.shape[0], device=device, dtype=torch.float32)
        pair_list: list[torch.Tensor] = []
        offset = 0
        for gi, k in enumerate(group_lengths):
            k = int(k)
            sl = slice(offset, offset + k)
            hp = h_proj[sl]
            pair_list.append(self.pair_logits(hp) if k > 1 else torch.zeros((1, 1), device=device))
            w = None
            if w_list is not None and w_list[gi] is not None:
                w = w_list[gi].to(device=device, dtype=torch.float32)
            if k == 1:
                h_set_all[sl] = self.out_norm(
                    self.style_proj(style_tokens[sl].float()).mean(dim=1))
                offset += k
                continue
            tokens = self.style_proj(style_tokens[sl].float())  # [k,4,D]
            tokens = tokens + self.token_type.weight.unsqueeze(0)
            seq = tokens.reshape(1, k * 4, self.set_dim)
            bias = torch.zeros((k * 4, k * 4), device=device, dtype=torch.float32)
            if w is not None:
                block = self.beta.float() * torch.log(w.clamp(min=0.0) + 1e-6)
                bias = bias + block.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)
                # Same-passage tokens keep full (unbiased) attention.
                eye = torch.eye(k, device=device, dtype=torch.bool).repeat_interleave(4, 0).repeat_interleave(4, 1)
                bias = bias.masked_fill(eye, 0.0)
            enc = self.encoder(seq, mask=bias)[0].reshape(k, 4, self.set_dim)
            h_set = self.out_norm(enc.mean(dim=1))
            h_set_all[sl] = h_set
            # Leave-one-out weighted contrast against the other passages.
            w_no_diag = (w if w is not None else torch.ones((k, k), device=device)) \
                .clone()
            w_no_diag.fill_diagonal_(0.0)
            denom = w_no_diag.sum(dim=1, keepdim=True).clamp(min=1e-6)
            hbar = (w_no_diag @ hp) / denom
            contrast = torch.cat([hp, hp - hbar, hp * hbar, h_set], dim=-1)
            wbar = w_no_diag.sum(dim=1) / max(k - 1, 1)
            gate_in = (self.gate_params[0] + self.gate_params[1] * math.log(max(k, 1))
                       + self.gate_params[2] * wbar
                       + self.gate_params[3] * torch.log(lengths[sl].clamp(min=1)))
            gate = torch.sigmoid(gate_in)
            gate_all[sl] = gate
            out_logits[sl] = logits_single[sl].float() + gate.unsqueeze(1) * self.group_head(self.dropout(contrast))
            offset += k
        return {"logits": out_logits, "h": h, "h_proj": h_proj, "h_set": h_set_all,
                "gate": gate_all, "pair_logits_list": pair_list,
                "logits_single": logits_single}


# --------------------------------------------------------------------------
# Exact losses
# --------------------------------------------------------------------------
_SET_DP_CACHE: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}


def _set_dp_transitions(k: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    hit = _SET_DP_CACHE.get((k, str(device)))  # type: ignore[arg-type]
    if hit is not None:
        return hit
    masks = torch.arange(1 << k)
    trans = []
    for i in range(k):
        src = masks[((masks >> i) & 1) == 0]
        trans.append((src.to(device), (src | (1 << i)).to(device)))
    _SET_DP_CACHE[(k, str(device))] = trans  # type: ignore[index]
    return trans


def set_partition_loss(logits_block: torch.Tensor, targets_block: torch.Tensor) -> torch.Tensor:
    """Exact injective-assignment NLL via passage-subset DP (k <= 8).

    ``L_set = (log sum_{injective y} exp(sum_i z_{i,y_i}) - sum_i z_{i,y_i*})/k``
    with an author sweep over passage subsets; row-max scaling + detached
    per-step scales keep it stable without changing the gradient.
    """
    k = logits_block.shape[0]
    if k < 2:
        return logits_block.sum() * 0.0
    z = logits_block.float()
    gold = z[torch.arange(k, device=z.device), targets_block.long()].sum()
    rowmax = z.max(dim=1).values.detach()
    a = torch.exp(z - rowmax.unsqueeze(1))  # [k, C]
    trans = _set_dp_transitions(k, z.device)
    size = 1 << k
    D = torch.zeros(size, device=z.device, dtype=torch.float32)
    D[0] = 1.0
    cumlog = torch.zeros((), device=z.device)
    for c in range(z.shape[1]):
        Dnew = D.clone()
        acol = a[:, c]
        for i in range(k):
            src, dst = trans[i]
            Dnew = Dnew.index_add(0, dst, D[src] * acol[i])
        tau = Dnew.max().detach().clamp(min=1e-12)
        D = Dnew / tau
        cumlog = cumlog + torch.log(tau)
    log_z = cumlog + torch.log(D[size - 1].clamp(min=1e-12)) + rowmax.sum()
    return (log_z - gold) / float(k)


def swap_loss(logits: torch.Tensor, targets: torch.Tensor,
              prompt_codes: Sequence[Any], margin: float = 1.0) -> torch.Tensor:
    """Same-prompt swap loss softplus(gamma - D_ij) over distinct-label pairs."""
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, p in enumerate(prompt_codes):
        groups[p].append(i)
    idx_i: list[int] = []
    idx_j: list[int] = []
    for rows in groups.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                i, j = rows[a], rows[b]
                if int(targets[i]) != int(targets[j]):
                    idx_i.append(i)
                    idx_j.append(j)
    if not idx_i:
        return logits.sum() * 0.0
    ii = torch.tensor(idx_i, device=logits.device)
    jj = torch.tensor(idx_j, device=logits.device)
    t_dev = targets.to(logits.device, dtype=torch.long)
    ti = t_dev[ii]
    tj = t_dev[jj]
    d = (logits[ii, ti] + logits[jj, tj] - logits[ii, tj] - logits[jj, ti]).float()
    return F.softplus(float(margin) - d).mean()


def weighted_ce_loss(logits: torch.Tensor, targets: torch.Tensor, *,
                     sample_weight: torch.Tensor | None = None,
                     class_weight: torch.Tensor | None = None,
                     label_smoothing: float = 0.03) -> torch.Tensor:
    per = F.cross_entropy(logits.float(), targets.long(), reduction="none",
                          label_smoothing=float(label_smoothing))
    w = torch.ones_like(per)
    if sample_weight is not None:
        w = w * sample_weight.float()
    if class_weight is not None:
        w = w * class_weight[targets.long()].float()
    return (per * w).sum() / w.sum().clamp(min=1e-8)


def prompt_bce_loss(pair_logits_list: Sequence[torch.Tensor],
                    prompt_codes_list: Sequence[Sequence[Any]]) -> torch.Tensor:
    """Pairwise co-prompt BCE over the upper triangle of each group."""
    losses = []
    for logits, codes in zip(pair_logits_list, prompt_codes_list):
        k = len(codes)
        if k < 2:
            continue
        target = torch.tensor([[1.0 if codes[i] == codes[j] else 0.0
                                for j in range(k)] for i in range(k)],
                              device=logits.device, dtype=torch.float32)
        iu = torch.triu_indices(k, k, offset=1, device=logits.device)
        losses.append(F.binary_cross_entropy_with_logits(
            logits[iu[0], iu[1]].float(), target[iu[0], iu[1]]))
    if not losses:
        return torch.zeros((), device=pair_logits_list[0].device) if pair_logits_list else torch.zeros(())
    return torch.stack(losses).mean()


# --------------------------------------------------------------------------
# Reader module
# --------------------------------------------------------------------------
@dataclass
class ReaderConfig:
    backbone: str
    mode: str = "single"
    quant: str = "none"
    labels: tuple[str, ...] = LABELS
    hidden_size: int = 0
    num_layers: int = 0
    layer_indices: tuple[int, ...] = ()
    pool_fractions: tuple[float, ...] = DEFAULT_POOL_FRACTIONS
    embed_dim: int = 768
    set_dim: int = 512
    dropout: float = 0.1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ()
    max_len: int = 384
    max_packed_len: int = 2048
    keep_layers: int = 0
    # P0/P1 fields: old config.json files lack these keys and load with
    # the legacy defaults below (from_dict only picks known fields).
    head_type: str = "legacy_mix"
    boundary_tokens: bool = False
    has_bos: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"format": CHECKPOINT_FORMAT, "backbone": self.backbone, "mode": self.mode,
                "quant": self.quant, "labels": list(self.labels),
                "hidden_size": self.hidden_size, "num_layers": self.num_layers,
                "layer_indices": list(self.layer_indices),
                "pool_fractions": list(self.pool_fractions), "embed_dim": self.embed_dim,
                "set_dim": self.set_dim, "dropout": self.dropout, "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha, "lora_dropout": self.lora_dropout,
                "lora_targets": list(self.lora_targets), "max_len": self.max_len,
                "max_packed_len": self.max_packed_len, "keep_layers": self.keep_layers,
                "head_type": self.head_type, "boundary_tokens": bool(self.boundary_tokens),
                "has_bos": bool(self.has_bos)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ReaderConfig":
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        kw = {k: v for k, v in values.items() if k in known}
        for key in ("labels", "layer_indices", "pool_fractions", "lora_targets"):
            if key in kw:
                kw[key] = tuple(kw[key])
        return cls(**kw)


class NextGenReader(nn.Module):
    """Text backbone (optionally LoRA-wrapped) + pooling/set heads."""

    def __init__(self, backbone: nn.Module, *, outer: nn.Module | None,
                 config: ReaderConfig, device: torch.device | str = "cpu",
                 autocast_dtype: torch.dtype | None = None):
        super().__init__()
        self.backbone = backbone
        self.outer = outer if outer is not None else backbone
        self.config = config
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        head_type = str(getattr(config, "head_type", "legacy_mix") or "legacy_mix")
        if head_type == "per_layer_v2":
            self.pool: MultiLayerPoolingHead | PerLayerPoolHead = PerLayerPoolHead(
                config.hidden_size, config.layer_indices, num_classes=len(config.labels),
                embed_dim=config.embed_dim, dropout=config.dropout, device=self.device,
                boundary_tokens=config.boundary_tokens, has_bos=config.has_bos).to(self.device)
        elif head_type == "legacy_mix":
            self.pool = MultiLayerPoolingHead(
                config.hidden_size, config.layer_indices, num_classes=len(config.labels),
                embed_dim=config.embed_dim, dropout=config.dropout, device=self.device,
                boundary_tokens=config.boundary_tokens, has_bos=config.has_bos).to(self.device)
        else:
            raise ValueError(f"unknown head_type {head_type!r}")
        self.set_head: BidirectionalSetTransformerHead | None = None
        if config.mode == "set_group":
            self.set_head = BidirectionalSetTransformerHead(
                config.embed_dim, config.hidden_size, set_dim=config.set_dim,
                num_classes=len(config.labels), dropout=config.dropout, device=self.device).to(self.device)

    def trainable_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
        enabled = (self.autocast_dtype is not None and self.device.type == "cuda"
                   and self.autocast_dtype != torch.float32)
        with torch.autocast("cuda", dtype=self.autocast_dtype, enabled=enabled):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True, use_cache=False)
        return tuple(out.hidden_states)

    def forward_single(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.pool(self.encode(input_ids, attention_mask), attention_mask)

    def forward_set(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    token_lengths: Sequence[int] | torch.Tensor,
                    group_lengths: Sequence[int],
                    w_list: Sequence[torch.Tensor | None] | None) -> dict[str, Any]:
        if self.set_head is None:
            raise ValueError("reader was built without a set head (mode != set_group)")
        single = self.forward_single(input_ids, attention_mask)
        return self.set_head(single["h"], single["style_tokens"], token_lengths,
                             group_lengths, w_list, single["logits_single"])

    def forward_causal(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                       spans: Sequence[Sequence[int]]) -> dict[str, torch.Tensor]:
        hidden_states = self.encode(input_ids, attention_mask)
        if isinstance(self.pool, PerLayerPoolHead):
            h, logits = self.pool.embed_spans(hidden_states, spans)
            return {"h": h, "logits": logits, "logits_single": logits}
        mixed = self.pool.mixed_sequence(hidden_states)
        h, logits = self.pool.embed_spans(mixed, spans)
        return {"h": h, "logits": logits, "mixed": mixed}


def build_reader(*, backbone_name: str, mode: str = "single", quant: str = "none",
                 compute_dtype: torch.dtype = torch.bfloat16,
                 device: torch.device | str = "cuda:0", device_map: Any = None,
                 local_files_only: bool = False, attn_implementation: str = "sdpa",
                 gradient_checkpointing: bool = False, keep_layers: int = 0,
                 use_lora: bool = True, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, lora_targets: Sequence[str] | None = None,
                 embed_dim: int = 768, set_dim: int = 512, dropout: float = 0.1,
                 pool_fractions: Sequence[float] = DEFAULT_POOL_FRACTIONS,
                 labels: Sequence[str] = LABELS, max_len: int = 384,
                 max_packed_len: int = 2048, head_type: str = "legacy_mix",
                 boundary_tokens: bool = False,
                 has_bos: bool | None = None) -> tuple[NextGenReader, Any]:
    """Build tokenizer + reader; returns (reader, tokenizer)."""
    if tuple(labels) != tuple(sorted(labels)):
        raise ValueError("labels must be in alphabetical order")
    dev = torch.device(device)
    tokenizer = load_tokenizer(backbone_name, local_files_only=local_files_only)
    outer, inner, hidden, num_layers, _ = load_backbone(
        backbone_name, quant=quant, compute_dtype=compute_dtype, device=dev,
        device_map=device_map, local_files_only=local_files_only,
        attn_implementation=attn_implementation,
        gradient_checkpointing=gradient_checkpointing, keep_layers=keep_layers)
    layer_indices = select_layer_indices(num_layers, pool_fractions)
    targets_found: list[str] = []
    backbone: nn.Module = inner
    if use_lora:
        backbone = apply_peft(inner, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                              targets=lora_targets, gradient_checkpointing=gradient_checkpointing,
                              kbit=(quant == "nf4"))
        targets_found = detect_target_modules(inner, lora_targets)
        for _, p in backbone.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
    else:
        for p in inner.parameters():
            p.requires_grad_(False)
    if head_type not in ("legacy_mix", "per_layer_v2"):
        raise ValueError(f"unknown head_type {head_type!r}")
    config = ReaderConfig(
        backbone=backbone_name, mode=mode, quant=quant, labels=tuple(labels),
        hidden_size=hidden, num_layers=num_layers, layer_indices=tuple(layer_indices),
        pool_fractions=tuple(pool_fractions), embed_dim=embed_dim, set_dim=set_dim,
        dropout=dropout, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        lora_targets=tuple(targets_found), max_len=max_len, max_packed_len=max_packed_len,
        keep_layers=int(keep_layers), head_type=str(head_type),
        boundary_tokens=bool(boundary_tokens),
        has_bos=resolve_has_bos(tokenizer, backbone_name, bool(boundary_tokens),
                                has_bos=has_bos))
    autocast = compute_dtype if quant == "none" and compute_dtype in (torch.bfloat16, torch.float16) else (
        torch.bfloat16 if quant == "nf4" and compute_dtype == torch.bfloat16 else compute_dtype)
    reader = NextGenReader(backbone, outer=outer, config=config, device=dev, autocast_dtype=autocast)
    return reader, tokenizer


# --------------------------------------------------------------------------
# Checkpoint tensors: save/load/swap, EMA
# --------------------------------------------------------------------------
def reader_tensors(reader: NextGenReader,
                   shadow: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Trainable tensors keyed by full parameter name (EMA shadow if given)."""
    out: dict[str, torch.Tensor] = {}
    for name, p in reader.named_parameters():
        if shadow is not None and name in shadow:
            out[name] = shadow[name].detach().cpu().contiguous()
        elif p.requires_grad or name.startswith(("pool.", "set_head.")):
            # Head tensors are always stored, even when frozen (Stage-1.5
            # --freeze-backbone-s15), so checkpoints stay self-contained.
            out[name] = p.detach().float().cpu().contiguous()
    return out


def load_reader_tensors(reader: NextGenReader, tensors: dict[str, torch.Tensor]) -> tuple[int, list[str]]:
    """Copy checkpoint tensors into matching parameters; returns (loaded, missing)."""
    params = dict(reader.named_parameters())
    loaded, missing = 0, []
    for name, p in params.items():
        if name not in tensors:
            if p.requires_grad:
                missing.append(name)
            continue
        value = tensors[name]
        if tuple(value.shape) != tuple(p.shape):
            raise ValueError(f"checkpoint shape mismatch for {name}: {tuple(value.shape)} vs {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(value.to(device=p.device, dtype=p.dtype))
        loaded += 1
    return loaded, missing


def save_checkpoint(reader: NextGenReader, directory: str | Path, *,
                    shadow: dict[str, torch.Tensor] | None = None,
                    extra: dict[str, Any] | None = None) -> Path:
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = reader_tensors(reader, shadow)
    save_file(tensors, str(directory / "adapter_and_head.safetensors"),
              metadata={"format": CHECKPOINT_FORMAT})
    payload = reader.config.to_dict()
    if extra:
        payload["metrics"] = extra
    (directory / "config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return directory


def read_checkpoint_config(checkpoint: str | Path) -> ReaderConfig:
    path = Path(checkpoint)
    config_path = path / "config.json" if path.is_dir() else path.with_name("config.json")
    if not config_path.is_file():
        raise FileNotFoundError(f"no config.json next to checkpoint {checkpoint}")
    return ReaderConfig.from_dict(json.loads(config_path.read_text()))


def load_checkpoint_tensors(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    path = Path(checkpoint)
    file = path / "adapter_and_head.safetensors" if path.is_dir() else path
    if not file.is_file():
        raise FileNotFoundError(f"no adapter_and_head.safetensors in {checkpoint}")
    return load_file(str(file))


class EMA:
    """Exponential moving average of trainable params (decay default 0.95)."""

    def __init__(self, reader: NextGenReader, decay: float = EMA_DECAY):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone().float().cpu()
                       for n, p in reader.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, reader: NextGenReader) -> None:
        for name, p in reader.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    p.detach().float().cpu(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, reader: NextGenReader) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, p in reader.named_parameters():
            if name in self.shadow:
                backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, reader: NextGenReader, backup: dict[str, torch.Tensor]) -> None:
        for name, p in reader.named_parameters():
            if name in backup:
                p.data.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.shadow = {k: v.float().cpu() for k, v in state["shadow"].items()}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@dataclass
class PassageData:
    ids: np.ndarray
    prompt_ids: np.ndarray
    label_codes: np.ndarray
    sample_weights: np.ndarray
    word_lens: np.ndarray
    token_ids: list[list[int]]
    texts: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def token_lens(self) -> np.ndarray:
        return np.array([len(t) for t in self.token_ids], dtype=np.int64)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, tokenizer: Any, labels: Sequence[str],
                   max_len: int, *, boundary_tokens: bool = False,
                   backbone_name: str | None = None,
                   has_bos: bool | None = None) -> "PassageData":
        label_col = "model" if "model" in frame else ("label" if "label" in frame else None)
        if label_col is None:
            raise ValueError("training csv needs a 'model' (or 'label') column")
        prompt_col = "prompt_id" if "prompt_id" in frame else None
        ids = frame["id"].astype(str).to_numpy() if "id" in frame else np.arange(len(frame)).astype(str)
        texts = frame["text"].astype(str).tolist()
        prompts = (frame[prompt_col].astype(str).to_numpy() if prompt_col
                   else np.array([f"row:{i}" for i in range(len(frame))]))
        codes = pd.Categorical(frame[label_col], categories=list(labels)).codes.astype(np.int64)
        if (codes < 0).any():
            bad = sorted(set(frame[label_col]) - set(labels))
            raise ValueError(f"training labels outside the alphabetical 18: {bad}")
        weights = (frame["sample_weight"].astype(float).to_numpy()
                   if "sample_weight" in frame else
                   frame["weight"].astype(float).to_numpy() if "weight" in frame else
                   np.ones(len(frame), dtype=np.float64))
        return cls(ids=ids, prompt_ids=prompts.astype(str), label_codes=codes,
                   sample_weights=np.asarray(weights, dtype=np.float64),
                   word_lens=np.array([len(t.split()) for t in texts], dtype=np.int64),
                   token_ids=encode_texts(tokenizer, texts, max_len,
                                          boundary_tokens=boundary_tokens,
                                          backbone_name=backbone_name,
                                          has_bos=has_bos), texts=texts)


def make_folds(prompt_ids: np.ndarray, n_splits: int = 5) -> np.ndarray:
    from sklearn.model_selection import GroupKFold
    folds = np.full(len(prompt_ids), -1, dtype=np.int64)
    for fold, (_, valid) in enumerate(GroupKFold(n_splits=n_splits).split(
            np.zeros(len(prompt_ids)), groups=prompt_ids)):
        folds[valid] = fold
    return folds


def prompt_split(prompt_ids: np.ndarray, val_frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    prompts = np.unique(prompt_ids)
    rng.shuffle(prompts)
    val_prompts: set[str] = set()
    target = val_frac * len(prompt_ids)
    sizes = pd.Series(prompt_ids).value_counts()
    for p in prompts:
        if sum(sizes[p] for p in val_prompts) >= target:
            break
        val_prompts.add(str(p))
    val_mask = np.array([p in val_prompts for p in prompt_ids])
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def class_weights_for(label_codes: np.ndarray, num_classes: int) -> np.ndarray:
    """Inverse-class-frequency weights, normalised to row-mean 1.0.

    The normalisation is over the rows whose codes are passed in (the
    training indices), so ``class_weights_for(codes, C)[codes].mean()``
    is 1.0 whenever at least one class is present.  When every class is
    present this coincides with the historic ``N / (C * count_c)``.
    """
    codes = np.asarray(label_codes, dtype=np.int64)
    if codes.size == 0:
        return np.zeros(int(num_classes), dtype=np.float64)
    counts = np.bincount(codes, minlength=int(num_classes)).astype(np.float64)
    weights = np.where(counts > 0,
                       codes.size / np.maximum(int(num_classes) * counts, 1), 0.0)
    row_mean = float(weights[codes].mean())
    if row_mean > 0:
        weights = weights / row_mean
    return weights


def clipped_propensity_weights(sample_weights: np.ndarray, label_codes: np.ndarray,
                               *, low: float = 0.5, high: float = 2.0) -> np.ndarray:
    """Mild propensity weights ``clip(sqrt(w), low, high)``, class-mean 1.0.

    Each class present in ``label_codes`` is normalised separately, so the
    propensity term reweights rows within a class without shifting the
    class balance (handled once by :func:`class_weights_for`).  With no
    sample-weight column ``PassageData`` stores ones, giving all ones.
    """
    weights = np.asarray(sample_weights, dtype=np.float64)
    codes = np.asarray(label_codes, dtype=np.int64)
    if weights.shape != codes.shape:
        raise ValueError("sample_weights and label_codes must have the same shape")
    if weights.size == 0:
        return weights.copy()
    finite = np.where(np.isfinite(weights), weights, 1.0)
    tilde = np.clip(np.sqrt(np.clip(finite, 0.0, None)), float(low), float(high))
    out = tilde.copy()
    for c in np.unique(codes).tolist():
        mask = codes == c
        mean = float(tilde[mask].mean())
        if mean > 0:
            out[mask] = tilde[mask] / mean
    return out


def length_bin_loss_weights(word_lens: np.ndarray) -> np.ndarray:
    """Length-bin quota weights (target share / empirical share), mean 1.0.

    This is the single-pass relocation of the old sampler-side length
    factor: applied once in the loss by :func:`training_loss_weights`,
    never in the sampler.
    """
    lens = np.asarray(word_lens)
    if lens.size == 0:
        return np.empty(0, dtype=np.float64)
    bins = np.array([length_bin(int(w)) for w in lens.tolist()], dtype=np.int64)
    weights = np.ones(lens.shape, dtype=np.float64)
    for b, share in enumerate(LENGTH_BIN_SHARES):
        empirical = float((bins == b).mean())
        if empirical > 0:
            weights = np.where(bins == b, weights * (float(share) / empirical), weights)
    mean = float(weights.mean())
    if mean > 0:
        weights = weights / mean
    return weights


def training_loss_weights(data: PassageData, indices: np.ndarray,
                          num_classes: int) -> np.ndarray:
    """Single-pass per-row loss weights aligned to ``indices`` (mean 1.0).

    ``w_i = tilde_i * cw[label_i] * length_w_i`` with ``tilde`` from
    :func:`clipped_propensity_weights` (mean 1.0 within each class),
    ``cw`` from :func:`class_weights_for` (mean 1.0 over ``indices``)
    and the length-bin quota, renormalised to overall mean 1.0.  The
    sampler is unweighted, so this product is applied exactly once --
    in the CE loss -- instead of the historic sampler x loss squaring.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    codes = data.label_codes[idx]
    cw = class_weights_for(codes, int(num_classes))
    tilde = clipped_propensity_weights(data.sample_weights[idx], codes)
    length_w = length_bin_loss_weights(data.word_lens[idx])
    weights = tilde * cw[codes] * length_w
    mean = float(weights.mean())
    if mean > 0:
        weights = weights / mean
    return weights


def sampling_probabilities(data: PassageData, indices: np.ndarray, num_classes: int) -> np.ndarray:
    """Uniform probabilities (1/N) for the without-replacement sampler.

    Kept for backward compatibility of the signature only: training no
    longer draws with replacement from class/sample/length weights
    (that, combined with weighting the loss, squared the weights).
    Importance weighting now lives solely in the loss via
    :func:`training_loss_weights`.
    """
    idx = np.asarray(indices)
    if idx.size == 0:
        raise ValueError("sampling probabilities sum to zero")
    return np.full(idx.shape, 1.0 / idx.size, dtype=np.float64)


def stratified_permutation_without_replacement(data: PassageData, indices: np.ndarray,
                                               rng: np.random.Generator) -> np.ndarray:
    """Permutation of ``indices`` visiting every row exactly once.

    Rows are shuffled within each ``(label, length_bin)`` stratum and
    the strata are interleaved round-robin, so the pre-batch order is
    stratified by class and length; the caller then length-sorts into
    token-budget batches and shuffles batch order.  No row is drawn
    more than once (the epoch covers 100% of the training rows).
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return idx.copy()
    strata: dict[tuple[int, int], list[int]] = {}
    for row in idx.tolist():
        row_int = int(row)
        key = (int(data.label_codes[row_int]),
               length_bin(int(data.word_lens[row_int])))
        strata.setdefault(key, []).append(row_int)
    shuffled = [rng.permutation(np.asarray(rows, dtype=np.int64))
                for _, rows in sorted(strata.items())]
    merged: list[int] = []
    max_stratum_len = max(len(rows) for rows in shuffled)
    for pos in range(max_stratum_len):
        for rows in shuffled:
            if pos < len(rows):
                merged.append(int(rows[pos]))
    return np.asarray(merged, dtype=np.int64)


def chunk_sorted_by_length(indices: np.ndarray, token_lens: np.ndarray,
                           token_budget: int, max_rows: int) -> list[np.ndarray]:
    """Length-sorted dynamic batches bounded by padded-token budget."""
    order = indices[np.argsort(token_lens[indices], kind="stable")]
    batches: list[np.ndarray] = []
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and end - start < max_rows:
            padded = int(token_lens[order[end]]) * (end - start + 1)
            if padded > token_budget:
                break
            end += 1
        batches.append(order[start:end])
        start = end
    return batches


def make_single_batches(data: PassageData, train_idx: np.ndarray, *, rng: np.random.Generator,
                        token_budget: int, max_rows: int, num_classes: int) -> list[np.ndarray]:
    """One epoch of single-passage batches: every training row exactly once.

    Stratified shuffling *without* replacement (see
    :func:`stratified_permutation_without_replacement`) replaces the old
    weighted ``replace=True`` draws, which visited only ~63% of unique
    rows per epoch.  Batching still uses length-sorted token-budget
    chunking, so the batch count matches the ``steps_per_epoch``
    estimate from ``chunk_sorted_by_length(train_idx, ...)`` and batch
    order is shuffled per epoch.  ``num_classes`` is retained for
    backward compatibility; weighting is loss-only now.
    """
    _ = int(num_classes)
    order = stratified_permutation_without_replacement(data, train_idx, rng)
    batches = chunk_sorted_by_length(order, data.token_lens, token_budget, max_rows)
    rng.shuffle(batches)
    return batches


def make_effective_single_batches(data: PassageData, train_idx: np.ndarray, *,
                                  rng: np.random.Generator, token_budget: int,
                                  max_rows: int,
                                  effective_batch_size: int) -> list[list[np.ndarray]]:
    """Logical effective batches for fixed-size single-mode training.

    A stratified permutation without replacement of ``train_idx`` is
    chunked into logical batches of ``effective_batch_size`` rows (last
    may be smaller); within each logical batch ONLY its rows are sorted
    by token length and split into physical microbatches fitting the
    token budget / row cap.  The logical partition -- hence the exact
    gradient of ``sum(micro_loss)`` with per-microbatch normalisation by
    the logical batch size -- is independent of ``token_budget``/GPU.
    Returns ``[[microbatch, ...], ...]`` per logical batch.
    """
    b_eff = int(effective_batch_size)
    if b_eff <= 0:
        raise ValueError("effective_batch_size must be > 0")
    perm = stratified_permutation_without_replacement(data, train_idx, rng)
    logical_batches: list[list[np.ndarray]] = []
    for start in range(0, len(perm), b_eff):
        logical = perm[start:start + b_eff]
        logical_batches.append(chunk_sorted_by_length(
            logical, data.token_lens, token_budget, max_rows))
    return logical_batches


# --------------------------------------------------------------------------
# Group sampling (set_group / causal_group)
# --------------------------------------------------------------------------
@dataclass
class GroupExample:
    rows: tuple[int, ...]
    prompts: tuple[str, ...]
    kind: str
    clean_blocks: tuple[tuple[int, ...], ...]  # positions within ``rows``
    w: np.ndarray                              # [k,k] co-prompt input weights


class GroupSampler:
    def __init__(self, data: PassageData, allowed: np.ndarray, rng: np.random.Generator):
        self.data = data
        self.allowed = np.asarray(allowed)
        self.rng = rng
        self.rows_by_prompt: dict[str, list[int]] = defaultdict(list)
        for row in self.allowed.tolist():
            self.rows_by_prompt[str(data.prompt_ids[row])].append(int(row))
        self.prompts = sorted(self.rows_by_prompt)
        # Round-robin anchor-class balance over all present classes.
        self.rows_by_class: dict[int, list[int]] = defaultdict(list)
        for row in self.allowed.tolist():
            self.rows_by_class[int(data.label_codes[row])].append(int(row))
        self.present_classes = sorted(self.rows_by_class)
        self._anchor_cursor = 0
        self.multi_prompts = [p for p in self.prompts if len(
            {int(data.label_codes[r]) for r in self.rows_by_prompt[p]}) >= 2] or self.prompts
        self.dup_prompts = [p for p in self.multi_prompts
                            if len(self.rows_by_prompt[p]) > len(
                                {int(data.label_codes[r]) for r in self.rows_by_prompt[p]})]
        # Representative token set per prompt for cheap hard-intruder search.
        self.rep_tokens: dict[str, set[int]] = {}
        for p, rows in self.rows_by_prompt.items():
            toks: set[int] = set()
            for r in rows[:2]:
                toks.update(data.token_ids[r][:64])
            self.rep_tokens[p] = toks

    def _next_anchor_class(self, available: set[int]) -> int:
        """Next anchor class in round-robin order over all present classes."""
        if not self.present_classes:
            return min(available)
        n = len(self.present_classes)
        for off in range(n):
            pos = (self._anchor_cursor + off) % n
            cand = self.present_classes[pos]
            if cand in available:
                self._anchor_cursor = (pos + 1) % n
                return cand
        return min(available)

    def _sample_distinct(self, prompt: str, k: int) -> list[int]:
        rows = self.rows_by_prompt[prompt]
        by_label: dict[int, list[int]] = defaultdict(list)
        for r in rows:
            by_label[int(self.data.label_codes[r])].append(r)
        labels = sorted(by_label)
        if len(labels) < k:
            k = len(labels)
        if not k:
            return []
        anchor = self._next_anchor_class(set(labels))
        rest = [l for l in labels if l != anchor]
        chosen = [anchor]
        if k > 1 and rest:
            chosen += [int(l) for l in self.rng.choice(
                rest, size=min(k - 1, len(rest)), replace=False)]
        return [int(self.rng.choice(by_label[int(l)])) for l in chosen]

    def _hard_prompt(self, prompt: str) -> str:
        pool = self.rng.choice(self.prompts, size=min(32, len(self.prompts)), replace=False)
        target = self.rep_tokens.get(prompt, set())
        best, best_score = prompt, -1.0
        for cand in pool:
            cand = str(cand)
            if cand == prompt:
                continue
            toks = self.rep_tokens.get(cand, set())
            union = len(target | toks)
            score = len(target & toks) / union if union else 0.0
            if score > best_score:
                best, best_score = cand, score
        return best

    @staticmethod
    def _clean_blocks(rows: list[int], prompts: list[str], labels: np.ndarray) -> tuple[tuple[int, ...], ...]:
        by_prompt: dict[str, dict[int, int]] = {}
        for pos, (r, p) in enumerate(zip(rows, prompts)):
            seen = by_prompt.setdefault(p, {})
            label = int(labels[r])
            if label not in seen:
                seen[label] = pos
        return tuple(tuple(v.values()) for v in by_prompt.values() if len(v) >= 2)

    def sample(self, sizes: Sequence[int] = GROUP_SIZES,
               size_weights: Sequence[float] = GROUP_SIZE_WEIGHTS) -> GroupExample:
        rng = self.rng
        data = self.data
        k = int(rng.choice(sizes, p=np.asarray(size_weights, dtype=np.float64)))
        kind_idx = int(rng.choice(len(GROUP_KIND_WEIGHTS), p=GROUP_KIND_WEIGHTS))
        kind = ("pure", "intruder", "merge", "duplicate", "noisy")[kind_idx]
        multi = self.multi_prompts
        rows: list[int] = []
        prompts: list[str] = []
        if kind == "noisy" or k == 1:
            kind = "noisy" if kind == "noisy" else "pure"
            if kind == "pure" and k == 1 and self.present_classes:
                anchor = self._next_anchor_class(set(self.present_classes))
                rows = [int(rng.choice(self.rows_by_class[anchor]))]
            else:
                picked = rng.choice(self.allowed, size=k, replace=False) if len(self.allowed) >= k else self.allowed
                rows = [int(r) for r in picked]
            prompts = [str(data.prompt_ids[r]) for r in rows]
        elif kind == "pure":
            p = str(rng.choice(multi))
            rows = self._sample_distinct(p, k)
            prompts = [p] * len(rows)
        elif kind == "intruder":
            p = str(rng.choice(multi))
            rows = self._sample_distinct(p, max(1, k - 1))
            hp = self._hard_prompt(p)
            pure_labels = {int(data.label_codes[r]) for r in rows}
            cands = [r for r in self.rows_by_prompt[hp]
                     if int(data.label_codes[r]) not in pure_labels] or self.rows_by_prompt[hp]
            rows.append(int(rng.choice(cands)))
            prompts = [p] * (len(rows) - 1) + [hp]
        elif kind == "merge":
            p1, p2 = [str(x) for x in rng.choice(multi, size=2, replace=False)] if len(multi) >= 2 else (multi[0], multi[0])
            k1 = max(1, k // 2)
            r1 = self._sample_distinct(p1, k1)
            r2 = self._sample_distinct(p2, k - k1)
            rows = r1 + r2
            prompts = [p1] * len(r1) + [p2] * len(r2)
        else:  # duplicate author within one prompt
            p = str(rng.choice(self.dup_prompts)) if self.dup_prompts else str(rng.choice(multi))
            rows = self._sample_distinct(p, max(1, k - 1))
            labels_present = {int(data.label_codes[r]) for r in rows}
            same = [r for r in self.rows_by_prompt[p]
                    if int(data.label_codes[r]) in labels_present and r not in rows]
            if same:
                rows.append(int(rng.choice(same)))
            prompts = [p] * len(rows)
        order = rng.permutation(len(rows)) if len(rows) > 1 else np.arange(len(rows))
        rows = [rows[i] for i in order]
        prompts = [prompts[i] for i in order]
        w = np.full((len(rows), len(rows)), 0.05, dtype=np.float32)
        for i in range(len(rows)):
            for j in range(len(rows)):
                w[i, j] = 0.95 if prompts[i] == prompts[j] else 0.05
        np.fill_diagonal(w, 1.0)
        return GroupExample(rows=tuple(rows), prompts=tuple(prompts), kind=kind,
                            clean_blocks=self._clean_blocks(rows, prompts, data.label_codes), w=w)


def pack_causal_batch(groups: Sequence[GroupExample], data: PassageData, pad_id: int,
                      eos_id: int, sep_id: int, max_packed_len: int,
                      device: torch.device | str, *, shuffle: bool = False,
                      rng: np.random.Generator | None = None,
                      boundary_tokens: bool = False, has_bos: bool = False,
                      bos_id: int | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int]], list[int]]:
    """Pack each group into one causal sequence separated by ``eos + sep``.

    Returns padded batch, spans ``(batch_row, body_start, body_end,
    eos_pos)`` per passage and the flat row index of each span (in span
    order).  With ``boundary_tokens`` passages are placed as
    ``[bos] body [eos] sep`` (BOS only when ``has_bos``; token lists
    from :func:`encode_texts` already carry their boundary tokens, in
    which case they are stripped to the body and re-placed identically),
    so ``body_start:body_end`` excludes BOS/EOS and ``eos_pos`` is the
    passage's own EOS position -- invariant to batch row ``b``.  Legacy
    mode (``boundary_tokens=False``) places ``body [eos] sep`` with the
    same 4-tuple contract (``eos_pos`` = appended EOS separator).
    """
    seqs: list[list[int]] = []
    spans: list[tuple[int, int, int, int]] = []
    flat_rows: list[int] = []
    for b, group in enumerate(groups):
        order = list(range(len(group.rows)))
        if shuffle and rng is not None and len(order) > 1:
            rng.shuffle(order)
        seq: list[int] = []
        group_spans: list[tuple[int, int, int, int]] = []
        truncated = False
        for pos in order:
            raw = list(data.token_ids[group.rows[pos]][:max_packed_len])
            prefix: list[int] = []
            body = raw
            if boundary_tokens:
                rest = raw
                if has_bos:
                    if bos_id is not None and rest and rest[0] != bos_id:
                        prefix = [int(bos_id)]
                    elif rest:
                        prefix = [int(rest[0])]
                        rest = rest[1:]
                body = rest[:-1] if rest and rest[-1] == eos_id else rest
            seq.extend(prefix)
            body_start = len(seq)
            seq.extend(body)
            body_end = len(seq)
            eos_pos = len(seq)
            seq.extend([eos_id, sep_id])
            if len(seq) > max_packed_len:
                seq = seq[:max_packed_len]
                body_end = min(body_end, len(seq))
                if body_end < body_start:
                    body_end = body_start
                eos_pos = min(eos_pos, len(seq) - 1) if seq else 0
                if len(seq) > body_start:
                    group_spans.append((b, body_start, body_end, eos_pos))
                    flat_rows.append(int(group.rows[pos]))
                truncated = True
                break
            group_spans.append((b, body_start, body_end, eos_pos))
            flat_rows.append(int(group.rows[pos]))
        _ = truncated
        seqs.append(seq)
        spans.extend(group_spans)
    input_ids, mask, _ = collate_token_batch(seqs, pad_id, device=device)
    return input_ids, mask, spans, flat_rows


# --------------------------------------------------------------------------
# Prediction helpers (batched, length-sorted; used for OOF / best selection)
# --------------------------------------------------------------------------
def encode_rows_batched(reader: NextGenReader, data: PassageData, rows: np.ndarray,
                        token_budget: int, max_rows: int, pad_id: int
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-passage (h, style_tokens, logits_single) in input row order.

    Runs in eval mode under ``torch.inference_mode()`` (dropout off) and
    restores the reader's prior training flag afterwards.
    """
    if len(rows) == 0:
        return (np.empty((0, reader.config.embed_dim), dtype=np.float32),
                np.empty((0, 4, reader.config.hidden_size), dtype=np.float32),
                np.empty((0, len(reader.config.labels)), dtype=np.float32))
    was_training = bool(getattr(reader, "training", False))
    reader.eval()
    try:
        with torch.inference_mode():
            h = np.empty((len(rows), reader.config.embed_dim), dtype=np.float32)
            style = np.empty((len(rows), 4, reader.config.hidden_size), dtype=np.float32)
            logits = np.empty((len(rows), len(reader.config.labels)), dtype=np.float32)
            pos_of = {int(r): i for i, r in enumerate(rows)}
            for batch in chunk_sorted_by_length(np.asarray(rows), data.token_lens, token_budget, max_rows):
                ids, mask, _ = collate_token_batch(
                    [data.token_ids[int(r)] for r in batch], pad_id, device=reader.device)
                out = reader.forward_single(ids, mask)
                for j, r in enumerate(batch):
                    i = pos_of[int(r)]
                    h[i] = out["h"][j].float().cpu().numpy()
                    style[i] = out["style_tokens"][j].float().cpu().numpy()
                    logits[i] = out["logits_single"][j].float().cpu().numpy()
            return h, style, logits
    finally:
        reader.train(was_training)


def set_pad_token(tokenizer: Any) -> int:
    return ensure_pad_token(tokenizer)


def _single_passage_logits(reader: NextGenReader, data: PassageData, rows: np.ndarray, *,
                           pad_id: int, eos_id: int, sep_id: int,
                           token_budget: int, max_rows: int,
                           max_packed_len: int) -> np.ndarray:
    """Clean single-passage logits aligned to ``rows`` (zero peer context).

    Primary path is the batched ``forward_single`` used by the ``single``
    and ``set_group`` modes (group size 1, no packed peers, no
    ``eos + sep`` context).  Readers exposing only ``forward_causal``
    fall back to singleton packed groups (group size 1) batched by
    length.  Keeping this separate from the grouped forward lets
    callers form ``single_logits`` vs grouped ``logits`` without leaking
    peer context into the single-passage simplex.
    """
    rows = np.asarray(rows)
    out_logits = np.empty((len(rows), len(reader.config.labels)), dtype=np.float32)
    if len(rows) == 0:
        return out_logits
    was_training = bool(getattr(reader, "training", False))
    reader.eval()
    try:
        with torch.inference_mode():
            pos_of = {int(r): i for i, r in enumerate(rows)}
            forward_single = getattr(reader, "forward_single", None)
            grouped_batches = chunk_sorted_by_length(rows, data.token_lens, token_budget, max_rows)
            if callable(forward_single):
                for batch in grouped_batches:
                    ids, mask, _ = collate_token_batch(
                        [data.token_ids[int(r)] for r in batch], pad_id, device=reader.device)
                    out = forward_single(ids, mask)
                    for j, r in enumerate(batch):
                        out_logits[pos_of[int(r)]] = out["logits_single"][j].float().cpu().numpy()
                return out_logits
            for batch in grouped_batches:
                groups = [GroupExample(rows=(int(r),),
                                       prompts=(str(data.prompt_ids[int(r)]),),
                                       kind="pure", clean_blocks=(),
                                       w=np.ones((1, 1), dtype=np.float32))
                          for r in batch]
                ids, mask, spans, flat = pack_causal_batch(
                    groups, data, pad_id, eos_id, sep_id, max_packed_len, reader.device,
                    boundary_tokens=bool(reader.config.boundary_tokens),
                    has_bos=bool(reader.config.has_bos))
                out = reader.forward_causal(ids, mask, spans)
                for j, r in enumerate(flat):
                    out_logits[pos_of[int(r)]] = out["logits"][j].float().cpu().numpy()
            return out_logits
    finally:
        reader.train(was_training)


def predict_rows(reader: NextGenReader, data: PassageData, rows: np.ndarray, *,
                 pad_id: int, eos_id: int, sep_id: int,
                 token_budget: int = 8192, max_rows: int = 32,
                 max_packed_len: int = 2048,
                 return_single: bool = False) -> tuple[Any, ...]:
    """Mode-aware prediction returning (logits, embeds[, single_logits]) aligned to ``rows``.

    Every mode (``single`` / ``set_group`` / ``causal_group``) runs in
    eval mode under ``torch.inference_mode()`` and restores the reader's
    prior training flag in a ``finally`` block, so OOF/EMA validation
    never runs with dropout active.
    """
    was_training = bool(getattr(reader, "training", False))
    reader.eval()
    try:
        with torch.inference_mode():
            return _predict_rows_inner(
                reader, data, rows, pad_id=pad_id, eos_id=eos_id, sep_id=sep_id,
                token_budget=token_budget, max_rows=max_rows,
                max_packed_len=max_packed_len, return_single=return_single)
    finally:
        reader.train(was_training)


def _predict_rows_inner(reader: NextGenReader, data: PassageData, rows: np.ndarray, *,
                        pad_id: int, eos_id: int, sep_id: int,
                        token_budget: int = 8192, max_rows: int = 32,
                        max_packed_len: int = 2048,
                        return_single: bool = False) -> tuple[Any, ...]:
    rows = np.asarray(rows)
    mode = reader.config.mode
    if mode == "single" or reader.set_head is None and mode != "causal_group":
        # Batched single pass (also the fallback path for group modes below).
        h = np.empty((len(rows), reader.config.embed_dim), dtype=np.float32)
        logits = np.empty((len(rows), len(reader.config.labels)), dtype=np.float32)
        for batch in chunk_sorted_by_length(rows, data.token_lens, token_budget, max_rows):
            ids, mask, _ = collate_token_batch([data.token_ids[int(r)] for r in batch],
                                               pad_id, device=reader.device)
            out = reader.forward_single(ids, mask)
            pos = {int(r): i for i, r in enumerate(rows)}
            for j, r in enumerate(batch):
                h[pos[int(r)]] = out["h"][j].float().cpu().numpy()
                logits[pos[int(r)]] = out["logits_single"][j].float().cpu().numpy()
        if mode == "single":
            return (logits, h, logits.copy()) if return_single else (logits, h)
    if mode == "set_group":
        assert reader.set_head is not None
        h_all, style_all, single_logits = encode_rows_batched(
            reader, data, rows, token_budget, max_rows, pad_id)
        # True-prompt groups (OOF uses held-out prompts only), chunked to <=8.
        by_prompt: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by_prompt[str(data.prompt_ids[int(r)])].append(i)
        reader.eval()
        logits = single_logits.copy()
        for positions in by_prompt.values():
            for s in range(0, len(positions), 8):
                chunk = positions[s:s + 8]
                if len(chunk) == 1:
                    continue
                w = torch.full((len(chunk), len(chunk)), 0.95, device=reader.device)
                out = reader.set_head(
                    torch.as_tensor(h_all[chunk], device=reader.device),
                    torch.as_tensor(style_all[chunk], device=reader.device),
                    [int(data.token_lens[int(rows[i])]) for i in chunk],
                    [len(chunk)], [w],
                    torch.as_tensor(single_logits[chunk], device=reader.device))
                logits[chunk] = out["logits"].float().cpu().numpy()
        return (logits, h_all, single_logits) if return_single else (logits, h_all)
    if mode == "causal_group":
        h = np.empty((len(rows), reader.config.embed_dim), dtype=np.float32)
        logits = np.zeros((len(rows), len(reader.config.labels)), dtype=np.float32)
        counts = np.zeros(len(rows), dtype=np.float32)
        by_prompt2: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by_prompt2[str(data.prompt_ids[int(r)])].append(i)
        groups: list[list[int]] = []
        for positions in by_prompt2.values():
            for s in range(0, len(positions), 4):
                groups.append(positions[s:s + 4])
        reader.eval()
        for reverse in (False, True):
            for group in groups:
                grow = [int(rows[i]) for i in group]
                if reverse:
                    grow = grow[::-1]
                ex = GroupExample(rows=tuple(grow), prompts=tuple(str(data.prompt_ids[r]) for r in grow),
                                  kind="pure", clean_blocks=(), w=np.ones((len(grow), len(grow)), np.float32))
                ids, mask, spans, flat = pack_causal_batch(
                    [ex], data, pad_id, eos_id, sep_id, max_packed_len, reader.device,
                    boundary_tokens=bool(reader.config.boundary_tokens),
                    has_bos=bool(reader.config.has_bos))
                out = reader.forward_causal(ids, mask, spans)
                pos_of_row = {int(rows[i]): i for i in range(len(rows))}
                for j, r in enumerate(flat):
                    i = pos_of_row[int(r)]
                    logits[i] += out["logits"][j].float().cpu().numpy()
                    counts[i] += 1
                    if not reverse:
                        h[i] = out["h"][j].float().cpu().numpy()
        logits /= np.maximum(counts, 1)[:, None]
        if return_single:
            # Clean single-passage forward (group size = 1, zero peer
            # context) alongside the grouped logits above, so downstream
            # single vs group deltas never mix the two forwards.
            single_logits = _single_passage_logits(
                reader, data, rows, pad_id=pad_id, eos_id=eos_id, sep_id=sep_id,
                token_budget=token_budget, max_rows=max_rows,
                max_packed_len=max_packed_len)
            return logits, h, single_logits
        return logits, h
    raise ValueError(f"unknown mode {mode!r}")


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def _log_line(**kw: Any) -> None:
    print("[nextgen] " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def _save_resume(path: Path, reader: NextGenReader, ema: EMA, optimizer: Any,
                 scheduler: Any, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "ema": ema.state_dict(), "state": state,
                "python_rng": random.getstate(), "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state()}, path)


def train_one_run(reader: NextGenReader, data: PassageData, train_idx: np.ndarray,
                  val_idx: np.ndarray | None, *, pad_id: int, eos_id: int, sep_id: int,
                  out_dir: Path, args: argparse.Namespace,
                  run_label: str, resume_path: Path | None = None,
                  init_tensors: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    device = reader.device
    num_classes = len(reader.config.labels)
    rng = np.random.default_rng(args.seed)
    sampler = GroupSampler(data, train_idx, rng) if args.mode != "single" else None
    # Single-pass importance weights (loss only; sampler is unweighted):
    # clipped sqrt propensity (class-mean 1) x inverse-class-frequency
    # (mean 1) x length-bin quota, overall mean 1 over the training rows.
    # Indexed by original row id so group batches can look rows up directly.
    loss_weight_by_row = np.ones(len(data), dtype=np.float64)
    _train_arr = np.asarray(train_idx, dtype=np.int64)
    if _train_arr.size:
        loss_weight_by_row[_train_arr] = training_loss_weights(
            data, _train_arr, num_classes)
        _w_mean = float(loss_weight_by_row[_train_arr].mean())
        if _w_mean > 0:
            loss_weight_by_row[_train_arr] = loss_weight_by_row[_train_arr] / _w_mean
    effective_batch_size = int(getattr(args, "effective_batch_size", 0) or 0)
    effective_single = args.mode == "single" and effective_batch_size > 0
    kl_anchor = float(getattr(args, "kl_anchor", 0.0) or 0.0)

    lora_params = [p for n, p in reader.named_parameters()
                   if p.requires_grad and n.startswith("backbone")]
    head_params = [p for n, p in reader.named_parameters()
                   if p.requires_grad and not n.startswith("backbone")]
    if init_tensors:
        loaded, missing = load_reader_tensors(reader, init_tensors)
        _log_line(run=run_label, init_loaded=loaded, init_missing=len(missing))
    if bool(getattr(args, "freeze_backbone_s15", False)) and args.mode == "set_group":
        # Stage-1.5: freeze backbone + pool head, train ONLY set_head.
        for _name, _p in reader.named_parameters():
            if _name.startswith("backbone.") or _name.startswith("pool."):
                _p.requires_grad_(False)
        _log_line(run=run_label, freeze_backbone_s15=True)
        lora_params = [p for n, p in reader.named_parameters()
                       if p.requires_grad and n.startswith("backbone")]
        head_params = [p for n, p in reader.named_parameters()
                       if p.requires_grad and not n.startswith("backbone")]
    groups = [{"params": lora_params, "lr": args.lr},
              {"params": head_params, "lr": args.head_lr}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay,
                                  fused=(device.type == "cuda"))
    # LR schedule: cosine with warmup ratio over the planned optimizer steps.
    if args.mode == "single":
        if effective_single:
            steps_per_epoch = max(1, math.ceil(len(train_idx) / effective_batch_size))
            total_opt_steps = max(1, steps_per_epoch * int(args.epochs))
        else:
            steps_per_epoch = max(1, len(chunk_sorted_by_length(
                train_idx, data.token_lens, args.batch_token_budget, args.max_rows_per_batch)))
            total_opt_steps = max(1, math.ceil(steps_per_epoch * args.epochs / max(1, args.grad_accum)))
    else:
        steps_per_epoch = int(args.steps_per_epoch) or max(
            1, len(train_idx) // max(1, args.groups_per_batch * 4))
        total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(1, int(total_opt_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16" and device.type == "cuda"))
    ema = EMA(reader, decay=args.ema_decay)
    state: dict[str, Any] = {"global_step": 0, "epoch": 0, "batch_in_epoch": 0,
                             "best_ba": -1.0, "resume_skip_batches": 0}
    if resume_path is not None and (Path(resume_path) / "adapter_and_head.safetensors").is_file():
        load_reader_tensors(reader, load_checkpoint_tensors(resume_path))
        resume_file = Path(resume_path) / "resume.pt"
        if resume_file.is_file():
            saved = torch.load(resume_file, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            ema.load_state_dict(saved["ema"])
            state.update(saved["state"])
            state["resume_skip_batches"] = int(state.get("batch_in_epoch", 0))
            random.setstate(saved["python_rng"])
            np.random.set_state(saved["np_rng"])
            torch.set_rng_state(saved["torch_rng"])
        _log_line(run=run_label, resumed=str(resume_path), step=state["global_step"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest").mkdir(exist_ok=True)
    (out_dir / "best").mkdir(exist_ok=True)

    def evaluate_ema() -> float | None:
        if val_idx is None or len(val_idx) == 0:
            return None
        was_training = reader.training
        backup = ema.apply_to(reader)
        try:
            logits, _ = predict_rows(reader, data, val_idx, pad_id=pad_id, eos_id=eos_id,
                                     sep_id=sep_id, token_budget=args.batch_token_budget,
                                     max_rows=args.max_rows_per_batch,
                                     max_packed_len=args.max_packed_len)
        finally:
            ema.restore(reader, backup)
            reader.train(was_training)
        pred = logits.argmax(axis=1)
        return balanced_accuracy(data.label_codes[val_idx], pred, num_classes)

    def save_latest(metrics: dict[str, Any] | None = None) -> None:
        save_checkpoint(reader, out_dir / "latest", extra=metrics)
        _save_resume(out_dir / "latest" / "resume.pt", reader, ema, optimizer, scheduler, state)

    def save_best_ema(metrics: dict[str, Any] | None = None) -> None:
        backup = ema.apply_to(reader)
        try:
            save_checkpoint(reader, out_dir / "best", shadow=None, extra=metrics)
        finally:
            ema.restore(reader, backup)

    start_time = time.monotonic()
    last_save = start_time
    total_rows_seen = 0
    total_tokens_seen = 0
    accum_count = 0
    anchor_logits_by_row: np.ndarray | None = None
    if args.mode == "set_group" and kl_anchor > 0 and len(train_idx):
        # Frozen snapshot of the init single-passage logits (KL anchor).
        anchor_logits_by_row = np.zeros((len(data), num_classes), dtype=np.float32)
        anchor_logits_by_row[_train_arr] = _single_passage_logits(
            reader, data, _train_arr, pad_id=pad_id, eos_id=eos_id, sep_id=sep_id,
            token_budget=args.batch_token_budget, max_rows=args.max_rows_per_batch,
            max_packed_len=args.max_packed_len)
        _log_line(run=run_label, kl_anchor=kl_anchor, anchor_rows=int(len(_train_arr)))
    reader.train()
    for epoch in range(int(state.get("epoch", 0)), int(args.epochs)):
        state["epoch"] = epoch
        state["batch_in_epoch"] = 0
        if args.mode == "single":
            if effective_single:
                batches = make_effective_single_batches(
                    data, train_idx, rng=rng, token_budget=args.batch_token_budget,
                    max_rows=args.max_rows_per_batch,
                    effective_batch_size=effective_batch_size)
            else:
                batches = make_single_batches(
                    data, train_idx, rng=rng, token_budget=args.batch_token_budget,
                    max_rows=args.max_rows_per_batch, num_classes=num_classes)
            batch_iter: Iterable[Any] = batches
            n_batches = len(batches)
        else:
            n_batches = steps_per_epoch * max(1, args.grad_accum)
            batch_iter = range(n_batches)
        skip = int(state.pop("resume_skip_batches", 0)) if epoch == int(state.get("epoch", 0)) else 0
        for batch_no, batch in enumerate(batch_iter):
            if skip and batch_no < skip:
                continue
            state["batch_in_epoch"] = batch_no
            step_tokens = step_rows = 0
            losses: dict[str, float] = {}
            already_backward = False
            if args.mode == "single" and effective_single:
                # Fixed logical batch: microbatch losses normalised by the
                # LOGICAL size B_cur (weights already mean-1 over train),
                # each backpropped, ONE optimizer step per logical batch.
                microbatches = batch
                b_cur = int(sum(len(np.asarray(mb)) for mb in microbatches))
                loss_value = 0.0
                for mb in microbatches:
                    mrows = np.asarray(mb)
                    ids, mask, _ = collate_token_batch(
                        [data.token_ids[int(r)] for r in mrows], pad_id, device=device)
                    targets = torch.as_tensor(data.label_codes[mrows], device=device)
                    weights = torch.as_tensor(loss_weight_by_row[mrows], device=device,
                                              dtype=torch.float32)
                    out = reader.forward_single(ids, mask)
                    per_row_ce = F.cross_entropy(
                        out["logits_single"].float(), targets.long(), reduction="none",
                        label_smoothing=float(args.label_smoothing))
                    micro_loss = (per_row_ce * weights).sum() / float(max(1, b_cur))
                    scaler.scale(micro_loss).backward()
                    loss_value += float(micro_loss.detach()) * len(mrows)
                    step_rows += len(mrows)
                    step_tokens += int(mask.sum())
                loss = torch.as_tensor(loss_value / max(1, b_cur), device=device)
                losses = {"ce": float(loss.detach())}
                already_backward = True
            elif args.mode == "single":
                rows = np.asarray(batch)
                ids, mask, _ = collate_token_batch(
                    [data.token_ids[int(r)] for r in rows], pad_id, device=device)
                targets = torch.as_tensor(data.label_codes[rows], device=device)
                weights = torch.as_tensor(loss_weight_by_row[rows], device=device, dtype=torch.float32)
                out = reader.forward_single(ids, mask)
                ce = weighted_ce_loss(out["logits_single"], targets, sample_weight=weights,
                                      label_smoothing=args.label_smoothing)
                loss = ce
                losses = {"ce": float(ce.detach())}
                step_rows, step_tokens = len(rows), int(mask.sum())
            elif args.mode == "set_group":
                assert sampler is not None and reader.set_head is not None
                samples = [sampler.sample() for _ in range(args.groups_per_batch)]
                flat_rows = np.concatenate([np.asarray(g.rows) for g in samples])
                ids, mask, lengths = collate_token_batch(
                    [data.token_ids[int(r)] for r in flat_rows], pad_id, device=device)
                targets = torch.as_tensor(data.label_codes[flat_rows], device=device)
                weights = torch.as_tensor(loss_weight_by_row[flat_rows], device=device, dtype=torch.float32)
                out = reader.forward_set(ids, mask, lengths.tolist(),
                                         [len(g.rows) for g in samples],
                                         [torch.as_tensor(g.w, device=device) for g in samples])
                logits = out["logits"]
                ce = weighted_ce_loss(logits, targets, sample_weight=weights,
                                      label_smoothing=args.label_smoothing)
                flat_prompts = [p for g in samples for p in g.prompts]
                swap = swap_loss(logits, targets.cpu(), flat_prompts, margin=args.swap_margin)
                set_losses = []
                offset = 0
                for g in samples:
                    for block in g.clean_blocks:
                        if len(block) >= 2:
                            idx = torch.tensor([offset + b for b in block], device=device)
                            set_losses.append(set_partition_loss(logits[idx], targets[idx]))
                    offset += len(g.rows)
                set_loss = torch.stack(set_losses).mean() if set_losses else logits.sum() * 0.0
                prompt_loss = prompt_bce_loss(out["pair_logits_list"],
                                              [g.prompts for g in samples])
                loss = ce + SWAP_WEIGHT * swap + SET_WEIGHT * set_loss + PROMPT_WEIGHT * prompt_loss
                losses = {"ce": float(ce.detach()), "swap": float(swap.detach()),
                          "set": float(set_loss.detach()), "prompt": float(prompt_loss.detach())}
                if kl_anchor > 0 and anchor_logits_by_row is not None:
                    logits_single = out["logits_single"]
                    ce_single = weighted_ce_loss(
                        logits_single, targets, sample_weight=weights,
                        label_smoothing=args.label_smoothing)
                    ref = torch.as_tensor(anchor_logits_by_row[flat_rows], device=device)
                    kl_loss = F.kl_div(
                        F.log_softmax(logits_single.float(), dim=-1),
                        F.softmax(ref.float(), dim=-1), reduction="batchmean")
                    loss = loss + kl_anchor * kl_loss + ce_single
                    losses["ce_single"] = float(ce_single.detach())
                    losses["kl"] = float(kl_loss.detach())
                step_rows, step_tokens = len(flat_rows), int(mask.sum())
            else:  # causal_group
                assert sampler is not None
                samples = [sampler.sample(sizes=(1, 4), size_weights=(0.35, 0.65))
                           for _ in range(args.groups_per_batch)]
                ids, mask, spans, flat_rows_list = pack_causal_batch(
                    samples, data, pad_id, eos_id, sep_id, args.max_packed_len, device,
                    shuffle=True, rng=rng,
                    boundary_tokens=bool(reader.config.boundary_tokens),
                    has_bos=bool(reader.config.has_bos))
                flat_rows = np.asarray(flat_rows_list, dtype=np.int64)
                out = reader.forward_causal(ids, mask, spans)
                targets = torch.as_tensor(data.label_codes[flat_rows], device=device)
                weights = torch.as_tensor(loss_weight_by_row[flat_rows], device=device, dtype=torch.float32)
                ce = weighted_ce_loss(out["logits"], targets, sample_weight=weights,
                                      label_smoothing=args.label_smoothing)
                row_to_prompt = {int(r): str(data.prompt_ids[int(r)]) for r in flat_rows}
                flat_prompts = [row_to_prompt[int(r)] for r in flat_rows]
                swap = swap_loss(out["logits"], targets.cpu(), flat_prompts, margin=args.swap_margin)
                loss = ce + SWAP_WEIGHT * swap
                losses = {"ce": float(ce.detach()), "swap": float(swap.detach())}
                step_rows, step_tokens = len(flat_rows), int(mask.sum())
            if not already_backward:
                scaler.scale(loss / max(1, args.grad_accum)).backward()
            total_rows_seen += step_rows
            total_tokens_seen += step_tokens
            accum_count += 1
            grad_accum_eff = 1 if effective_single else max(1, int(args.grad_accum))
            if accum_count < grad_accum_eff and batch_no < n_batches - 1:
                continue
            accum_count = 0
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for p in reader.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(reader)
            state["global_step"] = int(state["global_step"]) + 1
            if state["global_step"] % max(1, args.log_every) == 0:
                elapsed = max(time.monotonic() - start_time, 1e-9)
                remaining = total_opt_steps - int(state["global_step"])
                eta = remaining * elapsed / max(1, int(state["global_step"]))
                _log_line(run=run_label, epoch=epoch, step=state["global_step"],
                          loss=round(float(loss.detach()), 4),
                          **{k: round(v, 4) for k, v in losses.items()},
                          tok_s=round(total_tokens_seen / elapsed, 1),
                          rows_s=round(total_rows_seen / elapsed, 2),
                          gpu_mb=round(gpu_memory_mb(device), 1), eta_s=round(eta, 1))
            if (state["global_step"] % max(1, args.save_every_steps) == 0
                    or time.monotonic() - last_save >= args.save_every_minutes * 60):
                save_latest({"step": state["global_step"], "epoch": epoch})
                last_save = time.monotonic()
        ba = evaluate_ema()
        _log_line(run=run_label, epoch_done=epoch, val_ba=None if ba is None else round(ba, 4),
                  step=state["global_step"])
        if ba is not None and ba > float(state.get("best_ba", -1.0)):
            state["best_ba"] = ba
            save_best_ema({"val_ba": ba, "step": state["global_step"], "epoch": epoch})
        save_latest({"step": state["global_step"], "epoch": epoch, "val_ba": ba})
        state["batch_in_epoch"] = 0
        last_save = time.monotonic()
    if not (out_dir / "best" / "adapter_and_head.safetensors").is_file() or float(state.get("best_ba", -1)) < 0:
        save_best_ema({"step": state["global_step"], "val_ba": state.get("best_ba")})
    save_latest({"step": state["global_step"], "done": True})
    # OOF / final prediction with EMA weights.
    result: dict[str, Any] = {"best_ba": state.get("best_ba"), "steps": state["global_step"]}
    if val_idx is not None and len(val_idx):
        backup = ema.apply_to(reader)
        try:
            logits, embeds, single_logits = predict_rows(
                reader, data, val_idx, pad_id=pad_id, eos_id=eos_id,
                sep_id=sep_id, token_budget=args.batch_token_budget,
                max_rows=args.max_rows_per_batch,
                max_packed_len=args.max_packed_len, return_single=True)
        finally:
            ema.restore(reader, backup)
        group_ba = balanced_accuracy(
            data.label_codes[val_idx], logits.argmax(axis=1), num_classes)
        result.update({"val_logits": logits, "val_embeds": embeds,
                       "val_single_logits": single_logits,
                       "val_ba_ema": group_ba, "val_group_ba_ema": group_ba,
                       "group_ba": group_ba})
        if single_logits is not None:
            single_ba = balanced_accuracy(
                data.label_codes[val_idx], single_logits.argmax(axis=1), num_classes)
            result["val_single_ba_ema"] = single_ba
            result["single_ba"] = single_ba
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train next-gen single/group readers (H100).")
    p.add_argument("--base", required=True,
                   help="HF id or local path, e.g. Qwen/Qwen3.8-27B, google/gemma-4-12b")
    p.add_argument("--mode", choices=("single", "set_group", "causal_group"), default="single")
    p.add_argument("--quant", choices=("none", "nf4"), default="none",
                   help="none=BF16 LoRA (8B/12B/14B); nf4=4-bit NF4 double-quant (27B/31B/32B)")
    p.add_argument("--train-csv", default="data/train.csv")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default=None, help="defaults to 'model' else 'label'")
    p.add_argument("--out", default="runs/nextgen_reader")
    p.add_argument("--stage2", action="store_true",
                   help="after Stage-1, strict 5-fold GroupKFold on train.csv -> oof_logits.npz")
    p.add_argument("--full", action="store_true", help="train on all rows (final model)")
    p.add_argument("--fold", type=int, default=-1, help="single fold index for --stage2 (-1 = all)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="prompt-grouped val fraction when neither --stage2 nor --full")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--max-packed-len", type=int, default=2048)
    p.add_argument("--keep-layers", type=int, default=0, help="0 = all backbone layers")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--swap-margin", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default=None,
                   help="comma list; default = all candidates present in the backbone")
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--set-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pool-fractions", default="0.25,0.40,0.55,0.70,0.85,1.0")
    p.add_argument("--batch-token-budget", type=int, default=16384)
    p.add_argument("--max-rows-per-batch", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--effective-batch-size", type=int, default=16,
                   help="logical batch size for single mode (0 = legacy grad-accum behaviour)")
    p.add_argument("--boundary-tokens", dest="boundary_tokens", action="store_true",
                   default=None, help="BOS/EOS boundary tokenisation (default: True fresh, inherited from checkpoint)")
    p.add_argument("--no-boundary-tokens", dest="boundary_tokens", action="store_false",
                   help="legacy tokenisation without boundary tokens")
    p.add_argument("--head-type", choices=("legacy_mix", "per_layer_v2"), default=None,
                   help="pooling head (default: per_layer_v2 fresh, inherited from checkpoint)")
    p.add_argument("--freeze-backbone-s15", action="store_true",
                   help="Stage-1.5 set_group: freeze backbone + pool head, train only set_head")
    p.add_argument("--kl-anchor", type=float, default=None,
                   help="KL anchor to frozen init single logits (default 0.5 for set/causal with --init-from, else 0)")
    p.add_argument("--groups-per-batch", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=0, help="0 = auto for group modes")
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    p.add_argument("--save-every-steps", type=int, default=200)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing for higher throughput when VRAM allows")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--max-rows", type=int, default=0, help="debug cap on rows (0 = all)")
    p.add_argument("--init-from", default=None,
                   help="checkpoint dir to warm-start LoRA+heads (e.g. Stage-1 -> Stage-2)")
    p.add_argument("--eval-only", action="store_true",
                   help="score --init-from checkpoint out-of-sample on --train-csv -> --eval-out-name (default: oof_s1_oos.npz for --mode single, else oof_s15_oos.npz)")
    p.add_argument("--eval-out-name", default=None,
                   help="filename for --eval-only OOF output (default None = oof_s1_oos.npz in single mode, else oof_s15_oos.npz)")
    p.add_argument("--resume", default=None, help="checkpoint dir with latest/resume.pt")
    args = p.parse_args(argv)
    if int(getattr(args, "effective_batch_size", 0)) < 0:
        p.error("--effective-batch-size must be >= 0")
    _from_checkpoint = bool(getattr(args, "init_from", None) or getattr(args, "eval_only", False))
    if args.boundary_tokens is None and not _from_checkpoint:
        args.boundary_tokens = True
    if args.head_type is None and not _from_checkpoint:
        args.head_type = "per_layer_v2"
    if args.kl_anchor is None:
        args.kl_anchor = 0.5 if (args.mode != "single" and args.init_from) else 0.0
    if getattr(args, "eval_out_name", None) is None:
        args.eval_out_name = "oof_s1_oos.npz" if args.mode == "single" else "oof_s15_oos.npz"
    elif Path(str(args.eval_out_name)).name != str(args.eval_out_name):
        p.error("--eval-out-name must be a plain filename (no directories)")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    if args.base in KNOWN_BACKBONES:
        pass
    elif "/" not in args.base and not Path(args.base).exists():
        _log_line(warn=f"base {args.base!r} is not a known backbone or local path")
    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    fractions = tuple(float(x) for x in args.pool_fractions.split(",") if x.strip())
    targets = [x.strip() for x in args.lora_targets.split(",")] if args.lora_targets else None

    if str(args.train_csv).endswith(".parquet"):
        frame = pd.read_parquet(args.train_csv)
    else:
        frame = pd.read_csv(args.train_csv, dtype={"id": str}, keep_default_na=False)
    if "id" not in frame.columns:
        frame["id"] = [f"row_{i}" for i in range(len(frame))]
    else:
        frame["id"] = frame["id"].astype(str)
    if args.text_col != "text" and args.text_col in frame:
        frame["text"] = frame[args.text_col]
    if args.label_col and args.label_col != "model":
        frame["model"] = frame[args.label_col]
    if args.max_rows:
        frame = frame.head(args.max_rows).reset_index(drop=True)
    observed = sorted(frame["model"].astype(str).unique()) if "model" in frame else sorted(frame["label"].unique())
    labels = LABELS if set(observed) == set(LABELS) else tuple(observed)
    if len(labels) != 18:
        _log_line(warn=f"expected 18 labels, found {len(labels)}: {list(labels)}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_tensors = load_checkpoint_tensors(args.init_from) if args.init_from else None

    # Inherit boundary/head config from the source checkpoint unless the
    # CLI flags were given explicitly (None = inherit; fresh = defaults
    # already resolved in parse_args).
    _ckpt_cfg = None
    for _src in (getattr(args, "init_from", None), getattr(args, "resume", None)):
        if _src:
            try:
                _ckpt_cfg = read_checkpoint_config(_src)
                break
            except Exception:
                _ckpt_cfg = None
    if getattr(args, "boundary_tokens", None) is None:
        args.boundary_tokens = bool(_ckpt_cfg.boundary_tokens) if _ckpt_cfg is not None else True
    if getattr(args, "head_type", None) is None:
        args.head_type = _ckpt_cfg.head_type if _ckpt_cfg is not None else "per_layer_v2"
    # Inherited BOS flag: stored has_bos wins, with legacy derivation for
    # checkpoints whose stored has_bos is False under boundary+Gemma.
    args._inherited_has_bos = None
    if _ckpt_cfg is not None:
        args._inherited_has_bos = bool(getattr(_ckpt_cfg, "has_bos", False)) or (
            bool(getattr(_ckpt_cfg, "boundary_tokens", False))
            and "gemma" in str(getattr(_ckpt_cfg, "backbone", "") or "").lower())

    if args.eval_only:
        if not init_tensors:
            raise ValueError("--eval-only requires --init-from <checkpoint_dir>")
        reader, tokenizer = build_reader(
            backbone_name=args.base, mode=args.mode, quant=args.quant, compute_dtype=dtype,
            device=device, local_files_only=args.local_files_only, attn_implementation=args.attn,
            gradient_checkpointing=False, keep_layers=args.keep_layers, use_lora=True,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            lora_targets=targets, embed_dim=args.embed_dim, set_dim=args.set_dim,
            dropout=args.dropout, pool_fractions=fractions, labels=labels,
            max_len=args.max_len, max_packed_len=args.max_packed_len,
            head_type=args.head_type, boundary_tokens=args.boundary_tokens,
            has_bos=getattr(args, "_inherited_has_bos", None))
        loaded, missing = load_reader_tensors(reader, init_tensors)
        _log_line(eval_only=True, loaded=loaded, missing=len(missing), mode=args.mode)
        pad_id = ensure_pad_token(tokenizer)
        eos_id, sep_id = separator_ids(tokenizer)
        data = PassageData.from_frame(frame, tokenizer, labels, args.max_len,
                                      boundary_tokens=args.boundary_tokens,
                                      backbone_name=args.base,
                                      has_bos=bool(reader.config.has_bos))
        folds = make_folds(data.prompt_ids, n_splits=args.folds)
        all_idx = np.arange(len(data), dtype=np.int64)
        logits, embeds, single_logits = predict_rows(
            reader, data, all_idx, pad_id=pad_id, eos_id=eos_id, sep_id=sep_id,
            token_budget=args.batch_token_budget, max_rows=args.max_rows_per_batch,
            max_packed_len=args.max_packed_len, return_single=True)
        lp = logits - torch.logsumexp(torch.as_tensor(logits), dim=1).numpy()[:, None]
        extra_npz: dict[str, Any] = {}
        pooled_single_ba = None
        if single_logits is not None:
            slp = single_logits - torch.logsumexp(torch.as_tensor(single_logits), dim=1).numpy()[:, None]
            extra_npz["single_lp"] = slp.astype(np.float32)
            extra_npz["single_logits"] = single_logits.astype(np.float32)
            pooled_single_ba = balanced_accuracy(data.label_codes, single_logits.argmax(axis=1), len(labels))
        pooled_ba = balanced_accuracy(data.label_codes, logits.argmax(axis=1), len(labels))
        per_class = {
            labels[c]: round(float((logits.argmax(axis=1)[data.label_codes == c] == c).mean()), 4)
            for c in range(len(labels)) if (data.label_codes == c).any()
        }
        eval_out_name = getattr(args, "eval_out_name", None) or (
            "oof_s1_oos.npz" if args.mode == "single" else "oof_s15_oos.npz")
        np.savez(out_dir / eval_out_name, ids=data.ids, lp=lp.astype(np.float32),
                 logits=logits.astype(np.float32), embeds=embeds.astype(np.float32),
                 labels=data.label_codes, folds=folds, label_names=np.array(list(labels)),
                 **extra_npz)
        summary = {"eval_only": True, "init_from": str(args.init_from), "mode": args.mode,
                   "eval_out": eval_out_name,
                   "pooled_ba": pooled_ba, "pooled_single_ba": pooled_single_ba,
                   "group_ba": pooled_ba, "single_ba": pooled_single_ba,
                   "rows": int(len(data)), "per_class_recall": per_class}
        metrics_name = ("metrics_" + eval_out_name[:-4] + ".json"
                        if eval_out_name.endswith(".npz") else "metrics_s15_oos.json")
        (out_dir / metrics_name).write_text(json.dumps(summary, indent=2) + "\n")
        _log_line(eval_only_done=True, pooled_ba=round(pooled_ba, 4),
                  pooled_single_ba=None if pooled_single_ba is None else round(pooled_single_ba, 4),
                  group_ba=round(pooled_ba, 4),
                  single_ba=None if pooled_single_ba is None else round(pooled_single_ba, 4),
                  rows=int(len(data)))
        return

    def build() -> tuple[NextGenReader, Any]:
        return build_reader(
            backbone_name=args.base, mode=args.mode, quant=args.quant, compute_dtype=dtype,
            device=device, local_files_only=args.local_files_only, attn_implementation=args.attn,
            gradient_checkpointing=not args.no_grad_ckpt, keep_layers=args.keep_layers, use_lora=True,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            lora_targets=targets, embed_dim=args.embed_dim, set_dim=args.set_dim,
            dropout=args.dropout, pool_fractions=fractions, labels=labels,
            max_len=args.max_len, max_packed_len=args.max_packed_len,
            head_type=args.head_type, boundary_tokens=args.boundary_tokens,
            has_bos=getattr(args, "_inherited_has_bos", None))

    if args.stage2 and not args.full:
        # Encode once with a standalone tokenizer; fold backbones reuse it.
        tokenizer_tmp = load_tokenizer(args.base, local_files_only=args.local_files_only)
        pad_id = set_pad_token(tokenizer_tmp)
        eos_id, sep_id = separator_ids(tokenizer_tmp)
        data = PassageData.from_frame(frame, tokenizer_tmp, labels, args.max_len,
                                      boundary_tokens=args.boundary_tokens,
                                      backbone_name=args.base)
        del tokenizer_tmp
        folds = make_folds(data.prompt_ids, n_splits=args.folds)
        fold_list = [args.fold] if args.fold >= 0 else list(range(args.folds))
        oof_logits = np.full((len(data), len(labels)), np.nan, dtype=np.float32)
        oof_single_logits = np.full((len(data), len(labels)), np.nan, dtype=np.float32)
        oof_embeds = np.full((len(data), args.embed_dim), np.nan, dtype=np.float32)
        per_fold: dict[str, Any] = {}
        for fold in fold_list:
            train_idx = np.flatnonzero(folds != fold)
            val_idx = np.flatnonzero(folds == fold)
            reader, tok = build()
            pad_id = ensure_pad_token(tok)
            eos_id, sep_id = separator_ids(tok)
            result = train_one_run(
                reader, data, train_idx, val_idx, pad_id=pad_id, eos_id=eos_id, sep_id=sep_id,
                out_dir=out_dir / f"fold{fold}", args=args, run_label=f"stage2-fold{fold}",
                resume_path=Path(args.resume) / f"fold{fold}" if args.resume else None,
                init_tensors=init_tensors)
            oof_logits[val_idx] = result["val_logits"]
            if result.get("val_single_logits") is not None:
                oof_single_logits[val_idx] = result["val_single_logits"]
            oof_embeds[val_idx] = result["val_embeds"]
            per_fold[str(fold)] = {k: result[k] for k in (
                "best_ba", "val_ba_ema", "val_single_ba_ema", "val_group_ba_ema",
                "single_ba", "group_ba", "steps") if k in result}
            del reader, tok
            if device.type == "cuda":
                torch.cuda.empty_cache()
        covered = ~np.isnan(oof_logits[:, 0])
        lp = np.full_like(oof_logits, np.nan)
        if covered.any():
            lp[covered] = oof_logits[covered] - torch.logsumexp(
                torch.as_tensor(oof_logits[covered]), dim=1).numpy()[:, None]
        extra_npz: dict[str, Any] = {}
        has_single = bool(covered.any() and not np.isnan(oof_single_logits[covered, 0]).any())
        if has_single:
            slp = oof_single_logits[covered] - torch.logsumexp(
                torch.as_tensor(oof_single_logits[covered]), dim=1).numpy()[:, None]
            extra_npz["single_lp"] = slp
            extra_npz["single_logits"] = oof_single_logits[covered]
        np.savez(out_dir / "oof_logits.npz", ids=data.ids[covered], lp=lp[covered],
                 logits=oof_logits[covered],
                 embeds=oof_embeds[covered], labels=data.label_codes[covered],
                 folds=folds[covered], label_names=np.array(list(labels)), **extra_npz)
        pooled_group_ba = balanced_accuracy(data.label_codes[covered],
                                            np.nanargmax(oof_logits[covered], axis=1),
                                            len(labels)) if covered.any() else None
        pooled_single_ba = balanced_accuracy(data.label_codes[covered],
                                             np.nanargmax(oof_single_logits[covered], axis=1),
                                             len(labels)) if has_single else None
        summary = {"per_fold": per_fold,
                   "pooled_ba": pooled_group_ba, "pooled_single_ba": pooled_single_ba,
                   "group_ba": pooled_group_ba, "single_ba": pooled_single_ba,
                   "rows": int(covered.sum())}
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        _log_line(stage2_done=True, pooled_ba=summary["pooled_ba"],
                  pooled_single_ba=summary["pooled_single_ba"],
                  group_ba=summary["group_ba"], single_ba=summary["single_ba"],
                  rows=int(covered.sum()))
        return

    reader, tokenizer = build()
    pad_id = set_pad_token(tokenizer)
    eos_id, sep_id = separator_ids(tokenizer)
    data = PassageData.from_frame(frame, tokenizer, labels, args.max_len,
                                  boundary_tokens=args.boundary_tokens,
                                  backbone_name=args.base)
    if args.full:
        train_idx, val_idx = np.arange(len(data)), None
        run_dir = out_dir / "full"
    elif args.val_frac and args.val_frac > 0:
        train_idx, val_idx = prompt_split(data.prompt_ids, args.val_frac,
                                          np.random.default_rng(args.seed))
        run_dir = out_dir / "stage1"
    else:
        train_idx, val_idx = np.arange(len(data)), None
        run_dir = out_dir / "stage1"
    result = train_one_run(reader, data, train_idx, val_idx, pad_id=pad_id, eos_id=eos_id,
                           sep_id=sep_id, out_dir=run_dir, args=args,
                           run_label="full" if args.full else "stage1",
                           resume_path=Path(args.resume) if args.resume else None,
                           init_tensors=init_tensors)
    (run_dir / "run_metrics.json").write_text(json.dumps(
        {k: v for k, v in result.items() if k in (
            "best_ba", "val_ba_ema", "val_single_ba_ema", "val_group_ba_ema",
            "single_ba", "group_ba", "steps")}, indent=2) + "\n")
    _log_line(done=True, best=result.get("best_ba"), val_ba_ema=result.get("val_ba_ema"))


if __name__ == "__main__":
    main()
