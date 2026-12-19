"""Family-Specialized Class-Tagged Generative LM & Multi-Source ATLAS (Codex §5.2-5.3).

One frozen causal-LM backbone (``Qwen/Qwen3-8B-Base``, ``Qwen/Qwen3-14B-Base``,
``google/gemma-4-12b``, ...) is adapted per author family with a hierarchical
routed LoRA plus learned continuous author prefixes:

.. math::
    W_c = W_0 + B_s A_s [+ B_{f(c)} A_f] + B_c A_c

- shared LoRA ``(A_s, B_s)`` on ``q/k/v/o/down_proj`` learns the competition
  writing distribution;
- optional family LoRA ``(A_f, B_f)`` (one up-projection per provider family,
  enabled for multi-family ATLAS runs);
- author-specific up-projections ``B_c`` with a shared ``A_c``;
- ``n_prefix=8`` learned continuous prefix embeddings per candidate author.

A single expanded batch scores many ``(passage, author)`` pairs without
reloading weights: rows are repeated per candidate author, the routed LoRA
gathers ``B_c`` per row, and the author's prefix is prepended. Routing reaches
the stock HF modules through a *sticky* per-forward author context set on each
routed linear before the backbone call. The context intentionally persists
until the next forward, so gradient-checkpointing recomputation during
``backward()`` still sees the correct authors; consequently all graphs from
one forward must be consumed (backward / no-grad) before the next forward
with different authors. This module always does so sequentially.

Training objective (§5.3), with ``ell_c(x)`` the mean token log-likelihood
(including a final EOS) of passage ``x`` under author ``c``:

.. math::
    L_LM   = -ell_y(x)
    L_attr = -log exp(S_y/T) / sum_{c in C_i} exp(S_c/T),  S_c = L^alpha ell_c
    D_ab   = ell_a(x_a) + ell_b(x_b) - ell_a(x_b) - ell_b(x_a)
    L      = L_LM + 0.15 L_attr + 0.10 softplus(-D_ab / T)

``C_i`` is the true author plus its same-family hard negatives (all of them
by default for 4-5-way family experts; ``--attr-negatives`` subsamples for
18-way ATLAS). The swap term uses same-``prompt_id`` passage pairs co-occurring
in a batch (the batch sampler groups prompts so such pairs occur). With one
or more hard pairs (``--hard-pairs "a:b:w1,c:d:w2"``; legacy ``--hard-pair
a,b`` is a single pair of weight 1.0) the swap term is replaced by the
normalized ``w_ab``-weighted average, over active pairs, of the balanced
binary + same-prompt ranking loss on the length-scaled margin
``g_ab(x) = (L_x**score_alpha / temperature) * (ell_a - ell_b)`` — no extra
trainable parameters. ``--eval-external-parquet`` additionally scores
prompt-disjoint external passages after a single-fold/final run.

Usage::

    # 5-fold GroupKFold-by-prompt OOF for the Claude expert
    python -m ntllm.train_family_clm --train data/train.csv \
        --backbone Qwen/Qwen3-8B-Base --family claude \
        --output runs/clm_claude --oof --epochs 2 --batch-size 8

    # single fold / full-data fit, then score new passages with --infer
    python -m ntllm.train_family_clm --train data/train.csv --family gpt \
        --output runs/clm_gpt_final --fold final
    python -m ntllm.train_family_clm --infer --adapter runs/clm_gpt_final/final \
        --input data/test.csv --output runs/clm_gpt_test

Inference writes both per-author mean log-likelihoods ``ll[N, K]`` (plus
``n_tok``, ids, optional fold/prompt/label) and compact per-token
``(lp, entropy, top1)`` fp16 trajectories packed into one ``.npz`` whose
``traj_offsets`` index ``(row, author)`` pairs row-major — consumable directly
by ``trajectory_reader.pair_channels_from_clm`` /
``multiclass_channels_from_clm``. Adapters are tiny: a
``clm_adapter.safetensors`` (routed LoRA + prefixes only, backbone excluded)
plus ``clm_config.json``.

Sizing note: training scores ``batch_size * candidates`` passage copies per
step in one forward (optionally chunked by rows), so keep
``--batch-size`` small enough for the LM-head logits of one expanded chunk
on your GPU. Inference chunks expanded rows automatically.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = {
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
               "claude-opus-5", "claude-sonnet-5"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
               "gemini-3.8-flash"),
    "glm": ("glm-5.3", "glm-5.3-flash"),
}
ALL_AUTHORS = tuple(sorted(
    {author for group in FAMILIES.values() for author in group}
    | {"kimi-k3", "qwen3.8-max"}))
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")


def family_of_author(author):
    """Provider family of a competition label (ATLAS family-adapter key)."""
    name = str(author).lower()
    for family in ("claude", "gpt", "gemini", "glm"):
        if name.startswith(family):
            return family
    return "other"


def resolve_device(name="auto"):
    if name and name != "auto":
        device = torch.device(name)
    elif torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    elif torch.backends.mps.is_available():
        device = torch.backends.mps.device()
    else:
        device = torch.device("cpu")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def normalize_hard_pairs(hard_pairs=None, hard_pair=None, candidates=None):
    """Normalize hard-pair specs to a tuple of ``(author_a, author_b, weight)``.

    Accepts the multi-pair ``hard_pairs`` (entries ``(a, b)`` or
    ``(a, b, w)``, weights defaulting to 1.0) and/or the legacy single
    ``hard_pair=(a, b)`` (weight 1.0). Explicit ``hard_pairs`` win on
    duplicates (same unordered author pair); orientation of the first
    occurrence is kept. Raises ``ValueError`` for non-distinct authors,
    authors absent from ``candidates`` (when given), or non-positive /
    non-finite weights.
    """
    specs, seen = [], set()

    def add(author_a, author_b, weight):
        a, b = str(author_a).strip(), str(author_b).strip()
        if not a or not b or a == b:
            raise ValueError(
                f"hard_pairs entries need two distinct authors, got ({a!r}, {b!r}).")
        try:
            w = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"hard pair ({a}, {b}) weight {weight!r} is not a number.") from exc
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"hard pair ({a}, {b}) weight must be > 0, got {w}.")
        if candidates is not None:
            unknown = [x for x in (a, b) if x not in candidates]
            if unknown:
                raise ValueError(
                    f"hard pair authors not in candidates: {unknown}; "
                    f"candidates={list(candidates)}")
        key = frozenset((a, b))
        if key not in seen:
            seen.add(key)
            specs.append((a, b, w))

    def consume(item, where):
        if isinstance(item, str):
            raise ValueError(
                f"{where} entries must be (author_a, author_b[, weight]) pairs, "
                f"got the string {item!r}; use parse_hard_pairs for CLI specs.")
        try:
            parts = tuple(item)
        except TypeError as exc:
            raise ValueError(f"{where} entry {item!r} is not a pair.") from exc
        if len(parts) == 2:
            add(parts[0], parts[1], 1.0)
        elif len(parts) == 3:
            add(parts[0], parts[1], parts[2])
        else:
            raise ValueError(
                f"{where} entry {item!r} must hold 2 authors and an optional weight.")

    def consume_maybe_single(spec, where):
        if spec is None:
            return
        if isinstance(spec, str):
            raise ValueError(
                f"{where} must be a pair or list of pairs, got the string {spec!r}; "
                f"a 2-tuple of author names is required, e.g. "
                f"('gemini-3.7-flash', 'gemini-3.8-flash').")
        seq = tuple(spec)
        if seq and all(not isinstance(x, (list, tuple)) for x in seq):
            consume(seq, where)  # one bare pair / triple
        else:
            for item in seq:
                consume(item, where)

    consume_maybe_single(hard_pairs, "hard_pairs")
    consume_maybe_single(hard_pair, "hard_pair")
    return tuple(specs)


def parse_hard_pairs(spec, candidates=None):
    """Parse a ``--hard-pairs`` CLI spec ``"a:b:w1,c:d:w2,..."``.

    Weights default to 1.0 when omitted (``"a:b,c:d"``). Validates distinct
    authors, presence in ``candidates`` (when given) and ``weight > 0``.
    """
    if spec is None or not str(spec).strip():
        return ()
    entries = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        fields = [f.strip() for f in chunk.split(":")]
        if len(fields) == 2:
            entries.append((fields[0], fields[1], 1.0))
        elif len(fields) == 3:
            try:
                weight = float(fields[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid --hard-pairs entry {chunk!r}: weight "
                    f"{fields[2]!r} is not a number; expected "
                    f"author_a:author_b[:weight].") from exc
            entries.append((fields[0], fields[1], weight))
        else:
            raise ValueError(
                f"Invalid --hard-pairs entry {chunk!r}: expected "
                f"author_a:author_b[:weight], e.g. "
                f"'gemini-3.7-flash:gemini-3.8-flash:2.0'.")
    return normalize_hard_pairs(tuple(entries), candidates=candidates)


@dataclass
class FamilyCLMConfig:
    backbone_name: str = "Qwen/Qwen3-8B-Base"
    candidates: tuple = ()
    candidate_families: tuple | None = None
    use_family_adapter: bool = False
    r_shared: int = 16
    r_author: int = 8
    r_family: int = 8
    lora_alpha_shared: float = 32.0
    lora_alpha_author: float = 16.0
    lora_alpha_family: float = 16.0
    n_prefix: int = 8
    lora_dropout: float = 0.05
    target_modules: tuple = TARGET_MODULES
    # §5.3 loss weights / attribution scoring
    lm_weight: float = 1.0
    attr_weight: float = 0.15
    swap_weight: float = 0.10
    hard_pair: tuple[str, str] | None = None  # legacy single pair (= first hard_pairs entry)
    hard_pairs: tuple = ()  # tuple of (author_a, author_b, weight); empty = none
    hard_pair_bin_weight: float = 0.05
    hard_pair_rank_weight: float = 0.05
    score_alpha: float = 0.5
    temperature: float = 1.0
    attr_num_negatives: int | None = None  # None = all same-family candidates
    # Data / optimization
    max_len: int = 512
    lr: float = 1e-4
    weight_decay: float = 0.0
    epochs: int = 2
    batch_size: int = 8        # passages per micro-batch
    grad_accum: int = 1
    grad_clip: float = 1.0
    seed: int = 0
    train_rows_per_chunk: int = 0   # 0 = one forward for the whole micro-batch
    infer_batch_size: int = 16      # passages per inference chunk
    infer_chunk_rows: int = 32      # expanded (passage, author) rows per forward
    gradient_checkpointing: bool = False

    def __post_init__(self):
        self.candidates = tuple(self.candidates)
        if self.candidate_families is not None:
            self.candidate_families = tuple(self.candidate_families)
        self.target_modules = tuple(self.target_modules)
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidates must be a nonempty list of unique authors.")
        if self.candidate_families is not None \
                and len(self.candidate_families) != len(self.candidates):
            raise ValueError("candidate_families must align with candidates.")
        # Single source of truth: hard_pairs (author_a, author_b, weight).
        # Legacy configs carrying only hard_pair load as one pair of weight
        # 1.0; hard_pair stays as the first pair for backward compatibility.
        self.hard_pairs = normalize_hard_pairs(
            self.hard_pairs, self.hard_pair, candidates=self.candidates)
        self.hard_pair = self.hard_pairs[0][:2] if self.hard_pairs else None
        if self.hard_pair_bin_weight < 0 or self.hard_pair_rank_weight < 0:
            raise ValueError("hard_pair weights must be >= 0.")
        if self.score_alpha not in (0.0, 0.5, 1.0):
            raise ValueError("score_alpha must be in {0, 0.5, 1}.")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")

    def resolved_hard_pairs(self):
        """All configured hard pairs as ``((author_a, author_b, weight), ...)``."""
        return normalize_hard_pairs(
            self.hard_pairs, self.hard_pair, candidates=self.candidates)

    def to_dict(self):
        data = asdict(self)
        for key in ("candidates", "candidate_families", "target_modules", "hard_pair"):
            if data[key] is not None:
                data[key] = list(data[key])
        if data.get("hard_pairs") is not None:
            data["hard_pairs"] = [list(pair) for pair in data["hard_pairs"]]
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key in ("candidates", "candidate_families", "target_modules", "hard_pair"):
            if data.get(key) is not None:
                data[key] = tuple(data[key])
        if data.get("hard_pairs") is not None:
            # Entries are [author_a, author_b] or [author_a, author_b, weight].
            data["hard_pairs"] = tuple(
                (str(pair[0]), str(pair[1]),
                 float(pair[2]) if len(pair) > 2 else 1.0)
                for pair in data["hard_pairs"])
        return cls(**data)


# --------------------------------------------------------------------------
# Routed LoRA linear
# --------------------------------------------------------------------------

_LINEAR4BIT_CLS = None
_LINEAR4BIT_TRIED = False


def _linear4bit_cls():
    global _LINEAR4BIT_CLS, _LINEAR4BIT_TRIED
    if not _LINEAR4BIT_TRIED:
        _LINEAR4BIT_TRIED = True
        try:
            from bitsandbytes.nn import Linear4bit
            _LINEAR4BIT_CLS = Linear4bit
        except Exception:
            _LINEAR4BIT_CLS = None
    return _LINEAR4BIT_CLS


def _is_linear_module(mod):
    if isinstance(mod, nn.Linear):
        return True
    cls = _linear4bit_cls()
    return cls is not None and isinstance(mod, cls)


class RoutedLoRALinear(nn.Module):
    """Frozen linear + shared LoRA + author/family-routed LoRA up-projections.

    ``forward(x, author_idx)`` accepts ``author_idx`` shaped ``[B]`` for
    ``x [B, T, in]`` or ``[N]`` for ``x [N, in]``; when omitted it falls back
    to the sticky context set by ``FamilyCLM.set_routed_author`` (stock HF
    modules only receive ``x``). With no author at all only the shared branch
    applies. LoRA parameters are fp32 regardless of backbone dtype (weights
    are cast per-forward), mirroring the repo's LoRA classifier.
    """

    def __init__(self, base, config: FamilyCLMConfig,
                 author_to_family=None, num_families=0, compute_dtype=None):
        super().__init__()
        if not _is_linear_module(base):
            raise TypeError("RoutedLoRALinear wraps an nn.Linear or bnb Linear4bit.")
        self.base = base
        self.base.requires_grad_(False)
        self.in_features = int(getattr(base, "in_features", base.weight.shape[1]))
        self.out_features = int(getattr(base, "out_features", base.weight.shape[0]))
        self.compute_dtype = compute_dtype
        self.num_authors = len(config.candidates)
        self.scale_shared = config.lora_alpha_shared / config.r_shared
        self.scale_author = config.lora_alpha_author / config.r_author
        self.scale_family = config.lora_alpha_family / config.r_family
        try:
            device = next(base.parameters()).device
        except (StopIteration, AttributeError):
            device = base.weight.device

        def param(shape):
            return nn.Parameter(torch.empty(shape, device=device, dtype=torch.float32))

        self.lora_A_shared = param((config.r_shared, self.in_features))
        self.lora_B_shared = param((self.out_features, config.r_shared))
        self.lora_A_author = param((config.r_author, self.in_features))
        self.lora_B_author = param((self.num_authors, self.out_features, config.r_author))
        nn.init.kaiming_uniform_(self.lora_A_shared, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_author, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_shared)
        nn.init.zeros_(self.lora_B_author)
        if config.use_family_adapter:
            if author_to_family is None or num_families < 2:
                raise ValueError("Family adapter needs author_to_family for >=2 families.")
            self.lora_A_family = param((config.r_family, self.in_features))
            self.lora_B_family = param((num_families, self.out_features, config.r_family))
            nn.init.kaiming_uniform_(self.lora_A_family, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_family)
            self.register_buffer("author_to_family",
                                 torch.as_tensor(author_to_family, dtype=torch.long))
        else:
            self.lora_A_family = None
            self.lora_B_family = None
            self.register_buffer("author_to_family", torch.empty(0, dtype=torch.long))
        self.dropout = nn.Dropout(config.lora_dropout)
        self._routed_author = None  # sticky context, managed by FamilyCLM

    def _routed_delta(self, proj, b_stack, idx, x_shape):
        """Zero-sync batched routed LoRA up-projection (exact match to per-author linear)."""
        if idx.numel() == 1:
            return F.linear(proj, b_stack[idx[0]].to(proj.dtype))
        if len(x_shape) == 3 and idx.numel() == x_shape[0]:
            B, T = int(x_shape[0]), int(x_shape[1])
            b_sel = b_stack.index_select(0, idx).to(proj.dtype)  # [B, out, r]
            return torch.bmm(proj.view(B, T, -1), b_sel.transpose(1, 2)).reshape(B * T, -1)
        b_sel = b_stack.index_select(0, idx).to(proj.dtype)  # [N, out, r]
        return torch.einsum("nr,nor->no", proj, b_sel)

    def forward(self, x, author_idx=None):
        dtype = getattr(self, "compute_dtype", None)
        if x.is_cuda and dtype in (torch.float16, torch.bfloat16):
            with torch.amp.autocast("cuda", dtype=dtype):
                return self._forward(x, author_idx)
        return self._forward(x, author_idx)

    def _forward(self, x, author_idx=None):
        out = self.base(x)
        idx = author_idx if author_idx is not None else self._routed_author
        flat = x.reshape(-1, self.in_features)
        dropped = self.dropout(flat)
        delta = F.linear(F.linear(dropped, self.lora_A_shared.to(x.dtype)),
                         self.lora_B_shared.to(x.dtype)) * self.scale_shared
        if idx is not None:
            idx = idx.reshape(-1).to(x.device)
            if not (idx.numel() == 1
                    or (x.dim() == 3 and idx.numel() == x.shape[0])
                    or idx.numel() == flat.shape[0]):
                raise ValueError(
                    f"author_idx has {idx.numel()} entries for input shape {tuple(x.shape)}.")
            proj = F.linear(dropped, self.lora_A_author.to(x.dtype))
            delta = delta + self._routed_delta(
                proj, self.lora_B_author, idx, x.shape) * self.scale_author
            if self.lora_B_family is not None:
                fam_idx = self.author_to_family.to(x.device)[idx]
                proj_f = F.linear(dropped, self.lora_A_family.to(x.dtype))
                delta = delta + self._routed_delta(
                    proj_f, self.lora_B_family, fam_idx, x.shape) * self.scale_family
        # Projections need not be square (e.g. q_proj preserves hidden size
        # only when heads*head_dim == hidden; k/v/down_proj do not).
        return out + delta.view(*x.shape[:-1], self.out_features)


def inject_routed_lora(backbone, config: FamilyCLMConfig, compute_dtype=None):
    """Replace target ``nn.Linear``/bnb ``Linear4bit`` children in place."""
    author_to_family, num_families = None, 0
    if config.use_family_adapter:
        families = list(config.candidate_families or
                        [family_of_author(c) for c in config.candidates])
        uniq = sorted(set(families))
        if len(uniq) < 2:
            raise ValueError("Family adapter requires >=2 distinct candidate families.")
        index = {name: i for i, name in enumerate(uniq)}
        author_to_family = [index[f] for f in families]
        num_families = len(uniq)
    targets = set(config.target_modules)
    skip_multimodal = {"vision_tower", "audio_tower", "multi_modal_projector",
                       "visual", "vision_model", "embed_vision", "embed_audio",
                       "audio_projector"}
    routed = []

    def walk(module):
        for name, child in list(module.named_children()):
            if name in skip_multimodal:
                continue
            if _is_linear_module(child) and name in targets:
                wrapped = RoutedLoRALinear(child, config, author_to_family, num_families,
                                           compute_dtype=compute_dtype)
                setattr(module, name, wrapped)
                routed.append(wrapped)
            else:
                walk(child)

    walk(backbone)
    if not routed:
        raise ValueError(f"No target modules {sorted(targets)} found in backbone.")
    return routed


# --------------------------------------------------------------------------
# Gemma-4 CPU per-layer embedding bridge (transformers 5.1x & 5.2x+)
# --------------------------------------------------------------------------

class _CpuPleBridge(nn.Module):
    """Wraps a CPU-resident Gemma-4 ``embed_tokens_per_layer`` so native HF
    ``get_per_layer_inputs`` works bit-exactly across all ``transformers`` versions."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    @property
    def weight(self):
        return getattr(self.inner, "weight", None)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, input_ids: torch.Tensor, *args, **kwargs):
        tgt_dev = input_ids.device
        w = getattr(self.inner, "weight", None)
        src_dev = w.device if w is not None else torch.device("cpu")
        out = self.inner(input_ids.to(src_dev), *args, **kwargs)
        return out.to(device=tgt_dev, non_blocking=True)


def _keep_ple_on_cpu_install(text_lm, ple_mod):
    if isinstance(ple_mod, _CpuPleBridge):
        ple_mod.inner.to("cpu")
        text_lm.embed_tokens_per_layer = ple_mod
    else:
        text_lm.embed_tokens_per_layer = _CpuPleBridge(ple_mod.to("cpu"))


def _text_language_model(backbone):
    lm = (getattr(getattr(backbone, "model", None), "language_model", None)
          or getattr(backbone, "language_model", None))
    if lm is not None:
        return lm
    for cand in (getattr(backbone, "model", None), backbone):
        if cand is not None and (
            hasattr(cand, "embed_tokens_per_layer")
            or hasattr(cand, "get_per_layer_inputs")
        ):
            return cand
    return None


def _call_get_per_layer_inputs(text_lm, ple_ids: torch.Tensor, inputs_embeds: torch.Tensor):
    """Invoke ``text_lm.get_per_layer_inputs`` across 1-arg (<=5.1x) and 2-arg (>=5.2x) HF APIs."""
    ple_mod = getattr(text_lm, "embed_tokens_per_layer", None)
    ple_w = getattr(ple_mod, "weight", None)
    if ple_mod is not None and not isinstance(ple_mod, _CpuPleBridge) \
            and ple_w is not None and ple_w.device.type == "cpu":
        _keep_ple_on_cpu_install(text_lm, ple_mod)
    fn = text_lm.get_per_layer_inputs
    params = list(inspect.signature(fn).parameters.values())
    pos_params = [
        p for p in params
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if len(pos_params) >= 2 or has_varargs:
        ple = fn(ple_ids, inputs_embeds)
    else:
        ple = fn(ple_ids)
    if ple is not None and (
        ple.device != inputs_embeds.device or ple.dtype != inputs_embeds.dtype
    ):
        ple = ple.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype,
                     non_blocking=True)
    return ple


# --------------------------------------------------------------------------
# Family CLM model
# --------------------------------------------------------------------------

class FamilyCLM(nn.Module):
    """Frozen causal LM + routed LoRA + per-author continuous prefixes.

    ``backbone`` is any HF causal LM exposing ``get_input_embeddings()`` and
    returning an object with ``.logits`` (or a tuple starting with logits)
    for ``inputs_embeds``/``attention_mask`` calls.
    """

    def __init__(self, backbone, config: FamilyCLMConfig, compute_dtype=None):
        super().__init__()
        self.config = config
        self.candidates = list(config.candidates)
        self.backbone = backbone
        self.compute_dtype = compute_dtype
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        embed_module = backbone.get_input_embeddings()
        embed_weight = getattr(embed_module, "weight", None)
        embed_device = (embed_weight.device if embed_weight is not None
                        else torch.device("cpu"))
        cfg_obj = getattr(backbone, "config", None)
        text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
        hidden = getattr(text_cfg, "hidden_size", None)
        if hidden is None:
            hidden = getattr(cfg_obj, "hidden_size", None)
        if hidden is None:
            hidden = embed_module.embedding_dim
        self.hidden_size = int(hidden)
        self.routed_modules = inject_routed_lora(backbone, config,
                                                 compute_dtype=compute_dtype)
        # Trainable soft prefixes stay fp32 (cast per-forward in forward_logits).
        self.prefix_embeds = nn.Parameter(
            torch.randn(len(self.candidates), config.n_prefix, self.hidden_size,
                        device=embed_device, dtype=torch.float32) * 0.02)

    # -- routed-author sticky context --------------------------------------
    def set_routed_author(self, author_idx):
        idx = author_idx.detach()
        for module in self.routed_modules:
            module._routed_author = idx

    def clear_routed_author(self):
        for module in self.routed_modules:
            module._routed_author = None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # -- forwards -----------------------------------------------------------
    def forward_logits(self, input_ids, attention_mask, author_idx):
        """Logits aligned to ``input_ids``: position ``t`` predicts token ``t``.

        The author's prefix (excluded from targets) shifts predictions by
        ``n_prefix``; returned logits therefore start at the last prefix
        position. ``input_ids``/``attention_mask``: padded ``[B, T]`` with
        right padding; ``author_idx``: ``[B]`` candidate indices.
        """
        embed = self.backbone.get_input_embeddings()
        embeds = embed(input_ids)
        prefix = self.prefix_embeds.to(device=embeds.device, dtype=embeds.dtype)[author_idx]
        full = torch.cat([prefix, embeds], dim=1)
        ones = torch.ones((input_ids.shape[0], prefix.shape[1]),
                          device=input_ids.device, dtype=attention_mask.dtype)
        full_mask = torch.cat([ones, attention_mask], dim=1)
        self.set_routed_author(author_idx)
        fwd_kwargs = {"inputs_embeds": full, "attention_mask": full_mask,
                      "use_cache": False}
        text_lm = _text_language_model(self.backbone)
        if text_lm is not None and hasattr(text_lm, "get_per_layer_inputs") \
                and getattr(getattr(text_lm, "config", None), "hidden_size_per_layer_input", 0):
            ple_ids = torch.cat(
                [torch.zeros((input_ids.shape[0], prefix.shape[1]),
                             device=input_ids.device, dtype=input_ids.dtype),
                 input_ids], dim=1)
            ple = _call_get_per_layer_inputs(text_lm, ple_ids, full)
            if ple is not None:
                ple = ple.clone()
                ple[:, :prefix.shape[1]] = 0
                fwd_kwargs["per_layer_inputs"] = ple
        out = self.backbone(**fwd_kwargs)
        logits = out.logits if hasattr(out, "logits") else out[0]
        start = prefix.shape[1] - 1
        return logits[:, start:start + input_ids.shape[1], :]

    def _score_chunk(self, ids_e, mask_e, len_e, auth_e, per_token):
        logits = self.forward_logits(ids_e, mask_e, auth_e)
        rows, total, vocab = logits.shape
        valid = torch.arange(total, device=logits.device)[None, :] < len_e[:, None]
        v_logits = logits[valid]
        v_targets = ids_e[valid]
        n_valid = int(v_targets.shape[0])
        chunk_tok = max(128, min(2048, (1 << 27) // max(1, vocab)))
        if not per_token:
            lp_parts = []
            for s in range(0, n_valid, chunk_tok):
                c_log = v_logits[s:s + chunk_tok].float()
                lp_parts.append(-F.cross_entropy(c_log, v_targets[s:s + chunk_tok], reduction="none"))
            lp_valid = torch.cat(lp_parts) if len(lp_parts) > 1 else lp_parts[0]
            row_ids = torch.arange(rows, device=logits.device)[:, None].expand(rows, total)[valid]
            ell_sum = torch.zeros(rows, device=logits.device, dtype=torch.float32).index_add(
                0, row_ids, lp_valid)
            return ell_sum / len_e.float(), None
        lp_parts, ent_parts, top1_parts = [], [], []
        for s in range(0, n_valid, chunk_tok):
            c_logp = F.log_softmax(v_logits[s:s + chunk_tok].float(), dim=-1)
            lp_parts.append(c_logp.gather(-1, v_targets[s:s + chunk_tok].unsqueeze(-1)).squeeze(-1))
            ent_parts.append(-(c_logp.exp() * c_logp).sum(dim=-1))
            top1_parts.append(c_logp.amax(dim=-1).exp())
        lp_all_t = torch.cat(lp_parts) if len(lp_parts) > 1 else lp_parts[0]
        ent_all_t = torch.cat(ent_parts) if len(ent_parts) > 1 else ent_parts[0]
        top1_all_t = torch.cat(top1_parts) if len(top1_parts) > 1 else top1_parts[0]
        row_ids = torch.arange(rows, device=logits.device)[:, None].expand(rows, total)[valid]
        ell_sum = torch.zeros(rows, device=logits.device, dtype=torch.float32).index_add(
            0, row_ids, lp_all_t)
        ell = ell_sum / len_e.float()
        lp_np = lp_all_t.detach().cpu().numpy()
        ent_np = ent_all_t.detach().cpu().numpy()
        top1_np = top1_all_t.detach().cpu().numpy()
        lens_list = len_e.detach().cpu().tolist()
        lp_all, ent_all, top1_all = [], [], []
        off = 0
        for L in lens_list:
            L = int(L)
            lp_all.append(lp_np[off:off + L])
            ent_all.append(ent_np[off:off + L])
            top1_all.append(top1_np[off:off + L])
            off += L
        return ell, (lp_all, ent_all, top1_all)

    def score_pairs(self, input_ids, attention_mask, lengths, pair_row, pair_author,
                    per_token=False):
        dtype = getattr(self, "compute_dtype", None)
        if input_ids.is_cuda and dtype in (torch.float16, torch.bfloat16):
            with torch.amp.autocast("cuda", dtype=dtype):
                return self._score_pairs_impl(input_ids, attention_mask, lengths,
                                              pair_row, pair_author, per_token)
        return self._score_pairs_impl(input_ids, attention_mask, lengths,
                                      pair_row, pair_author, per_token)

    def _score_pairs_impl(self, input_ids, attention_mask, lengths, pair_row, pair_author,
                          per_token=False):
        """Mean log-likelihood for each ``(row, author)`` pair.

        ``pair_row``/``pair_author`` are ``[E]`` index tensors into the batch.
        Returns ``(ell [E], traj)`` where ``traj`` is ``None`` unless
        ``per_token`` — then three lists (lp, entropy, top1-probability) of
        per-pair fp32 arrays, each of length ``lengths[row]`` (EOS included).
        Inference (per-token) scoring chunks expanded rows; training runs one
        forward per call so callers control chunking for gradient memory.
        """
        ids_e = input_ids.index_select(0, pair_row)
        mask_e = attention_mask.index_select(0, pair_row)
        len_e = lengths.index_select(0, pair_row)
        auth_e = pair_author
        if not per_token:
            return self._score_chunk(ids_e, mask_e, len_e, auth_e, False)
        chunk = max(1, int(self.config.infer_chunk_rows))
        if ids_e.is_cuda:
            try:
                cfg_obj = getattr(self.backbone, "config", None)
                text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
                vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 152000)
                total_gib = torch.cuda.get_device_properties(ids_e.device).total_memory / (1024 ** 3)
                # Bound [chunk, T, vocab] fp16 logits safely on 15 GiB T4s (incl. 262k Gemma-4).
                if total_gib < 22.0:
                    tok_cap = 2048 if vocab_sz <= 180000 else 1024
                else:
                    tok_cap = 8192 if vocab_sz <= 180000 else 2048
                chunk = max(1, min(chunk, tok_cap // max(1, int(ids_e.shape[1]))))
            except Exception:
                pass
        ell_parts, lp_all, ent_all, top1_all = [], [], [], []
        with torch.no_grad():
            for s in range(0, ids_e.shape[0], chunk):
                e = min(ids_e.shape[0], s + chunk)
                ell, traj = self._score_chunk(ids_e[s:e], mask_e[s:e], len_e[s:e],
                                              auth_e[s:e], True)
                ell_parts.append(ell.detach())
                lp_all.extend(traj[0]); ent_all.extend(traj[1]); top1_all.extend(traj[2])
        return torch.cat(ell_parts), (lp_all, ent_all, top1_all)


# --------------------------------------------------------------------------
# §5.3 losses (pure tensor helpers; candidates[0] is always the true author)
# --------------------------------------------------------------------------

def scores_to_attr_logits(ell_cand, lengths, alpha=0.5, temperature=1.0):
    """``S_c / T`` with ``S_c = L^alpha * ell_c`` for ``ell_cand [B, M]``."""
    scale = lengths.to(ell_cand.dtype).pow(float(alpha)) / float(temperature)
    return ell_cand * scale.unsqueeze(1)


def lm_loss(ell_true):
    return -ell_true.mean()


def attr_loss(ell_cand, lengths, alpha=0.5, temperature=1.0):
    logits = scores_to_attr_logits(ell_cand, lengths, alpha, temperature)
    target = torch.zeros(ell_cand.shape[0], dtype=torch.long, device=ell_cand.device)
    return F.cross_entropy(logits.float(), target)


def swap_loss(ell_a_xa, ell_b_xb, ell_a_xb, ell_b_xa, temperature=1.0):
    d_ab = ell_a_xa + ell_b_xb - ell_a_xb - ell_b_xa
    return F.softplus(-d_ab / float(temperature)).mean()


def length_scaled_margin(ell_a, ell_b, lengths, alpha=0.5, temperature=1.0):
    """``g(x) = (L_x ** alpha / T) * (ll_a(x) - ll_b(x))``."""
    scale = lengths.to(ell_a.dtype).pow(float(alpha)) / float(temperature)
    return scale * (ell_a - ell_b)


def hard_pair_bin_loss(g, is_a):
    """Balanced binary loss over hard-pair rows; ``is_a`` marks ``y == a``."""
    g = torch.as_tensor(g)
    is_a = torch.as_tensor(is_a, dtype=torch.bool, device=g.device)
    terms = []
    if bool(is_a.any()):
        terms.append(F.softplus(-g[is_a]).mean())
    if bool((~is_a).any()):
        terms.append(F.softplus(g[~is_a]).mean())
    if not terms:
        return g.new_zeros(())
    return torch.stack(terms).mean() if len(terms) == 2 else terms[0]


def hard_pair_rank_loss(g, a_positions, b_positions):
    """Mean ``softplus(-(g_i - g_j))`` over same-prompt ``(a, b)`` pairs."""
    if len(a_positions) == 0:
        return g.new_zeros(())
    diff = g[torch.as_tensor(a_positions, device=g.device)] \
        - g[torch.as_tensor(b_positions, device=g.device)]
    return F.softplus(-diff).mean()


# --------------------------------------------------------------------------
# Data: passages, tokenization (raw text preserved; EOS appended), batches
# --------------------------------------------------------------------------

def load_frame(path, candidates=None):
    """Load a passages CSV/parquet; optionally keep only ``candidates`` rows.

    With ``candidates=None`` every row is kept (used for ``--eval-csv``).
    Missing/blank ``id`` values are auto-generated; ``prompt_id`` falls back
    to ``id`` and ``model``/``prompt_id`` are stripped clean strings.
    """
    import pandas as pd
    if str(path).lower().endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, dtype={"id": str, "prompt_id": str, "model": str})
    if "text" not in frame.columns:
        raise ValueError("Passage table needs at least a text column.")
    if "id" not in frame.columns:
        frame["id"] = [f"row_{i}" for i in range(len(frame))]
    frame["id"] = frame["id"].fillna("").astype(str).str.strip()
    blank_id = frame["id"].eq("")
    if blank_id.any():
        frame.loc[blank_id, "id"] = [
            f"row_{int(i)}" for i in np.flatnonzero(blank_id.to_numpy())]
    frame["text"] = frame["text"].fillna("").astype(str)
    if "prompt_id" not in frame.columns:
        frame["prompt_id"] = frame["id"]
    frame["prompt_id"] = (frame["prompt_id"].fillna(frame["id"])
                          .astype(str).str.strip())
    blank_prompt = frame["prompt_id"].eq("")
    if blank_prompt.any():
        frame.loc[blank_prompt, "prompt_id"] = frame.loc[blank_prompt, "id"]
    if "model" not in frame.columns:
        frame["model"] = ""
    frame["model"] = frame["model"].fillna("").astype(str).str.strip()
    if candidates is not None:
        frame = frame[frame["model"].isin(list(candidates))].reset_index(drop=True)
    return frame.reset_index(drop=True)


def _subsample_balanced(frame, candidates, max_rows, seed=0):
    """Stratified-balanced subsample to at most ``max_rows`` rows.

    Quotas are equal per candidate author (remainder to earliest authors).
    Whole multi-author same-``prompt_id`` panels are taken first when they
    fit the quotas, then per-author rows fill the remainder; any leftover
    (author exhausted) is redistributed round-robin. Original row order
    is preserved in the returned frame.
    """
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    candidates = list(candidates)
    rng = np.random.default_rng(seed)
    quotas = {c: max_rows // len(candidates) for c in candidates}
    for c in candidates[:max_rows % len(candidates)]:
        quotas[c] += 1
    models = frame["model"].astype(str).tolist()
    by_prompt = {}
    for i, prompt in enumerate(frame["prompt_id"].astype(str).tolist()):
        by_prompt.setdefault(prompt, []).append(i)
    panels = [rows for rows in by_prompt.values()
              if len({models[i] for i in rows}) >= 2]
    selected, selected_set = [], set()
    counts = {c: 0 for c in candidates}

    def take(i):
        selected.append(i)
        selected_set.add(i)
        counts[models[i]] = counts.get(models[i], 0) + 1

    if panels:
        for oi in rng.permutation(len(panels)):
            rows = panels[int(oi)]
            need = {}
            for i in rows:
                need[models[i]] = need.get(models[i], 0) + 1
            if all(counts.get(c, 0) + n <= quotas.get(c, 0) for c, n in need.items()):
                for i in rows:
                    take(i)

    def shuffled(pool):
        return [pool[int(j)] for j in rng.permutation(len(pool))] if pool else []

    queues = {}
    for c in candidates:
        queues[c] = shuffled([i for i, m in enumerate(models)
                               if m == c and i not in selected_set])
        for i in queues[c][:max(0, quotas[c] - counts.get(c, 0))]:
            take(i)
        queues[c] = [i for i in queues[c] if i not in selected_set]
    while len(selected) < max_rows:  # redistribute quotas of exhausted authors
        progressed = False
        for c in candidates:
            if queues[c] and len(selected) < max_rows:
                take(queues[c].pop(0))
                progressed = True
        if not progressed:
            break
    out = frame.iloc[sorted(selected_set)].reset_index(drop=True)
    print(f"[clm] --max-rows={max_rows}: subsampled {len(frame)} -> {len(out)} rows "
          f"counts={out['model'].value_counts().to_dict()}", flush=True)
    return out


def tokenize_frame(tokenizer, texts, max_len, eos_id):
    """Encode raw texts (no added specials), append EOS, truncate keeping EOS."""
    out = []
    for start in range(0, len(texts), 1024):
        chunk = list(texts[start:start + 1024])
        encoded = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        for ids in encoded:
            ids = list(ids)
            if len(ids) >= max_len:
                ids = ids[:max_len - 1]
            out.append(ids + [eos_id])
    return out


def collate_rows(token_lists, idx, pad_id, device):
    idx = list(idx)
    width = max(len(token_lists[i]) for i in idx)
    ids = np.full((len(idx), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(idx), width), dtype=np.int64)
    lengths = np.empty(len(idx), dtype=np.int64)
    for j, i in enumerate(idx):
        row = token_lists[i]
        ids[j, :len(row)] = row
        mask[j, :len(row)] = 1
        lengths[j] = len(row)
    return (torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device),
            torch.from_numpy(lengths).to(device))


def _normalize_index_hard_pairs(hard_pair=None, hard_pairs=None):
    """Normalize hard-pair specs in author-index units to ``((a, b, w), ...)``.

    Accepts the legacy single ``hard_pair=(a, b)`` and/or multi-pair
    ``hard_pairs`` entries ``(a, b)`` / ``(a, b, w)`` (explicit weights win
    on duplicate unordered pairs). Raises ``ValueError`` on non-distinct
    authors or non-positive weights.
    """
    specs, seen = [], set()

    def add(a, b, weight):
        if a == b:
            raise ValueError(f"hard pair authors must be distinct, got ({a!r}, {b!r}).")
        try:
            w = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"hard pair ({a!r}, {b!r}) weight {weight!r} is not a number.") from exc
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"hard pair ({a!r}, {b!r}) weight must be > 0, got {w}.")
        key = frozenset((a, b))
        if key not in seen:
            seen.add(key)
            specs.append((a, b, w))

    def consume(item, where):
        if isinstance(item, str):
            raise ValueError(f"{where} entry {item!r} is a string, not an author pair.")
        parts = tuple(item)
        if len(parts) == 2:
            add(parts[0], parts[1], 1.0)
        elif len(parts) == 3:
            add(parts[0], parts[1], parts[2])
        else:
            raise ValueError(f"{where} entry {item!r} must be (a, b) or (a, b, weight).")

    def consume_maybe_single(spec, where):
        if spec is None:
            return
        seq = tuple(spec)
        if seq and all(not isinstance(x, (list, tuple)) for x in seq):
            consume(seq, where)
        else:
            for item in seq:
                consume(item, where)

    consume_maybe_single(hard_pairs, "hard_pairs")
    consume_maybe_single(hard_pair, "hard_pair")
    return tuple(specs)


def make_batches(indices, prompt_keys, author_idx, batch_size, rng,
                 hard_pair=None, hard_pairs=None):
    """Prompt-grouped batches: prompts shuffled, <=2 passages (preferring two
    distinct authors) per prompt visit until ``batch_size``; every row of
    ``indices`` appears exactly once per epoch so same-prompt swap pairs
    co-occur in batches without dropping rows.

    ``hard_pair`` (legacy single pair) and/or ``hard_pairs`` (all configured
    pairs, author indices with weights) seed real same-``prompt_id`` pairs
    (one row of each author) into the same micro-batch first, greedily by
    descending pair weight ``w_ab`` (rng-shuffled tie-break; a row is seeded
    at most once). Pairs are never fabricated; surplus/unpaired rows stay in
    the normal prompt-grouped batches below. ``batches`` are globally
    shuffled at the end regardless.
    """
    specs = _normalize_index_hard_pairs(hard_pair, hard_pairs)
    by_prompt = {}
    for i in indices:
        by_prompt.setdefault(str(prompt_keys[i]), []).append(i)
    order = list(by_prompt.keys())
    rng.shuffle(order)
    for key in order:
        rows = by_prompt[key]
        rng.shuffle(rows)
    batches, current = [], []
    if specs and batch_size >= 2:
        pairings = []
        for key in order:
            rows = by_prompt[key]
            for ha, hb, w_ab in specs:
                a_rows = [r for r in rows if author_idx[r] == ha]
                b_rows = [r for r in rows if author_idx[r] == hb]
                pairings.extend((w_ab, ra, rb) for ra in a_rows for rb in b_rows)
        if pairings:
            try:
                perm = rng.permutation(len(pairings))
                pairings = [pairings[int(j)] for j in perm]
            except Exception:
                rng.shuffle(pairings)
            pairings.sort(key=lambda item: -item[0])  # stable: heavier pairs first
            consumed = set()
            for _w_ab, row_a, row_b in pairings:
                if row_a in consumed or row_b in consumed:
                    continue
                consumed.update((row_a, row_b))
                if len(current) == batch_size - 1:  # keep the pair unsplit
                    batches.append(current)
                    current = []
                current.extend([row_a, row_b])
                if len(current) >= batch_size:
                    batches.append(current)
                    current = []
            for key in order:
                by_prompt[key] = [r for r in by_prompt[key] if r not in consumed]
    remaining = set(order)
    while remaining:
        for key in list(order):
            if key not in remaining:
                continue
            queue = by_prompt[key]
            if not queue:
                remaining.discard(key)
                continue
            picks = [queue.pop(0)]
            alt = next((j for j, r in enumerate(queue)
                        if author_idx[r] != author_idx[picks[0]]), None)
            if alt is not None:
                picks.append(queue.pop(alt))
            elif queue:
                picks.append(queue.pop(0))
            current.extend(picks)
            if len(current) >= batch_size:
                batches.append(current)
                current = []
            if not by_prompt[key]:
                remaining.discard(key)
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


# --------------------------------------------------------------------------
# Training step: LM + attribution (+ swap) with in-place backward
# --------------------------------------------------------------------------

def _candidates_for_rows(true_idx, num_authors, num_negatives, rng,
                         hard_pair=None, hard_pairs=None):
    """Candidate rows with the true author first. For every configured hard
    pair ``(a, b)`` (legacy ``hard_pair`` or multi-pair ``hard_pairs``, author
    indices), each ``a``/``b`` row also scores its paired partner(s) — all of
    them when an author sits in several pairs — even under negative
    subsampling. Rows stay rectangular: the per-row negative count is
    ``max(num_negatives, max forced partners in the batch)`` capped at
    ``num_authors - 1`` (all others when ``num_negatives is None``)."""
    specs = _normalize_index_hard_pairs(hard_pair, hard_pairs)
    for a, b, _w in specs:
        for idx in (a, b):
            if not (0 <= int(idx) < int(num_authors)):
                raise ValueError(
                    f"hard pair author index {idx!r} outside [0, {num_authors}).")
    partners = {}
    for a, b, _w in specs:
        for src, dst in ((int(a), int(b)), (int(b), int(a))):
            bucket = partners.setdefault(src, [])
            if dst not in bucket:
                bucket.append(dst)
    true_idx = [int(y) for y in true_idx]
    max_forced = max((len(partners.get(y, ())) for y in true_idx), default=0)
    if num_negatives is None:
        k_all = max(0, int(num_authors) - 1)
    else:
        k_all = min(max(0, int(num_authors) - 1),
                    max(max(0, int(num_negatives)), max_forced))
    rows = []
    for y in true_idx:
        forced = [c for c in partners.get(y, ()) if c != y]
        if num_negatives is None:
            negatives = [c for c in range(num_authors) if c != y]
        else:
            pool = [c for c in range(num_authors) if c != y and c not in forced]
            need = max(0, k_all - len(forced))
            picked = rng.choice(len(pool), size=need, replace=False) if need else []
            negatives = forced + [pool[int(j)] for j in picked]
        rows.append([int(y)] + [int(c) for c in negatives])
    return np.array(rows, dtype=np.int64)


def training_step(model, token_lists, batch_idx, labels_idx, prompt_keys,
                  config: FamilyCLMConfig, rng, pad_id, device, backward_scale=1.0):
    """One micro-batch: forwards + ``backward()`` (scaled for grad accumulation).

    ``labels_idx``/``prompt_keys`` are full-dataset arrays aligned with
    ``token_lists``. Returns detached metric floats. Swap pairs are
    same-prompt, different-author passage pairs inside the batch. When any
    hard pairs are configured (``config.resolved_hard_pairs()``, incl. the
    legacy single ``config.hard_pair``) the swap term is replaced by the
    ``w_ab``-weighted average over active pairs of the balanced binary +
    same-prompt ranking loss on ``g_ab`` (both hard authors scored for every
    hard row; no extra trainable parameters).
    """
    batch_idx = list(batch_idx)
    input_ids, mask, lengths = collate_rows(token_lists, batch_idx, pad_id, device)
    true_idx = np.asarray(labels_idx)[batch_idx]
    names = list(getattr(model, "candidates", None) or config.candidates)
    getter = getattr(config, "resolved_hard_pairs", None)
    if callable(getter):
        named_pairs = getter()
    else:
        named_pairs = normalize_hard_pairs(
            getattr(config, "hard_pairs", None), getattr(config, "hard_pair", None),
            candidates=names)
    hp_specs = [(names.index(a), names.index(b), float(w))
                for a, b, w in named_pairs]
    cand = _candidates_for_rows(true_idx, len(model.candidates),
                                config.attr_num_negatives, rng, hard_pairs=hp_specs)
    n_rows, n_cand = cand.shape
    chunk_rows = config.train_rows_per_chunk or n_rows
    lm_total = attr_total = 0.0
    by_prompt_hp = {}
    for pos, row in enumerate(batch_idx):
        by_prompt_hp.setdefault(str(prompt_keys[row]), []).append(pos)
    hp_states = []
    for idx_a, idx_b, weight in hp_specs:
        pairs = []
        for positions in by_prompt_hp.values():
            a_pos = [p for p in positions if int(true_idx[p]) == idx_a]
            b_pos = [p for p in positions if int(true_idx[p]) == idx_b]
            pairs.extend((i, j) for i in a_pos for j in b_pos)
        hp_states.append({
            "a": idx_a, "b": idx_b, "w": float(weight), "pairs": pairs,
            "na": int(np.sum(true_idx == idx_a)),
            "nb": int(np.sum(true_idx == idx_b)),
            "bin_sum_a": 0.0, "bin_sum_b": 0.0,
            "rank_sum": 0.0, "rank_count": 0})
    hp_weight_total = sum(st["w"] for st in hp_states if st["na"] or st["nb"])
    # Pack rows by prompt into micro-chunks so same-prompt hard pairs are never
    # split across chunks when chunk_rows < n_rows (fixes Codex chunk-split bug).
    if chunk_rows < n_rows and hp_states:
        hp_nodes = {p for st in hp_states for pair in st["pairs"] for p in pair}
        row_chunks: list[list[int]] = []
        cur_chunk: list[int] = []
        for positions in by_prompt_hp.values():
            pos_list = list(positions)
            hp_in_p = [p for p in pos_list if p in hp_nodes]
            non_hp_p = [p for p in pos_list if p not in hp_nodes]
            groups_to_pack: list[list[int]] = []
            if hp_in_p:
                # Keep all hard-pair members of the same prompt atomic in one chunk
                # so rank_count == len(st["pairs"]) holds identically.
                groups_to_pack.append(hp_in_p)
            for s in range(0, len(non_hp_p), chunk_rows):
                groups_to_pack.append(non_hp_p[s:s + chunk_rows])
            for grp in groups_to_pack:
                if cur_chunk and len(cur_chunk) + len(grp) > chunk_rows:
                    row_chunks.append(cur_chunk); cur_chunk = []
                if len(grp) >= chunk_rows:
                    row_chunks.append(grp)
                else:
                    cur_chunk.extend(grp)
        if cur_chunk:
            row_chunks.append(cur_chunk)
    else:
        row_chunks = [list(range(start, min(n_rows, start + chunk_rows)))
                      for start in range(0, n_rows, chunk_rows)]
    for rows_local in row_chunks:
        local_pos = {p: k for k, p in enumerate(rows_local)}
        sub_cand = torch.from_numpy(cand[rows_local]).to(device)
        pair_row = torch.tensor(rows_local, dtype=torch.long, device=device) \
            .repeat_interleave(n_cand)
        pair_author = sub_cand.reshape(-1)
        ell_flat, _ = model.score_pairs(input_ids, mask, lengths, pair_row, pair_author)
        ell_cand = ell_flat.view(len(rows_local), n_cand)
        lens = lengths[rows_local]
        logits = scores_to_attr_logits(ell_cand, lens, config.score_alpha,
                                       config.temperature)
        target = torch.zeros(len(rows_local), dtype=torch.long, device=device)
        lm_rows = -ell_cand[:, 0]
        attr_rows = F.cross_entropy(logits.float(), target, reduction="none")
        partial = (config.lm_weight * lm_rows.sum()
                   + config.attr_weight * attr_rows.sum()) * (backward_scale / n_rows)
        if hp_states:
            weighted_terms = []
            for st in hp_states:
                if not (st["na"] or st["nb"]):
                    continue  # inactive pair in this batch: no weight, no loss
                hard_pos = [p for p in rows_local
                            if int(true_idx[p]) in (st["a"], st["b"])]
                if not hard_pos:
                    continue
                ell_a = torch.stack([
                    ell_cand[local_pos[p], int(np.flatnonzero(cand[p] == st["a"])[0])]
                    for p in hard_pos])
                ell_b = torch.stack([
                    ell_cand[local_pos[p], int(np.flatnonzero(cand[p] == st["b"])[0])]
                    for p in hard_pos])
                g = length_scaled_margin(ell_a, ell_b, lengths[hard_pos],
                                         config.score_alpha, config.temperature)
                is_a = torch.as_tensor(
                    [int(true_idx[p]) == st["a"] for p in hard_pos],
                    dtype=torch.bool, device=device)
                bin_a = F.softplus(-g[is_a])
                bin_b = F.softplus(g[~is_a])
                st["bin_sum_a"] += float(bin_a.detach().sum())
                st["bin_sum_b"] += float(bin_b.detach().sum())
                bin_contrib = g.new_zeros(())
                if st["na"] and st["nb"]:
                    bin_contrib = 0.5 * (bin_a.sum() / st["na"] + bin_b.sum() / st["nb"])
                elif st["na"]:
                    bin_contrib = bin_a.sum() / st["na"]
                elif st["nb"]:
                    bin_contrib = bin_b.sum() / st["nb"]
                pos_to_g = {p: k for k, p in enumerate(hard_pos)}
                chunk_pairs = [(pos_to_g[i], pos_to_g[j]) for i, j in st["pairs"]
                               if i in pos_to_g and j in pos_to_g]
                rank_contrib = g.new_zeros(())
                if chunk_pairs:
                    rank_terms = F.softplus(-(
                        g[[c[0] for c in chunk_pairs]] - g[[c[1] for c in chunk_pairs]]))
                    st["rank_sum"] += float(rank_terms.detach().sum())
                    st["rank_count"] += len(chunk_pairs)
                    rank_contrib = rank_terms.sum() / len(st["pairs"])
                weighted_terms.append(st["w"] * (
                    config.hard_pair_bin_weight * bin_contrib
                    + config.hard_pair_rank_weight * rank_contrib))
            if weighted_terms and hp_weight_total > 0:
                partial = partial + backward_scale * (
                    torch.stack(weighted_terms).sum() / hp_weight_total)
        partial.backward()
        lm_total += float(lm_rows.detach().sum())
        attr_total += float(attr_rows.detach().sum())
    swap_value, n_pairs = None, 0
    if not hp_states and config.swap_weight > 0:
        by_prompt = {}
        for pos, row in enumerate(batch_idx):
            by_prompt.setdefault(str(prompt_keys[row]), []).append(pos)
        combos, lookup = [], {}
        pair_quads = []
        for positions in by_prompt.values():
            for a in range(len(positions)):
                for b in range(a + 1, len(positions)):
                    i, j = positions[a], positions[b]
                    ai, aj = int(true_idx[i]), int(true_idx[j])
                    if ai == aj:
                        continue
                    pair_quads.append((i, j, ai, aj))
                    for key in ((i, ai), (j, aj), (j, ai), (i, aj)):
                        if key not in lookup:
                            lookup[key] = len(combos)
                            combos.append(key)
        n_pairs = len(pair_quads)
        if pair_quads:
            pair_row = torch.tensor([c[0] for c in combos], dtype=torch.long, device=device)
            pair_author = torch.tensor([c[1] for c in combos], dtype=torch.long, device=device)
            ell_cross, _ = model.score_pairs(input_ids, mask, lengths,
                                             pair_row, pair_author)
            pick = lambda key: ell_cross[lookup[key]]
            d_terms = [
                (pick((i, ai)), pick((j, aj)), pick((j, ai)), pick((i, aj)))
                for i, j, ai, aj in pair_quads]
            loss_swap = swap_loss(*[torch.stack([t[k] for t in d_terms])
                                    for k in range(4)], config.temperature)
            (backward_scale * config.swap_weight * loss_swap).backward()
            swap_value = float(loss_swap.detach())
    result = {"lm_loss": lm_total / max(n_rows, 1), "attr_loss": attr_total / max(n_rows, 1),
              "swap_loss": swap_value, "n_swap_pairs": n_pairs,
              "batch_size": n_rows, "backward_scale": backward_scale}
    if hp_states:
        hp_details = []
        for st in hp_states:
            if st["na"] and st["nb"]:
                pair_bin = 0.5 * (st["bin_sum_a"] / st["na"] + st["bin_sum_b"] / st["nb"])
            elif st["na"]:
                pair_bin = st["bin_sum_a"] / st["na"]
            elif st["nb"]:
                pair_bin = st["bin_sum_b"] / st["nb"]
            else:
                pair_bin = 0.0
            pair_rank = st["rank_sum"] / st["rank_count"] if st["rank_count"] else 0.0
            hp_details.append({
                "pair": [names[st["a"]], names[st["b"]]],
                "weight": float(st["w"]), "bin": float(pair_bin),
                "rank": float(pair_rank), "n_a": int(st["na"]),
                "n_b": int(st["nb"]), "n_pairs": int(len(st["pairs"]))})
        active_hp = [d for d in hp_details if d["n_a"] or d["n_b"]]
        active_w = sum(d["weight"] for d in active_hp)
        hp_bin = (sum(d["weight"] * d["bin"] for d in active_hp) / active_w
                  if active_w > 0 else 0.0)
        hp_rank = (sum(d["weight"] * d["rank"] for d in active_hp) / active_w
                   if active_w > 0 else 0.0)
        result.update({"hp_bin": float(hp_bin), "hp_rank": float(hp_rank),
                       "n_hp_pairs": int(sum(d["n_pairs"] for d in hp_details)),
                       "hp_details": hp_details})
    return result


def _lr_lambda_factory(total_steps, warmup_fraction=0.03, floor=0.1):
    warmup = max(1, int(warmup_fraction * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return lr_lambda


def train_fold(model, token_lists, labels_idx, prompt_keys, train_idx,
               config: FamilyCLMConfig, pad_id, device,
               save_every_steps=0, log_every=20, checkpoint_dir=None):
    """Train ``model`` on ``train_idx`` rows; returns per-step history dicts."""
    rng = np.random.default_rng(config.seed)
    epochs = max(1, int(config.epochs))
    hp_specs = [(list(config.candidates).index(a),
                 list(config.candidates).index(b), float(w))
                for a, b, w in config.resolved_hard_pairs()]
    pure_lm = (float(config.swap_weight) == 0.0 and not hp_specs
               and (config.attr_num_negatives == 0 or float(config.attr_weight) == 0.0))
    if pure_lm:
        batches_by_epoch = []
        bs = max(1, int(config.batch_size))
        for _ in range(epochs):
            idx_arr = np.asarray(list(train_idx), dtype=np.int64)
            lens_arr = np.array([len(token_lists[int(i)]) for i in idx_arr], dtype=np.float64)
            noisy_lens = lens_arr + rng.uniform(-16.0, 16.0, size=len(idx_arr))
            ordered = idx_arr[np.argsort(noisy_lens, kind="mergesort")].tolist()
            ep_batches = [ordered[s:s + bs] for s in range(0, len(ordered), bs)]
            rng.shuffle(ep_batches)
            batches_by_epoch.append(ep_batches)
    else:
        batches_by_epoch = [
            make_batches(list(train_idx), prompt_keys, labels_idx,
                         config.batch_size, rng, hard_pairs=hp_specs) for _ in range(epochs)]
    accum = max(1, int(config.grad_accum))
    groups = []
    for epoch_batches in batches_by_epoch:
        for s in range(0, len(epoch_batches), accum):
            groups.append(epoch_batches[s:s + accum])
    total_steps = len(groups)
    parameters = model.trainable_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda_factory(total_steps))
    history = []
    model.train()
    step = 0
    start_time = time.perf_counter()
    last_log_time, last_log_step = start_time, 0
    cum_rows = cum_tokens = last_log_rows = last_log_tokens = 0
    if device.type == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            pass
    for group in groups:
        scale = 1.0 / len(group)
        metrics = {"lm_loss": 0.0, "attr_loss": 0.0, "swap_loss": 0.0,
                   "n_swap_pairs": 0, "rows": 0, "tokens": 0, "swap_batches": 0,
                   "hp_bin": 0.0, "hp_rank": 0.0, "n_hp_pairs": 0, "hp_rows": 0}
        for batch_idx in group:
            m = training_step(model, token_lists, batch_idx, labels_idx, prompt_keys,
                              config, rng, pad_id, device, backward_scale=scale)
            metrics["lm_loss"] += m["lm_loss"] * m["batch_size"]
            metrics["attr_loss"] += m["attr_loss"] * m["batch_size"]
            metrics["rows"] += m["batch_size"]
            metrics["tokens"] += sum(len(token_lists[i]) for i in batch_idx)
            metrics["n_swap_pairs"] += m["n_swap_pairs"]
            if m["swap_loss"] is not None:
                metrics["swap_loss"] += m["swap_loss"] * m["n_swap_pairs"]
                metrics["swap_batches"] += 1
            if "hp_bin" in m:
                metrics["hp_bin"] += m["hp_bin"] * m["batch_size"]
                metrics["hp_rows"] += m["batch_size"]
                metrics["hp_rank"] += m["hp_rank"] * m["n_hp_pairs"]
                metrics["n_hp_pairs"] += m["n_hp_pairs"]
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
        optimizer.step(); optimizer.zero_grad(set_to_none=True); scheduler.step()
        step += 1
        rows = max(metrics["rows"], 1)
        record = {"step": step, "lm_loss": metrics["lm_loss"] / rows,
                  "attr_loss": metrics["attr_loss"] / rows,
                  "swap_loss": (metrics["swap_loss"] / metrics["n_swap_pairs"]
                                if metrics["n_swap_pairs"] else None),
                  "n_swap_pairs": metrics["n_swap_pairs"],
                  "grad_norm": float(grad_norm),
                  "lr": float(optimizer.param_groups[0]["lr"])}
        if hp_specs:
            record.update({
                "hp_bin": metrics["hp_bin"] / max(metrics["hp_rows"], 1),
                "hp_rank": (metrics["hp_rank"] / metrics["n_hp_pairs"]
                            if metrics["n_hp_pairs"] else 0.0),
                "n_hp_pairs": metrics["n_hp_pairs"]})
        cum_rows += metrics["rows"]
        cum_tokens += metrics["tokens"]
        log_every = max(1, int(log_every))
        should_log = step == 1 or step % log_every == 0 or step == total_steps
        if should_log:
            now = time.perf_counter()
            window = max(now - last_log_time, 1e-9)
            tok_s = (cum_tokens - last_log_tokens) / window
            rows_s = (cum_rows - last_log_rows) / window
            eta_s = ((total_steps - step) * (now - start_time) / max(step, 1)
                     if step < total_steps else 0.0)
            gpu_mb = (int(torch.cuda.max_memory_allocated(device) // (1024 * 1024))
                      if device.type == "cuda" else 0)
            record.update({"tok_s": tok_s, "rows_s": rows_s,
                           "gpu_mb": gpu_mb, "eta_s": eta_s})
            last_log_time = now
            last_log_step = step
            last_log_rows, last_log_tokens = cum_rows, cum_tokens
        history.append(record)
        if should_log:
            hp_text = (f"hp_bin={record['hp_bin']:.4f} hp_rank={record['hp_rank']:.4f} "
                       f"hp_pairs={record['n_hp_pairs']} "
                       if hp_specs else "")
            print(f"[train] step {step}/{total_steps} lm={record['lm_loss']:.4f} "
                  f"attr={record['attr_loss']:.4f} swap={record['swap_loss']} "
                  f"pairs={record['n_swap_pairs']} {hp_text}|g|={record['grad_norm']:.3f} "
                  f"tok_s={record['tok_s']:.0f} rows_s={record['rows_s']:.2f} "
                  f"gpu_mb={record['gpu_mb']} eta_s={record['eta_s']:.1f}",
                  flush=True)
        if (save_every_steps and int(save_every_steps) > 0 and checkpoint_dir is not None
                and step % int(save_every_steps) == 0):
            save_adapter(model, checkpoint_dir,
                         meta={"step": step, "total_steps": total_steps})
            print(f"[train] saved periodic checkpoint step {step} -> {checkpoint_dir}",
                  flush=True)
    model.clear_routed_author()
    return history


# --------------------------------------------------------------------------
# Inference: all-author scores + packed per-token trajectories
# --------------------------------------------------------------------------

@torch.no_grad()
def infer_scores(model, token_lists, row_idx, pad_id, device):
    """Score every passage under every candidate author.

    Returns dict with ``ll [N, K]`` fp32, ``n_tok [N]`` int32 and packed fp16
    ``traj_lp/traj_ent/traj_top1`` + ``traj_offsets [N*K+1]`` (row-major
    ``(row, author)``, EOS token included in every trajectory).
    """
    model.eval()
    n_authors = len(model.candidates)
    ll_rows, tok_rows = [], []
    lp_parts, ent_parts, top1_parts = [], [], []
    row_idx = list(row_idx)
    # Sort by sequence length before chunking to cut padding waste, then
    # map every output back to the caller's original row order below.
    order = sorted(range(len(row_idx)),
                   key=lambda j: len(token_lists[row_idx[j]]))
    sorted_idx = [row_idx[j] for j in order]
    batch_size = max(1, int(model.config.infer_batch_size))
    for start in range(0, len(sorted_idx), batch_size):
        chunk = sorted_idx[start:start + batch_size]
        input_ids, mask, lengths = collate_rows(token_lists, chunk, pad_id, device)
        b = len(chunk)
        pair_row = torch.arange(b, device=device).repeat_interleave(n_authors)
        pair_author = torch.arange(n_authors, device=device).repeat(b)
        ell_flat, traj = model.score_pairs(input_ids, mask, lengths,
                                           pair_row, pair_author, per_token=True)
        ll_rows.append(ell_flat.view(b, n_authors).cpu().numpy().astype(np.float32))
        tok_rows.append(lengths.cpu().numpy().astype(np.int32))
        lp_parts.extend(traj[0]); ent_parts.extend(traj[1]); top1_parts.extend(traj[2])
    ll_sorted = np.concatenate(ll_rows) if ll_rows else np.empty((0, n_authors), np.float32)
    n_tok_sorted = np.concatenate(tok_rows) if tok_rows else np.empty(0, np.int32)
    if len(row_idx):
        order_arr = np.asarray(order)
        ll = np.empty_like(ll_sorted)
        ll[order_arr] = ll_sorted
        n_tok = np.empty_like(n_tok_sorted)
        n_tok[order_arr] = n_tok_sorted
        # Repack per-(row, author) trajectories from sorted into original order.
        def _reorder(parts):
            out = [None] * len(parts)
            for sorted_pos, orig_pos in enumerate(order):
                for a in range(n_authors):
                    out[orig_pos * n_authors + a] = parts[sorted_pos * n_authors + a]
            return out
        lp_parts, ent_parts, top1_parts = (_reorder(lp_parts), _reorder(ent_parts),
                                           _reorder(top1_parts))
    else:
        ll, n_tok = ll_sorted, n_tok_sorted
    offsets = np.zeros(len(row_idx) * n_authors + 1, dtype=np.int64)
    if len(row_idx):
        offsets[1:] = np.cumsum(np.repeat(n_tok.astype(np.int64), n_authors))
    concat = lambda parts: (np.concatenate([np.asarray(p, dtype=np.float16)
                                            for p in parts])
                            if parts else np.empty(0, np.float16))
    return {"ll": ll, "n_tok": n_tok, "traj_offsets": offsets.astype(np.int32),
            "traj_lp": concat(lp_parts), "traj_ent": concat(ent_parts),
            "traj_top1": concat(top1_parts)}


def save_scores(result, ids, authors, output_npz, output_csv=None,
                prompt_ids=None, labels=None, folds=None):
    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ids": np.array([str(i) for i in ids]),
               "authors": np.array([str(a) for a in authors]),
               "ll": result["ll"], "n_tok": result["n_tok"],
               "traj_offsets": result["traj_offsets"],
               "traj_lp": result["traj_lp"], "traj_ent": result["traj_ent"],
               "traj_top1": result["traj_top1"]}
    if prompt_ids is not None:
        payload["prompt_id"] = np.array([str(p) for p in prompt_ids])
    if labels is not None:
        payload["model"] = np.array([str(m) for m in labels])
    if folds is not None:
        payload["fold"] = np.asarray(folds).astype(np.int8)
    np.savez(output_npz, **payload)
    if output_csv is not None:
        import pandas as pd
        frame = pd.DataFrame({"id": [str(i) for i in ids]})
        if prompt_ids is not None:
            frame["prompt_id"] = [str(p) for p in prompt_ids]
        if labels is not None:
            frame["model"] = [str(m) for m in labels]
        if folds is not None:
            frame["fold"] = np.asarray(folds)
        frame["n_tok"] = result["n_tok"]
        for j, author in enumerate(authors):
            frame[f"ll__{author}"] = result["ll"][:, j]
        frame.to_csv(output_csv, index=False)
    return output_npz


def _adapter_state(model):
    return {k: v.detach().cpu().clone().contiguous()
            for k, v in model.state_dict().items()
            if "lora_" in k or k == "prefix_embeds"}


def save_adapter(model, output_dir, meta=None):
    """Write tiny ``clm_adapter.safetensors`` + ``clm_config.json`` (no backbone)."""
    from safetensors.torch import save_file
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(_adapter_state(model), str(output_dir / "clm_adapter.safetensors"))
    payload = {"format": "ntllm-family-clm-v1", "config": model.config.to_dict(),
               "hidden_size": model.hidden_size, "meta": meta or {}}
    (output_dir / "clm_config.json").write_text(json.dumps(payload, indent=2) + "\n")
    return output_dir


def load_init_adapter(model, init_from):
    """Load Stage-1 adapter weights into a freshly built model (``strict=False``).

    Prefers ``init_from/adapter.safetensors`` and falls back to this module's
    own ``clm_adapter.safetensors`` name. Shape-mismatched/unexpected keys are
    skipped and logged rather than aborting, so a Stage-1 -> Stage-2 run with
    e.g. a different candidate count still fine-tunes what matches.
    """
    from safetensors.torch import load_file
    init_from = Path(init_from)
    path = init_from / "adapter.safetensors"
    if not path.is_file():
        fallback = init_from / "clm_adapter.safetensors"
        if fallback.is_file():
            path = fallback
        else:
            raise FileNotFoundError(
                f"No adapter.safetensors (or clm_adapter.safetensors) in {init_from}")
    weights = load_file(str(path))
    state = model.state_dict()
    usable, mismatched, unexpected = {}, [], []
    for key, value in weights.items():
        if key not in state:
            unexpected.append(key)
        elif tuple(state[key].shape) != tuple(value.shape):
            mismatched.append(key)
        else:
            usable[key] = value
    incompatible = model.load_state_dict(usable, strict=False)
    missing_adapter = [k for k in incompatible.missing_keys
                       if "lora_" in k or k == "prefix_embeds"]
    print(f"[clm] init-from {path}: loaded={len(usable)} "
          f"missing_adapter={missing_adapter} unexpected={unexpected} "
          f"shape_mismatch={mismatched}", flush=True)
    return incompatible


def build_family_clm(backbone_name, candidates, *, device="auto", dtype_name="bfloat16",
                     candidate_families=None, use_family_adapter=False,
                     gradient_checkpointing=False, local_files_only=False,
                     quant="none", **overrides):
    """Load a frozen HF backbone, inject routed LoRA + prefixes, place on device.

    ``quant="nf4"`` loads the backbone 4-bit NF4 with double quantization
    (compute dtype = ``dtype_name``; pair ``float16``/T4 or ``bfloat16``/A100)
    already placed via ``device_map``; LoRA/prefix parameters stay fp32.
    """
    from transformers import AutoModelForCausalLM
    if quant not in ("none", "nf4"):
        raise ValueError("quant must be 'none' or 'nf4'.")
    dev = resolve_device(device)
    config = FamilyCLMConfig(
        backbone_name=backbone_name, candidates=tuple(candidates),
        candidate_families=tuple(candidate_families) if candidate_families else None,
        use_family_adapter=use_family_adapter,
        gradient_checkpointing=gradient_checkpointing, **overrides)
    dtype = getattr(torch, dtype_name) if isinstance(dtype_name, str) else dtype_name
    compute_dtype = dtype
    if dev.type == "cpu" and compute_dtype == torch.bfloat16:
        print("[clm] CPU device: using float32 backbone instead of bfloat16.", flush=True)
        dtype = compute_dtype = torch.float32
    load_kwargs = {"attn_implementation": "sdpa",
                   "local_files_only": local_files_only}
    if quant == "nf4":
        if dev.type != "cuda":
            raise ValueError("--quant nf4 requires a CUDA device.")
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
        load_kwargs["device_map"] = {"": dev}
    else:
        load_kwargs["dtype"] = dtype
        # For multimodal Gemma-4 checkpoints (e.g. Gemma-4-E4B, 14.9 GB), drop unused
        # audio/vision towers BEFORE loading and stream layers directly to GPU with
        # embed_tokens_per_layer kept on CPU on <24 GiB GPUs (fits <7 GB CPU RAM & <10 GB VRAM).
        try:
            from transformers import AutoConfig
            _cfg_pre = AutoConfig.from_pretrained(backbone_name, local_files_only=local_files_only)
            _tcfg = getattr(_cfg_pre, "text_config", None)
            if _tcfg is not None and (getattr(_cfg_pre, "audio_config", None) is not None
                                      or getattr(_cfg_pre, "vision_config", None) is not None):
                _cfg_pre.audio_config = None
                _cfg_pre.vision_config = None
                load_kwargs["config"] = _cfg_pre
                import os as _os
                _ple_mode = _os.environ.get("NTLLM_PLE_CPU", "auto").strip().lower()
                _use_dmap_ple = False
                if dev.type == "cuda" and getattr(_tcfg, "hidden_size_per_layer_input", 0):
                    if _ple_mode in ("1", "true", "yes"):
                        _use_dmap_ple = True
                    elif _ple_mode == "auto":
                        try:
                            _use_dmap_ple = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) < 24.0
                        except Exception:
                            _use_dmap_ple = False
                if _use_dmap_ple:
                    load_kwargs["device_map"] = {
                        "": dev,
                        "model.language_model.embed_tokens_per_layer": "cpu",
                    }
                    load_kwargs["low_cpu_mem_usage"] = True
        except Exception:
            pass
    try:
        backbone = AutoModelForCausalLM.from_pretrained(backbone_name, **load_kwargs)
    except ValueError as exc:
        if "does not support an attention implementation" in str(exc) \
                and load_kwargs.get("attn_implementation") != "eager":
            backbone = AutoModelForCausalLM.from_pretrained(
                backbone_name, **dict(load_kwargs, attn_implementation="eager"))
        else:
            try:
                from transformers import AutoModelForImageTextToText
                backbone = AutoModelForImageTextToText.from_pretrained(backbone_name, **load_kwargs)
            except Exception:
                from transformers import AutoModel
                backbone = AutoModel.from_pretrained(backbone_name, **load_kwargs)
    except TypeError:
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(backbone_name, **load_kwargs)
    # Drop unused multimodal towers (e.g. Gemma-4 vision/audio) before LoRA injection.
    dropped_mm = []
    for attr in ("vision_tower", "audio_tower", "multi_modal_projector",
                 "visual", "vision_model", "embed_vision", "embed_audio",
                 "audio_projector"):
        for container in (backbone, getattr(backbone, "model", None)):
            if container is not None and attr in getattr(container, "_modules", {}):
                try:
                    setattr(container, attr, nn.Identity())
                    dropped_mm.append(attr)
                except Exception:
                    pass
    # Restore fast SDPA on the text language model after dropping audio/vision towers.
    text_lm = _text_language_model(backbone)
    if text_lm is not None and hasattr(text_lm, "config"):
        try:
            text_lm.config._attn_implementation = "sdpa"
        except Exception:
            pass
    if dropped_mm and torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = FamilyCLM(backbone, config, compute_dtype=compute_dtype)
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if quant != "nf4":
        import os
        ple_mode = os.environ.get("NTLLM_PLE_CPU", "auto").strip().lower()
        ple_mod = getattr(text_lm, "embed_tokens_per_layer", None) if text_lm is not None else None
        keep_ple_cpu = False
        if ple_mod is not None and dev.type == "cuda":
            if ple_mode in ("1", "true", "yes"):
                keep_ple_cpu = True
            elif ple_mode == "auto":
                try:
                    total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
                    keep_ple_cpu = total_gib < 24.0
                except Exception:
                    keep_ple_cpu = False
        if keep_ple_cpu:
            # Keep 5.8 GB Gemma-4 per-layer embedding lookup on CPU so unquantized FP16
            # fits comfortably in ~10.8 GB on a single 15 GiB T4 with bit-exact outputs.
            try:
                from accelerate.hooks import remove_hook_from_module
                if hasattr(ple_mod, "_hf_hook") and hasattr(ple_mod._hf_hook, "execution_device"):
                    ple_mod._hf_hook.execution_device = torch.device("cpu")
                remove_hook_from_module(backbone, recurse=True)
            except Exception:
                pass
            if getattr(ple_mod, "weight", None) is not None and ple_mod.weight.device.type == "meta":
                raise RuntimeError("embed_tokens_per_layer remained on meta device after hook removal")
            text_lm.embed_tokens_per_layer = nn.Identity()
            model.to(dev)
            _keep_ple_on_cpu_install(text_lm, ple_mod)
            print("[clm] Gemma-4 embed_tokens_per_layer kept on CPU (bridge, bit-exact FP16 T4 fit)",
                  flush=True)
        else:
            model.to(dev)
    return model


def load_family_clm(adapter_dir, device="auto", dtype_name="bfloat16",
                    backbone_name=None, quant="none", local_files_only=False):
    """Rebuild a ``FamilyCLM`` from ``save_adapter`` output; weights load strictly."""
    from safetensors.torch import load_file
    adapter_dir = Path(adapter_dir)
    payload = json.loads((adapter_dir / "clm_config.json").read_text())
    if payload.get("format") != "ntllm-family-clm-v1":
        raise ValueError("Unrecognized CLM adapter format.")
    config = FamilyCLMConfig.from_dict(payload["config"])
    name = backbone_name or config.backbone_name
    model = build_family_clm(
        name, config.candidates, device=device, dtype_name=dtype_name,
        candidate_families=config.candidate_families,
        use_family_adapter=config.use_family_adapter,
        gradient_checkpointing=False, local_files_only=local_files_only, quant=quant,
        r_shared=config.r_shared, r_author=config.r_author, r_family=config.r_family,
        lora_alpha_shared=config.lora_alpha_shared,
        lora_alpha_author=config.lora_alpha_author,
        lora_alpha_family=config.lora_alpha_family,
        n_prefix=config.n_prefix, lora_dropout=config.lora_dropout,
        target_modules=config.target_modules, score_alpha=config.score_alpha,
        temperature=config.temperature, hard_pair=config.hard_pair,
        hard_pairs=config.hard_pairs,
        hard_pair_bin_weight=config.hard_pair_bin_weight,
        hard_pair_rank_weight=config.hard_pair_rank_weight)
    weights = load_file(str(adapter_dir / "clm_adapter.safetensors"))
    expected = set(_adapter_state(model).keys())
    if set(weights.keys()) != expected:
        raise ValueError(
            f"Adapter keys mismatch: missing={sorted(expected - set(weights))} "
            f"extra={sorted(set(weights) - expected)}")
    # FamilyCLM (not the config above) owns the saved hyperparameters.
    model.config = config
    incompatible = model.load_state_dict(weights, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected adapter keys: {incompatible.unexpected_keys}")
    model.eval()
    return model, config


# --------------------------------------------------------------------------
# CLI: --oof / --fold / --infer
# --------------------------------------------------------------------------

def _tokenizer_and_ids(backbone_name, frame, max_len, local_files_only=False):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(backbone_name,
                                              local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer needs an EOS token for passage scoring.")
    tokens = tokenize_frame(tokenizer, frame["text"].tolist(), max_len,
                            int(tokenizer.eos_token_id))
    return tokenizer, tokens, int(tokenizer.pad_token_id)


def _balanced_accuracy(labels, ll, authors):
    from sklearn.metrics import balanced_accuracy_score
    known = [i for i, lab in enumerate(labels) if lab in authors]
    if not known:
        return None
    pred = [authors[int(j)] for j in np.asarray(ll)[known].argmax(axis=1)]
    truth = [labels[i] for i in known]
    if len(set(truth)) < 2:
        return None
    return float(balanced_accuracy_score(truth, pred))


def select_prompt_disjoint_external(frame, train_prompt_ids, max_rows=0, seed=0):
    """Rows of ``frame`` whose ``prompt_id`` was never seen in training.

    Strictly excludes every prompt in ``train_prompt_ids``. With
    ``max_rows > 0`` exactly ``min(max_rows, available)`` rows are kept:
    whole prompt groups are drawn in seeded-shuffled order until the cap is
    reached (the last group may be truncated), then file order is restored.
    ``max_rows <= 0`` keeps all disjoint rows. Raises ``ValueError`` when no
    prompt-disjoint rows remain.
    """
    if frame is None or len(frame) == 0:
        raise ValueError("External frame is empty; no prompt-disjoint rows to score.")
    if "prompt_id" in frame.columns:
        prompts = frame["prompt_id"].astype(str).tolist()
    elif "id" in frame.columns:
        prompts = frame["id"].astype(str).tolist()
    else:
        prompts = [str(i) for i in range(len(frame))]
    blocked = {str(p) for p in train_prompt_ids}
    disjoint = [i for i, prompt in enumerate(prompts) if prompt not in blocked]
    if not disjoint:
        raise ValueError(
            f"No prompt-disjoint external rows remain: all {len(prompts)} rows "
            f"share a prompt_id with the {len(blocked)} training prompts.")
    if max_rows and int(max_rows) > 0 and len(disjoint) > int(max_rows):
        groups, group_order = {}, []
        for i in disjoint:
            if prompts[i] not in groups:
                groups[prompts[i]] = []
                group_order.append(prompts[i])
            groups[prompts[i]].append(i)
        rng = np.random.default_rng(seed)
        picked = []
        for j in rng.permutation(len(group_order)):
            for i in groups[group_order[int(j)]]:
                picked.append(i)
                if len(picked) >= int(max_rows):
                    break
            if len(picked) >= int(max_rows):
                break
        disjoint = sorted(picked[:int(max_rows)])
    return frame.iloc[disjoint].reset_index(drop=True)


def score_prompt_disjoint_external(model, external_frame, train_prompt_ids,
                                   output_npz, authors, pad_id, device,
                                   max_rows=0, seed=0, backbone_name=None,
                                   max_len=None):
    """Score prompt-disjoint external passages; dump packed trajectories.

    Tokenizes ``external_frame`` (already loaded via ``load_frame``), keeps
    only rows whose ``prompt_id`` is absent from ``train_prompt_ids``, scores
    every candidate author, and writes the standard ``scores.npz`` layout
    (``ids, authors, ll, n_tok, traj_*``, plus ``prompt_id``/``model`` when
    available) consumable by ``trajectory_reader.load_clm_data``. Returns a
    small summary dict. ``pad_id`` is accepted for symmetry but the tokenizer
    pad id is used (same backbone as training).
    """
    selected = select_prompt_disjoint_external(
        external_frame, train_prompt_ids, max_rows=max_rows, seed=seed)
    blocked = {str(p) for p in train_prompt_ids}
    if "prompt_id" in external_frame.columns:
        ext_prompts = external_frame["prompt_id"].astype(str).tolist()
    else:
        ext_prompts = external_frame["id"].astype(str).tolist()
    name = backbone_name or getattr(getattr(model, "config", None),
                                    "backbone_name", None)
    length = int(max_len or getattr(getattr(model, "config", None), "max_len", 512))
    _, tokens, token_pad_id = _tokenizer_and_ids(name, selected, length)
    result = infer_scores(model, tokens, list(range(len(selected))),
                          token_pad_id, device)
    labels = (selected["model"].astype(str).tolist()
              if "model" in selected.columns else None)
    save_scores(result, selected["id"].astype(str).tolist()
                if "id" in selected.columns else list(range(len(selected))),
                list(authors), output_npz,
                prompt_ids=(selected["prompt_id"].astype(str).tolist()
                            if "prompt_id" in selected.columns else None),
                labels=labels)
    print(f"[clm] external prompt-disjoint scoring: kept {len(selected)} of "
          f"{len(external_frame)} rows "
          f"({sum(p in blocked for p in ext_prompts)} overlapping rows excluded, "
          f"{len(blocked)} training prompts blocked) -> {output_npz}", flush=True)
    return {"out": str(output_npz), "n_rows": int(len(selected)),
            "n_external_rows": int(len(external_frame)),
            "n_overlap_rows_excluded": int(sum(p in blocked for p in ext_prompts)),
            "n_train_prompts_blocked": int(len(blocked))}


def _train_and_score(build_kwargs, frame, tokens, labels_idx, prompt_keys,
                     train_idx, score_idx, pad_id, device, config,
                     init_from=None, skip_score=False, save_every_steps=0,
                     log_every=20, checkpoint_dir=None):
    model = build_family_clm(config.backbone_name, config.candidates,
                             device=device, **build_kwargs)
    model.config = config
    if init_from is not None:
        load_init_adapter(model, init_from)
    history = train_fold(model, tokens, labels_idx, prompt_keys, train_idx,
                         config, pad_id, device,
                         save_every_steps=save_every_steps, log_every=log_every,
                         checkpoint_dir=checkpoint_dir)
    result = (None if skip_score
              else infer_scores(model, tokens, list(score_idx), pad_id, device))
    return model, history, result


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train.csv", help="Training passages CSV")
    parser.add_argument("--input", help="Passages CSV for --infer (id,text[,prompt_id,model])")
    parser.add_argument("--adapter", help="Adapter directory for --infer")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--oof", action="store_true", help="Strict 5-fold GroupKFold OOF")
    parser.add_argument("--fold", help="Single fold 0..4 or 'final' (full-data fit)")
    parser.add_argument("--family", choices=sorted(FAMILIES), help="Preset candidate family")
    parser.add_argument("--authors", help="Comma-separated candidate authors (overrides --family)")
    parser.add_argument("--backbone", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--quant", choices=("none", "nf4"), default="none",
                        help="Backbone quantization (nf4: 4-bit NF4+double quant)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attr-negatives", type=int, default=-1,
                        help="Hard negatives per row for L_attr (-1 = all candidates)")
    parser.add_argument("--score-alpha", type=float, default=0.5, choices=(0.0, 0.5, 1.0))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--hard-pair", default=None,
                        help="Two candidate authors discriminated by the paired "
                             "binary/ranking loss, e.g. "
                             "gemini-3.7-flash,gemini-3.8-flash")
    parser.add_argument("--hard-pairs", default=None,
                        help="Weighted hard pairs 'a:b:w1,c:d:w2,...' (weights "
                             "default to 1.0, e.g. 'a:b,c:d'); combinable with "
                             "--hard-pair (single pair, weight 1.0)")
    parser.add_argument("--hard-pair-bin-weight", type=float, default=0.05)
    parser.add_argument("--hard-pair-rank-weight", type=float, default=0.05)
    parser.add_argument("--r-shared", type=int, default=16)
    parser.add_argument("--r-author", type=int, default=8)
    parser.add_argument("--family-adapter", action="store_true",
                        help="Enable hierarchical family LoRA (multi-family / ATLAS runs)")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--infer-batch-size", type=int, default=16,
                        help="Passages per inference chunk (length-sorted)")
    parser.add_argument("--skip-final-score", action="store_true",
                        help="With --fold final, skip scoring the full training set")
    parser.add_argument("--eval-csv", type=Path, default=None,
                        help="Optional .csv/.parquet scored after --fold final "
                             "(all rows, unfiltered by candidates)")
    parser.add_argument("--eval-external-parquet", type=Path, default=None,
                        help="Optional external .parquet/.csv scored after a "
                             "--fold final/K run, keeping only rows whose "
                             "prompt_id never appears in train_idx")
    parser.add_argument("--eval-external-out", type=Path, default=None,
                        help="Packed-trajectory .npz output for --eval-external-parquet")
    parser.add_argument("--eval-external-max-rows", type=int, default=0,
                        help="Cap on prompt-disjoint external rows scored "
                             "(0 = all disjoint rows; feature off without "
                             "--eval-external-parquet)")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Adapter dir (adapter.safetensors) to init each fold from")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Balanced training-row subsample cap (0 = all rows)")
    parser.add_argument("--save-every-steps", type=int, default=0,
                        help="Also save <fold>/latest/ every N steps (0 = off)")
    parser.add_argument("--log-every", type=int, default=20,
                        help="Log training progress every N steps")
    parser.add_argument("--attr-weight", type=float, default=0.15,
                        help="Weight on contrastive attribution CE (0 disables)")
    parser.add_argument("--swap-weight", type=float, default=0.10,
                        help="Weight on same-prompt swap loss (0 disables extra swap forwards)")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    external_enabled = args.eval_external_parquet is not None
    if external_enabled and not args.eval_external_out:
        parser.error("--eval-external-out is required with --eval-external-parquet.")
    if args.eval_external_out and not external_enabled:
        parser.error("--eval-external-out requires --eval-external-parquet.")
    if int(args.eval_external_max_rows) < 0:
        parser.error("--eval-external-max-rows must be >= 0 (0 = all disjoint rows).")
    if external_enabled and args.infer:
        parser.error("--eval-external-* is a training-run option, not --infer.")
    if external_enabled and args.oof:
        parser.error("--eval-external-* requires a single --fold K/final run "
                     "(one train_idx), not --oof.")

    if args.infer:
        if not args.adapter or not args.input:
            parser.error("--infer requires --adapter and --input.")
        model, config = load_family_clm(args.adapter, device=device,
                                        dtype_name=args.dtype, quant=args.quant,
                                        backbone_name=args.backbone
                                        if args.backbone != "Qwen/Qwen3-8B-Base" else None)
        model.config.infer_batch_size = max(1, int(args.infer_batch_size))
        frame = load_frame(args.input)
        _, tokens, pad_id = _tokenizer_and_ids(
            config.backbone_name, frame, config.max_len)
        result = infer_scores(model, tokens, list(range(len(frame))), pad_id, device)
        save_scores(result, frame["id"].tolist(), config.candidates,
                    args.output / "scores.npz", args.output / "scores.csv",
                    prompt_ids=frame["prompt_id"].tolist(),
                    labels=frame["model"].tolist() if frame["model"].str.len().any() else None)
        labels = frame["model"].tolist()
        ba = _balanced_accuracy(labels, result["ll"], list(config.candidates))
        print(json.dumps({"infer_rows": len(frame), "candidates": list(config.candidates),
                          "balanced_accuracy_on_input": ba}, indent=2), flush=True)
        return

    if args.oof and args.fold:
        parser.error("--oof and --fold are mutually exclusive.")
    if not args.oof and not args.fold:
        parser.error("Choose --oof, --fold K, or --fold final (or --infer).")
    if args.authors:
        candidates = tuple(a.strip() for a in args.authors.split(",") if a.strip())
    elif args.family:
        candidates = FAMILIES[args.family]
    else:
        parser.error("Training requires --family or --authors.")
    families = tuple(family_of_author(c) for c in candidates)
    use_family = bool(args.family_adapter and len(set(families)) > 1)
    hard_pairs = parse_hard_pairs(args.hard_pairs, candidates=candidates) \
        if args.hard_pairs else ()
    if args.hard_pair:
        parts = tuple(p.strip() for p in str(args.hard_pair).split(",") if p.strip())
        if len(parts) != 2:
            raise ValueError(
                "--hard-pair must name exactly two authors, e.g. "
                "gemini-3.7-flash,gemini-3.8-flash.")
        if parts[0] == parts[1]:
            raise ValueError("--hard-pair authors must be distinct.")
        unknown = [a for a in parts if a not in candidates]
        if unknown:
            raise ValueError(
                f"--hard-pair authors not in candidates: {unknown}; "
                f"candidates={list(candidates)}")
        # Legacy single pair (weight 1.0), appended unless already listed.
        if frozenset(parts) not in {frozenset(p[:2]) for p in hard_pairs}:
            hard_pairs = hard_pairs + ((parts[0], parts[1], 1.0),)
    hard_pair = hard_pairs[0][:2] if hard_pairs else None
    config = FamilyCLMConfig(
        backbone_name=args.backbone, candidates=candidates,
        candidate_families=families, use_family_adapter=use_family,
        r_shared=args.r_shared, r_author=args.r_author,
        attr_num_negatives=None if args.attr_negatives < 0 else args.attr_negatives,
        attr_weight=float(args.attr_weight), swap_weight=float(args.swap_weight),
        score_alpha=args.score_alpha, temperature=args.temperature,
        hard_pair=hard_pair, hard_pairs=hard_pairs,
        hard_pair_bin_weight=args.hard_pair_bin_weight,
        hard_pair_rank_weight=args.hard_pair_rank_weight,
        max_len=args.max_len, lr=args.lr, epochs=args.epochs,
        batch_size=args.batch_size, grad_accum=args.grad_accum, seed=args.seed,
        infer_batch_size=args.infer_batch_size,
        gradient_checkpointing=args.grad_checkpoint)
    frame = load_frame(args.train, candidates=candidates)
    if frame.empty:
        raise ValueError("No training rows match the candidate authors.")
    if args.max_rows > 0:
        frame = _subsample_balanced(frame, candidates, args.max_rows, seed=args.seed)
    missing = [c for c in candidates
               if not (frame["model"] == c).any()]
    if missing:
        print(f"[clm] warning: candidates without training rows: {missing}", flush=True)
    _, tokens, pad_id = _tokenizer_and_ids(args.backbone, frame, config.max_len)
    index_of = {c: i for i, c in enumerate(candidates)}
    labels_idx = frame["model"].map(index_of).to_numpy(dtype=np.int64)
    prompt_keys = frame["prompt_id"].to_numpy()
    external_frame = (load_frame(args.eval_external_parquet)
                      if external_enabled else None)
    build_kwargs = {"dtype_name": args.dtype, "quant": args.quant,
                    "candidate_families": families,
                    "use_family_adapter": use_family,
                    "infer_batch_size": args.infer_batch_size,
                    "gradient_checkpointing": args.grad_checkpoint,
                    "r_shared": args.r_shared, "r_author": args.r_author,
                    "attr_num_negatives": config.attr_num_negatives,
                    "score_alpha": args.score_alpha, "temperature": args.temperature,
                    "hard_pair": hard_pair, "hard_pairs": hard_pairs,
                    "hard_pair_bin_weight": args.hard_pair_bin_weight,
                    "hard_pair_rank_weight": args.hard_pair_rank_weight}
    from sklearn.model_selection import GroupKFold
    n_rows = len(frame)
    all_idx = np.arange(n_rows)

    def run_one(tag, train_idx, score_idx, skip_score=False, keep_model=False):
        print(f"[clm] {tag}: train_rows={len(train_idx)} score_rows={len(score_idx)}",
              flush=True)
        model, history, result = _train_and_score(
            build_kwargs, frame, tokens, labels_idx, prompt_keys,
            train_idx, score_idx, pad_id, device, config,
            init_from=args.init_from, skip_score=skip_score,
            save_every_steps=args.save_every_steps, log_every=args.log_every,
            checkpoint_dir=(args.output / tag / "latest"
                            if args.save_every_steps > 0 else None))
        fold_dir = args.output / tag
        save_adapter(model, fold_dir,
                     meta={"tag": tag, "history_last": history[-1] if history else None})
        if keep_model:
            return result, model
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result, None

    if args.fold == "final":
        result, model = run_one("final", all_idx, all_idx,
                                skip_score=args.skip_final_score,
                                keep_model=bool(args.eval_csv or external_enabled))
        if result is not None:
            save_scores(result, frame["id"].tolist(), list(candidates),
                        args.output / "final" / "train_scores.npz",
                        args.output / "final" / "train_scores.csv",
                        prompt_ids=prompt_keys.tolist(), labels=frame["model"].tolist())
            print(json.dumps({"mode": "final_train_fit",
                              "note": "scores are on training rows, not held-out OOF",
                              "balanced_accuracy_train_fit":
                                  _balanced_accuracy(frame["model"].tolist(),
                                                     result["ll"], list(candidates))},
                             indent=2), flush=True)
        else:
            print(json.dumps({"mode": "final_train_fit", "skip_final_score": True,
                              "note": "adapter saved; full-training-set scoring skipped"},
                             indent=2), flush=True)
        if external_enabled:
            ext_summary = score_prompt_disjoint_external(
                model, external_frame, prompt_keys[all_idx],
                args.eval_external_out, list(candidates), pad_id, device,
                max_rows=args.eval_external_max_rows, seed=args.seed,
                backbone_name=args.backbone, max_len=config.max_len)
            print(json.dumps({"mode": "final_external_prompt_disjoint",
                              **ext_summary}, indent=2), flush=True)
        if args.eval_csv:
            # candidates=None: score ALL eval rows, even authors outside candidates.
            eval_frame = load_frame(args.eval_csv)
            _, eval_tokens, eval_pad = _tokenizer_and_ids(
                args.backbone, eval_frame, config.max_len)
            eval_result = infer_scores(model, eval_tokens,
                                       list(range(len(eval_frame))), eval_pad, device)
            save_scores(eval_result, eval_frame["id"].tolist(), list(candidates),
                        args.output / "final" / "eval_scores.npz",
                        args.output / "final" / "eval_scores.csv",
                        prompt_ids=eval_frame["prompt_id"].tolist(),
                        labels=eval_frame["model"].tolist())
            print(json.dumps(
                {"mode": "final_eval", "eval_csv": str(args.eval_csv),
                 "eval_rows": len(eval_frame),
                 "balanced_accuracy_eval": _balanced_accuracy(
                     eval_frame["model"].tolist(), eval_result["ll"],
                     list(candidates))}, indent=2), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        elif external_enabled:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return

    splits = list(GroupKFold(args.n_splits).split(all_idx, labels_idx, prompt_keys))
    if args.fold:
        fold = int(args.fold)
        if not 0 <= fold < len(splits):
            parser.error(f"--fold must be 0..{len(splits) - 1} or 'final'.")
        tr, va = splits[fold]
        result, _model = run_one(f"fold{fold}", tr, va,
                                 keep_model=external_enabled)
        if external_enabled:
            ext_summary = score_prompt_disjoint_external(
                _model, external_frame, prompt_keys[tr],
                args.eval_external_out, list(candidates), pad_id, device,
                max_rows=args.eval_external_max_rows, seed=args.seed,
                backbone_name=args.backbone, max_len=config.max_len)
            print(json.dumps({"mode": "fold_external_prompt_disjoint",
                              "fold": fold, **ext_summary}, indent=2), flush=True)
            del _model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        folds = np.full(n_rows, -1, dtype=np.int64); folds[va] = fold
        save_scores(result, frame["id"].iloc[va].tolist(), list(candidates),
                    args.output / f"fold{fold}" / "val_scores.npz",
                    args.output / f"fold{fold}" / "val_scores.csv",
                    prompt_ids=prompt_keys[va].tolist(),
                    labels=frame["model"].iloc[va].tolist(),
                    folds=folds[va])
        print(json.dumps({"fold": fold,
                          "balanced_accuracy": _balanced_accuracy(
                              frame["model"].iloc[va].tolist(), result["ll"],
                              list(candidates))}, indent=2), flush=True)
        return

    # Full OOF: fresh backbone per fold; assemble global ll + packed trajectories.
    ll_oof = np.full((n_rows, len(candidates)), np.nan, dtype=np.float32)
    fold_of = np.full(n_rows, -1, dtype=np.int64)
    traj_rows = [None] * n_rows
    for fold, (tr, va) in enumerate(splits):
        fold_of[va] = fold
        result, _model = run_one(f"fold{fold}", tr, va)
        ll_oof[va] = result["ll"]
        offsets = result["traj_offsets"].astype(np.int64)
        # Slice (row, author) trajectories out of this fold's packed arrays.
        starts = offsets[:-1].reshape(len(va), len(candidates))
        ends = offsets[1:].reshape(len(va), len(candidates))
        for local, global_row in enumerate(va):
            traj_rows[global_row] = [
                (result["traj_lp"][starts[local, c]:ends[local, c]],
                 result["traj_ent"][starts[local, c]:ends[local, c]],
                 result["traj_top1"][starts[local, c]:ends[local, c]])
                for c in range(len(candidates))]
    n_tok = np.array([len(t) for t in tokens], dtype=np.int32)
    offsets = np.zeros(n_rows * len(candidates) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.repeat(n_tok.astype(np.int64), len(candidates)))
    packed = {"ll": ll_oof, "n_tok": n_tok,
              "traj_offsets": offsets.astype(np.int32),
              "traj_lp": np.concatenate([t[0] for row in traj_rows for t in row]),
              "traj_ent": np.concatenate([t[1] for row in traj_rows for t in row]),
              "traj_top1": np.concatenate([t[2] for row in traj_rows for t in row])}
    save_scores(packed, frame["id"].tolist(), list(candidates),
                args.output / "oof_scores.npz", args.output / "oof_scores.csv",
                prompt_ids=prompt_keys.tolist(), labels=frame["model"].tolist(),
                folds=fold_of)
    summary = {"mode": "oof", "candidates": list(candidates),
               "backbone": args.backbone, "n_rows": int(n_rows),
               "balanced_accuracy": _balanced_accuracy(frame["model"].tolist(),
                                                       ll_oof, list(candidates)),
               "config": config.to_dict(),
               "note": "ll columns are per-author mean log-likelihoods; "
                       "balanced_accuracy is argmax over candidates on OOF rows."}
    (args.output / "oof_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    _main()
