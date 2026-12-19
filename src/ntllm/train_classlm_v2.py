"""ClassLM v2: candidate-conditioned generative authorship scoring.

One frozen causal-LM backbone (Qwen3 4B/8B/14B or Gemma-4-E4B) is adapted
with a plain mergeable LoRA on all seven linear projections of every
language layer.  Each candidate author is named by a short text prefix
(``"Model: {author}\\n"`` by default); a passage is scored under candidate
``c`` by the mean log-likelihood of its body tokens conditional on that
prefix::

    ell_c(x) = mean_t log p(body_t | prefix_c, body_<t)

Training minimises the per-passage mean NLL under the *true* author's
prefix only (loss strictly on body tokens, including the first body token
predicted from the final prefix position), weighted per row by optional
class-balance, clipped host-propensity, and source-balance factors.

An external prompt-disjoint holdout is split off (whole ``prompt_id``
groups, stratified over sources that contain at least two candidate
classes) *before* any ``--max-rows`` sampling, so train/holdout leakage is
impossible by construction; ``--official-train-csv`` / ``--exclude-texts-csv``
additionally exclude overlapping prompts/texts when the training pool is
external rather than the official table itself.

Adapters are tiny and mergeable: ``clm_v2_adapter.safetensors`` holds only
``<module_path>.lora_A`` / ``<module_path>.lora_B`` (fp32) and
``clm_v2_config.json`` describes backbone, candidates, prefix ids and LoRA
geometry.  For unquantized (FP16/BF16/FP32) backbones merging is exact in
fp32 -- ``W_merged = (W_orig.float() + scale * B.float() @ A.float())``
cast back to the original dtype.  A reversible merge keeps a stored fp32
clone of the original weight on CPU (zero extra GPU VRAM), so
merge/unmerge cycles have zero drift; a permanent merge (the inference
default) retains no copy at all and cannot be unmerged.
NF4 (``Linear4bit``) modules keep the lightweight wrapper forward instead.

Inference writes the same packed ``.npz`` schema as
``train_family_clm.infer_scores`` (``ids, authors, ll [N,K], n_tok [N],
traj_offsets [N*K+1], traj_lp/traj_ent/traj_top1`` fp16, row-major over
``(row, author)``, plus ``model``/``prompt_id`` when labels are given), so
``trajectory_reader.load_clm_data`` / ``fit_clm_tagdiff_head`` /
``predict_clm_tagdiff_head`` consume v2 outputs with zero changes.

Usage::

    # single-run external training (2xT4 DDP via torchrun)
    torchrun --nproc_per_node=2 -m ntllm.train_classlm_v2 \
        --train data/external_pool.parquet --family gemini \
        --backbone Qwen/Qwen3-8B-Base --dtype float16 \
        --official-train-csv data/train.csv \
        --output runs/classlm_v2_gemini --fold final \
        --epochs 2 --batch-size 8 --grad-accum 2

    # strict prompt-grouped OOF
    python -m ntllm.train_classlm_v2 --train data/train.csv --family claude \
        --output runs/classlm_v2_claude_oof --oof --epochs 2

    # score new passages with a saved adapter (LoRA auto-merged)
    python -m ntllm.train_classlm_v2 --infer \
        --adapter runs/classlm_v2_gemini/final \
        --input data/test.csv --output runs/classlm_v2_gemini_test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = {
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash",
               "gemini-3.7-flash", "gemini-3.8-flash"),
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
               "claude-opus-5", "claude-sonnet-5"),
    "gpt4": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
            "gpt-6-astra"),
}
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj")
DEFAULT_PREFIX_TEMPLATE = "Model: {author}\n"
ADAPTER_FILENAME = "clm_v2_adapter.safetensors"
CONFIG_FILENAME = "clm_v2_config.json"
RESUME_FILENAME = "resume_state.pt"

_SKIP_MULTIMODAL = {
    "vision_tower", "audio_tower", "multi_modal_projector", "visual",
    "vision_model", "embed_vision", "embed_audio", "audio_projector",
    "vision", "audio_towers", "vision_towers",
}
_SOURCE_COLUMNS = ("source", "source_dataset", "dataset", "source_name",
                   "source_file")
_SAMPLE_WEIGHT_COLUMNS = ("sample_weight", "match_weight")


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


def family_of_author(author):
    """Provider family of a competition label."""
    name = str(author).lower()
    for family in ("claude", "gpt", "gemini", "glm"):
        if name.startswith(family):
            return family
    return "other"


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class ClassLMv2Config:
    backbone_name: str = "Qwen/Qwen3-8B-Base"
    family: str | None = None
    candidates: tuple = ()
    prefix_template: str = DEFAULT_PREFIX_TEMPLATE
    prefix_ids: tuple = ()          # tuple[tuple[int, ...], ...] per candidate
    r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    target_modules: tuple = TARGET_MODULES
    max_len: int = 384
    append_eos: bool = False
    lora_modules: tuple = ()        # module paths, filled at injection time
    epochs: int = 2
    batch_size: int = 8
    grad_accum: int = 1
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 0
    infer_batch_size: int = 8
    gradient_checkpointing: bool = False
    dtype_name: str = "float16"
    quant: str = "none"
    cpu_ple: bool = False

    def __post_init__(self):
        self.candidates = tuple(str(c) for c in self.candidates)
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidates must be unique.")
        self.target_modules = tuple(self.target_modules)
        self.prefix_ids = tuple(tuple(int(i) for i in p) for p in self.prefix_ids)
        self.lora_modules = tuple(str(p) for p in self.lora_modules)
        if int(self.r) <= 0:
            raise ValueError("r must be positive.")
        if not math.isfinite(float(self.lora_alpha)) or float(self.lora_alpha) <= 0:
            raise ValueError("lora_alpha must be positive and finite.")
        if not (0.0 <= float(self.lora_dropout) < 1.0):
            raise ValueError("lora_dropout must be in [0, 1).")
        if int(self.max_len) <= 0:
            raise ValueError("max_len must be positive.")
        if self.prefix_ids and len(self.prefix_ids) != len(self.candidates):
            raise ValueError("prefix_ids must align with candidates.")
        if self.quant not in ("none", "nf4"):
            raise ValueError("quant must be 'none' or 'nf4'.")

    @property
    def lora_scale(self):
        return float(self.lora_alpha) / float(self.r)

    # ``scale`` reads the same value; assignments are funnelled to lora_alpha.
    @property
    def scale(self):
        return self.lora_scale

    def to_dict(self):
        data = asdict(self)
        data["candidates"] = list(self.candidates)
        data["prefix_ids"] = [list(p) for p in self.prefix_ids]
        data["target_modules"] = list(self.target_modules)
        data["lora_modules"] = list(self.lora_modules)
        data["lora_scale"] = self.lora_scale
        return data

    def to_json_dict(self):
        """Flat ``clm_v2_config.json`` payload (spec keys first)."""
        return {
            "format": "ntllm-classlm-v2",
            "backbone_name": self.backbone_name,
            "family": self.family,
            "candidates": list(self.candidates),
            "prefix_template": self.prefix_template,
            "prefix_ids": [list(p) for p in self.prefix_ids],
            "r": int(self.r),
            "lora_alpha": float(self.lora_alpha),
            "lora_scale": self.lora_scale,
            "lora_dropout": float(self.lora_dropout),
            "target_modules": list(self.target_modules),
            "max_len": int(self.max_len),
            "append_eos": bool(self.append_eos),
            "lora_modules": list(self.lora_modules),
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "grad_accum": int(self.grad_accum),
            "lr": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "grad_clip": float(self.grad_clip),
            "seed": int(self.seed),
            "infer_batch_size": int(self.infer_batch_size),
            "gradient_checkpointing": bool(self.gradient_checkpointing),
            "dtype_name": self.dtype_name,
            "quant": self.quant,
            "cpu_ple": bool(self.cpu_ple),
        }

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "config" in data and isinstance(data["config"], dict):
            nested = dict(data["config"])
            for key in ("format", "meta"):
                data.pop(key, None)
            nested.update(data)
            data = nested
        data.pop("format", None)
        data.pop("meta", None)
        data.pop("lora_scale", None)
        data.pop("scale", None)
        if "backbone" in data and "backbone_name" not in data:
            data["backbone_name"] = data.pop("backbone")
        if "authors" in data and not data.get("candidates"):
            data["candidates"] = data.pop("authors")
        else:
            data.pop("authors", None)
        known = {f for f in cls.__dataclass_fields__}
        data = {k: v for k, v in data.items() if k in known}
        return cls(**data)


# --------------------------------------------------------------------------
# Mergeable LoRA linear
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
    if cls is not None and isinstance(mod, cls):
        return True
    # Stub/foreign Linear4bit classes (e.g. test doubles) count as quantized.
    return type(mod).__name__ == "Linear4bit"


def _is_quantized_base(base):
    if type(base).__name__ == "Linear4bit":
        return True
    cls = _linear4bit_cls()
    return cls is not None and isinstance(base, cls)


class MergeableLoRALinear(nn.Module):
    """Frozen linear + fp32 LoRA (``lora_A [r, in]``, ``lora_B [out, r]``).

    Forward is ``base(x) + scale * B @ A @ dropout(x)``.  For unquantized
    ``nn.Linear`` bases, :meth:`merge_lora` folds the delta into the base
    weight computed in fp32 and cast back to the base dtype, and
    :meth:`unmerge_lora` restores the stored fp32 clone of the original
    weight exactly (zero drift across merge/unmerge cycles).  Reversible
    merges store that clone on CPU by default (``keep_orig_on_cpu=True``);
    ``permanent=True`` merges layer-by-layer in place, retains no copy
    (``_orig_weight is None``) and makes :meth:`unmerge_lora` raise.
    While merged the forward is the bare base forward.  Quantized (NF4)
    bases are never merged; their wrapper forward always applies the LoRA delta.
    """

    def __init__(self, base, r=16, lora_alpha=32.0, lora_dropout=0.05,
                 compute_dtype=None, *, config=None, **kwargs):
        super().__init__()
        if config is None and not isinstance(r, (int, np.integer)):
            config = r  # MergeableLoRALinear(base, config) positional form
            r = 16
        if config is not None:
            if isinstance(config, dict):
                r = int(config.get("r", r))
                lora_alpha = float(config.get("lora_alpha", lora_alpha))
                lora_dropout = float(config.get("lora_dropout", lora_dropout))
            else:
                r = int(getattr(config, "r", r))
                lora_alpha = float(getattr(config, "lora_alpha", lora_alpha))
                lora_dropout = float(getattr(config, "lora_dropout", lora_dropout))
        if "alpha" in kwargs:
            lora_alpha = float(kwargs["alpha"])
        if "dropout" in kwargs:
            lora_dropout = float(kwargs["dropout"])
        if kwargs:
            unknown = sorted(set(kwargs) - {"alpha", "dropout"})
            if unknown:
                raise TypeError(f"Unknown MergeableLoRALinear args: {unknown}")
        if not _is_linear_module(base):
            raise TypeError("MergeableLoRALinear wraps an nn.Linear or bnb Linear4bit.")
        if int(r) <= 0:
            raise ValueError("r must be positive.")
        self.base = base
        self.base.requires_grad_(False)
        self.in_features = int(getattr(base, "in_features", base.weight.shape[1]))
        self.out_features = int(getattr(base, "out_features", base.weight.shape[0]))
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.lora_scale = self.lora_alpha / self.r
        self.scaling = self.lora_scale
        self.scale = self.lora_scale
        self.compute_dtype = compute_dtype
        try:
            device = next(base.parameters()).device
        except (StopIteration, AttributeError):
            device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features,
                                               device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.r,
                                               device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.dropout = nn.Dropout(float(lora_dropout))
        self._merged = False
        self._merged_permanent = False
        self.register_buffer("_orig_weight", torch.empty(0, dtype=torch.float32),
                             persistent=False)

    @property
    def merged(self):
        return bool(self.__dict__.get("_merged", False))

    @property
    def merged_permanent(self):
        return bool(self.__dict__.get("_merged_permanent", False))

    @property
    def is_quantized(self):
        return _is_quantized_base(self.base)

    def _current_scale(self):
        # Honour a manually adjusted lora_scale/scale attribute.
        scale = getattr(self, "lora_scale", None)
        if scale is None:
            scale = getattr(self, "scale", None)
        if scale is None:
            scale = self.lora_alpha / self.r
        return float(scale)

    def delta_weight(self):
        """Scaled fp32 delta ``scale * B @ A`` (unscaled if scale is 0)."""
        return self._current_scale() * (self.lora_B.float() @ self.lora_A.float())

    def merge_lora(self, permanent=False, keep_orig_on_cpu=True, **kwargs):
        """Fold LoRA into the base weight in fp32; no-op if merged/quantized.

        ``permanent=True`` merges this one layer in place (single fp32
        temporary, freed immediately), retains no ``_orig_weight``
        (``None``) and marks the merge irreversible -- inference on a
        fresh backbone should use this so merging costs zero extra GPU
        VRAM.  ``permanent=False`` (default) stores an exact fp32 clone
        of the original weight on CPU (``keep_orig_on_cpu=True``, the
        default; CPU RAM is plentiful and fp16/bf16->fp32->original is
        exact, so unmerge has zero drift) for a reversible merge.
        """
        if "permanent_merge" in kwargs:
            permanent = kwargs.pop("permanent_merge")
        if kwargs:
            raise TypeError(f"Unknown merge_lora args: {sorted(kwargs)}")
        if self.is_quantized:
            return False
        if self._merged:
            # A reversible merge can be made permanent by dropping the copy.
            if permanent and not getattr(self, "_merged_permanent", False):
                self._orig_weight = None
                self._merged_permanent = True
                return True
            return False
        weight = self.base.weight
        orig_dtype = weight.dtype
        scale = self._current_scale()
        with torch.no_grad():
            if permanent:
                merged_fp32 = weight.detach().float()
                if scale != 0.0:
                    merged_w = (merged_fp32 + scale * (
                        self.lora_B.float() @ self.lora_A.float())).to(orig_dtype)
                else:
                    merged_w = merged_fp32.to(orig_dtype)
                weight.data.copy_(merged_w.to(weight.device))
                del merged_w, merged_fp32
                self._orig_weight = None
                self._merged_permanent = True
            else:
                orig_fp32 = weight.detach().float().clone()
                if scale != 0.0:
                    merged_w = (orig_fp32 + scale * (
                        self.lora_B.float() @ self.lora_A.float())).to(orig_dtype)
                else:
                    merged_w = orig_fp32.to(orig_dtype)
                weight.data.copy_(merged_w.to(weight.device))
                del merged_w
                if keep_orig_on_cpu:
                    self._orig_weight = orig_fp32.detach().to(
                        device="cpu", dtype=torch.float32).clone()
                else:
                    self._orig_weight = orig_fp32
                self._merged_permanent = False
                del orig_fp32
        self._merged = True
        return True

    # Short alias used by some callers.
    def merge(self, permanent=False, keep_orig_on_cpu=True, **kwargs):
        return self.merge_lora(permanent=permanent,
                               keep_orig_on_cpu=keep_orig_on_cpu, **kwargs)

    def unmerge_lora(self):
        """Restore the exact pre-merge weight; no-op if not merged.

        Raises ``RuntimeError`` after a ``permanent=True`` merge, where
        no original weight was retained.
        """
        if getattr(self, "_merged_permanent", False):
            raise RuntimeError(
                "Cannot unmerge after permanent=True merge: the original "
                "weight was not retained (_orig_weight is None). Reload "
                "the backbone or merge with permanent=False.")
        if not self._merged:
            return False
        weight = self.base.weight
        orig = self._orig_weight
        with torch.no_grad():
            if orig is not None and orig.numel() == weight.numel():
                weight.data.copy_(orig.reshape(weight.shape).to(
                    device=weight.device, dtype=weight.dtype))
            else:
                # Fallback (stored clone unavailable): subtract in fp32.
                restored = (weight.detach().float() - self.delta_weight()).to(weight.dtype)
                weight.data.copy_(restored.to(weight.device))
        self._merged = False
        return True

    def unmerge(self):
        return self.unmerge_lora()

    def forward(self, x):
        out = self.base(x)
        if self._merged or getattr(self, "_merged_permanent", False):
            return out
        dropped = self.dropout(x)
        delta = F.linear(F.linear(dropped, self.lora_A.to(x.dtype)),
                         self.lora_B.to(x.dtype)) * self._current_scale()
        return out + delta


def _collect_mergeable(model):
    """``[(path, module), ...]`` for every MergeableLoRALinear under ``model``."""
    root = model.module if isinstance(model, nn.DataParallel) else model
    if isinstance(root, MergeableLoRALinear):
        return [("", root)]
    found = []
    for path, mod in root.named_modules():
        if isinstance(mod, MergeableLoRALinear):
            found.append((path, mod))
    return found


def merge_classlm_v2_lora(model, permanent=False, keep_orig_on_cpu=True, **kwargs):
    """Merge every MergeableLoRALinear under ``model`` (fp32-exact).

    Layers are merged one at a time.  With ``permanent=True`` no
    original-weight copy is retained on any device; reversible merges
    keep that copy on CPU by default (``keep_orig_on_cpu=True``).
    """
    if "permanent_merge" in kwargs:
        permanent = kwargs.pop("permanent_merge")
    if kwargs:
        raise TypeError(f"Unknown merge_classlm_v2_lora args: {sorted(kwargs)}")
    if isinstance(model, MergeableLoRALinear):
        model.merge_lora(permanent=permanent, keep_orig_on_cpu=keep_orig_on_cpu)
        return model
    modules = model if isinstance(model, (list, tuple)) else [m for _, m in _collect_mergeable(model)]
    for mod in modules:
        mod.merge_lora(permanent=permanent, keep_orig_on_cpu=keep_orig_on_cpu)
    return model


def unmerge_classlm_v2_lora(model):
    """Unmerge every MergeableLoRALinear under ``model`` (exact restore)."""
    if isinstance(model, MergeableLoRALinear):
        model.unmerge_lora()
        return model
    modules = model if isinstance(model, (list, tuple)) else [m for _, m in _collect_mergeable(model)]
    for mod in modules:
        mod.unmerge_lora()
    return model


def merge_lora(model_or_module, permanent=False, keep_orig_on_cpu=True, **kwargs):
    """Alias dispatch: single MergeableLoRALinear, list, or whole model."""
    return merge_classlm_v2_lora(model_or_module, permanent=permanent,
                                  keep_orig_on_cpu=keep_orig_on_cpu, **kwargs)


def unmerge_lora(model_or_module):
    """Alias dispatch: single MergeableLoRALinear, list, or whole model."""
    return unmerge_classlm_v2_lora(model_or_module)


def inject_mergeable_lora(backbone, config=None, *, r=16, lora_alpha=32.0,
                          lora_dropout=0.05, target_modules=TARGET_MODULES,
                          compute_dtype=None):
    """Wrap target language-layer linears of ``backbone`` in place.

    Multimodal towers (vision/audio subtrees) are skipped.  Returns the list
    of wrapped modules in discovery order.  When ``config`` is given its
    ``lora_modules`` paths are updated to the wrapped module paths relative
    to ``backbone``.
    """
    if config is not None and not isinstance(config, dict):
        r = int(getattr(config, "r", r))
        lora_alpha = float(getattr(config, "lora_alpha", lora_alpha))
        lora_dropout = float(getattr(config, "lora_dropout", lora_dropout))
        target_modules = tuple(getattr(config, "target_modules", target_modules))
    elif isinstance(config, dict):
        r = int(config.get("r", r))
        lora_alpha = float(config.get("lora_alpha", lora_alpha))
        lora_dropout = float(config.get("lora_dropout", lora_dropout))
        target_modules = tuple(config.get("target_modules", target_modules))
    targets = set(target_modules)
    wrapped, paths = [], []

    def walk(module, prefix):
        for name, child in list(module.named_children()):
            if name in _SKIP_MULTIMODAL:
                continue
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, MergeableLoRALinear):
                wrapped.append(child)
                paths.append(path)
            elif _is_linear_module(child) and name in targets:
                mod = MergeableLoRALinear(child, r=r, lora_alpha=lora_alpha,
                                          lora_dropout=lora_dropout,
                                          compute_dtype=compute_dtype)
                setattr(module, name, mod)
                wrapped.append(mod)
                paths.append(path)
            else:
                walk(child, path)

    walk(backbone, "")
    if not wrapped:
        raise ValueError(f"No target modules {sorted(targets)} found in backbone.")
    if config is not None and not isinstance(config, dict):
        try:
            config.lora_modules = tuple(paths)
        except Exception:
            pass
    return wrapped


# Friendly aliases.
inject_classlm_v2_lora = inject_mergeable_lora
inject_lora = inject_mergeable_lora


# --------------------------------------------------------------------------
# Backbone loading (Qwen3 + Gemma-4, CPU PLE pattern from train_family_clm)
# --------------------------------------------------------------------------

def _ple_cpu_wanted(cpu_ple, device, dtype):
    """CPU ``embed_tokens_per_layer`` (Gemma-4 PLE) decision.

    True when explicitly requested (``--cpu-ple`` / ``NTLLM_PLE_CPU=1``), or
    automatically on CUDA GPUs under 24 GiB (the train_family_clm pattern;
    this covers FP16 on <=16 GiB T4s), unless disabled via env ``0``.
    """
    env = os.environ.get("NTLLM_PLE_CPU", "auto").strip().lower()
    if cpu_ple or env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    if device.type != "cuda":
        return False
    try:
        return (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) < 24.0
    except Exception:
        return False


def _text_language_model(backbone):
    text_lm = getattr(getattr(backbone, "model", None), "language_model", None) \
        or getattr(backbone, "language_model", None)
    if text_lm is None and hasattr(backbone, "embed_tokens_per_layer"):
        text_lm = backbone
    return text_lm


def _load_backbone(backbone_name, *, device, dtype_name, quant,
                   local_files_only, cpu_ple):
    """Load a frozen HF backbone; returns (backbone, device, dtype, ple_on_cpu)."""
    from transformers import AutoModelForCausalLM
    if quant not in ("none", "nf4"):
        raise ValueError("quant must be 'none' or 'nf4'.")
    dev = resolve_device(device)
    dtype = getattr(torch, dtype_name) if isinstance(dtype_name, str) else dtype_name
    compute_dtype = dtype
    if dev.type == "cpu" and compute_dtype == torch.bfloat16:
        print("[classlm_v2] CPU device: using float32 backbone instead of bfloat16.",
              flush=True)
        dtype = compute_dtype = torch.float32
    load_kwargs = {"attn_implementation": "sdpa",
                   "local_files_only": local_files_only}
    ple_on_cpu = False
    if quant == "nf4":
        if dev.type != "cuda":
            raise ValueError("--quant nf4 requires a CUDA device.")
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
        load_kwargs["device_map"] = {"": dev}
        try:
            from transformers import AutoConfig
            cfg_pre = AutoConfig.from_pretrained(backbone_name,
                                                 local_files_only=local_files_only)
            tcfg = getattr(cfg_pre, "text_config", None)
            if tcfg is not None and getattr(tcfg, "hidden_size_per_layer_input", 0) \
                    and _ple_cpu_wanted(cpu_ple, dev, compute_dtype):
                ple_on_cpu = True
                load_kwargs["device_map"] = {
                    "": dev,
                    "model.language_model.embed_tokens_per_layer": "cpu",
                }
        except Exception:
            pass
    else:
        load_kwargs["dtype"] = dtype
        # Gemma-4-E4B: strip vision/audio config BEFORE loading and (when
        # wanted) stream embed_tokens_per_layer on CPU -- the exact pattern
        # from train_family_clm commit 21e3160.
        try:
            from transformers import AutoConfig
            cfg_pre = AutoConfig.from_pretrained(backbone_name,
                                                 local_files_only=local_files_only)
            tcfg = getattr(cfg_pre, "text_config", None)
            if tcfg is not None and (getattr(cfg_pre, "audio_config", None) is not None
                                     or getattr(cfg_pre, "vision_config", None) is not None):
                cfg_pre.audio_config = None
                cfg_pre.vision_config = None
                load_kwargs["config"] = cfg_pre
                if getattr(tcfg, "hidden_size_per_layer_input", 0) \
                        and _ple_cpu_wanted(cpu_ple, dev, dtype):
                    ple_on_cpu = True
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
                backbone = AutoModelForImageTextToText.from_pretrained(
                    backbone_name, **load_kwargs)
            except Exception:
                from transformers import AutoModel
                backbone = AutoModel.from_pretrained(backbone_name, **load_kwargs)
    except TypeError:
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(backbone_name, **load_kwargs)
    # Drop unused multimodal towers before LoRA injection.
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
    text_lm = _text_language_model(backbone)
    if text_lm is not None and hasattr(text_lm, "config"):
        try:
            text_lm.config._attn_implementation = "sdpa"
        except Exception:
            pass
    if dropped_mm and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return backbone, dev, compute_dtype, ple_on_cpu


def _keep_ple_on_cpu(model, backbone, dev):
    """Keep Gemma-4 ``embed_tokens_per_layer`` on CPU (family-clm pattern).

    Swaps the module for Identity during ``model.to(dev)`` so the 5.8 GB
    per-layer embedding is not moved to the GPU, then restores it on CPU
    after removing accelerate dispatch hooks.  Forward passes compute the
    per-layer inputs explicitly (see ``ClassLMv2._call_backbone``).
    """
    text_lm = _text_language_model(backbone)
    ple_mod = getattr(text_lm, "embed_tokens_per_layer", None) if text_lm is not None else None
    if ple_mod is None or dev.type != "cuda":
        model.to(dev)
        return False
    try:
        from accelerate.hooks import remove_hook_from_module
        if hasattr(ple_mod, "_hf_hook") and hasattr(ple_mod._hf_hook, "execution_device"):
            ple_mod._hf_hook.execution_device = torch.device("cpu")
        remove_hook_from_module(backbone, recurse=True)
    except Exception:
        pass
    if getattr(ple_mod, "weight", None) is not None \
            and ple_mod.weight.device.type == "meta":
        raise RuntimeError("embed_tokens_per_layer remained on meta device after hook removal")
    text_lm.embed_tokens_per_layer = nn.Identity()
    model.to(dev)
    _keep_ple_on_cpu_install(text_lm, ple_mod)
    print("[classlm_v2] Gemma-4 embed_tokens_per_layer kept on CPU (bridge)", flush=True)
    return True


# --------------------------------------------------------------------------
# ClassLMv2 wrapper
# --------------------------------------------------------------------------

class _CpuPleBridge(nn.Module):
    """Wraps a CPU-resident Gemma-4 ``embed_tokens_per_layer`` so native HF
    forward passes work bit-exactly across all ``transformers`` versions."""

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


def _extract_logits(out):
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    if isinstance(out, dict):
        return out["logits"]
    return out


class ClassLMv2(nn.Module):
    """Frozen causal LM + mergeable LoRA; scores passages under text prefixes."""

    def __init__(self, backbone, config: ClassLMv2Config, compute_dtype=None):
        super().__init__()
        self.config = config
        self.candidates = list(config.candidates)
        self.backbone = backbone
        self.compute_dtype = compute_dtype
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        existing = [m for _, m in _collect_mergeable(backbone)]
        if not existing:
            inject_mergeable_lora(backbone, config, compute_dtype=compute_dtype)
        # Record module paths relative to this wrapper (``backbone.…``).
        paths = tuple(p for p, _ in self._scan_lora())
        if paths:
            config.lora_modules = paths

    def _scan_lora(self):
        return [(p, m) for p, m in self.named_modules()
                if isinstance(m, MergeableLoRALinear)]

    @property
    def lora_modules(self):
        return [m for _, m in self._scan_lora()]

    @property
    def lora_module_paths(self):
        return [p for p, _ in self._scan_lora()]

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _call_backbone(self, input_ids, attention_mask=None):
        backbone = self.backbone
        fwd_kwargs = {"use_cache": False}
        if attention_mask is not None:
            fwd_kwargs["attention_mask"] = attention_mask
        # Gemma-4 PLE: if embed_tokens_per_layer is on CPU and not yet bridged,
        # wrap it transparently so native HF forward handles both 1-arg and
        # 2-arg get_per_layer_inputs across transformers versions.
        text_lm = _text_language_model(backbone)
        if text_lm is not None and getattr(getattr(text_lm, "config", None),
                                           "hidden_size_per_layer_input", 0):
            ple_mod = getattr(text_lm, "embed_tokens_per_layer", None)
            ple_w = getattr(ple_mod, "weight", None)
            if ple_mod is not None and not isinstance(ple_mod, _CpuPleBridge) \
                    and ple_w is not None and ple_w.device.type == "cpu":
                _keep_ple_on_cpu_install(text_lm, ple_mod)
        try:
            out = backbone(input_ids=input_ids, **fwd_kwargs)
        except TypeError:
            out = backbone(input_ids, attention_mask)
        return _extract_logits(out)

    def forward_logits(self, input_ids, attention_mask=None):
        """Logits aligned to ``input_ids`` (position t predicts token t+1)."""
        return self._call_backbone(input_ids, attention_mask)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None,
                **kwargs):
        if inputs_embeds is not None and input_ids is None:
            out = self.backbone(inputs_embeds=inputs_embeds,
                                attention_mask=attention_mask, use_cache=False)
            return _extract_logits(out)
        if input_ids is None:
            raise ValueError("ClassLMv2 forward needs input_ids or inputs_embeds.")
        return self.forward_logits(input_ids, attention_mask)


# Backwards-/family-style aliases.
ClassLMV2 = ClassLMv2
ClassLMModel = ClassLMv2


def build_classlm_v2(backbone_name, candidates=(), *, device="auto",
                     dtype_name="float16", quant="none", family=None,
                     gradient_checkpointing=False, local_files_only=False,
                     cpu_ple=False, prefix_template=DEFAULT_PREFIX_TEMPLATE,
                     prefix_ids=None, **overrides):
    """Load a backbone, inject mergeable LoRA, and wrap it in ``ClassLMv2``.

    Supports Qwen3 (``--dtype float16|bfloat16`` or ``quant="nf4"``) and
    Gemma-4-E4B (vision/audio stripped before load; PLE kept on CPU when
    ``cpu_ple`` or FP16 on a small GPU).  LoRA geometry / training fields
    are accepted via ``overrides`` (``r``, ``lora_alpha``, ``lora_dropout``,
    ``target_modules``, ``max_len``, ``append_eos``, ``epochs``, …).
    """
    candidates = tuple(candidates)
    if family is None and candidates:
        for name, preset in FAMILIES.items():
            if tuple(preset) == candidates:
                family = name
                break
    known = set(ClassLMv2Config.__dataclass_fields__)
    config_kwargs = {k: v for k, v in overrides.items() if k in known}
    config = ClassLMv2Config(
        backbone_name=backbone_name, family=family, candidates=candidates,
        prefix_template=prefix_template,
        prefix_ids=tuple(tuple(p) for p in prefix_ids) if prefix_ids else (),
        gradient_checkpointing=bool(gradient_checkpointing),
        cpu_ple=bool(cpu_ple), dtype_name=str(dtype_name), quant=quant,
        **config_kwargs)
    backbone, dev, compute_dtype, ple_mapped_cpu = _load_backbone(
        backbone_name, device=device, dtype_name=dtype_name, quant=quant,
        local_files_only=local_files_only, cpu_ple=cpu_ple)
    model = ClassLMv2(backbone, config, compute_dtype=compute_dtype)
    if gradient_checkpointing:
        try:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            backbone.gradient_checkpointing_enable()
        try:
            backbone.enable_input_require_grads()
        except Exception:
            pass
    text_lm = _text_language_model(backbone)
    has_ple = text_lm is not None and getattr(text_lm, "embed_tokens_per_layer", None) is not None
    if quant != "nf4" and has_ple and _ple_cpu_wanted(cpu_ple, dev, compute_dtype):
        _keep_ple_on_cpu(model, backbone, dev)
    elif ple_mapped_cpu and quant == "nf4":
        pass  # device_map already placed PLE on CPU; do not .to(dev) it back
    else:
        model.to(dev)
    return model


build_family_classlm_v2 = build_classlm_v2


# --------------------------------------------------------------------------
# Save / load adapters
# --------------------------------------------------------------------------

def _unwrap(model):
    mod = model
    while hasattr(mod, "module"):
        mod = mod.module
    return mod


def _lora_key(path, suffix):
    return f"{path}.{suffix}" if path else suffix


def _adapter_state(model):
    state = {}
    for path, mod in _collect_mergeable(_unwrap(model)):
        state[_lora_key(path, "lora_A")] = mod.lora_A.detach().cpu().clone().contiguous()
        state[_lora_key(path, "lora_B")] = mod.lora_B.detach().cpu().clone().contiguous()
    return state


def save_classlm_v2_adapter(model, output_dir, config=None, meta=None):
    """Write ``clm_v2_adapter.safetensors`` + ``clm_v2_config.json``."""
    from safetensors.torch import save_file
    model = _unwrap(model)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if config is None:
        config = getattr(model, "config", None)
    paths = [p for p, _ in _collect_mergeable(model)]
    # Paths relative to a ClassLMv2 wrapper keep the ``backbone.`` prefix;
    # load_classlm_v2_weights normalises either form.
    state = {}
    for path, mod in _collect_mergeable(model):
        state[_lora_key(path, "lora_A")] = mod.lora_A.detach().cpu().clone().contiguous()
        state[_lora_key(path, "lora_B")] = mod.lora_B.detach().cpu().clone().contiguous()
    save_file(state, str(output_dir / ADAPTER_FILENAME))
    if config is not None:
        config.lora_modules = tuple(paths)
        payload = config.to_json_dict()
    else:
        payload = {"format": "ntllm-classlm-v2",
                   "backbone_name": getattr(model, "backbone_name", None),
                   "candidates": list(getattr(model, "candidates", [])),
                   "prefix_template": DEFAULT_PREFIX_TEMPLATE,
                   "prefix_ids": [], "r": 16, "lora_alpha": 32.0,
                   "lora_scale": 2.0, "target_modules": list(TARGET_MODULES),
                   "max_len": 384, "append_eos": False,
                   "lora_modules": list(paths)}
    if meta:
        payload["meta"] = meta
    (output_dir / CONFIG_FILENAME).write_text(
        json.dumps(payload, indent=2, default=str) + "\n")
    return output_dir


save_adapter = save_classlm_v2_adapter
save_classlm_v2 = save_classlm_v2_adapter


def _resolve_adapter_files(adapter_dir):
    adapter_dir = Path(adapter_dir)
    if adapter_dir.is_file():
        # A direct .safetensors path: config sits next to it.
        return adapter_dir, adapter_dir.parent / CONFIG_FILENAME
    return adapter_dir / ADAPTER_FILENAME, adapter_dir / CONFIG_FILENAME


def load_classlm_v2_weights(model, adapter_dir):
    """Load LoRA A/B weights from a saved v2 adapter into ``model`` (strict)."""
    from safetensors.torch import load_file
    adapter_file, _ = _resolve_adapter_files(adapter_dir)
    if not adapter_file.is_file():
        raise FileNotFoundError(f"No {ADAPTER_FILENAME} in {adapter_dir}")
    weights = load_file(str(adapter_file))
    model = _unwrap(model)
    expected = {}
    for path, mod in _collect_mergeable(model):
        expected[_lora_key(path, "lora_A")] = mod.lora_A
        expected[_lora_key(path, "lora_B")] = mod.lora_B

    def candidates_for(key):
        outs = [key]
        if key.startswith("backbone."):
            outs.append(key[len("backbone."):])
        else:
            outs.append(f"backbone.{key}")
        return outs

    loaded = {}
    used_expected = set()
    for key, value in weights.items():
        target = next((c for c in candidates_for(key) if c in expected), None)
        if target is None:
            raise ValueError(f"Adapter key {key!r} matches no LoRA module; "
                             f"expected keys e.g. {sorted(expected)[:4]}")
        if tuple(expected[target].shape) != tuple(value.shape):
            raise ValueError(f"Adapter key {key!r} shape {tuple(value.shape)} "
                             f"!= model {tuple(expected[target].shape)}")
        loaded[target] = value
        used_expected.add(target)
    missing = sorted(set(expected) - used_expected)
    if missing:
        raise ValueError(f"Adapter is missing LoRA keys: {missing}")
    with torch.no_grad():
        for key, param in expected.items():
            param.data.copy_(loaded[key].to(device=param.device, dtype=param.dtype))
    return model


load_adapter_weights = load_classlm_v2_weights


def load_classlm_v2(adapter_dir, backbone_name=None, device="auto",
                    dtype_name=None, quant=None, local_files_only=True,
                    merge=True, cpu_ple=False, permanent=True,
                    keep_orig_on_cpu=True, **kwargs):
    """Rebuild a ``ClassLMv2`` from a v2 adapter dir; returns ``(model, config)``.

    The LoRA weights are loaded strictly, then merged into the backbone
    (fp32-exact) when ``merge`` and the backbone is unquantized, so inference
    on FP16 T4s runs the bare backbone.  Each call builds a fresh backbone
    and never unmerges it, so merging is ``permanent=True`` by default
    (zero extra GPU VRAM); pass ``permanent=False`` for a reversible merge
    (original weights kept on CPU unless ``keep_orig_on_cpu=False``).
    ``dtype_name``/``quant`` fall back
    to the values stored in the adapter config (``float16``/``none`` when
    absent) unless explicitly supplied.
    """
    if "permanent_merge" in kwargs:
        permanent = kwargs.pop("permanent_merge")
    adapter_dir = Path(adapter_dir)
    _, config_file = _resolve_adapter_files(adapter_dir)
    if not config_file.is_file():
        raise FileNotFoundError(f"No {CONFIG_FILENAME} in {adapter_dir}")
    payload = json.loads(config_file.read_text())
    if payload.get("format") != "ntllm-classlm-v2":
        raise ValueError("Unrecognized ClassLM v2 adapter format.")
    config = ClassLMv2Config.from_dict(payload)
    if dtype_name is None:
        dtype_name = config.dtype_name or "float16"
    if quant is None:
        quant = config.quant or "none"
    name = backbone_name or config.backbone_name
    model = build_classlm_v2(
        name, config.candidates, device=device, dtype_name=dtype_name,
        quant=quant, family=config.family,
        prefix_template=config.prefix_template,
        prefix_ids=config.prefix_ids,
        local_files_only=local_files_only, cpu_ple=bool(cpu_ple or config.cpu_ple),
        r=config.r, lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout, target_modules=config.target_modules,
        max_len=config.max_len, append_eos=config.append_eos,
        epochs=config.epochs, batch_size=config.batch_size,
        grad_accum=config.grad_accum, lr=config.lr,
        weight_decay=config.weight_decay, grad_clip=config.grad_clip,
        seed=config.seed, infer_batch_size=config.infer_batch_size)
    # The saved config (incl. prefix_ids/lora_modules) is authoritative.
    model.config = config
    model.candidates = list(config.candidates)
    load_classlm_v2_weights(model, adapter_dir)
    model.eval()
    if merge and quant != "nf4":
        merge_classlm_v2_lora(model, permanent=permanent,
                              keep_orig_on_cpu=keep_orig_on_cpu)
    return model, config


load_family_classlm_v2 = load_classlm_v2


# --------------------------------------------------------------------------
# Tokenization: prefixes, bodies, EOS rule, labels/loss positions
# --------------------------------------------------------------------------

def _extract_ids(out, n_expected):
    if isinstance(out, dict):
        out = out.get("input_ids", out)
    if isinstance(out, (list, tuple)):
        if len(out) == n_expected and all(
                isinstance(x, (list, tuple)) for x in out):
            return [list(map(int, x)) for x in out]
        if n_expected == 1 and all(isinstance(x, (int, np.integer)) for x in out):
            return [list(map(int, out))]
    if isinstance(out, (int, np.integer)):
        return [[int(out)]]
    raise ValueError(f"Cannot extract token ids from {type(out).__name__}.")


def _encode_single(tokenizer, text):
    if hasattr(tokenizer, "encode"):
        try:
            return list(map(int, tokenizer.encode(text, add_special_tokens=False)))
        except TypeError:
            return list(map(int, tokenizer.encode(text)))
    if callable(tokenizer):
        try:
            out = tokenizer(text, add_special_tokens=False)
        except TypeError:
            out = tokenizer(text)
        return _extract_ids(out, 1)[0]
    raise TypeError("Tokenizer needs an .encode method or __call__.")


def _encode_batch(tokenizer, texts):
    texts = list(texts)
    if not texts:
        return []
    if callable(tokenizer):
        try:
            out = tokenizer(texts, add_special_tokens=False)
            return _extract_ids(out, len(texts))
        except Exception:
            pass
    return [_encode_single(tokenizer, t) for t in texts]


def encode_prefixes(tokenizer, candidates, prefix_template=DEFAULT_PREFIX_TEMPLATE):
    """Token id lists for ``prefix_template.format(author=c)`` per candidate."""
    prefixes = [prefix_template.format(author=c) for c in candidates]
    return _encode_batch(tokenizer, prefixes)


def make_body_ids(raw_ids, max_len, eos_id=None, append_eos=False):
    """Truncate to ``max_len``; append EOS only if ``len(raw) < max_len``.

    EOS is never appended after mid-sentence truncation (that would teach
    the model that truncated passages end sentences).
    """
    raw = [int(i) for i in raw_ids]
    if append_eos:
        if eos_id is None:
            raise ValueError("append_eos requires an eos_id.")
        if len(raw) < int(max_len):
            return raw + [int(eos_id)]
        return raw[:int(max_len)]
    return raw[:int(max_len)]


def encode_body_ids(tokenizer, text, max_len=384, eos_id=None, append_eos=False):
    return make_body_ids(_encode_single(tokenizer, str(text)), max_len,
                         eos_id=eos_id, append_eos=append_eos)


def tokenize_bodies(tokenizer, texts, max_len=384, eos_id=None, append_eos=False):
    """Encode texts to truncated body id lists (EOS rule per ``make_body_ids``)."""
    texts = [str(t) for t in texts]
    out = []
    for s in range(0, len(texts), 1024):
        chunk = texts[s:s + 1024]
        for raw in _encode_batch(tokenizer, chunk):
            out.append(make_body_ids(raw, max_len, eos_id=eos_id,
                                     append_eos=append_eos))
    return out


tokenize_frame_v2 = tokenize_bodies
tokenize_frame = tokenize_bodies


def sequence_and_labels(prefix_ids, body_ids):
    """``(input_ids, labels)`` with labels masked (-100) on every prefix token.

    ``labels[P:] == body_ids``; under the standard causal shift the first
    body token is predicted from logit position ``P-1`` (the final ``\\n``),
    so it is included in the loss while no prefix token ever is.
    """
    prefix_ids = [int(i) for i in prefix_ids]
    body_ids = [int(i) for i in body_ids]
    input_ids = prefix_ids + body_ids
    labels = [-100] * len(prefix_ids) + body_ids
    return input_ids, labels


build_sequence_and_labels = sequence_and_labels


def body_loss_positions(prefix_len, body_len):
    """(logit_positions, target_positions) predicting each body token."""
    prefix_len, body_len = int(prefix_len), int(body_len)
    if body_len <= 0:
        return [], []
    if prefix_len <= 0:
        # No context token precedes body[0]; it cannot be predicted.
        return list(range(body_len - 1)), list(range(1, body_len))
    return (list(range(prefix_len - 1, prefix_len + body_len - 1)),
            list(range(prefix_len, prefix_len + body_len)))


def _eos_id_from(tokenizer, config=None):
    for source in (tokenizer,):
        if source is not None and getattr(source, "eos_token_id", None) is not None:
            return int(source.eos_token_id)
    if isinstance(config, dict):
        return config.get("eos_id")
    return getattr(config, "eos_id", None)


def _pad_id_from(tokenizer, config=None):
    if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None:
        return int(tokenizer.pad_token_id)
    eos = _eos_id_from(tokenizer, config)
    return int(eos) if eos is not None else 0


def _load_tokenizer(backbone_name, local_files_only=False):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        backbone_name, local_files_only=local_files_only)
    if getattr(tokenizer, "pad_token_id", None) is None:
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except Exception:
            pass
    return tokenizer


# --------------------------------------------------------------------------
# Data loading, source/sample-weight columns
# --------------------------------------------------------------------------

def load_frame(path, candidates=None):
    """Load a passages CSV/parquet; optionally keep only ``candidates`` rows.

    Raw text is preserved.  ``id``/``prompt_id``/``model`` are cleaned to
    strings (missing fall back to ``row_{i}`` / ``id``); arbitrary extra
    columns (``source``-like, ``sample_weight``, …) are preserved.
    """
    import pandas as pd
    if str(path).lower().endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, dtype={"id": str, "prompt_id": str,
                                         "model": str})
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
        # External pools often name the prompt group differently.
        prompt_fallback = next(
            (c for c in ("prompt_group", "prompt_canon", "prompt")
             if c in frame.columns), None)
        frame["prompt_id"] = frame[prompt_fallback] if prompt_fallback else frame["id"]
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


def _prompt_values(frame):
    for col in ("prompt_id", "prompt_group", "prompt_canon", "prompt", "id"):
        if col in frame.columns:
            return frame[col].fillna("").astype(str).str.strip().to_numpy(dtype=object)
    return np.array([str(i) for i in range(len(frame))], dtype=object)


def _source_values(frame, source_col=None):
    if source_col is not None:
        col = source_col
    else:
        col = next((c for c in _SOURCE_COLUMNS if c in frame.columns), None)
    n = len(frame)
    if col is None or col not in frame.columns:
        return np.array([""] * n, dtype=object), None
    values = frame[col].fillna("").astype(str).str.strip().to_numpy(dtype=object)
    return values, col


def _sample_weight_values(frame):
    col = next((c for c in _SAMPLE_WEIGHT_COLUMNS if c in frame.columns), None)
    if col is None:
        return None, None
    import pandas as pd
    values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
    return values, col


def normalize_text(text):
    """Whitespace/case-normalised text key for overlap exclusion."""
    return " ".join(str(text).split()).casefold()


def _coerce_prompt_set(obj, frame_col="prompt_id"):
    if obj is None:
        return set()
    if hasattr(obj, "columns"):  # a DataFrame
        col = frame_col if frame_col in obj.columns else "id"
        return {str(x).strip() for x in obj[col].astype(str).tolist()}
    return {str(x).strip() for x in obj}


def _coerce_text_set(obj):
    if obj is None:
        return set()
    if hasattr(obj, "columns"):  # a DataFrame
        if "text" in obj.columns:
            return {normalize_text(t) for t in obj["text"].fillna("").astype(str)}
        return set()
    return {normalize_text(t) for t in obj}


# --------------------------------------------------------------------------
# Row weights: class balance x clipped propensity x source balance
# --------------------------------------------------------------------------

def compute_row_weights(frame, candidates=None, *, use_sample_weight=True,
                        source_balance=False, min_source_classes=None,
                        class_balanced=True):
    """Per-row training weights ``w_i`` and an info dict.

    ``w = class_factor * sample_factor * source_factor`` where

    * ``class_factor(c) = N / (|present classes| * count_c)`` (1 if disabled);
    * ``sample_factor = clip(sqrt(sample_weight), 0.5, 2.0)`` when a
      ``sample_weight`` (or ``match_weight``) column is present and
      ``use_sample_weight`` (non-finite/non-positive values -> factor 1);
    * source factor (only with ``source_balance``): sources with fewer
      than ``min_source_classes`` present candidate classes (default 2)
      are dropped (weight 0); otherwise each ``(source, class)`` cell gets
      ``total_s / (|C_s| * count_sc)`` -- equalising ``P(c|s)`` across the
      classes present in the source -- capped to ``[0.25, 4.0]``.  A kept
      single-class source (only possible with ``min_source_classes=1``)
      is additionally downweighted by 0.5.
    """
    n = len(frame)
    models = frame["model"].astype(str).to_numpy() if "model" in frame.columns \
        else np.array([""] * n, dtype=object)
    if candidates is None:
        present = sorted({m for m in models.tolist() if m})
    else:
        present = [c for c in candidates if (models == c).any()]
    weights = np.ones(n, dtype=np.float64)
    info = {"n_rows": int(n), "present_classes": list(present),
            "class_counts": {}, "sample_weight_col": None,
            "source_balance": bool(source_balance),
            "min_source_classes": min_source_classes,
            "dropped_sources": [], "source_classes": {}}
    if n == 0:
        return weights, info
    if class_balanced and present:
        class_factor = {}
        for c in present:
            count = int((models == c).sum())
            info["class_counts"][c] = count
            class_factor[c] = n / (len(present) * count) if count else 1.0
        for i, m in enumerate(models):
            weights[i] *= class_factor.get(m, 1.0)
        info["class_factor"] = class_factor
    sample_values, sample_col = _sample_weight_values(frame)
    info["sample_weight_col"] = sample_col
    if use_sample_weight and sample_values is not None:
        clipped = np.where(np.isfinite(sample_values) & (sample_values > 0),
                           np.clip(np.sqrt(np.maximum(sample_values, 0.0)), 0.5, 2.0),
                           1.0)
        weights = weights * clipped
        info["sample_factor_min"] = float(clipped.min()) if n else 1.0
        info["sample_factor_max"] = float(clipped.max()) if n else 1.0
    if source_balance:
        if min_source_classes is None:
            min_source_classes = 2
        info["min_source_classes"] = int(min_source_classes)
        sources, source_col = _source_values(frame)
        info["source_col"] = source_col
        class_set = set(present) if present else set(models.tolist())
        by_source = {}
        for i, s in enumerate(sources):
            by_source.setdefault(str(s), []).append(i)
        source_factor = np.ones(n, dtype=np.float64)
        for s, idxs in by_source.items():
            classes_s = sorted({models[i] for i in idxs if models[i] in class_set})
            info["source_classes"][s] = classes_s
            if len(classes_s) < int(min_source_classes):
                info["dropped_sources"].append(s)
                for i in idxs:
                    source_factor[i] = 0.0
                continue
            cell = {}
            for i in idxs:
                cell[models[i]] = cell.get(models[i], 0) + 1
            total_s = len(idxs)
            n_classes_s = max(1, len(classes_s))
            for i in idxs:
                raw = total_s / (n_classes_s * max(1, cell.get(models[i], 1)))
                if len(classes_s) == 1:
                    raw *= 0.5  # source lacks any sibling: downweight
                source_factor[i] = float(np.clip(raw, 0.25, 4.0))
        weights = weights * source_factor
        info["n_dropped_rows"] = int((source_factor == 0).sum())
    return weights.astype(np.float64), info


compute_training_weights = compute_row_weights
compute_sample_weights = compute_row_weights
row_weights = compute_row_weights


def apply_source_balance_filter(frame, candidates, min_source_classes=2):
    """Drop rows from sources with < ``min_source_classes`` candidate classes."""
    models = frame["model"].astype(str).to_numpy()
    sources, _ = _source_values(frame)
    class_set = set(candidates)
    by_source = {}
    for i, s in enumerate(sources):
        by_source.setdefault(str(s), set()).add(models[i])
    kept_sources = {s for s, cls in by_source.items()
                    if len(cls & class_set) >= int(min_source_classes)}
    dropped = sorted(set(by_source) - kept_sources)
    keep_mask = np.array([str(s) in kept_sources for s in sources], dtype=bool)
    out = frame.iloc[np.flatnonzero(keep_mask)].reset_index(drop=True)
    info = {"dropped_sources": dropped,
            "kept_sources": sorted(kept_sources),
            "source_classes": {s: sorted(c & class_set)
                               for s, c in by_source.items()},
            "min_source_classes": int(min_source_classes),
            "n_rows_before": int(len(frame)), "n_rows_after": int(len(out))}
    return out, info


def subsample_balanced(frame, candidates, max_rows, seed=0,
                       prioritize_panels=True):
    """Balanced subsample to ``max_rows`` (whole prompt panels taken first).

    Panels are same-``prompt_id`` groups; multi-class panels (and, among
    them, panels from multi-class sources) are taken first when they fit
    the per-author quotas, then per-author rows fill the remainder.
    Original row order is preserved.
    """
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    candidates = list(candidates)
    rng = np.random.default_rng(seed)
    quotas = {c: max_rows // len(candidates) for c in candidates}
    for c in candidates[:max_rows % len(candidates)]:
        quotas[c] += 1
    models = frame["model"].astype(str).tolist()
    sources, _ = _source_values(frame)
    source_classes = {}
    for s, m in zip(sources.tolist(), models):
        source_classes.setdefault(str(s), set()).add(m)
    by_prompt = {}
    for i, prompt in enumerate(frame["prompt_id"].astype(str).tolist()):
        by_prompt.setdefault(prompt, []).append(i)
    panels = []
    for rows in by_prompt.values():
        distinct = {models[i] for i in rows}
        if len(distinct) >= 2:
            panel_source = str(sources[rows[0]])
            multi_source = len(source_classes.get(panel_source, set())
                               & set(candidates)) >= 2
            panels.append((rows, len(distinct & set(candidates)), multi_source))
    if panels:
        order = rng.permutation(len(panels))
        panels = [panels[int(j)] for j in order]
        if prioritize_panels:
            # Stable sort: multi-class panels from multi-class sources first.
            panels.sort(key=lambda t: (t[2], t[1]), reverse=True)
    selected, selected_set = [], set()
    counts = {c: 0 for c in candidates}

    def take(i):
        selected.append(i)
        selected_set.add(i)
        counts[models[i]] = counts.get(models[i], 0) + 1

    for rows, _nd, _ms in panels:
        need = {}
        for i in rows:
            need[models[i]] = need.get(models[i], 0) + 1
        if all(counts.get(c, 0) + k <= quotas.get(c, 0) for c, k in need.items()):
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
    while len(selected) < max_rows:
        progressed = False
        for c in candidates:
            if queues[c] and len(selected) < max_rows:
                take(queues[c].pop(0))
                progressed = True
        if not progressed:
            break
    out = frame.iloc[sorted(selected_set)].reset_index(drop=True)
    print(f"[classlm_v2] --max-rows={max_rows}: subsampled {len(frame)} -> "
          f"{len(out)} rows counts={out['model'].value_counts().to_dict()}",
          flush=True)
    return out


_subsample_balanced = subsample_balanced


# --------------------------------------------------------------------------
# Pre-split external holdout (zero leakage by construction)
# --------------------------------------------------------------------------

def split_external_holdout(frame, max_rows=5000, seed=0, *,
                           exclude_prompt_ids=None, exclude_texts=None,
                           official_frame=None, exclude_frame=None,
                           candidates=None, source_col=None,
                           min_source_classes=2):
    """Split whole prompt groups into a stratified external holdout.

    Returns ``(train_frame, holdout_frame, manifest)``.  Prompt groups are
    never split across the two frames.  When any source contains at least
    ``min_source_classes`` candidate classes the holdout is drawn only from
    such multi-class sources (round-robin across sources, so every
    multi-class source is represented); otherwise it falls back to all
    sources.  Rows whose prompt or normalised text appears in the
    exclusion sets (e.g. the official ``train.csv``) are dropped from both
    frames, and any remaining train row whose text collides with a holdout
    text is dropped, guaranteeing zero overlapping ``prompt_id``s and zero
    overlapping texts between train and holdout.
    """
    import pandas as pd
    max_rows = int(max_rows)
    if max_rows < 0:
        raise ValueError("max_rows must be >= 0 (0 disables the holdout).")
    frame = frame.reset_index(drop=True)
    manifest = {"max_rows": max_rows, "seed": int(seed),
                "min_source_classes": int(min_source_classes),
                "n_pool_rows": int(len(frame)),
                "n_train_rows": 0, "n_holdout_rows": 0,
                "n_holdout_prompts": 0, "holdout_prompt_ids": [],
                "holdout_ids": [], "source_counts": {}, "class_counts": {},
                "eligible_sources": [], "dropped_sources": [],
                "n_excluded_rows": 0, "n_train_text_overlap_dropped": 0,
                "fallback_all_sources": False}
    if len(frame) == 0:
        return frame.copy(), frame.copy(), manifest
    exclude_prompts = _coerce_prompt_set(exclude_prompt_ids)
    exclude_prompts |= _coerce_prompt_set(official_frame)
    exclude_prompts |= _coerce_prompt_set(exclude_frame)
    exclude_norm_texts = _coerce_text_set(exclude_texts)
    exclude_norm_texts |= _coerce_text_set(official_frame)
    exclude_norm_texts |= _coerce_text_set(exclude_frame)

    prompts = _prompt_values(frame)
    models = (frame["model"].astype(str).to_numpy()
              if "model" in frame.columns else np.array([""] * len(frame)))
    sources, _ = _source_values(frame, source_col=source_col)
    norm_texts = [normalize_text(t) for t in frame["text"].astype(str).tolist()]

    pool = [i for i in range(len(frame))
            if prompts[i] not in exclude_prompts
            and norm_texts[i] not in exclude_norm_texts]
    manifest["n_excluded_rows"] = int(len(frame) - len(pool))

    class_set = set(candidates) if candidates is not None else None
    source_classes = {}
    for i in pool:
        bucket = source_classes.setdefault(str(sources[i]), set())
        if models[i] and (class_set is None or models[i] in class_set):
            bucket.add(models[i])
    eligible = sorted(s for s, cls in source_classes.items()
                      if len(cls) >= int(min_source_classes))
    manifest["eligible_sources"] = eligible
    manifest["dropped_sources"] = sorted(set(source_classes) - set(eligible))
    manifest["source_classes"] = {s: sorted(c) for s, c in source_classes.items()}
    if not eligible and pool:
        eligible = sorted(source_classes)
        manifest["fallback_all_sources"] = True

    groups = {}
    for i in pool:
        groups.setdefault(str(prompts[i]), []).append(i)

    def group_source(rows):
        vals = [str(sources[i]) for i in rows]
        return max(set(vals), key=lambda s: (vals.count(s), s))

    by_source = {s: [] for s in eligible}
    for prompt, rows in groups.items():
        if int(min_source_classes) >= 2 and not all(str(sources[i]) in by_source for i in rows):
            continue
        s = group_source(rows)
        if s in by_source:
            by_source[s].append(prompt)
    rng = np.random.default_rng(seed)
    for s in eligible:
        shuffled = [by_source[s][int(j)] for j in rng.permutation(len(by_source[s]))] \
            if by_source[s] else []
        by_source[s] = shuffled
    source_order = [eligible[int(j)] for j in rng.permutation(len(eligible))] \
        if eligible else []

    selected_prompts, selected_texts = [], set()
    selected_rows = []

    def group_ok(prompt):
        if any(norm_texts[i] in selected_texts for i in groups[prompt]):
            return False
        return True

    if max_rows > 0 and eligible:
        remaining = max_rows
        pointers = {s: 0 for s in eligible}
        progressed = True
        while remaining > 0 and progressed:
            progressed = False
            for s in source_order:
                if remaining <= 0:
                    break
                picked = None
                queue = by_source[s]
                while pointers[s] < len(queue):
                    prompt = queue[pointers[s]]
                    pointers[s] += 1
                    if len(groups[prompt]) > remaining or not group_ok(prompt):
                        continue  # stays in train; never reconsidered
                    picked = prompt
                    break
                if picked is None:
                    continue
                selected_prompts.append(picked)
                selected_rows.extend(groups[picked])
                selected_texts.update(norm_texts[i] for i in groups[picked])
                remaining -= len(groups[picked])
                progressed = True
    selected_set = set(selected_rows)
    selected_prompt_set = set(selected_prompts)
    train_rows = []
    overlap_dropped = 0
    for i in pool:
        if i in selected_set or str(prompts[i]) in selected_prompt_set:
            continue
        if norm_texts[i] in selected_texts:
            overlap_dropped += 1
            continue
        train_rows.append(i)
    train_frame = frame.iloc[sorted(train_rows)].reset_index(drop=True)
    holdout_frame = frame.iloc[sorted(selected_rows)].reset_index(drop=True)
    manifest["n_train_rows"] = int(len(train_frame))
    manifest["n_holdout_rows"] = int(len(holdout_frame))
    manifest["holdout_prompt_ids"] = [str(prompts[i]) for i in sorted(selected_rows)]
    manifest["holdout_ids"] = holdout_frame["id"].astype(str).tolist() \
        if "id" in holdout_frame.columns else []
    manifest["n_holdout_prompts"] = int(len(set(manifest["holdout_prompt_ids"])))
    if len(holdout_frame):
        manifest["source_counts"] = pd.Series(
            [str(sources[i]) for i in sorted(selected_rows)]).value_counts().to_dict()
        manifest["class_counts"] = holdout_frame["model"].astype(str) \
            .value_counts().to_dict() if "model" in holdout_frame.columns else {}
    manifest["n_train_text_overlap_dropped"] = int(overlap_dropped)
    assert not (set(train_frame["prompt_id"].astype(str))
                & set(holdout_frame["prompt_id"].astype(str))) \
        if len(holdout_frame) and "prompt_id" in train_frame.columns else True
    return train_frame, holdout_frame, manifest


pre_split_external_holdout = split_external_holdout
make_external_holdout = split_external_holdout


def write_external_holdout_manifest(output_dir, holdout_frame, manifest):
    """Persist ``external_holdout_manifest.json`` (+ CSV) under ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "external_holdout_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    if holdout_frame is not None and len(holdout_frame):
        holdout_frame.to_csv(output_dir / "external_holdout.csv", index=False)
    return manifest_path


# --------------------------------------------------------------------------
# Collation and per-passage body loss
# --------------------------------------------------------------------------

def collate_sequences(seqs, pad_id, device):
    seqs = [list(map(int, s)) for s in seqs]
    if not seqs:
        raise ValueError("Cannot collate an empty batch.")
    width = max(max(1, len(s)) for s in seqs)
    ids = np.full((len(seqs), width), int(pad_id), dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    lengths = np.empty(len(seqs), dtype=np.int64)
    for j, row in enumerate(seqs):
        ids[j, :len(row)] = row
        mask[j, :len(row)] = 1
        lengths[j] = len(row)
    return (torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device),
            torch.from_numpy(lengths).to(device))


def collate_training_rows(body_lists, prefix_ids, labels_idx, batch_idx,
                          pad_id, device):
    """True-author sequences for a batch: ``prefix[label] + body`` (right pad)."""
    seqs, prefix_lens, body_lens = [], [], []
    for i in batch_idx:
        i = int(i)
        prefix = list(prefix_ids[int(labels_idx[i])])
        body = list(body_lists[i])
        seqs.append(prefix + body)
        prefix_lens.append(len(prefix))
        body_lens.append(len(body))
    input_ids, mask, _ = collate_sequences(seqs, pad_id, device)
    return (input_ids, mask,
            np.asarray(prefix_lens, dtype=np.int64),
            np.asarray(body_lens, dtype=np.int64))


def _reduce_weighted_loss(per_row_loss, weights=None,
                          normalize_by_weight_sum=True):
    """``sum(w_i * nll_i) / sum(w_i)`` or, without that renormalization,
    ``sum(w_i * nll_i) / len(w_i)``; ``weights=None`` is the plain mean."""
    if not isinstance(per_row_loss, torch.Tensor):
        per_row_loss = torch.as_tensor(per_row_loss, dtype=torch.float32)
    if weights is None:
        return per_row_loss.mean() if per_row_loss.numel() else per_row_loss.sum() * 0.0
    w = torch.as_tensor(weights, dtype=per_row_loss.dtype,
                        device=per_row_loss.device).reshape(-1)
    if w.numel() == 0 or per_row_loss.numel() == 0:
        return per_row_loss.sum() * 0.0
    weighted_sum = (w * per_row_loss.reshape(-1)).sum()
    if normalize_by_weight_sum:
        total_w = w.sum()
        if float(total_w) <= 0:
            return per_row_loss.sum() * 0.0
        return weighted_sum / total_w
    return weighted_sum / float(w.numel())


def passage_nll(logits, input_ids, prefix_lens, body_lens, weights=None,
                normalize_by_weight_sum=True):
    """Per-row mean NLL over body tokens only, shape ``[B]``.

    Body token ``t`` is predicted from logit position ``P-1+t``; prefix
    positions never contribute.  Computed in column chunks so the fp32
    log-softmax never materialises the full ``[B, T, V]`` tensor.

    Back-compatible default (``weights=None`` and
    ``normalize_by_weight_sum=True``) returns the per-row tensor.  When
    ``weights`` is given a scalar weighted loss is returned:
    ``sum(w_i * nll_i) / sum(w_i)`` by default, or
    ``sum(w_i * nll_i) / len(w_i)`` with
    ``normalize_by_weight_sum=False`` (with ``weights=None`` that is
    simply ``nll_per_row.mean()``).
    """
    losses = []
    for row in range(input_ids.shape[0]):
        p, length = int(prefix_lens[row]), int(body_lens[row])
        if length <= 0:
            losses.append(logits[row, 0].sum() * 0.0)
            continue
        if p <= 0:
            positions = range(0, length - 1)
            targets_all = input_ids[row, 1:length]
            if len(targets_all) == 0:
                losses.append(logits[row, 0].sum() * 0.0)
                continue
            base = 0
        else:
            positions = range(p - 1, p + length - 1)
            targets_all = input_ids[row, p:p + length]
            base = p - 1
        lp_parts = []
        pos_list = list(positions)
        for s in range(0, len(pos_list), 128):
            chunk_pos = pos_list[s:s + 128]
            chunk_logits = logits[row, chunk_pos[0]:chunk_pos[-1] + 1].float()
            lp_parts.append(-F.cross_entropy(
                chunk_logits, targets_all[s:s + len(chunk_pos)],
                reduction="none"))
        losses.append(-torch.cat(lp_parts).mean())
    per_row = torch.stack(losses) if losses else logits.new_zeros(0, dtype=torch.float32)
    if weights is not None:
        return _reduce_weighted_loss(
            per_row, weights, normalize_by_weight_sum=normalize_by_weight_sum)
    if not normalize_by_weight_sum:
        return _reduce_weighted_loss(per_row, None)
    return per_row


compute_body_losses = passage_nll
per_passage_nll = passage_nll
body_nll = passage_nll


def weighted_batch_loss(per_row_loss, weights=None, normalize_by_weight_sum=True):
    """Scalar weighted mean of per-row losses.

    ``normalize_by_weight_sum=True`` (default, back-compatible) divides
    by ``sum(w_i)``.  ``False`` divides by ``len(w_i)`` instead, which
    -- after one global normalization ``mean(train_weights) == 1.0`` --
    makes microbatch/DDP/grad-accum averaging an exact unbiased
    estimate of the global weighted loss.  ``weights=None`` is the
    plain mean under either setting.
    """
    return _reduce_weighted_loss(per_row_loss, weights,
                                 normalize_by_weight_sum=normalize_by_weight_sum)


# --------------------------------------------------------------------------
# Inference: packed .npz schema identical to train_family_clm.infer_scores
# --------------------------------------------------------------------------

def _config_value(config, model, name, default=None):
    for source in (config, getattr(model, "config", None)):
        if source is None:
            continue
        if isinstance(source, dict):
            if name in source and source[name] is not None:
                return source[name]
        elif getattr(source, name, None) is not None:
            return getattr(source, name)
    return default


def _resolve_infer_setup(model, tokenizer, config):
    candidates = _config_value(config, model, "candidates")
    if not candidates:
        candidates = getattr(model, "candidates", None)
    if not candidates:
        raise ValueError("Inference needs candidate authors (config or model).")
    candidates = [str(c) for c in candidates]
    prefix_ids = _config_value(config, model, "prefix_ids")
    prefix_ids = [list(map(int, p)) for p in prefix_ids] if prefix_ids else None
    if prefix_ids is None or len(prefix_ids) != len(candidates) \
            or not all(prefix_ids):
        template = _config_value(config, model, "prefix_template",
                                 DEFAULT_PREFIX_TEMPLATE) or DEFAULT_PREFIX_TEMPLATE
        if tokenizer is None:
            prefix_ids = getattr(model, "prefix_ids", None)
            if not prefix_ids:
                raise ValueError("Inference needs a tokenizer or stored prefix_ids.")
        else:
            prefix_ids = encode_prefixes(tokenizer, candidates, template)
    max_len = int(_config_value(config, model, "max_len", 384) or 384)
    append_eos = bool(_config_value(config, model, "append_eos", False))
    eos_id = _eos_id_from(tokenizer, config if not isinstance(config, dict) else config)
    if eos_id is None:
        eos_id = _config_value(config, model, "eos_id")
    pad_id = _pad_id_from(tokenizer, config if not isinstance(config, dict) else config)
    return candidates, prefix_ids, max_len, append_eos, eos_id, pad_id


def _call_logits_for_inference(model, input_ids, attention_mask):
    target = _unwrap(model)
    fn = getattr(target, "forward_logits", None)
    if callable(fn):
        try:
            return _extract_logits(fn(input_ids, attention_mask))
        except TypeError:
            pass
    if callable(target):
        import inspect
        try:
            params = inspect.signature(target.forward).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs = {"input_ids": input_ids}
        if "attention_mask" in params:
            kwargs["attention_mask"] = attention_mask
        if "use_cache" in params:
            kwargs["use_cache"] = False
        try:
            return _extract_logits(target(**kwargs))
        except TypeError:
            return _extract_logits(target(input_ids, attention_mask))
    raise TypeError("Model is not callable and has no forward_logits.")


def _score_body_lists(model, body_lists, prefix_ids, pad_id, device,
                      infer_batch_size=8):
    """Score pre-tokenised bodies under every prefix; packed trajectories."""
    device = resolve_device(device) if isinstance(device, (str, type(None))) else device
    model.eval()
    n_rows = len(body_lists)
    n_authors = len(prefix_ids)
    ll = np.zeros((n_rows, n_authors), dtype=np.float32)
    n_tok = np.array([len(b) for b in body_lists], dtype=np.int32)
    lp_all, ent_all, top1_all = [], [], []
    batch_size = max(1, int(infer_batch_size))
    # Expanded forward rows are capped by tokens-per-forward so a
    # [rows, T, vocab] logits tensor stays bounded on small GPUs.
    for start in range(0, n_rows, batch_size):
        chunk_bodies = body_lists[start:start + batch_size]
        expanded, exp_prefix_lens, exp_body_lens = [], [], []
        for body in chunk_bodies:
            for c in range(n_authors):
                expanded.append(list(prefix_ids[c]) + list(body))
                exp_prefix_lens.append(len(prefix_ids[c]))
                exp_body_lens.append(len(body))
        if not expanded:
            continue
        max_seq = max(len(s) for s in expanded)
        _unw = _unwrap(model)
        cfg_m = getattr(getattr(_unw, "backbone", _unw), "config", None)
        vocab_sz = int(getattr(cfg_m, "vocab_size", 0)
                       or getattr(getattr(cfg_m, "text_config", None), "vocab_size", 0) or 0)
        tok_cap = 1024 if vocab_sz > 180000 else 2048
        rows_per_fwd = max(1, tok_cap // max(1, max_seq))
        for s in range(0, len(expanded), rows_per_fwd):
            sub = expanded[s:s + rows_per_fwd]
            sub_p = exp_prefix_lens[s:s + rows_per_fwd]
            sub_l = exp_body_lens[s:s + rows_per_fwd]
            input_ids, mask, _ = collate_sequences(sub, pad_id, device)
            with torch.no_grad():
                logits = _call_logits_for_inference(model, input_ids, mask)
            # Valid (row, logit-position) pairs predicting a body token.
            valid_rows, valid_pos, valid_counts = [], [], []
            for r, (p, length) in enumerate(zip(sub_p, sub_l)):
                if length <= 0:
                    valid_counts.append(0)
                    continue
                if p <= 0:
                    positions = list(range(length - 1))
                else:
                    positions = list(range(p - 1, p + length - 1))
                valid_rows.extend([r] * len(positions))
                valid_pos.extend(positions)
                valid_counts.append(len(positions))
            if valid_pos:
                v_logits = logits[torch.as_tensor(valid_rows, device=logits.device),
                                  torch.as_tensor(valid_pos, device=logits.device)]
                v_targets = input_ids[torch.as_tensor(valid_rows, device=logits.device),
                                      torch.as_tensor(valid_pos, device=logits.device) + 1]
                del logits
                lp_parts, ent_parts, top1_parts = [], [], []
                chunk_tok = 256 if v_logits.shape[-1] > 180000 else 512
                for cs in range(0, v_logits.shape[0], chunk_tok):
                    logp = F.log_softmax(v_logits[cs:cs + chunk_tok].float(), dim=-1)
                    lp_parts.append(logp.gather(
                        -1, v_targets[cs:cs + chunk_tok].unsqueeze(-1)).squeeze(-1))
                    ent_parts.append(-(logp.exp() * logp).sum(dim=-1))
                    top1_parts.append(logp.amax(dim=-1).exp())
                    del logp
                del v_logits
                lp_v = torch.cat(lp_parts).cpu().numpy().astype(np.float32)
                ent_v = torch.cat(ent_parts).cpu().numpy().astype(np.float32)
                top1_v = torch.cat(top1_parts).cpu().numpy().astype(np.float32)
            else:
                del logits
                lp_v = ent_v = top1_v = np.empty(0, dtype=np.float32)
            offset = 0
            for r, count in enumerate(valid_counts):
                length = sub_l[r]
                if length > 0 and count:
                    segment_lp = lp_v[offset:offset + count]
                    # With an empty prefix the first body token is unscored;
                    # pad its trajectory entry with the mean of the rest so
                    # per-author lengths stay aligned at body length.
                    if count != length:
                        pad_lp = float(segment_lp.mean()) if count else 0.0
                        seg_lp = np.concatenate([[pad_lp], segment_lp])
                        seg_ent = np.concatenate([[0.0], ent_v[offset:offset + count]])
                        seg_top1 = np.concatenate([[0.0], top1_v[offset:offset + count]])
                    else:
                        seg_lp = segment_lp
                        seg_ent = ent_v[offset:offset + count]
                        seg_top1 = top1_v[offset:offset + count]
                    mean_lp = float(seg_lp.mean()) if len(seg_lp) else 0.0
                else:
                    seg_lp = seg_ent = seg_top1 = np.empty(0, dtype=np.float32)
                    mean_lp = 0.0
                global_row = start + (s + r) // n_authors
                author_idx = (s + r) % n_authors
                ll[global_row, author_idx] = mean_lp
                lp_all.append(seg_lp.astype(np.float16))
                ent_all.append(seg_ent.astype(np.float16))
                top1_all.append(seg_top1.astype(np.float16))
                offset += count
    offsets = np.zeros(n_rows * n_authors + 1, dtype=np.int64)
    if n_rows:
        offsets[1:] = np.cumsum(np.repeat(n_tok.astype(np.int64), n_authors))
    concat = lambda parts: (np.concatenate(parts).astype(np.float16)
                            if parts else np.empty(0, np.float16))
    return {"ll": ll.astype(np.float32), "n_tok": n_tok,
            "traj_offsets": offsets.astype(np.int32),
            "traj_lp": concat(lp_all), "traj_ent": concat(ent_all),
            "traj_top1": concat(top1_all)}


def infer_classlm_v2_scores(model, tokenizer, config, texts, device,
                            infer_batch_size=8, ids=None, prompt_ids=None,
                            labels=None, **kwargs):
    """Score texts under every candidate; return the packed CLM dict.

    Keys: ``ids, authors, ll [N,K], n_tok [N], traj_offsets [N*K+1],
    traj_lp/traj_ent/traj_top1`` (fp16) -- exactly the
    ``train_family_clm`` packed schema, plus ``prompt_id``/``model`` arrays
    when ``prompt_ids``/``labels`` are supplied.  ``texts`` may be raw
    strings (tokenised here, EOS per config) or pre-tokenised body id
    lists (truncation/EOS rule still applied).
    """
    prompt_ids = prompt_ids if prompt_ids is not None else kwargs.get("prompt_id")
    labels = labels if labels is not None else kwargs.get("model_labels", kwargs.get("model"))
    ids = ids if ids is not None else kwargs.get("row_ids")
    device = resolve_device(device) if isinstance(device, (str, type(None))) \
        else torch.device(device)
    candidates, prefix_ids, max_len, append_eos, eos_id, pad_id = \
        _resolve_infer_setup(model, tokenizer, config)
    if hasattr(texts, "astype") and not isinstance(texts, np.ndarray):
        texts = list(texts)
    elif isinstance(texts, np.ndarray):
        texts = texts.tolist()
    texts = list(texts)
    if texts and isinstance(texts[0], (int, np.integer)):
        texts = [texts]  # a single pre-tokenised body
    if texts and isinstance(texts[0], (list, tuple)):
        body_lists = [make_body_ids(b, max_len, eos_id=eos_id,
                                    append_eos=append_eos) for b in texts]
    else:
        body_lists = tokenize_bodies(tokenizer, [str(t) for t in texts],
                                     max_len=max_len, eos_id=eos_id,
                                     append_eos=append_eos)
    result = _score_body_lists(model, body_lists, prefix_ids, pad_id, device,
                               infer_batch_size=infer_batch_size)
    n_rows = len(body_lists)
    result["ids"] = np.array([str(i) for i in ids]) if ids is not None \
        else np.array([f"row_{i}" for i in range(n_rows)])
    result["authors"] = np.array([str(c) for c in candidates])
    if prompt_ids is not None:
        result["prompt_id"] = np.array([str(p) for p in prompt_ids])
    if labels is not None:
        result["model"] = np.array([str(m) for m in labels])
    return result


infer_scores_v2 = infer_classlm_v2_scores


def save_scores(result, ids, authors, output_npz, output_csv=None,
                prompt_ids=None, labels=None, folds=None):
    """Write the packed ``.npz`` (+ optional summary CSV), family-clm style."""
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
    elif "prompt_id" in result:
        payload["prompt_id"] = np.asarray(result["prompt_id"])
    if labels is not None:
        payload["model"] = np.array([str(m) for m in labels])
    elif "model" in result:
        payload["model"] = np.asarray(result["model"])
    if folds is not None:
        payload["fold"] = np.asarray(folds).astype(np.int8)
    np.savez(output_npz, **payload)
    if output_csv is not None:
        import pandas as pd
        frame = pd.DataFrame({"id": [str(i) for i in ids]})
        if "prompt_id" in payload:
            frame["prompt_id"] = [str(p) for p in payload["prompt_id"]]
        if "model" in payload:
            frame["model"] = [str(m) for m in payload["model"]]
        if folds is not None:
            frame["fold"] = np.asarray(folds)
        frame["n_tok"] = result["n_tok"]
        for j, author in enumerate(authors):
            frame[f"ll__{author}"] = result["ll"][:, j]
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_csv, index=False)
    return output_npz


save_classlm_v2_scores = save_scores


def _balanced_accuracy(labels, ll, authors):
    try:
        from sklearn.metrics import balanced_accuracy_score
    except Exception:
        return None
    known = [i for i, lab in enumerate(labels) if lab in authors]
    if not known:
        return None
    pred = [authors[int(j)] for j in np.asarray(ll)[known].argmax(axis=1)]
    truth = [labels[i] for i in known]
    if len(set(truth)) < 2:
        return None
    return float(balanced_accuracy_score(truth, pred))


# --------------------------------------------------------------------------
# Distributed setup and length-bucketed batching
# --------------------------------------------------------------------------

def setup_distributed(device_arg="auto"):
    """Initialise NCCL when launched under ``torchrun`` (WORLD_SIZE > 1)."""
    world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    rank = int(os.environ.get("RANK", str(local_rank)) or str(local_rank))
    info = {"rank": rank, "local_rank": local_rank, "world_size": world,
            "distributed": False, "device": resolve_device(device_arg)}
    if world > 1:
        import torch.distributed as dist
        if not torch.cuda.is_available():
            raise RuntimeError("torchrun multi-GPU training requires CUDA/NCCL.")
        if not dist.is_initialized():
            dist.init_process_group("nccl", rank=rank, world_size=world)
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        info.update({"distributed": True, "device": device})
    return info


def _destroy_distributed(info):
    import torch.distributed as dist
    if info.get("distributed") and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _dist_barrier(info):
    if info.get("distributed"):
        import torch.distributed as dist
        if dist.is_initialized():
            dist.barrier()


def _dist_is_rank0(info):
    return info is None or int(info.get("rank", 0)) == 0


class _IndexDataset(torch.utils.data.Dataset):
    def __init__(self, indices):
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.indices[i]


def make_length_bucketed_batches(indices, lengths, prompt_keys, labels_idx,
                                 batch_size, rng, prioritize_panels=True):
    """Prompt-grouped, length-bucketed micro-batches covering ``indices`` once.

    Same-prompt rows (exact panels) are kept in the same micro-batch where
    the grouping allows; groups are length-sorted inside shuffled windows
    to cut padding, then micro-batches are shuffled.
    """
    indices = [int(i) for i in indices]
    if not indices:
        return []
    lengths = np.asarray(lengths)
    prompt_keys = np.asarray(prompt_keys).astype(str)
    labels_idx = np.asarray(labels_idx)
    by_prompt = {}
    for i in indices:
        by_prompt.setdefault(str(prompt_keys[i]), []).append(i)
    groups = list(by_prompt.values())
    rng.shuffle(groups)
    if prioritize_panels:
        panel_groups = [g for g in groups
                        if len({int(labels_idx[i]) for i in g}) >= 2]
        other_groups = [g for g in groups if g not in panel_groups]
        # Panels first within the ordering; batch shuffling below still
        # spreads them across steps.
        groups = panel_groups + other_groups
    flat = []
    window_rows = max(int(batch_size) * 50, int(batch_size))
    pos = 0
    while pos < len(groups):
        window, rows_in_window = [], 0
        while pos < len(groups) and rows_in_window < window_rows:
            window.append(groups[pos])
            rows_in_window += len(groups[pos])
            pos += 1
        def group_key(g):
            noisy = max(float(lengths[i]) for i in g) + float(rng.uniform(-8.0, 8.0))
            return noisy
        window.sort(key=group_key)
        for g in window:
            flat.extend(g)
    batches = [flat[s:s + int(batch_size)]
               for s in range(0, len(flat), int(batch_size))]
    rng.shuffle(batches)
    return batches


def _epoch_batches(train_idx, lengths, prompt_keys, labels_idx, config,
                   epoch, dist_info):
    """Per-rank micro-batches for one epoch (DistributedSampler sharding)."""
    seed = int(config.seed) + int(epoch) * 1000003
    train_idx = [int(i) for i in train_idx]
    if dist_info and dist_info.get("distributed"):
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            _IndexDataset(train_idx), num_replicas=int(dist_info["world_size"]),
            rank=int(dist_info["rank"]), shuffle=True, seed=int(config.seed))
        sampler.set_epoch(int(epoch))
        shard = [train_idx[int(p)] for p in sampler]
        rng = np.random.default_rng(seed + int(dist_info["rank"]))
    else:
        rng = np.random.default_rng(seed)
        shard = list(train_idx)
        rng.shuffle(shard)
    return make_length_bucketed_batches(
        shard, lengths, prompt_keys, labels_idx, int(config.batch_size), rng)


def _lr_lambda_factory(total_steps, warmup_fraction=0.03, floor=0.1):
    total_steps = max(1, int(total_steps))
    warmup = max(1, int(warmup_fraction * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return lr_lambda


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def _save_resume_state(checkpoint_dir, *, model, optimizer, scheduler, scaler,
                       step, total_steps, config):
    raw = _unwrap(model)
    save_classlm_v2_adapter(raw, checkpoint_dir,
                            meta={"step": int(step), "total_steps": int(total_steps)})
    try:
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": int(step), "total_steps": int(total_steps),
        }, Path(checkpoint_dir) / RESUME_FILENAME)
    except Exception as exc:
        print(f"[classlm_v2] warning: could not save resume state ({exc})", flush=True)


def train_classlm_v2(model, *, body_lists, prefix_ids, labels_idx, prompt_keys,
                     row_weights, train_idx, pad_id, device, config=None,
                     dist_info=None, token_lists=None, save_every_steps=0,
                     log_every=20, checkpoint_dir=None,
                     epoch1_checkpoint_dir=None, resume_adapter=None):
    """Train ``model`` (a ``ClassLMv2``) on ``train_idx`` rows.

    Effective batch = ``batch_size * grad_accum * WORLD_SIZE`` under DDP.
    Returns per-step history dicts (rank 0 only under DDP).
    ``token_lists`` is accepted as an alias for ``body_lists``.
    """
    if token_lists is not None and body_lists is None:
        body_lists = token_lists
    if body_lists is None:
        raise ValueError("train_classlm_v2 needs body_lists (tokenised bodies).")
    dist_info = dist_info or {"rank": 0, "local_rank": 0, "world_size": 1,
                              "distributed": False, "device": device}
    device = dist_info.get("device", device)
    device = resolve_device(device) if isinstance(device, str) else device
    raw_model = _unwrap(model)
    config = config or getattr(raw_model, "config", None)
    if config is None:
        raise ValueError("train_classlm_v2 needs a config (model.config).")
    is_rank0 = _dist_is_rank0(dist_info)
    train_idx = [int(i) for i in train_idx]
    labels_idx = np.asarray(labels_idx)
    prompt_keys = np.asarray(prompt_keys).astype(str)
    if row_weights is None:
        row_weights = np.ones(len(body_lists), dtype=np.float64)
    else:
        row_weights = np.array(row_weights, dtype=np.float64, copy=True)
    # Normalize train weights globally ONCE (mean == 1.0 over the kept
    # train_idx rows with w > 0) before the epoch loop.  This single
    # choke point covers the single-run/final path and every fold/OOF
    # run (each calls train_classlm_v2 with its own train_idx), so the
    # training loop can use sum(w_i*nll_i)/len(microbatch) without any
    # per-microbatch renormalization weakening the source balancing.
    if len(train_idx) and row_weights.size:
        idx_arr = np.asarray(train_idx, dtype=np.int64)
        idx_arr = idx_arr[(idx_arr >= 0) & (idx_arr < row_weights.shape[0])]
        if idx_arr.size:
            kept_w = row_weights[idx_arr]
            pos_mask = kept_w > 0
            if np.any(pos_mask):
                mean_pos = float(kept_w[pos_mask].mean())
                if mean_pos > 0 and math.isfinite(mean_pos):
                    row_weights[idx_arr[pos_mask]] = kept_w[pos_mask] / mean_pos
    lengths = np.array([len(b) for b in body_lists], dtype=np.int64)

    resume_state = None
    if resume_adapter is not None:
        load_classlm_v2_weights(raw_model, resume_adapter)
        resume_file = Path(resume_adapter) / RESUME_FILENAME
        if resume_file.is_file():
            resume_state = torch.load(resume_file, map_location="cpu",
                                      weights_only=False)
            print(f"[classlm_v2] resuming weights+optimizer from {resume_adapter} "
                  f"at step {resume_state.get('step')}", flush=True)
        elif is_rank0:
            print(f"[classlm_v2] resuming adapter weights from {resume_adapter} "
                  f"(no resume_state.pt; fresh optimizer)", flush=True)

    world = int(dist_info.get("world_size", 1))
    shard_n = int(math.ceil(len(train_idx) / world)) * 1 if world > 1 else len(train_idx)
    # DistributedSampler pads to ceil(N/world)*world rows; shard size:
    if world > 1:
        shard_n = int(math.ceil(len(train_idx) / world))
    micro_per_epoch = max(1, int(math.ceil(shard_n / max(1, int(config.batch_size)))))
    accum = max(1, int(config.grad_accum))
    steps_per_epoch = max(1, int(math.ceil(micro_per_epoch / accum)))
    total_steps = max(1, steps_per_epoch * max(1, int(config.epochs)))

    parameters = raw_model.trainable_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=float(config.lr),
                                  weight_decay=float(config.weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda_factory(total_steps))
    compute_dtype = getattr(raw_model, "compute_dtype", None) or \
        getattr(torch, str(getattr(config, "dtype_name", "float16")), torch.float16)
    use_scaler = bool(device.type == "cuda" and compute_dtype == torch.float16)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except Exception:
        scaler = torch.amp.GradScaler(enabled=use_scaler)
    start_step = 0
    if resume_state is not None:
        try:
            optimizer.load_state_dict(resume_state["optimizer"])
        except Exception as exc:
            print(f"[classlm_v2] warning: optimizer resume failed ({exc})", flush=True)
        if resume_state.get("scheduler") is not None:
            try:
                scheduler.load_state_dict(resume_state["scheduler"])
            except Exception as exc:
                print(f"[classlm_v2] warning: scheduler resume failed ({exc})", flush=True)
        if resume_state.get("scaler") is not None:
            try:
                scaler.load_state_dict(resume_state["scaler"])
            except Exception:
                pass
        start_step = int(resume_state.get("step", 0) or 0)
        if start_step >= total_steps:
            print(f"[classlm_v2] resume step {start_step} >= total {total_steps}; "
                  f"restarting schedule", flush=True)
            start_step = 0

    train_model = raw_model
    if dist_info.get("distributed"):
        from torch.nn.parallel import DistributedDataParallel
        train_model = DistributedDataParallel(
            raw_model, device_ids=[int(dist_info["local_rank"])],
            output_device=int(dist_info["local_rank"]))
    train_model.train()
    history = []
    start_time = time.perf_counter()
    for epoch in range(max(1, int(config.epochs))):
        batches = _epoch_batches(train_idx, lengths, prompt_keys, labels_idx,
                                 config, epoch, dist_info)
        groups = [batches[s:s + accum] for s in range(0, len(batches), accum)]
        for group_pos, group in enumerate(groups):
            step_no = epoch * steps_per_epoch + group_pos + 1
            if step_no <= start_step:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss_sum, rows_done, tokens_done = 0.0, 0, 0
            for batch_idx in group:
                input_ids, mask, p_lens, b_lens = collate_training_rows(
                    body_lists, prefix_ids, labels_idx, batch_idx, pad_id, device)
                # DDP forward goes through ClassLMv2.forward (logits tensor).
                logits = train_model(input_ids=input_ids, attention_mask=mask)
                logits = _extract_logits(logits)
                w = torch.as_tensor(row_weights[np.asarray(batch_idx)],
                                    dtype=torch.float32, device=device)
                # row_weights are globally mean-1 over train_idx (see
                # above), so normalize_by_weight_sum=False gives
                # sum(w_i*nll_i)/len(microbatch) per microbatch; DDP
                # averaging across ranks and dividing by grad_accum
                # then yields the exact global weighted-mean gradient
                # with no per-microbatch renormalization.
                loss = passage_nll(logits, input_ids, p_lens, b_lens,
                                   weights=w, normalize_by_weight_sum=False)
                scaled = loss / max(1, accum)
                if use_scaler:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                # loss * len(batch) == sum_i w_i*nll_i for this microbatch.
                loss_sum += float(loss.detach()) * len(batch_idx)
                rows_done += len(batch_idx)
                tokens_done += int(b_lens.sum())
            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(config.grad_clip))
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            if is_rank0:
                record = {"step": int(step_no), "epoch": int(epoch + 1),
                          "loss": float(loss_sum / rows_done) if rows_done > 0 else 0.0,
                          "grad_norm": float(grad_norm),
                          "lr": float(optimizer.param_groups[0]["lr"]),
                          "rows": int(rows_done), "tokens": int(tokens_done)}
                history.append(record)
                if step_no == 1 or step_no % max(1, int(log_every)) == 0 \
                        or step_no == total_steps:
                    elapsed = max(time.perf_counter() - start_time, 1e-9)
                    eta = elapsed * (total_steps - step_no) / max(1, step_no - start_step)
                    gpu_mb = int(torch.cuda.max_memory_allocated(device) // (1024 * 1024)) \
                        if device.type == "cuda" else 0
                    print(f"[train] step {step_no}/{total_steps} loss={record['loss']:.4f} "
                          f"|g|={record['grad_norm']:.3f} lr={record['lr']:.2e} "
                          f"gpu_mb={gpu_mb} eta_s={eta:.1f}", flush=True)
            if save_every_steps and int(save_every_steps) > 0 and checkpoint_dir \
                    and step_no % int(save_every_steps) == 0 and is_rank0:
                _save_resume_state(checkpoint_dir, model=raw_model,
                                   optimizer=optimizer, scheduler=scheduler,
                                   scaler=scaler, step=step_no,
                                   total_steps=total_steps, config=config)
                print(f"[train] saved periodic checkpoint step {step_no} -> "
                      f"{checkpoint_dir}", flush=True)
        if epoch == 0 and epoch1_checkpoint_dir and is_rank0:
            save_classlm_v2_adapter(raw_model, epoch1_checkpoint_dir,
                                    meta={"epoch": 1, "step": int(
                                        min(total_steps, steps_per_epoch))})
            print(f"[train] saved epoch-1 checkpoint -> {epoch1_checkpoint_dir}",
                  flush=True)
        _dist_barrier(dist_info)
    if dist_info.get("distributed"):
        del train_model
    return history


train_fold_v2 = train_classlm_v2


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_candidates(spec):
    return tuple(a.strip() for a in str(spec).split(",") if a.strip())


def _same_path(a, b):
    try:
        return Path(a).resolve() == Path(b).resolve()
    except Exception:
        return str(a) == str(b)


def _main(argv=None):
    parser = argparse.ArgumentParser(
        description="ClassLM v2: mergeable-LoRA candidate-conditioned LM scoring.")
    parser.add_argument("--train", default="data/train.csv",
                        help="Training passages CSV/parquet")
    parser.add_argument("--input", help="Passages CSV/parquet for --infer")
    parser.add_argument("--adapter", help="Adapter directory for --infer")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--oof", action="store_true",
                        help="Strict prompt-grouped OOF (GroupKFold by prompt_id)")
    parser.add_argument("--fold", default=None,
                        help="Single fold 0..K-1 or 'final' (full-data fit); "
                             "default with neither --oof nor --fold is 'final'")
    parser.add_argument("--folds", "--n-splits", type=int, default=5,
                        dest="folds", help="Number of prompt-grouped folds")
    parser.add_argument("--family", choices=sorted(FAMILIES),
                        help="Preset candidate family")
    parser.add_argument("--candidates", "--authors", dest="candidates",
                        default=None,
                        help="Comma-separated candidate authors (overrides --family)")
    parser.add_argument("--backbone", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"),
                        default="float16")
    parser.add_argument("--quant", choices=("none", "nf4"), default="none",
                        help="Backbone quantization (nf4: 4-bit NF4+double quant)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--r", "--lora-r", type=int, default=16, dest="r")
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default=None,
                        help="Comma-separated LoRA target projections "
                             "(default: all 7 projections)")
    parser.add_argument("--prefix-template", default=DEFAULT_PREFIX_TEMPLATE)
    parser.add_argument("--append-eos", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Append EOS only when len(body) < max_len")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--cpu-ple", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Keep Gemma-4 embed_tokens_per_layer on CPU")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction,
                        default=True, help="Merge LoRA at load time (--infer)")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Balanced training-row cap applied AFTER the "
                             "external holdout split (0 = all rows)")
    parser.add_argument("--eval-external-max-rows", type=int, default=5000,
                        help="Prompt-disjoint external holdout size split off "
                             "before --max-rows (0 disables)")
    parser.add_argument("--eval-external-parquet", "--external", "--external-csv",
                        dest="eval_external_parquet", type=Path, default=None,
                        help="External pool CSV/parquet to split the holdout "
                             "from (default: split from --train itself)")
    parser.add_argument("--eval-external-out", type=Path, default=None,
                        help="Packed .npz path for holdout scores after a "
                             "final/single-fold run")
    parser.add_argument("--official-train-csv", type=Path, default=None,
                        help="Official train table whose prompt_ids/texts are "
                             "excluded from the external holdout/training pool")
    parser.add_argument("--exclude-texts-csv", "--exclude-csv",
                        dest="exclude_texts_csv", type=Path, default=None,
                        help="Table whose prompt_ids/texts are excluded (leakage guard)")
    parser.add_argument("--source-balance", action="store_true",
                        help="Equalise P(c|source) and drop single-class sources")
    parser.add_argument("--min-source-classes", type=int, default=None,
                        help="Min candidate classes per kept source "
                             "(default 2 with --source-balance, else 1)")
    parser.add_argument("--use-sample-weight",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Use clip(sqrt(sample_weight), .5, 2) propensity")
    parser.add_argument("--infer-batch-size", type=int, default=8)
    parser.add_argument("--save-every-steps", type=int, default=0,
                        help="Also save <tag>/latest (+resume_state) every N steps")
    parser.add_argument("--resume-adapter", type=Path, default=None,
                        help="Adapter dir to resume LoRA (+optimizer if present) from")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--skip-final-score", action="store_true",
                        help="Skip holdout scoring after a final/single-fold run")
    args = parser.parse_args(argv)

    dist_info = setup_distributed(args.device)
    device = dist_info["device"]
    is_rank0 = _dist_is_rank0(dist_info)
    is_dist = bool(dist_info.get("distributed"))
    if int(args.eval_external_max_rows) < 0:
        parser.error("--eval-external-max-rows must be >= 0.")
    if int(args.max_rows) < 0:
        parser.error("--max-rows must be >= 0.")

    min_source_classes = args.min_source_classes
    if min_source_classes is None:
        min_source_classes = 2 if args.source_balance else 1

    try:
        if args.infer:
            if not args.adapter or not args.input:
                parser.error("--infer requires --adapter and --input.")
            model, config = load_classlm_v2(
                args.adapter,
                backbone_name=args.backbone if args.backbone != "Qwen/Qwen3-8B-Base" else None,
                device=device, dtype_name=args.dtype, quant=args.quant,
                local_files_only=args.local_files_only, merge=args.merge,
                cpu_ple=args.cpu_ple, permanent=True)
            tok_src = args.backbone if args.backbone != "Qwen/Qwen3-8B-Base" else config.backbone_name
            tokenizer = _load_tokenizer(tok_src,
                                        local_files_only=args.local_files_only)
            frame = load_frame(args.input)
            labels = frame["model"].tolist() \
                if frame["model"].astype(str).str.len().any() else None
            result = infer_classlm_v2_scores(
                model, tokenizer, config, frame["text"].tolist(), device,
                infer_batch_size=args.infer_batch_size,
                ids=frame["id"].tolist(),
                prompt_ids=frame["prompt_id"].tolist(), labels=labels)
            out_path = Path(args.output)
            if out_path.suffix == ".npz":
                npz_path, csv_path = out_path, out_path.with_suffix(".csv")
            else:
                npz_path, csv_path = out_path / "scores.npz", out_path / "scores.csv"
            save_scores(result, frame["id"].tolist(), list(config.candidates),
                        npz_path, csv_path,
                        prompt_ids=frame["prompt_id"].tolist(), labels=labels)
            ba = _balanced_accuracy(frame["model"].tolist(), result["ll"],
                                    list(config.candidates)) if labels else None
            if is_rank0:
                print(json.dumps({"infer_rows": len(frame),
                                  "candidates": list(config.candidates),
                                  "balanced_accuracy_on_input": ba}, indent=2),
                      flush=True)
            return

        if args.oof and args.fold:
            parser.error("--oof and --fold are mutually exclusive.")
        fold_arg = args.fold if args.fold is not None else "final"
        if args.candidates:
            candidates = _parse_candidates(args.candidates)
            family = args.family
        elif args.family:
            candidates = FAMILIES[args.family]
            family = args.family
        else:
            parser.error("Training requires --family or --candidates.")
        if not candidates or len(set(candidates)) != len(candidates):
            parser.error("--candidates must be a nonempty list of unique authors.")
        target_modules = _parse_candidates(args.target_modules) \
            if args.target_modules else TARGET_MODULES

        template_config = ClassLMv2Config(
            backbone_name=args.backbone, family=family, candidates=candidates,
            prefix_template=args.prefix_template,
            r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=target_modules, max_len=args.max_len,
            append_eos=args.append_eos, epochs=args.epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
            weight_decay=args.weight_decay, grad_clip=args.grad_clip,
            seed=args.seed, infer_batch_size=args.infer_batch_size,
            gradient_checkpointing=args.grad_checkpoint,
            dtype_name=args.dtype, quant=args.quant, cpu_ple=args.cpu_ple)

        tokenizer = _load_tokenizer(args.backbone,
                                    local_files_only=args.local_files_only)
        eos_id = _eos_id_from(tokenizer)
        template_config.prefix_ids = tuple(
            tuple(p) for p in encode_prefixes(tokenizer, candidates,
                                              args.prefix_template))
        pad_id = _pad_id_from(tokenizer)

        # ---- data pipeline: holdout BEFORE max-rows sampling (zero leakage)
        frame_all = load_frame(args.train, candidates=candidates)
        if frame_all.empty:
            raise ValueError("No training rows match the candidate authors.")
        official_frame = load_frame(args.official_train_csv) \
            if args.official_train_csv else None
        exclude_frame = load_frame(args.exclude_texts_csv) \
            if args.exclude_texts_csv else None
        # Official/exclude tables only filter the pool when they are not the
        # training table itself (self-exclusion would empty the pool); text
        # disjointness train<->holdout is always enforced by the split.
        official_is_train = official_frame is not None and \
            _same_path(args.official_train_csv, args.train)
        excl_prompts, excl_texts = set(), set()
        if args.eval_external_parquet is not None:
            for extra in (official_frame, exclude_frame, frame_all):
                if extra is not None:
                    excl_prompts |= _coerce_prompt_set(extra)
                    excl_texts |= _coerce_text_set(extra)
            external_pool = load_frame(args.eval_external_parquet,
                                       candidates=candidates)
            _, holdout_frame, manifest = split_external_holdout(
                external_pool, max_rows=args.eval_external_max_rows,
                seed=args.seed, exclude_prompt_ids=excl_prompts,
                exclude_texts=excl_texts, candidates=candidates,
                min_source_classes=int(min_source_classes if args.source_balance else 2))
            holdout_prompts = set(manifest["holdout_prompt_ids"])
            holdout_texts = {normalize_text(t)
                             for t in holdout_frame["text"].astype(str)}
            keep = [p not in holdout_prompts
                    and normalize_text(t) not in holdout_texts
                    for p, t in zip(frame_all["prompt_id"].astype(str),
                                    frame_all["text"].astype(str))]
            train_frame = frame_all[np.asarray(keep, dtype=bool)].reset_index(drop=True)
            manifest["external_pool_rows"] = int(len(external_pool))
        else:
            if not official_is_train:
                for extra in (official_frame, exclude_frame):
                    if extra is not None:
                        excl_prompts |= _coerce_prompt_set(extra)
                        excl_texts |= _coerce_text_set(extra)
            train_frame, holdout_frame, manifest = split_external_holdout(
                frame_all, max_rows=args.eval_external_max_rows, seed=args.seed,
                exclude_prompt_ids=excl_prompts, exclude_texts=excl_texts,
                candidates=candidates,
                min_source_classes=int(min_source_classes if args.source_balance else 2))
        source_info = None
        if args.source_balance:
            train_frame, source_info = apply_source_balance_filter(
                train_frame, candidates,
                min_source_classes=int(min_source_classes))
            manifest["source_balance_filter"] = source_info
        if args.max_rows > 0:
            train_frame = subsample_balanced(
                train_frame, candidates, args.max_rows, seed=args.seed,
                prioritize_panels=True)
        manifest["n_train_rows_after_sampling"] = int(len(train_frame))
        manifest["train_prompt_ids_n"] = int(train_frame["prompt_id"].nunique()) \
            if len(train_frame) else 0
        manifest["config"] = template_config.to_json_dict()
        if is_rank0:
            args.output.mkdir(parents=True, exist_ok=True)
            write_external_holdout_manifest(args.output, holdout_frame, manifest)
            print(f"[classlm_v2] holdout: {manifest['n_holdout_rows']} rows / "
                  f"{manifest['n_holdout_prompts']} prompts; train rows "
                  f"{len(train_frame)} (sources eligible="
                  f"{manifest.get('eligible_sources')})", flush=True)
        _dist_barrier(dist_info)
        assert not (set(train_frame["prompt_id"].astype(str))
                    & set(holdout_frame["prompt_id"].astype(str))) \
            if len(holdout_frame) else True

        tokens = tokenize_bodies(tokenizer, train_frame["text"].tolist(),
                                 max_len=args.max_len, eos_id=eos_id,
                                 append_eos=args.append_eos)
        index_of = {c: i for i, c in enumerate(candidates)}
        labels_idx = train_frame["model"].map(index_of).to_numpy(dtype=np.int64)
        prompt_keys = train_frame["prompt_id"].to_numpy(dtype=object)
        build_kwargs = dict(
            device=device, dtype_name=args.dtype, quant=args.quant,
            family=family, gradient_checkpointing=args.grad_checkpoint,
            local_files_only=args.local_files_only, cpu_ple=args.cpu_ple,
            prefix_template=args.prefix_template,
            prefix_ids=list(template_config.prefix_ids),
            r=args.r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules=target_modules,
            max_len=args.max_len, append_eos=args.append_eos,
            epochs=args.epochs, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr,
            weight_decay=args.weight_decay, grad_clip=args.grad_clip,
            seed=args.seed, infer_batch_size=args.infer_batch_size)

        def weights_for(idxs):
            subset = train_frame.iloc[np.asarray(list(idxs), dtype=np.int64)]
            w_sub, info = compute_row_weights(
                subset, candidates, use_sample_weight=args.use_sample_weight,
                source_balance=args.source_balance,
                min_source_classes=int(min_source_classes))
            full = np.zeros(len(train_frame), dtype=np.float64)
            full[np.asarray(list(idxs), dtype=np.int64)] = w_sub
            return full, info

        def score_holdout(raw_model, cfg, tag_dir):
            if args.skip_final_score or not len(holdout_frame):
                return None
            result = infer_classlm_v2_scores(
                raw_model, tokenizer, cfg, holdout_frame["text"].tolist(), device,
                infer_batch_size=args.infer_batch_size,
                ids=holdout_frame["id"].tolist(),
                prompt_ids=holdout_frame["prompt_id"].tolist(),
                labels=holdout_frame["model"].tolist())
            out_npz = args.eval_external_out or (Path(tag_dir) / "external_holdout_scores.npz")
            save_scores(result, holdout_frame["id"].tolist(), list(candidates),
                        out_npz, Path(out_npz).with_suffix(".csv"),
                        prompt_ids=holdout_frame["prompt_id"].tolist(),
                        labels=holdout_frame["model"].tolist())
            ba = _balanced_accuracy(holdout_frame["model"].tolist(),
                                    result["ll"], list(candidates))
            if is_rank0:
                print(json.dumps({"external_holdout_scores": str(out_npz),
                                  "n_holdout_rows": int(len(holdout_frame)),
                                  "balanced_accuracy_holdout": ba}, indent=2),
                      flush=True)
            return result

        def run_one(tag, train_idx, score_idx=None, *, is_final=False,
                    keep_model=False):
            if is_rank0:
                print(f"[classlm_v2] {tag}: train_rows={len(train_idx)} "
                      f"score_rows={0 if score_idx is None else len(score_idx)}",
                      flush=True)
            torch.manual_seed(int(args.seed))
            model = build_classlm_v2(args.backbone, candidates, **build_kwargs)
            model.config = ClassLMv2Config.from_dict(
                {**template_config.to_dict(), "prefix_ids": list(template_config.prefix_ids),
                 "lora_modules": list(model.config.lora_modules)})
            model.candidates = list(candidates)
            full_weights, w_info = weights_for(train_idx)
            resume = args.resume_adapter if (is_final or not args.oof) else None
            history = train_classlm_v2(
                model, body_lists=tokens,
                prefix_ids=list(template_config.prefix_ids),
                labels_idx=labels_idx, prompt_keys=prompt_keys,
                row_weights=full_weights, train_idx=list(train_idx),
                pad_id=pad_id, device=device, config=model.config,
                dist_info=dist_info,
                save_every_steps=args.save_every_steps if is_rank0 else 0,
                log_every=args.log_every,
                checkpoint_dir=(args.output / tag / "latest"
                                if args.save_every_steps > 0 else None),
                epoch1_checkpoint_dir=(args.output / tag / "epoch1"),
                resume_adapter=resume)
            _dist_barrier(dist_info)
            result = None
            if is_rank0:
                save_classlm_v2_adapter(
                    model, args.output / tag,
                    meta={"tag": tag, "history_last": history[-1] if history else None,
                          "weight_info": {k: v for k, v in w_info.items()
                                          if k != "class_factor"}})
                if is_final:
                    # Also expose the true epoch-1 checkpoint at <output>/epoch1.
                    epoch1_src = args.output / tag / "epoch1"
                    if epoch1_src.is_dir():
                        import shutil
                        dst = args.output / "epoch1"
                        dst.mkdir(parents=True, exist_ok=True)
                        for fname in (ADAPTER_FILENAME, CONFIG_FILENAME):
                            src_file = epoch1_src / fname
                            if src_file.is_file():
                                shutil.copyfile(src_file, dst / fname)
                if score_idx is not None and not args.skip_final_score:
                    bodies = [tokens[int(i)] for i in score_idx]
                    result = _score_body_lists(
                        model, bodies, list(template_config.prefix_ids), pad_id,
                        device, infer_batch_size=args.infer_batch_size)
            _dist_barrier(dist_info)
            if keep_model:
                return result, model
            if is_final and keep_model:
                return result, model
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _dist_barrier(dist_info)
            return result, None

        n_rows = len(train_frame)
        all_idx = np.arange(n_rows)
        if fold_arg == "final" and not args.oof:
            result, model = run_one("final", all_idx, None, is_final=True,
                                    keep_model=not args.skip_final_score
                                    and len(holdout_frame) > 0)
            if model is not None:
                if is_rank0:
                    score_holdout(model, model.config, args.output / "final")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            _dist_barrier(dist_info)
            return

        from sklearn.model_selection import GroupKFold
        n_prompts = len(np.unique(prompt_keys)) if n_rows else 0
        n_splits = max(2, min(int(args.folds), n_prompts)) if n_prompts >= 2 \
            else int(args.folds)
        splits = list(GroupKFold(n_splits).split(all_idx, labels_idx, prompt_keys))
        if fold_arg != "final":
            try:
                fold = int(fold_arg)
            except ValueError:
                parser.error("--fold must be 0..K-1 or 'final'.")
            if not 0 <= fold < len(splits):
                parser.error(f"--fold must be 0..{len(splits) - 1} or 'final'.")
            tr, va = splits[fold]
            result, model = run_one(f"fold{fold}", tr, va, keep_model=True)
            if model is not None:
                if is_rank0:
                    score_holdout(model, model.config, args.output / f"fold{fold}")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            _dist_barrier(dist_info)
            if is_rank0:
                folds = np.full(n_rows, -1, dtype=np.int64)
                folds[va] = fold
                save_scores(result, train_frame["id"].iloc[va].tolist(),
                            list(candidates),
                            args.output / f"fold{fold}" / "val_scores.npz",
                            args.output / f"fold{fold}" / "val_scores.csv",
                            prompt_ids=prompt_keys[va].tolist(),
                            labels=train_frame["model"].iloc[va].tolist(),
                            folds=folds[va])
                print(json.dumps({"fold": fold,
                                  "balanced_accuracy": _balanced_accuracy(
                                      train_frame["model"].iloc[va].tolist(),
                                      result["ll"], list(candidates))}, indent=2),
                      flush=True)
            return

        # Full OOF: fresh backbone per fold, assemble packed trajectories.
        ll_oof = np.full((n_rows, len(candidates)), np.nan, dtype=np.float32)
        fold_of = np.full(n_rows, -1, dtype=np.int64)
        traj_rows = [None] * n_rows
        for fold, (tr, va) in enumerate(splits):
            fold_of[va] = fold
            result, _m = run_one(f"fold{fold}", tr, va)
            if is_rank0:
                ll_oof[va] = result["ll"]
                offsets = result["traj_offsets"].astype(np.int64)
                starts = offsets[:-1].reshape(len(va), len(candidates))
                ends = offsets[1:].reshape(len(va), len(candidates))
                for local, global_row in enumerate(va):
                    traj_rows[int(global_row)] = [
                        (result["traj_lp"][starts[local, c]:ends[local, c]],
                         result["traj_ent"][starts[local, c]:ends[local, c]],
                         result["traj_top1"][starts[local, c]:ends[local, c]])
                        for c in range(len(candidates))]
            _dist_barrier(dist_info)
        if is_rank0:
            n_tok = np.array([len(t) for t in tokens], dtype=np.int32)
            offsets = np.zeros(n_rows * len(candidates) + 1, dtype=np.int64)
            offsets[1:] = np.cumsum(np.repeat(n_tok.astype(np.int64),
                                               len(candidates)))
            packed = {"ll": ll_oof, "n_tok": n_tok,
                      "traj_offsets": offsets.astype(np.int32),
                      "traj_lp": np.concatenate(
                          [np.asarray(t[0], dtype=np.float16)
                           for row in traj_rows for t in row]) if n_rows else np.empty(0, np.float16),
                      "traj_ent": np.concatenate(
                          [np.asarray(t[1], dtype=np.float16)
                           for row in traj_rows for t in row]) if n_rows else np.empty(0, np.float16),
                      "traj_top1": np.concatenate(
                          [np.asarray(t[2], dtype=np.float16)
                           for row in traj_rows for t in row]) if n_rows else np.empty(0, np.float16)}
            save_scores(packed, train_frame["id"].tolist(), list(candidates),
                        args.output / "oof_scores.npz",
                        args.output / "oof_scores.csv",
                        prompt_ids=prompt_keys.tolist(),
                        labels=train_frame["model"].tolist(), folds=fold_of)
            summary = {"mode": "oof", "candidates": list(candidates),
                       "backbone": args.backbone, "n_rows": int(n_rows),
                       "balanced_accuracy": _balanced_accuracy(
                           train_frame["model"].tolist(), ll_oof, list(candidates)),
                       "config": template_config.to_json_dict(),
                       "holdout": {"n_rows": manifest["n_holdout_rows"],
                                   "n_prompts": manifest["n_holdout_prompts"]},
                       "note": "ll columns are per-author mean body log-"
                               "likelihoods; OOF rows exclude the pre-split "
                               "external holdout."}
            (args.output / "oof_summary.json").write_text(
                json.dumps(summary, indent=2, default=str) + "\n")
            print(json.dumps(summary, indent=2, default=str), flush=True)
        _dist_barrier(dist_info)
    finally:
        _destroy_distributed(dist_info)


if __name__ == "__main__":
    _main()
