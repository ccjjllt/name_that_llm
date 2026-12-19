"""Encoder reader trainer (ModernBERT / DeBERTa-v3), mirroring train_nextgen_reader.

AutoModel + softmax mix of the last 4 hidden layers + masked mean/max/first/last
pooling -> LayerNorm -> Linear(4H->512) -> GELU -> Dropout -> Linear(512->18),
plus a zero-init residual CLS projection. Modes: Stage-1 prompt split (default),
--stage2 5-fold GroupKFold on prompt_id (oof_logits.npz/metrics.json/per-fold
best/), --full, and --infer-csv/--ckpt/--infer-out inference (probs.parquet +
logits.npz). EMA weights are saved as model.safetensors + config.json. Training
keeps fp32 master weights under bf16/fp16 autocast (GradScaler for fp16);
inference loads the compute dtype directly, e.g. --dtype fp16 on T4.
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Sequence
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch import nn

# Alphabetical 18-class order (official train.csv ``model`` values, sorted).
LABELS: tuple[str, ...] = (
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max")
CHECKPOINT_FORMAT, EMBED_DIM, DROPOUT, WARMUP_RATIO = "ntllm-encoder-reader-v1", 512, 0.1, 0.05
def _log(**kw: Any) -> None:
    print("[encoder] " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    recalls = [float((y_pred[y_true == c] == c).mean()) for c in range(num_classes) if (y_true == c).any()]
    return float(np.mean(recalls)) if recalls else 0.0
def gpu_memory_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
def ensure_pad_token(tokenizer: Any) -> int:
    if tokenizer.pad_token_id is None:
        for attr in ("eos_token", "sep_token", "cls_token", "unk_token"):
            if getattr(tokenizer, attr, None) is not None:
                tokenizer.pad_token = getattr(tokenizer, attr); break
    if tokenizer.pad_token_id is None: raise ValueError("tokenizer needs a pad token")
    return int(tokenizer.pad_token_id)
def encode_texts(tokenizer: Any, texts: Sequence[str], max_len: int) -> list[list[int]]:
    """Encode with special tokens (CLS/SEP) in chunks; raw text untouched."""
    out, texts = [], list(texts)
    for s in range(0, len(texts), 2048):
        enc = tokenizer(texts[s:s + 2048], truncation=True, max_length=max_len, add_special_tokens=True)
        out.extend(list(map(list, enc["input_ids"])))
    return out
def collate_token_batch(token_lists: Sequence[Sequence[int]], pad_id: int,
                        device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
    """Dynamically right-pad to the longest row in this batch."""
    rows = [list(map(int, t)) for t in token_lists]
    if not rows or any(not r for r in rows): raise ValueError("cannot collate an empty batch or empty text")
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long); lengths = torch.empty(len(rows), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row)
        mask[i, :len(row)] = 1; lengths[i] = len(row)
    if device is not None: ids, mask, lengths = ids.to(device), mask.to(device), lengths.to(device)
    return ids, mask, lengths
def _read_frame(path: str) -> pd.DataFrame:
    frame = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    frame["id"] = [f"row_{i}" for i in range(len(frame))] if "id" not in frame else frame["id"].astype(str)
    return frame
def class_weights_for(label_codes: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(label_codes, minlength=num_classes).astype(np.float64)
    return np.where(counts > 0, len(label_codes) / np.maximum(num_classes * counts, 1), 0.0)
def weighted_ce_loss(logits: torch.Tensor, targets: torch.Tensor, *,
                     sample_weight: torch.Tensor | None = None,
                     class_weight: torch.Tensor | None = None,
                     label_smoothing: float = 0.03) -> torch.Tensor:
    """Class-balanced CE: per-row ``sample_weight`` x inverse class freq."""
    per = F.cross_entropy(logits.float(), targets.long(), reduction="none", label_smoothing=float(label_smoothing))
    w = torch.ones_like(per)
    if sample_weight is not None: w = w * sample_weight.float()
    if class_weight is not None: w = w * class_weight[targets.long()].float()
    return (per * w).sum() / w.sum().clamp(min=1e-8)
def make_folds(prompt_ids: np.ndarray, n_splits: int = 5) -> np.ndarray:
    from sklearn.model_selection import GroupKFold
    folds = np.full(len(prompt_ids), -1, dtype=np.int64)
    for fold, (_, valid) in enumerate(GroupKFold(n_splits=n_splits).split(np.zeros(len(prompt_ids)), groups=prompt_ids)): folds[valid] = fold
    return folds
def prompt_split(prompt_ids: np.ndarray, val_frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    prompts = np.unique(prompt_ids); rng.shuffle(prompts); sizes = pd.Series(prompt_ids).value_counts(); val: set[str] = set()
    for p in prompts:
        if sum(int(sizes[q]) for q in val) >= val_frac * len(prompt_ids): break
        val.add(str(p))
    mask = np.array([p in val for p in prompt_ids]); return np.flatnonzero(~mask), np.flatnonzero(mask)
@dataclass
class PassageData:
    ids: np.ndarray; prompt_ids: np.ndarray; label_codes: np.ndarray
    sample_weights: np.ndarray; token_ids: list[list[int]]
    @property
    def token_lens(self) -> np.ndarray: return np.array([len(t) for t in self.token_ids], dtype=np.int64)
    @classmethod
    def from_frame(cls, frame: pd.DataFrame, tokenizer: Any, labels: Sequence[str], max_len: int) -> "PassageData":
        label_col = "model" if "model" in frame else ("label" if "label" in frame else None)
        if label_col is None or "text" not in frame: raise ValueError("training data needs 'text' and 'model' (or 'label') columns")
        codes = pd.Categorical(frame[label_col], categories=list(labels)).codes.astype(np.int64)
        if (codes < 0).any(): raise ValueError(f"labels outside the alphabetical 18: {sorted(set(frame[label_col]) - set(labels))}")
        prompts = frame["prompt_id"].astype(str).to_numpy() if "prompt_id" in frame else np.array([f"row:{i}" for i in range(len(frame))])
        weights = frame["sample_weight"].astype(float).to_numpy() if "sample_weight" in frame else frame["weight"].astype(float).to_numpy() if "weight" in frame else np.ones(len(frame))
        return cls(ids=frame["id"].astype(str).to_numpy(), prompt_ids=prompts.astype(str),
                   label_codes=codes, sample_weights=np.asarray(weights, dtype=np.float64),
                   token_ids=encode_texts(tokenizer, frame["text"].astype(str).tolist(), max_len))
@dataclass
class EncoderConfig:
    base: str; labels: tuple[str, ...] = LABELS; hidden_size: int = 0; num_layers: int = 0
    pool_layers: int = 4; embed_dim: int = EMBED_DIM; dropout: float = DROPOUT; max_len: int = 384
    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}; out["labels"] = list(self.labels)
        return {"format": CHECKPOINT_FORMAT, **out}
    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "EncoderConfig":
        kw = {k: v for k, v in values.items() if k in {f.name for f in fields(cls)}}
        if "labels" in kw: kw["labels"] = tuple(kw["labels"])
        return cls(**kw)
class EncoderHead(nn.Module):
    """Softmax mix of the last 4 hidden layers -> pooled MLP; zero-init CLS residual."""
    def __init__(self, hidden_size: int, *, pool_layers: int = 4, num_classes: int = 18, embed_dim: int = EMBED_DIM, dropout: float = DROPOUT):
        super().__init__(); self.hidden_size = int(hidden_size)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(int(pool_layers))])
        self.depth_logits = nn.Parameter(torch.zeros(int(pool_layers)))
        self.pool_norm = nn.LayerNorm(4 * hidden_size); self.proj = nn.Linear(4 * hidden_size, embed_dim)
        self.activation = nn.GELU(); self.dropout = nn.Dropout(float(dropout)); self.classifier = nn.Linear(embed_dim, num_classes)
        self.cls_proj = nn.Linear(hidden_size, embed_dim)  # residual CLS projection
        nn.init.zeros_(self.cls_proj.weight); nn.init.zeros_(self.cls_proj.bias)
    def forward(self, hidden_states: Sequence[torch.Tensor], attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        selected = list(hidden_states)[-4:] if len(self.norms) == 4 else list(hidden_states)[-len(self.norms):]
        if len(selected) != len(self.norms): raise ValueError(f"need {len(self.norms)} hidden layers, got {len(selected)}")
        mixed = sum(w * norm(h.float()) for w, norm, h in zip(torch.softmax(self.depth_logits.float(), dim=0), self.norms, selected))
        mask = attention_mask.float(); lengths = mask.sum(1).clamp(min=1).long()
        mean_pool = (mixed * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        max_pool = mixed.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
        rows = torch.arange(mixed.shape[0], device=mixed.device); first_token, last_token = mixed[:, 0], mixed[rows, lengths - 1]
        pooled = torch.cat([mean_pool, max_pool, first_token, last_token], dim=-1)
        embeds = self.dropout(self.activation(self.proj(self.pool_norm(pooled))) + self.cls_proj(first_token))
        return {"logits": self.classifier(embeds), "embeds": embeds}
class EncoderReader(nn.Module):
    """AutoModel backbone (autocast) + EncoderHead in fp32."""
    def __init__(self, backbone: nn.Module, head: EncoderHead, *, config: EncoderConfig,
                 device: torch.device | str = "cpu", compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__(); self.backbone, self.head, self.config = backbone, head, config
        self.device, self.compute_dtype = torch.device(device), compute_dtype
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", dtype=self.compute_dtype, enabled=(self.compute_dtype != torch.float32 and self.device.type == "cuda")):
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        return self.head(hidden, attention_mask)
def build_reader(base: str, *, device: torch.device | str = "cuda:0",
                 compute_dtype: torch.dtype = torch.bfloat16,
                 load_dtype: torch.dtype | None = None, labels: Sequence[str] = LABELS,
                 max_len: int = 384, pool_layers: int = 0) -> tuple[EncoderReader, Any]:
    """Build tokenizer + reader. Training passes load_dtype=fp32 (master weights).

    If ``base`` is a local directory containing ``config.json`` without pretrained
    weight files (e.g., an offline Kaggle ``hf_base/`` bundle), the backbone is
    instantiated from config so the trained checkpoint tensors can be loaded into it.
    """
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    dev = torch.device(device); load_dt = load_dtype if load_dtype is not None else compute_dtype
    base_path = Path(str(base))
    local_only = base_path.is_dir()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=local_only); ensure_pad_token(tokenizer)
    has_weights = local_only and (
        any(base_path.glob("*.safetensors")) or any(base_path.glob("*.bin"))
    )
    if local_only and (base_path / "config.json").is_file() and not has_weights:
        cfg = AutoConfig.from_pretrained(base, local_files_only=True)
        try: backbone = AutoModel.from_config(cfg, dtype=load_dt, attn_implementation="sdpa")
        except Exception: backbone = AutoModel.from_config(cfg, attn_implementation="eager")
        backbone = backbone.to(dtype=load_dt)
    else:
        try: backbone = AutoModel.from_pretrained(base, dtype=load_dt, attn_implementation="sdpa", local_files_only=local_only)
        except Exception: backbone = AutoModel.from_pretrained(base, dtype=load_dt, attn_implementation="eager", local_files_only=local_only)
    hidden = int(getattr(backbone.config, "hidden_size", 0) or backbone.get_input_embeddings().embedding_dim)
    num_layers = int(getattr(backbone.config, "num_hidden_layers", 0) or 0); n_pool = int(pool_layers) if pool_layers else min(4, num_layers or 4)
    config = EncoderConfig(base=base, labels=tuple(labels), hidden_size=hidden, num_layers=num_layers, pool_layers=n_pool, max_len=int(max_len))
    head = EncoderHead(hidden, pool_layers=n_pool, num_classes=len(labels))
    reader = EncoderReader(backbone, head, config=config, device=dev, compute_dtype=compute_dtype)
    return reader.to(dev), tokenizer
class EMA:
    """EMA of all trainable params; the shadow lives on each param's device."""
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay); self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}
    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow: self.shadow[n].mul_(self.decay).add_(p.detach().float(), alpha=1.0 - self.decay)
    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow: backup[n] = p.data; p.data = self.shadow[n].to(device=p.device, dtype=p.dtype)
        return backup
    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for n, p in model.named_parameters():
            if n in backup: p.data = backup[n]
def _checkpoint_file(path: str | Path) -> tuple[Path, Path | None]:
    """Resolve a checkpoint dir/file (model.safetensors, model.pt, or best/ under a dir)."""
    p = Path(path)
    names = ("model.safetensors", "model.pt", "best/model.safetensors", "best/model.pt",
             "adapter_and_head.safetensors", "best/adapter_and_head.safetensors")
    cands = [p] if p.is_file() else [p / n for n in names] if p.is_dir() else []
    for cand in cands:
        if cand.is_file():
            cfg = cand.parent / "config.json"; return cand, (cfg if cfg.is_file() else None)
    raise FileNotFoundError(f"no model.safetensors/model.pt checkpoint at {path}")
def load_checkpoint_tensors(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    file, _ = _checkpoint_file(checkpoint)
    if file.suffix == ".safetensors":
        from safetensors.torch import load as load_safetensors_bytes
        # Sequential buffered read avoids 4KB mmap page-fault stalls on Kaggle GCS FUSE
        # (2.27 GB bge-m3 drops from ~36 min mmap -> ~5-10s sequential read).
        t_rd = time.monotonic()
        with open(file, "rb", buffering=16 * 1024 * 1024) as fh:
            raw = fh.read()
        tensors = load_safetensors_bytes(raw)
        del raw
        _log(load_safetensors_s=round(time.monotonic() - t_rd, 2), mb=round(file.stat().st_size / 1e6, 1))
        return tensors
    obj = torch.load(file, map_location="cpu", weights_only=False)  # trusted local checkpoint
    return obj["model"] if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
def load_reader_tensors(reader: EncoderReader, tensors: dict[str, torch.Tensor]) -> tuple[int, list[str]]:
    """Copy matching checkpoint tensors by full parameter name; returns (loaded, missing)."""
    loaded, missing = 0, []
    for name, p in reader.named_parameters():
        value = tensors.get(name) if isinstance(tensors, dict) else None
        if not isinstance(value, torch.Tensor):
            if p.requires_grad: missing.append(name)
            continue
        if tuple(value.shape) != tuple(p.shape): raise ValueError(f"checkpoint shape mismatch for {name}: {tuple(value.shape)} vs {tuple(p.shape)}")
        with torch.no_grad(): p.copy_(value.to(device=p.device, dtype=p.dtype))
        loaded += 1
    return loaded, missing
def save_checkpoint(reader: EncoderReader, directory: str | Path, *, shadow: dict[str, torch.Tensor] | None = None, extra: dict[str, Any] | None = None) -> Path:
    """Save EMA (or live) weights as model.safetensors + config.json."""
    from safetensors.torch import save_file
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    tensors = {n: (shadow[n] if shadow is not None and n in shadow else p).detach().float().cpu().contiguous() for n, p in reader.named_parameters()}
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": CHECKPOINT_FORMAT})
    payload = reader.config.to_dict()
    if extra: payload["metrics"] = extra
    (directory / "config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n"); return directory
@torch.no_grad()
def predict_rows(reader: EncoderReader, token_lists: Sequence[Sequence[int]], pad_id: int, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Length-sorted inference; (logits, embeds) restored to input order."""
    reader.eval(); n = len(token_lists)
    logits = np.empty((n, len(reader.config.labels)), dtype=np.float32); embeds = np.empty((n, reader.config.embed_dim), dtype=np.float32)
    if n == 0: return logits, embeds
    order = np.argsort(np.array([len(t) for t in token_lists]), kind="stable")
    for s in range(0, n, max(1, int(batch_size))):
        chunk = order[s:s + batch_size]
        ids, mask, _ = collate_token_batch([token_lists[int(i)] for i in chunk], pad_id, device=reader.device)
        out = reader(ids, mask)
        logits[chunk] = out["logits"].float().cpu().numpy(); embeds[chunk] = out["embeds"].float().cpu().numpy()
    return logits, embeds
def train_one_run(reader: EncoderReader, data: PassageData, train_idx: np.ndarray,
                  val_idx: np.ndarray | None, *, pad_id: int, out_dir: str | Path,
                  args: argparse.Namespace, run_label: str,
                  init_tensors: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    device, num_classes = reader.device, len(reader.config.labels); rng = np.random.default_rng(args.seed); token_lens = data.token_lens
    cw = torch.as_tensor(class_weights_for(data.label_codes[train_idx], num_classes), device=device, dtype=torch.float32)
    if init_tensors: loaded, missing = load_reader_tensors(reader, init_tensors); _log(run=run_label, init_loaded=loaded, init_missing=len(missing))
    backbone_params, head_params = [], []
    for n, p in reader.named_parameters():
        if p.requires_grad: (backbone_params if n.startswith("backbone.") else head_params).append(p)
    optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}], weight_decay=args.weight_decay, fused=(device.type == "cuda"))
    batches_per_epoch = max(1, math.ceil(len(train_idx) / max(1, args.batch_size)))
    total_steps = max(1, math.ceil(batches_per_epoch * args.epochs / max(1, args.grad_accum))); warmup = max(1, int(total_steps * WARMUP_RATIO))
    def lr_lambda(step: int) -> float:  # cosine decay after linear warmup
        if step < warmup: return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * min((step - warmup) / max(1, total_steps - warmup), 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16" and device.type == "cuda"))
    ema = EMA(reader, decay=args.ema_decay); out_dir = Path(out_dir); (out_dir / "best").mkdir(parents=True, exist_ok=True); best_ba = -1.0
    def predict_ema() -> tuple[np.ndarray, np.ndarray]:
        was_training, backup = reader.training, ema.apply_to(reader)
        try: return predict_rows(reader, [data.token_ids[int(r)] for r in val_idx], pad_id, args.batch_size)
        finally: ema.restore(reader, backup); reader.train(was_training)
    step = rows_seen = tokens_seen = 0; start = time.monotonic()
    for epoch in range(int(args.epochs)):
        reader.train()
        order = np.asarray(train_idx)[np.argsort(token_lens[np.asarray(train_idx)], kind="stable")]  # length-sorted, dynamic padding
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        batches = [batches[i] for i in rng.permutation(len(batches))]; accum = 0; loss_val = float("nan")
        for batch_no, rows in enumerate(batches):
            rows = np.asarray(rows); ids, mask, _ = collate_token_batch([data.token_ids[int(r)] for r in rows], pad_id, device=device)
            targets = torch.as_tensor(data.label_codes[rows], device=device); weights = torch.as_tensor(data.sample_weights[rows], device=device, dtype=torch.float32)
            loss = weighted_ce_loss(reader(ids, mask)["logits"], targets, sample_weight=weights, class_weight=cw, label_smoothing=args.label_smoothing)
            loss_val = float(loss.detach()); rows_seen += len(rows); tokens_seen += int(mask.sum()); accum += 1
            scaler.scale(loss / max(1, args.grad_accum)).backward()
            if accum < args.grad_accum and batch_no < len(batches) - 1: continue
            accum = 0
            if scaler.is_enabled(): scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in reader.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            optimizer.zero_grad(set_to_none=True); ema.update(reader); step += 1
            if step % max(1, args.log_every) == 0:
                elapsed = max(time.monotonic() - start, 1e-9); eta = max(0, total_steps - step) * elapsed / max(1, step)
                _log(run=run_label, epoch=epoch, step=step, loss=round(loss_val, 4),
                     lr=round(float(scheduler.get_last_lr()[0]), 8),
                     tok_s=round(tokens_seen / elapsed, 1), rows_s=round(rows_seen / elapsed, 2),
                     gpu_mb=round(gpu_memory_mb(device), 1), eta_s=round(eta, 1))
            if getattr(args, "save_every", 0) > 0 and step % int(args.save_every) == 0:
                save_checkpoint(reader, out_dir / "latest", shadow=ema.shadow, extra={"step": step, "epoch": epoch})
        ba = None
        if val_idx is not None and len(val_idx):
            logits, _ = predict_ema(); ba = balanced_accuracy(data.label_codes[val_idx], logits.argmax(1), num_classes)
        _log(run=run_label, epoch_done=epoch, val_ba=None if ba is None else round(ba, 4), step=step)
        if ba is not None and ba > best_ba: best_ba = ba; save_checkpoint(reader, out_dir / "best", shadow=ema.shadow, extra={"val_ba": ba, "step": step, "epoch": epoch})
    if best_ba < 0: save_checkpoint(reader, out_dir / "best", shadow=ema.shadow, extra={"step": step, "val_ba": None})  # --full: final EMA
    result: dict[str, Any] = {"best_ba": None if best_ba < 0 else best_ba, "steps": step}
    if val_idx is not None and len(val_idx):
        logits, embeds = predict_ema()
        result.update({"val_logits": logits, "val_embeds": embeds, "val_ba_ema": balanced_accuracy(data.label_codes[val_idx], logits.argmax(1), num_classes)})
    return result
def run_inference(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> None:
    if not args.ckpt: raise ValueError("--ckpt is required with --infer-csv")
    _, cfg_path = _checkpoint_file(args.ckpt)
    config = EncoderConfig.from_dict(json.loads(cfg_path.read_text())) if cfg_path else EncoderConfig(base=args.base, labels=LABELS, max_len=args.max_len)
    base = args.base if getattr(args, "_base_explicit", False) else (config.base or args.base)
    max_len_use = int(args.max_len) if getattr(args, "_max_len_explicit", False) else int(config.max_len or args.max_len)
    reader, tokenizer = build_reader(base, device=device, compute_dtype=dtype, load_dtype=dtype,
                                     labels=config.labels, max_len=max_len_use,
                                     pool_layers=config.pool_layers)
    pad_id = ensure_pad_token(tokenizer); loaded, missing = load_reader_tensors(reader, load_checkpoint_tensors(args.ckpt))
    if missing: _log(warn=f"{len(missing)} checkpoint params missing; kept pretrained values")
    _log(ckpt=str(args.ckpt), loaded=loaded, base=base, max_len=max_len_use)
    frame = _read_frame(args.infer_csv)
    if "text" not in frame: raise ValueError("infer csv needs a 'text' column")
    token_lists = encode_texts(tokenizer, frame["text"].astype(str).tolist(), max_len_use); ids = frame["id"].astype(str).to_numpy()
    start = time.monotonic(); logits, embeds = predict_rows(reader, token_lists, pad_id, args.batch_size); elapsed = max(time.monotonic() - start, 1e-9)
    lp = torch.log_softmax(torch.as_tensor(logits), dim=1).numpy().astype(np.float32)
    out_path = Path(args.infer_out) if args.infer_out else Path("infer_out")
    out_dir = out_path.parent if out_path.suffix in (".parquet", ".npz") else out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = {f"prob__{label}": np.exp(lp[:, j]) for j, label in enumerate(config.labels)}
    pd.DataFrame({"id": ids, **probs}).to_parquet(out_dir / "probs.parquet", index=False)
    np.savez(out_dir / "logits.npz", ids=ids, lp=lp, embeds=embeds.astype(np.float32))
    tokens = int(sum(len(t) for t in token_lists)); _log(infer_done=True, rows=len(ids), tok_s=round(tokens / elapsed, 1), rows_s=round(len(ids) / elapsed, 2), gpu_mb=round(gpu_memory_mb(device), 1), out=str(out_dir))
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train/infer encoder readers (ModernBERT/DeBERTa).")
    opts: list[tuple[str, dict[str, Any]]] = [
        ("--base", dict(default="answerdotai/ModernBERT-large", help="HF id/local path, e.g. microsoft/deberta-v3-large")),
        ("--train-csv", dict(default="data/train.csv", help=".csv or .parquet")), ("--out", dict(default="runs/encoder_reader")),
        ("--stage2", dict(action="store_true", help="strict 5-fold GroupKFold on prompt_id -> oof_logits.npz + metrics.json")),
        ("--full", dict(action="store_true", help="train on all rows (final model)")), ("--init-from", dict(default=None, help="warm-start from Stage-1 best dir or best/model.pt")),
        ("--epochs", dict(type=int, default=2)), ("--max-len", dict(type=int, default=384)), ("--batch-size", dict(type=int, default=32)),
        ("--grad-accum", dict(type=int, default=1)), ("--lr", dict(type=float, default=2e-5, help="backbone LR")), ("--head-lr", dict(type=float, default=2e-4)),
        ("--weight-decay", dict(type=float, default=0.01)), ("--label-smoothing", dict(type=float, default=0.03)), ("--ema-decay", dict(type=float, default=0.995)),
        ("--dtype", dict(choices=("bf16", "fp16", "fp32"), default="bf16")), ("--val-frac", dict(type=float, default=0.02, help="prompt-grouped val frac when neither --stage2 nor --full")),
        ("--max-rows", dict(type=int, default=0, help="debug cap on rows (0 = all)")), ("--log-every", dict(type=int, default=50)),
        ("--save-every", dict(type=int, default=0, help="save periodic EMA checkpoint to out/latest every N steps")),
        ("--grad-checkpoint", dict(action="store_true", help="enable backbone gradient checkpointing")),
        ("--seed", dict(type=int, default=42)),
        ("--device", dict(default="cuda:0" if torch.cuda.is_available() else "cpu")), ("--infer-csv", dict(default=None, help=".csv or .parquet; enables inference")),
        ("--ckpt", dict(default=None, help="checkpoint dir/file for inference")), ("--infer-out", dict(default="infer_out", help="output dir for probs.parquet + logits.npz"))]
    for name, kw in opts: p.add_argument(name, **kw)
    args = p.parse_args(argv); raw = list(argv) if argv is not None else sys.argv[1:]
    args._base_explicit = any(a == "--base" or a.startswith("--base=") for a in raw)
    args._max_len_explicit = any(a == "--max-len" or a.startswith("--max-len=") for a in raw); return args
def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv); set_seed(args.seed); device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if args.infer_csv: run_inference(args, device, dtype); return
    frame = _read_frame(args.train_csv)
    if args.max_rows: frame = frame.head(args.max_rows).reset_index(drop=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base); ensure_pad_token(tokenizer)
    data = PassageData.from_frame(frame, tokenizer, LABELS, args.max_len); del tokenizer
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    init_tensors = load_checkpoint_tensors(args.init_from) if args.init_from else None
    def build() -> tuple[EncoderReader, Any]:
        r, t = build_reader(args.base, device=device, compute_dtype=dtype,
                            load_dtype=torch.float32, labels=LABELS, max_len=args.max_len)
        if getattr(args, "grad_checkpoint", False) and hasattr(r.backbone, "gradient_checkpointing_enable"):
            r.backbone.gradient_checkpointing_enable()
        return r, t
    if args.stage2 and not args.full:
        folds = make_folds(data.prompt_ids, n_splits=5)
        oof_logits = np.full((len(data.ids), len(LABELS)), np.nan, dtype=np.float32); oof_embeds = np.full((len(data.ids), EMBED_DIM), np.nan, dtype=np.float32); per_fold: dict[str, Any] = {}
        for fold in range(5):
            val_idx = np.flatnonzero(folds == fold); reader, tok = build()
            result = train_one_run(reader, data, np.flatnonzero(folds != fold), val_idx,
                                   pad_id=ensure_pad_token(tok), out_dir=out_dir / f"fold{fold}",
                                   args=args, run_label=f"stage2-fold{fold}", init_tensors=init_tensors)
            oof_logits[val_idx] = result["val_logits"]; oof_embeds[val_idx] = result["val_embeds"]
            per_fold[str(fold)] = {k: result[k] for k in ("best_ba", "val_ba_ema", "steps") if k in result}; del reader, tok
            if device.type == "cuda": torch.cuda.empty_cache()
        covered = ~np.isnan(oof_logits[:, 0]); lp = np.full_like(oof_logits, np.nan)
        if covered.any(): lp[covered] = oof_logits[covered] - torch.logsumexp(torch.as_tensor(oof_logits[covered]), dim=1).numpy()[:, None]
        np.savez(out_dir / "oof_logits.npz", ids=data.ids[covered], lp=lp[covered],
                 embeds=oof_embeds[covered], labels=data.label_codes[covered],
                 folds=folds[covered], label_names=np.array(list(LABELS)))
        summary = {"per_fold": per_fold,
                   "pooled_ba": balanced_accuracy(data.label_codes[covered],
                                                  np.nanargmax(oof_logits[covered], axis=1),
                                                  len(LABELS)) if covered.any() else None,
                   "rows": int(covered.sum())}
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n"); _log(stage2_done=True, pooled_ba=summary["pooled_ba"], rows=int(covered.sum())); return
    reader, tok = build(); pad_id = ensure_pad_token(tok)
    if args.full: train_idx, val_idx, run_dir, run_label = np.arange(len(data.ids)), None, out_dir / "full", "full"
    elif args.val_frac and args.val_frac > 0: train_idx, val_idx = prompt_split(data.prompt_ids, args.val_frac, np.random.default_rng(args.seed)); run_dir, run_label = out_dir / "stage1", "stage1"
    else: train_idx, val_idx, run_dir, run_label = np.arange(len(data.ids)), None, out_dir / "stage1", "stage1"
    result = train_one_run(reader, data, train_idx, val_idx, pad_id=pad_id, out_dir=run_dir, args=args, run_label=run_label, init_tensors=init_tensors)
    (run_dir / "run_metrics.json").write_text(
        json.dumps({k: v for k, v in result.items() if k in ("best_ba", "val_ba_ema", "steps")}, indent=2) + "\n")
    _log(done=True, best=result.get("best_ba"), val_ba_ema=result.get("val_ba_ema"))
if __name__ == "__main__":
    main()
