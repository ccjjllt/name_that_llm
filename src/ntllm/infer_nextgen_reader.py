"""Ultra-fast offline inference for next-gen readers on Kaggle 2xT4.

The base model (NF4/FP16, internet off) is loaded **once**; every trained
``adapter_and_head.safetensors`` checkpoint is then swapped in by copying
its LoRA + head tensors and scored sequentially.  Layouts:

- ``split``: one model sharded across cuda:0/1 (27B/31B/32B NF4).
- ``replicate``: dual workers, one full replica per GPU (8B/12B/14B),
  row/group shards scored in parallel and merged in input order.
- ``single``: one GPU (or CPU for smoke checks).

Batches are length-sorted with a padded-token budget, halved automatically
on CUDA OOM, and guarded by a hard wall-clock ``--deadline_s``: rows not
reached in time are emitted with uniform log-probs and zero embeds (with a
warning) instead of missing output rows.  Outputs are ``.npz`` files with
``ids``, ``lp`` (log-softmax), ``embeds``, ``labels`` (+ ``logits``,
``label_names``; group modes also save clean ``single_logits`` /
``single_lp`` from the isolated forward_single pass).

Group modes take ``--groups-csv`` with columns ``id,group_id[,w]`` (``w`` is
the per-row mean co-prompt probability; pairs use ``sqrt(w_i w_j)``).
``set_group`` re-evaluates the Set Transformer head on those predicted
groups; ``causal_group`` packs each group (<=4) and averages forward and
reverse passage orders.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:  # package import (normal) ...
    from .train_nextgen_reader import (
        GroupExample, PassageData, build_reader, chunk_sorted_by_length,
        collate_token_batch, encode_texts, ensure_pad_token, load_checkpoint_tensors,
        load_reader_tensors, pack_causal_batch, read_checkpoint_config, separator_ids,
    )
except ImportError:  # ... or same-directory script execution on Kaggle
    from train_nextgen_reader import (  # type: ignore[no-redef]
        GroupExample, PassageData, build_reader, chunk_sorted_by_length,
        collate_token_batch, encode_texts, ensure_pad_token, load_checkpoint_tensors,
        load_reader_tensors, pack_causal_batch, read_checkpoint_config, separator_ids,
    )


def _log(**kw: Any) -> None:
    print("[infer] " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def _deadline_hit(deadline_abs: float | None) -> bool:
    return deadline_abs is not None and time.monotonic() >= deadline_abs


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    z = torch.as_tensor(np.asarray(logits, dtype=np.float32))
    return torch.log_softmax(z, dim=-1).numpy().astype(np.float32)


# --------------------------------------------------------------------------
# T4 (sm_75) gated-delta fallback + pre-sharded NF4 assembly / prefetch
# --------------------------------------------------------------------------
def _plain_torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64,
                                       initial_state=None, output_final_state=False,
                                       use_qk_l2norm_in_kernel=False, **_kwargs):
    """Pure-PyTorch gated delta rule fallback (safe on T4 sm_75).

    Recurrent form of the chunked rule; ``chunk_size`` is accepted only for
    FLA/transformers API compatibility. No Triton/Hopper kernels are used.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = F.normalize(query, p=2, dim=-1, eps=1e-6)
        key = F.normalize(key, p=2, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g)]
    query = query * (1.0 / (query.shape[-1] ** 0.5))
    batch, heads, seq_len, _ = key.shape
    state = (torch.zeros(batch, heads, key.shape[-1], value.shape[-1],
                         device=key.device, dtype=torch.float32)
             if initial_state is None else initial_state.float())
    out = torch.zeros(batch, heads, seq_len, value.shape[-1],
                      device=key.device, dtype=torch.float32)
    for t in range(seq_len):
        state = state * g[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
        k_t, v_t, q_t = key[:, :, t], value[:, :, t], query[:, :, t]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, t].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    final = state if output_final_state else None
    return out.transpose(1, 2).contiguous().to(initial_dtype), final


def install_t4_gated_delta_fallback(device: torch.device | str | None = None) -> bool:
    """Force the pure-PyTorch chunked gated delta rule on pre-Ampere CUDA.

    On Tesla T4 (sm_75, capability < (8, 0)) the FLA/Triton
    ``chunk_gated_delta_rule`` must never be invoked. Called automatically
    before loading a qwen3_5 / Qwen3.8-27B model; returns True if patched.
    """
    try:
        # Capability query is authoritative: it raises cleanly without CUDA.
        if device is not None:
            dev = torch.device(device)
            if dev.type != "cuda":
                return False
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            if torch.cuda.get_device_capability(idx) >= (8, 0):
                return False
        else:
            caps = [torch.cuda.get_device_capability(i)
                    for i in range(torch.cuda.device_count())]
            if not caps or not any(c < (8, 0) for c in caps):
                return False
    except Exception:
        return False
    modeling_qwen3_5 = sys.modules.get(
        "transformers.models.qwen3_5.modeling_qwen3_5")
    if modeling_qwen3_5 is None:
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as modeling_qwen3_5
        except ImportError:
            return False
    torch_chunk_gated_delta_rule = getattr(
        modeling_qwen3_5, "torch_chunk_gated_delta_rule", None)
    if callable(torch_chunk_gated_delta_rule):
        modeling_qwen3_5.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        _log(t4_gated_delta_fallback="torch_chunk_gated_delta_rule")
        return True
    if hasattr(modeling_qwen3_5, "chunk_gated_delta_rule"):
        modeling_qwen3_5.chunk_gated_delta_rule = _plain_torch_chunk_gated_delta_rule
        _log(t4_gated_delta_fallback="plain_torch_chunk_gated_delta_rule")
        return True
    return False


def _is_qwen35_backbone(name: Any) -> bool:
    s = str(name or "").lower()
    return any(tok in s for tok in ("qwen3_5", "qwen3.5", "qwen3_8", "qwen3.8"))


def _parse_shard_dirs(value: Any) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        parts = str(value).split(",")
    else:
        parts = []
        for item in value:
            parts.extend(str(item).split(","))
    return [Path(p.strip()) for p in parts if p.strip()]


def _find_shard_files(shard_dirs: Any) -> list[Path]:
    files: list[Path] = []
    for d in _parse_shard_dirs(shard_dirs):
        found = sorted(d.glob("model-*.safetensors"))
        single = d / "model.safetensors"
        if not found and single.is_file():
            found = [single]
        if not found:
            raise FileNotFoundError(f"no model-*.safetensors shards in {d}")
        files.extend(found)
    return files


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if os.path.lexists(dst):
        return
    try:
        os.symlink(str(src.absolute()), str(dst))
    except OSError:
        shutil.copy2(src, dst)


def _safetensors_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"truncated safetensors header in {path}")
        header = json.loads(f.read(struct.unpack("<Q", raw)[0]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"bad safetensors header in {path}")
    return header


def _preread_files(file_paths: Sequence[Any], *, workers: int = 8,
                   chunk_bytes: int = 4 * 1024 * 1024) -> int:
    """Parallel multi-threaded byte-range prefetch into the OS page cache."""
    paths = [Path(p) for p in file_paths if Path(p).is_file()]
    if not paths:
        return 0
    total = sum(p.stat().st_size for p in paths)

    def _touch(path: Path) -> int:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                for off in range(0, size, chunk_bytes):
                    os.posix_fadvise(fd, off, min(chunk_bytes, size - off),
                                     os.POSIX_FADV_WILLNEED)
            read_total, offset = 0, 0
            while offset < size:
                n = min(chunk_bytes, size - offset)
                if hasattr(os, "pread"):
                    chunk = os.pread(fd, n, offset)
                else:
                    os.lseek(fd, offset, os.SEEK_SET)
                    chunk = os.read(fd, n)
                if not chunk:
                    break
                offset += len(chunk)
                read_total += len(chunk)
            return read_total
        finally:
            os.close(fd)

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(paths)))) as ex:
        list(ex.map(_touch, paths))
    _log(preread_files=len(paths), preread_bytes=int(total))
    return int(total)


def assemble_nf4_shard_dir(shard_dirs, config_dir, out_dir) -> Path:
    """Assemble pre-sharded NF4 weights into one loadable model directory.

    Symlinks ``model-*.safetensors`` shards from ``shard_dirs``, writes a
    merged/built ``model.safetensors.index.json``, and links/copies the
    config+tokenizer files from ``config_dir`` (local dir, or HF id whose
    config/tokenizer are materialised from cache). The copied ``config.json``
    keeps any pre-quantized ``quantization_config``; loading with
    ``quant="nf4"`` then merges it with the explicit BitsAndBytes config on
    transformers' pre_quantized path -- weights are never re-quantized.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs = _parse_shard_dirs(shard_dirs)
    shard_files = _find_shard_files(dirs)
    seen: dict[str, Path] = {}
    for src in shard_files:
        src = src.absolute()
        prev = seen.get(src.name)
        if prev is not None and prev != src:
            raise ValueError(f"duplicate shard basename {src.name}: {prev} vs {src}")
        seen[src.name] = src
        _symlink_or_copy(src, out / src.name)
    weight_map: dict[str, str] = {}
    index_meta: dict[str, Any] = {}
    candidates = list(dirs)
    if config_dir is not None and Path(config_dir).is_dir():
        candidates.append(Path(config_dir))
    for cand in candidates:
        idx = cand / "model.safetensors.index.json"
        if not idx.is_file():
            continue
        try:
            payload = json.loads(idx.read_text())
        except Exception:
            continue
        wm = payload.get("weight_map") if isinstance(payload, dict) else None
        if isinstance(wm, dict):
            weight_map.update({str(k): str(v) for k, v in wm.items()})
        meta = payload.get("metadata") if isinstance(payload, dict) else None
        if isinstance(meta, dict) and meta.get("total_size"):
            index_meta = meta
    total_size: int | None = None
    if weight_map and set(weight_map.values()) <= set(seen):
        try:
            total_size = int(index_meta.get("total_size") or 0) or None
        except (TypeError, ValueError):
            total_size = None
    else:
        weight_map, total_size = {}, 0
        for name, src in seen.items():
            try:
                header = _safetensors_header(src)
            except Exception:
                continue
            for tensor, info in header.items():
                if tensor == "__metadata__":
                    continue
                weight_map[str(tensor)] = name
                try:
                    start, end = info.get("data_offsets", [0, 0])
                    total_size += int(end) - int(start)
                except Exception:
                    pass
    config_root = Path(config_dir) if config_dir is not None else None
    if config_root is not None and config_root.is_dir():
        for entry in sorted(config_root.iterdir()):
            if not entry.is_file():
                continue
            if entry.name.startswith("model") and (
                    entry.name.endswith(".safetensors")
                    or entry.name.endswith(".safetensors.index.json")):
                continue
            _symlink_or_copy(entry, out / entry.name)
        if not (out / "config.json").exists():
            _log(warn=f"no config.json found in config_dir {config_root}")
    elif config_root is not None:
        try:
            from transformers import AutoConfig, AutoTokenizer
            AutoConfig.from_pretrained(str(config_root), local_files_only=True).save_pretrained(out)
            AutoTokenizer.from_pretrained(str(config_root), local_files_only=True).save_pretrained(out)
        except Exception as exc:
            raise FileNotFoundError(
                f"config_dir {config_root!r} is not a local directory and its "
                "config/tokenizer are not cached; pass a local --base dir") from exc
    else:
        raise ValueError("config_dir is required to assemble an NF4 shard dir")
    index_path = out / "model.safetensors.index.json"
    if index_path.is_symlink():
        index_path.unlink()
    index_path.write_text(json.dumps(
        {"metadata": {"total_size": int(total_size or 0)}, "weight_map": weight_map},
        indent=2) + "\n")
    _log(nf4_assembled=str(out), shards=len(seen), tensors=len(weight_map))
    return out


# --------------------------------------------------------------------------
# Input / groups
# --------------------------------------------------------------------------
def _read_input(path: str) -> tuple[np.ndarray, list[str], list[str] | None, list[int]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "text" not in frame:
        raise ValueError("input csv needs a 'text' column")
    ids = (frame["id"].astype(str).to_numpy() if "id" in frame
           else np.array([str(i) for i in range(len(frame))]))
    if len(set(ids.tolist())) != len(ids):
        _log(warn="input ids are not unique; merge-by-id assumes uniqueness")
    texts = frame["text"].astype(str).tolist()
    true_labels: list[str] | None = None
    for col in ("model", "label"):
        if col in frame and frame[col].astype(str).str.strip().ne("").all():
            true_labels = frame[col].astype(str).tolist()
            break
    approx = [max(1, len(t.split())) for t in texts]
    return ids, texts, true_labels, approx


def _load_groups(path: str | None, ids: np.ndarray,
                 true_labels: list[str] | None) -> tuple[list[list[int]], np.ndarray, list[str]]:
    """Units = predicted prompt groups (global row indices) in input order."""
    n = len(ids)
    group_of = np.array([f"single:{i}" for i in range(n)], dtype=object)
    w_of = np.ones(n, dtype=np.float32)
    if path:
        gframe = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = {c.lower(): c for c in gframe.columns}
        if "id" not in cols or "group_id" not in cols:
            raise ValueError("groups csv needs columns id,group_id[,w]")
        pos = {str(v): i for i, v in enumerate(ids)}
        for _, row in gframe.iterrows():
            i = pos.get(str(row[cols["id"]]))
            if i is None:
                continue
            group_of[i] = str(row[cols["group_id"]])
            if "w" in cols:
                try:
                    w_of[i] = float(row[cols["w"]])
                except ValueError:
                    pass
    order: dict[str, list[int]] = {}
    for i, g in enumerate(group_of):
        order.setdefault(str(g), []).append(i)
    units = list(order.values())
    prompts = [str(group_of[i]) for i in range(n)]
    return units, w_of, prompts


def _w_matrix(unit: list[int], w_of: np.ndarray) -> torch.Tensor:
    w = np.clip(w_of[unit].astype(np.float64), 0.0, 1.0)
    mat = np.sqrt(np.outer(w, w))
    np.fill_diagonal(mat, 1.0)
    return torch.as_tensor(mat, dtype=torch.float32)


def _estimate_billions(base: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*b(?:\b|[-_])", base.lower())
    return float(m.group(1)) if m else 0.0


def _needs_split_layout(*texts: Any) -> bool:
    """True for 27B/31B/32B backbones by config name OR model path.

    Matches ``27b``/``31b``/``32b`` (not preceded/followed by a digit, so
    ``127b``/``14b`` never match) and bare ``q27``/``q31``/``q32`` path
    tokens such as ``q27_nf4``.
    """
    s = " ".join(str(t).lower() for t in texts if t)
    return bool(re.search(r"(?<![0-9])(27|31|32)b(?![0-9])", s)
                or re.search(r"(?<![A-Za-z0-9])q(27|31|32)(?![0-9])", s))


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    """Defensive ReaderConfig field access (legacy v26 and v27 alike)."""
    return getattr(cfg, name, default)


def _resolve_cfg_has_bos(cfg: Any) -> bool:
    """has_bos from the checkpoint config, never from a local base path.

    Stored ``has_bos`` wins; legacy checkpoints whose stored value is
    False (field absent at save time) fall back to the derivation
    ``boundary_tokens and "gemma" in backbone`` -- matching
    ``train_nextgen_reader.resolve_has_bos`` semantics without depending
    on the local Kaggle directory name passed as ``base``.
    """
    stored = bool(_cfg_get(cfg, "has_bos", False))
    if stored:
        return True
    return bool(_cfg_get(cfg, "boundary_tokens", False)) and (
        "gemma" in str(_cfg_get(cfg, "backbone", "") or "").lower())


def _reader_set_head(reader: Any) -> Any:
    """Set-group head via legacy ``set_head`` or v27 ``head_type`` naming."""
    head = getattr(reader, "set_head", None)
    if head is not None:
        return head
    head_type = str(_cfg_get(getattr(reader, "config", None), "head_type", "") or "")
    if "set" in head_type.lower():
        for attr in ("head", "set_transformer", "group_head"):
            head = getattr(reader, attr, None)
            if head is not None:
                return head
    return None


def _pack_causal_batch(reader: Any, groups: Any, data: Any, pad_id: int,
                       eos_id: int, sep_id: int, max_len: int):
    """pack_causal_batch passthrough; spans stay opaque to forward_causal.

    Legacy spans are 3-tuples ``(b, start, end)``; v27 spans are explicit
    4-tuples ``(b, body_start, body_end, eos_pos)``.  Both are passed
    through untouched (pack and reader come from the same
    train_nextgen_reader module); a ``boundary_tokens`` kwarg is forwarded
    only when the loaded packer and reader config both support it.
    """
    kw: dict[str, Any] = {}
    try:
        params = inspect.signature(pack_causal_batch).parameters
    except (TypeError, ValueError):
        params = {}
    boundary = _cfg_get(getattr(reader, "config", None), "boundary_tokens", None)
    if boundary is not None and "boundary_tokens" in params:
        kw["boundary_tokens"] = boundary
    has_bos = _cfg_get(getattr(reader, "config", None), "has_bos", None)
    if has_bos is not None and "has_bos" in params:
        kw["has_bos"] = bool(has_bos)
    return pack_causal_batch(groups, data, pad_id, eos_id, sep_id, max_len,
                             reader.device, **kw)


# --------------------------------------------------------------------------
# Batched forward with OOM halving + deadline
# --------------------------------------------------------------------------
@torch.inference_mode()
def _encode_subset(reader: Any, token_ids: list[list[int]], token_lens: np.ndarray,
                   subset: np.ndarray, pad_id: int, *, token_budget: int,
                   max_rows: int, deadline_abs: float | None,
                   hit: dict[str, bool]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reader.eval()
    n, hidden = len(subset), reader.config.hidden_size
    h = np.zeros((n, reader.config.embed_dim), dtype=np.float32)
    style = np.zeros((n, 4, hidden), dtype=np.float32)
    logits = np.zeros((n, len(reader.config.labels)), dtype=np.float32)  # uniform fallback
    if n == 0:
        return h, style, logits
    local_lens = token_lens[subset]
    queue = chunk_sorted_by_length(np.arange(n), local_lens, token_budget, max_rows)
    head = 0
    while head < len(queue):
        batch = queue[head]
        if _deadline_hit(deadline_abs):
            hit["deadline"] = True
            break
        rows = subset[batch]
        try:
            ids, mask, _ = collate_token_batch([token_ids[int(r)] for r in rows],
                                               pad_id, device=reader.device)
            out = reader.forward_single(ids, mask)
        except torch.OutOfMemoryError:
            _empty_cache(reader.device)
            if len(batch) <= 1:
                raise
            mid = len(batch) // 2
            queue[head:head + 1] = [batch[:mid], batch[mid:]]
            _log(oom_halving=batch.shape[0], to=mid)
            continue
        h[batch] = out["h"].float().cpu().numpy()
        style[batch] = out["style_tokens"].float().cpu().numpy()
        logits[batch] = out["logits_single"].float().cpu().numpy()
        head += 1
    if head < len(queue):
        hit["deadline"] = True
    return h, style, logits


@torch.inference_mode()
def _causal_predict(reader: Any, data: PassageData, units: list[list[int]],
                    subset_pos: dict[int, int], pad_id: int, eos_id: int, sep_id: int,
                    *, token_budget: int, max_len: int, deadline_abs: float | None,
                    hit: dict[str, bool]) -> tuple[np.ndarray, np.ndarray]:
    reader.eval()
    n = len(subset_pos)
    logits = np.zeros((n, len(reader.config.labels)), dtype=np.float32)
    embeds = np.zeros((n, reader.config.embed_dim), dtype=np.float32)
    counts = np.zeros(n, dtype=np.float32)
    # Chunk groups to <=4 passages (training size) and sort by packed length.
    chunks: list[list[int]] = []
    for unit in units:
        for s in range(0, len(unit), 4):
            chunks.append(unit[s:s + 4])
    chunks.sort(key=lambda u: sum(len(data.token_ids[r]) for r in u), reverse=True)
    queue: list[list[list[int]]] = []
    current: list[list[int]] = []
    current_tokens = 0
    for chunk in chunks:
        est = max(1, sum(len(data.token_ids[r]) for r in chunk))
        if current and current_tokens + est > token_budget:
            queue.append(current)
            current, current_tokens = [], 0
        current.append(chunk)
        current_tokens += est
    if current:
        queue.append(current)
    qi = 0
    while qi < len(queue):
        batch_units = queue[qi]
        if _deadline_hit(deadline_abs):
            hit["deadline"] = True
            break
        snapshot = (logits.copy(), embeds.copy(), counts.copy())
        try:
            for reverse in (False, True):
                groups = []
                for chunk in batch_units:
                    grow = chunk[::-1] if reverse else list(chunk)
                    groups.append(GroupExample(
                        rows=tuple(grow), prompts=tuple(str(data.prompt_ids[r]) for r in grow),
                        kind="pure", clean_blocks=(),
                        w=np.ones((len(grow), len(grow)), np.float32)))
                ids, mask, spans, flat = _pack_causal_batch(
                    reader, groups, data, pad_id, eos_id, sep_id, max_len)
                out = reader.forward_causal(ids, mask, spans)
                for j, r in enumerate(flat):
                    i = subset_pos[int(r)]
                    logits[i] += out["logits"][j].float().cpu().numpy()
                    counts[i] += 1
                    if not reverse:
                        embeds[i] = out["h"][j].float().cpu().numpy()
        except torch.OutOfMemoryError:
            logits, embeds, counts = snapshot  # undo any half-finished reverse pass
            _empty_cache(reader.device)
            if len(batch_units) <= 1:
                raise
            mid = len(batch_units) // 2
            queue[qi:qi + 1] = [batch_units[:mid], batch_units[mid:]]
            _log(oom_halving_causal=len(batch_units), to=mid)
            continue
        qi += 1
    if qi < len(queue):
        hit["deadline"] = True
    logits /= np.maximum(counts, 1)[:, None]
    return logits, embeds


def _save_npz(path: Path, ids: np.ndarray, logits: np.ndarray, embeds: np.ndarray,
              labels_out: np.ndarray, label_names: Sequence[str],
              single_logits: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "ids": np.asarray(ids).astype(str), "lp": _log_softmax_np(logits),
        "embeds": np.asarray(embeds, dtype=np.float32),
        "labels": np.asarray(labels_out).astype(str),
        "logits": np.asarray(logits, dtype=np.float32),
        "label_names": np.asarray(list(label_names)).astype(str),
    }
    if single_logits is not None:
        single = np.asarray(single_logits, dtype=np.float32)
        arrays["single_logits"] = single
        arrays["single_lp"] = _log_softmax_np(single)
    np.savez(path, **arrays)


# --------------------------------------------------------------------------
# Core: one base model, many checkpoints scored sequentially
# --------------------------------------------------------------------------
def run_checkpoints(*, args: argparse.Namespace, subset: np.ndarray,
                    units: list[list[int]], w_of: np.ndarray, prompts: list[str],
                    input_ids: np.ndarray, texts: list[str],
                    true_labels: list[str] | None,
                    output_paths: list[Path], device_map: Any,
                    deadline_abs: float | None, start: float,
                    worker_device: str | None = None) -> dict[str, Any]:
    checkpoints = [Path(p) for p in args.checkpoints]
    configs = [read_checkpoint_config(p) for p in checkpoints]
    cfg0 = configs[0]
    modes = {c.mode for c in configs}
    if len(modes) > 1:
        raise ValueError(f"checkpoints disagree on mode: {modes}")
    mode = args.mode or cfg0.mode
    if mode not in modes and args.mode is None:
        mode = cfg0.mode
    if args.mode and args.mode not in modes:
        raise ValueError(f"--mode {args.mode} but checkpoints are {modes}")
    for c in configs[1:]:
        if (c.hidden_size, c.embed_dim, c.set_dim, c.labels, c.num_layers,
                tuple(c.layer_indices),
                _cfg_get(c, "head_type", None), _cfg_get(c, "boundary_tokens", None),
                _resolve_cfg_has_bos(c)) != \
                (cfg0.hidden_size, cfg0.embed_dim, cfg0.set_dim, cfg0.labels, cfg0.num_layers,
                 tuple(cfg0.layer_indices),
                 _cfg_get(cfg0, "head_type", None), _cfg_get(cfg0, "boundary_tokens", None),
                 _resolve_cfg_has_bos(cfg0)):
            raise ValueError("checkpoints have incompatible architectures for one loaded base")
    base = args.base or cfg0.backbone
    quant = args.quant or cfg0.quant or "nf4"
    _nf4_shards = _parse_shard_dirs(getattr(args, "nf4_shards", None))
    _assembled_nf4 = getattr(args, "_assembled_nf4_dir", None)
    if _nf4_shards and not _assembled_nf4:
        # Direct run_checkpoints call; main() normally assembles once pre-workers.
        if getattr(args, "preread", False):
            _preread_files(_find_shard_files(_nf4_shards))
        _assembled_nf4 = str(assemble_nf4_shard_dir(
            _nf4_shards, base, tempfile.mkdtemp(prefix="ntllm_nf4_")))
        args._assembled_nf4_dir = _assembled_nf4
        args._nf4_config_dir = str(base)
    if _assembled_nf4:
        base = str(_assembled_nf4)
        # Pre-quantized NF4 shards: keep quant="nf4" (merged, never re-quantized).
        quant = "nf4"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    # Replicate workers: build/place everything on the assigned worker
    # device (cuda:1 for worker 1), never the shared args.device (cuda:0).
    device = torch.device(worker_device or args.device)
    if device.type == "cuda" and _is_qwen35_backbone(
            " ".join(str(x) for x in (getattr(args, "_nf4_config_dir", None),
                                      args.base, cfg0.backbone, base) if x)):
        install_t4_gated_delta_fallback(device)
    _build_kwargs: dict[str, Any] = dict(
        backbone_name=base, mode=mode, quant=quant, compute_dtype=dtype, device=device,
        device_map=device_map, local_files_only=args.local_files_only,
        attn_implementation=args.attn, gradient_checkpointing=False,
        keep_layers=cfg0.keep_layers, use_lora=True, lora_r=cfg0.lora_r,
        lora_alpha=cfg0.lora_alpha, lora_dropout=cfg0.lora_dropout,
        lora_targets=list(cfg0.lora_targets) or None, embed_dim=cfg0.embed_dim,
        set_dim=cfg0.set_dim, dropout=0.0, pool_fractions=cfg0.pool_fractions,
        labels=cfg0.labels, max_len=cfg0.max_len, max_packed_len=cfg0.max_packed_len)
    try:
        _build_params = inspect.signature(build_reader).parameters
    except (TypeError, ValueError):
        _build_params = {}
    for _field in ("head_type", "boundary_tokens", "has_bos"):  # v27-only, when supported
        # has_bos comes from the checkpoint (resolved), never the local base path.
        _val = _resolve_cfg_has_bos(cfg0) if _field == "has_bos" else _cfg_get(cfg0, _field, None)
        if _val is not None and _field in _build_params:
            _build_kwargs[_field] = _val
    reader, tokenizer = build_reader(**_build_kwargs)
    reader.eval()
    pad_id = ensure_pad_token(tokenizer)
    eos_id, sep_id = separator_ids(tokenizer)
    max_len = args.max_len or cfg0.max_len
    # Encode only this worker's rows (global indexing preserved via PassageData).
    token_ids: list[list[int]] = [[] for _ in range(len(texts))]
    _enc_kw: dict[str, Any] = {}
    try:
        _enc_params = inspect.signature(encode_texts).parameters
    except (TypeError, ValueError):
        _enc_params = {}
    if "boundary_tokens" in _enc_params:  # v27 boundary tokenization
        _enc_kw["boundary_tokens"] = bool(_cfg_get(cfg0, "boundary_tokens", False))
    if "has_bos" in _enc_params:  # checkpoint-resolved, path-independent
        _enc_kw["has_bos"] = _resolve_cfg_has_bos(cfg0)
    if "backbone_name" in _enc_params:
        _enc_kw["backbone_name"] = _cfg_get(cfg0, "backbone", None) or base
    encoded = encode_texts(tokenizer, [texts[int(r)] for r in subset.tolist()], max_len,
                           **_enc_kw)
    for r, toks in zip(subset.tolist(), encoded):
        token_ids[int(r)] = toks
    token_lens = np.array([len(t) for t in token_ids], dtype=np.int64)
    data = PassageData(ids=np.arange(len(texts)).astype(str),
                       prompt_ids=np.array(prompts, dtype=object),
                       label_codes=np.zeros(len(texts), dtype=np.int64),
                       sample_weights=np.ones(len(texts)), word_lens=np.ones(len(texts), np.int64),
                       token_ids=token_ids, texts=texts)
    subset_pos = {int(r): i for i, r in enumerate(subset.tolist())}
    subset_units = [[r for r in unit if int(r) in subset_pos] for unit in units]
    subset_units = [u for u in subset_units if u]
    token_budget = args.max_tokens_per_batch
    max_rows = args.batch_size or args.max_rows_per_batch
    summary: dict[str, Any] = {}
    for ckpt, cfg, out_path in zip(checkpoints, configs, output_paths):
        t0 = time.monotonic()
        tensors = load_checkpoint_tensors(ckpt)
        loaded, missing = load_reader_tensors(reader, tensors)
        if missing:
            _log(warn=f"{ckpt}: {len(missing)} trainable params missing from checkpoint")
        _log(checkpoint=str(ckpt), loaded=loaded, rows=len(subset),
             gpu_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0)
        hit = {"deadline": False}
        single_logits_to_save: np.ndarray | None = None
        if _deadline_hit(deadline_abs):
            hit["deadline"] = True
            logits = np.zeros((len(subset), len(cfg.labels)), dtype=np.float32)
            embeds = np.zeros((len(subset), reader.config.embed_dim), dtype=np.float32)
        else:
            reader.eval()
            if mode == "causal_group":
                logits, embeds = _causal_predict(
                    reader, data, subset_units, subset_pos, pad_id, eos_id, sep_id,
                    token_budget=token_budget, max_len=args.max_packed_len or cfg.max_packed_len,
                    deadline_abs=deadline_abs, hit=hit)
                # Mirror train _single_passage_logits (forward_single,
                # zero peer context): save single_logits/single_lp next
                # to the grouped lp/logits for Stage-A/3b/3c routing.
                _h_s, _style_s, single_logits_to_save = _encode_subset(
                    reader, token_ids, token_lens, subset, pad_id,
                    token_budget=token_budget, max_rows=max_rows,
                    deadline_abs=deadline_abs, hit=hit)
            else:
                h, style, single_logits = _encode_subset(
                    reader, token_ids, token_lens, subset, pad_id,
                    token_budget=token_budget, max_rows=max_rows,
                    deadline_abs=deadline_abs, hit=hit)
                logits, embeds = single_logits, h
                if mode == "set_group":
                    single_logits_to_save = single_logits
                _set_head = _reader_set_head(reader)
                if mode == "set_group" and _set_head is not None and not hit["deadline"]:
                    logits = single_logits.copy()
                    with torch.inference_mode():
                        for unit in subset_units:
                            if len(unit) == 1:
                                continue
                            for s in range(0, len(unit), 8):
                                chunk = unit[s:s + 8]
                                if len(chunk) == 1:
                                    continue
                                pos = [subset_pos[int(r)] for r in chunk]
                                out = _set_head(
                                    torch.as_tensor(h[pos], device=device),
                                    torch.as_tensor(style[pos], device=device),
                                    [int(token_lens[int(r)]) for r in chunk],
                                    [len(chunk)], [_w_matrix(chunk, w_of).to(device)],
                                    torch.as_tensor(single_logits[pos], device=device))
                                logits[pos] = out["logits"].float().cpu().numpy()
        if hit["deadline"]:
            _log(warn=f"deadline reached during {ckpt}; remaining rows uniform")
        if true_labels is not None:
            labels_out = np.array([true_labels[int(r)] for r in subset.tolist()])
        else:
            labels_out = np.array(list(cfg.labels))[logits.argmax(axis=1)]
        _save_npz(out_path, np.asarray(input_ids)[subset], logits, embeds,
                  labels_out, cfg.labels, single_logits=single_logits_to_save)
        elapsed = max(time.monotonic() - t0, 1e-9)
        toks = int(token_lens[subset].sum())
        _log(checkpoint_done=ckpt.name, elapsed_s=round(elapsed, 1),
             tok_s=round(toks / elapsed, 1), rows_s=round(len(subset) / elapsed, 2),
             total_elapsed_s=round(time.monotonic() - start, 1))
        summary[ckpt.name] = {"seconds": round(elapsed, 2), "deadline_hit": bool(hit["deadline"])}
    return summary


# --------------------------------------------------------------------------
# Replicate (dual-worker) plumbing
# --------------------------------------------------------------------------
def _worker_entry(payload: dict[str, Any]) -> None:
    args = argparse.Namespace(**payload["args"])
    # Each replicate worker builds/places tensors on its OWN device.
    args.device = payload["device"]
    ids, texts, true_labels, _ = _read_input(args.input)
    units, w_of, prompts = _load_groups(args.groups_csv, ids, true_labels)
    subset = np.array(sorted(payload["subset"]), dtype=np.int64)
    out_dir = Path(payload["out_dir"])
    output_paths = [out_dir / f"{Path(p).stem}_w{payload['worker']}.npz" for p in args.checkpoints]
    run_checkpoints(args=args, subset=subset, units=units, w_of=w_of, prompts=prompts,
                    input_ids=ids, texts=texts, true_labels=true_labels,
                    output_paths=output_paths,
                    device_map={"": torch.device(payload["device"])},
                    deadline_abs=payload["deadline_abs"], start=payload["start"],
                    worker_device=payload["device"])


def _output_paths(args: argparse.Namespace, checkpoints: list[Path]) -> list[Path]:
    if args.out_dir:
        out_dir = Path(args.out_dir)
        return [out_dir / f"{p.stem}.npz" for p in checkpoints]
    if args.out and len(checkpoints) == 1:
        return [Path(args.out)]
    if args.out:
        out_dir = Path(args.out)
        return [out_dir / f"{p.stem}.npz" for p in checkpoints]
    return [Path(f"{p.stem}.npz") for p in checkpoints]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Next-gen reader inference (Kaggle 2xT4, offline).")
    p.add_argument("--input", required=True, help="csv with id,text[,model]")
    p.add_argument("--checkpoints", nargs="+", required=True,
                   help="one or more adapter_and_head.safetensors checkpoint dirs")
    p.add_argument("--groups-csv", default=None, help="id,group_id[,w] predicted prompt groups")
    p.add_argument("--base", default=None, help="override base model for all checkpoints")
    p.add_argument("--nf4-shards", default=None,
                   help="comma-separated dirs with model-*.safetensors NF4 shards; "
                        "assembled (symlinks+index+config/tokenizer from --base) and "
                        "loaded with quant=nf4")
    p.add_argument("--preread", action="store_true",
                   help="parallel prefetch of shard files into the OS page cache before loading")
    p.add_argument("--mode", choices=("single", "set_group", "causal_group"), default=None)
    p.add_argument("--quant", choices=("nf4", "none"), default=None,
                   help="default: checkpoint config (nf4 expected on T4)")
    p.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16",
                   help="FP16 compute on T4 (no BF16/FP8 acceleration)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--layout", choices=("auto", "single", "split", "replicate"), default="auto",
                   help="split=shard one model over GPUs; replicate=dual workers")
    p.add_argument("--max-tokens-per-batch", type=int, default=8192)
    p.add_argument("--max-rows-per-batch", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=0, help="alias cap on rows/batch (0=auto)")
    p.add_argument("--deadline-s", type=float, default=0.0,
                   help="hard wall-clock budget in seconds (0 = no deadline)")
    p.add_argument("--max-len", type=int, default=0, help="0 = checkpoint max_len")
    p.add_argument("--max-packed-len", type=int, default=0, help="0 = checkpoint value")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--local-files-only", action="store_true", help="Kaggle offline models dir")
    p.add_argument("--out", default=None, help="output .npz (single ckpt) or directory")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    start = time.monotonic()
    deadline_abs = (start + args.deadline_s) if args.deadline_s and args.deadline_s > 0 else None
    ids, texts, true_labels, approx_words = _read_input(args.input)
    units, w_of, prompts = _load_groups(args.groups_csv, ids, true_labels)
    checkpoints = [Path(p) for p in args.checkpoints]
    output_paths = _output_paths(args, checkpoints)
    cfg0 = read_checkpoint_config(checkpoints[0])
    base = args.base or cfg0.backbone
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    layout = args.layout
    if layout == "auto":
        # Check cfg.backbone AND the model path (e.g. q27_nf4) for 27/31/32B.
        _large = (_needs_split_layout(cfg0.backbone, base, args.base)
                  or _estimate_billions(base) >= 20
                  or _estimate_billions(str(cfg0.backbone)) >= 20)
        layout = "split" if n_gpu >= 2 and _large else \
            ("replicate" if n_gpu >= 2 else "single")
    _log(layout=layout, gpus=n_gpu, mode=args.mode or cfg0.mode, rows=len(ids),
         groups=len(units), deadline_s=args.deadline_s or None)
    _nf4_shards = _parse_shard_dirs(getattr(args, "nf4_shards", None))
    if _nf4_shards:
        if args.preread:
            _preread_files(_find_shard_files(_nf4_shards))
        _assembled = assemble_nf4_shard_dir(
            _nf4_shards, base, tempfile.mkdtemp(prefix="ntllm_nf4_"))
        args._nf4_config_dir = str(base)
        args._assembled_nf4_dir = str(_assembled)
        args.base = str(_assembled)
        args.quant = "nf4"
    elif getattr(args, "preread", False) and Path(base).is_dir():
        _local = sorted(Path(base).glob("model*.safetensors"))
        _local = [p for p in _local if not p.name.endswith(".index.json")]
        if _local:
            _preread_files(_local)
    all_rows = np.arange(len(ids), dtype=np.int64)
    if layout == "replicate" and n_gpu >= 2:
        # Greedy token-balanced assignment of whole units to workers.
        unit_cost = [sum(int(approx_words[r]) for r in u) for u in units]
        shards: list[list[int]] = [[] for _ in range(n_gpu)]
        shard_cost = [0] * n_gpu
        for unit, cost in sorted(zip(units, unit_cost), key=lambda t: -t[1]):
            w = int(np.argmin(shard_cost))
            shards[w].extend(unit)
            shard_cost[w] += cost
        out_parent = output_paths[0].parent
        out_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="nextgen_replicate_", dir=str(out_parent)) as tmp:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            procs = []
            for wi, shard in enumerate(shards):
                payload = {"args": vars(args), "subset": sorted(shard), "out_dir": tmp,
                           "worker": wi, "device": f"cuda:{wi}",
                           "deadline_abs": deadline_abs, "start": start}
                proc = ctx.Process(target=_worker_entry, kwargs={"payload": payload})
                proc.start()
                procs.append(proc)
            for proc in procs:
                proc.join()
                if proc.exitcode not in (0, None):
                    raise RuntimeError(f"replicate worker failed with exit code {proc.exitcode}")
            # Merge shards in input order per checkpoint.
            pos = {str(v): i for i, v in enumerate(ids)}
            for ckpt, final_path in zip(checkpoints, output_paths):
                merged: dict[str, dict[str, np.ndarray]] = {}
                for wi in range(n_gpu):
                    part = Path(tmp) / f"{ckpt.stem}_w{wi}.npz"
                    with np.load(part, allow_pickle=False) as z:
                        for key in z.files:
                            merged.setdefault(key, {})[wi] = z[key]
                ids_m = np.array([str(ids[i]) for i in range(len(ids))])
                arrays: dict[str, np.ndarray] = {}
                for key, by_worker in merged.items():
                    first = next(iter(by_worker.values()))
                    if key in ("ids", "labels"):
                        arr = np.empty(len(ids), dtype=first.dtype)
                        for wi, vals in by_worker.items():
                            part_ids = np.load(Path(tmp) / f"{ckpt.stem}_w{wi}.npz",
                                               allow_pickle=False)["ids"].astype(str)
                            for j, idi in enumerate(part_ids):
                                arr[pos[str(idi)]] = vals[j]
                        arrays[key] = arr
                    elif key in ("label_names",):
                        arrays[key] = first
                    else:
                        arr = np.zeros((len(ids),) + first.shape[1:], dtype=first.dtype)
                        for wi, vals in by_worker.items():
                            part_ids = np.load(Path(tmp) / f"{ckpt.stem}_w{wi}.npz",
                                               allow_pickle=False)["ids"].astype(str)
                            for j, idi in enumerate(part_ids):
                                arr[pos[str(idi)]] = vals[j]
                        arrays[key] = arr
                final_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(final_path, **arrays)
                _log(merged=str(final_path))
        _log(done=True, elapsed_s=round(time.monotonic() - start, 1))
        return
    device_map: Any = "auto" if layout == "split" else {"": torch.device(args.device)}
    if layout == "split" and n_gpu < 2:
        _log(warn="split requested but <2 GPUs; falling back to single")
        device_map = {"": torch.device(args.device)}
    summary = run_checkpoints(
        args=args, subset=all_rows, units=units, w_of=w_of, prompts=prompts,
        input_ids=ids, texts=texts, true_labels=true_labels, output_paths=output_paths,
        device_map=device_map, deadline_abs=deadline_abs, start=start)
    _log(done=True, elapsed_s=round(time.monotonic() - start, 1), summary=json.dumps(summary))


if __name__ == "__main__":
    main()
