"""Token-Level Trajectory Sequence Reader (Codex §5.4).

A small (50k-200k parameter) multi-scale Conv1D sequence model over
per-token, multi-channel likelihood trajectories. Two modes:

- ``multiclass``: ordinary classification over stacked per-model channels
  (e.g. 3-way GLM-5.3 / GLM-5.3-Flash / non-GLM, or 18-way over Family-CLM
  per-author log-likelihood trajectories).
- ``pairwise``: sibling-pair scoring with an *antisymmetric* head
  ``D_ab = (f(v_ab) - f(v_ba)) / 2`` so ``D_ba = -D_ab`` exactly, where
  ``v_ba`` is ``v_ab`` with the two candidates' channels swapped (and
  difference channels such as ``dlp`` sign-flipped).

Channel builders in this module produce the canonical layouts:

- Pairwise (from aligned per-token arrays of two candidate models):
  ``[lp_a, lp_b, dlp, ent_a, ent_b, (m2_a, m2_b), (top1_a, top1_b),
  (z_a, z_b), (logrank_a, logrank_b), pos]`` keeping only channels both
  models provide. ``z = (lp + ent) / sqrt(max(m2 - ent^2, eps))`` and
  ``logrank = log1p(rank)`` follow §5.4 and ``glm_paired_features``.
  IMPORTANT (§5.4 strict requirement 1): per-token channels of two models
  may only be subtracted position-wise when the tokens are aligned
  (same-token tokenization, common byte span, or word boundaries). The
  builders here require equal per-row lengths and raise otherwise; use
  ``glm_paired_features.aligned_rows`` style checks upstream.

- Stacked multiclass: per-model derived channels concatenated plus ``pos``.

Accepted sequence inputs (``train_and_eval_oof`` / ``predict_logprobs``):
a list of ``[L_i, C]`` arrays, a packed ``(flat [total, C], offsets)``
tuple, or a padded ``[N, T, C]`` array together with ``lengths``.

Family-CLM packed inference files (``train_family_clm.py --infer``) use
keys ``ids, authors, ll [N,K], n_tok [N], traj_offsets [N*K+1],
traj_lp/traj_ent/traj_top1`` (fp16, row-major over ``(row, author)``);
``pair_channels_from_clm`` / ``multiclass_channels_from_clm`` convert them.
GLM cache files (``{tag}_scores.npz`` in the public GLM likelihood cache)
use ``scores [total, 4]`` = ``(lp, ent, m2, rank)`` plus ``offsets``;
``load_glm_pair_channels`` reads them.

Training is strict 5-fold ``GroupKFold`` by ``prompt_id`` with an inner
group split for early stopping (the outer fold is never used for model
selection), cosine LR schedule, AdamW weight decay, and returns OOF
log-probabilities plus balanced accuracy / AUC / NLL. Saved reader
weights are fp16 (well under 1 MB) for instant Kaggle inference via
``load_reader``.

Zero-exposure external pretraining (``pretrain_clm_trajectory_reader`` /
``--pretrain-npz [--zero-exposure-only]``): train the stacked multiclass
reader (21 channels for a 4-author CLM) on prompt-disjoint external packed
trajectories, zero-shot evaluate on official packed scores using only that
file's labels (no ``train.csv`` read), and optionally warm-start 5-fold
Stage-2 fine-tuning (``train_clm_trajectory_reader`` / ``init_from=`` in
``train_and_eval_oof``) from ``pretrained.pt``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from fractions import Fraction
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GLM_COLUMNS = ("lp", "ent", "m2", "rank")
CLM_COLUMNS = ("lp", "ent", "top1")
# Canonical derived per-model channels, in builder output order.
DERIVED_ORDER = ("lp", "ent", "m2", "top1", "z", "logrank")


# --------------------------------------------------------------------------
# Channel derivation and builders
# --------------------------------------------------------------------------

def _derive_channels(raw, columns):
    """Per-token dict of derived channels from a ``[L, C]`` raw array."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 1:
        raise ValueError(f"Expected a nonempty [L, C] array, got shape {raw.shape}.")
    if len(columns) != raw.shape[1]:
        raise ValueError(f"columns {columns} do not match array width {raw.shape[1]}.")
    col = {name: i for i, name in enumerate(columns)}
    out = {}
    for name in ("lp", "ent", "m2", "top1"):
        if name in col:
            out[name] = raw[:, col[name]]
    if "z" in col:
        out["z"] = raw[:, col["z"]]
    elif {"lp", "ent", "m2"} <= col.keys():
        lp, ent, m2 = raw[:, col["lp"]], raw[:, col["ent"]], raw[:, col["m2"]]
        out["z"] = np.clip((lp + ent) / np.sqrt(np.maximum(m2 - ent ** 2, 1e-6)), -10.0, 10.0)
    if "rank" in col:
        out["logrank"] = np.log1p(np.maximum(raw[:, col["rank"]], 0.0))
    if "logrank" in col:
        out["logrank"] = raw[:, col["logrank"]]
    if "lp" not in out:
        raise ValueError("Per-token arrays must provide an 'lp' channel.")
    return out


def _pos(length):
    return np.linspace(0.0, 1.0, length) if length > 1 else np.zeros(1)


def build_pair_channels(seqs_a, seqs_b, columns_a=GLM_COLUMNS, columns_b=None,
                        channels=DERIVED_ORDER):
    """Build antisymmetric pair sequences ``v_ab`` from two aligned models.

    ``seqs_a`` / ``seqs_b`` are lists of ``[L_i, C]`` per-token arrays with
    equal lengths per row (aligned-token prerequisite, see module docstring).
    Returns ``(seqs, channel_names, swap_pairs, flip_channels)`` where
    ``swap_pairs`` are ``(idx_a, idx_b)`` channel pairs to exchange and
    ``flip_channels`` (the ``dlp`` channel) must be negated under swapping.
    """
    if columns_b is None:
        columns_b = columns_a
    if len(seqs_a) != len(seqs_b) or not seqs_a:
        raise ValueError("Pair builders need equal, nonempty row lists for both models.")
    rows_a = [_derive_channels(s, columns_a) for s in seqs_a]
    rows_b = [_derive_channels(s, columns_b) for s in seqs_b]
    avail = [c for c in channels
             if all(c in ra and c in rb for ra, rb in zip(rows_a, rows_b))]
    names, swap_pairs, flip_channels = [], [], []
    seqs = []
    for ra, rb in zip(rows_a, rows_b):
        length = len(ra["lp"])
        if len(rb["lp"]) != length:
            raise ValueError("Candidate token sequences are not aligned (different lengths); "
                             "align by shared token / byte span before pairing.")
        cols = []
        for ch in avail:
            cols.append(ra[ch]); cols.append(rb[ch])
            if ch == "lp":
                cols.append(ra[ch] - rb[ch])
        cols.append(_pos(length))
        seqs.append(np.stack(cols, axis=1).astype(np.float32))
    # Channel bookkeeping (independent of rows).
    for ch in avail:
        ia = len(names); names.append(f"{ch}_a")
        ib = len(names); names.append(f"{ch}_b")
        swap_pairs.append((ia, ib))
        if ch == "lp":
            flip_channels.append(len(names)); names.append("dlp")
    names.append("pos")
    return seqs, names, swap_pairs, flip_channels


def build_stacked_channels(seqs_per_model, columns_per_model=None,
                           channels=DERIVED_ORDER):
    """Stack per-model derived channels plus ``pos`` for multiclass mode."""
    if not seqs_per_model or not seqs_per_model[0]:
        raise ValueError("Stacked builder needs at least one model with rows.")
    if columns_per_model is None:
        columns_per_model = [GLM_COLUMNS] * len(seqs_per_model)
    derived = [[_derive_channels(s, c) for s in seqs]
               for seqs, c in zip(seqs_per_model, columns_per_model)]
    n_rows = len(seqs_per_model[0])
    if any(len(s) != n_rows for s in seqs_per_model):
        raise ValueError("All models must provide the same number of rows.")
    avail = [c for c in channels
             if all(c in d for model in derived for d in model)]
    names = [f"m{m}:{ch}" for m in range(len(derived)) for ch in avail] + ["pos"]
    seqs = []
    for i in range(n_rows):
        cols = [derived[m][i][ch] for m in range(len(derived)) for ch in avail]
        length = len(derived[0][i]["lp"])
        if any(len(derived[m][i]["lp"]) != length for m in range(len(derived))):
            raise ValueError("Stacked routes require aligned token lengths per row.")
        cols.append(_pos(length))
        seqs.append(np.stack(cols, axis=1).astype(np.float32))
    return seqs, names


def swap_pair_channels(x, swap_pairs, flip_channels=()):
    """Swap candidate channels of a ``[..., C]`` tensor and negate flips."""
    perm = list(range(x.shape[-1]))
    for a, b in swap_pairs:
        perm[a], perm[b] = b, a
    y = x[..., perm]
    if len(flip_channels):
        y = y.clone()
        y[..., list(flip_channels)] *= -1.0
    return y


def unpack_packed(flat, offsets):
    """Split a packed ``[total, C]`` array by ``offsets`` into row arrays."""
    flat = np.asarray(flat)
    offsets = np.asarray(offsets).astype(np.int64)
    if offsets.ndim != 1 or offsets[0] != 0 or offsets[-1] != len(flat) \
            or (np.diff(offsets) < 0).any():
        raise ValueError("Packed offsets are inconsistent with the flat array.")
    return [flat[s:e] for s, e in zip(offsets[:-1], offsets[1:])]


def load_glm_scores(cache_dir, tag):
    """Read one ``{tag}_scores.npz`` (keys ``scores``/``offsets``) as row lists."""
    with np.load(Path(cache_dir) / f"{tag}_scores.npz", allow_pickle=False) as z:
        scores, offsets = np.asarray(z["scores"]), np.asarray(z["offsets"])
    if scores.ndim != 2 or scores.shape[1] != 4 or not np.isfinite(scores).all():
        raise ValueError(f"{tag} scores must be finite [total, 4] = (lp, ent, m2, rank).")
    return unpack_packed(scores, offsets)


def _convert_glm_rank_to_top1(seqs):
    """``[L, 4]`` ``(lp, ent, m2, rank)`` -> ``(lp, ent, m2, top1)`` rows."""
    converted = []
    for arr in seqs:
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"GLM rows must be [L, 4] = (lp, ent, m2, rank), got {arr.shape}.")
        rank = arr[:, 3]
        top1 = (rank == 0).astype(np.float64)
        converted.append(np.stack([arr[:, 0], arr[:, 1], arr[:, 2], top1], axis=1))
    return converted


def _glm_pair_channels_from_seqs(seqs_a, seqs_b, binary_top1_only=False):
    if binary_top1_only:
        # Drop rank/logrank; DERIVED_ORDER then gives exactly the canonical
        # 12 channels [lp_a, lp_b, dlp, ent_a, ent_b, m2_a, m2_b,
        # top1_a, top1_b, z_a, z_b, pos] (train/test parity with cols4).
        cols = ("lp", "ent", "m2", "top1")
        return build_pair_channels(_convert_glm_rank_to_top1(seqs_a),
                                   _convert_glm_rank_to_top1(seqs_b),
                                   columns_a=cols, columns_b=cols)
    return build_pair_channels(seqs_a, seqs_b)


def load_glm_pair_channels(cache_dir, tag_a="glm53", tag_b="flash", ids=None,
                           binary_top1_only: bool = False):
    """Pair channels from a two-model GLM likelihood cache.

    Rows follow the cache order unless ``ids`` is given, in which case both
    ``{tag}_features.csv`` id orders are used to select/reorder rows. With
    ``binary_top1_only=True`` raw ``rank`` becomes ``top1 = (rank == 0)``
    and ``rank``/``logrank`` are dropped (canonical 12 channels).
    """
    import pandas as pd
    seqs_a, seqs_b = load_glm_scores(cache_dir, tag_a), load_glm_scores(cache_dir, tag_b)
    if ids is not None:
        ids = [str(i) for i in ids]
        picked = []
        for tag, seqs in ((tag_a, seqs_a), (tag_b, seqs_b)):
            npz_path = Path(cache_dir) / f"{tag}_scores.npz"
            with np.load(npz_path, allow_pickle=False) as z:
                if "ids" in z.files:
                    order = [str(x) for x in z["ids"].tolist()]
                else:
                    order = pd.read_csv(Path(cache_dir) / f"{tag}_features.csv",
                                        usecols=["id"], dtype={"id": str})["id"].tolist()
            pos = {row_id: i for i, row_id in enumerate(order)}
            if any(i not in pos for i in ids):
                raise ValueError(f"{tag} cache is missing requested ids.")
            picked.append([seqs[pos[i]] for i in ids])
        seqs_a, seqs_b = picked
    return _glm_pair_channels_from_seqs(seqs_a, seqs_b,
                                       binary_top1_only=binary_top1_only)


def _parse_cols4_series(field):
    text = str(field).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text.strip():
        return np.empty(0, dtype=np.float64)
    toks = [t for t in re.split(r"[\s,]+", text.strip()) if t]
    return np.array([float(t) for t in toks], dtype=np.float64)


def _parse_glm_cols4_tsv(path):
    """Parse one ``glm_stage.py --cols4`` TSV into ``{id: [L, 4]}`` rows.

    Row layout: ``<id>\\t<lp...>\\t<ent...>\\t<m2...>\\t<rank01...>`` with
    each series space-separated inside its tab field; ``rank01`` values are
    stored in the raw-``rank`` column (0 -> top1 1.0, 1 -> top1 0.0).
    """
    path = Path(path)
    rows: dict[str, np.ndarray] = {}
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            _first = parts[0].strip().split()
            if _first and _first[0].lower() == "id":
                continue  # optional header row
            if len(parts) == 5:
                row_id = parts[0].strip()
                cols = [_parse_cols4_series(p) for p in parts[1:]]
                if len({len(c) for c in cols}) != 1:
                    raise ValueError(f"{path}:{lineno}: cols4 series lengths differ "
                                     f"{[len(c) for c in cols]}.")
                arr = (np.stack(cols, axis=1).astype(np.float64) if cols[0].size
                       else np.empty((0, 4), dtype=np.float64))
            elif len(parts) > 5 or len(parts) == 1:
                toks = line.split() if len(parts) == 1 else parts
                row_id = toks[0].strip()
                vals = np.array([float(x) for x in toks[1:]], dtype=np.float64)
                if len(vals) % 4:
                    raise ValueError(f"{path}:{lineno}: expected 4 values per token.")
                length = len(vals) // 4
                blocked, interleaved = vals.reshape(4, length).T, vals.reshape(length, 4)
                def _rank01_ok(a):
                    return bool(np.isin(a[:, 3], [0.0, 1.0]).all()) if length else True
                arr = interleaved if (_rank01_ok(interleaved)
                                      and not _rank01_ok(blocked)) else blocked
                arr = np.asarray(arr, dtype=np.float64)
            else:
                raise ValueError(f"{path}:{lineno}: expected <id>\\t<lp...>\\t<ent...>\\t"
                                 f"<m2...>\\t<rank01...>, got {len(parts)} fields.")
            if row_id in rows and arr.shape[0] == 1:
                # One-token-per-line variant: append in file order.
                rows[row_id] = np.concatenate([rows[row_id], arr], axis=0)
            elif row_id in rows:
                raise ValueError(f"{path}:{lineno}: duplicate id {row_id!r}.")
            else:
                rows[row_id] = arr
    if not rows:
        raise ValueError(f"no data rows in {path}.")
    return rows


def load_glm_cols4_tsv_pair(tsv_a, tsv_b, ids=None):
    """Pair channels from two ``glm_stage.py --cols4`` TSV files.

    ``rank01 == 0`` means ``top1 = 1.0`` and ``rank01 == 1`` means
    ``top1 = 0.0``; rows are aligned to ``ids`` (default: ``tsv_a`` order)
    and per-row token lengths of the two models must match. Uses the exact
    same ``binary_top1_only=True`` builder as ``load_glm_pair_channels``,
    giving bit-identical canonical 12 channels for Kaggle test inference.
    """
    rows_a, rows_b = _parse_glm_cols4_tsv(tsv_a), _parse_glm_cols4_tsv(tsv_b)
    if ids is None:
        ids = list(rows_a)
    ids = [str(i) for i in ids]
    for tag, rows in (("a", rows_a), ("b", rows_b)):
        missing = [i for i in ids if i not in rows]
        if missing:
            raise ValueError(f"cols4 file {tag} is missing {len(missing)} requested ids.")
    seqs_a = [rows_a[i] for i in ids]
    seqs_b = [rows_b[i] for i in ids]
    for row_id, a, b in zip(ids, seqs_a, seqs_b):
        if len(a) != len(b):
            raise ValueError(f"unaligned token lengths for id {row_id}: {len(a)} vs {len(b)}.")
    return _glm_pair_channels_from_seqs(seqs_a, seqs_b, binary_top1_only=True)


# --------------------------------------------------------------------------
# Family-CLM packed inference files
# --------------------------------------------------------------------------

def load_clm_data(source):
    """Load a Family-CLM ``scores.npz`` (dict input is passed through)."""
    if isinstance(source, dict):
        return source
    with np.load(Path(source), allow_pickle=False) as z:
        data = {k: np.asarray(z[k]) for k in z.files}
    for key in ("ll", "n_tok", "traj_offsets", "traj_lp", "traj_ent", "traj_top1"):
        if key not in data:
            raise ValueError(f"CLM scores file is missing '{key}'.")
    return data


def _clm_author_raw(data, author_idx):
    """Per-row ``[L, 3]`` arrays ``(lp, ent, top1)`` for one candidate author."""
    n_rows, n_authors = data["ll"].shape
    flat_offsets = np.asarray(data["traj_offsets"]).astype(np.int64)
    starts = flat_offsets[:-1].reshape(n_rows, n_authors)[:, author_idx]
    ends = flat_offsets[1:].reshape(n_rows, n_authors)[:, author_idx]
    lp = np.asarray(data["traj_lp"], dtype=np.float32)
    ent = np.asarray(data["traj_ent"], dtype=np.float32)
    top1 = np.asarray(data["traj_top1"], dtype=np.float32)
    return [np.stack([lp[s:e], ent[s:e], top1[s:e]], axis=1)
            for s, e in zip(starts, ends)]


def _author_index(data, author):
    authors = [str(a) for a in data["authors"]]
    if author not in authors:
        raise ValueError(f"Author {author!r} not in CLM authors {authors}.")
    return authors.index(author)


def pair_channels_from_clm(source, author_a, author_b):
    """``v_ab`` pair channels from a Family-CLM scores file."""
    data = load_clm_data(source)
    seqs_a = _clm_author_raw(data, _author_index(data, str(author_a)))
    seqs_b = _clm_author_raw(data, _author_index(data, str(author_b)))
    return build_pair_channels(seqs_a, seqs_b, columns_a=CLM_COLUMNS)


def multiclass_channels_from_clm(source, authors=None):
    """Stacked per-author channels + local author contrast + cumulative prefix Bayes factor."""
    data = load_clm_data(source)
    all_authors = [str(a) for a in data["authors"]]
    chosen = [str(a) for a in authors] if authors is not None else all_authors
    seqs = [_clm_author_raw(data, _author_index(data, a)) for a in chosen]
    out_seqs, names = build_stacked_channels(seqs, [CLM_COLUMNS] * len(seqs))
    k = len(chosen)
    if k >= 2:
        idx = [names.index(f"m{j}:lp") for j in range(k)]
        for i, x in enumerate(out_seqs):
            if len(x) == 0:
                out_seqs[i] = np.zeros((0, x.shape[1] + 2 * k), dtype=np.float32)
                continue
            a = x[:, idx].astype(np.float32)
            # Local author contrast: ell_{tm} - logsumexp_j ell_{tj}
            d = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
            # Cumulative prefix Bayes factor scaled by 1/sqrt(t)
            h = np.cumsum(a - a.mean(axis=1, keepdims=True), axis=0)
            t = np.arange(1, len(a) + 1, dtype=np.float32)[:, None]
            out_seqs[i] = np.column_stack((x, d, h / np.sqrt(t))).astype(np.float32)
        names = list(names) + [f"m{j}:{v}" for v in ("d", "h") for j in range(k)]
    return out_seqs, names, chosen


# --------------------------------------------------------------------------
# Sequence normalization / collation
# --------------------------------------------------------------------------

def normalize_sequences(sequences, lengths=None):
    """Normalize list / packed / padded inputs to a list of ``[L, C]`` fp32."""
    if isinstance(sequences, tuple) and len(sequences) == 2:
        seqs = unpack_packed(sequences[0], sequences[1])
    elif isinstance(sequences, np.ndarray):
        if sequences.ndim != 3:
            raise ValueError("Padded input must be [N, T, C]; pass lengths= for arrays.")
        if lengths is None:
            raise ValueError("Padded [N, T, C] input requires lengths=.")
        lengths = np.asarray(lengths).astype(np.int64)
        if lengths.shape != (sequences.shape[0],):
            raise ValueError("lengths shape mismatch with padded input.")
        seqs = [sequences[i, :lengths[i]] for i in range(len(sequences))]
    else:
        seqs = list(sequences)
    if not seqs:
        raise ValueError("Empty sequence list.")
    width = None
    out = []
    for s in seqs:
        s = np.asarray(s, dtype=np.float32)
        if s.ndim != 2 or s.shape[0] < 1:
            raise ValueError("Each sequence must be a nonempty [L, C] array.")
        if width is None:
            width = s.shape[1]
        elif s.shape[1] != width:
            raise ValueError("All sequences must share the same channel count.")
        if not np.isfinite(s).all():
            raise ValueError("Non-finite values in trajectory sequences.")
        out.append(np.ascontiguousarray(s))
    return out


def _truncate(seq, max_len):
    if max_len is None or len(seq) <= max_len:
        return seq
    head = (max_len + 1) // 2
    tail = max_len - head
    return np.concatenate([seq[:head], seq[len(seq) - tail:]], axis=0) if tail else seq[:head]


def _collate(seqs, idx, max_len, device):
    rows = [_truncate(seqs[i], max_len) for i in idx]
    width = rows[0].shape[1]
    total = max(len(r) for r in rows)
    x = np.zeros((len(rows), total, width), dtype=np.float32)
    lengths = np.empty(len(rows), dtype=np.int64)
    for j, r in enumerate(rows):
        x[j, :len(r)] = r
        lengths[j] = len(r)
    mask = np.arange(total)[None, :] < lengths[:, None]
    return (torch.from_numpy(x).to(device), torch.from_numpy(lengths).to(device),
            torch.from_numpy(mask).to(device))


def resolve_device(name="auto"):
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if torch.backends.mps.is_available():
        return torch.backends.mps.device()
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

@dataclass
class ReaderConfig:
    in_channels: int
    n_classes: int = 2
    hidden: int = 64
    kernels: tuple = (3, 7, 15)
    kernel_channels: tuple = (24, 24, 16)
    num_blocks: int = 3
    head_tail: int = 32
    dropout: float = 0.2

    def __post_init__(self):
        if sum(self.kernel_channels) != self.hidden:
            raise ValueError("kernel_channels must sum to hidden (64 total by design).")
        if len(self.kernels) != len(self.kernel_channels):
            raise ValueError("kernels and kernel_channels must align.")
        if self.num_blocks < 1 or self.in_channels < 1 or self.n_classes < 1:
            raise ValueError("Invalid reader configuration.")


class MultiScaleConvBlock(nn.Module):
    """Parallel Conv1d branches (kernels 3/7/15) + 1x1 residual, GELU out."""

    def __init__(self, in_channels, hidden, kernels, kernel_channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, out_ch, k, padding=k // 2)
            for out_ch, k in zip(kernel_channels, kernels)])
        self.residual = nn.Conv1d(in_channels, hidden, 1)

    def forward(self, x):  # [B, C, T]
        y = torch.cat([branch(x) for branch in self.branches], dim=1)
        return F.gelu(y + self.residual(x))


def _masked_mean(h, mask):  # h [B,C,T], mask [B,T] bool
    m = mask.unsqueeze(1).to(h.dtype)
    return (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)


class TrajectoryReader(nn.Module):
    """LayerNorm -> multi-scale Conv1d blocks -> multi-pooling -> linear head."""

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        self.input_norm = nn.LayerNorm(config.in_channels)
        blocks, cin = [], config.in_channels
        for _ in range(config.num_blocks):
            blocks.append(MultiScaleConvBlock(cin, config.hidden,
                                              config.kernels, config.kernel_channels))
            cin = config.hidden
        self.blocks = nn.ModuleList(blocks)
        self.attention = nn.Linear(config.hidden, 1)
        pooled = config.hidden * 5  # mean, max, attention, head, tail
        self.feat_norm = nn.LayerNorm(pooled)
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(pooled, config.n_classes)

    def forward(self, x, lengths=None, mask=None):
        """``x``: [B, T, C] padded; ``lengths`` [B] or boolean ``mask`` [B, T]."""
        if mask is None:
            if lengths is None:
                raise ValueError("forward needs lengths or mask.")
            total = x.shape[1]
            mask = torch.arange(total, device=x.device)[None, :] < lengths.to(x.device)[:, None]
        h = self.input_norm(x) * mask.unsqueeze(-1).to(x.dtype)
        h = h.transpose(1, 2)  # [B, C, T]
        for block in self.blocks:
            h = block(h) * mask.unsqueeze(1).to(h.dtype)
        mean = _masked_mean(h, mask)
        peak = h.masked_fill(~mask.unsqueeze(1), -1e9).amax(dim=2)
        scores = self.attention(h.transpose(1, 2)).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1)
        attended = (h * weights.unsqueeze(1).to(h.dtype)).sum(dim=2)
        pos = torch.arange(x.shape[1], device=x.device)[None, :]
        lens = mask.sum(dim=1, keepdim=True)
        head_mask = mask & (pos < min(self.config.head_tail, x.shape[1]))
        tail_mask = mask & (pos >= (lens - self.config.head_tail).clamp(min=0))
        head = _masked_mean(h, head_mask)
        tail = _masked_mean(h, tail_mask)
        feat = torch.cat([mean, peak, attended, head, tail], dim=1)
        return self.head(self.dropout(self.feat_norm(feat)))

    def forward_pair(self, x, lengths, swap_pairs, flip_channels=()):
        """Antisymmetric score ``D_ab = (f(v_ab) - f(v_ba)) / 2`` (n_classes=1)."""
        if self.config.n_classes != 1:
            raise ValueError("forward_pair requires a 1-logit (pairwise) reader.")
        swapped = swap_pair_channels(x, swap_pairs, flip_channels)
        both = torch.cat([x, swapped], dim=0)
        logits = self.forward(both, lengths=lengths.repeat(2)).squeeze(-1)
        f_ab, f_ba = logits[:x.shape[0]], logits[x.shape[0]:]
        return (f_ab - f_ba) / 2.0

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def save_reader(model, path, meta=None):
    """Save fp16 weights + config/meta (<1 MB for the default reader)."""
    state = {k: (v.detach().cpu().to(torch.float16) if v.is_floating_point()
                 else v.detach().cpu())
             for k, v in model.state_dict().items()}
    payload = {"state_dict": state, "config": asdict(model.config),
               "meta": meta or {}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_reader(path, device="cpu"):
    """Load a ``save_reader`` checkpoint; returns ``(model, meta)`` in eval mode."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = payload["config"]
    config["kernels"] = tuple(config["kernels"])
    config["kernel_channels"] = tuple(config["kernel_channels"])
    model = TrajectoryReader(ReaderConfig(**config))
    state = {k: v.float() if v.is_floating_point() else v
             for k, v in payload["state_dict"].items()}
    model.load_state_dict(state)
    model.to(resolve_device(device)).eval()
    return model, payload.get("meta", {})


@torch.no_grad()
def predict_logprobs(model, sequences, *, mode="multiclass", swap_pairs=None,
                     flip_channels=(), batch_size=128, max_len=512, device=None):
    """OOF-style log-probabilities. Pairwise columns are ``[log p_a, log p_b]``."""
    seqs = normalize_sequences(sequences)
    device = resolve_device(device) if device is not None else next(model.parameters()).device
    model.eval()
    outs = []
    for start in range(0, len(seqs), batch_size):
        idx = range(start, min(start + batch_size, len(seqs)))
        x, lengths, _ = _collate(seqs, list(idx), max_len, device)
        if mode == "pairwise":
            if swap_pairs is None:
                raise ValueError("Pairwise prediction needs swap_pairs.")
            d = model.forward_pair(x, lengths, swap_pairs, flip_channels)
            outs.append(torch.stack([F.logsigmoid(d), F.logsigmoid(-d)], dim=1))
        elif mode == "multiclass":
            outs.append(F.log_softmax(model(x, lengths=lengths).float(), dim=1))
        else:
            raise ValueError(f"Unknown mode {mode!r}.")
    return torch.cat(outs).cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------
# Training (strict GroupKFold OOF)
# --------------------------------------------------------------------------

def _inner_group_split(train_idx, groups, fraction, rng):
    uniq = np.unique(groups[train_idx])
    if len(uniq) < 2:
        raise ValueError("Need at least two prompt groups to split for early stopping.")
    shuffled = rng.permutation(uniq)
    n_val = min(max(1, int(round(fraction * len(uniq)))), len(uniq) - 1)
    val_groups = set(shuffled[:n_val].tolist())
    is_val = np.array([groups[i] in val_groups for i in train_idx])
    return train_idx[~is_val], train_idx[is_val]


def _eval_loss(model, seqs, y, idx, mode, swap_pairs, flip_channels,
               batch_size, max_len, device, sample_weight=None):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            chunk = idx[start:start + batch_size]
            x, lengths, _ = _collate(seqs, chunk.tolist(), max_len, device)
            target = torch.from_numpy(y[chunk]).to(device)
            if mode == "pairwise":
                logits = model.forward_pair(x, lengths, swap_pairs, flip_channels)
                # Labels are class indices (0=a, 1=b); D_ab > 0 favors a, so
                # the BCE target for D is 1{y == 0}.
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), 1.0 - target.float(), reduction="none")
            else:
                logits = model(x, lengths=lengths)
                loss = F.cross_entropy(logits.float(), target, reduction="none")
            total += float(loss.sum()); count += len(chunk)
    return total / max(count, 1)


def _init_source_name(init_from):
    if init_from is None:
        return None
    return str(init_from) if isinstance(init_from, (str, Path)) \
        else type(init_from).__name__


def _load_init_state(model, init_from):
    """Warm-start ``model`` from a reader model, state dict, or checkpoint path.

    Accepts a ``TrajectoryReader``, a raw state dict, a ``save_reader``
    payload dict, or a path to a ``save_reader`` checkpoint. Only tensors
    whose key and shape match are loaded (so e.g. a K-class pretrained head
    is skipped when fine-tuning a (K+1)-class head, while the convolutional
    trunk still warm-starts). Returns ``{"loaded", "skipped"}`` counts and
    raises ``ValueError`` when nothing matches.
    """
    if isinstance(init_from, TrajectoryReader):
        state = init_from.state_dict()
    elif isinstance(init_from, (str, Path)):
        payload = torch.load(Path(init_from), map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    elif isinstance(init_from, dict):
        state = init_from.get("state_dict", init_from) \
            if isinstance(init_from.get("state_dict"), dict) else init_from
    else:
        raise TypeError(
            "init_from must be a TrajectoryReader, state dict, or checkpoint path, "
            f"got {type(init_from).__name__}.")
    target = model.state_dict()
    usable = {}
    for key, value in state.items():
        if key in target and hasattr(value, "shape") \
                and tuple(value.shape) == tuple(target[key].shape):
            usable[key] = value.float() if value.is_floating_point() else value
    if not usable:
        raise ValueError(
            f"init_from {_init_source_name(init_from)!r} has no tensors matching "
            f"the target reader (in_channels={model.config.in_channels}, "
            f"n_classes={model.config.n_classes}); cannot warm-start.")
    model.load_state_dict(usable, strict=False)
    return {"loaded": int(len(usable)), "skipped": int(len(state) - len(usable))}


def _train_one(seqs, y, inner_train, inner_val, *, mode, n_classes, swap_pairs,
               flip_channels, max_epochs, patience, lr, weight_decay, batch_size,
               max_len, device, seed, init_from=None):
    rng = np.random.default_rng(seed)
    config = ReaderConfig(in_channels=seqs[0].shape[1],
                          n_classes=1 if mode == "pairwise" else n_classes)
    torch.manual_seed(seed)
    model = TrajectoryReader(config).to(device)
    if init_from is not None:
        _load_init_state(model, init_from)
    if mode == "pairwise":
        # BCE positive class is author a (y == 0), matching D_ab > 0 => a.
        pos = float((y[inner_train] == 0).sum()); neg = float((y[inner_train] == 1).sum())
        pos_weight = torch.tensor(min(10.0, max(0.1, neg / max(pos, 1.0))),
                                  device=device, dtype=torch.float32)
        loss_fn = lambda logits, t: F.binary_cross_entropy_with_logits(
            logits.float(), 1.0 - t.float(), pos_weight=pos_weight)
    else:
        counts = np.bincount(y[inner_train], minlength=n_classes).astype(np.float64)
        weights = torch.from_numpy((len(inner_train) / np.maximum(counts, 1)
                                    / n_classes)).to(device=device, dtype=torch.float32)
        loss_fn = lambda logits, t: F.cross_entropy(logits.float(), t, weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(inner_train) / batch_size))
    total_steps = max_epochs * steps_per_epoch
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_loss, best_state, best_epoch, stale = math.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(inner_train)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            x, lengths, _ = _collate(seqs, chunk.tolist(), max_len, device)
            target = torch.from_numpy(y[chunk]).to(device)
            optimizer.zero_grad(set_to_none=True)
            if mode == "pairwise":
                logits = model.forward_pair(x, lengths, swap_pairs, flip_channels)
            else:
                logits = model(x, lengths=lengths)
            loss = loss_fn(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); scheduler.step()
        val_loss = _eval_loss(model, seqs, y, inner_val, mode, swap_pairs,
                              flip_channels, batch_size, max_len, device)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu().clone()
                                        for k, v in model.state_dict().items()})
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_loss, config


def _metrics(y_true, logprobs, classes, mode):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    pred = logprobs.argmax(axis=1)
    ba = float(balanced_accuracy_score(y_true, pred))
    nll = float(-logprobs[np.arange(len(y_true)), y_true].mean())
    auc = float("nan")
    try:
        if mode == "pairwise" or logprobs.shape[1] == 2:
            # Binary score for class 1 (columns are [class0, class1]).
            auc = float(roc_auc_score(y_true, logprobs[:, 1] - logprobs[:, 0]))
        else:
            auc = float(roc_auc_score(y_true, np.exp(logprobs),
                                      multi_class="ovr", average="macro"))
    except ValueError:
        pass
    recall = {}
    for ci, name in enumerate(classes):
        rows = y_true == ci
        if rows.any():
            recall[str(name)] = float((pred[rows] == ci).mean())
    return {"balanced_accuracy": ba, "auc": auc, "nll": nll, "per_class_recall": recall}


def train_and_eval_oof(sequences, labels, groups, *, mode="multiclass",
                       classes=None, swap_pairs=None, flip_channels=(),
                       max_epochs=60, patience=10, lr=2e-3, weight_decay=1e-2,
                       batch_size=64, max_len=512, device="auto", seed=0,
                       n_splits=5, inner_val_fraction=0.15, output_dir=None,
                       save_final=True, verbose=True, init_from=None):
    """Strict GroupKFold OOF training by ``groups`` (``prompt_id``).

    Multiclass ``labels`` may be class names (``classes`` inferred sorted)
    or ints. Pairwise labels are class indices 0 = first candidate (``a``),
    1 = second candidate (``b``), with ``D_ab > 0`` favoring ``a``;
    ``swap_pairs``/``flip_channels`` come from ``build_pair_channels``.
    Returns a dict with ``oof_logprobs``, ``metrics``, ``fold_info`` and,
    when ``output_dir`` is set, saved ``fold{k}.pt`` / ``final.pt`` (<1 MB
    fp16 each), ``oof.npz`` and ``summary.json``. ``init_from`` optionally
    warm-starts every fold (and the final model) from a pretrained reader
    (model / state dict / ``save_reader`` checkpoint path; matching-shape
    tensors only, see ``_load_init_state``).
    """
    from sklearn.model_selection import GroupKFold
    seqs = normalize_sequences(sequences)
    labels = np.asarray(labels)
    groups = np.asarray(groups).astype(str)
    if not (len(seqs) == len(labels) == len(groups)):
        raise ValueError("sequences, labels and groups must have equal length.")
    if mode == "pairwise":
        if swap_pairs is None:
            raise ValueError("Pairwise mode needs swap_pairs from build_pair_channels.")
        y = labels.astype(np.int64)
        if not set(np.unique(y)) <= {0, 1} or len(np.unique(y)) < 2:
            raise ValueError("Pairwise labels must be binary 0/1 with both classes present.")
        class_names = [str(c) for c in classes] if classes is not None else ["a", "b"]
        n_classes = 2
    elif mode == "multiclass":
        if classes is None:
            classes = sorted(set(labels.tolist()))
        class_names = [str(c) for c in classes]
        lookup = {c: i for i, c in enumerate(classes)}
        if any(str(v) not in lookup and v not in lookup for v in labels.tolist()):
            # Labels may be ints indexing into classes.
            y = labels.astype(np.int64)
            if y.min() < 0 or y.max() >= len(classes):
                raise ValueError("Integer labels out of range for classes.")
        else:
            y = np.array([lookup[v] if v in lookup else lookup[str(v)] for v in labels.tolist()],
                         dtype=np.int64)
        n_classes = len(classes)
    else:
        raise ValueError(f"Unknown mode {mode!r}.")
    dev = resolve_device(device)
    n_groups = len(np.unique(groups))
    splits = max(2, min(n_splits, n_groups))
    group_kf = GroupKFold(splits)
    oof = np.full((len(seqs), n_classes if mode == "multiclass" else 2), np.nan)
    folds = np.full(len(seqs), -1, dtype=np.int64)
    fold_info, model_paths = [], []
    out_dir = Path(output_dir) if output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    best_epochs = []
    all_idx = np.arange(len(seqs))
    for fold, (tr, va) in enumerate(group_kf.split(all_idx, y, groups)):
        folds[va] = fold
        rng = np.random.default_rng(seed + fold)
        inner_tr, inner_va = _inner_group_split(tr, groups, inner_val_fraction, rng)
        model, best_epoch, best_loss, config = _train_one(
            seqs, y, inner_tr, inner_va, mode=mode, n_classes=n_classes,
            swap_pairs=swap_pairs, flip_channels=flip_channels,
            max_epochs=max_epochs, patience=patience, lr=lr,
            weight_decay=weight_decay, batch_size=batch_size, max_len=max_len,
            device=dev, seed=seed + fold, init_from=init_from)
        logp = predict_logprobs(model, [seqs[i] for i in va], mode=mode,
                                swap_pairs=swap_pairs, flip_channels=flip_channels,
                                batch_size=batch_size, max_len=max_len, device=dev)
        oof[va] = logp
        best_epochs.append(best_epoch)
        info = {"fold": fold, "n_train": int(len(tr)), "n_val": int(len(va)),
                "best_epoch": int(best_epoch), "inner_val_loss": float(best_loss),
                "n_params": int(model.count_parameters()),
                "init_from": _init_source_name(init_from)}
        fold_info.append(info)
        if verbose:
            print(f"[fold {fold}] best_epoch={best_epoch} inner_val_loss={best_loss:.4f} "
                  f"params={info['n_params']}", flush=True)
        if out_dir:
            meta = {"mode": mode, "classes": class_names, "fold": fold,
                    "init_from": _init_source_name(init_from),
                    "swap_pairs": [list(p) for p in swap_pairs] if swap_pairs else None,
                    "flip_channels": list(flip_channels)}
            path = save_reader(model, out_dir / f"fold{fold}.pt", meta)
            model_paths.append(str(path))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if np.isnan(oof).any():
        raise RuntimeError("Some rows were not covered by any OOF fold.")
    metrics = _metrics(y, oof, class_names, mode)
    if save_final and out_dir:
        final_epochs = int(np.clip(np.median(best_epochs) if best_epochs else max_epochs,
                                   3, max_epochs))
        rng = np.random.default_rng(seed)
        inner_tr, inner_va = _inner_group_split(all_idx, groups, inner_val_fraction, rng)
        model, _, _, _ = _train_one(
            seqs, y, inner_tr, inner_va, mode=mode, n_classes=n_classes,
            swap_pairs=swap_pairs, flip_channels=flip_channels,
            max_epochs=final_epochs, patience=0, lr=lr, weight_decay=weight_decay,
            batch_size=batch_size, max_len=max_len, device=dev, seed=seed,
            init_from=init_from)
        meta = {"mode": mode, "classes": class_names, "final": True,
                "init_from": _init_source_name(init_from),
                "swap_pairs": [list(p) for p in swap_pairs] if swap_pairs else None,
                "flip_channels": list(flip_channels)}
        path = save_reader(model, out_dir / "final.pt", meta)
        model_paths.append(str(path))
        fold_info.append({"final_epochs": final_epochs,
                          "n_params": int(model.count_parameters())})
        del model
    result = {"oof_logprobs": oof, "oof_folds": folds, "y": y,
              "classes": class_names, "mode": mode, "metrics": metrics,
              "fold_info": fold_info, "model_paths": model_paths,
              "output_dir": str(out_dir) if out_dir else None}
    if out_dir:
        np.savez(out_dir / "oof.npz", oof_logprobs=oof, folds=folds, y=y,
                 groups=groups, classes=np.array(class_names))
        summary = {"metrics": metrics, "fold_info": fold_info,
                   "mode": mode, "classes": class_names, "model_paths": model_paths}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if verbose:
        print(json.dumps(metrics, indent=2), flush=True)
    return result


# --------------------------------------------------------------------------
# Zero-exposure external pretraining + optional Stage-2 warm start
# --------------------------------------------------------------------------

def _clm_supervised_rows(data, authors):
    """``(y, groups, classes, keep)`` from packed CLM ``model``/``prompt_id``.

    Labels inside ``authors`` give plain K-way classes; any other nonblank
    label maps to an extra ``"Other"`` class (``["Other", *authors]``), like
    the heavyweight-sprint trajectory CNN. Blank-label rows are dropped
    (``keep`` marks rows to retain from the full sequence list).
    """
    if "model" not in data:
        raise ValueError("CLM data needs a 'model' label column for supervised "
                         "reader training (dump it via save_scores labels=...).")
    raw = [str(x).strip() for x in np.asarray(data["model"]).tolist()]
    if "prompt_id" in data:
        groups = np.asarray([str(x).strip() for x in np.asarray(data["prompt_id"]).tolist()])
    elif "ids" in data:
        groups = np.asarray([str(x) for x in np.asarray(data["ids"]).tolist()])
    else:
        groups = np.asarray([str(i) for i in range(len(raw))])
    authors = [str(a) for a in authors]
    present = {r for r in raw if r}
    if present and present <= set(authors):
        classes = list(authors)
        lookup = {c: i for i, c in enumerate(classes)}
        y = np.array([lookup.get(r, -1) for r in raw], dtype=np.int64)
    else:
        classes = ["Other", *authors]
        lookup = {c: i for i, c in enumerate(classes)}
        y = np.array([lookup.get(r, 0) if r else -1 for r in raw], dtype=np.int64)
    keep = y >= 0
    return y[keep], groups[keep], classes, keep


def _zero_shot_clm_eval(model, eval_source, classes, *, batch_size, max_len, device):
    """Zero-shot multiclass log-probs/metrics on packed CLM data.

    Labels come only from the eval file's own ``model`` column — no
    ``train.csv`` join — so this is a genuine zero-exposure evaluation.
    Channel authors are ``classes`` minus ``"Other"``, in pretrain order.
    """
    data = load_clm_data(eval_source)
    channel_authors = [c for c in classes if c != "Other"]
    seqs, names, chosen = multiclass_channels_from_clm(data, authors=channel_authors)
    logprobs = predict_logprobs(model, seqs, mode="multiclass",
                                batch_size=batch_size, max_len=max_len, device=device)
    ids = ([str(i) for i in np.asarray(data["ids"]).tolist()] if "ids" in data
           else [str(i) for i in range(len(seqs))])
    lookup = {c: i for i, c in enumerate(classes)}
    has_other = "Other" in classes
    y = np.full(len(seqs), -1, dtype=np.int64)
    metrics = None
    if "model" in data:
        raw = [str(x).strip() for x in np.asarray(data["model"]).tolist()]
        y = np.array([(lookup.get(r, 0) if has_other else lookup.get(r, -1)) if r else -1
                      for r in raw], dtype=np.int64)
        known = y >= 0
        if known.sum() >= 2 and len(np.unique(y[known])) >= 2:
            try:
                metrics = _metrics(y[known], logprobs[known], list(classes), "multiclass")
            except Exception:
                metrics = None
    return {"logprobs": logprobs, "ids": ids, "y": y, "channel_names": names,
            "authors": chosen, "metrics": metrics, "n_rows": int(len(seqs))}


def pretrain_clm_trajectory_reader(ext_npz, out_dir, *, eval_npz=None,
                                   official_eval_npz=None, authors=None,
                                   max_epochs=60, patience=10, lr=2e-3,
                                   weight_decay=1e-2, batch_size=64, max_len=512,
                                   device="auto", seed=0, verbose=True):
    """Pretrain the Trajectory 1D-CNN on prompt-disjoint external CLM scores.

    ``ext_npz`` is a packed Family-CLM ``scores.npz`` (path or dict with
    ``ids/authors/ll/n_tok/traj_*/prompt_id/model``), e.g. produced by
    ``train_family_clm --eval-external-parquet`` on tens of thousands of
    external passages whose ``prompt_id`` never appears in official
    training. Trains one reader with an inner prompt-group split for early
    stopping, saves ``pretrained.pt`` (``save_reader`` layout, loadable via
    ``load_reader`` and usable as ``init_from``), and — when ``eval_npz``
    (alias ``official_eval_npz``) is given — evaluates it zero-shot on that
    official packed file (e.g. ``eval_scores.npz`` / ``oof_traj_s1_oos.npz``)
    using only the eval file's own labels: ZERO official ``train.csv``
    exposure. Writes ``pretrain_summary.json`` and, with an eval target,
    ``zero_shot_eval.npz`` under ``out_dir``. Returns the summary dict
    (including ``pretrained_path`` and ``zero_shot_metrics``).
    """
    eval_target = eval_npz if eval_npz is not None else official_eval_npz
    data = load_clm_data(ext_npz)
    all_authors = [str(a) for a in data["authors"]]
    chosen_in = [str(a) for a in authors] if authors is not None else all_authors
    seqs, channel_names, chosen = multiclass_channels_from_clm(data, authors=chosen_in)
    y, groups, classes, keep = _clm_supervised_rows(data, chosen)
    seqs_used = [s for s, k in zip(seqs, keep) if k]
    if len(seqs_used) < 4 or len(np.unique(y)) < 2:
        raise ValueError(
            f"External pretraining needs >=2 labelled classes over several rows; "
            f"got {len(seqs_used)} usable rows, classes={classes}, "
            f"label counts={np.bincount(y, minlength=len(classes)).tolist() if len(y) else []}.")
    dev = resolve_device(device)
    rng = np.random.default_rng(seed)
    inner_tr, inner_va = _inner_group_split(np.arange(len(seqs_used)), groups, 0.15, rng)
    model, best_epoch, best_loss, _config = _train_one(
        seqs_used, y, inner_tr, inner_va, mode="multiclass", n_classes=len(classes),
        swap_pairs=None, flip_channels=(), max_epochs=max_epochs, patience=patience,
        lr=lr, weight_decay=weight_decay, batch_size=batch_size, max_len=max_len,
        device=dev, seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "multiclass", "classes": classes, "pretrained": True,
            "source": "external_prompt_disjoint",
            "zero_official_train_exposure": True,
            "external_source": str(ext_npz) if isinstance(ext_npz, (str, Path)) else "dict",
            "channel_names": list(channel_names)}
    pretrained_path = save_reader(model, out / "pretrained.pt", meta)
    val_metrics = None
    try:
        val_logp = predict_logprobs(model, [seqs_used[i] for i in inner_va],
                                    mode="multiclass", batch_size=batch_size,
                                    max_len=max_len, device=dev)
        if len(np.unique(y[inner_va])) >= 2:
            val_metrics = _metrics(y[inner_va], val_logp, classes, "multiclass")
    except Exception:
        val_metrics = None
    zero_shot = None
    if eval_target is not None:
        zs = _zero_shot_clm_eval(model, eval_target, classes,
                                 batch_size=batch_size, max_len=max_len, device=dev)
        zs_path = out / "zero_shot_eval.npz"
        np.savez(zs_path, logprobs=zs["logprobs"], ids=np.array(zs["ids"]),
                 y=zs["y"], classes=np.array(classes))
        zero_shot = {"metrics": zs["metrics"], "n_eval": zs["n_rows"],
                     "logprobs_path": str(zs_path),
                     "eval_source": str(eval_target)
                     if isinstance(eval_target, (str, Path)) else "dict"}
    summary = {"pretrained_path": str(pretrained_path),
               "model_path": str(pretrained_path),
               "classes": list(classes), "authors": list(chosen),
               "channel_names": list(channel_names),
               "n_channels": int(len(channel_names)),
               "n_external_rows": int(len(seqs)),
               "n_rows_used": int(len(seqs_used)),
               "n_params": int(model.count_parameters()),
               "best_epoch": int(best_epoch),
               "inner_val_loss": float(best_loss),
               "external_val_metrics": val_metrics,
               "zero_shot": zero_shot,
               "zero_shot_metrics": zero_shot["metrics"] if zero_shot else None,
               "zero_official_train_exposure": True}
    (out / "pretrain_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n")
    if verbose:
        print(json.dumps({"pretrained_path": summary["pretrained_path"],
                          "classes": classes, "n_channels": summary["n_channels"],
                          "n_rows_used": summary["n_rows_used"],
                          "best_epoch": summary["best_epoch"],
                          "external_val_metrics": val_metrics,
                          "zero_shot_metrics": summary["zero_shot_metrics"]},
                         indent=2, default=str), flush=True)
    return summary


def train_clm_trajectory_reader(clm_npz=None, train_csv="data/train.csv",
                                out_dir=None, *, mode="multiclass",
                                pretrain_npz=None, zero_exposure_only=False,
                                eval_npz=None, pretrain_out_dir=None,
                                authors=None, include_other=None,
                                epochs=60, pretrain_epochs=None, patience=10,
                                lr=2e-3, pretrain_lr=None, weight_decay=1e-2,
                                batch_size=64, max_len=512, device="auto",
                                seed=0, n_splits=5, verbose=True):
    """Official Stage-2 trajectory training, optionally warm-started.

    Without ``pretrain_npz`` this is the plain CLI Stage-2 flow
    (``multiclass_channels_from_clm`` + ``train_and_eval_oof`` on
    ``train_csv`` labels). With ``pretrain_npz`` it first pretrains on the
    prompt-disjoint external file (zero-shot evaluated on ``eval_npz`` or
    ``clm_npz``) and warm-starts every Stage-2 fold from ``pretrained.pt``
    via ``init_from``. With ``zero_exposure_only=True`` it only pretrains
    and zero-shot evaluates — ``train_csv`` is never read. ``include_other``
    defaults to following the pretrained classes (plain author classes
    otherwise). Pairwise mode is not supported here; use
    ``train_and_eval_oof`` directly for pairwise readers.
    """
    if mode != "multiclass":
        raise ValueError("train_clm_trajectory_reader supports multiclass only; "
                         "use train_and_eval_oof directly for pairwise mode.")
    pre_epochs = pretrain_epochs if pretrain_epochs is not None else epochs
    pre_lr = pretrain_lr if pretrain_lr is not None else lr
    if zero_exposure_only:
        if pretrain_npz is None:
            raise ValueError("zero_exposure_only=True requires pretrain_npz "
                             "(prompt-disjoint external trajectories).")
        target = eval_npz if eval_npz is not None else clm_npz
        if target is None:
            raise ValueError("zero_exposure_only=True requires an eval target "
                             "(eval_npz= or clm_npz= official packed scores).")
        pre_out = pretrain_out_dir if pretrain_out_dir is not None else out_dir
        if pre_out is None:
            raise ValueError("zero_exposure_only=True requires out_dir or pretrain_out_dir.")
        return pretrain_clm_trajectory_reader(
            pretrain_npz, pre_out, eval_npz=target, authors=authors,
            max_epochs=pre_epochs, patience=patience, lr=pre_lr,
            weight_decay=weight_decay, batch_size=batch_size, max_len=max_len,
            device=device, seed=seed, verbose=verbose)
    if clm_npz is None:
        raise ValueError("clm_npz is required unless zero_exposure_only=True.")
    if out_dir is None:
        raise ValueError("out_dir is required for Stage-2 training.")
    pretrain_summary, init_from, pretrain_classes = None, None, None
    if pretrain_npz is not None:
        pre_out = Path(pretrain_out_dir) if pretrain_out_dir is not None \
            else Path(out_dir) / "pretrained_external"
        pretrain_summary = pretrain_clm_trajectory_reader(
            pretrain_npz, pre_out,
            eval_npz=eval_npz if eval_npz is not None else clm_npz,
            authors=authors, max_epochs=pre_epochs, patience=patience, lr=pre_lr,
            weight_decay=weight_decay, batch_size=batch_size, max_len=max_len,
            device=device, seed=seed, verbose=verbose)
        init_from = pretrain_summary["pretrained_path"]
        pretrain_classes = pretrain_summary["classes"]
    import pandas as pd
    data = load_clm_data(clm_npz)
    frame = pd.read_csv(train_csv, dtype={"id": str, "prompt_id": str, "model": str})
    frame = frame.set_index("id")
    ids = [str(i) for i in data["ids"]]
    missing = [i for i in ids if i not in frame.index]
    if missing:
        raise ValueError(f"{len(missing)} CLM ids are absent from {train_csv} "
                         f"(first: {missing[0]}).")
    labels_all = frame.loc[ids, "model"].astype(str).to_numpy()
    groups_all = frame.loc[ids, "prompt_id"].astype(str).to_numpy()
    seqs, _names, chosen_authors = multiclass_channels_from_clm(data, authors=authors)
    use_other = include_other if include_other is not None else (
        "Other" in pretrain_classes if pretrain_classes else False)
    if use_other:
        classes = ["Other", *chosen_authors]
        lookup = {c: i for i, c in enumerate(classes)}
        y_stage2 = np.array([lookup.get(m, 0) for m in labels_all], dtype=np.int64)
        seqs_stage2, groups_stage2 = seqs, groups_all
    else:
        classes = list(chosen_authors)
        keep = np.isin(labels_all, classes)
        seqs_stage2 = [s for s, k in zip(seqs, keep) if k]
        y_stage2 = labels_all[keep]
        groups_stage2 = groups_all[keep]
    result = train_and_eval_oof(
        seqs_stage2, y_stage2, groups_stage2, mode="multiclass", classes=classes,
        max_epochs=epochs, patience=patience, lr=lr, weight_decay=weight_decay,
        batch_size=batch_size, max_len=max_len, device=device, seed=seed,
        n_splits=n_splits, output_dir=out_dir, init_from=init_from, verbose=verbose)
    result["pretrain"] = pretrain_summary
    result["init_from"] = init_from
    result["zero_shot_metrics"] = (
        pretrain_summary.get("zero_shot_metrics") if pretrain_summary else None)
    return result


# --------------------------------------------------------------------------
# Pickle-free CLM tagdiff features + external logistic head
# --------------------------------------------------------------------------

def _coerce_clm_data(source):
    """Materialize packed CLM ``source`` (path / NpzFile / Mapping) as a dict."""
    if isinstance(source, (str, Path)):
        with np.load(Path(source), allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
    elif hasattr(source, "files") and hasattr(source, "__getitem__"):
        # Caller-owned NpzFile: read its arrays without closing it.
        data = {k: np.asarray(source[k]) for k in source.files}
    else:
        from collections.abc import Mapping
        if not isinstance(source, Mapping):
            raise TypeError(
                "CLM data must be a path, NpzFile, or mapping, "
                f"got {type(source).__name__}.")
        data = dict(source)
    for key in ("authors", "ll", "traj_offsets", "traj_lp", "traj_ent"):
        if key not in data:
            raise ValueError(f"CLM data is missing '{key}'.")
    return data


def _tagdiff_full_coef(coef, intercept, n_classes, classes=None):
    """Normalize LR ``coef``/``intercept`` to ``(K, D)`` / ``(K,)`` by class.

    ``classes`` are the fitted class labels (ints in ``[0, K)``). A binary
    sklearn model stores a single row for class 1 (logit vs. a zero logit
    for class 0), so that row is placed at index 1 with a zero row for
    class 0; softmax over ``[0, d]`` then equals sklearn's binary probs.
    Classes absent from ``classes`` keep zero rows.
    """
    coef = np.asarray(coef, dtype=np.float64)
    if coef.ndim == 1:
        coef = coef[None, :]
    intercept = np.asarray(intercept, dtype=np.float64).ravel()
    if coef.ndim != 2:
        raise ValueError(f"Tagdiff coef must be [K, D] or [1, D], got {coef.shape}.")
    if classes is None:
        if coef.shape[0] == n_classes:
            class_arr = np.arange(n_classes)
        elif n_classes == 2 and coef.shape[0] == 1:
            class_arr = np.array([1])
        else:
            raise ValueError(
                f"Tagdiff coef has {coef.shape[0]} rows for {n_classes} classes.")
    else:
        class_arr = np.asarray(classes).ravel()
    full_coef = np.zeros((n_classes, coef.shape[1]), dtype=np.float64)
    full_intercept = np.zeros(n_classes, dtype=np.float64)
    if n_classes == 2 and coef.shape[0] == 1 and len(class_arr) == 2:
        cls1 = int(class_arr[1])
        if 0 <= cls1 < n_classes:
            full_coef[cls1] = coef[0]
            full_intercept[cls1] = intercept[0] if intercept.size else 0.0
        return full_coef, full_intercept
    if len(class_arr) != coef.shape[0]:
        raise ValueError("Tagdiff coef rows do not match the fitted classes.")
    for row, cls in enumerate(class_arr):
        idx = int(cls)
        if 0 <= idx < n_classes:
            full_coef[idx] = coef[row]
            full_intercept[idx] = intercept[row] if row < intercept.size else 0.0
    return full_coef, full_intercept


def extract_clm_tagdiff_features(data):
    """Per-row tagdiff features from any packed Family-CLM trajectory dict.

    ``data`` may be a path, ``NpzFile``, or mapping as accepted by
    ``load_clm_data``. Returns ``(X [N, D] float64, ok [N] bool,
    authors list[str])`` with ``D = 13*K + 3*K*(K-1)//2``: per author the
    mean/std/percentiles/prefix-means/win-rate/entropy-mean of
    ``D = lp - mean_k lp``, then per author pair a full-sequence
    studentized t-stat, a high-entropy-token t-stat, and a
    first-half-vs-second-half mean difference. Rows with ``L < 4`` or
    non-finite raw ``lp``/``ent`` get ``ok=False`` and zero features;
    any remaining non-finite feature values are replaced by 0.0.
    """
    packed = _coerce_clm_data(data)
    authors = [str(a) for a in np.asarray(packed["authors"]).tolist()]
    ll = np.asarray(packed["ll"])
    if ll.ndim != 2:
        raise ValueError(f"CLM 'll' must be [N, K], got shape {ll.shape}.")
    n_rows, n_authors = ll.shape
    if len(authors) != n_authors:
        raise ValueError(
            f"CLM authors ({len(authors)}) do not match 'll' width ({n_authors}).")
    flat_offsets = np.asarray(packed["traj_offsets"]).astype(np.int64).ravel()
    if flat_offsets.size != n_rows * n_authors + 1:
        raise ValueError(
            "CLM 'traj_offsets' size does not match [N, K] in 'll'.")
    lp_flat = np.asarray(packed["traj_lp"])
    ent_flat = np.asarray(packed["traj_ent"])
    if lp_flat.ndim != 1 or ent_flat.ndim != 1:
        raise ValueError("CLM 'traj_lp'/'traj_ent' must be flat 1-D arrays.")
    starts = flat_offsets[:-1].reshape(n_rows, n_authors)
    ends = flat_offsets[1:].reshape(n_rows, n_authors)
    if n_rows and (starts.min() < 0 or ends.max() > min(len(lp_flat), len(ent_flat))):
        raise ValueError("CLM 'traj_offsets' exceed the flat trajectory arrays.")
    n_pairs = n_authors * (n_authors - 1) // 2
    n_features = 13 * n_authors + 3 * n_pairs
    X = np.zeros((n_rows, n_features), dtype=np.float64)
    ok = np.zeros(n_rows, dtype=bool)
    for i in range(n_rows):
        # Aligned tokens per author; L is the common (minimum) length.
        L = int((ends[i] - starts[i]).min()) if n_authors else 0
        if L < 4:
            continue
        lp = np.empty((n_authors, L), dtype=np.float64)
        ent = np.empty((n_authors, L), dtype=np.float64)
        for c in range(n_authors):
            s = int(starts[i, c])
            lp[c] = np.asarray(lp_flat[s:s + L], dtype=np.float64)
            ent[c] = np.asarray(ent_flat[s:s + L], dtype=np.float64)
        if not (np.isfinite(lp).all() and np.isfinite(ent).all()):
            continue  # ok stays False and the row stays zero-filled.
        D = lp - lp.mean(axis=0, keepdims=True)
        best = D.argmax(axis=0)
        feats = []
        for c in range(n_authors):
            d = D[c]
            feats.extend([
                float(d.mean()), float(d.std()),
                float(np.percentile(d, 10)), float(np.percentile(d, 25)),
                float(np.percentile(d, 50)), float(np.percentile(d, 75)),
                float(np.percentile(d, 90)),
                float(d[:16].mean()), float(d[:32].mean()),
                float(d[:64].mean()), float(d[L // 2:].mean()),
                float((best == c).mean()), float(ent[c].mean()),
            ])
        ent_mean = ent.mean(axis=0)
        hi = ent_mean >= np.percentile(ent_mean, 75)
        half = L // 2
        for a in range(n_authors):
            for b in range(a + 1, n_authors):
                e = lp[a] - lp[b]
                eh = e[hi]
                feats.extend([
                    float(e.mean() / (e.std() / math.sqrt(L) + 1e-6)),
                    float(eh.mean() / (eh.std() / math.sqrt(len(eh)) + 1e-6))
                    if len(eh) else 0.0,
                    float(e[:half].mean() - e[half:].mean()),
                ])
        row = np.where(np.isfinite(feats), np.asarray(feats, dtype=np.float64), 0.0)
        X[i] = row
        ok[i] = True
    return X, ok, authors


# Short alias for the v1 extractor above.
clm_tagdiff_features = extract_clm_tagdiff_features

# --------------------------------------------------------------------------
# Tagdiff head v2: HAC studentized-t, tail means, length interaction
# --------------------------------------------------------------------------

_TAGDIFF_TAIL_QS = (0.05, 0.10)


def _tagdiff_balanced_accuracy(y_true, y_pred):
    recalls = [float((np.asarray(y_pred)[np.asarray(y_true) == c] == c).mean())
               for c in np.unique(y_true)]
    return float(np.mean(recalls)) if recalls else float("nan")


def _tagdiff_class_balanced_nll(logprobs, y_true):
    # Equal weight per class present: mean NLL within class, averaged equally.
    y_true = np.asarray(y_true)
    if y_true.size == 0:
        return float("nan")
    per_row = -np.asarray(logprobs)[np.arange(len(y_true)), y_true]
    per_class = [float(per_row[y_true == c].mean()) for c in np.unique(y_true)]
    return float(np.mean(per_class)) if per_class else float("nan")


def _tagdiff_logistic(C):
    from sklearn.linear_model import LogisticRegression
    # sklearn >=1.7: lbfgs defaults to multinomial loss for K>2; the removed
    # `multi_class` argument must not be passed.
    return LogisticRegression(C=float(C), class_weight="balanced",
                              solver="lbfgs", max_iter=1000)


def _tagdiff_group_splits(y, groups, n_splits=5):
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y)
    groups = np.asarray(groups).astype(str)
    idx = np.arange(len(y))
    n_groups = len(np.unique(groups)) if len(y) else 0
    if n_groups >= 2:
        return list(GroupKFold(min(int(n_splits), n_groups)).split(idx, y, groups))
    perm = np.random.default_rng(0).permutation(idx)
    return [(np.setdiff1d(idx, va), np.sort(va))
            for va in np.array_split(perm, min(int(n_splits), len(y)))]


def _tagdiff_clf_logprobs(clf, X, n_classes):
    raw = clf.predict_proba(X)
    probs = np.zeros((len(X), n_classes), dtype=np.float64)
    for col, cls in enumerate(clf.classes_):
        if 0 <= int(cls) < n_classes:
            probs[:, int(cls)] = raw[:, col]
    probs = np.clip(probs, 1e-15, None)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.log(probs)


def _tagdiff_top_mean(values, m):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return 0.0
    m = int(m)
    if m >= values.size:
        return float(values.mean())
    return float(np.partition(values, values.size - m)[values.size - m:].mean())


def _tagdiff_tail_count(q, length):
    # ceil(q * L) computed exactly for decimal q (e.g. 0.05 = 1/20), so a
    # mathematical integer such as 0.05*20 is not rounded up by float error.
    frac = Fraction(str(q))
    return max(1, (int(length) * frac.numerator + frac.denominator - 1)
               // frac.denominator) if length else 1


def _tagdiff_hac_variance(centered, hac_lag):
    """Newey-West HAC variance of a centered difference series (floored)."""
    centered = np.asarray(centered, dtype=np.float64)
    length = len(centered)
    if length == 0:
        return 1e-8
    gamma0 = float(np.dot(centered, centered) / length)
    total = gamma0
    for h in range(1, min(int(hac_lag), length - 1) + 1):
        gamma_h = float(np.dot(centered[:-h], centered[h:]) / length)
        total += 2.0 * (1.0 - h / (int(hac_lag) + 1)) * gamma_h
    return float(max(total, 0.1 * gamma0, 1e-8))


def _extract_clm_tagdiff_components(data, hac_lag=4):
    """V1 tagdiff features plus the raw pieces needed for v2 t* features.

    Returns a dict with ``X_pre`` (v2 layout ``13K + 8P`` whose t* columns
    are still zero placeholders), ``ok``, ``authors``, per-row common token
    ``lengths``, per-pair ``pair_num = sqrt(L) * mean(d)`` and per-pair
    ``pair_v_hac`` (Newey-West variance). Per-pair v2 layout, for each
    unordered pair ``(a, b)`` with ``d_t = lp[a, t] - lp[b, t]``:
    ``[v1 naive-t, v1 high-entropy-t, v1 half-diff, t*, S+_0.05, S-_0.05,
    S+_0.10, S-_0.10]``. The first three entries are computed exactly as in
    ``extract_clm_tagdiff_features``.
    """
    hac_lag = int(hac_lag)
    if hac_lag < 0:
        raise ValueError("hac_lag must be >= 0.")
    packed = _coerce_clm_data(data)
    authors = [str(a) for a in np.asarray(packed["authors"]).tolist()]
    ll = np.asarray(packed["ll"])
    if ll.ndim != 2:
        raise ValueError(f"CLM 'll' must be [N, K], got shape {ll.shape}.")
    n_rows, n_authors = ll.shape
    if len(authors) != n_authors:
        raise ValueError(
            f"CLM authors ({len(authors)}) do not match 'll' width ({n_authors}).")
    flat_offsets = np.asarray(packed["traj_offsets"]).astype(np.int64).ravel()
    if flat_offsets.size != n_rows * n_authors + 1:
        raise ValueError("CLM 'traj_offsets' size does not match [N, K] in 'll'.")
    lp_flat = np.asarray(packed["traj_lp"])
    ent_flat = np.asarray(packed["traj_ent"])
    if lp_flat.ndim != 1 or ent_flat.ndim != 1:
        raise ValueError("CLM 'traj_lp'/'traj_ent' must be flat 1-D arrays.")
    starts = flat_offsets[:-1].reshape(n_rows, n_authors)
    ends = flat_offsets[1:].reshape(n_rows, n_authors)
    if n_rows and (starts.min() < 0 or ends.max() > min(len(lp_flat), len(ent_flat))):
        raise ValueError("CLM 'traj_offsets' exceed the flat trajectory arrays.")
    n_pairs = n_authors * (n_authors - 1) // 2
    n_features = 13 * n_authors + 8 * n_pairs
    X = np.zeros((n_rows, n_features), dtype=np.float64)
    ok = np.zeros(n_rows, dtype=bool)
    lengths = np.zeros(n_rows, dtype=np.int64)
    pair_num = np.zeros((n_rows, n_pairs), dtype=np.float64)
    pair_v_hac = np.zeros((n_rows, n_pairs), dtype=np.float64)
    for i in range(n_rows):
        L = int((ends[i] - starts[i]).min()) if n_authors else 0
        if L < 4:
            continue
        lp = np.empty((n_authors, L), dtype=np.float64)
        ent = np.empty((n_authors, L), dtype=np.float64)
        for c in range(n_authors):
            s = int(starts[i, c])
            lp[c] = np.asarray(lp_flat[s:s + L], dtype=np.float64)
            ent[c] = np.asarray(ent_flat[s:s + L], dtype=np.float64)
        if not (np.isfinite(lp).all() and np.isfinite(ent).all()):
            continue
        D = lp - lp.mean(axis=0, keepdims=True)
        best = D.argmax(axis=0)
        feats = []
        for c in range(n_authors):
            d = D[c]
            feats.extend([
                float(d.mean()), float(d.std()),
                float(np.percentile(d, 10)), float(np.percentile(d, 25)),
                float(np.percentile(d, 50)), float(np.percentile(d, 75)),
                float(np.percentile(d, 90)),
                float(d[:16].mean()), float(d[:32].mean()),
                float(d[:64].mean()), float(d[L // 2:].mean()),
                float((best == c).mean()), float(ent[c].mean()),
            ])
        ent_mean = ent.mean(axis=0)
        hi = ent_mean >= np.percentile(ent_mean, 75)
        half = L // 2
        pair_idx = 0
        for a in range(n_authors):
            for b in range(a + 1, n_authors):
                e = lp[a] - lp[b]
                eh = e[hi]
                feats.extend([
                    float(e.mean() / (e.std() / math.sqrt(L) + 1e-6)),
                    float(eh.mean() / (eh.std() / math.sqrt(len(eh)) + 1e-6))
                    if len(eh) else 0.0,
                    float(e[:half].mean() - e[half:].mean()),
                ])
                dbar = float(e.mean())
                pair_num[i, pair_idx] = math.sqrt(L) * dbar
                pair_v_hac[i, pair_idx] = _tagdiff_hac_variance(e - dbar, hac_lag)
                tail_vals = []
                for q in _TAGDIFF_TAIL_QS:
                    m = _tagdiff_tail_count(q, L)
                    tail_vals.append(_tagdiff_top_mean(e, m))
                    tail_vals.append(_tagdiff_top_mean(-e, m))
                # Placeholder 0.0 is the t* column, filled in later once the
                # fold-train pooled variance v_ext and nu are known.
                feats.extend([0.0] + tail_vals)
                pair_idx += 1
        row = np.where(np.isfinite(feats), np.asarray(feats, dtype=np.float64), 0.0)
        X[i] = row
        ok[i] = True
        lengths[i] = L
    tstar_cols = [13 * n_authors + p * 8 + 3 for p in range(n_pairs)]
    return {"X_pre": X, "ok": ok, "authors": authors, "lengths": lengths,
            "pair_num": pair_num, "pair_v_hac": pair_v_hac,
            "tstar_cols": tstar_cols, "n_pairs": int(n_pairs),
            "hac_lag": int(hac_lag)}


def _subset_tagdiff_components(comp, idx):
    idx = np.asarray(idx, dtype=np.int64)
    return {"X_pre": comp["X_pre"][idx], "ok": comp["ok"][idx],
            "authors": list(comp["authors"]), "lengths": comp["lengths"][idx],
            "pair_num": comp["pair_num"][idx],
            "pair_v_hac": comp["pair_v_hac"][idx],
            "tstar_cols": list(comp["tstar_cols"]),
            "n_pairs": int(comp["n_pairs"]), "hac_lag": int(comp["hac_lag"])}


def _tagdiff_tstar_for_rows(comp, idx, v_ext, nu):
    """EB variance-shrunk HAC studentized t* for rows ``idx`` of ``comp``."""
    idx = np.asarray(idx, dtype=np.int64)
    n_pairs = int(comp["n_pairs"])
    if n_pairs == 0:
        return np.zeros((len(idx), 0), dtype=np.float64)
    v_ext = np.asarray(v_ext, dtype=np.float64).ravel()
    if v_ext.size != n_pairs:
        raise ValueError(
            f"Tagdiff v_ext has {v_ext.size} entries, expected {n_pairs} pairs.")
    nu = float(nu)
    len_f = comp["lengths"][idx].astype(np.float64)[:, None]
    v_hac = comp["pair_v_hac"][idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (len_f * v_hac + nu * v_ext[None, :]) / (len_f + nu) + 1e-8
        t_star = comp["pair_num"][idx] / np.sqrt(var)
    return np.where(np.isfinite(t_star), t_star, 0.0)


def _tagdiff_pooled_v_ext(comp, idx):
    """Median HAC variance over rows ``idx`` (one value per pair)."""
    n_pairs = int(comp["n_pairs"])
    if n_pairs == 0:
        return np.zeros(0, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return np.full(n_pairs, 1e-8, dtype=np.float64)
    vals = comp["pair_v_hac"][idx]
    vals = np.where(np.isfinite(vals), vals, 1e-8)
    return np.maximum(np.median(vals, axis=0), 1e-8)


def _tagdiff_median_length(comp, idx):
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return 1.0
    med = float(np.median(comp["lengths"][idx].astype(np.float64)))
    return med if np.isfinite(med) and med > 0 else 1.0


def _build_tagdiff_raw(components_list, idx, v_ext_list, L0_list, nu):
    """Raw (pre-standardization) v2 features for one or more backbones.

    Single backbone: the v2 base features (t* filled from ``v_ext``/``nu``).
    Multiple backbones: ``[x_0, x_1, ..., t*_0 - t*_1, t*_0 - t*_2, ...]``
    with each backbone's t* using its own pooled variance. Also returns the
    per-column ``log(max(L, 1) / L0)`` expansion used for the length
    interaction (diff columns use the mean of the two backbones' log-lengths).
    """
    idx = np.asarray(idx, dtype=np.int64)
    if not components_list:
        raise ValueError("Tagdiff feature builder needs at least one backbone.")
    if len(v_ext_list) != len(components_list) or len(L0_list) != len(components_list):
        raise ValueError(
            "Tagdiff feature builder needs one v_ext and one L0 per backbone.")
    blocks, log_blocks, tstars, log_vecs = [], [], [], []
    for comp, v_ext, L0 in zip(components_list, v_ext_list, L0_list):
        Xb = np.array(comp["X_pre"][idx], dtype=np.float64)
        t_star = _tagdiff_tstar_for_rows(comp, idx, v_ext, nu)
        if t_star.shape[1]:
            Xb[:, comp["tstar_cols"]] = t_star
        tstars.append(t_star)
        L0_f = float(L0)
        if not np.isfinite(L0_f) or L0_f <= 0:
            L0_f = 1.0
        log_l = np.log(np.maximum(comp["lengths"][idx].astype(np.float64), 1.0) / L0_f)
        log_vecs.append(log_l)
        blocks.append(Xb)
        log_blocks.append(np.repeat(log_l[:, None], Xb.shape[1], axis=1)
                          if Xb.shape[1] else np.zeros((len(idx), 0)))
    if len(components_list) > 1:
        diffs, diff_logs = [], []
        for b in range(1, len(components_list)):
            diff = tstars[0] - tstars[b]
            diffs.append(diff)
            dlog = 0.5 * (log_vecs[0] + log_vecs[b])
            diff_logs.append(np.repeat(dlog[:, None], diff.shape[1], axis=1)
                             if diff.shape[1] else np.zeros((len(idx), 0)))
        blocks.append(np.hstack(diffs))
        log_blocks.append(np.hstack(diff_logs))
    X_raw = np.hstack(blocks) if blocks else np.zeros((len(idx), 0))
    log_exp = np.hstack(log_blocks) if log_blocks else np.zeros((len(idx), 0))
    X_raw = np.where(np.isfinite(X_raw), X_raw, 0.0)
    log_exp = np.where(np.isfinite(log_exp), log_exp, 0.0)
    return X_raw, log_exp


def _validate_tagdiff_grids(c_grid, nu_grid, len_scale_grid, hac_lag):
    c_grid = tuple(float(c) for c in c_grid)
    nu_grid = tuple(float(v) for v in nu_grid)
    len_scale_grid = tuple(float(v) for v in len_scale_grid)
    if not c_grid or any(not np.isfinite(c) or c <= 0 for c in c_grid):
        raise ValueError("c_grid must contain positive finite C values.")
    if not nu_grid or any(not np.isfinite(v) or v < 0 for v in nu_grid):
        raise ValueError("nu_grid must contain nonnegative finite values.")
    if not len_scale_grid or any(not np.isfinite(v) or v < 0
                                  for v in len_scale_grid):
        raise ValueError("len_scale_grid must contain nonnegative finite values.")
    hac_lag = int(hac_lag)
    if hac_lag < 0:
        raise ValueError("hac_lag must be >= 0.")
    return c_grid, nu_grid, len_scale_grid, hac_lag


def _tagdiff_cv_select(components_list, y, groups, n_classes, *, c_grid,
                       nu_grid, len_scale_grid):
    """Joint (C, nu, len_scale) selection by prompt-grouped balanced NLL.

    ``v_ext`` (median HAC variance) and ``L0`` (median length) are recomputed
    strictly inside each fold's training rows. Ties keep the earliest combo
    in (len_scale, nu, C) grid order, preferring ``len_scale=0``.
    """
    from sklearn.preprocessing import StandardScaler
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    splits = _tagdiff_group_splits(y, groups)
    neg_log_k = -math.log(n_classes) if n_classes > 1 else 0.0
    combos = [(C, nu, ls) for ls in len_scale_grid for nu in nu_grid for C in c_grid]
    oofs = {combo: np.full((len(y), n_classes), neg_log_k, dtype=np.float64)
            for combo in combos}
    for tr, va in splits:
        if not len(va) or not len(tr) or len(np.unique(y[tr])) < 2:
            continue
        v_ext_list = [_tagdiff_pooled_v_ext(comp, tr) for comp in components_list]
        L0_list = [_tagdiff_median_length(comp, tr) for comp in components_list]
        for nu in nu_grid:
            X_tr, log_tr = _build_tagdiff_raw(components_list, tr, v_ext_list,
                                              L0_list, nu)
            X_va, log_va = _build_tagdiff_raw(components_list, va, v_ext_list,
                                              L0_list, nu)
            scaler = StandardScaler().fit(X_tr)
            z_tr = scaler.transform(X_tr)
            z_va = scaler.transform(X_va)
            for len_scale in len_scale_grid:
                if len_scale == 0.0:
                    # Zero interaction columns cannot change the fit; fitting
                    # z alone is exactly equivalent and half the width.
                    aug_tr, aug_va = z_tr, z_va
                else:
                    aug_tr = np.hstack([z_tr, len_scale * z_tr * log_tr])
                    aug_va = np.hstack([z_va, len_scale * z_va * log_va])
                clf = _tagdiff_logistic(min(c_grid))
                clf.set_params(warm_start=True)
                for C in sorted(c_grid):
                    clf.set_params(C=float(C))
                    clf.fit(aug_tr, y[tr])
                    oofs[(C, nu, len_scale)][va] = _tagdiff_clf_logprobs(
                        clf, aug_va, n_classes)
    best_combo, best_nll, best_oof = None, None, None
    for len_scale in len_scale_grid:
        for nu in nu_grid:
            for C in c_grid:
                combo = (C, nu, len_scale)
                balanced = _tagdiff_class_balanced_nll(oofs[combo], y)
                if best_nll is None or balanced < best_nll:
                    best_combo, best_nll, best_oof = combo, balanced, oofs[combo]
    best_C, best_nu, best_len_scale = best_combo
    return {"best_C": float(best_C), "best_nu": float(best_nu),
            "best_len_scale": float(best_len_scale),
            "best_balanced_nll": float(best_nll), "best_oof": best_oof}


def _fit_tagdiff_from_components(components_list, y, groups, n_classes, *,
                                 c_grid, nu_grid, len_scale_grid):
    """CV-select hyperparameters, then refit on all (filtered) rows."""
    from sklearn.preprocessing import StandardScaler
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    cv = _tagdiff_cv_select(components_list, y, groups, n_classes,
                            c_grid=c_grid, nu_grid=nu_grid,
                            len_scale_grid=len_scale_grid)
    all_idx = np.arange(len(y))
    v_ext_list = [_tagdiff_pooled_v_ext(comp, all_idx) for comp in components_list]
    L0_list = [_tagdiff_median_length(comp, all_idx) for comp in components_list]
    X_all, log_all = _build_tagdiff_raw(components_list, all_idx, v_ext_list,
                                        L0_list, cv["best_nu"])
    scaler = StandardScaler().fit(X_all)
    z_all = scaler.transform(X_all)
    if cv["best_len_scale"] == 0.0:
        clf = _tagdiff_logistic(cv["best_C"]).fit(z_all, y)
        coef_z, intercept = _tagdiff_full_coef(
            clf.coef_, clf.intercept_, n_classes, classes=clf.classes_)
        # Pad the (identically zero) interaction block so stored coef width
        # is always 2 * D for v2/joint heads.
        coef = (np.hstack([coef_z, np.zeros_like(coef_z)])
                if coef_z.shape[1] else coef_z)
    else:
        aug_all = np.hstack([z_all, cv["best_len_scale"] * z_all * log_all])
        clf = _tagdiff_logistic(cv["best_C"]).fit(aug_all, y)
        coef, intercept = _tagdiff_full_coef(
            clf.coef_, clf.intercept_, n_classes, classes=clf.classes_)
    best_oof = cv["best_oof"]
    return {"mean": scaler.mean_.astype(np.float64),
            "scale": scaler.scale_.astype(np.float64),
            "coef": coef, "intercept": intercept,
            "best_C": cv["best_C"], "best_nu": cv["best_nu"],
            "best_len_scale": cv["best_len_scale"],
            "ext_oof_nll": float(-best_oof[all_idx, y].mean()),
            "ext_oof_balanced_nll": float(cv["best_balanced_nll"]),
            "ext_oof_ba": float(_tagdiff_balanced_accuracy(
                y, best_oof.argmax(axis=1))),
            "v_ext_list": v_ext_list, "L0_list": L0_list,
            "n_features": int(X_all.shape[1])}


def _tagdiff_probs_from_raw(head, X_raw, log_exp, ok, n_classes):
    """Standardize + length-interact + apply a v2/joint head (pure NumPy)."""
    try:
        mean = np.asarray(head["mean"], dtype=np.float64).ravel()
        scale = np.asarray(head["scale"], dtype=np.float64).ravel()
        coef_raw, intercept_raw = head["coef"], head["intercept"]
    except KeyError as exc:
        raise ValueError(f"Tagdiff head is missing '{exc.args[0]}'.") from exc
    coef, intercept = _tagdiff_full_coef(coef_raw, intercept_raw, n_classes)
    if mean.shape != scale.shape or X_raw.shape[1] != mean.size:
        raise ValueError(
            f"Tagdiff head feature size {mean.size} does not match data "
            f"features {X_raw.shape[1]}.")
    if coef.shape[1] not in (mean.size, 2 * mean.size):
        raise ValueError(
            f"Tagdiff head coef width {coef.shape[1]} matches neither the "
            f"raw feature size {mean.size} nor its length-augmented double.")
    mean_safe = np.where(np.isfinite(mean), mean, 0.0)
    scale_safe = np.where(np.isfinite(scale) & (scale != 0.0), scale, 1.0)
    coef_safe = np.where(np.isfinite(coef), coef, 0.0)
    intercept_safe = np.where(np.isfinite(intercept), intercept, 0.0)
    z = (X_raw - mean_safe) / scale_safe
    len_scale = float(head.get("best_len_scale", head.get("len_scale", 0.0)))
    if coef_safe.shape[1] == 2 * X_raw.shape[1] and X_raw.shape[1]:
        aug = np.hstack([z, len_scale * z * log_exp])
    elif coef_safe.shape[1] == X_raw.shape[1]:
        aug = z
    else:
        raise ValueError(
            f"Tagdiff coef width {coef_safe.shape[1]} matches neither the "
            f"raw feature size {X_raw.shape[1]} nor its length-augmented "
            f"double.")
    logits = aug @ coef_safe.T + intercept_safe
    logits = np.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logprobs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probs = np.exp(logprobs)
    logprobs = np.nan_to_num(logprobs, nan=0.0, posinf=0.0, neginf=-1e6)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    ok = np.asarray(ok, dtype=bool)
    if (~ok).any():
        probs[~ok] = 1.0 / n_classes
        logprobs[~ok] = -math.log(n_classes) if n_classes > 1 else 0.0
    return (logprobs.astype(np.float64), probs.astype(np.float64), ok)


def _tagdiff_labels_groups(packed_list, authors):
    """``(y, groups)`` from packed ``model``/``prompt_id`` (first source wins).

    Every other source carrying the same fields must agree exactly, which
    enforces the aligned-rows contract of the joint head.
    """
    labels = None
    for packed in packed_list:
        if "model" not in packed:
            continue
        cur = [str(x).strip() for x in np.asarray(packed["model"]).tolist()]
        if labels is None:
            labels = cur
        elif cur != labels:
            raise ValueError("CLM sources disagree on 'model' labels "
                             "(joint backbones must be row-aligned).")
    if labels is None:
        raise ValueError("CLM data needs a 'model' label column for tagdiff fitting.")
    lookup = {c: i for i, c in enumerate(authors)}
    y = np.array([lookup.get(m, -1) for m in labels], dtype=np.int64)
    groups = None
    for packed in packed_list:
        if "prompt_id" not in packed:
            continue
        cur = np.asarray([str(x).strip()
                          for x in np.asarray(packed["prompt_id"]).tolist()])
        if groups is None:
            groups = cur
        elif not np.array_equal(cur, groups):
            raise ValueError("CLM sources disagree on 'prompt_id' "
                             "(joint backbones must be row-aligned).")
    if groups is None:
        for packed in packed_list:
            if "ids" not in packed:
                continue
            cur = np.asarray([str(x) for x in np.asarray(packed["ids"]).tolist()])
            if groups is None:
                groups = cur
            elif not np.array_equal(cur, groups):
                raise ValueError("CLM sources disagree on 'ids' "
                                 "(joint backbones must be row-aligned).")
    if groups is None:
        groups = np.asarray([str(i) for i in range(len(labels))])
    return y, np.asarray(groups).astype(str)


def _tagdiff_source_list(sources):
    from collections.abc import Mapping
    if isinstance(sources, (str, Path, Mapping)) or (
            hasattr(sources, "files") and hasattr(sources, "__getitem__")):
        return [sources]
    return list(sources)


def _add_tagdiff_zero_shot(payload, out_path, *, predict_data, predict_fn,
                           labels_packed, authors, eval_filename):
    """Zero-shot eval block shared by v2/joint fits (labels from eval file)."""
    lookup = {c: i for i, c in enumerate(authors)}
    logprobs, probs, ok_eval = predict_fn(predict_data, payload)
    ids_eval = ([str(i) for i in np.asarray(labels_packed["ids"]).tolist()]
                if "ids" in labels_packed
                else [str(i) for i in range(len(ok_eval))])
    arrays = {}
    zero_shot_metrics, zero_shot_ba, zero_shot_balanced = None, None, None
    if "model" in labels_packed:
        eval_labels = [str(m).strip()
                       for m in np.asarray(labels_packed["model"]).tolist()]
        y_eval = np.array([lookup.get(m, -1) for m in eval_labels],
                          dtype=np.int64)
        labelled_ok = ok_eval & (y_eval >= 0)
        if labelled_ok.any() and len(np.unique(y_eval[labelled_ok])) >= 1:
            zero_shot_ba = _tagdiff_balanced_accuracy(
                y_eval[labelled_ok], probs[labelled_ok].argmax(axis=1))
            zero_shot_nll = float(-logprobs[labelled_ok, y_eval[labelled_ok]].mean())
            zero_shot_balanced = _tagdiff_class_balanced_nll(
                logprobs[labelled_ok], y_eval[labelled_ok])
            zero_shot_metrics = {
                "balanced_accuracy": float(zero_shot_ba),
                "nll": zero_shot_nll,
                "balanced_nll": float(zero_shot_balanced),
                "n_eval": int(len(ok_eval)),
                "n_labelled_ok": int(labelled_ok.sum()),
            }
            arrays["zero_shot_nll"] = np.asarray(zero_shot_nll)
            arrays["zero_shot_balanced_nll"] = np.asarray(float(zero_shot_balanced))
            arrays["balanced_nll"] = np.asarray(float(zero_shot_balanced))
        ba_value = float(zero_shot_ba) if zero_shot_ba is not None else float("nan")
        arrays["y"] = y_eval
        arrays["ba"] = np.asarray(ba_value)
        arrays["balanced_accuracy"] = np.asarray(ba_value)
        arrays["zero_shot_ba"] = np.asarray(ba_value)
    eval_path = Path(out_path).parent / eval_filename
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(eval_path, ids=np.asarray(ids_eval), authors=np.asarray(authors),
             ok=ok_eval, probs=probs, logprobs=logprobs, **arrays)
    payload["zero_shot_metrics"] = zero_shot_metrics
    payload["zero_shot_ba"] = (
        float(zero_shot_ba) if zero_shot_ba is not None else None)
    payload["zero_shot_balanced_nll"] = (
        float(zero_shot_balanced) if zero_shot_balanced is not None else None)
    payload["zero_shot_nll"] = (
        float(zero_shot_metrics["nll"]) if zero_shot_metrics else None)
    payload["zero_shot_eval_path"] = str(eval_path)
    return payload


def _load_tagdiff_head(head_json_or_dict):
    """Load a tagdiff head from a JSON path or an in-memory mapping."""
    if isinstance(head_json_or_dict, (str, Path)):
        return json.loads(Path(head_json_or_dict).read_text())
    from collections.abc import Mapping
    if isinstance(head_json_or_dict, Mapping):
        return dict(head_json_or_dict)
    raise TypeError(
        "Tagdiff head must be a JSON path or mapping, "
        f"got {type(head_json_or_dict).__name__}.")


def fit_clm_tagdiff_head(ext_npz, out_json, *, eval_npz=None,
                         c_grid=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
                         feature_version="v2", nu_grid=(16.0, 32.0, 64.0),
                         len_scale_grid=(0.0, 0.25, 0.5), hac_lag=4):
    """Fit a zero-official-exposure tagdiff logistic head on external rows.

    Uses only valid ``ok`` rows of ``ext_npz`` whose ``model`` label is one
    of the packed ``authors`` (never ``train.csv``); selects hyperparameters
    by prompt-group ``GroupKFold`` OOF class-balanced NLL on ``ext_npz``
    alone (equal weight per class present: mean NLL within each class,
    averaged equally across present classes;
    ``n_splits=min(5, n_unique_groups)``; a single-group file falls back
    to a deterministic row split, since group CV is then impossible).
    Saves a pickle-free JSON head (``authors``, ``mean``, ``scale``,
    normalized ``(K, D)`` ``coef`` aligned to ``authors`` order, ...) to
    ``out_json`` and returns the summary dict. The summary/JSON carry
    ``ext_oof_nll`` (unweighted), ``ext_oof_balanced_nll`` and its alias
    ``balanced_nll`` for the selected hyperparameters. With ``eval_npz``,
    also writes the sibling ``tagdiff_zero_shot_eval.npz`` and records the
    zero-shot within-family balanced accuracy (file's own ``model``
    labels only) in the returned summary and JSON.

    ``feature_version="v2"`` (default) adds, per author pair, an
    empirical-Bayes-shrunk Newey-West HAC studentized t* (``hac_lag``,
    shrinkage ``nu`` toward the fold-train pooled HAC variance ``v_ext``,
    median over valid training rows), two-sided trimmed tail means at
    ``q in (0.05, 0.10)``, and a standardized length interaction
    ``[z, len_scale * z * log(L / L0)]`` (``L0`` = fold-train median token
    length). ``best_C``, ``best_nu`` and ``best_len_scale`` jointly minimize
    the external prompt-grouped OOF balanced NLL, with ``v_ext``/``L0``
    recomputed strictly inside each fold train. ``feature_version="v1"``
    reproduces the original head exactly (only ``C`` is selected).
    """
    feature_version = str(feature_version).strip().lower()
    if feature_version not in ("v1", "v2"):
        raise ValueError(
            f"feature_version must be 'v1' or 'v2', got {feature_version!r}.")
    if feature_version == "v2":
        return _fit_clm_tagdiff_head_v2(
            ext_npz, out_json, eval_npz=eval_npz, c_grid=c_grid,
            nu_grid=nu_grid, len_scale_grid=len_scale_grid, hac_lag=hac_lag)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    c_grid = tuple(float(c) for c in c_grid)
    if not c_grid:
        raise ValueError("c_grid must contain at least one C value.")
    packed = _coerce_clm_data(ext_npz)
    X_all, ok_all, authors = extract_clm_tagdiff_features(packed)
    n_classes = len(authors)
    if "model" not in packed:
        raise ValueError("CLM data needs a 'model' label column for tagdiff fitting.")
    labels = [str(x).strip() for x in np.asarray(packed["model"]).tolist()]
    if "prompt_id" in packed:
        groups_all = np.asarray(
            [str(x).strip() for x in np.asarray(packed["prompt_id"]).tolist()])
    elif "ids" in packed:
        groups_all = np.asarray([str(x) for x in np.asarray(packed["ids"]).tolist()])
    else:
        groups_all = np.asarray([str(i) for i in range(len(labels))])
    lookup = {c: i for i, c in enumerate(authors)}
    y_all = np.array([lookup.get(m, -1) for m in labels], dtype=np.int64)
    keep = ok_all & (y_all >= 0)
    X, y, groups = X_all[keep], y_all[keep], groups_all[keep]
    if len(y) < 4 or len(np.unique(y)) < 2:
        raise ValueError(
            f"Tagdiff fitting needs >=2 labelled classes over several valid "
            f"rows; got {len(y)} usable rows, "
            f"counts={np.bincount(y, minlength=n_classes).tolist() if len(y) else []}.")

    def _balanced_accuracy(y_true, y_pred):
        recalls = [float((y_pred[y_true == c] == c).mean())
                   for c in np.unique(y_true)]
        return float(np.mean(recalls)) if recalls else float("nan")

    def _class_balanced_nll(logprobs, y_true):
        # Equal weight per class present in y_true: mean NLL within each
        # class, then a plain average across those classes.
        y_true = np.asarray(y_true)
        if y_true.size == 0:
            return float("nan")
        per_row = -np.asarray(logprobs)[np.arange(len(y_true)), y_true]
        per_class = [float(per_row[y_true == c].mean())
                     for c in np.unique(y_true)]
        return float(np.mean(per_class)) if per_class else float("nan")

    def _new_lr(C):
        # sklearn >=1.7: lbfgs defaults to multinomial loss for K>2; the
        # removed `multi_class` argument must not be passed.
        return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs",
                                  max_iter=1000)

    idx = np.arange(len(y))
    n_groups = len(np.unique(groups))
    if n_groups >= 2:
        splits = list(GroupKFold(min(5, n_groups)).split(idx, y, groups))
    else:
        perm = np.random.default_rng(0).permutation(idx)
        splits = [(np.setdiff1d(idx, va), np.sort(va))
                  for va in np.array_split(perm, min(5, len(y)))]
    best_C, best_balanced_nll, best_oof = None, None, None
    neg_log_k = -math.log(n_classes) if n_classes > 1 else 0.0
    for C in c_grid:
        oof_logp = np.full((len(y), n_classes), neg_log_k, dtype=np.float64)
        for tr, va in splits:
            if not len(va) or len(np.unique(y[tr])) < 2:
                continue  # uniform logprobs already filled in
            scaler = StandardScaler().fit(X[tr])
            clf = _new_lr(C).fit(scaler.transform(X[tr]), y[tr])
            raw = clf.predict_proba(scaler.transform(X[va]))
            probs = np.zeros((len(va), n_classes), dtype=np.float64)
            for col, cls in enumerate(clf.classes_):
                if 0 <= int(cls) < n_classes:
                    probs[:, int(cls)] = raw[:, col]
            probs = np.clip(probs, 1e-15, None)
            probs /= probs.sum(axis=1, keepdims=True)
            oof_logp[va] = np.log(probs)
        balanced_nll = _class_balanced_nll(oof_logp, y)
        if best_balanced_nll is None or balanced_nll < best_balanced_nll:
            best_C, best_balanced_nll, best_oof = C, balanced_nll, oof_logp
    ext_oof_nll = float(-best_oof[idx, y].mean())
    ext_oof_balanced_nll = float(_class_balanced_nll(best_oof, y))
    ext_oof_ba = _balanced_accuracy(y, best_oof.argmax(axis=1))
    scaler = StandardScaler().fit(X)
    clf = _new_lr(best_C).fit(scaler.transform(X), y)
    coef, intercept = _tagdiff_full_coef(clf.coef_, clf.intercept_, n_classes,
                                         classes=clf.classes_)
    payload = {
        "feature_version": "v1",
        "authors": list(authors),
        "mean": scaler.mean_.astype(np.float64).tolist(),
        "scale": scaler.scale_.astype(np.float64).tolist(),
        "coef": coef.tolist(),
        "intercept": intercept.tolist(),
        "best_C": float(best_C),
        "ext_oof_ba": float(ext_oof_ba),
        "ext_oof_nll": float(ext_oof_nll),
        "ext_oof_balanced_nll": float(ext_oof_balanced_nll),
        "balanced_nll": float(ext_oof_balanced_nll),
        "n_features": int(X.shape[1]),
        "n_rows_used": int(len(y)),
        "zero_official_train_exposure": True,
    }
    out_path = Path(out_json)
    zero_shot_metrics, zero_shot_ba, zero_shot_balanced, eval_path = \
        None, None, None, None
    if eval_npz is not None:
        logprobs, probs, ok_eval = predict_clm_tagdiff_head(eval_npz, payload)
        eval_packed = _coerce_clm_data(eval_npz)
        ids_eval = ([str(i) for i in np.asarray(eval_packed["ids"]).tolist()]
                    if "ids" in eval_packed
                    else [str(i) for i in range(len(ok_eval))])
        arrays = {}
        if "model" in eval_packed:
            eval_labels = [str(m).strip()
                           for m in np.asarray(eval_packed["model"]).tolist()]
            y_eval = np.array([lookup.get(m, -1) for m in eval_labels],
                              dtype=np.int64)
            labelled_ok = ok_eval & (y_eval >= 0)
            if labelled_ok.any() and len(np.unique(y_eval[labelled_ok])) >= 1:
                zero_shot_ba = _balanced_accuracy(
                    y_eval[labelled_ok], probs[labelled_ok].argmax(axis=1))
                zero_shot_nll = float(
                    -logprobs[labelled_ok, y_eval[labelled_ok]].mean())
                zero_shot_balanced = _class_balanced_nll(
                    logprobs[labelled_ok], y_eval[labelled_ok])
                zero_shot_metrics = {
                    "balanced_accuracy": float(zero_shot_ba),
                    "nll": zero_shot_nll,
                    "balanced_nll": float(zero_shot_balanced),
                    "n_eval": int(len(ok_eval)),
                    "n_labelled_ok": int(labelled_ok.sum()),
                }
                arrays["zero_shot_nll"] = np.asarray(zero_shot_nll)
                arrays["zero_shot_balanced_nll"] = np.asarray(
                    float(zero_shot_balanced))
                arrays["balanced_nll"] = np.asarray(float(zero_shot_balanced))
            ba_value = float(zero_shot_ba) if zero_shot_ba is not None else float("nan")
            arrays["y"] = y_eval
            arrays["ba"] = np.asarray(ba_value)
            arrays["balanced_accuracy"] = np.asarray(ba_value)
            arrays["zero_shot_ba"] = np.asarray(ba_value)
        eval_path = out_path.parent / "tagdiff_zero_shot_eval.npz"
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(eval_path, ids=np.asarray(ids_eval), authors=np.asarray(authors),
                 ok=ok_eval, probs=probs, logprobs=logprobs, **arrays)
        payload["zero_shot_metrics"] = zero_shot_metrics
        payload["zero_shot_ba"] = (
            float(zero_shot_ba) if zero_shot_ba is not None else None)
        payload["zero_shot_balanced_nll"] = (
            float(zero_shot_balanced) if zero_shot_balanced is not None else None)
        payload["zero_shot_nll"] = (
            float(zero_shot_metrics["nll"]) if zero_shot_metrics else None)
        payload["zero_shot_eval_path"] = str(eval_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    summary = dict(payload)
    summary["out_json"] = str(out_path)
    return summary


def predict_clm_tagdiff_head(data, head_json_or_dict):
    """Pure-NumPy tagdiff head inference; no sklearn or pickle at run time.

    Returns ``(logprobs [N, K], probs [N, K], ok [N])`` from packed CLM
    ``data`` (path / NpzFile / mapping) and a head saved by
    ``fit_clm_tagdiff_head`` (JSON path or dict). A raw binary sklearn
    head with ``coef`` of shape ``(1, D)`` is accepted alongside the
    normalized ``(K, D)`` layout. Numerically stable log-softmax;
    ``ok=False`` rows get uniform probs and ``-log(K)`` logprobs.

    Dispatch is on ``head.get("feature_version", "v1")``: heads without the
    field (all legacy v1 JSONs) take the original v1 path below unchanged,
    so they predict bit-identically; ``"v2"`` heads use the HAC/tail/length
    features stored in the head (``v_ext``, ``L0``, ``best_nu``,
    ``best_len_scale``, ``hac_lag``).
    """
    head = _load_tagdiff_head(head_json_or_dict)
    feature_version = str(head.get("feature_version", "v1") or "v1").strip().lower()
    if feature_version == "joint_v2":
        raise ValueError(
            "Joint tagdiff heads must be evaluated with "
            "predict_joint_clm_tagdiff_head.")
    if feature_version == "v2":
        comp = _extract_clm_tagdiff_components(
            data, hac_lag=int(head.get("hac_lag", 4)))
        authors_data = list(comp["authors"])
        authors_head = ([str(a) for a in head["authors"]]
                        if "authors" in head else list(authors_data))
        if authors_head != authors_data:
            raise ValueError(
                f"Tagdiff head authors {authors_head} do not match data "
                f"authors {authors_data}.")
        n_classes_v2 = len(authors_head)
        if head.get("v_ext") is None:
            v_ext_v2 = np.zeros(comp["n_pairs"], dtype=np.float64)
        else:
            v_ext_v2 = np.asarray(head["v_ext"], dtype=np.float64).ravel()
        if v_ext_v2.size != comp["n_pairs"]:
            raise ValueError(
                f"Tagdiff v2 head v_ext has {v_ext_v2.size} entries, "
                f"expected {comp['n_pairs']} pairs.")
        nu_v2 = float(head.get("best_nu", head.get("nu", 32.0)))
        L0_v2 = float(head.get("L0", 1.0))
        X_raw, log_exp = _build_tagdiff_raw(
            [comp], np.arange(comp["X_pre"].shape[0]), [v_ext_v2], [L0_v2], nu_v2)
        return _tagdiff_probs_from_raw(head, X_raw, log_exp, comp["ok"],
                                       n_classes_v2)
    if feature_version != "v1":
        raise ValueError(
            f"Unknown tagdiff feature_version {feature_version!r}.")
    X, ok, authors_data = extract_clm_tagdiff_features(data)
    authors_head = ([str(a) for a in head["authors"]]
                    if "authors" in head else list(authors_data))
    if authors_head != authors_data:
        raise ValueError(
            f"Tagdiff head authors {authors_head} do not match data "
            f"authors {authors_data}.")
    n_classes = len(authors_head)
    try:
        mean = np.asarray(head["mean"], dtype=np.float64).ravel()
        scale = np.asarray(head["scale"], dtype=np.float64).ravel()
        coef_raw, intercept_raw = head["coef"], head["intercept"]
    except KeyError as exc:
        raise ValueError(f"Tagdiff head is missing '{exc.args[0]}'.") from exc
    coef, intercept = _tagdiff_full_coef(coef_raw, intercept_raw, n_classes)
    if mean.shape != scale.shape or coef.shape[1:] != mean.shape \
            or X.shape[1] != mean.size:
        raise ValueError(
            f"Tagdiff head feature size {mean.size} does not match data "
            f"features {X.shape[1]}.")
    mean_safe = np.where(np.isfinite(mean), mean, 0.0)
    scale_safe = np.where(np.isfinite(scale) & (scale != 0.0), scale, 1.0)
    coef_safe = np.where(np.isfinite(coef), coef, 0.0)
    intercept_safe = np.where(np.isfinite(intercept), intercept, 0.0)
    logits = ((X - mean_safe) / scale_safe) @ coef_safe.T + intercept_safe
    logits = np.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logprobs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probs = np.exp(logprobs)
    logprobs = np.nan_to_num(logprobs, nan=0.0, posinf=0.0, neginf=-1e6)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    if (~ok).any():
        probs[~ok] = 1.0 / n_classes
        logprobs[~ok] = -math.log(n_classes) if n_classes > 1 else 0.0
    return (logprobs.astype(np.float64), probs.astype(np.float64), ok)


def _fit_clm_tagdiff_head_v2(ext_npz, out_json, *, eval_npz=None, c_grid,
                             nu_grid, len_scale_grid, hac_lag):
    """``feature_version="v2"`` implementation of ``fit_clm_tagdiff_head``."""
    c_grid, nu_grid, len_scale_grid, hac_lag = _validate_tagdiff_grids(
        c_grid, nu_grid, len_scale_grid, hac_lag)
    packed = _coerce_clm_data(ext_npz)
    comp = _extract_clm_tagdiff_components(packed, hac_lag=hac_lag)
    authors = list(comp["authors"])
    n_classes = len(authors)
    y_all, groups_all = _tagdiff_labels_groups([packed], authors)
    if len(y_all) != comp["X_pre"].shape[0]:
        raise ValueError("CLM 'model' labels do not match the trajectory rows.")
    keep = comp["ok"] & (y_all >= 0)
    filt = _subset_tagdiff_components(comp, np.flatnonzero(keep))
    y, groups = y_all[keep], groups_all[keep]
    if len(y) < 4 or len(np.unique(y)) < 2:
        raise ValueError(
            f"Tagdiff fitting needs >=2 labelled classes over several valid "
            f"rows; got {len(y)} usable rows, "
            f"counts={np.bincount(y, minlength=n_classes).tolist() if len(y) else []}.")
    fitted = _fit_tagdiff_from_components(
        [filt], y, groups, n_classes, c_grid=c_grid, nu_grid=nu_grid,
        len_scale_grid=len_scale_grid)
    pairs = [[authors[a], authors[b]]
             for a in range(n_classes) for b in range(a + 1, n_classes)]
    payload = {
        "feature_version": "v2",
        "authors": list(authors),
        "mean": fitted["mean"].tolist(),
        "scale": fitted["scale"].tolist(),
        "coef": fitted["coef"].tolist(),
        "intercept": fitted["intercept"].tolist(),
        "best_C": float(fitted["best_C"]),
        "best_nu": float(fitted["best_nu"]),
        "nu": float(fitted["best_nu"]),
        "best_len_scale": float(fitted["best_len_scale"]),
        "len_scale": float(fitted["best_len_scale"]),
        "hac_lag": int(hac_lag),
        "tail_qs": list(_TAGDIFF_TAIL_QS),
        "v_ext": fitted["v_ext_list"][0].astype(np.float64).tolist(),
        "L0": float(fitted["L0_list"][0]),
        "pairs": pairs,
        "ext_oof_ba": float(fitted["ext_oof_ba"]),
        "ext_oof_nll": float(fitted["ext_oof_nll"]),
        "ext_oof_balanced_nll": float(fitted["ext_oof_balanced_nll"]),
        "balanced_nll": float(fitted["ext_oof_balanced_nll"]),
        "n_features": int(fitted["n_features"]),
        "n_coef_features": int(fitted["coef"].shape[1]),
        "n_rows_used": int(len(y)),
        "zero_official_train_exposure": True,
    }
    out_path = Path(out_json)
    if eval_npz is not None:
        _add_tagdiff_zero_shot(
            payload, out_path, predict_data=eval_npz,
            predict_fn=predict_clm_tagdiff_head,
            labels_packed=_coerce_clm_data(eval_npz), authors=authors,
            eval_filename="tagdiff_zero_shot_eval.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    summary = dict(payload)
    summary["out_json"] = str(out_path)
    return summary


def _joint_backbone_names(head, fallback_count):
    raw = head.get("backbones")
    if isinstance(raw, (list, tuple)) and raw:
        names = []
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                names.append(str(item.get("name", f"backbone_{i}")))
            else:
                names.append(str(item))
        return names
    details = head.get("backbone_details")
    if isinstance(details, (list, tuple)) and details:
        return [str(d.get("name", f"backbone_{i}")) if isinstance(d, dict)
                else f"backbone_{i}" for i, d in enumerate(details)]
    v_ext = head.get("v_ext")
    if isinstance(v_ext, (list, tuple)):
        count = len(v_ext)
    elif isinstance(v_ext, dict):
        count = len(v_ext)
    else:
        count = int(fallback_count)
    return [f"backbone_{i}" for i in range(count)]


def _joint_per_backbone(head, key, names):
    value = head.get(key)
    if isinstance(value, dict):
        try:
            return [value[name] for name in names]
        except KeyError as exc:
            raise ValueError(
                f"Joint tagdiff head {key} is missing backbone {exc.args[0]!r}.") from exc
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * len(names)


def fit_joint_clm_tagdiff_head(ext_sources, out_json, *, eval_sources=None,
                               c_grid=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
                               nu_grid=(16.0, 32.0, 64.0),
                               len_scale_grid=(0.0, 0.25, 0.5), hac_lag=4,
                               backbone_names=None, backbones=None):
    """Fit a dual-backbone joint zero-exposure tagdiff head (``joint_v2``).

    ``ext_sources`` is a list of packed CLM score dicts/paths
    ``[scores_A, scores_B, ...]`` sharing the same author order, the same
    external rows, ``prompt_id``s and ``model`` labels (sources carrying
    those fields must agree exactly), but possibly different tokenizers
    (hence different per-backbone token lengths). V2 features are extracted
    per backbone and concatenated as ``[x_0, x_1, ..., t*_0 - t*_1, ...]``;
    the joint vector is standardized, augmented with the per-backbone
    length interaction ``len_scale * z * log(L_b / L0_b)``, and a balanced
    L2 logistic head is fitted. ``best_C``/``best_nu``/``best_len_scale``
    jointly minimize prompt-grouped external OOF class-balanced NLL, with
    each backbone's ``v_ext``/``L0`` recomputed strictly inside each fold
    train. The JSON head stores ``backbones`` metadata plus per-backbone
    ``v_ext``/``L0`` and ``feature_version="joint_v2"``. With
    ``eval_sources`` (aligned test dicts), also writes the sibling
    ``tagdiff_joint_zero_shot_eval.npz`` from the eval files' own labels.
    """
    c_grid, nu_grid, len_scale_grid, hac_lag = _validate_tagdiff_grids(
        c_grid, nu_grid, len_scale_grid, hac_lag)
    sources = _tagdiff_source_list(ext_sources)
    if not sources:
        raise ValueError("fit_joint_clm_tagdiff_head needs at least one source.")
    names_in = backbone_names if backbone_names is not None else backbones
    if names_in is None:
        names = [f"backbone_{i}" for i in range(len(sources))]
    elif isinstance(names_in, str):
        names = [names_in]
    else:
        names = [str(n) for n in names_in]
    if len(names) != len(sources):
        raise ValueError(
            f"Got {len(names)} backbone names for {len(sources)} sources.")
    if len(set(names)) != len(names):
        raise ValueError("Joint backbone names must be unique.")
    packed_list = [_coerce_clm_data(s) for s in sources]
    components = [_extract_clm_tagdiff_components(p, hac_lag=hac_lag)
                  for p in packed_list]
    authors = list(components[0]["authors"])
    for name, comp in zip(names[1:], components[1:]):
        if list(comp["authors"]) != authors:
            raise ValueError(
                f"Joint backbone {name!r} authors {comp['authors']} do not "
                f"match the first backbone authors {authors}.")
    n_rows = components[0]["X_pre"].shape[0]
    for name, comp in zip(names[1:], components[1:]):
        if comp["X_pre"].shape[0] != n_rows:
            raise ValueError(
                f"Joint backbone {name!r} has {comp['X_pre'].shape[0]} rows, "
                f"expected {n_rows} (sources must be row-aligned).")
    n_classes = len(authors)
    y_all, groups_all = _tagdiff_labels_groups(packed_list, authors)
    if len(y_all) != n_rows:
        raise ValueError("CLM 'model' labels do not match the trajectory rows.")
    ok_joint = components[0]["ok"].copy()
    for comp in components[1:]:
        ok_joint &= comp["ok"]
    keep = ok_joint & (y_all >= 0)
    filt = [_subset_tagdiff_components(c, np.flatnonzero(keep))
            for c in components]
    y, groups = y_all[keep], groups_all[keep]
    if len(y) < 4 or len(np.unique(y)) < 2:
        raise ValueError(
            f"Joint tagdiff fitting needs >=2 labelled classes over several "
            f"valid rows; got {len(y)} usable rows, "
            f"counts={np.bincount(y, minlength=n_classes).tolist() if len(y) else []}.")
    fitted = _fit_tagdiff_from_components(
        filt, y, groups, n_classes, c_grid=c_grid, nu_grid=nu_grid,
        len_scale_grid=len_scale_grid)
    v_ext_list = [v.astype(np.float64).tolist() for v in fitted["v_ext_list"]]
    L0_list = [float(v) for v in fitted["L0_list"]]
    pairs = [[authors[a], authors[b]]
             for a in range(n_classes) for b in range(a + 1, n_classes)]
    payload = {
        "feature_version": "joint_v2",
        "authors": list(authors),
        "backbones": list(names),
        "backbone_details": [
            {"name": name, "authors": list(authors),
             "v_ext": v_ext_list[i], "L0": L0_list[i]}
            for i, name in enumerate(names)],
        "n_backbones": int(len(names)),
        "mean": fitted["mean"].tolist(),
        "scale": fitted["scale"].tolist(),
        "coef": fitted["coef"].tolist(),
        "intercept": fitted["intercept"].tolist(),
        "best_C": float(fitted["best_C"]),
        "best_nu": float(fitted["best_nu"]),
        "nu": float(fitted["best_nu"]),
        "best_len_scale": float(fitted["best_len_scale"]),
        "len_scale": float(fitted["best_len_scale"]),
        "hac_lag": int(hac_lag),
        "tail_qs": list(_TAGDIFF_TAIL_QS),
        "v_ext": v_ext_list,
        "v_ext_per_backbone": v_ext_list,
        "L0": L0_list,
        "L0_per_backbone": L0_list,
        "pairs": pairs,
        "tstar_diff": "t_star_0 - t_star_b for each backbone b >= 1",
        "ext_oof_ba": float(fitted["ext_oof_ba"]),
        "ext_oof_nll": float(fitted["ext_oof_nll"]),
        "ext_oof_balanced_nll": float(fitted["ext_oof_balanced_nll"]),
        "balanced_nll": float(fitted["ext_oof_balanced_nll"]),
        "n_features": int(fitted["n_features"]),
        "n_coef_features": int(fitted["coef"].shape[1]),
        "n_rows_used": int(len(y)),
        "zero_official_train_exposure": True,
    }
    out_path = Path(out_json)
    if eval_sources is not None:
        eval_list = _tagdiff_source_list(eval_sources)
        if len(eval_list) != len(sources):
            raise ValueError(
                f"Got {len(eval_list)} eval sources for {len(sources)} backbones.")
        packed_eval = [_coerce_clm_data(s) for s in eval_list]
        labels_packed = next((p for p in packed_eval if "model" in p),
                             packed_eval[0])
        _add_tagdiff_zero_shot(
            payload, out_path, predict_data=eval_list,
            predict_fn=predict_joint_clm_tagdiff_head,
            labels_packed=labels_packed, authors=authors,
            eval_filename="tagdiff_joint_zero_shot_eval.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    summary = dict(payload)
    summary["out_json"] = str(out_path)
    return summary


def predict_joint_clm_tagdiff_head(data_sources, head_json_or_dict):
    """Pure-NumPy joint tagdiff inference on aligned per-backbone CLMs.

    ``data_sources`` is ``[test_A, test_B, ...]`` (packed dicts/paths, one
    per backbone, same author order and row alignment as in fitting; token
    lengths may differ per backbone). Returns ``(logprobs [N, K], probs
    [N, K], ok [N])`` where ``ok`` requires every backbone to be valid;
    ``ok=False`` rows get uniform probs and ``-log(K)`` logprobs.
    """
    head = _load_tagdiff_head(head_json_or_dict)
    feature_version = str(head.get("feature_version", "v1") or "v1").strip().lower()
    if feature_version != "joint_v2":
        raise ValueError(
            "predict_joint_clm_tagdiff_head requires a "
            f"feature_version='joint_v2' head, got {feature_version!r}.")
    sources = _tagdiff_source_list(data_sources)
    names = _joint_backbone_names(head, len(sources))
    if len(sources) != len(names):
        raise ValueError(
            f"Joint tagdiff head has {len(names)} backbones {names}, but "
            f"{len(sources)} test sources were given.")
    hac_lag = int(head.get("hac_lag", 4))
    components = [_extract_clm_tagdiff_components(s, hac_lag=hac_lag)
                  for s in sources]
    authors_head = ([str(a) for a in head["authors"]]
                    if "authors" in head else list(components[0]["authors"]))
    for name, comp in zip(names, components):
        if list(comp["authors"]) != authors_head:
            raise ValueError(
                f"Joint backbone {name!r} authors {comp['authors']} do not "
                f"match head authors {authors_head}.")
    n_rows = components[0]["X_pre"].shape[0]
    for name, comp in zip(names[1:], components[1:]):
        if comp["X_pre"].shape[0] != n_rows:
            raise ValueError(
                f"Joint backbone {name!r} has {comp['X_pre'].shape[0]} test "
                f"rows, expected {n_rows}.")
    v_ext_list = [np.asarray(v, dtype=np.float64).ravel()
                  for v in _joint_per_backbone(head, "v_ext", names)]
    L0_list = [float(v) for v in _joint_per_backbone(head, "L0", names)]
    nu = float(head.get("best_nu", head.get("nu", 32.0)))
    X_raw, log_exp = _build_tagdiff_raw(
        components, np.arange(n_rows), v_ext_list, L0_list, nu)
    ok_joint = components[0]["ok"].copy()
    for comp in components[1:]:
        ok_joint &= comp["ok"]
    return _tagdiff_probs_from_raw(head, X_raw, log_exp, ok_joint,
                                   len(authors_head))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--clm-npz", type=Path, help="Family-CLM scores.npz")
    source.add_argument("--glm-cache", type=Path, help="GLM likelihood cache dir")
    parser.add_argument("--pretrain-npz", type=Path, default=None,
                        help="Prompt-disjoint external Family-CLM trajectories "
                             "for zero-exposure pretraining (warm-starts Stage-2 "
                             "unless --zero-exposure-only)")
    parser.add_argument("--zero-exposure-only", action="store_true",
                        help="Pretrain on --pretrain-npz and zero-shot evaluate "
                             "on --eval-npz/--clm-npz without reading --train-csv")
    parser.add_argument("--eval-npz", type=Path, default=None,
                        help="Official packed scores for zero-shot evaluation "
                             "(default: --clm-npz)")
    parser.add_argument("--pretrain-output", type=Path, default=None,
                        help="Pretraining output dir (default: <output>/pretrained_external, "
                             "or <output> with --zero-exposure-only)")
    parser.add_argument("--pretrain-epochs", type=int, default=None,
                        help="Pretraining epochs (default: --epochs)")
    parser.add_argument("--mode", choices=("pairwise", "multiclass"), default="multiclass")
    parser.add_argument("--author-a")
    parser.add_argument("--author-b")
    parser.add_argument("--binary-top1-only", action="store_true",
                        help="GLM cache: rank -> top1=(rank==0), drop rank/logrank (canonical 12ch)")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.clm_npz is None and args.glm_cache is None and args.pretrain_npz is None:
        parser.error("One of --clm-npz, --glm-cache or --pretrain-npz is required.")
    if args.zero_exposure_only and args.pretrain_npz is None:
        parser.error("--zero-exposure-only requires --pretrain-npz.")
    if args.pretrain_npz is not None and args.glm_cache is not None:
        parser.error("--pretrain-npz cannot be combined with --glm-cache.")
    if args.pretrain_npz is not None or args.zero_exposure_only:
        if args.mode != "multiclass":
            parser.error("--pretrain-npz/--zero-exposure-only supports "
                         "--mode multiclass (21-ch stacked CLM channels).")
        pre_epochs = args.pretrain_epochs if args.pretrain_epochs is not None else args.epochs
        if args.zero_exposure_only:
            target = args.eval_npz or args.clm_npz
            if target is None:
                parser.error("--zero-exposure-only needs --eval-npz or --clm-npz "
                             "as the official zero-shot eval target.")
            pre_out = args.pretrain_output or args.output
            summary = pretrain_clm_trajectory_reader(
                args.pretrain_npz, pre_out, eval_npz=target,
                max_epochs=pre_epochs, patience=args.patience, lr=args.lr,
                batch_size=args.batch_size, max_len=args.max_len,
                device=args.device, seed=args.seed)
            print(json.dumps({"pretrained_path": summary["pretrained_path"],
                              "classes": summary["classes"],
                              "zero_shot_metrics": summary["zero_shot_metrics"]},
                             indent=2, default=str))
            return
        if args.clm_npz is None:
            parser.error("--pretrain-npz fine-tuning requires --clm-npz "
                         "(official Stage-2 scores); add --zero-exposure-only "
                         "for pretrain-only mode.")
        result = train_clm_trajectory_reader(
            args.clm_npz, args.train_csv, args.output,
            pretrain_npz=args.pretrain_npz,
            eval_npz=args.eval_npz or args.clm_npz,
            pretrain_out_dir=args.pretrain_output,
            epochs=args.epochs, pretrain_epochs=args.pretrain_epochs,
            patience=args.patience, lr=args.lr,
            batch_size=args.batch_size, max_len=args.max_len,
            device=args.device, seed=args.seed)
        print(json.dumps({"metrics": result["metrics"],
                          "zero_shot_metrics": result["zero_shot_metrics"],
                          "init_from": result["init_from"]}, indent=2, default=str))
        return

    import pandas as pd
    frame = pd.read_csv(args.train_csv, dtype={"id": str, "prompt_id": str, "model": str})
    frame = frame.set_index("id")
    if args.clm_npz is not None:
        data = load_clm_data(args.clm_npz)
        ids = [str(i) for i in data["ids"]]
        missing = [i for i in ids if i not in frame.index]
        if missing:
            raise ValueError(f"{len(missing)} CLM ids are absent from {args.train_csv}.")
        labels_all = frame.loc[ids, "model"].astype(str).to_numpy()
        groups_all = frame.loc[ids, "prompt_id"].astype(str).to_numpy()
        if args.mode == "pairwise":
            if not args.author_a or not args.author_b:
                parser.error("--author-a/--author-b are required for pairwise CLM mode.")
            seqs, _, swap_pairs, flip_channels = pair_channels_from_clm(
                data, args.author_a, args.author_b)
            keep = np.isin(labels_all, [args.author_a, args.author_b])
            seqs = [s for s, k in zip(seqs, keep) if k]
            y = (labels_all[keep] == args.author_b).astype(np.int64)  # 0=a, 1=b
            result = train_and_eval_oof(
                seqs, y, groups_all[keep], mode="pairwise", classes=[args.author_a, args.author_b],
                swap_pairs=swap_pairs, flip_channels=flip_channels,
                max_epochs=args.epochs, patience=args.patience, lr=args.lr,
                batch_size=args.batch_size, max_len=args.max_len,
                device=args.device, seed=args.seed, output_dir=args.output)
        else:
            seqs, _, authors = multiclass_channels_from_clm(data)
            keep = np.isin(labels_all, authors)
            seqs = [s for s, k in zip(seqs, keep) if k]
            result = train_and_eval_oof(
                seqs, labels_all[keep], groups_all[keep], mode="multiclass",
                classes=authors, max_epochs=args.epochs, patience=args.patience,
                lr=args.lr, batch_size=args.batch_size, max_len=args.max_len,
                device=args.device, seed=args.seed, output_dir=args.output)
    else:
        if args.mode != "pairwise":
            parser.error("GLM-cache input currently supports --mode pairwise "
                         "(build stacked channels with build_stacked_channels for multiclass).")
        ids = frame.index.astype(str).tolist()
        seqs, _, swap_pairs, flip_channels = load_glm_pair_channels(
            args.glm_cache, ids=ids, binary_top1_only=args.binary_top1_only)
        labels_all = frame["model"].astype(str).to_numpy()
        groups_all = frame["prompt_id"].astype(str).to_numpy()
        pair = ("glm-5.3", "glm-5.3-flash")
        keep = np.isin(labels_all, pair)
        seqs = [s for s, k in zip(seqs, keep) if k]
        y = (labels_all[keep] == pair[1]).astype(np.int64)  # 0=glm-5.3, 1=flash
        result = train_and_eval_oof(
            seqs, y, groups_all[keep], mode="pairwise", classes=list(pair),
            swap_pairs=swap_pairs, flip_channels=flip_channels,
            max_epochs=args.epochs, patience=args.patience, lr=args.lr,
            batch_size=args.batch_size, max_len=args.max_len,
            device=args.device, seed=args.seed, output_dir=args.output)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    _main()
