"""v60 Bidirectional Prompt-Cluster Group Readers (Bi-Cluster) & prompt_emb_q8_soup50.

Clean, production-grade wrapper for:
  1. Extracting BOTH canonical `Qwen3-Embedding-8B` base (`causal_eos`) AND merged
     `prompt_emb_q8_soup50` (`causal_mean`, verified ARI@0.625=0.99450 vs base 0.94986)
     in ONE isolated GPU subprocess (~4-6 min on 2xT4).
  2. Capped agglomerative clustering with optional CSLS hubness suppression & hybrid
     similarity blending (`hyb75 = 0.75 * soup50 + 0.25 * base` or Hybrid-V2 lexical+P_perp).
  3. Isolated subprocess inference for any subset of the 4 heterogeneous Bi-Cluster
     group readers (`bicl_phi4`, `bicl_q14`, `bicl_mistral`, `bicl_gemma`) with
     configurable `max_k` (6 or 8) and `twin_w` (0.15) and zero VRAM residue between stages.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import log_softmax as sp_lsm

LABELS: tuple[str, ...] = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
)

# Default temperatures & relative weights from verified public Bi-Cluster calibrations
DEFAULT_READER_SPECS: dict[str, dict[str, Any]] = {
    "bicl_phi4": {
        "ckpt_sub": "cluster_phi4_soup3_v22_v18r12",
        "base_must": ("phi-4",),
        "temp": 0.9482,
        "quant_4bit": False,
        "max_cluster_tokens": 1280,
        "pack_tokens": 1280,
        "w_rel": 0.1362,
    },
    "bicl_q14": {
        "ckpt_sub": "cluster_q14_soup_v20_v18r",
        "base_must": ("qwen", "14b-base"),
        "temp": 1.0122,
        "quant_4bit": False,
        "max_cluster_tokens": 1280,
        "pack_tokens": 1280,
        "w_rel": 0.1362,
    },
    "bicl_mistral": {
        "ckpt_sub": "cluster_mistral24b_soup_v20_v18r",
        "base_must": ("mistral-small-24b",),
        "temp": 0.9844,
        "quant_4bit": True,
        "precopy": True,
        "max_cluster_tokens": 1280,
        "pack_tokens": 2048,
        "w_rel": 0.2987,
    },
    "bicl_gemma": {
        "ckpt_sub": "cluster_gemma4_31b_soup3_v21r",
        "base_must": ("gemma4-31b",),
        "temp": 0.9116,
        "quant_4bit": True,
        "precopy": True,
        "gpu0_layers": 26,
        "max_cluster_tokens": 1900,
        "pack_tokens": 2048,
        "w_rel": 0.2652,
    },
}

# 100% Prize-Compliant Self-Trained Proprietary Bi-Cluster Reader Specs (v61)
# Registered under distinct names so own_g4_12b_v1 (328 LoRA pairs) never trips
# public bicl_gemma's 31B (410 pairs) check.
OWN_READER_SPECS: dict[str, dict[str, Any]] = {
    "own_phi4_v1": {
        "ckpt_sub": "ntl-bicl-phi4-14b",
        "base_must": ("phi-4",),
        "temp": 1.0,
        "quant_4bit": True,
        "precopy": True,
        "proportional_trunc": True,
        "max_cluster_tokens": 1536,
        "pack_tokens": 2048,
        "twin_w": 0.50,
        "w_rel": 0.34,
    },
    "own_g4_12b_v1": {
        "ckpt_sub": "ntl-bicl-gemma4-12b",
        "base_must": ("gemma-4", "12b"),
        "temp": 1.0,
        "quant_4bit": True,
        "precopy": True,
        "proportional_trunc": True,
        "max_cluster_tokens": 1536,
        "pack_tokens": 2048,
        "twin_w": 0.50,
        "w_rel": 0.36,
    },
    "own_q14_v1": {
        "ckpt_sub": "ntl-bicl-qwen3-14b",
        "base_must": ("qwen", "14b-base"),
        "temp": 1.0,
        "quant_4bit": True,
        "precopy": True,
        "proportional_trunc": True,
        "max_cluster_tokens": 1536,
        "pack_tokens": 2048,
        "twin_w": 0.50,
        "w_rel": 0.30,
    },
}

ALL_READER_SPECS: dict[str, dict[str, Any]] = {**DEFAULT_READER_SPECS, **OWN_READER_SPECS}

INPUT_ROOTS: tuple[Path, ...] = (Path("/kaggle/input"),)


def _input_roots() -> tuple[Path, ...]:
    ov = os.environ.get("NTLLM_INPUT_ROOT", "").strip()
    if ov:
        p = Path(ov)
        if p != Path("/kaggle/input"):
            return (p, Path("/kaggle/input"))
    return INPUT_ROOTS


def find_input_file(filename: str, must_have: tuple[str, ...] = (), must_not: tuple[str, ...] = ()) -> Path | None:
    for inp in _input_roots():
        if not inp.exists():
            continue
        for p in sorted(inp.rglob(filename)):
            if not p.is_file():
                continue
            s = str(p).lower()
            if all(m.lower() in s for m in must_have) and not any(x.lower() in s for x in must_not):
                return p
    return None


def find_model_dir(must_have: tuple[str, ...], must_not: tuple[str, ...] = ()) -> Path | None:
    for inp in _input_roots():
        if not inp.exists():
            continue
        for p in sorted(inp.rglob("config.json")):
            if not p.is_file():
                continue
            d = p.parent
            s = str(d).lower()
            if all(m.lower() in s for m in must_have) and not any(x.lower() in s for x in must_not):
                if any(d.glob("*.safetensors")):
                    return d
    return None


def csls_adjust(S: np.ndarray, k: int = 32) -> np.ndarray:
    """Cross-domain similarity local scaling (CSLS) to suppress hubness before clustering.

    Uses k > 18 (default 32) so true 18-passage panels are never penalized against themselves.
    """
    S = np.asarray(S, dtype=np.float32)
    n = S.shape[0]
    if n <= 2:
        return S.copy()
    k_eff = min(max(1, int(k)), n - 1)
    A = S.copy()
    np.fill_diagonal(A, -np.inf)
    # Top-k mean similarity per row
    part = np.partition(A, -k_eff, axis=1)[:, -k_eff:]
    r = part.mean(axis=1)
    out = 2.0 * S - r[:, None] - r[None, :]
    np.fill_diagonal(out, 1.0)
    return out


def refine_intersection_groups(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Common refinement (intersection) of two clusterings: merge only when both agree."""
    a = np.asarray(g_a, dtype=np.int64).ravel()
    b = np.asarray(g_b, dtype=np.int64).ravel()
    assert a.size == b.size, f"group length mismatch: {a.size} vs {b.size}"
    _, a_d = np.unique(a, return_inverse=True)
    _, b_d = np.unique(b, return_inverse=True)
    stride = int(b_d.max()) + 2 if b_d.size else 2
    _, inv = np.unique(a_d * stride + b_d, return_inverse=True)
    return inv.astype(np.int64)


def capped_agglo(
    S: np.ndarray,
    cap: int = 18,
    thr: float = 0.625,
    *,
    min_edge: float | None = None,
    csls_min: float | None = None,
    csls_pen: float = 0.0,
    csls_k: int = 32,
    author_probs: np.ndarray | None = None,
    auth_pen: float = 0.0,
) -> np.ndarray:
    """Fast average-link capped agglomerative clustering with optional min-edge floor, CSLS & author penalty."""
    n = len(S)
    if n <= 1 or cap < 2:
        return np.arange(n, dtype=np.int64)

    A = np.asarray(S, dtype=np.float32).copy()
    use_me = (min_edge is not None)
    me_thr = float(min_edge) if use_me else -np.inf
    M_min = A.copy() if use_me else None
    if csls_min is not None and csls_pen > 0.0 and n > max(3, int(csls_k) + 1):
        C_mat = csls_adjust(A, k=int(csls_k))
        deficit = np.maximum(0.0, float(csls_min) - C_mat)
        A = A - float(csls_pen) * deficit
    if author_probs is not None and auth_pen > 0.0:
        P = np.asarray(author_probs, dtype=np.float32)
        coll = P @ P.T
        A = A - float(auth_pen) * coll

    np.fill_diagonal(A, -np.inf)
    if M_min is not None:
        np.fill_diagonal(M_min, -np.inf)
    rows = np.arange(n, dtype=np.int64)
    size = np.ones(n, dtype=np.int32)
    alive = np.ones(n, dtype=bool)
    lab = rows.copy()
    if M_min is not None:
        A_elig0 = np.where(M_min >= me_thr, A, -np.inf)
        best_nb = A_elig0.argmax(axis=1)
        best_sc = A_elig0[rows, best_nb].copy()
        del A_elig0
    else:
        best_nb = A.argmax(axis=1)
        best_sc = A[rows, best_nb].copy()

    while True:
        left = int(best_sc.argmax())
        if not np.isfinite(best_sc[left]) or best_sc[left] < thr:
            break
        right = int(best_nb[left])
        ms = int(size[left] + size[right])
        A[left] = (size[left] * A[left] + size[right] * A[right]) / float(ms)
        A[:, left] = A[left]
        A[left, left] = -np.inf
        A[right, :] = -np.inf
        A[:, right] = -np.inf
        if M_min is not None:
            M_min[left] = np.minimum(M_min[left], M_min[right])
            M_min[:, left] = M_min[left]
            M_min[left, left] = -np.inf
            M_min[right, :] = -np.inf
            M_min[:, right] = -np.inf
        alive[right] = False
        best_sc[right] = -np.inf
        size[left] = ms
        lab[lab == right] = left

        need = (best_nb == left) | (best_nb == right) | (rows == left)
        for r in np.flatnonzero(alive & need):
            ok_r = (size[r] + size <= cap)
            if M_min is not None:
                ok_r = ok_r & (M_min[r] >= me_thr)
            elig = np.where(ok_r, A[r], -np.inf)
            best_nb[r] = int(elig.argmax())
            best_sc[r] = float(elig[best_nb[r]])

        cand = A[:, left]
        pref = (cand > best_sc) | ((cand == best_sc) & (left < best_nb))
        imp = alive & (size + ms <= cap) & np.isfinite(cand) & pref
        if M_min is not None:
            imp = imp & (M_min[:, left] >= me_thr)
        best_nb[imp] = left
        best_sc[imp] = cand[imp]

    _, inv = np.unique(lab, return_inverse=True)
    return inv.astype(np.int64)


def combine_bicl_reader_lps_with_meta(
    reader_outputs: dict[str, dict[str, np.ndarray]],
    weights: dict[str, float] | None = None,
    *,
    twin_w: float = 0.15,
    twin_w_map: dict[str, float] | None = None,
    convex_head_alpha: float | None = None,
    convex_head_alpha_map: dict[str, float] | None = None,
    planned_readers: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted log-prob combination returning `(lp [N,18], multi_frac [N], cov_q in (0,1])`.

    When ``convex_head_alpha`` (or per-reader ``convex_head_alpha_map[name]``) is set in
    ``[0, 1]``, combines each reader's calibrated ``plain`` and ``cent`` log-probs via the
    scale-preserving convex mix ``(1 - alpha) * plain + alpha * cent`` on multi-passage rows
    (zero temperature inflation; ``alpha=1.0`` uses pure ``cent`` on multi-passage rows).
    """
    names = []
    for n, r in reader_outputs.items():
        if r is None:
            continue
        pl = np.asarray(r["plain"], dtype=np.float64)
        ce = np.asarray(r["cent"], dtype=np.float64)
        if np.isfinite(pl).all() and np.isfinite(ce).all():
            names.append(n)
    if not names:
        raise ValueError("No valid finite Bi-Cluster reader outputs provided")
    w_src = weights or {}
    raw_w = np.array(
        [float(w_src.get(n, ALL_READER_SPECS.get(n, {}).get("w_rel", 1.0))) for n in names],
        dtype=np.float64,
    )
    sum_w = max(float(raw_w.sum()), 1e-12)
    w = raw_w / sum_w
    if planned_readers:
        p_sum = sum(
            float(w_src.get(n, ALL_READER_SPECS.get(n, {}).get("w_rel", 1.0)))
            for n in planned_readers
        )
        cov_q = float(np.clip(sum_w / max(p_sum, 1e-12), 0.0, 1.0))
    else:
        cov_q = 1.0
    N = int(reader_outputs[names[0]]["plain"].shape[0])
    C = int(reader_outputs[names[0]]["plain"].shape[1])
    acc = np.zeros((N, C), dtype=np.float64)
    acc_plain = np.zeros((N, C), dtype=np.float64)
    multi_frac = np.zeros(N, dtype=np.float64)
    tw_src = twin_w_map or {}
    cvx_map = convex_head_alpha_map or {}
    all_pure_cent = all(
        (cvx_map.get(n, convex_head_alpha) is not None and float(cvx_map.get(n, convex_head_alpha)) >= 0.999)
        for n in names
    )
    for wi, n in zip(w, names):
        r = reader_outputs[n]
        plain = sp_lsm(np.asarray(r["plain"], dtype=np.float64), axis=1)
        cent = sp_lsm(np.asarray(r["cent"], dtype=np.float64), axis=1)
        multi = np.asarray(r["multi"], dtype=bool)
        acc_plain += wi * plain
        multi_frac += wi * multi.astype(np.float64)
        if all_pure_cent:
            # Strict partial-coverage pure-cent accumulation (zero plain leakage & zero m^2 damping):
            # dividing by multi_frac on multi_frac>0 rows yields exact R/m so outer e=m*q^0.35 yields q^0.35*R.
            c_cent = cent - cent.mean(axis=1, keepdims=True)
            acc += wi * np.where(multi[:, None], c_cent, 0.0)
        else:
            a_raw = cvx_map.get(n, convex_head_alpha)
            if a_raw is not None:
                a_cvx = float(np.clip(a_raw, 0.0, 1.0))
                z = sp_lsm(np.where(multi[:, None], (1.0 - a_cvx) * plain + a_cvx * cent, plain), axis=1)
            else:
                tw_n = float(tw_src.get(n, ALL_READER_SPECS.get(n, {}).get("twin_w", twin_w)))
                z = sp_lsm(plain + tw_n * np.where(multi[:, None], cent, 0.0), axis=1)
            acc += wi * z
    if all_pure_cent:
        has_m = multi_frac > 1e-8
        acc = np.where(has_m[:, None], acc / np.maximum(multi_frac[:, None], 1e-8), acc_plain)
    return sp_lsm(acc, axis=1), np.clip(multi_frac, 0.0, 1.0), cov_q


def combine_bicl_reader_lps(
    reader_outputs: dict[str, dict[str, np.ndarray]],
    weights: dict[str, float] | None = None,
    *,
    twin_w: float = 0.15,
    convex_head_alpha: float | None = None,
) -> np.ndarray:
    """Weighted log-prob combination across available Bi-Cluster readers."""
    lp, _, _ = combine_bicl_reader_lps_with_meta(
        reader_outputs, weights=weights, twin_w=twin_w, convex_head_alpha=convex_head_alpha
    )
    return lp


_SOUP50_WORKER_SRC = r'''"""Extract Qwen3-Embedding-8B base (causal_eos) + prompt_emb_q8_soup50 (causal_mean) in one load."""
import argparse, gc, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

def merge_lora_exact(model, adapter_file, scale):
    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        if name not in mods and name.startswith("model.") and name[len("model."):] in mods:
            name = name[len("model."):]
        assert name in mods, f"LoRA target missing: {name}"
        W = mods[name].weight
        A, B = sd[k], sd[k.replace(".lora_A.", ".lora_B.")]
        try:
            d = (B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale
            W.data.add_(d.to(W.dtype))
        except RuntimeError:
            torch.cuda.empty_cache()
            d = ((B.float() @ A.float()) * scale).to(W.dtype)
            W.data.add_(d.to(W.device))
        del d
        n += 1
    torch.cuda.empty_cache()
    return n

@torch.inference_mode()
def encode_texts(model, tok, texts, eos, pad, max_len=512, tok_budget=8192):
    first = next(model.parameters()).device
    ids = []
    for t in texts:
        x = tok(t, truncation=True, max_length=max_len - 1)["input_ids"]
        ids.append(x if (x and x[-1] == eos) else x + [eos])
    order = np.argsort([len(x) for x in ids], kind="stable")
    hdim = int(getattr(model.config, "hidden_size", 0) or model.config.get_text_config().hidden_size)
    emb_eos = np.zeros((len(texts), hdim), np.float16)
    emb_mean = np.zeros((len(texts), hdim), np.float16)
    budget, done = tok_budget, 0
    while done < len(order):
        end = done + 1
        while end < len(order) and (end - done + 1) * len(ids[order[end]]) <= budget:
            end += 1
        idx = order[done:end]
        try:
            width = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), width), pad, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, :len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
                att[r, :len(ids[i])] = 1
            hidden = model(input_ids=inp.to(first), attention_mask=att.to(first), use_cache=False).last_hidden_state
            att_d = att.to(hidden.device)
            vec_eos = hidden[torch.arange(len(idx), device=hidden.device), att_d.sum(1) - 1].float()
            emb_eos[idx] = F.normalize(vec_eos, dim=-1).cpu().numpy().astype(np.float16)
            mask_f = att_d.unsqueeze(-1).float()
            vec_mean = (hidden.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            emb_mean[idx] = F.normalize(vec_mean, dim=-1).cpu().numpy().astype(np.float16)
            del hidden, vec_eos, vec_mean, inp, att, att_d, mask_f
            done = end
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            budget = max(len(ids[order[done]]), budget // 2)
    return emb_eos, emb_mean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--adapter_cfg", default="")
    ap.add_argument("--query_csv", required=True)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--tok_budget", type=int, default=8192)
    a = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(a.query_csv, dtype={"id": str}, keep_default_na=False)
    ids = df["id"].astype(str).to_numpy()
    texts = df["text"].fillna("").astype(str).tolist()
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    auto = tok("hello")["input_ids"]
    plain = tok("hello", add_special_tokens=False)["input_ids"]
    eos = auto[-1] if (len(auto) > len(plain) and auto[-1] != plain[-1]) else (tok.eos_token_id if tok.eos_token_id is not None else 151643)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    gpus = torch.cuda.device_count()
    max_mem = {i: f"{int(torch.cuda.get_device_properties(i).total_memory * 0.88 / 2**30)}GiB" for i in range(gpus)}
    try:
        model = AutoModel.from_pretrained(a.base, local_files_only=True, dtype=torch.float16, device_map="auto", max_memory=max_mem).eval()
    except TypeError:
        model = AutoModel.from_pretrained(a.base, local_files_only=True, torch_dtype=torch.float16, device_map="auto", max_memory=max_mem).eval()
    base_eos, _ = encode_texts(model, tok, texts, eos, pad, a.max_len, a.tok_budget)
    out = {"ids": ids.astype("U"), "base_eos_fp16": base_eos}
    if a.adapter and a.adapter_cfg and Path(a.adapter).is_file():
        acfg = json.loads(Path(a.adapter_cfg).read_text())
        scale = float(acfg["lora_alpha"]) / float(acfg["r"])
        n_m = merge_lora_exact(model, a.adapter, scale)
        assert n_m == 252, f"Expected 252 LoRA pairs, got {n_m}"
        _, soup_mean = encode_texts(model, tok, texts, eos, pad, a.max_len, a.tok_budget)
        out["soup50_mean_fp16"] = soup_mean
    tmp = str(a.out_npz) + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, a.out_npz)
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"[soup50_worker] done n={len(texts)} in {time.time()-t0:.1f}s -> {a.out_npz}", flush=True)

if __name__ == "__main__":
    main()
'''


def extract_base_and_soup50_embeddings(
    query_csv: str | Path,
    work_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    adapter_file: str | Path | None = None,
    max_len: int = 512,
    tok_budget: int = 8192,
) -> dict[str, np.ndarray]:
    """Run isolated subprocess returning base `causal_eos` and `prompt_emb_q8_soup50` `causal_mean`."""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    bdir = Path(base_dir) if base_dir is not None else find_model_dir(("embedding", "8b"))
    if bdir is None:
        raise FileNotFoundError("Qwen3-Embedding-8B base model not found")
    if adapter_file is not None:
        afile = Path(adapter_file)
    elif os.environ.get("NTLLM_OWN_EMB_ONLY", "0") == "1":
        afile = find_input_file("adapter_model.safetensors", must_have=("ntl-own-prompt-emb-q8",))
    else:
        afile = (
            find_input_file("adapter_model.safetensors", must_have=("ntl-own-prompt-emb-q8",))
            if os.environ.get("NTLLM_PREFER_OWN_EMB", "0") == "1"
            else None
        ) or find_input_file("adapter_model.safetensors", must_have=("prompt_emb_q8_soup50",))
    acfg = (afile.parent / "adapter_config.json") if afile is not None else None

    wpy = wd / "soup50_emb_worker.py"
    wpy.write_text(_SOUP50_WORKER_SRC, encoding="utf-8")
    out_npz = wd / "q8_base_soup50_embs.npz"
    cmd = [
        sys.executable, "-u", str(wpy),
        "--base", str(bdir),
        "--query_csv", str(query_csv),
        "--out_npz", str(out_npz),
        "--max_len", str(max_len),
        "--tok_budget", str(tok_budget),
    ]
    if afile is not None and acfg is not None and acfg.is_file():
        cmd += ["--adapter", str(afile), "--adapter_cfg", str(acfg)]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    subprocess.run(cmd, env=env, check=True)
    with np.load(out_npz, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


import base64 as _b64

_BICL_READER_B64 = "IiIiQmktQ2x1c3RlciByZWFkZXJzOiBpbmZlcmVuY2UgZm9yIHRoZSBwdWJsaWMgY2hlY2twb2ludHMgb2Ygc3R1cGlkeGllL250bC12MjQtYXNzZXRzIGFuZCBudGwtdjIwLW1vZGVscyAoQ0MwKS4KClRoZSBjaGVja3BvaW50cyAodGVhbSAiWWFuZyBLdWFuZyBPdSIsIHB1YmxpYyBMQiAwLjc3MSwgcGlwZWxpbmUgc3BlYyBpbiBzdHVwaWR4aWUvbnRsLWUxMWItYXVkaXQtb29mcykgc2hpcCB3ZWlnaHRzIGFuZCBhCm1ldGEuanNvbiBidXQgbm8gaW5mZXJlbmNlIGNvZGUuIFRoaXMgbW9kdWxlIHJlYnVpbGRzIHRoZSBmb3J3YXJkIGZyb20gbWV0YS5qc29uIGFuZCB0aGUgcHVibGljIEwyNCByZWFkZXIgZGVzaWduOgoKICAqIHRoZSBwYXNzYWdlcyBvZiBvbmUgaW5mZXJyZWQgcHJvbXB0IGFyZSByZWFkIHRvZ2V0aGVyLCBpbiBvbmUgc2VxdWVuY2UKICAgICAgICBoZWFkZXIgIFtSZXNwb25zZSAxXSBwYXNzYWdlIDEgWy9SZXNwb25zZV08ZW9zPiAgW1Jlc3BvbnNlIDJdIHBhc3NhZ2UgMiBbL1Jlc3BvbnNlXTxlb3M+IC4uLgogICAgd2l0aCB0aGUgdG9rZW4gaWRzIHN0b3JlZCBpbiBtZXRhLmpzb24gKGhlYWRlcl9pZHMsIG9wZW5faWRzX2xpc3QsIGNsb3NlX2lkcyk7CiAgKiBhdHRlbnRpb24gaXMgYmlkaXJlY3Rpb25hbCBpbnNpZGUgYSBjbHVzdGVyIChubyBjYXVzYWwgbWFzayksIHBvc2l0aW9ucyBydW4gZnJvbSAwIGluc2lkZSBlYWNoIGNsdXN0ZXI7CiAgKiBwZXIgcGFzc2FnZSBhbmQgcGVyIHJlYWQgbGF5ZXI6IHRoZSBzdGF0ZSBhdCBpdHMgPGVvcz4gYW5kIHRoZSBtZWFuIHN0YXRlIG92ZXIgaXRzIG93biB0b2tlbnMsIG9uZSBMYXllck5vcm0gZWFjaCwKICAgIGNvbmNhdGVuYXRlZCBhcyBbZW9zIGJsb2Nrcy4uLiwgbWVhbiBibG9ja3MuLi5dIGFuZCBzY2FsZWQgYnkgYmxvY2tfc2NhbGU7CiAgKiB0d28gbGluZWFyIGhlYWRzOiBgcGxhaW5gIG9uIHRoYXQgdmVjdG9yLCBgY2VudGVyZWRgIG9uIHRoZSB2ZWN0b3IgbWludXMgaXRzIGNsdXN0ZXIgbWVhbiAoY2x1c3RlcnMgb2YgMispLgoKU2V2ZXJhbCBjbHVzdGVycyBhcmUgcGFja2VkIGludG8gb25lIGZvcndhcmQgKGJsb2NrLWRpYWdvbmFsIGF0dGVudGlvbiBtYXNrKSwgd2hpY2ggZXF1YWxzIHJlYWRpbmcgdGhlbSBvbmUgYnkgb25lLgpUaGUgY2F1c2FsIG1hc2sgaXMgcmVwbGFjZWQgYnkgb3ZlcnJpZGluZyB0b3JjaCdzIHNjYWxlZF9kb3RfcHJvZHVjdF9hdHRlbnRpb24gd2hpbGUgYSBwYWNrIGlzIHJlYWQuCgpUaGUgYmFzZSBtb2RlbCBpcyBzcGxpdCBvdmVyIHR3byBHUFVzIChmaXJzdCBoYWxmIG9mIHRoZSBsYXllcnMgb24gb25lLCBzZWNvbmQgaGFsZiBvbiB0aGUgb3RoZXIpLiBUd28gdGhyZWFkcyByZWFkCnBhY2tzIGF0IG9uY2UsIGVhY2ggR1BVIGhvbGRpbmcgb25lIHBhY2sgYXQgYSB0aW1lLCBzbyBib3RoIEdQVXMgc3RheSBidXN5OyB0aGUgbWFzayBhbmQgdGhlIHBvb2xlZCBzdGF0ZXMgYXJlIGtlcHQgcGVyCnRocmVhZC4KIiIiCmltcG9ydCBnYwppbXBvcnQganNvbgppbXBvcnQgb3MKaW1wb3J0IHNodXRpbAppbXBvcnQgdGhyZWFkaW5nCmltcG9ydCB0aW1lCgppbXBvcnQgbnVtcHkgYXMgbnAKaW1wb3J0IHRvcmNoCmltcG9ydCB0b3JjaC5ubi5mdW5jdGlvbmFsIGFzIEYKZnJvbSBzYWZldGVuc29ycy50b3JjaCBpbXBvcnQgbG9hZF9maWxlCgpfT1JJR19TRFBBID0gRi5zY2FsZWRfZG90X3Byb2R1Y3RfYXR0ZW50aW9uCl9UTFMgPSB0aHJlYWRpbmcubG9jYWwoKSAgICAgICAgIyBwZXIgdGhyZWFkOiBtYXNrICh0aGUgcGFjaydzIGF0dGVudGlvbiBtYXNrKSwgc3BhbnMsIGNhcCAocG9vbGVkIHN0YXRlcyksIGhlbGQgKGdhdGUpCgoKZGVmIF9zZHBhKHF1ZXJ5LCBrZXksIHZhbHVlLCBhdHRuX21hc2s9Tm9uZSwgZHJvcG91dF9wPTAuMCwgaXNfY2F1c2FsPUZhbHNlLCAqKmt3KToKICAgIG1hc2sgPSBnZXRhdHRyKF9UTFMsICJtYXNrIiwgTm9uZSkKICAgIGlmIG1hc2sgaXMgbm90IE5vbmU6CiAgICAgICAgX1RMUy5jYWxscyA9IGdldGF0dHIoX1RMUywgImNhbGxzIiwgMCkgKyAxCiAgICAgICAgcmV0dXJuIF9PUklHX1NEUEEocXVlcnksIGtleSwgdmFsdWUsIGF0dG5fbWFzaz1tYXNrLnRvKHF1ZXJ5LmRldmljZSksIGRyb3BvdXRfcD0wLjAsIGlzX2NhdXNhbD1GYWxzZSwgKiprdykKICAgIHJldHVybiBfT1JJR19TRFBBKHF1ZXJ5LCBrZXksIHZhbHVlLCBhdHRuX21hc2s9YXR0bl9tYXNrLCBkcm9wb3V0X3A9ZHJvcG91dF9wLCBpc19jYXVzYWw9aXNfY2F1c2FsLCAqKmt3KQoKCmRlZiBpbnN0YWxsKCk6CiAgICBGLnNjYWxlZF9kb3RfcHJvZHVjdF9hdHRlbnRpb24gPSBfc2RwYQogICAgdG9yY2gubm4uZnVuY3Rpb25hbC5zY2FsZWRfZG90X3Byb2R1Y3RfYXR0ZW50aW9uID0gX3NkcGEKCgpkZWYgdW5pbnN0YWxsKCk6CiAgICBGLnNjYWxlZF9kb3RfcHJvZHVjdF9hdHRlbnRpb24gPSBfT1JJR19TRFBBCiAgICB0b3JjaC5ubi5mdW5jdGlvbmFsLnNjYWxlZF9kb3RfcHJvZHVjdF9hdHRlbnRpb24gPSBfT1JJR19TRFBBCgoKZGVmIGxzbSh6KToKICAgIHogPSB6IC0gei5tYXgoMSwga2VlcGRpbXM9VHJ1ZSkKICAgIHJldHVybiB6IC0gbnAubG9nKG5wLmV4cCh6KS5zdW0oMSwga2VlcGRpbXM9VHJ1ZSkpCgoKZGVmIG1ha2VfY2x1c3RlcnMoZ3JvdXBzLCBuX3RvaywgbWF4X2s9NCwgbWF4X3Rva2Vucz0xOTAwLCBvdmVyaGVhZD0xMik6CiAgICAiIiJTcGxpdCBldmVyeSBwcm9tcHQgZ3JvdXAgaW50byBjbHVzdGVycyBvZiBhdCBtb3N0IG1heF9rIHBhc3NhZ2VzIGFuZCBtYXhfdG9rZW5zIHRva2VucywgaW4gcm93IG9yZGVyLiIiIgogICAgb3V0ID0gW10KICAgIG9yZGVyID0gbnAuYXJnc29ydChncm91cHMsIGtpbmQ9InN0YWJsZSIpCiAgICBnX3NvcnRlZCA9IG5wLmFzYXJyYXkoZ3JvdXBzKVtvcmRlcl0KICAgIHN0YXJ0ID0gMAogICAgZm9yIGVuZCBpbiBsaXN0KG5wLmZsYXRub256ZXJvKG5wLmRpZmYoZ19zb3J0ZWQpKSArIDEpICsgW2xlbihvcmRlcildOgogICAgICAgIGlkeCA9IG9yZGVyW3N0YXJ0OmVuZF0udG9saXN0KCkKICAgICAgICBzdGFydCA9IGVuZAogICAgICAgIG5fcGFydHMgPSBtYXgoMSwgLSgtbGVuKGlkeCkgLy8gbWF4X2spKQogICAgICAgIHBhcnRzID0gW2lkeFtpOjpuX3BhcnRzXSBmb3IgaSBpbiByYW5nZShuX3BhcnRzKV0gaWYgbl9wYXJ0cyA+IDEgZWxzZSBbaWR4XQogICAgICAgIGZvciBwYXJ0IGluIHBhcnRzOgogICAgICAgICAgICBjdXIsIGN1cl90b2sgPSBbXSwgMAogICAgICAgICAgICBmb3IgaSBpbiBzb3J0ZWQocGFydCk6CiAgICAgICAgICAgICAgICB0ID0gbl90b2tbaV0gKyBvdmVyaGVhZAogICAgICAgICAgICAgICAgaWYgY3VyIGFuZCBjdXJfdG9rICsgdCA+IG1heF90b2tlbnM6CiAgICAgICAgICAgICAgICAgICAgb3V0LmFwcGVuZChjdXIpCiAgICAgICAgICAgICAgICAgICAgY3VyLCBjdXJfdG9rID0gW10sIDAKICAgICAgICAgICAgICAgIGN1ci5hcHBlbmQoaSkKICAgICAgICAgICAgICAgIGN1cl90b2sgKz0gdAogICAgICAgICAgICBpZiBjdXI6CiAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGN1cikKICAgIHJldHVybiBvdXQKCgpkZWYgYnVpbGRfY2x1c3RlcihjZmcsIHRva19pZHMpOgogICAgIiIiVG9rZW4gaWRzIG9mIG9uZSBjbHVzdGVyIGFuZCwgcGVyIHBhc3NhZ2UsIChmaXJzdCBwYXNzYWdlIHRva2VuLCBlbmQsIGVvcyBpbmRleCkuIiIiCiAgICBpZHMgPSBsaXN0KGNmZ1siaGVhZGVyX2lkcyJdKQogICAgc3BhbnMgPSBbXQogICAgZm9yIGosIHAgaW4gZW51bWVyYXRlKHRva19pZHMpOgogICAgICAgIGlkcyArPSBjZmdbIm9wZW5faWRzX2xpc3QiXVtqXQogICAgICAgIHMgPSBsZW4oaWRzKQogICAgICAgIGlkcyArPSBwCiAgICAgICAgZSA9IGxlbihpZHMpCiAgICAgICAgaWRzICs9IGNmZ1siY2xvc2VfaWRzIl0KICAgICAgICBzcGFucy5hcHBlbmQoKHMsIGUsIGxlbihpZHMpIC0gMSkpCiAgICByZXR1cm4gaWRzLCBzcGFucwoKCmRlZiBtYWtlX3BhY2tzKGxlbmd0aHMsIG1heF90b2tlbnMpOgogICAgIiIiR3JlZWR5IHBhY2tzIG9mIGNsdXN0ZXIgaW5kaWNlcywgbG9uZ2VzdCBmaXJzdCwgZWFjaCBhdCBtb3N0IG1heF90b2tlbnMgdG9rZW5zLiIiIgogICAgb3JkZXIgPSBucC5hcmdzb3J0KC1ucC5hc2FycmF5KGxlbmd0aHMpLCBraW5kPSJzdGFibGUiKQogICAgcGFja3MsIGN1ciwgY3VyX3RvayA9IFtdLCBbXSwgMAogICAgZm9yIGMgaW4gb3JkZXI6CiAgICAgICAgaWYgY3VyIGFuZCBjdXJfdG9rICsgbGVuZ3Roc1tjXSA+IG1heF90b2tlbnM6CiAgICAgICAgICAgIHBhY2tzLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciwgY3VyX3RvayA9IFtdLCAwCiAgICAgICAgY3VyLmFwcGVuZChpbnQoYykpCiAgICAgICAgY3VyX3RvayArPSBsZW5ndGhzW2NdCiAgICBpZiBjdXI6CiAgICAgICAgcGFja3MuYXBwZW5kKGN1cikKICAgIHJldHVybiBwYWNrcwoKCmRlZiBfbGF5ZXJzX29mKG1vZGVsKToKICAgIHJldHVybiBtb2RlbC5sYXllcnMgaWYgaGFzYXR0cihtb2RlbCwgImxheWVycyIpIGVsc2UgbW9kZWwubW9kZWwubGF5ZXJzCgoKZGVmIGZhc3RfY29weShzcmMsIGRzdCwgbG9nPXByaW50LCB0aHJlYWRzPTgsIGNodW5rPTI1NiA8PCAyMCk6CiAgICAiIiJDb3B5IHRoZSBmaWxlcyBvZiBvbmUgZGlyZWN0b3J5IHdpdGggc2V2ZXJhbCByZWFkZXJzIGF0IG9uY2U6IGEgc2luZ2xlIHJlYWRlciBnZXRzIGFzIGxpdHRsZSBhcyAyNSBNQi9zIGZyb20gYQogICAgS2FnZ2xlIGlucHV0IG1vdW50LCBhbmQgZnJvbV9wcmV0cmFpbmVkIHJlYWRzIHRocm91Z2ggb25lLiIiIgogICAgZnJvbSBjb25jdXJyZW50LmZ1dHVyZXMgaW1wb3J0IFRocmVhZFBvb2xFeGVjdXRvcgoKICAgIG9zLm1ha2VkaXJzKGRzdCwgZXhpc3Rfb2s9VHJ1ZSkKICAgIGpvYnMsIHRvdGFsID0gW10sIDAKICAgIGZvciBmIGluIHNvcnRlZChvcy5saXN0ZGlyKHNyYykpOgogICAgICAgIGEsIGIgPSBvcy5wYXRoLmpvaW4oc3JjLCBmKSwgb3MucGF0aC5qb2luKGRzdCwgZikKICAgICAgICBpZiBub3Qgb3MucGF0aC5pc2ZpbGUoYSk6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgbiA9IG9zLnBhdGguZ2V0c2l6ZShhKQogICAgICAgIHdpdGggb3BlbihiLCAid2IiKSBhcyBmaDoKICAgICAgICAgICAgZmgudHJ1bmNhdGUobikKICAgICAgICBqb2JzICs9IFsoYSwgYiwgb2ZmLCBtaW4oY2h1bmssIG4gLSBvZmYpKSBmb3Igb2ZmIGluIHJhbmdlKDAsIG4sIGNodW5rKV0KICAgICAgICB0b3RhbCArPSBuCiAgICB0LCBkb25lLCBsb2NrID0gdGltZS50aW1lKCksIFswLCAwXSwgdGhyZWFkaW5nLkxvY2soKQoKICAgIGRlZiB3b3JrKGpvYik6CiAgICAgICAgYSwgYiwgb2ZmLCBuID0gam9iCiAgICAgICAgZmksIGZvID0gb3Mub3BlbihhLCBvcy5PX1JET05MWSksIG9zLm9wZW4oYiwgb3MuT19XUk9OTFkpCiAgICAgICAgdHJ5OgogICAgICAgICAgICBwb3MgPSBvZmYKICAgICAgICAgICAgd2hpbGUgcG9zIDwgb2ZmICsgbjoKICAgICAgICAgICAgICAgIGJ1ZiA9IG9zLnByZWFkKGZpLCBtaW4oMTYgPDwgMjAsIG9mZiArIG4gLSBwb3MpLCBwb3MpCiAgICAgICAgICAgICAgICBpZiBub3QgYnVmOgogICAgICAgICAgICAgICAgICAgIHJhaXNlIE9TRXJyb3IoZiJzaG9ydCByZWFkIG9mIHthfSBhdCB7cG9zfSIpCiAgICAgICAgICAgICAgICB2aWV3ID0gbWVtb3J5dmlldyhidWYpCiAgICAgICAgICAgICAgICB3aGlsZSBsZW4odmlldyk6CiAgICAgICAgICAgICAgICAgICAgbl93cml0dGVuID0gb3MucHdyaXRlKGZvLCB2aWV3LCBwb3MpCiAgICAgICAgICAgICAgICAgICAgaWYgbl93cml0dGVuIDw9IDA6CiAgICAgICAgICAgICAgICAgICAgICAgIHJhaXNlIE9TRXJyb3IoIlNob3J0IHdyaXRlIHdoaWxlIHN0YWdpbmcgIiArIGIpCiAgICAgICAgICAgICAgICAgICAgcG9zICs9IG5fd3JpdHRlbgogICAgICAgICAgICAgICAgICAgIHZpZXcgPSB2aWV3W25fd3JpdHRlbjpdCiAgICAgICAgZmluYWxseToKICAgICAgICAgICAgb3MuY2xvc2UoZmkpCiAgICAgICAgICAgIG9zLmNsb3NlKGZvKQogICAgICAgIHdpdGggbG9jazoKICAgICAgICAgICAgZG9uZVswXSArPSBuCiAgICAgICAgICAgIGlmIGRvbmVbMF0gLSBkb25lWzFdID49IDggPDwgMzA6CiAgICAgICAgICAgICAgICBkb25lWzFdID0gZG9uZVswXQogICAgICAgICAgICAgICAgbG9nKGYiICBjb3B5OiB7ZG9uZVswXSAvIDIqKjMwOi4wZn0gb2Yge3RvdGFsIC8gMioqMzA6LjBmfSBHaUIsIHtkb25lWzBdIC8gMioqMjAgLyBtYXgodGltZS50aW1lKCkgLSB0LCAxZS02KTouMGZ9IE1CL3MiKQoKICAgIHdpdGggVGhyZWFkUG9vbEV4ZWN1dG9yKHRocmVhZHMpIGFzIHBvb2w6CiAgICAgICAgbGlzdChwb29sLm1hcCh3b3JrLCBqb2JzKSkKICAgIGZvciBmIGluIG9zLmxpc3RkaXIoZHN0KToKICAgICAgICBhc3NlcnQgb3MucGF0aC5nZXRzaXplKG9zLnBhdGguam9pbihkc3QsIGYpKSA9PSBvcy5wYXRoLmdldHNpemUob3MucGF0aC5qb2luKHNyYywgZikpLCBmCiAgICBsb2coZiIgIGNvcGllZCB7dG90YWwgLyAyKiozMDouMWZ9IEdpQiBpbiB7dGltZS50aW1lKCkgLSB0Oi4wZn0gcyAiCiAgICAgICAgZiIoe3RvdGFsIC8gMioqMjAgLyBtYXgodGltZS50aW1lKCkgLSB0LCAxZS02KTouMGZ9IE1CL3MsIHt0aHJlYWRzfSByZWFkZXJzKSIpCiAgICByZXR1cm4gZHN0CgoKZGVmIGVuc3VyZV9iaXRzYW5kYnl0ZXMobG9nPXByaW50LCB0YXJnZXQ9Ii9rYWdnbGUvdGVtcC9iaWNsLWJuYiIpOgogICAgIiIiYml0c2FuZGJ5dGVzIGZvciB0aGUgNC1iaXQgcmVhZGVycy4gVGhlIEthZ2dsZSBpbWFnZSBoYXMgbm9uZTogdGhlIHdoZWVsIGNvbWVzIHdpdGggdGhlIHB1YmxpYyAyN0IgcmVhZGVyIGFzc2V0cy4KICAgIEV2ZXJ5IHJlYWRlciBpcyBhIG5ldyBwcm9jZXNzLCBzbyBhbiBlYXJsaWVyIGluc3RhbGxhdGlvbiBpcyB1c2VkIGFnYWluOyBhbiB1bmZpbmlzaGVkIG9uZSBpcyByZXBsYWNlZC4iIiIKICAgIGltcG9ydCBnbG9iCiAgICBpbXBvcnQgaW1wb3J0bGliCiAgICBpbXBvcnQgc3VicHJvY2VzcwogICAgaW1wb3J0IHN5cwogICAgZnJvbSBpbXBvcnRsaWIubWV0YWRhdGEgaW1wb3J0IHZlcnNpb24KCiAgICBkZWYgcmVhZHkoKToKICAgICAgICBpbXBvcnRsaWIuaW52YWxpZGF0ZV9jYWNoZXMoKQogICAgICAgIHRyeToKICAgICAgICAgICAgaW1wb3J0IGJpdHNhbmRieXRlcyAgIyBub3FhOiBGNDAxCiAgICAgICAgICAgIHJldHVybiB2ZXJzaW9uKCJiaXRzYW5kYnl0ZXMiKQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICBmb3IgbmFtZSBpbiBbbSBmb3IgbSBpbiBzeXMubW9kdWxlcyBpZiBtLnNwbGl0KCIuIilbMF0gPT0gImJpdHNhbmRieXRlcyJdOgogICAgICAgICAgICAgICAgZGVsIHN5cy5tb2R1bGVzW25hbWVdCiAgICAgICAgICAgIHJldHVybiBOb25lCgogICAgZm91bmQgPSByZWFkeSgpCiAgICBpZiBub3QgZm91bmQ6CiAgICAgICAgZm9yIGNhbmRfZCBpbiAoIi9rYWdnbGUvdGVtcC9weV9ibmIiLCB0YXJnZXQpOgogICAgICAgICAgICBpZiBvcy5wYXRoLmlzZGlyKGNhbmRfZCkgYW5kIGNhbmRfZCBub3QgaW4gc3lzLnBhdGg6CiAgICAgICAgICAgICAgICBzeXMucGF0aC5pbnNlcnQoMCwgY2FuZF9kKQogICAgICAgICAgICBmb3VuZCA9IHJlYWR5KCkKICAgICAgICAgICAgaWYgZm91bmQ6CiAgICAgICAgICAgICAgICBicmVhawogICAgaWYgbm90IGZvdW5kOgogICAgICAgIHNodXRpbC5ybXRyZWUodGFyZ2V0LCBpZ25vcmVfZXJyb3JzPVRydWUpCiAgICAgICAgdGFpbCA9ICJudGwtb2xtbzItbmF0aXZlMjQtZmluYWwtaW5mZXJlbmNlLWFzc2V0cy9uYW1lLXRoYXQtbGxtLWFydGlmYWN0cy9xd2VuMzgtb2ZmbGluZS1saW51eC9iaXRzYW5kYnl0ZXMtMC41MC4yLXB5My1ub25lLW1hbnlsaW51eF8yXzI0X3g4Nl82NC53aGwiCiAgICAgICAgd2hlZWxzID0gKAogICAgICAgICAgICBnbG9iLmdsb2IoZiIva2FnZ2xlL2lucHV0L2RhdGFzZXRzL2xpZ2h0bmluZ3YwOC97dGFpbH0iKQogICAgICAgICAgICBvciBnbG9iLmdsb2IoZiIva2FnZ2xlL2lucHV0L3t0YWlsfSIpCiAgICAgICAgICAgIG9yIGdsb2IuZ2xvYigiL2thZ2dsZS9pbnB1dC8qKi9iaXRzYW5kYnl0ZXMqLndobCIsIHJlY3Vyc2l2ZT1UcnVlKQogICAgICAgICkKICAgICAgICBhc3NlcnQgd2hlZWxzLCAibm8gYml0c2FuZGJ5dGVzIHdoZWVsIGFtb25nIHRoZSBpbnB1dHMiCiAgICAgICAgc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicGlwIiwgImluc3RhbGwiLCAiLS1uby1pbmRleCIsICItLW5vLWRlcHMiLCAiLS1kaXNhYmxlLXBpcC12ZXJzaW9uLWNoZWNrIiwKICAgICAgICAgICAgICAgICAgICAgICAgIi0tcXVpZXQiLCAiLS10YXJnZXQiLCB0YXJnZXQsIHNvcnRlZCh3aGVlbHMpWy0xXV0sIGNoZWNrPVRydWUpCiAgICAgICAgZm91bmQgPSByZWFkeSgpCiAgICBmcm9tIHRyYW5zZm9ybWVycy51dGlscyBpbXBvcnQgaXNfYml0c2FuZGJ5dGVzX2F2YWlsYWJsZQoKICAgIGdldGF0dHIoaXNfYml0c2FuZGJ5dGVzX2F2YWlsYWJsZSwgImNhY2hlX2NsZWFyIiwgbGFtYmRhOiBOb25lKSgpICAgICAgIyB0cmFuc2Zvcm1lcnMgcmVtZW1iZXJzIGFuIGVhcmxpZXIgIm5vIgogICAgYXNzZXJ0IGZvdW5kIGFuZCBpc19iaXRzYW5kYnl0ZXNfYXZhaWxhYmxlKCksIGYiYml0c2FuZGJ5dGVzIHtmb3VuZH0gY2Fubm90IGJlIHVzZWQiCiAgICBsb2coIiAgYmljbDogYml0c2FuZGJ5dGVzIiwgZm91bmQpCgoKZGVmIGxvYWRfbW9kZWxfNGJpdChwYXRoLCBsb2c9cHJpbnQsIG4wPU5vbmUpOgogICAgIiIiTkY0IHRleHQgbW9kZWwgb3ZlciB0aGUgR1BVcyAoaGFsZiBvZiB0aGUgbGF5ZXJzIG9uIGVhY2gpLiBHZW1tYSBzaGlwcyB0ZXh0IGFuZCB2aXNpb246IG9ubHkgdGhlIHRleHQgcGFydCBpcyB1c2VkLiIiIgogICAgZnJvbSB0cmFuc2Zvcm1lcnMgaW1wb3J0IEF1dG9Db25maWcsIEF1dG9Nb2RlbCwgQml0c0FuZEJ5dGVzQ29uZmlnCgogICAgZW5zdXJlX2JpdHNhbmRieXRlcyhsb2cpCiAgICBjZmcgPSBBdXRvQ29uZmlnLmZyb21fcHJldHJhaW5lZChwYXRoKQogICAgdGMgPSBjZmcuZ2V0X3RleHRfY29uZmlnKCkKICAgIG5sID0gdGMubnVtX2hpZGRlbl9sYXllcnMKICAgIG5lc3RlZCA9IHRjIGlzIG5vdCBjZmcKICAgIHEgPSBCaXRzQW5kQnl0ZXNDb25maWcobG9hZF9pbl80Yml0PVRydWUsIGJuYl80Yml0X3F1YW50X3R5cGU9Im5mNCIsIGJuYl80Yml0X2NvbXB1dGVfZHR5cGU9dG9yY2guZmxvYXQxNiwKICAgICAgICAgICAgICAgICAgICAgICAgICAgYm5iXzRiaXRfdXNlX2RvdWJsZV9xdWFudD1GYWxzZSkKICAgIG5fZ3B1ID0gdG9yY2guY3VkYS5kZXZpY2VfY291bnQoKQogICAgbGFzdCA9IDEgaWYgbl9ncHUgPj0gMiBlbHNlICgwIGlmIG5fZ3B1IGVsc2UgImNwdSIpCiAgICBmaXJzdCA9IDAgaWYgbl9ncHUgZWxzZSAiY3B1IgogICAgd2l0aCB0b3JjaC5kZXZpY2UoIm1ldGEiKToKICAgICAgICBza2VsZXRvbiA9IEF1dG9Nb2RlbC5mcm9tX2NvbmZpZyhjZmcpCiAgICB0ZXh0ID0gc2tlbGV0b24ubGFuZ3VhZ2VfbW9kZWwgaWYgbmVzdGVkIGVsc2Ugc2tlbGV0b24KICAgIHByZSA9ICJsYW5ndWFnZV9tb2RlbC4iIGlmIG5lc3RlZCBlbHNlICIiCiAgICBkbWFwID0ge25hbWU6IGxhc3QgZm9yIG5hbWUsIF8gaW4gc2tlbGV0b24ubmFtZWRfY2hpbGRyZW4oKSBpZiBuYW1lICE9ICJsYW5ndWFnZV9tb2RlbCJ9IGlmIG5lc3RlZCBlbHNlIHt9CiAgICBmb3IgbmFtZSwgXyBpbiB0ZXh0Lm5hbWVkX2NoaWxkcmVuKCk6CiAgICAgICAgaWYgbmFtZSAhPSAibGF5ZXJzIjoKICAgICAgICAgICAgZG1hcFtwcmUgKyBuYW1lXSA9IGxhc3QgaWYgbmFtZSA9PSAibm9ybSIgZWxzZSBmaXJzdAogICAgZG1hcC51cGRhdGUoe2Yie3ByZX1sYXllcnMue2l9IjogKGZpcnN0IGlmIGkgPCAobjAgb3IgbmwgLy8gMikgZWxzZSBsYXN0KSBmb3IgaSBpbiByYW5nZShubCl9KQogICAgZGVsIHNrZWxldG9uLCB0ZXh0CiAgICBzYXZlZCA9IGdldGF0dHIoY2ZnLCAicXVhbnRpemF0aW9uX2NvbmZpZyIsIE5vbmUpICAjIGEgY29weSBzYXZlZCBpbiBORjQgbmVlZHMgbm8gc2Vjb25kIGNvbmZpZwogICAgaWYgc2F2ZWQ6ICAjIHRoZSBjb3B5IG1heSBhc2sgZm9yIGJmbG9hdDE2LCB3aGljaCBhIFQ0IGNhbm5vdCBkbyBpbiBoYXJkd2FyZQogICAgICAgIGNmZy5xdWFudGl6YXRpb25fY29uZmlnID0gZGljdChzYXZlZCBpZiBpc2luc3RhbmNlKHNhdmVkLCBkaWN0KSBlbHNlIHNhdmVkLnRvX2RpY3QoKSwgYm5iXzRiaXRfY29tcHV0ZV9kdHlwZT0iZmxvYXQxNiIpCiAgICBtb2RlbCwgaW5mbyA9IEF1dG9Nb2RlbC5mcm9tX3ByZXRyYWluZWQocGF0aCwgY29uZmlnPWNmZywgZGV2aWNlX21hcD1kbWFwLCBkdHlwZT10b3JjaC5mbG9hdDE2LCBhdHRuX2ltcGxlbWVudGF0aW9uPSJzZHBhIiwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBsb3dfY3B1X21lbV91c2FnZT1UcnVlLCBvdXRwdXRfbG9hZGluZ19pbmZvPVRydWUsICoqKHt9IGlmIHNhdmVkIGVsc2UgZGljdChxdWFudGl6YXRpb25fY29uZmlnPXEpKSkKICAgIG1pc3NpbmcgPSBbayBmb3IgayBpbiBpbmZvWyJtaXNzaW5nX2tleXMiXSBpZiBub3QgbmVzdGVkIG9yICJsYW5ndWFnZV9tb2RlbCIgaW4ga10KICAgIGFzc2VydCBub3QgbWlzc2luZywgZiJ7bGVuKG1pc3NpbmcpfSB3ZWlnaHRzIGFyZSBtaXNzaW5nIGZyb20ge3BhdGh9OiB7bWlzc2luZ1s6M119IgogICAgaWYgbmVzdGVkOgogICAgICAgIGZvciBuYW1lLCBfIGluIGxpc3QobW9kZWwubmFtZWRfY2hpbGRyZW4oKSk6CiAgICAgICAgICAgIGlmIG5hbWUgIT0gImxhbmd1YWdlX21vZGVsIjoKICAgICAgICAgICAgICAgIHNldGF0dHIobW9kZWwsIG5hbWUsIE5vbmUpCiAgICAgICAgbW9kZWwgPSBtb2RlbC5sYW5ndWFnZV9tb2RlbAogICAgICAgIGdjLmNvbGxlY3QoKQogICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQogICAgaWYgImdlbW1hIiBpbiB0eXBlKG1vZGVsKS5fX25hbWVfXy5sb3dlcigpOgogICAgICAgIGZvciBwIGluIG1vZGVsLnBhcmFtZXRlcnMoKToKICAgICAgICAgICAgaWYgcC5uZGltID09IDEgYW5kIHAuZHR5cGUgaW4gKHRvcmNoLmZsb2F0MTYsIHRvcmNoLmJmbG9hdDE2KToKICAgICAgICAgICAgICAgIHAuZGF0YSA9IHAuZGF0YS50byh0b3JjaC5mbG9hdDMyKQogICAgbW9kZWwuZXZhbCgpCiAgICBsb2coIiAgYmljbCBiYXNlIChORjQpIiwgdHlwZShtb2RlbCkuX19uYW1lX18sICJsYXllcnMiLCBubCwgImdwdSBHaUIiLAogICAgICAgIFtyb3VuZCh0b3JjaC5jdWRhLm1lbW9yeV9hbGxvY2F0ZWQoaSkgLyAyKiozMCwgMikgZm9yIGkgaW4gcmFuZ2Uobl9ncHUpXSkKICAgIHJldHVybiBtb2RlbAoKCmRlZiBhdHRhY2hfbG9yYShtb2RlbCwgYWRhcHRlcl9maWxlLCBzY2FsZSk6CiAgICAiIiJSdW4tdGltZSBMb1JBIG9uIHF1YW50aXNlZCBsaW5lYXJzOiBvdXQgKyBzY2FsZSAqIEIoQSB4KS4iIiIKICAgIHNkID0gbG9hZF9maWxlKGFkYXB0ZXJfZmlsZSkKICAgIG1vZHMgPSBkaWN0KG1vZGVsLm5hbWVkX21vZHVsZXMoKSkKICAgIG4sIGhhbGYgPSAwLCB0b3JjaC5mbG9hdDMyIGlmICJnZW1tYSIgaW4gdHlwZShtb2RlbCkuX19uYW1lX18ubG93ZXIoKSBlbHNlIHRvcmNoLmZsb2F0MTYKICAgIGZvciBrIGluIHNvcnRlZChzZCk6CiAgICAgICAgaWYgIi5sb3JhX0EuIiBub3QgaW4gazoKICAgICAgICAgICAgY29udGludWUKICAgICAgICBuYW1lID0gay5zcGxpdCgiLmxvcmFfQS4iKVswXS5yZXBsYWNlKCJiYXNlX21vZGVsLm1vZGVsLiIsICIiLCAxKQogICAgICAgIGlmIG5hbWUgbm90IGluIG1vZHMgYW5kICgibW9kZWwuIiArIG5hbWUpIGluIG1vZHM6CiAgICAgICAgICAgIG5hbWUgPSAibW9kZWwuIiArIG5hbWUKICAgICAgICBtb2QgPSBtb2RzW25hbWVdCiAgICAgICAgZGV2ID0gbmV4dChtb2QucGFyYW1ldGVycygpKS5kZXZpY2UKICAgICAgICBBID0gc2Rba10udG8oZGV2LCBoYWxmKQogICAgICAgIEIgPSBzZFtrLnJlcGxhY2UoIi5sb3JhX0EuIiwgIi5sb3JhX0IuIildLnRvKGRldiwgaGFsZikKICAgICAgICBhc3NlcnQgQS5zaGFwZVsxXSA9PSBtb2QuaW5fZmVhdHVyZXMgYW5kIEIuc2hhcGVbMF0gPT0gbW9kLm91dF9mZWF0dXJlcywgbmFtZQoKICAgICAgICBkZWYgaG9vayhtLCBhcmdzLCBvdXQsIEE9QSwgQj1CKToKICAgICAgICAgICAgeCA9IGFyZ3NbMF0KICAgICAgICAgICAgcmV0dXJuIG91dCArIEYubGluZWFyKEYubGluZWFyKHgudG8oQS5kdHlwZSksIEEpLCBCKS50byhvdXQuZHR5cGUpICogc2NhbGUKCiAgICAgICAgbW9kLnJlZ2lzdGVyX2ZvcndhcmRfaG9vayhob29rKQogICAgICAgIG4gKz0gMQogICAgcmV0dXJuIG4KCgpkZWYgbG9hZF9tb2RlbChwYXRoLCBsb2c9cHJpbnQpOgogICAgIiIiZnAxNiBvdmVyIHR3byBHUFVzLCBoYWxmIG9mIHRoZSBsYXllcnMgb24gZWFjaCwgdGhlIGVtYmVkZGluZyB0YWJsZSBvbiB0aGUgQ1BVLiIiIgogICAgZnJvbSBhY2NlbGVyYXRlLmhvb2tzIGltcG9ydCBBbGlnbkRldmljZXNIb29rLCBhZGRfaG9va190b19tb2R1bGUsIHJlbW92ZV9ob29rX2Zyb21fbW9kdWxlCiAgICBmcm9tIHRyYW5zZm9ybWVycyBpbXBvcnQgQXV0b0NvbmZpZywgQXV0b01vZGVsCgogICAgbmwgPSBBdXRvQ29uZmlnLmZyb21fcHJldHJhaW5lZChwYXRoKS5udW1faGlkZGVuX2xheWVycwogICAgbl9ncHUgPSB0b3JjaC5jdWRhLmRldmljZV9jb3VudCgpCiAgICBpZiBuX2dwdSA+PSAyOgogICAgICAgICMgVGhlIGVtYmVkZGluZyB0YWJsZSBsb2FkcyBvbiBHUFUgMCBhbmQgdGhlbiBtb3ZlcyB0byB0aGUgQ1BVOiBhICJjcHUiIGVudHJ5IGluIHRoZSBkZXZpY2UgbWFwIHdvdWxkIGxlYXZlIGl0CiAgICAgICAgIyBhcyBtZXRhIHRlbnNvcnMgdW5kZXIgYWNjZWxlcmF0ZSdzIG9mZmxvYWQgaG9va3MuIElmIEdQVSAwIGNhbm5vdCBob2xkIHRoZSB0YWJsZSBuZXh0IHRvIGhhbGYgb2YgdGhlIGxheWVycwogICAgICAgICMgd2hpbGUgbG9hZGluZywgaXQgbG9hZHMgd2l0aCBvbmUgbGF5ZXIgZmV3ZXIgYW5kIHRoYXQgbGF5ZXIgbW92ZXMgb3ZlciBhZnRlcndhcmRzLgogICAgICAgIGRlZiBfbG9hZChuMCk6CiAgICAgICAgICAgIGRtYXAgPSB7ImVtYmVkX3Rva2VucyI6IDAsICJyb3RhcnlfZW1iIjogMCwgImVtYmVkX2Ryb3BvdXQiOiAwLCAibm9ybSI6IDF9CiAgICAgICAgICAgIGRtYXAudXBkYXRlKHtmImxheWVycy57aX0iOiAoMCBpZiBpIDwgbjAgZWxzZSAxKSBmb3IgaSBpbiByYW5nZShubCl9KQogICAgICAgICAgICByZXR1cm4gQXV0b01vZGVsLmZyb21fcHJldHJhaW5lZChwYXRoLCBkdHlwZT10b3JjaC5mbG9hdDE2LCBkZXZpY2VfbWFwPWRtYXAsIGxvd19jcHVfbWVtX3VzYWdlPVRydWUpCgogICAgICAgIHRyeToKICAgICAgICAgICAgbW9kZWwsIG1vdmVkID0gX2xvYWQobmwgLy8gMiksIE5vbmUKICAgICAgICBleGNlcHQgUnVudGltZUVycm9yIGFzIGU6CiAgICAgICAgICAgIGxvZygiICBiaWNsIGJhc2U6IGhhbGYgc3BsaXQgZGlkIG5vdCBmaXQgd2hpbGUgbG9hZGluZywgcmV0cnlpbmcgd2l0aCBvbmUgbGF5ZXIgZmV3ZXIgb24gR1BVIDA6IiwgcmVwcihlKVs6MTIwXSkKICAgICAgICAgICAgZ2MuY29sbGVjdCgpCiAgICAgICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQogICAgICAgICAgICBtb2RlbCwgbW92ZWQgPSBfbG9hZChubCAvLyAyIC0gMSksIG5sIC8vIDIgLSAxCiAgICAgICAgcmVtb3ZlX2hvb2tfZnJvbV9tb2R1bGUobW9kZWwuZW1iZWRfdG9rZW5zKQogICAgICAgIG1vZGVsLmVtYmVkX3Rva2Vucy50bygiY3B1IikKICAgICAgICB0b3JjaC5jdWRhLmVtcHR5X2NhY2hlKCkKICAgICAgICBpZiBtb3ZlZCBpcyBub3QgTm9uZToKICAgICAgICAgICAgbGF5ZXIgPSBfbGF5ZXJzX29mKG1vZGVsKVttb3ZlZF0KICAgICAgICAgICAgcmVtb3ZlX2hvb2tfZnJvbV9tb2R1bGUobGF5ZXIsIHJlY3Vyc2U9VHJ1ZSkKICAgICAgICAgICAgbGF5ZXIudG8oImN1ZGE6MCIpCiAgICAgICAgICAgIGFkZF9ob29rX3RvX21vZHVsZShsYXllciwgQWxpZ25EZXZpY2VzSG9vayhleGVjdXRpb25fZGV2aWNlPXRvcmNoLmRldmljZSgiY3VkYTowIiksIHBsYWNlX3N1Ym1vZHVsZXM9VHJ1ZSkpCiAgICAgICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQogICAgZWxzZToKICAgICAgICBtb2RlbCA9IEF1dG9Nb2RlbC5mcm9tX3ByZXRyYWluZWQocGF0aCwgZHR5cGU9dG9yY2guZmxvYXQxNiwgZGV2aWNlX21hcD17IiI6IDAgaWYgbl9ncHUgZWxzZSAiY3B1In0pCiAgICAgICAgaWYgbl9ncHU6CiAgICAgICAgICAgIG1vZGVsLmVtYmVkX3Rva2Vucy50bygiY3B1IikKICAgIG1vZGVsLmV2YWwoKQogICAgbG9nKCIgIGJpY2wgYmFzZSIsIHR5cGUobW9kZWwpLl9fbmFtZV9fLCAibGF5ZXJzIiwgbmwsICJncHUgR2lCIiwKICAgICAgICBbcm91bmQodG9yY2guY3VkYS5tZW1vcnlfYWxsb2NhdGVkKGkpIC8gMioqMzAsIDIpIGZvciBpIGluIHJhbmdlKG5fZ3B1KV0pCiAgICByZXR1cm4gbW9kZWwKCgpkZWYgbWVyZ2VfbG9yYShtb2RlbCwgYWRhcHRlcl9maWxlLCBzY2FsZSk6CiAgICBzZCA9IGxvYWRfZmlsZShhZGFwdGVyX2ZpbGUpCiAgICBtb2RzID0gZGljdChtb2RlbC5uYW1lZF9tb2R1bGVzKCkpCiAgICBuID0gMAogICAgZm9yIGsgaW4gc29ydGVkKHNkKToKICAgICAgICBpZiAiLmxvcmFfQS4iIG5vdCBpbiBrOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIG5hbWUgPSBrLnNwbGl0KCIubG9yYV9BLiIpWzBdLnJlcGxhY2UoImJhc2VfbW9kZWwubW9kZWwuIiwgIiIsIDEpCiAgICAgICAgaWYgbmFtZSBub3QgaW4gbW9kcyBhbmQgKCJtb2RlbC4iICsgbmFtZSkgaW4gbW9kczoKICAgICAgICAgICAgbmFtZSA9ICJtb2RlbC4iICsgbmFtZQogICAgICAgIFcgPSBtb2RzW25hbWVdLndlaWdodAogICAgICAgIEEsIEIgPSBzZFtrXSwgc2Rbay5yZXBsYWNlKCIubG9yYV9BLiIsICIubG9yYV9CLiIpXQogICAgICAgIHRyeToKICAgICAgICAgICAgZCA9IChCLnRvKFcuZGV2aWNlLCB0b3JjaC5mbG9hdDMyKSBAIEEudG8oVy5kZXZpY2UsIHRvcmNoLmZsb2F0MzIpKSAqIHNjYWxlCiAgICAgICAgICAgIFcuZGF0YS5hZGRfKGQudG8oVy5kdHlwZSkpCiAgICAgICAgZXhjZXB0IFJ1bnRpbWVFcnJvcjogICAgICAgICAgICAjIG91dCBvZiBtZW1vcnkgb24gdGhlIGxheWVyJ3MgR1BVOiBidWlsZCB0aGUgZGVsdGEgb24gdGhlIENQVQogICAgICAgICAgICB0b3JjaC5jdWRhLmVtcHR5X2NhY2hlKCkKICAgICAgICAgICAgZCA9ICgoQi5mbG9hdCgpIEAgQS5mbG9hdCgpKSAqIHNjYWxlKS50byhXLmR0eXBlKQogICAgICAgICAgICBXLmRhdGEuYWRkXyhkLnRvKFcuZGV2aWNlKSkKICAgICAgICBkZWwgZAogICAgICAgIG4gKz0gMQogICAgdG9yY2guY3VkYS5lbXB0eV9jYWNoZSgpCiAgICByZXR1cm4gbgoKCmNsYXNzIFJlYWRlcjoKICAgIGRlZiBfX2luaXRfXyhzZWxmLCBtb2RlbCwgY2ZnLCBoZWFkcywgc3BsaXQ9Tm9uZSk6CiAgICAgICAgc2VsZi5tb2RlbCwgc2VsZi5jZmcgPSBtb2RlbCwgY2ZnCiAgICAgICAgIyBHZW1tYSdzIGhpZGRlbiBzdGF0ZXMgb3ZlcmZsb3cgZmxvYXQxNiwgc28gaXQgY2FycmllcyB0aGVtIGluIGZsb2F0MzI7IHRoZSB3ZWlnaHRzIHN0aWxsIG11bHRpcGx5IGluIGZsb2F0MTYuCiAgICAgICAgc2VsZi5zdHJlYW0gPSB0b3JjaC5mbG9hdDMyIGlmICJnZW1tYSIgaW4gdHlwZShtb2RlbCkuX19uYW1lX18ubG93ZXIoKSBlbHNlIG1vZGVsLmR0eXBlCiAgICAgICAgc2VsZi5sYXllcnMgPSBsaXN0KGNmZ1sibGF5ZXJzIl0pCiAgICAgICAgbGF5ZXJzID0gX2xheWVyc19vZihtb2RlbCkKICAgICAgICBzZWxmLm5fbGF5ZXJzID0gbGVuKGxheWVycykKICAgICAgICBzZWxmLmRldiA9IG5leHQobGF5ZXJzWzBdLnBhcmFtZXRlcnMoKSkuZGV2aWNlCiAgICAgICAgc2VsZi5ob29rcyA9IFtsYXllcnNbbGkgLSAxXS5yZWdpc3Rlcl9mb3J3YXJkX2hvb2soc2VsZi5faG9vayhsaSkpIGZvciBsaSBpbiBzZWxmLmxheWVyc1s6LTFdXQogICAgICAgICMgT25lIHBhY2sgcGVyIEdQVSBhdCBhIHRpbWU6IGEgdGhyZWFkIHRha2VzIGdhdGUgMCBiZWZvcmUgdGhlIGZpcnN0IGxheWVyIGFuZCB0cmFkZXMgaXQgZm9yIGdhdGUgMSBhdCB0aGUKICAgICAgICAjIGZpcnN0IGxheWVyIHRoYXQgbGl2ZXMgb24gdGhlIHNlY29uZCBHUFUuCiAgICAgICAgZGV2cyA9IFtuZXh0KGwucGFyYW1ldGVycygpKS5kZXZpY2UgZm9yIGwgaW4gbGF5ZXJzXQogICAgICAgIGlmIHNwbGl0IGlzIE5vbmU6CiAgICAgICAgICAgIHNwbGl0ID0gbmV4dCgoaSBmb3IgaSwgZCBpbiBlbnVtZXJhdGUoZGV2cykgaWYgZCAhPSBkZXZzWzBdKSwgTm9uZSkKICAgICAgICBzZWxmLmdhdGVzID0gKHRocmVhZGluZy5TZW1hcGhvcmUoMSksIHRocmVhZGluZy5TZW1hcGhvcmUoMSkpIGlmIHNwbGl0IGlzIG5vdCBOb25lIGVsc2UgTm9uZQogICAgICAgIGlmIHNlbGYuZ2F0ZXM6CiAgICAgICAgICAgIHNlbGYuaG9va3MuYXBwZW5kKGxheWVyc1swXS5yZWdpc3Rlcl9mb3J3YXJkX3ByZV9ob29rKHNlbGYuX2dhdGUoMCkpKQogICAgICAgICAgICBzZWxmLmhvb2tzLmFwcGVuZChsYXllcnNbc3BsaXRdLnJlZ2lzdGVyX2ZvcndhcmRfcHJlX2hvb2soc2VsZi5fZ2F0ZSgxKSkpCiAgICAgICAgIyB0aGUgbGFzdCByZWFkIGxheWVyIGlzIHRha2VuIGFmdGVyIHRoZSBtb2RlbCdzIGZpbmFsIG5vcm0sIGFzIG91dHB1dF9oaWRkZW5fc3RhdGVzIGdpdmVzIGl0CiAgICAgICAgbGFzdCA9IG1vZGVsLm5vcm0gaWYgc2VsZi5sYXllcnNbLTFdID09IGxlbihsYXllcnMpIGVsc2UgbGF5ZXJzW3NlbGYubGF5ZXJzWy0xXSAtIDFdCiAgICAgICAgc2VsZi5ob29rcy5hcHBlbmQobGFzdC5yZWdpc3Rlcl9mb3J3YXJkX2hvb2soc2VsZi5faG9vayhzZWxmLmxheWVyc1stMV0pKSkKICAgICAgICBubCA9IGxlbihzZWxmLmxheWVycykKICAgICAgICBzZWxmLmVvc19ub3JtID0gWyhoZWFkc1tmImVvc19ub3Jtcy57aX0ud2VpZ2h0Il0uZmxvYXQoKSwgaGVhZHNbZiJlb3Nfbm9ybXMue2l9LmJpYXMiXS5mbG9hdCgpKSBmb3IgaSBpbiByYW5nZShubCldCiAgICAgICAgc2VsZi5tZWFuX25vcm0gPSBbKGhlYWRzW2YibWVhbl9ub3Jtcy57aX0ud2VpZ2h0Il0uZmxvYXQoKSwgaGVhZHNbZiJtZWFuX25vcm1zLntpfS5iaWFzIl0uZmxvYXQoKSkgZm9yIGkgaW4gcmFuZ2UobmwpXQoKICAgIGRlZiBjbG9zZShzZWxmKToKICAgICAgICBmb3IgaCBpbiBzZWxmLmhvb2tzOgogICAgICAgICAgICBoLnJlbW92ZSgpCgogICAgZGVmIF9nYXRlKHNlbGYsIGspOgogICAgICAgIGRlZiBmKG1vZCwgYXJncyk6CiAgICAgICAgICAgIHNlbGYuZ2F0ZXNba10uYWNxdWlyZSgpCiAgICAgICAgICAgIGlmIGsgPT0gMToKICAgICAgICAgICAgICAgIHNlbGYuZ2F0ZXNbMF0ucmVsZWFzZSgpCiAgICAgICAgICAgIF9UTFMuaGVsZCA9IGsKICAgICAgICByZXR1cm4gZgoKICAgIGRlZiBfaG9vayhzZWxmLCBrZXkpOgogICAgICAgIGRlZiBmKG1vZCwgaW5wLCBvdXQpOgogICAgICAgICAgICBoID0gb3V0WzBdIGlmIGlzaW5zdGFuY2Uob3V0LCAodHVwbGUsIGxpc3QpKSBlbHNlIG91dAogICAgICAgICAgICBoID0gaFswXS5mbG9hdCgpICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIChMLCBEKTogb25lIHBhY2sKICAgICAgICAgICAgZW9zID0gdG9yY2guc3RhY2soW2hbZV0gZm9yIChfLCBfLCBlKSBpbiBfVExTLnNwYW5zXSkKICAgICAgICAgICAgbWVhbiA9IHRvcmNoLnN0YWNrKFsoaFtzOnRdLm1lYW4oMCkgaWYgdCA+IHMgZWxzZSBoW2VdKSBmb3IgKHMsIHQsIGUpIGluIF9UTFMuc3BhbnNdKQogICAgICAgICAgICBfVExTLmNhcFtrZXldID0gKGVvcy5jcHUoKSwgbWVhbi5jcHUoKSkKICAgICAgICByZXR1cm4gZgoKICAgIEB0b3JjaC5ub19ncmFkKCkKICAgIGRlZiByZWFkX3BhY2soc2VsZiwgY2x1c3RlcnNfdG9rKToKICAgICAgICAiIiJjbHVzdGVyc190b2s6IGxpc3Qgb2YgY2x1c3RlcnMsIGVhY2ggYSBsaXN0IG9mIHBhc3NhZ2UgdG9rZW4taWQgbGlzdHMuIFJldHVybnMgWiAobl9wYXNzYWdlcywgMiAqIG5sICogRCkuIiIiCiAgICAgICAgaWRzLCBwb3MsIHNwYW5zLCBib3VuZHMgPSBbXSwgW10sIFtdLCBbXQogICAgICAgIGZvciB0b2tfaWRzIGluIGNsdXN0ZXJzX3RvazoKICAgICAgICAgICAgY19pZHMsIGNfc3BhbnMgPSBidWlsZF9jbHVzdGVyKHNlbGYuY2ZnLCB0b2tfaWRzKQogICAgICAgICAgICBvZmYgPSBsZW4oaWRzKQogICAgICAgICAgICBib3VuZHMuYXBwZW5kKChvZmYsIG9mZiArIGxlbihjX2lkcykpKQogICAgICAgICAgICBzcGFucyArPSBbKHMgKyBvZmYsIGUgKyBvZmYsIHggKyBvZmYpIGZvciAocywgZSwgeCkgaW4gY19zcGFuc10KICAgICAgICAgICAgaWRzICs9IGNfaWRzCiAgICAgICAgICAgIHBvcyArPSBsaXN0KHJhbmdlKGxlbihjX2lkcykpKQogICAgICAgIEwgPSBsZW4oaWRzKQogICAgICAgIG1hc2sgPSB0b3JjaC56ZXJvcyhMLCBMLCBkdHlwZT10b3JjaC5ib29sKQogICAgICAgIGZvciBhLCBiIGluIGJvdW5kczoKICAgICAgICAgICAgbWFza1thOmIsIGE6Yl0gPSBUcnVlCiAgICAgICAgX1RMUy5zcGFucywgX1RMUy5jYXAsIF9UTFMuaGVsZCA9IHNwYW5zLCB7fSwgTm9uZQogICAgICAgIGNhcCA9IF9UTFMuY2FwCiAgICAgICAgZW1iID0gc2VsZi5tb2RlbC5lbWJlZF90b2tlbnModG9yY2gudGVuc29yKFtpZHNdLCBkZXZpY2U9c2VsZi5tb2RlbC5lbWJlZF90b2tlbnMud2VpZ2h0LmRldmljZSkpCiAgICAgICAgX1RMUy5jYWxscyA9IDAKICAgICAgICBfVExTLm1hc2sgPSBtYXNrW05vbmUsIE5vbmVdCiAgICAgICAgdHJ5OgogICAgICAgICAgICBzZWxmLm1vZGVsKGlucHV0c19lbWJlZHM9ZW1iLnRvKHNlbGYuZGV2LCBzZWxmLnN0cmVhbSksIHBvc2l0aW9uX2lkcz10b3JjaC50ZW5zb3IoW3Bvc10sIGRldmljZT1zZWxmLmRldiksIHVzZV9jYWNoZT1GYWxzZSkKICAgICAgICBmaW5hbGx5OgogICAgICAgICAgICBfVExTLm1hc2sgPSBOb25lCiAgICAgICAgICAgIGlmIHNlbGYuZ2F0ZXMgYW5kIF9UTFMuaGVsZCBpcyBub3QgTm9uZToKICAgICAgICAgICAgICAgIHNlbGYuZ2F0ZXNbX1RMUy5oZWxkXS5yZWxlYXNlKCkKICAgICAgICAgICAgICAgIF9UTFMuaGVsZCA9IE5vbmUKICAgICAgICAjIEV2ZXJ5IGxheWVyIG11c3QgaGF2ZSB1c2VkIG91ciBtYXNrOiBhIG1vZGVsIHRoYXQgYXR0ZW5kcyBhbm90aGVyIHdheSB3b3VsZCBzaWxlbnRseSByZWFkIGxlZnQgdG8gcmlnaHQuCiAgICAgICAgaWYgX1RMUy5jYWxscyA8IHNlbGYubl9sYXllcnM6CiAgICAgICAgICAgIHJhaXNlIFJ1bnRpbWVFcnJvcihmImF0dGVudGlvbiBtYXNrIHVzZWQge19UTFMuY2FsbHN9IHRpbWVzIGZvciB7c2VsZi5uX2xheWVyc30gbGF5ZXJzIikKICAgICAgICBzY2FsZSA9IGZsb2F0KHNlbGYuY2ZnLmdldCgiYmxvY2tfc2NhbGUiLCAxLjApKQogICAgICAgIGVvcyA9IFtGLmxheWVyX25vcm0oY2FwW2tdWzBdLCBjYXBba11bMF0uc2hhcGVbLTE6XSwgKnNlbGYuZW9zX25vcm1baV0pIGZvciBpLCBrIGluIGVudW1lcmF0ZShzZWxmLmxheWVycyldCiAgICAgICAgbWVhbiA9IFtGLmxheWVyX25vcm0oY2FwW2tdWzFdLCBjYXBba11bMV0uc2hhcGVbLTE6XSwgKnNlbGYubWVhbl9ub3JtW2ldKSBmb3IgaSwgayBpbiBlbnVtZXJhdGUoc2VsZi5sYXllcnMpXQogICAgICAgIHJldHVybiAodG9yY2guY2F0KGVvcyArIG1lYW4sIC0xKSAqIHNjYWxlKS5udW1weSgpLCBMCgoKZGVmIHNwbGl0X2xvbmdfYW5zd2VycyhzZXFzLCBjYXBhY2l0eSk6CiAgICAiIiJLZWVwIGNsdXN0ZXJzIGludGFjdCB3aGVuZXZlciBwb3NzaWJsZS4gSGFuZGxlIG92ZXJsb25nIGFuc3dlcnMgaW4gY29udGlndW91cyB3aW5kb3dzLiIiIgogICAgYXNzZXJ0IGNhcGFjaXR5ID4gMAogICAgZW5jID0gW3Rva2Vuc1s6Y2FwYWNpdHldIGZvciB0b2tlbnMgaW4gc2Vxc10KICAgIHRhaWxzID0ge30KICAgIGZvciBpLCB0b2tlbnMgaW4gZW51bWVyYXRlKHNlcXMpOgogICAgICAgIGlmIGxlbih0b2tlbnMpIDw9IGNhcGFjaXR5OgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRhaWxzW2ldID0gW2ldCiAgICAgICAgZm9yIGogaW4gcmFuZ2UoY2FwYWNpdHksIGxlbih0b2tlbnMpLCBjYXBhY2l0eSk6CiAgICAgICAgICAgIHRhaWxzW2ldLmFwcGVuZChsZW4oZW5jKSkKICAgICAgICAgICAgZW5jLmFwcGVuZCh0b2tlbnNbajpqICsgY2FwYWNpdHldKQogICAgICAgIGFzc2VydCBzdW0obGVuKGVuY1tqXSkgZm9yIGogaW4gdGFpbHNbaV0pID09IGxlbih0b2tlbnMpCiAgICByZXR1cm4gZW5jLCB0YWlscwoKCmRlZiBwcmVkaWN0KHNwZWMsIHRleHRzLCBncm91cHMsIGxvZz1wcmludCwgbW9kZWw9Tm9uZSk6CiAgICAiIiJMb2ctcHJvYmFiaWxpdGllcyBvZiBvbmUgcmVhZGVyIGZvciBldmVyeSB0ZXh0OiBkaWN0KHBsYWluIChOLCAxOCksIGNlbnQgKE4sIDE4KSwgbXVsdGkgKE4sKSBib29sLCBzZWNvbmRzKS4KCiAgICBtb2RlbDogdGhpcyByZWFkZXIncyBtb2RlbCwgbG9hZGVkIGJ5IGFuIGVhcmxpZXIgY2FsbCB3aXRoIGtlZXBfbW9kZWwgKGEgc2Vjb25kIHJlYWRpbmcgd2l0aG91dCBhIHNlY29uZCBsb2FkKS4iIiIKICAgIGZyb20gdHJhbnNmb3JtZXJzIGltcG9ydCBBdXRvVG9rZW5pemVyCgogICAgdDAgPSB0aW1lLnRpbWUoKQogICAgY2sgPSBzcGVjWyJja3B0Il0KICAgIG1ldGEgPSBqc29uLmxvYWQob3Blbihvcy5wYXRoLmpvaW4oY2ssICJtZXRhLmpzb24iKSkpCiAgICBjZmcgPSBtZXRhWyJjZmciXQogICAgbGFiZWxzID0gbWV0YVsibGFiZWxzIl0gaWYgc3BlYy5nZXQoIm93bl9sYWJlbHMiKSBlbHNlIHNwZWNbImxhYmVscyJdICAgICAgIyBhIHNwZWNpYWxpc3Qga2VlcHMgaXRzIG93biBjbGFzc2VzCiAgICBwZXJtID0gW21ldGFbImxhYmVscyJdLmluZGV4KGwpIGZvciBsIGluIGxhYmVsc10KICAgIGhlYWRzID0gbG9hZF9maWxlKG9zLnBhdGguam9pbihjaywgImhlYWRzLnNhZmV0ZW5zb3JzIikpCiAgICB0b2sgPSBBdXRvVG9rZW5pemVyLmZyb21fcHJldHJhaW5lZChzcGVjWyJwYXRoIl0pCiAgICAjIFRoZSB0cmFpbmVkIHByb21wdCBmb3JtYXQgYW5kIGRlcHRoIGhlYWRzIHN0YXkgZml4ZWQuIFByZXNlcnZlIHRoZSBlbmQgb2YgbG9uZyByZXBsaWVzLgogICAgYnVkZ2V0ID0gbWluKHNwZWMuZ2V0KCJtYXhfY2x1c3Rlcl90b2tlbnMiLCAxMjgwKSwgc3BlYy5nZXQoInBhY2tfdG9rZW5zIiwgMTI4MCkpCiAgICBtYXhfayA9IG1pbihpbnQoc3BlYy5nZXQoIm1heF9rIiwgNCkpLCBsZW4oY2ZnWyJvcGVuX2lkc19saXN0Il0pKQogICAgb3ZlcmhlYWQgPSBtYXgobGVuKHgpIGZvciB4IGluIGNmZ1sib3Blbl9pZHNfbGlzdCJdWzptYXhfa10pICsgbGVuKGNmZ1siY2xvc2VfaWRzIl0pCiAgICBhdmFpbGFibGUgPSBidWRnZXQgLSBsZW4oY2ZnWyJoZWFkZXJfaWRzIl0pCiAgICBpZiBzcGVjLmdldCgicHJvcG9ydGlvbmFsX3RydW5jIik6CiAgICAgICAgZW9zX2ZiID0gdG9rLmVvc190b2tlbl9pZCBpZiB0b2suZW9zX3Rva2VuX2lkIGlzIG5vdCBOb25lIGVsc2UgMAogICAgICAgIHJhd19lbmMgPSBbKHRvayh0LCBhZGRfc3BlY2lhbF90b2tlbnM9RmFsc2UsIHRydW5jYXRpb249VHJ1ZSwgbWF4X2xlbmd0aD0xMDI0KS5pbnB1dF9pZHMgb3IgW2Vvc19mYl0pIGZvciB0IGluIHRleHRzXQogICAgICAgIG9yZGVyID0gbnAuYXJnc29ydChncm91cHMsIGtpbmQ9InN0YWJsZSIpCiAgICAgICAgZ19zb3J0ZWQgPSBucC5hc2FycmF5KGdyb3Vwcylbb3JkZXJdCiAgICAgICAgY2x1c3RlcnMgPSBbXQogICAgICAgIHN0YXJ0ID0gMAogICAgICAgIGZvciBlbmQgaW4gbGlzdChucC5mbGF0bm9uemVybyhucC5kaWZmKGdfc29ydGVkKSkgKyAxKSArIFtsZW4ob3JkZXIpXToKICAgICAgICAgICAgaWR4ID0gb3JkZXJbc3RhcnQ6ZW5kXS50b2xpc3QoKQogICAgICAgICAgICBzdGFydCA9IGVuZAogICAgICAgICAgICBuX3BhcnRzID0gbWF4KDEsIC0oLWxlbihpZHgpIC8vIG1heF9rKSkKICAgICAgICAgICAgcGFydHMgPSBbaWR4W2o6Om5fcGFydHNdIGZvciBqIGluIHJhbmdlKG5fcGFydHMpXSBpZiBuX3BhcnRzID4gMSBlbHNlIFtpZHhdCiAgICAgICAgICAgIGZvciBwYXJ0IGluIHBhcnRzOgogICAgICAgICAgICAgICAgY2x1c3RlcnMuYXBwZW5kKHNvcnRlZChwYXJ0KSkKICAgICAgICBlbmMgPSBsaXN0KHJhd19lbmMpCiAgICAgICAgZm9yIGNsIGluIGNsdXN0ZXJzOgogICAgICAgICAgICBrID0gbGVuKGNsKQogICAgICAgICAgICBvdl9jbCA9IGxlbihjZmdbImhlYWRlcl9pZHMiXSkgKyBzdW0obGVuKGNmZ1sib3Blbl9pZHNfbGlzdCJdW2pdKSArIGxlbihjZmdbImNsb3NlX2lkcyJdKSBmb3IgaiBpbiByYW5nZShrKSkKICAgICAgICAgICAgYXZfY2wgPSBtYXgoNjQsIGJ1ZGdldCAtIG92X2NsKQogICAgICAgICAgICBsZW5zID0gW2xlbihlbmNbaV0pIGZvciBpIGluIGNsXQogICAgICAgICAgICBpZiBzdW0obGVucykgPiBhdl9jbDoKICAgICAgICAgICAgICAgIGNhcHMgPSBbbWluKGwsIG1heCg0OCwgYXZfY2wgLy8gbWF4KGssIDEpKSkgZm9yIGwgaW4gbGVuc10KICAgICAgICAgICAgICAgIHJlbSA9IGF2X2NsIC0gc3VtKGNhcHMpCiAgICAgICAgICAgICAgICBmb3IgXyBpbiByYW5nZSg0KToKICAgICAgICAgICAgICAgICAgICBuZWVkID0gW2ogZm9yIGogaW4gcmFuZ2UoaykgaWYgY2Fwc1tqXSA8IGxlbnNbal1dCiAgICAgICAgICAgICAgICAgICAgaWYgcmVtIDw9IDAgb3Igbm90IG5lZWQ6CiAgICAgICAgICAgICAgICAgICAgICAgIGJyZWFrCiAgICAgICAgICAgICAgICAgICAgYWRkID0gbWF4KDEsIHJlbSAvLyBsZW4obmVlZCkpCiAgICAgICAgICAgICAgICAgICAgZm9yIGogaW4gbmVlZDoKICAgICAgICAgICAgICAgICAgICAgICAgZCA9IG1pbihsZW5zW2pdIC0gY2Fwc1tqXSwgYWRkLCByZW0pCiAgICAgICAgICAgICAgICAgICAgICAgIGNhcHNbal0gKz0gZDsgcmVtIC09IGQKICAgICAgICAgICAgICAgIGZvciBqLCBpIGluIGVudW1lcmF0ZShjbCk6CiAgICAgICAgICAgICAgICAgICAgZW5jW2ldID0gZW5jW2ldWzpjYXBzW2pdXQogICAgICAgIHRhaWxzID0ge30KICAgICAgICBuX3RvayA9IFtsZW4oZSkgZm9yIGUgaW4gZW5jXQogICAgICAgIG1haW5fY291bnQgPSBsZW4oY2x1c3RlcnMpCiAgICAgICAgbGVuZ3RocyA9IFtsZW4oY2ZnWyJoZWFkZXJfaWRzIl0pICsgc3VtKG5fdG9rW2ldICsgbGVuKGNmZ1sib3Blbl9pZHNfbGlzdCJdW2pdKSArIGxlbihjZmdbImNsb3NlX2lkcyJdKSBmb3IgaiwgaSBpbiBlbnVtZXJhdGUoY2wpKQogICAgICAgICAgICAgICAgICAgZm9yIGNsIGluIGNsdXN0ZXJzXQogICAgZWxzZToKICAgICAgICBlbmMsIHRhaWxzID0gc3BsaXRfbG9uZ19hbnN3ZXJzKAogICAgICAgICAgICBbKHRvayh0LCBhZGRfc3BlY2lhbF90b2tlbnM9RmFsc2UsIHRydW5jYXRpb249RmFsc2UpLmlucHV0X2lkcyBvciBbdG9rLmVvc190b2tlbl9pZCBpZiB0b2suZW9zX3Rva2VuX2lkIGlzIG5vdCBOb25lIGVsc2UgMF0pIGZvciB0IGluIHRleHRzXSwgYXZhaWxhYmxlIC0gb3ZlcmhlYWQKICAgICAgICApCiAgICAgICAgbl90b2sgPSBbbGVuKGUpIGZvciBlIGluIGVuY10KICAgICAgICAjIEEgMiwwNDgtdG9rZW4gcGFjayBuZWVkcyB+MS41IEdpQiBvZiBhY3RpdmF0aW9ucyBwZXIgVDQgKHRoZSBhdHRlbnRpb24gbWF0cml4IGdyb3dzIHdpdGggdGhlIHNxdWFyZSBvZiB0aGUgcGFjayksCiAgICAgICAgIyBtb3JlIHRoYW4gUGhpLTQgaW4gZnAxNiBsZWF2ZXMgZnJlZTogcGFja3MgYW5kIGNsdXN0ZXJzIHN0YXkgYXQgMSwyODAgdG9rZW5zLCBhbmQgYSBwYWNrIHRoYXQgc3RpbGwgcnVucyBvdXQgb2YKICAgICAgICAjIG1lbW9yeSBpcyByZWFkIGluIGhhbHZlcy4KICAgICAgICBjbHVzdGVycyA9IG1ha2VfY2x1c3RlcnMoZ3JvdXBzLCBuX3RvaywgbWF4X2ssIGF2YWlsYWJsZSwgb3ZlcmhlYWQpCiAgICAgICAgbWFpbl9jb3VudCA9IGxlbihjbHVzdGVycykKICAgICAgICBjbHVzdGVycyArPSBbW2pdIGZvciBqIGluIHJhbmdlKGxlbih0ZXh0cyksIGxlbihlbmMpKV0KICAgICAgICBsZW5ndGhzID0gW2xlbihjZmdbImhlYWRlcl9pZHMiXSkgKyBzdW0obl90b2tbaV0gKyBvdmVyaGVhZCBmb3IgaSBpbiBjbCkKICAgICAgICAgICAgICAgICAgIGZvciBjbCBpbiBjbHVzdGVyc10KICAgIGFzc2VydCBtYXgobGVuZ3RocykgPD0gYnVkZ2V0CiAgICBwYWNrcyA9IG1ha2VfcGFja3MobGVuZ3Rocywgc3BlYy5nZXQoInBhY2tfdG9rZW5zIiwgMjA0OCBpZiBzcGVjLmdldCgicXVhbnRfNGJpdCIpIGVsc2UgMTI4MCkpCiAgICBpbnN0YWxsKCkKICAgIGFkYXB0ZXIgPSBvcy5wYXRoLmpvaW4oY2ssICJhZGFwdGVyIiwgImFkYXB0ZXJfbW9kZWwuc2FmZXRlbnNvcnMiKQogICAgaWYgbW9kZWwgaXMgTm9uZToKICAgICAgICBpZiBzcGVjLmdldCgicXVhbnRfNGJpdCIpOgogICAgICAgICAgICBlbnN1cmVfYml0c2FuZGJ5dGVzKGxvZykgICAgICAgICMgYmVmb3JlIHRoZSBjb3B5LCBzbyBhIG1pc3NpbmcgbGlicmFyeSBzaG93cyB3aXRoaW4gYSBtaW51dGUKICAgICAgICAgICAgbG9jYWwgPSBmIi90bXAvYmljbC1iYXNlLXtzcGVjWyduYW1lJ119IiBpZiBzcGVjLmdldCgicHJlY29weSIpIGVsc2UgTm9uZQogICAgICAgICAgICBpZiBsb2NhbDogICAgICAgIyBvbmUgcmVhZGVyIGdldHMgbGl0dGxlIHNwZWVkIGZyb20gYSBLYWdnbGUgbW91bnQsIHNvIGNvcHkgd2l0aCBlaWdodCBhbmQgbG9hZCBmcm9tIHRoZSBkaXNrCiAgICAgICAgICAgICAgICB0cnk6CiAgICAgICAgICAgICAgICAgICAgbmVlZCA9IHN1bShlLnN0YXQoKS5zdF9zaXplIGZvciBlIGluIG9zLnNjYW5kaXIoc3BlY1sicGF0aCJdKSBpZiBlLmlzX2ZpbGUoKSkKICAgICAgICAgICAgICAgICAgICBpZiBzaHV0aWwuZGlza191c2FnZSgiL3RtcCIpLmZyZWUgPCBuZWVkICsgKDEgPDwgMzApOgogICAgICAgICAgICAgICAgICAgICAgICByYWlzZSBPU0Vycm9yKCJJbnN1ZmZpY2llbnQgc2NyYXRjaCBmb3IgYSBmdWxsIGNvcHkgcGx1cyAxIEdpQiIpCiAgICAgICAgICAgICAgICAgICAgZmFzdF9jb3B5KHNwZWNbInBhdGgiXSwgbG9jYWwsIGxvZykKICAgICAgICAgICAgICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZTogICMgbm9xYTogQkxFMDAxCiAgICAgICAgICAgICAgICAgICAgbG9nKCIgIGJpY2w6IHRoZSBjb3B5IGZhaWxlZCwgbG9hZGluZyBmcm9tIHRoZSBtb3VudDoiLCByZXByKGUpWzoxNjBdKQogICAgICAgICAgICAgICAgICAgIHNodXRpbC5ybXRyZWUobG9jYWwsIGlnbm9yZV9lcnJvcnM9VHJ1ZSkKICAgICAgICAgICAgICAgICAgICBsb2NhbCA9IE5vbmUKICAgICAgICAgICAgbW9kZWwgPSBsb2FkX21vZGVsXzRiaXQobG9jYWwgb3Igc3BlY1sicGF0aCJdLCBsb2csIHNwZWMuZ2V0KCJncHUwX2xheWVycyIpKQogICAgICAgICAgICBpZiBsb2NhbDoKICAgICAgICAgICAgICAgIHNodXRpbC5ybXRyZWUobG9jYWwsIGlnbm9yZV9lcnJvcnM9VHJ1ZSkKICAgICAgICAgICAgbiA9IGF0dGFjaF9sb3JhKG1vZGVsLCBhZGFwdGVyLCBjZmdbImFscGhhIl0gLyBjZmdbInIiXSkKICAgICAgICBlbHNlOgogICAgICAgICAgICBtb2RlbCA9IGxvYWRfbW9kZWwoc3BlY1sicGF0aCJdLCBsb2cpCiAgICAgICAgICAgIG4gPSBtZXJnZV9sb3JhKG1vZGVsLCBhZGFwdGVyLCBjZmdbImFscGhhIl0gLyBjZmdbInIiXSkKICAgICAgICBhc3NlcnQgbiA9PSBsZW4oW2sgZm9yIGsgaW4gbG9hZF9maWxlKGFkYXB0ZXIpIGlmICIubG9yYV9BLiIgaW4ga10pIGFuZCBuID4gMAogICAgICAgIGV4cGVjdGVkX3BhaXJzID0geydiaWNsX2dlbW1hJzogNDEwLCAnYmljbF9taXN0cmFsJzogMjgwLCAnYmljbF9waGk0JzogMTYwLCAnYmljbF9xMTQnOiAyODB9CiAgICAgICAgaWYgc3BlY1sibmFtZSJdIGluIGV4cGVjdGVkX3BhaXJzOgogICAgICAgICAgICBhc3NlcnQgbiA9PSBleHBlY3RlZF9wYWlyc1tzcGVjWyJuYW1lIl1dLCAoc3BlY1sibmFtZSJdLCBuKQogICAgICAgIGxvZyhmIiAgYmljbCB7c3BlY1snbmFtZSddfToge259IExvUkEgcGFpcnMiKQogICAgbG9nKCIgIGhlYWRlcjoiLCByZXByKHRvay5kZWNvZGUoY2ZnWyJoZWFkZXJfaWRzIl0pKSwgInNhbWUgaWRzOiIsIHRvayh0b2suZGVjb2RlKGNmZ1siaGVhZGVyX2lkcyJdKSwgYWRkX3NwZWNpYWxfdG9rZW5zPUZhbHNlKS5pbnB1dF9pZHMgPT0gY2ZnWyJoZWFkZXJfaWRzIl0pCiAgICBsb2coZiIgIGJpY2wge3NwZWNbJ25hbWUnXX06IGdyb3VwcyBvZiB1cCB0byB7bWF4X2t9LCB7bGVuKGNsdXN0ZXJzKX0gY2x1c3RlcnMgaW4ge2xlbihwYWNrcyl9IHBhY2tzLCAiCiAgICAgICAgZiJ7c3VtKGxlbmd0aHMpfSB0b2tlbnMsIGxvYWQge3RpbWUudGltZSgpIC0gdDA6LjBmfSBzIikKICAgIHJlYWRlciA9IFJlYWRlcihtb2RlbCwgY2ZnLCBoZWFkcykKICAgIFogPSBucC5mdWxsKChsZW4oZW5jKSwgaGVhZHNbInBsYWluLndlaWdodCJdLnNoYXBlWzFdKSwgbnAubmFuLCBucC5mbG9hdDMyKQogICAgdDEsIHN0YXQgPSB0aW1lLnRpbWUoKSwgZGljdCh0b2s9MCwgaGFsdmVkPTAsIHBhY2tzPTApCiAgICB3b3JrZXJzID0gaW50KHNwZWMuZ2V0KCJ3b3JrZXJzIiwgMikpIGlmIHJlYWRlci5nYXRlcyBlbHNlIDEKCiAgICBkZWYgcmVhZChwYWNrKToKICAgICAgICB0cnk6CiAgICAgICAgICAgIHJldHVybiBbKHBhY2ssKSArIHJlYWRlci5yZWFkX3BhY2soW1tlbmNbaV0gZm9yIGkgaW4gY2x1c3RlcnNbY11dIGZvciBjIGluIHBhY2tdKV0KICAgICAgICBleGNlcHQgUnVudGltZUVycm9yIGFzIGU6CiAgICAgICAgICAgIGlmICJvdXQgb2YgbWVtb3J5IiBub3QgaW4gc3RyKGUpLmxvd2VyKCkgb3IgbGVuKHBhY2spID09IDE6CiAgICAgICAgICAgICAgICByYWlzZQogICAgICAgICAgICBnYy5jb2xsZWN0KCkKICAgICAgICAgICAgdG9yY2guY3VkYS5lbXB0eV9jYWNoZSgpCiAgICAgICAgICAgIHJldHVybiByZWFkKHBhY2tbOiBsZW4ocGFjaykgLy8gMl0pICsgcmVhZChwYWNrW2xlbihwYWNrKSAvLyAyOl0pCgogICAgZGVmIHdvcmsocGFjayk6CiAgICAgICAgcGFydHMgPSByZWFkKHBhY2spCiAgICAgICAgZm9yIHN1YiwgeiwgTCBpbiBwYXJ0czoKICAgICAgICAgICAgWltbaSBmb3IgYyBpbiBzdWIgZm9yIGkgaW4gY2x1c3RlcnNbY11dXSA9IHogICAgICAgIyByb3dzIG9mIGRpZmZlcmVudCBwYWNrcyBuZXZlciBvdmVybGFwCiAgICAgICAgICAgIHN0YXRbInRvayJdICs9IEwKICAgICAgICBzdGF0WyJoYWx2ZWQiXSArPSBsZW4ocGFydHMpID4gMQogICAgICAgIHN0YXRbInBhY2tzIl0gKz0gMQogICAgICAgIGlmIHN0YXRbInBhY2tzIl0gJSAxMDAgPT0gMToKICAgICAgICAgICAgbG9nKGYiICBiaWNsIHtzcGVjWyduYW1lJ119OiBwYWNrIHtzdGF0WydwYWNrcyddfS97bGVuKHBhY2tzKX0sIHtzdGF0Wyd0b2snXSAvIG1heCh0aW1lLnRpbWUoKSAtIHQxLCAxZS02KTouMGZ9IHRvay9zLCAiCiAgICAgICAgICAgICAgICBmInBhY2tzIGhhbHZlZCB7c3RhdFsnaGFsdmVkJ119LCB0aHJlYWRzIHt3b3JrZXJzfSIpCgogICAgdHJ5OgogICAgICAgIGlmIHdvcmtlcnMgPiAxOgogICAgICAgICAgICBmcm9tIGNvbmN1cnJlbnQuZnV0dXJlcyBpbXBvcnQgVGhyZWFkUG9vbEV4ZWN1dG9yCgogICAgICAgICAgICB3aXRoIFRocmVhZFBvb2xFeGVjdXRvcih3b3JrZXJzKSBhcyBwb29sOgogICAgICAgICAgICAgICAgZm9yIGZ1dCBpbiBbcG9vbC5zdWJtaXQod29yaywgcGFjaykgZm9yIHBhY2sgaW4gcGFja3NdOgogICAgICAgICAgICAgICAgICAgIGZ1dC5yZXN1bHQoKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIGZvciBwYWNrIGluIHBhY2tzOgogICAgICAgICAgICAgICAgd29yayhwYWNrKQogICAgZmluYWxseToKICAgICAgICByZWFkZXIuY2xvc2UoKQogICAgICAgIHVuaW5zdGFsbCgpCiAgICAgICAga2VwdCA9IG1vZGVsIGlmIHNwZWMuZ2V0KCJrZWVwX21vZGVsIikgZWxzZSBOb25lCiAgICAgICAgZGVsIHJlYWRlciwgbW9kZWwKICAgICAgICBnYy5jb2xsZWN0KCkKICAgICAgICB0b3JjaC5jdWRhLmVtcHR5X2NhY2hlKCkKICAgIGFzc2VydCBucC5pc2Zpbml0ZShaKS5hbGwoKSwgIm5vbi1maW5pdGUgcmVhZGVyIGZlYXR1cmVzIgogICAgZm9yIGksIGluZGljZXMgaW4gdGFpbHMuaXRlbXMoKToKICAgICAgICBaW2ldID0gbnAuYXZlcmFnZShaW2luZGljZXNdLCBheGlzPTAsIHdlaWdodHM9W25fdG9rW2pdIGZvciBqIGluIGluZGljZXNdKQogICAgWiA9IFpbOmxlbih0ZXh0cyldCiAgICBjbHVzdGVycyA9IGNsdXN0ZXJzWzptYWluX2NvdW50XQogICAgV3AsIGJwID0gaGVhZHNbInBsYWluLndlaWdodCJdLmZsb2F0KCkubnVtcHkoKVtwZXJtXSwgaGVhZHNbInBsYWluLmJpYXMiXS5mbG9hdCgpLm51bXB5KClbcGVybV0KICAgIFdjLCBiYyA9IGhlYWRzWyJjZW50ZXJlZC53ZWlnaHQiXS5mbG9hdCgpLm51bXB5KClbcGVybV0sIGhlYWRzWyJjZW50ZXJlZC5iaWFzIl0uZmxvYXQoKS5udW1weSgpW3Blcm1dCiAgICBUID0gZmxvYXQoc3BlYy5nZXQoInRlbXAiLCAxLjApKQogICAgcGxhaW4gPSBsc20oKFogQCBXcC5UICsgYnApIC8gVCkKICAgIFpjID0gbnAuemVyb3NfbGlrZShaKQogICAgbXVsdGkgPSBucC56ZXJvcyhsZW4odGV4dHMpLCBib29sKQogICAgZm9yIGNsIGluIGNsdXN0ZXJzOgogICAgICAgIGlmIGxlbihjbCkgPj0gMjoKICAgICAgICAgICAgZCA9IFpbY2xdIC0gWltjbF0ubWVhbigwLCBrZWVwZGltcz1UcnVlKQogICAgICAgICAgICBpZiBjZmcuZ2V0KCJiZXNzZWxfY2VudGVyIik6CiAgICAgICAgICAgICAgICBkICo9IChsZW4oY2wpIC8gKGxlbihjbCkgLSAxKSkgKiogMC41CiAgICAgICAgICAgIFpjW2NsXSA9IGQKICAgICAgICAgICAgbXVsdGlbY2xdID0gVHJ1ZQogICAgY2VudCA9IGxzbSgoWmMgQCBXYy5UICsgYmMpIC8gVCkKICAgIGxvZyhmIiAgYmljbCB7c3BlY1snbmFtZSddfToge2xlbih0ZXh0cyl9IHRleHRzLCB7aW50KG11bHRpLnN1bSgpKX0gaW4gY2x1c3RlcnMgb2YgMissIHtzdGF0Wyd0b2snXX0gdG9rZW5zIGF0ICIKICAgICAgICBmIntzdGF0Wyd0b2snXSAvIG1heCh0aW1lLnRpbWUoKSAtIHQxLCAxZS02KTouMGZ9IHRvay9zLCB7dGltZS50aW1lKCkgLSB0MDouMGZ9IHMiKQogICAgcmV0dXJuIGRpY3QocGxhaW49cGxhaW4sIGNlbnQ9Y2VudCwgbXVsdGk9bXVsdGksIHNlY29uZHM9dGltZS50aW1lKCkgLSB0MCwgbW9kZWw9a2VwdCwgWj1aIGlmIHNwZWMuZ2V0KCJrZWVwX3oiKSBlbHNlIE5vbmUsCiAgICAgICAgICAgICAgICBjbHVzdGVycz1jbHVzdGVycykK"
_BICL_WORKER_B64 = "IiIiUnVuIG9uZSBCaS1DbHVzdGVyIHJlYWRlciBpbiBpdHMgb3duIHByb2Nlc3MgYW5kIHNhdmUgaXRzIGxvZy1wcm9iYWJpbGl0aWVzLgoKRWFjaCByZWFkZXIgc3BsaXRzIGl0cyBtb2RlbCBvdmVyIGJvdGggR1BVcy4gSW4tcHJvY2VzcywgdHJhbnNmb3JtZXJzJyBhbGxvY2F0b3Igd2FybS11cCBsZWF2ZXMgb25lIGxhcmdlIGNhY2hlZCBibG9jayBwZXIKR1BVLCBhbmQgYSBzaW5nbGUgc21hbGwgdGVuc29yIGxlZnQgaW5zaWRlIGl0IGtlZXBzIHRoZSB3aG9sZSBibG9jayAoMTMuNSBHaUIpIGZyb20gYmVpbmcgcmV0dXJuZWQ6IHRoZSBuZXh0IHN0YWdlIHRoYXQKcnVucyBhcyBhIHN1YnByb2Nlc3MgKHRoZSAyN0IgcmVhZGVyKSB0aGVuIGZpbmRzIG5vIG1lbW9yeS4gQSBzdWJwcm9jZXNzIGdpdmVzIGV2ZXJ5dGhpbmcgYmFjayB3aGVuIGl0IGV4aXRzLgoKICAgIHB5dGhvbiBiaWNsX3dvcmtlci5weSAtLXF1ZXJ5IHEuY3N2IC0tZ3JvdXBzIGcubnB5IC0tc3BlYyAnPGpzb24+JyAtLW91dCBvdXQubnB6IFstLXJvd3Mgcm93cy5ucHldCiIiIgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGpzb24KaW1wb3J0IG9zCmltcG9ydCBzeXMKaW1wb3J0IHRpbWUKCnN5cy5wYXRoLmluc2VydCgwLCBvcy5wYXRoLmRpcm5hbWUob3MucGF0aC5hYnNwYXRoKF9fZmlsZV9fKSkpCm9zLmVudmlyb24uc2V0ZGVmYXVsdCgiUFlUT1JDSF9DVURBX0FMTE9DX0NPTkYiLCAiZXhwYW5kYWJsZV9zZWdtZW50czpUcnVlIikKCmltcG9ydCBudW1weSBhcyBucAppbXBvcnQgcGFuZGFzIGFzIHBkCgpUMCA9IHRpbWUudGltZSgpCgoKZGVmIGxvZygqeCk6CiAgICBwcmludChmIltiaWNsIHt0aW1lLnRpbWUoKSAtIFQwOjYuMGZ9c10iLCAqeCwgZmx1c2g9VHJ1ZSkKCgpkZWYgbWFpbigpOgogICAgYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tcXVlcnkiLCByZXF1aXJlZD1UcnVlKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLWdyb3VwcyIsIHJlcXVpcmVkPVRydWUpCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tc3BlYyIsIHJlcXVpcmVkPVRydWUpCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tb3V0IiwgcmVxdWlyZWQ9VHJ1ZSkKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1yb3dzIiwgZGVmYXVsdD0iIikKICAgIGEgPSBhcC5wYXJzZV9hcmdzKCkKICAgIGltcG9ydCBiaWNsX3JlYWRlcgoKICAgIHNwZWMgPSBqc29uLmxvYWRzKGEuc3BlYykKICAgIHEgPSBwZC5yZWFkX2NzdihhLnF1ZXJ5LCBkdHlwZT17ImlkIjogc3RyfSkKICAgIHRleHRzID0gcS50ZXh0LmZpbGxuYSgiIikuYXN0eXBlKHN0cikudG9saXN0KCkKICAgIGdyb3VwcyA9IG5wLmxvYWQoYS5ncm91cHMpCiAgICBhc3NlcnQgZ3JvdXBzLnNoYXBlID09IChsZW4odGV4dHMpLCkKICAgIHJvd3MgPSBucC5sb2FkKGEucm93cykgaWYgYS5yb3dzIGVsc2UgbnAuYXJhbmdlKGxlbih0ZXh0cykpCiAgICByID0gYmljbF9yZWFkZXIucHJlZGljdChzcGVjLCBbdGV4dHNbaV0gZm9yIGkgaW4gcm93c10sIGdyb3Vwc1tyb3dzXSwgbG9nKQogICAgYXNzZXJ0IHJbInBsYWluIl0uc2hhcGVbMF0gPT0gbGVuKHJvd3MpIGFuZCBucC5pc2Zpbml0ZShyWyJwbGFpbiJdKS5hbGwoKSBhbmQgbnAuaXNmaW5pdGUoclsiY2VudCJdKS5hbGwoKQogICAgdG1wID0gYS5vdXQgKyAiLnRtcC5ucHoiCiAgICBucC5zYXZleih0bXAsIGlkcz1xLmlkLnZhbHVlc1tyb3dzXS5hc3R5cGUoIlUiKSwgcm93cz1yb3dzLCBwbGFpbj1yWyJwbGFpbiJdLmFzdHlwZShucC5mbG9hdDMyKSwKICAgICAgICAgICAgIGNlbnQ9clsiY2VudCJdLmFzdHlwZShucC5mbG9hdDMyKSwgbXVsdGk9clsibXVsdGkiXSwgc2Vjb25kcz1yWyJzZWNvbmRzIl0pCiAgICBvcy5yZXBsYWNlKHRtcCwgYS5vdXQpCiAgICBsb2coInNhdmVkIiwgYS5vdXQsIHJbInBsYWluIl0uc2hhcGUpCgoKaWYgX19uYW1lX18gPT0gIl9fbWFpbl9fIjoKICAgIG1haW4oKQo="


def discover_bicl_reader_specs(
    reader_names: Sequence[str] | None = None,
    *,
    max_k: int = 6,
) -> list[dict[str, Any]]:
    """Auto-discover mounted Bi-Cluster checkpoints & base models under /kaggle/input."""
    want = list(reader_names) if reader_names else list(DEFAULT_READER_SPECS.keys())
    found: list[dict[str, Any]] = []
    for name in want:
        base_spec = ALL_READER_SPECS.get(name)
        if base_spec is None:
            continue
        # Detect duplicate mounted checkpoints sharing the same ckpt_sub (respect _input_roots priority)
        dup_hits: list[Path] = []
        sub_l = str(base_spec["ckpt_sub"]).lower()
        for root in _input_roots():
            if not root.exists():
                continue
            r_hits = [p for p in sorted(root.rglob("meta.json")) if p.is_file() and sub_l in str(p).lower()]
            if r_hits:
                dup_hits = r_hits
                break
        if len(dup_hits) > 1:
            print(f"[bicl_stage] WARN: {len(dup_hits)} checkpoints match {name} ({sub_l}); picking latest/sorted: {[str(x.parent) for x in dup_hits]}", flush=True)
        meta_p = dup_hits[-1] if dup_hits else find_input_file("meta.json", must_have=(base_spec["ckpt_sub"],))
        if meta_p is None:
            continue
        base_d = find_model_dir(tuple(base_spec["base_must"]))
        if base_d is None:
            continue
        sp = dict(base_spec)
        sp["name"] = name
        sp["ckpt"] = str(meta_p.parent)
        sp["path"] = str(base_d)
        sp["labels"] = list(LABELS)
        sp["max_k"] = int(max_k)
        try:
            meta_cfg = json.loads(meta_p.read_text(encoding="utf-8")).get("cfg", {})
            if isinstance(meta_cfg, dict) and meta_cfg.get("max_cluster_tokens"):
                mct = int(meta_cfg["max_cluster_tokens"])
                sp["max_cluster_tokens"] = mct
                if int(sp.get("pack_tokens", 0)) < mct:
                    sp["pack_tokens"] = mct
        except Exception:
            pass
        found.append(sp)
    return found


def build_orthogonal_reader_groups(
    groups: np.ndarray,
    direction_idx: int,
    *,
    max_k: int = 8,
    seed: int = 20261227,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign mutually orthogonal Latin-square sub-clusters + per-reader row permutation.

    Returns ``(sub_groups, row_perm)`` where:
      - ``sub_groups`` has shape ``(N,)`` indexed in original row order (every sub-cluster size <= ``max_k``);
      - ``row_perm`` is a deterministic permutation of ``0..N-1`` passed via ``--rows`` to
        ``bicl_worker.py`` so internal passage order inside EVERY panel (even ``m <= max_k``)
        is randomized independently per reader (fixes fixed-author-order bias inside ``make_clusters``).

    Coverage guarantees (at 1.0x runtime, zero extra passes):
      - ``m <= max_k``: intact (100% pair coverage in every reader).
      - ``max_k < m <= 2 * max_k``: 2x2 grid (``x, y, x^y``, fresh shuffle on 4th) -> 100% pair coverage in 3 readers.
      - ``2 * max_k < m <= 3 * max_k``: 3x3 grid (``x, y, (x+y)%3, (x-y)%3``) -> 100% pair coverage in 4 readers.
      - ``m > 3 * max_k``: fresh per-direction balanced slices of size <= ``max_k``.
    """
    g_raw = np.asarray(groups, dtype=np.int64).ravel()
    n = g_raw.size
    _, g_dense = np.unique(g_raw, return_inverse=True)  # non-negative dense cluster IDs!
    out = np.empty(n, dtype=np.int64)
    buckets: dict[int, list[int]] = {}
    for i, cid in enumerate(g_dense.tolist()):
        buckets.setdefault(int(cid), []).append(i)

    mk = max(2, int(max_k))
    next_gid = 0
    mode = int(direction_idx) % 4
    for cid in sorted(buckets.keys()):
        rr = list(buckets[cid])
        m = len(rr)
        if m <= mk:
            out[rr] = next_gid
            next_gid += 1
            continue
        rng_c = np.random.default_rng(int(seed) + 1000003 * int(cid))
        shuf = [rr[j] for j in rng_c.permutation(m).tolist()]

        if m <= 2 * mk:
            if mode == 3:
                rng3 = np.random.default_rng(int(seed) + 7919 * int(cid) + 97)
                shuf3 = [rr[j] for j in rng3.permutation(m).tolist()]
                buckets_sub = [shuf3[0::2], shuf3[1::2]]
            else:
                buckets_sub = [[], []]
                for pos, row_i in enumerate(shuf):
                    cell = pos % 4
                    cx, cy = cell // 2, cell % 2
                    key = cx if mode == 0 else (cy if mode == 1 else (cx ^ cy))
                    buckets_sub[key].append(row_i)
        elif m <= 3 * mk:
            buckets_sub = [[], [], []]
            for pos, row_i in enumerate(shuf):
                cell = pos % 9
                cx, cy = cell // 3, cell % 3
                if mode == 0:
                    key = cx
                elif mode == 1:
                    key = cy
                elif mode == 2:
                    key = (cx + cy) % 3
                else:
                    key = (cx - cy) % 3
                buckets_sub[key].append(row_i)
        else:
            n_parts = max(1, -(-m // mk))
            rng_m = np.random.default_rng(int(seed) + 1000003 * int(cid) + 7919 * int(direction_idx))
            shuf_m = [rr[j] for j in rng_m.permutation(m).tolist()]
            buckets_sub = [shuf_m[j::n_parts] for j in range(n_parts)]

        for sub in buckets_sub:
            if sub:
                out[sub] = next_gid
                next_gid += 1

    # Independent per-direction row permutation so worker's `sorted(part)` never preserves input author order!
    rng_row = np.random.default_rng(int(seed) + 31337 * (int(direction_idx) + 1))
    row_perm = rng_row.permutation(n).astype(np.int64)
    return out, row_perm


_BICL_MULTIPASS_WORKER_SRC = r'''"""Warm-model multi-pass orthogonal TTA wrapper around bicl_reader (zero extra model reloads)."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

def _lsm(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--passes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import bicl_reader
    t0 = time.time()
    spec = json.loads(a.spec)
    passes = json.loads(a.passes)
    q = pd.read_csv(a.query, dtype={"id": str}, keep_default_na=False)
    texts = q["text"].fillna("").astype(str).tolist()
    N = len(texts)
    model = None
    acc_p = None
    acc_c = None
    cnt_c = np.zeros(N, dtype=np.int64)
    for pi, pinfo in enumerate(passes):
        sp_p = dict(spec)
        sp_p["keep_model"] = (pi + 1 < len(passes))
        g_p = np.load(pinfo["groups"])
        r_p = np.load(pinfo["rows"]) if pinfo.get("rows") else np.arange(N, dtype=np.int64)
        res = bicl_reader.predict(sp_p, [texts[i] for i in r_p], g_p[r_p], print, model=model)
        model = res.get("model")
        pl_raw = _lsm(res["plain"])
        ce_raw = _lsm(res["cent"])
        mu_raw = np.asarray(res["multi"], dtype=bool)
        pl_al = np.empty_like(pl_raw); pl_al[r_p] = pl_raw
        ce_al = np.empty_like(ce_raw); ce_al[r_p] = ce_raw
        mu_al = np.empty_like(mu_raw); mu_al[r_p] = mu_raw
        if acc_p is None:
            acc_p = np.zeros_like(pl_al)
            acc_c = np.zeros_like(ce_al)
        acc_p += pl_al
        acc_c += np.where(mu_al[:, None], ce_al, 0.0)
        cnt_c += mu_al.astype(np.int64)
    plain_out = _lsm(acc_p / float(len(passes)))
    multi_out = cnt_c > 0
    cent_out = np.where(multi_out[:, None], _lsm(acc_c / np.maximum(cnt_c[:, None], 1)), 0.0)
    assert np.isfinite(plain_out).all() and np.isfinite(cent_out).all()
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, ids=q["id"].astype(str).to_numpy().astype("U"),
             plain=plain_out.astype(np.float32), cent=cent_out.astype(np.float32),
             multi=multi_out, seconds=float(time.time() - t0))
    os.replace(tmp, a.out)
    print(f"[bicl_mp] {spec['name']} {len(passes)} passes ok in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''


def run_bicl_readers(
    query_csv: str | Path,
    groups: np.ndarray,
    work_dir: str | Path,
    *,
    reader_specs: Sequence[dict[str, Any]] | None = None,
    max_k: int = 6,
    deadline_epoch: float | None = None,
    min_reader_reserve_s: float = 900.0,
    orthogonal_partitions: bool = False,
    n_orth_passes: int = 1,
) -> dict[str, dict[str, Any]]:
    """Run each Bi-Cluster reader in an isolated GPU subprocess with zero VRAM residue.

    When ``orthogonal_partitions=True`` and ``n_orth_passes >= 2`` (e.g. Candidate B with 2
    self-trained readers), runs multiple orthogonal directions per reader on the SAME warm
    loaded model (directions ``dir_idx, dir_idx+2, ...``) and averages per-head log-probs
    before returning, raising 2-reader pair coverage from 46.2% to 83.1% with zero extra loads.
    """
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    specs = list(reader_specs) if reader_specs is not None else discover_bicl_reader_specs(max_k=max_k)
    if not specs:
        return {}

    r_py = wd / "bicl_reader.py"
    w_py = wd / "bicl_worker.py"
    mp_py = wd / "bicl_mp_worker.py"
    r_py.write_bytes(_b64.b64decode(_BICL_READER_B64))
    w_py.write_bytes(_b64.b64decode(_BICL_WORKER_B64))
    mp_py.write_text(_BICL_MULTIPASS_WORKER_SRC, encoding="utf-8")

    g_arr = np.asarray(groups, dtype=np.int64).ravel()
    N = int(g_arr.size)
    grp_default = wd / f"bicl_groups_k{max_k}.npy"
    np.save(grp_default, g_arr)
    n_passes = max(1, min(4, int(n_orth_passes))) if orthogonal_partitions else 1

    py_path = os.environ.get("PYTHONPATH", "")
    bnb_dir = "/kaggle/temp/py_bnb"
    if os.path.isdir(bnb_dir) and bnb_dir not in py_path.split(os.pathsep):
        py_path = bnb_dir + (os.pathsep + py_path if py_path else "")
    env = dict(
        os.environ,
        PYTHONPATH=py_path,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    results: dict[str, dict[str, Any]] = {}
    n_pub_done = 0
    n_own_done = 0
    for sp in specs:
        name = str(sp["name"])
        rem_now = (deadline_epoch - time.time()) if deadline_epoch is not None else None
        if rem_now is not None and rem_now < float(min_reader_reserve_s):
            print(f"[bicl_stage] skip {name}: insufficient budget remaining ({rem_now:.0f}s)", flush=True)
            continue
        sp_mk = int(sp.get("max_k", max_k))
        # Assign orthogonal Latin-square directions independently per pool (Public vs Own) so
        # custom NTLLM_BICL_READER_ORDER interleaving never causes direction collisions within Public4
        # (restores 1.000 pair coverage on m=17..18) while offsetting Own (+2) from fast Pub (0,1).
        is_own_reader = name in OWN_READER_SPECS
        dir_idx = ((2 + n_own_done) % 4) if is_own_reader else (n_pub_done % 4)
        out_npz = wd / f"{name}_k{sp_mk}.npz"
        spec_clean = {k: v for k, v in sp.items() if not k.startswith("w_") and k not in ("ckpt_sub", "base_must")}
        spec_clean.setdefault("labels", list(LABELS))
        spec_clean["max_k"] = sp_mk

        if n_passes >= 2:
            stride = 2 if n_passes == 2 else 1
            pass_list = []
            for pi in range(n_passes):
                d_cur = (dir_idx + pi * stride) % 4
                g_r, row_perm = build_orthogonal_reader_groups(g_arr, d_cur, max_k=sp_mk)
                gp_i = wd / f"bicl_groups_orth_{d_cur}_{name}_p{pi}_k{sp_mk}.npy"
                rp_i = wd / f"bicl_rows_orth_{d_cur}_{name}_p{pi}_k{sp_mk}.npy"
                np.save(gp_i, g_r)
                np.save(rp_i, row_perm)
                pass_list.append({"dir": d_cur, "groups": str(gp_i), "rows": str(rp_i)})
            cmd = [
                sys.executable, "-u", str(mp_py),
                "--query", str(query_csv),
                "--spec", json.dumps(spec_clean),
                "--passes", json.dumps(pass_list),
                "--out", str(out_npz),
            ]
        else:
            rows_path: Path | None = None
            if orthogonal_partitions:
                g_r, row_perm = build_orthogonal_reader_groups(g_arr, dir_idx, max_k=sp_mk)
                grp_path = wd / f"bicl_groups_orth_{dir_idx}_{name}_k{sp_mk}.npy"
                rows_path = wd / f"bicl_rows_orth_{dir_idx}_{name}_k{sp_mk}.npy"
                np.save(grp_path, g_r)
                np.save(rows_path, row_perm)
            else:
                grp_path = grp_default
            cmd = [
                sys.executable, "-u", str(w_py),
                "--query", str(query_csv),
                "--groups", str(grp_path),
                "--spec", json.dumps(spec_clean),
                "--out", str(out_npz),
            ]
            if rows_path is not None:
                cmd.extend(["--rows", str(rows_path)])
        t_r = time.time()
        cap_r = max(300.0, rem_now - 120.0) if rem_now is not None else None
        try:
            subprocess.run(cmd, env=env, check=True, timeout=cap_r)
            with np.load(out_npz, allow_pickle=False) as z:
                plain_raw = np.asarray(z["plain"], dtype=np.float64)
                cent_raw = np.asarray(z["cent"], dtype=np.float64)
                multi_raw = np.asarray(z["multi"], dtype=bool)
                if "rows" in z.files:
                    r_out = np.asarray(z["rows"], dtype=np.int64).ravel()
                    if r_out.size != N or np.unique(r_out).size != N or r_out.min() < 0 or r_out.max() >= N:
                        raise ValueError(f"Invalid row permutation returned by {name}: shape={r_out.shape}, N={N}")
                    plain_al = np.empty_like(plain_raw)
                    cent_al = np.empty_like(cent_raw)
                    multi_al = np.empty_like(multi_raw)
                    plain_al[r_out] = plain_raw
                    cent_al[r_out] = cent_raw
                    multi_al[r_out] = multi_raw
                else:
                    plain_al, cent_al, multi_al = plain_raw, cent_raw, multi_raw
                results[name] = {
                    "plain": plain_al,
                    "cent": cent_al,
                    "multi": multi_al,
                    "seconds": float(z["seconds"]) if "seconds" in z.files else float(time.time() - t_r),
                }
                if is_own_reader:
                    n_own_done += 1
                else:
                    n_pub_done += 1
            print(f"[bicl_stage] {name} ok in {time.time() - t_r:.1f}s (orth={orthogonal_partitions}, passes={n_passes}, dir={dir_idx})", flush=True)
        except Exception as exc:
            print(f"[bicl_stage] {name} FAILED: {exc}", flush=True)
    return results
