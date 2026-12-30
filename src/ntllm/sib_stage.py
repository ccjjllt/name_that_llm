"""Target-Grouped Bidirectional Contrastive Sibling Specialist Inference & Family-Mass-Preserving Write-Back.

Supports dedicated 3-way sibling readers trained by:
  - `runs/v61_sib_flash3_gpu/train_sib_flash3.py` (`Flash3`: gemini-3.6 / 3.7 / 3.8-flash, Gemma-4-12B)
  - `runs/v61_sib_gpt56_gpu/train_sib_gpt56.py`   (`GPT56`:  gpt-5.6-luna / sol / terra, Phi-4 14B)

Pipeline:
  1. Context Gate (`P_base(F) >= 0.20`, top-4 per prompt cluster, deterministically shuffled):
     raises all-3-sibling co-occurrence from 26-29% (in 18-class Bi-Cluster) to 94-95%
     while scoring only ~17-19% of rows (~2-3 min per specialist on 2xT4).
  2. Isolated GPU subprocess inference with exact inference-identical soft-member centering
     `a_i = sigmoid(member_logit).clamp(0.05, 1.0)` and zero VRAM residue.
  3. Conservative Write Gate (`scored & (panel_sz >= 2) & argmax_in_F`) + exact
     family-mass-preserving log-odds recalibration BEFORE Stage-7 Soft-DP:
       u'_{ic} = v_{ic} + LSE_{j in F}(u_{ij}) - LSE_{j in F}(v_{ij}),  v_{ic} = u_{ic} + gamma_F * g_i * h_{ic}
     where `gamma_F >= 0` is calibrated strictly on official `train.csv` prompt-grouped 5-fold OOF.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.special import log_softmax as sp_lsm
from scipy.special import logsumexp

from .bicl_stage import find_input_file, find_model_dir

SIBLING_SPECS: dict[str, dict[str, Any]] = {
    "sib_flash3": {
        "ckpt_sub": "ntl-sib-flash3-g4-12b-v1",
        "base_must": ("gemma-4", "12b"),
        "full_cols": (6, 7, 8),
        "labels": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
        "expected_lora_pairs": 328,
        "quant_4bit": True,
        "max_cluster_tokens": 1536,
        "ctx_thr": 0.20,
        "max_k": 4,
        "twin_w": 0.15,
        "temp": 1.0,
    },
    "sib_gemflash_pub": {
        "ckpt_sub": "cluster_gemflash_phi4_soup3_v22_v18r_final",
        "base_must": ("phi-4",),
        "full_cols": (6, 7, 8),
        "labels": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
        "expected_lora_pairs": 160,
        "quant_4bit": True,
        "max_cluster_tokens": 2048,
        "ctx_thr": 0.20,
        "max_k": 4,
        "twin_w": 0.15,
        "temp": 1.2598,
    },
    "sib_gpt56": {
        "ckpt_sub": "ntl-sib-gpt56-phi4-v1",
        "base_must": ("phi-4",),
        "full_cols": (12, 13, 14),
        "labels": ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
        "expected_lora_pairs": 160,
        "quant_4bit": True,
        "max_cluster_tokens": 1536,
        "ctx_thr": 0.20,
        "max_k": 4,
        "twin_w": 0.15,
        "temp": 1.0,
    },
}


def build_sibling_panels(
    base_lp: np.ndarray,
    groups: np.ndarray,
    family_cols: Sequence[int],
    *,
    ctx_thr: float = 0.20,
    max_k: int = 4,
    min_panel_size: int = 2,
    seed: int = 20261227,
) -> tuple[list[list[int]], np.ndarray]:
    """Select target-grouped sibling panels per prompt cluster using frozen pre-DP `base_lp`."""
    lp = sp_lsm(np.asarray(base_lp, dtype=np.float64), axis=1)
    probs = np.exp(lp)
    p_fam = probs[:, list(family_cols)].sum(axis=1)
    g_arr = np.asarray(groups, dtype=np.int64).ravel()
    by_g: dict[int, list[int]] = defaultdict(list)
    for i, cid in enumerate(g_arr.tolist()):
        by_g[int(cid)].append(i)

    rng = np.random.default_rng(seed)
    panels: list[list[int]] = []
    panel_sz = np.zeros(len(lp), dtype=np.int64)
    for cid in sorted(by_g.keys()):
        cands = [i for i in by_g[cid] if p_fam[i] >= float(ctx_thr)]
        if len(cands) < int(min_panel_size):
            continue
        cands.sort(key=lambda i: float(p_fam[i]), reverse=True)
        sel = cands[: int(max_k)]
        rng.shuffle(sel)
        panels.append(sel)
        for i in sel:
            panel_sz[i] = len(sel)
    return panels, panel_sz


def apply_multi_sibling_writeback(
    base_lp: np.ndarray,
    sib_items: Sequence[tuple[dict[str, np.ndarray], float, float, float | None, bool]],
    family_cols: Sequence[int],
    *,
    expected_ids: Sequence[str] | None = None,
    min_panel_size: int = 2,
    write_only_argmax_in_fam: bool = True,
    write_mass_thr: float | None = None,
    gate_lp: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Simultaneous exact family-mass-preserving write-back for >=1 co-specialists on the same family.

    Each item in `sib_items` is `(sib_out, gamma, twin_w, convex_head_alpha, use_member_gate)`.
    Combines `h_tot = sum_m gamma_m * g_{im} * h_{im}` BEFORE a single log-sum-exp normalization
    so sibling co-specialists (e.g. own Gemma-4-12B Flash3 + public Phi-4 GemFlash) never skew
    each other's write-gate or double-shift family probability mass.
    Write-gate eligibility is computed strictly from frozen `gate_lp` (defaulting to `base_lp`)
    to prevent cross-family order dependence.
    """
    out = sp_lsm(np.asarray(base_lp, dtype=np.float64), axis=1).copy()
    gate_src = sp_lsm(np.asarray(gate_lp, dtype=np.float64), axis=1) if gate_lp is not None else out
    fcols = list(family_cols)
    N = len(out)
    K = len(fcols)
    h_tot = np.zeros((N, K), dtype=np.float64)
    any_written = np.zeros(N, dtype=bool)
    argmax_ok = np.isin(gate_src.argmax(axis=1), fcols)
    if write_only_argmax_in_fam:
        if write_mass_thr is not None:
            p_fam_gate = np.exp(gate_src)[:, fcols].sum(axis=1)
            base_argmax_ok = argmax_ok | (p_fam_gate >= float(write_mass_thr))
        else:
            base_argmax_ok = argmax_ok
    elif write_mass_thr is not None:
        p_fam_gate = np.exp(gate_src)[:, fcols].sum(axis=1)
        base_argmax_ok = p_fam_gate >= float(write_mass_thr)
    else:
        base_argmax_ok = np.ones(N, dtype=bool)

    for sib_out, gamma, twin_w, convex_head_alpha, use_member_gate in sib_items:
        if float(gamma) <= 0.0:
            continue
        if expected_ids is not None and "ids" in sib_out:
            got_ids = [str(x) for x in np.asarray(sib_out["ids"]).tolist()]
            if got_ids != [str(x) for x in expected_ids]:
                raise ValueError(f"Sibling specialist ID alignment mismatch ({len(got_ids)} vs {len(expected_ids)})")
        scored = np.asarray(sib_out["scored"], dtype=bool)
        panel_sz = np.asarray(sib_out["panel_sz"], dtype=np.int64)
        plain_raw = np.asarray(sib_out["plain"], dtype=np.float64)
        cent_raw = np.asarray(sib_out["cent"], dtype=np.float64)
        multi = np.asarray(sib_out["multi"], dtype=bool)
        finite_ok = np.isfinite(plain_raw).all(axis=1) & ((~multi) | np.isfinite(cent_raw).all(axis=1))
        wmask = scored & finite_ok & (panel_sz >= int(min_panel_size)) & base_argmax_ok
        if not wmask.any():
            continue
        plain = sp_lsm(np.where(np.isfinite(plain_raw), plain_raw, 0.0), axis=1)
        cent = sp_lsm(np.where(np.isfinite(cent_raw), cent_raw, 0.0), axis=1)
        if convex_head_alpha is not None:
            a_c = float(np.clip(convex_head_alpha, 0.0, 1.0))
            blend = sp_lsm(np.where(multi[:, None], (1.0 - a_c) * plain + a_c * cent, plain), axis=1)
        else:
            blend = sp_lsm(plain + float(twin_w) * np.where(multi[:, None], cent, 0.0), axis=1)
        h_c = blend - blend.mean(axis=1, keepdims=True)
        idx = np.flatnonzero(wmask)
        has_mem_head = bool(np.asarray(sib_out.get("has_member", True)).item())
        if use_member_gate and has_mem_head and "mem" in sib_out:
            mem = np.asarray(sib_out["mem"], dtype=np.float64)[idx]
            g_w = 1.0 / (1.0 + np.exp(-np.clip(mem, -20.0, 20.0)))
        else:
            g_w = np.ones(idx.size, dtype=np.float64)
        h_tot[idx] += (float(gamma) * g_w)[:, None] * h_c[idx]
        any_written[idx] = True

    if not any_written.any():
        return out, 0
    idx_all = np.flatnonzero(any_written)
    u_sub = out[idx_all][:, fcols]
    A = logsumexp(u_sub, axis=1, keepdims=True)
    v = u_sub + h_tot[idx_all]
    u_new = v + A - logsumexp(v, axis=1, keepdims=True)
    out[np.ix_(idx_all, fcols)] = u_new
    return sp_lsm(out, axis=1), int(idx_all.size)


def apply_sibling_writeback(
    base_lp: np.ndarray,
    sib_out: dict[str, np.ndarray],
    family_cols: Sequence[int],
    *,
    gamma: float,
    expected_ids: Sequence[str] | None = None,
    min_panel_size: int = 2,
    write_only_argmax_in_fam: bool = True,
    write_mass_thr: float | None = None,
    gate_lp: np.ndarray | None = None,
    use_member_gate: bool = False,
    twin_w: float = 0.15,
    convex_head_alpha: float | None = None,
) -> tuple[np.ndarray, int]:
    """Exact family-mass-preserving log-odds write-back with conservative Write Gate & finite/ID guards."""
    return apply_multi_sibling_writeback(
        base_lp,
        [(sib_out, float(gamma), float(twin_w), convex_head_alpha, bool(use_member_gate))],
        family_cols,
        expected_ids=expected_ids,
        min_panel_size=min_panel_size,
        write_only_argmax_in_fam=write_only_argmax_in_fam,
        write_mass_thr=write_mass_thr,
        gate_lp=gate_lp,
    )


_SIB_WORKER_SRC = r'''"""Isolated 2xT4 subprocess inference for Target-Grouped Bidirectional Contrastive Sibling Readers."""
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig

_ORIG_SDPA = F.scaled_dot_product_attention
_ACTIVE_MASK = None
_ACTIVE_CALLS = 0

def _sib_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    global _ACTIVE_CALLS
    if _ACTIVE_MASK is not None:
        _ACTIVE_CALLS += 1
        m = _ACTIVE_MASK if _ACTIVE_MASK.device == query.device else _ACTIVE_MASK.to(query.device)
        return _ORIG_SDPA(query, key, value, attn_mask=m, dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)

def build_cluster_tokens(tok_ids_list, cfg, max_cluster_tokens):
    header_ids = cfg["header_ids"]
    open_ids_list = cfg["open_ids_list"]
    close_ids = cfg["close_ids"]
    k = len(tok_ids_list)
    overhead = len(header_ids) + sum(len(open_ids_list[j]) + len(close_ids) for j in range(k))
    avail = max(64, max_cluster_tokens - overhead)
    lens = [len(p) for p in tok_ids_list]
    if sum(lens) <= avail:
        caps = lens
    else:
        caps = [min(l, max(64, avail // max(k, 1))) for l in lens]
        rem = avail - sum(caps)
        for _ in range(4):
            need = [j for j in range(k) if caps[j] < lens[j]]
            if rem <= 0 or not need:
                break
            add = max(1, rem // len(need))
            for j in need:
                d = min(lens[j] - caps[j], add, rem)
                caps[j] += d; rem -= d
    ids, spans = list(header_ids), []
    for j, p_tok in enumerate(tok_ids_list):
        ids += open_ids_list[j]
        s = len(ids)
        ids += p_tok[:caps[j]]
        e = len(ids)
        ids += close_ids
        spans.append((s, e, len(ids) - 1))
    return ids, spans

def attach_lora_hooks(model, adapter_file, scale):
    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    dt = torch.float32
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        if name not in mods and name.startswith("model.") and name[len("model."):] in mods:
            name = name[len("model."):]
        assert name in mods, f"LoRA module missing: {name}"
        mod = mods[name]
        dev = next(mod.parameters()).device
        A = sd[k].to(dev, dt)
        B = sd[k.replace(".lora_A.", ".lora_B.")].to(dev, dt)
        def _hook(_m, args, out, A=A, B=B):
            x = args[0]
            return out + F.linear(F.linear(x.to(A.dtype), A), B).to(out.dtype) * scale
        mod.register_forward_hook(_hook)
        n += 1
    assert n > 0, "Zero LoRA pairs attached"
    return n

def main():
    global _ACTIVE_MASK, _ACTIVE_CALLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--panels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    spec = json.loads(a.spec)
    ckpt = Path(spec["ckpt"])
    meta = json.loads((ckpt / "meta.json").read_text())
    cfg = meta["cfg"]
    heads = load_file(str(ckpt / "heads.safetensors"))
    qdf = pd.read_csv(a.query, dtype={"id": str}, keep_default_na=False)
    texts = qdf["text"].fillna("").astype(str).tolist()
    N = len(texts)
    panels = json.loads(Path(a.panels).read_text())

    tok = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    toks_cache = {}
    for p in panels:
        for i in p:
            if i not in toks_cache:
                toks_cache[i] = tok(texts[i], add_special_tokens=False, truncation=True, max_length=1024)["input_ids"]

    mcfg = AutoConfig.from_pretrained(spec["path"], local_files_only=True)
    tc = mcfg.get_text_config()
    nested = tc is not mcfg
    nl = tc.num_hidden_layers
    n_gpu = torch.cuda.device_count()
    first = 0 if n_gpu else "cpu"
    last = 1 if n_gpu >= 2 else first
    with torch.device("meta"):
        skel = AutoModel.from_config(mcfg)
    txt_mod = skel.language_model if nested else skel
    pre = "language_model." if nested else ""
    dmap = {nm: last for nm, _ in skel.named_children() if nm != "language_model"} if nested else {}
    for nm, _ in txt_mod.named_children():
        if nm != "layers":
            dmap[pre + nm] = last if nm == "norm" else first
    dmap.update({f"{pre}layers.{i}": (first if i < nl // 2 else last) for i in range(nl)})
    del skel, txt_mod

    bf16_ok = bool(
        n_gpu and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=amp_dtype, bnb_4bit_use_double_quant=True)
    model = AutoModel.from_pretrained(
        spec["path"], config=mcfg, quantization_config=qcfg, device_map=dmap,
        dtype=amp_dtype, attn_implementation="sdpa", low_cpu_mem_usage=True, local_files_only=True,
    )
    if nested:
        for nm, _ in list(model.named_children()):
            if nm != "language_model":
                setattr(model, nm, None)
        model = model.language_model
        gc.collect(); torch.cuda.empty_cache()
    for p in model.parameters():
        if p.ndim == 1 and p.dtype in (torch.float16, torch.bfloat16):
            p.data = p.data.to(torch.float32)
    model.eval()
    n_lora = attach_lora_hooks(model, str(ckpt / "adapter" / "adapter_model.safetensors"), float(cfg["alpha"]) / float(cfg["r"]))
    exp_pairs = int(spec.get("expected_lora_pairs", 0))
    if exp_pairs > 0:
        assert n_lora == exp_pairs, f"LoRA pair count mismatch: got {n_lora}, expected {exp_pairs}"
    is_gemma = "gemma" in type(model).__name__.lower()
    stream_dt = torch.float32 if is_gemma else amp_dtype

    read_layers = list(cfg["layers"])
    n_rl = len(read_layers)
    block_scale = float(cfg.get("block_scale", 1.0 / (2.0 * n_rl) ** 0.5))
    meta_labels = list(meta.get("labels", spec.get("labels", [])))
    spec_labels = list(spec.get("labels", meta_labels))
    perm = [meta_labels.index(lb) for lb in spec_labels] if meta_labels and spec_labels else list(range(int(heads["plain.weight"].shape[0])))
    K = len(perm)
    eos_norms = [(heads[f"eos_norms.{i}.weight"].float(), heads[f"eos_norms.{i}.bias"].float()) for i in range(n_rl)]
    mean_norms = [(heads[f"mean_norms.{i}.weight"].float(), heads[f"mean_norms.{i}.bias"].float()) for i in range(n_rl)]
    Wp, bp = heads["plain.weight"].float().numpy()[perm], heads["plain.bias"].float().numpy()[perm]
    Wc, bc = heads["centered.weight"].float().numpy()[perm], heads["centered.bias"].float().numpy()[perm]
    has_member = ("member.weight" in heads) and ("member.bias" in heads)
    Wm = heads["member.weight"].float().numpy() if has_member else None
    bm = heads["member.bias"].float().numpy() if has_member else None
    temp = float(spec.get("temp", 1.0))
    use_bessel = bool(cfg.get("bessel_center", True))

    layers_mod = model.layers if hasattr(model, "layers") else model.model.layers
    first_dev = next(layers_mod[0].parameters()).device
    cap = {}
    cur_spans = []
    hooks = []
    def _mk_hook(li):
        def _h(_m, _inp, out):
            h = (out[0] if isinstance(out, (tuple, list)) else out)[0].float()
            e_t = torch.stack([h[e_idx] for (_, _, e_idx) in cur_spans]).cpu()
            m_t = torch.stack([h[s:e].mean(0) if e > s else h[e_idx] for (s, e, e_idx) in cur_spans]).cpu()
            cap[li] = (e_t, m_t)
        return _h
    for li in read_layers[:-1]:
        hooks.append(layers_mod[li - 1].register_forward_hook(_mk_hook(li)))
    last_mod = model.norm if read_layers[-1] == len(layers_mod) else layers_mod[read_layers[-1] - 1]
    hooks.append(last_mod.register_forward_hook(_mk_hook(read_layers[-1])))

    F.scaled_dot_product_attention = _sib_sdpa
    torch.nn.functional.scaled_dot_product_attention = _sib_sdpa

    plain_all = np.zeros((N, K), dtype=np.float32)
    cent_all = np.zeros((N, K), dtype=np.float32)
    mem_all = np.zeros(N, dtype=np.float32)
    multi_all = np.zeros(N, dtype=bool)
    scored_all = np.zeros(N, dtype=bool)
    panel_sz_all = np.zeros(N, dtype=np.int64)
    max_tok = int(cfg.get("max_cluster_tokens") or spec.get("max_cluster_tokens") or 1536)

    try:
        with torch.inference_mode():
            for rr in panels:
                ids, spans = build_cluster_tokens([toks_cache[i] for i in rr], cfg, max_tok)
                L = len(ids)
                cur_spans[:] = spans
                cap.clear()
                inp = torch.tensor([ids], dtype=torch.long, device=first_dev)
                pos = torch.arange(L, dtype=torch.long, device=first_dev).unsqueeze(0)
                emb_dev = model.embed_tokens.weight.device
                emb = model.embed_tokens(inp.to(emb_dev)).to(first_dev, stream_dt)
                _ACTIVE_CALLS = 0
                _ACTIVE_MASK = torch.ones((1, 1, L, L), dtype=torch.bool, device=first_dev)
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=bool(n_gpu)):
                        model(inputs_embeds=emb, position_ids=pos, use_cache=False)
                finally:
                    _ACTIVE_MASK = None
                assert _ACTIVE_CALLS >= len(layers_mod), f"SDPA mask missed: {_ACTIVE_CALLS} < {len(layers_mod)}"
                eos_p = [F.layer_norm(cap[li][0], cap[li][0].shape[-1:], *eos_norms[j]) for j, li in enumerate(read_layers)]
                mean_p = [F.layer_norm(cap[li][1], cap[li][1].shape[-1:], *mean_norms[j]) for j, li in enumerate(read_layers)]
                Z = (torch.cat(eos_p + mean_p, dim=-1) * block_scale).numpy()
                lp_p = (Z @ Wp.T + bp) / temp
                ml = (Z @ Wm.T + bm).reshape(-1) if has_member else np.zeros(len(rr), dtype=np.float32)
                plain_all[rr] = lp_p.astype(np.float32)
                mem_all[rr] = ml.astype(np.float32)
                scored_all[rr] = True
                panel_sz_all[rr] = len(rr)
                if len(rr) >= 2:
                    if has_member:
                        a_w = np.clip(1.0 / (1.0 + np.exp(-np.clip(ml, -20.0, 20.0))), 0.05, 1.0)
                        a_sum = max(float(a_w.sum()), 1e-6)
                        mu_a = (a_w[:, None] * Z).sum(axis=0, keepdims=True) / a_sum
                        n_eff = (a_sum * a_sum) / max(float((a_w * a_w).sum()), 1e-6)
                        bessel = float((n_eff / max(n_eff - 1.0, 1.0)) ** 0.5) if use_bessel else 1.0
                    else:
                        mu_a = Z.mean(axis=0, keepdims=True)
                        bessel = float((len(rr) / max(len(rr) - 1.0, 1.0)) ** 0.5) if use_bessel else 1.0
                    Zc = (Z - mu_a) * bessel
                    cent_all[rr] = ((Zc @ Wc.T + bc) / temp).astype(np.float32)
                    multi_all[rr] = True
    finally:
        for h in hooks:
            h.remove()
        F.scaled_dot_product_attention = _ORIG_SDPA
        torch.nn.functional.scaled_dot_product_attention = _ORIG_SDPA
        del model; gc.collect(); torch.cuda.empty_cache()

    assert np.isfinite(plain_all[scored_all]).all(), "Non-finite plain_all in sib_worker"
    assert np.isfinite(mem_all[scored_all]).all(), "Non-finite mem_all in sib_worker"
    if multi_all.any():
        assert np.isfinite(cent_all[multi_all]).all(), "Non-finite cent_all in sib_worker"
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, ids=qdf["id"].astype(str).to_numpy().astype("U"),
             plain=plain_all, cent=cent_all, mem=mem_all, multi=multi_all,
             scored=scored_all, panel_sz=panel_sz_all, has_member=np.bool_(has_member),
             seconds=float(time.time() - t0))
    os.replace(tmp, a.out)
    print(f"[sib_worker] {spec['name']} ok: panels={len(panels)}, scored={int(scored_all.sum())}, lora={n_lora}, {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''


def run_sibling_specialist(
    name: str,
    query_csv: str | Path,
    base_lp: np.ndarray,
    groups: np.ndarray,
    work_dir: str | Path,
    *,
    timeout_s: float | None = None,
) -> dict[str, Any] | None:
    """Discover, route (`P(F)>=0.20, max_k=4`), and run one sibling specialist in an isolated subprocess."""
    sp = SIBLING_SPECS.get(name)
    if sp is None:
        return None
    meta_p = find_input_file("meta.json", must_have=(sp["ckpt_sub"],))
    if meta_p is None:
        return None
    base_d = find_model_dir(tuple(sp["base_must"]))
    if base_d is None:
        return None

    panels, panel_sz = build_sibling_panels(
        base_lp, groups, sp["full_cols"],
        ctx_thr=float(sp["ctx_thr"]), max_k=int(sp["max_k"]), min_panel_size=2,
    )
    if not panels:
        return None

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    w_py = wd / "sib_worker.py"
    w_py.write_text(_SIB_WORKER_SRC, encoding="utf-8")
    p_json = wd / f"{name}_panels.json"
    p_json.write_text(json.dumps(panels))
    out_npz = wd / f"{name}_out.npz"
    spec_run = {
        "name": name, "ckpt": str(meta_p.parent), "path": str(base_d),
        "labels": list(sp["labels"]),
        "max_cluster_tokens": int(sp["max_cluster_tokens"]),
        "expected_lora_pairs": int(sp.get("expected_lora_pairs", 0)),
        "temp": float(sp.get("temp", 1.0)),
    }
    extra_pp = [p for p in sys.path if p and ("py_bnb" in p or "deps" in p or "ntllm" in p)]
    cur_pp = os.environ.get("PYTHONPATH", "")
    full_pp = os.pathsep.join(extra_pp + ([cur_pp] if cur_pp else []))
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONPATH=full_pp,
    )
    subprocess.run(
        [sys.executable, "-u", str(w_py), "--spec", json.dumps(spec_run),
         "--query", str(query_csv), "--panels", str(p_json), "--out", str(out_npz)],
        env=env, check=True, timeout=(max(120.0, float(timeout_s)) if timeout_s is not None else None),
    )
    with np.load(out_npz, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
