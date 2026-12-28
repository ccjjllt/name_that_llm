"""Lean 1xT4 Phi-4 NF4 Causal Diagnostic (2,634 core rows + optional C/D if budget permits).

Runs on Colab 1xT4 (quant_4bit=True, keep_model=True, max_cluster_tokens=1280, NO slow CPU DP on GPU):
  Priority 1 (~15-20 min):
    - Pass A: orig_order (720 rows) -> NF4 vs FP16 parity check
    - Pass B: rand_order (720 rows) -> exact Delta_order
    - Pass E_hyb75: hyb75@0.625 sparse world (~597 rows)
    - Pass E_me78:  hyb75_me78_62 sparse world (~597 rows)
  Priority 2 (only if elapsed < 36 min):
    - Pass C: clean 9+9 halves (720 rows) -> exact Delta_sparse
    - Pass D: impure 9+9 fake 18-clusters (720 rows) -> exact Delta_impure
Saves /content/work/rainer_diag_preds.npz atomically after EVERY pass!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax as sp_lsm

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
import bicl_reader

T0 = time.time()


def log(*args) -> None:
    print(f"[rainer_diag {time.time() - T0:6.1f}s]", *args, flush=True)


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _ba17(lp: np.ndarray, y: np.ndarray, labels: list[str]) -> float:
    lp = _lsm(lp); pred = lp.argmax(axis=1)
    q = labels.index("qwen3.8-max")
    recs = [float((pred[y == c] == c).mean()) for c in range(len(labels)) if c != q and (y == c).any()]
    return round(float(np.mean(recs)), 5)


def main() -> None:
    base_dir = Path(os.environ.get("PHI4_BASE_DIR", "/content/phi4_base"))
    ckpt_dir = Path(os.environ.get("PHI4_CKPT_DIR", "/content/phi4_ckpt"))
    assert (base_dir / "config.json").is_file(), f"Missing Phi-4 base at {base_dir}"
    meta_hit = next(ckpt_dir.rglob("meta.json"), None)
    assert meta_hit is not None, f"Missing meta.json under {ckpt_dir}"
    ckpt_real = meta_hit.parent

    bundle = np.load(WORK / "rainer_diag_bundle.npz", allow_pickle=False)
    tjson = json.loads((WORK / "rainer_diag_texts.json").read_text(encoding="utf-8"))
    texts720 = tjson["texts720"]
    textsE = tjson["textsE"]
    labels = tjson["labels"]

    spec = {
        "name": "bicl_phi4",
        "path": str(base_dir),
        "ckpt": str(ckpt_real),
        "labels": labels,
        "temp": 0.9482,
        "quant_4bit": True,
        "max_k": 8,
        "max_cluster_tokens": 1280,
        "pack_tokens": 1280,
        "workers": 1,
        "keep_model": True,
    }

    saved: dict[str, np.ndarray] = {k: bundle[k] for k in bundle.files}
    metrics: dict[str, dict] = {"cl_stats": tjson["cl_stats"]}
    out_npz = WORK / "rainer_diag_preds.npz"
    out_json = WORK / "rainer_diag_metrics.json"

    def _flush() -> None:
        tmp = WORK / "rainer_diag_preds.tmp.npz"
        np.savez_compressed(tmp, **saved)
        os.replace(tmp, out_npz)
        tmpj = WORK / "rainer_diag_metrics.tmp.json"
        tmpj.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        os.replace(tmpj, out_json)

    model = None
    def _run_pass(tag: str, texts_in: list[str], groups_in: np.ndarray, perm: np.ndarray | None, y_in: np.ndarray):
        nonlocal model
        if perm is not None:
            t_use = [texts_in[i] for i in perm]
            g_use = groups_in[perm]
        else:
            t_use = texts_in
            g_use = groups_in
        r = bicl_reader.predict(spec, t_use, g_use, log=log, model=model)
        model = r["model"]
        pl_r = np.asarray(r["plain"], dtype=np.float64)
        ce_r = np.asarray(r["cent"], dtype=np.float64)
        mu_r = np.asarray(r["multi"], dtype=bool)
        if perm is not None:
            pl = np.empty_like(pl_r); ce = np.empty_like(ce_r); mu = np.empty_like(mu_r)
            pl[perm] = pl_r; ce[perm] = ce_r; mu[perm] = mu_r
        else:
            pl, ce, mu = pl_r, ce_r, mu_r
        bl = _lsm(pl + 0.15 * np.where(mu[:, None], ce, 0.0))
        ba_pl = _ba17(pl, y_in, labels)
        ba_bl = _ba17(bl, y_in, labels)
        log(f"[{tag:16s}] Phi4-NF4 plain_BA17={ba_pl:.5f} blend015_BA17={ba_bl:.5f} multi={int(mu.sum())}/{len(mu)} ({r['seconds']:.1f}s)")
        saved[f"pl_{tag}"] = pl.astype(np.float32)
        saved[f"ce_{tag}"] = ce.astype(np.float32)
        saved[f"bl_{tag}"] = bl.astype(np.float32)
        saved[f"mu_{tag}"] = mu.astype(np.bool_)
        metrics[tag] = {"plain_BA17": ba_pl, "blend015_BA17": ba_bl, "multi": int(mu.sum()), "seconds": round(float(r["seconds"]), 1)}
        _flush()

    y720 = bundle["y720"]
    yE = bundle["yE"]
    # Priority 1: Core 4 passes (2,634 rows)
    _run_pass("PassA_orig", texts720, bundle["g_orig720"], None, y720)
    _run_pass("PassB_rand", texts720, bundle["g_orig720"], bundle["perm_B"], y720)
    _run_pass("PassE_hyb75", textsE, bundle["gE_hyb625"], bundle["permE"], yE)
    _run_pass("PassE_me78", textsE, bundle["gE_me7862"], bundle["permE"], yE)

    # Priority 2: Clean 9+9 vs Impure 9+9 if time allows (< 36 min elapsed)
    if (time.time() - T0) < 36 * 60:
        _run_pass("PassC_clean9", texts720, bundle["g_clean9"], bundle["perm_B"], y720)
    if (time.time() - T0) < 44 * 60:
        _run_pass("PassD_impure9", texts720, bundle["g_impure9"], bundle["perm_B"], y720)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    metrics["total_elapsed_s"] = round(time.time() - T0, 1)
    _flush()
    log(f"ALL DONE in {metrics['total_elapsed_s']}s! -> {out_npz}")


if __name__ == "__main__":
    main()
