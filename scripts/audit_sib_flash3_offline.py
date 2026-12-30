"""0-GPU offline audit of the Flash3 sibling specialist (`sib_flash3`, cols 6/7/8).

Reads frozen OOF sibling outputs (`oof_train_sib_flash3.npz`, optionally
`oof_vault_sib_flash3.npz` from `runs/v61_sib_flash3_gpu/train_sib_flash3.py`)
plus frozen 18-class base log-probs, then evaluates 12 pre-registered
write-back candidates:

  * Official `train.csv` prompt-grouped 5-fold CV
    (`StratifiedGroupKFold(5)`, matching `runs/v60_11_litmus_cpu/run_v60_11_litmus.py`).
    `(gamma_p, gamma_c) >= 0` is calibrated per training fold on true Flash3
    rows only (`y in {6,7,8}`), minimising class-balanced conditional
    (within-family) NLL + `0.5 * l2_lambda * (gamma_p^2 + gamma_c^2)` via
    L-BFGS-B with bounds `[0, 5]` in actual `(gamma_p, gamma_c)` space.
  * Exact family-mass-preserving write-back (via
    `ntllm.sib_stage.apply_multi_sibling_writeback`) with the write gate
    computed strictly from frozen `base_lp` *before* Stage-7 Soft-DP.
    Candidate gates are enforced by pre-masking `scored` (eligibility =
    `rt_scored & panel_sz>=2 &` strict-finite `rt_plain/rt_cent/rt_mem`),
    then calling sib_stage with `write_only_argmax_in_fam=False`.
  * Post-DP: production Stage-7 decode (`hyb75_me78_62` groups from
    `g_me78`, rho=0.05, kappa=400, min_group_size=3, lam 0.50/0.80 ramp,
    T=1.0, rho_d=1.0) implemented directly on
    `ntllm.injective_dp.soft_em_injective_ba_decode`, mirroring
    `kaggle_submit_v1._apply_soft_dp_decode` with `group_stab=None`
    (pigeonhole guard + coverage scale + size lam ramp), as used by litmus.
  * Post-DP paired prompt bootstrap (2000x, seed 42) vs `00_base`
    (litmus `paired_prompt_bootstrap` logic).
  * ONE-SHOT ZERO-TUNING vault transfer (only with `--vault-sib-npz`):
    gammas refit pooled on ALL official train rows (zero vault labels in
    fitting), applied to vault `best_pre_lp`; BA17/NLL17 (excl. `qwen3.8-max`)
    and BA18/NLL18 reported pre- and post-DP.

Candidate -> sib_stage parameterisation (calibration `h` mirrors sib_stage
exactly, including non-multi rows):
  * convex50 : alpha=0.5, gamma_sib = gamma_p+gamma_c (=2*gamma_p)
  * twin015  : native twin mode, gamma_sib = gamma_p, twin_w=0.15
  * free2    : alpha = gamma_c/(gamma_p+gamma_c), gamma_sib = gamma_p+gamma_c
  * negctrl  : fake sib_out with plain=base_F, alpha=0 -> h = u_F - mean(u_F)

Routed evaluation uses ONLY `rt_*` keys (never falls back to `k3_*`/`k4_*`);
standalone `k1`/`k3`/`k4`/`rt` 3-class BA/NLL + memAUC are reported first.
`alpha = gamma_c/(gamma_p+gamma_c)` (0.0 when the sum is 0).
Flip counts are by predicted-class transition vs frozen base:
`in_fam` (pred0,pred1 in F), `outside_to_F` (pred0 not in F, pred1 in F),
`F_to_outside` (pred0 in F, pred1 not in F); fixes = wrong->correct,
breaks = correct->wrong within each transition category.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard 0-GPU guarantee for this audit
for _e in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_e, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_softmax as sp_lsm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ntllm import injective_dp as IDP  # noqa: E402
from ntllm import sib_stage as SS  # noqa: E402
from ntllm.bicl_stage import LABELS, capped_agglo  # noqa: E402

IDX = {s: i for i, s in enumerate(LABELS)}
F_COLS = tuple(SS.SIBLING_SPECS["sib_flash3"]["full_cols"])  # (6, 7, 8)
F_LABELS = [LABELS[c] for c in F_COLS]
PRO31_COL = IDX["gemini-3.1-pro-preview"]
QWEN_COL = IDX["qwen3.8-max"]
FLASH3_MASK18 = np.isin(np.arange(len(LABELS)), list(F_COLS))

# Stage-7 Soft-DP production constants (litmus PROD_*).
DP_RHO, DP_KAPPA, DP_MIN_GROUP = 0.05, 400.0, 3
DP_TEMP, DP_RHO_D, DP_LAM_LO, DP_LAM_HI = 1.0, 1.0, 0.50, 0.80
N_BOOT, BOOT_SEED = 2000, 42

# name, mode, gate, member_gate
CANDIDATES: list[tuple[str, str, str, bool]] = [
    ("00_base", "base", "argmax", False),
    ("01_convex50_arg", "convex50", "argmax", False),
    ("02_convex50_mem_arg", "convex50", "argmax", True),
    ("03_twin015_arg", "twin015", "argmax", False),
    ("04_twin015_mem_arg", "twin015", "argmax", True),
    ("05_free2_arg", "free2", "argmax", False),
    ("06_free2_mem_arg", "free2", "argmax", True),
    ("07_convex50_m20", "convex50", "m20", False),
    ("08_convex50_mem_m20", "convex50", "m20", True),
    ("09_convex50_m50", "convex50", "m50_or_argmax", False),
    ("10_convex50_mem_m50", "convex50", "m50_or_argmax", True),
    ("11_base_sharpen_negctrl", "negctrl", "argmax", False),
]
_FAM_ATLAS_COLS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (11, 12, 13, 14, 15))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _f(x: Any) -> float | None:
    return None if x is None or not np.isfinite(float(x)) else round(float(x), 6)


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _decode_ids(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in np.asarray(arr).tolist()]


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _assert_ids_equal(got: list[str], expected: list[str], tag: str) -> None:
    if got != expected:
        n = min(len(got), len(expected))
        bad = next((i for i in range(n) if got[i] != expected[i]), n)
        raise ValueError(
            f"{tag}: ID alignment mismatch (n={len(got)} vs {len(expected)}, "
            f"first bad idx={bad}: {got[bad:bad+2]} vs {expected[bad:bad+2]})")


def _finite_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return np.isfinite(a).all(axis=1) if a.ndim == 2 else np.isfinite(a).ravel()


# ---------------------------------------------------------------------------
# Sibling npz handling: strict rt_* contract + standalone k1/k3/k4/rt audit
# ---------------------------------------------------------------------------
RT_KEYS = ("rt_plain", "rt_cent", "rt_mem", "rt_scored", "rt_multi", "rt_panel_sz")


def _rt_arrays(sib: dict[str, np.ndarray], n: int, tag: str) -> dict[str, np.ndarray]:
    missing = [k for k in RT_KEYS if k not in sib]
    if missing:
        raise ValueError(f"{tag}: missing routed keys {missing} (no k3/k4 fallback allowed); "
                         f"available={sorted(sib.keys())}")
    rt = {
        "plain": np.asarray(sib["rt_plain"], dtype=np.float64),
        "cent": np.asarray(sib["rt_cent"], dtype=np.float64),
        "mem": np.asarray(sib["rt_mem"], dtype=np.float64).ravel(),
        "scored": np.asarray(sib["rt_scored"]).ravel().astype(bool),
        "multi": np.asarray(sib["rt_multi"]).ravel().astype(bool),
        "panel_sz": np.asarray(sib["rt_panel_sz"]).ravel().astype(np.int64),
    }
    if rt["plain"].shape != (n, 3) or rt["cent"].shape != (n, 3) or rt["mem"].shape != (n,) \
            or rt["scored"].shape != (n,) or rt["multi"].shape != (n,) or rt["panel_sz"].shape != (n,):
        raise ValueError(f"{tag}: bad rt shapes plain={rt['plain'].shape} cent={rt['cent'].shape} "
                         f"mem={rt['mem'].shape} scored={rt['scored'].shape} multi={rt['multi'].shape} "
                         f"panel_sz={rt['panel_sz'].shape}, expected N={n}")
    return rt


def _rt_finite_audit(rt: dict[str, np.ndarray]) -> dict[str, Any]:
    fp, fc, fm = _finite_rows(rt["plain"]), _finite_rows(rt["cent"]), _finite_rows(rt["mem"])
    eligible = rt["scored"] & (rt["panel_sz"] >= 2) & fp & fc & fm
    return {
        "n": int(len(fp)),
        "rt_scored_n": int(rt["scored"].sum()),
        "rt_multi_n": int(rt["multi"].sum()),
        "rt_panel_ge2_and_scored_n": int((rt["scored"] & (rt["panel_sz"] >= 2)).sum()),
        "rt_plain_nonfinite_rows": int((~fp).sum()),
        "rt_cent_nonfinite_rows": int((~fc).sum()),
        "rt_mem_nonfinite_rows": int((~fm).sum()),
        "rt_strict_finite_rows": int((fp & fc & fm).sum()),
        "rt_eligible_n": int(eligible.sum()),  # scored & panel>=2 & strict-finite (pre-gate)
    }


def _standalone_metrics(sib: dict[str, np.ndarray], y_sib: np.ndarray) -> dict[str, Any]:
    """Standalone 3-class audit per regime prefix present in the sib npz."""
    out: dict[str, Any] = {}
    for p in ("k1", "k3", "k4", "rt"):
        if f"{p}_plain" not in sib:
            continue
        scored_key = f"{p}_scored"
        if scored_key not in sib:
            raise ValueError(f"standalone {p}: missing {scored_key} next to {p}_plain")
        scored = np.asarray(sib[scored_key]).ravel().astype(bool)
        heads: dict[str, Any] = {}
        for head in ("plain", "cent", "blend"):
            key = f"{p}_{head}"
            if key not in sib:
                continue
            blk = np.asarray(sib[key], dtype=np.float64)
            fin = _finite_rows(blk)
            if head == "cent":
                fin &= _finite_rows(np.asarray(sib[f"{p}_plain"], dtype=np.float64))
            if head == "blend":
                fin &= _finite_rows(np.asarray(sib[f"{p}_plain"], dtype=np.float64))
                if f"{p}_cent" in sib:
                    fin &= _finite_rows(np.asarray(sib[f"{p}_cent"], dtype=np.float64))
            m = scored & fin & (y_sib >= 0)
            rec, nll, n_c = {}, {}, {}
            if m.any():
                lp = _lsm(blk[m]); yt = y_sib[m]; pr = lp.argmax(axis=1)
                for j, lab in enumerate(F_LABELS):
                    mj = yt == j
                    if mj.any():
                        rec[lab] = _f((pr[mj] == j).mean())
                        nll[lab] = _f(-lp[mj, j].mean())
                        n_c[lab] = int(mj.sum())
            heads[head] = {
                "ba3": _f(np.mean(list(rec.values()))) if rec else None,
                "nll3": _f(np.mean([v for v in nll.values() if v is not None])) if nll else None,
                "recalls3": rec, "nlls3": nll, "n_per_class": n_c,
                "n_eval_true_flash3": int(m.sum()), "n_nonfinite_rows": int((~fin).sum()),
            }
        mem_auc = None
        if f"{p}_mem" in sib:
            mem = np.asarray(sib[f"{p}_mem"], dtype=np.float64).ravel()
            mm = scored & np.isfinite(mem)
            if mm.sum() > 0 and len(np.unique((y_sib[mm] >= 0).astype(int))) == 2:
                mem_auc = _f(roc_auc_score((y_sib[mm] >= 0).astype(np.int64), mem[mm]))
        primary = "plain" if p == "k1" else ("blend" if "blend" in heads else "plain")
        if primary not in heads:
            continue
        out[p] = {
            "primary_head": primary,
            "ba3": heads[primary]["ba3"], "nll3": heads[primary]["nll3"],
            "recalls3": heads[primary]["recalls3"],
            "mem_auc": mem_auc,
            "n_scored": int(scored.sum()),
            "heads": heads,
        }
    return out


# ---------------------------------------------------------------------------
# Dataset assembly, gates, eligibility
# ---------------------------------------------------------------------------
def _build_ds(ids: list[str], y: np.ndarray, base_lp: np.ndarray,
              rt: dict[str, np.ndarray]) -> dict[str, Any]:
    base_lp = _lsm(base_lp)
    assert base_lp.shape == (len(ids), len(LABELS)) and np.isfinite(base_lp).all(), "bad base_lp"
    y_sib = np.array([F_LABELS.index(LABELS[int(v)]) if int(v) in F_COLS else -1
                      for v in y], dtype=np.int64)
    probs = np.exp(base_lp)
    p_fam = probs[:, list(F_COLS)].sum(axis=1)
    argmax_in_f = np.isin(base_lp.argmax(axis=1), list(F_COLS))
    plain_safe = np.where(np.isfinite(rt["plain"]), rt["plain"], 0.0)
    cent_safe = np.where(np.isfinite(rt["cent"]), rt["cent"], 0.0)
    mem_safe = np.where(np.isfinite(rt["mem"]), rt["mem"], 0.0)
    eligible = (rt["scored"] & (rt["panel_sz"] >= 2)
                & _finite_rows(rt["plain"]) & _finite_rows(rt["cent"]) & _finite_rows(rt["mem"]))
    return {
        "ids": ids, "y": y.astype(np.int64), "y_sib": y_sib,
        "base_lp": base_lp, "base_F": base_lp[:, list(F_COLS)].copy(),
        "rt": rt,
        "plain_lp": _lsm(plain_safe), "cent_lp": _lsm(cent_safe),
        "mem_sigmoid": expit(np.clip(mem_safe, -20.0, 20.0)),
        "eligible": eligible,
        "gates": {
            "argmax": argmax_in_f,
            "m20": p_fam >= 0.20,
            "m50_or_argmax": argmax_in_f | (p_fam >= 0.50),
        },
    }


def _gp_gc(mode: str, x: np.ndarray) -> tuple[float, float]:
    if mode == "base":
        return 0.0, 0.0
    if mode == "convex50":
        return float(x[0]), float(x[0])
    if mode == "twin015":
        return float(x[0]), 0.15 * float(x[0])
    if mode == "free2":
        return float(x[0]), float(x[1])
    if mode == "negctrl":
        return float(x[0]), 0.0
    raise ValueError(mode)


def _alpha(mode: str, gp: float, gc: float) -> float:
    if mode == "convex50":
        return 0.5
    if mode == "free2":
        return gc / (gp + gc) if (gp + gc) > 0 else 0.0
    return 0.0


def _contrib_rows(ds: dict[str, Any], rows: np.ndarray, mode: str, gp: float, gc: float) -> np.ndarray:
    """Exact un-gated log-odds delta per row in (gamma_p, gamma_c) coordinates (division-free)."""
    if mode == "base":
        return np.zeros((len(rows), 3), dtype=np.float64)
    if mode == "negctrl":
        bf = ds["base_F"][rows]
        return gp * (bf - bf.mean(axis=1, keepdims=True))
    multi = ds["rt"]["multi"][rows][:, None]
    hp = ds["plain_lp"][rows]
    hp = hp - hp.mean(axis=1, keepdims=True)
    hc = ds["cent_lp"][rows]
    hc = hc - hc.mean(axis=1, keepdims=True)
    if mode == "twin015":
        return gp * hp + np.where(multi, gc * hc, 0.0)
    # convex50 / free2: on multi rows, (gp+gc)*((1-a)*hp + a*hc) == gp*hp + gc*hc identically;
    # on non-multi rows sib_stage uses (gp+gc)*hp (never written since panel_sz>=2 requires multi).
    return np.where(multi, gp * hp + gc * hc, (gp + gc) * hp)


def _gamma_sib(mode: str, gp: float, gc: float) -> float:
    return gp if mode in ("twin015", "negctrl") else gp + gc


def _fit_gamma(ds: dict[str, Any], fit_idx: np.ndarray, mode: str, gate: str,
               member_gate: bool, lam: float) -> tuple[float, float]:
    """Calibrate (gamma_p, gamma_c) on true-Flash3 rows of `fit_idx` only."""
    if mode == "base":
        return 0.0, 0.0
    rows = fit_idx[ds["y_sib"][fit_idx] >= 0]
    if rows.size == 0:
        raise ValueError("no true Flash3 rows in calibration fold")
    yt = ds["y_sib"][rows]
    mask = ds["eligible"][rows] & ds["gates"][gate][rows]
    base_f = ds["base_F"][rows]
    mem_f = ds["mem_sigmoid"][rows] if member_gate else np.ones(len(rows))
    classes = [c for c in range(3) if (yt == c).any()]

    def objective(x: np.ndarray) -> float:
        gp, gc = _gp_gc(mode, np.asarray(x, dtype=np.float64))
        d_raw = _contrib_rows(ds, rows, mode, gp, gc)
        contrib = np.where(mask[:, None], mem_f[:, None] * d_raw, 0.0)
        cond = _lsm(base_f + contrib)
        bal = float(np.mean([-cond[yt == c, c].mean() for c in classes]))
        return bal + 0.5 * float(lam) * (gp * gp + gc * gc)

    dim = 2 if mode == "free2" else 1
    res = minimize(objective, np.zeros(dim), method="L-BFGS-B",
                   bounds=[(0.0, 5.0)] * dim, options={"maxiter": 200})
    return _gp_gc(mode, np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 5.0))


def _apply_writeback(ds: dict[str, Any], idx: np.ndarray, mode: str, gate: str,
                     member_gate: bool, gp: float, gc: float) -> tuple[np.ndarray, int]:
    """Exact family-mass-preserving write-back on rows `idx` via sib_stage."""
    base_sub = ds["base_lp"][idx]
    g_sib = _gamma_sib(mode, gp, gc)
    if mode == "base" or g_sib <= 0.0:
        return _lsm(base_sub), 0
    rt = ds["rt"]
    masked_scored = ds["eligible"][idx] & ds["gates"][gate][idx]
    if mode == "negctrl":
        plain = base_sub[:, list(F_COLS)]
        sib_out = {
            "ids": [ds["ids"][i] for i in idx], "plain": plain, "cent": plain.copy(),
            "mem": np.zeros(len(idx)), "multi": np.zeros(len(idx), dtype=bool),
            "scored": masked_scored, "panel_sz": rt["panel_sz"][idx],
        }
        item = (sib_out, float(gp), 0.0, 0.0, False)
    else:
        sib_out = {
            "ids": [ds["ids"][i] for i in idx],
            "plain": rt["plain"][idx], "cent": rt["cent"][idx], "mem": rt["mem"][idx],
            "multi": rt["multi"][idx], "scored": masked_scored, "panel_sz": rt["panel_sz"][idx],
        }
        if mode == "twin015":
            item = (sib_out, float(gp), 0.15, None, bool(member_gate))
        else:
            item = (sib_out, float(g_sib), 0.15, float(_alpha(mode, gp, gc)), bool(member_gate))
    out, n_wr = SS.apply_multi_sibling_writeback(
        base_sub, [item], list(F_COLS),
        expected_ids=[ds["ids"][i] for i in idx],
        min_panel_size=2, write_only_argmax_in_fam=False)
    assert np.isfinite(out).all(), "non-finite write-back output"
    return out, int(n_wr)


# ---------------------------------------------------------------------------
# Metrics, flips, bootstrap (litmus parity)
# ---------------------------------------------------------------------------
def _metrics18(lp: np.ndarray, y: np.ndarray, exclude: tuple[int, ...] = ()) -> dict[str, Any]:
    lp = _lsm(lp); pred = lp.argmax(axis=1)
    present = [c for c in range(len(LABELS)) if c not in exclude and (y == c).any()]
    ba = float(np.mean([(pred[y == c] == c).mean() for c in present])) if present else 0.0
    nll = float(np.mean([-lp[y == c, c].mean() for c in present])) if present else 0.0
    rec_f = {LABELS[c]: _f((pred[y == c] == c).mean()) if (y == c).any() else None for c in F_COLS}
    return {
        "BA": _f(ba), "NLL": _f(nll), "n_classes": len(present),
        "flash3_recall": [rec_f[lab] for lab in F_LABELS],
        "flash3_recalls": rec_f,
        "gemini_31pro_recall": _f((pred[y == PRO31_COL] == PRO31_COL).mean())
        if (y == PRO31_COL).any() else None,
    }


def _flip_counts(pred0: np.ndarray, pred1: np.ndarray, y: np.ndarray) -> dict[str, int]:
    in_f0, in_f1 = np.isin(pred0, list(F_COLS)), np.isin(pred1, list(F_COLS))
    cats = {
        "in_fam": in_f0 & in_f1,
        "outside_to_F": (~in_f0) & in_f1,
        "F_to_outside": in_f0 & (~in_f1),
    }
    out: dict[str, int] = {}
    for k, m in cats.items():
        out[f"{k}_fixes"] = int((m & (pred0 != y) & (pred1 == y)).sum())
        out[f"{k}_breaks"] = int((m & (pred0 == y) & (pred1 != y)).sum())
    out["total_fixes"] = int(((pred0 != y) & (pred1 == y)).sum())
    out["total_breaks"] = int(((pred0 == y) & (pred1 != y)).sum())
    out["total_flips"] = int((pred0 != pred1).sum())
    return out


def _make_bootstrap_weights(prompts: np.ndarray, n_boot: int = N_BOOT,
                            seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray]:
    _, p_code = np.unique(prompts, return_inverse=True)
    n_p = int(p_code.max()) + 1
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n_p), dtype=np.float64)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, n_p, size=n_p), minlength=n_p)
    return p_code.astype(np.int64), W


def _paired_bootstrap(lp_cand: np.ndarray, lp_base: np.ndarray, y: np.ndarray,
                      p_code: np.ndarray, W: np.ndarray) -> dict[str, Any]:
    n_p, K = W.shape[1], len(LABELS)
    lp1, lp0 = _lsm(lp_cand), _lsm(lp_base)
    hit1 = (lp1.argmax(axis=1) == y).astype(np.float64)
    hit0 = (lp0.argmax(axis=1) == y).astype(np.float64)
    nll1 = -lp1[np.arange(len(y)), y]
    nll0 = -lp0[np.arange(len(y)), y]
    cnt = np.zeros((n_p, K)); h1 = np.zeros((n_p, K)); h0 = np.zeros((n_p, K))
    l1 = np.zeros((n_p, K)); l0 = np.zeros((n_p, K))
    np.add.at(cnt, (p_code, y), 1.0); np.add.at(h1, (p_code, y), hit1)
    np.add.at(h0, (p_code, y), hit0); np.add.at(l1, (p_code, y), nll1); np.add.at(l0, (p_code, y), nll0)
    N_bc = W @ cnt
    pres = N_bc > 0.0
    denom = np.where(pres, N_bc, 1.0)
    n_pres = np.maximum(pres.sum(axis=1), 1)
    ba1 = np.where(pres, (W @ h1) / denom, 0.0).sum(axis=1) / n_pres
    ba0 = np.where(pres, (W @ h0) / denom, 0.0).sum(axis=1) / n_pres
    nl1 = np.where(pres, (W @ l1) / denom, 0.0).sum(axis=1) / n_pres
    nl0 = np.where(pres, (W @ l0) / denom, 0.0).sum(axis=1) / n_pres
    dba, dnll = ba1 - ba0, nl1 - nl0
    return {
        "dBA": _f(dba.mean()), "P_dBA_gt_0": _f((dba > 0).mean()),
        "dBA_ci95": [_f(np.percentile(dba, 2.5)), _f(np.percentile(dba, 97.5))],
        "dNLL": _f(dnll.mean()), "P_dNLL_lt_0": _f((dnll < 0).mean()),
        "dNLL_ci95": [_f(np.percentile(dnll, 2.5)), _f(np.percentile(dnll, 97.5))],
        "n_boot": int(W.shape[0]),
    }


# ---------------------------------------------------------------------------
# Stage-7 Soft-DP (direct injective_dp; mirrors KS._apply_soft_dp_decode)
# ---------------------------------------------------------------------------
def _groups_to_rows(groups: np.ndarray) -> list[list[int]]:
    buckets: dict[int, list[int]] = {}
    for i, g in enumerate(np.asarray(groups, dtype=np.int64).tolist()):
        buckets.setdefault(int(g), []).append(i)
    return list(buckets.values())


def _pigeonhole_risk(lp_group: np.ndarray) -> float:
    k = int(lp_group.shape[0])
    if k < 6:
        return 0.0
    probs = np.exp(_lsm(lp_group))
    r_max = 0.0
    for cols in _FAM_ATLAS_COLS:
        need = len(cols) + 2
        if k < need:
            continue
        top = np.sort(probs[:, list(cols)].sum(axis=1))[::-1][:need]
        r_max = max(r_max, 1.0 - float(np.sum(1.0 - top)))
    return float(np.clip(r_max, 0.0, 1.0))


def _stage7_soft_dp(lp: np.ndarray, rows_list: list[list[int]]) -> np.ndarray:
    """Production Soft-DP decode at T=1, rho_d=1, group_stab=None (litmus parity)."""
    out = _lsm(lp).copy()
    r_list = [_pigeonhole_risk(out[r]) if len(r) >= DP_MIN_GROUP else 0.0 for r in rows_list]
    clean_rows = sum(len(r) for r, rg in zip(rows_list, r_list)
                     if len(r) >= DP_MIN_GROUP and rg <= 0.5)
    cov_scale = min(1.0, (clean_rows / max(len(out), 1) / 0.45) ** 2) if clean_rows else 0.0
    if cov_scale <= 1e-4 or clean_rows == 0:
        return out
    em_rows: list[list[int]] = []
    clean_pos: dict[int, int] = {}
    for gi, (rows, rg) in enumerate(zip(rows_list, r_list)):
        if len(rows) >= DP_MIN_GROUP and rg > 0.5:
            em_rows.extend([[int(i)] for i in rows])
        else:
            clean_pos[gi] = len(em_rows)
            em_rows.append(rows)
    unary = [_lsm(out[r] / DP_TEMP) for r in em_rows]
    res = IDP.soft_em_injective_ba_decode(
        unary, kappa=DP_KAPPA, rho=DP_RHO, min_group_size=DP_MIN_GROUP)
    if not isinstance(res, dict) or res.get("ba_logprobs") is None:
        raise RuntimeError("soft_em_injective_ba_decode failed (no ba_logprobs)")
    ba_probs = [np.exp(np.asarray(x, dtype=np.float64)) for x in res["ba_logprobs"]]
    for gi, (rows, rg) in enumerate(zip(rows_list, r_list)):
        if len(rows) < DP_MIN_GROUP or rg > 0.5 or gi not in clean_pos:
            continue
        epos = clean_pos[gi]
        lam_k = DP_LAM_LO if len(rows) <= 4 else min(DP_LAM_HI, DP_LAM_LO + 0.05 * (len(rows) - 4))
        lam_eff = lam_k * cov_scale * (1.0 - rg)
        if lam_eff <= 1e-6:
            continue
        ba_arr = ba_probs[epos]
        if lam_eff != 1.0:
            delta = _lsm(np.log(np.clip(ba_arr, 1e-300, None))) - unary[epos]
            cand = np.exp(_lsm(out[rows] + lam_eff * delta))
        else:
            cand = ba_arr
        out[rows] = _lsm(np.log(np.clip(cand, 1e-300, None)))  # rho_d = 1.0
    assert np.isfinite(out).all(), "non-finite Soft-DP output"
    return out


def _load_emb_aligned(path: Path, ids: list[str]) -> np.ndarray:
    z = _load_npz(path)
    key = next((k for k in ("emb_fp16", "embeds", "emb") if k in z), None)
    if key is None or "ids" not in z:
        raise ValueError(f"{path}: need emb_fp16/embeds + ids, got {sorted(z.keys())}")
    pos = {eid: i for i, eid in enumerate(_decode_ids(z["ids"]))}
    E = np.asarray(z[key], dtype=np.float32)[[pos[t] for t in ids]]
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)


def _hyb75_me_groups(soup_p: Path, base_p: Path, ids: list[str]) -> np.ndarray:
    es, eb = _load_emb_aligned(soup_p, ids), _load_emb_aligned(base_p, ids)
    S = (0.75 * (es @ es.T) + 0.25 * (eb @ eb.T)).astype(np.float32)
    return capped_agglo(S, cap=18, thr=0.78, min_edge=0.62)


def _load_groups(base_npz: dict[str, np.ndarray], base_path: Path, ids: list[str],
                 kind: str) -> tuple[np.ndarray | None, str | None]:
    """hyb75_me78_62 groups: g_me78 key, else embeddings beside the base npz."""
    for k in ("g_me78", "g_hyb75_me", "groups"):
        if k in base_npz and np.asarray(base_npz[k]).size == len(ids):
            return np.asarray(base_npz[k], dtype=np.int64).ravel(), f"{base_path.name}:{k}"
    d = base_path.parent
    if kind == "train":
        soup_p, base_p = d / "train_q8_soup50_emb_fp16.npz", d / "train_q8_base_emb_fp16.npz"
    else:
        soup_p, base_p = d / "vault_q8_soup50_emb_fp16.npz", d / "vault_q8_base_emb_fp16.npz"
    if soup_p.is_file() and base_p.is_file():
        return _hyb75_me_groups(soup_p, base_p, ids), \
            f"hyb75_me78_62 computed from {soup_p.name}+{base_p.name}"
    blind = d / "vault_blind_groups.npy"
    if kind == "vault" and blind.is_file():
        g = np.load(blind)
        if g.size == len(ids):
            return g.astype(np.int64).ravel(), f"{blind.name} (parquet order)"
    return None, None


def _pick_base_key(z: dict[str, np.ndarray], prefs: tuple[str, ...], tag: str) -> tuple[str, np.ndarray]:
    for k in prefs:
        if k in z:
            return k, np.asarray(z[k], dtype=np.float64)
    raise ValueError(f"{tag}: none of {prefs} in base npz (keys={sorted(z.keys())})")


def _gamma_stats(folds_gamma: list[tuple[float, float]]) -> dict[str, Any]:
    gp = np.array([g[0] for g in folds_gamma]); gc = np.array([g[1] for g in folds_gamma])
    eff = gp + gc
    alp = np.where(eff > 0, gc / np.maximum(eff, 1e-300), 0.0)
    def ms(a: np.ndarray) -> dict[str, float | None]:
        return {"mean": _f(a.mean()), "std": _f(a.std()), "folds": [_f(v) for v in a]}
    return {"gamma_p": ms(gp), "gamma_c": ms(gc), "gamma_eff": ms(eff), "alpha": ms(alp)}


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-sib-npz", required=True, help="path to oof_train_sib_flash3.npz")
    ap.add_argument("--vault-sib-npz", default=None, help="optional oof_vault_sib_flash3.npz")
    ap.add_argument("--train-csv", default="/Users/zhaohuaxiang/ccjjllt/name_that_llm/data/train.csv")
    ap.add_argument("--train-base-npz", default="/tmp/v60_vault_bicl_up/train_6r_reflm_oof.npz")
    ap.add_argument("--vault-parquet", default="/tmp/vault_2700/validation_vault_2700.parquet")
    ap.add_argument("--vault-base-npz", default="/tmp/v60_vault_bicl_up/v60_best_vault_lp.npz")
    ap.add_argument("--out-json", required=True, help="path to write structured JSON report")
    ap.add_argument("--l2-lambda", type=float, default=0.01,
                    help="L2 coefficient in (gamma_p,gamma_c) space: 0.5*lam*(gp^2+gc^2)")
    args = ap.parse_args()
    t0 = time.time()
    lam = float(args.l2_lambda)

    # ---- official train -------------------------------------------------
    tr = pd.read_csv(args.train_csv, dtype={"id": str, "prompt_id": str, "model": str},
                     keep_default_na=False)
    train_ids = tr["id"].astype(str).tolist()
    y_tr = np.array([IDX[m] for m in tr["model"].astype(str)], dtype=np.int64)
    prompts_tr = tr["prompt_id"].astype(str).to_numpy()
    N = len(train_ids)

    sib_tr = _load_npz(args.train_sib_npz)
    _assert_ids_equal(_decode_ids(sib_tr["ids"]), train_ids, "train sib")
    rt_tr = _rt_arrays(sib_tr, N, "train sib")
    y_sib_tr = np.array([F_LABELS.index(LABELS[int(v)]) if int(v) in F_COLS else -1
                         for v in y_tr], dtype=np.int64)
    if "y_sib" in sib_tr and not np.array_equal(np.asarray(sib_tr["y_sib"]).ravel(), y_sib_tr):
        raise ValueError("train sib y_sib disagrees with train.csv labels")
    finite_tr = _rt_finite_audit(rt_tr)
    base_tr_npz = _load_npz(args.train_base_npz)
    _assert_ids_equal(_decode_ids(base_tr_npz["ids"]), train_ids, "train base")
    train_base_key, base_tr_raw = _pick_base_key(
        base_tr_npz, ("u_6r_reflm", "best_pre_lp", "lp", "u"), "train base")
    ds_tr = _build_ds(train_ids, y_tr, base_tr_raw, rt_tr)
    groups_tr, groups_tr_src = _load_groups(base_tr_npz, Path(args.train_base_npz), train_ids, "train")
    if groups_tr is None:
        raise FileNotFoundError(
            "train hyb75_me78_62 groups unavailable: no g_me78 key and no "
            "train_q8_*_emb_fp16.npz beside --train-base-npz")
    rows_tr = _groups_to_rows(groups_tr)
    _log(f"[train] N={N} base_key={train_base_key} groups={groups_tr_src} "
         f"n_groups={len(rows_tr)} eligible={int(ds_tr['eligible'].sum())}")
    standalone_tr = _standalone_metrics(sib_tr, y_sib_tr)
    for p, s in standalone_tr.items():
        _log(f"[standalone train {p}] head={s['primary_head']} BA3={s['ba3']} "
             f"NLL3={s['nll3']} memAUC={s['mem_auc']} n_scored={s['n_scored']}")

    folds5 = list(StratifiedGroupKFold(n_splits=5).split(np.arange(N), y_tr, prompts_tr))
    p_code, W_boot = _make_bootstrap_weights(prompts_tr)

    # ---- 12 candidates: strict 5-fold OOF -------------------------------
    candidates: dict[str, Any] = {}
    base_post_lp: np.ndarray | None = None
    base_pred = ds_tr["base_lp"].argmax(axis=1)
    for name, mode, gate, member_gate in CANDIDATES:
        oof = ds_tr["base_lp"].copy()
        folds_gamma: list[tuple[float, float]] = []
        n_written = 0
        for fi, (tr_i, va_i) in enumerate(folds5):
            gp, gc = _fit_gamma(ds_tr, np.asarray(tr_i), mode, gate, member_gate, lam)
            folds_gamma.append((gp, gc))
            lp_va, n_wr = _apply_writeback(ds_tr, np.asarray(va_i), mode, gate, member_gate, gp, gc)
            oof[np.asarray(va_i)] = lp_va
            n_written += n_wr
        assert np.isfinite(oof).all(), f"{name}: non-finite OOF"
        pre = _metrics18(oof, y_tr)
        pre.update(_flip_counts(base_pred, oof.argmax(axis=1), y_tr))
        pre["n_written"] = int(n_written)
        _log(f"[{name}] gamma_p={folds_gamma} n_written={n_written} "
             f"preDP BA={pre['BA']} NLL={pre['NLL']} (DP running...)")
        post_lp = _stage7_soft_dp(oof, rows_tr)
        post = _metrics18(post_lp, y_tr)
        entry: dict[str, Any] = {
            "mode": mode, "gate": gate, "member_gate": bool(member_gate),
            "gamma_folds": [{"fold": i, "gamma_p": _f(gp), "gamma_c": _f(gc),
                             "gamma_eff": _f(gp + gc),
                             "alpha": _f(gc / (gp + gc)) if (gp + gc) > 0 else 0.0}
                            for i, (gp, gc) in enumerate(folds_gamma)],
            "gamma_stats": _gamma_stats(folds_gamma),
            "n_written": int(n_written),
            "pre_dp": pre, "post_dp": post,
        }
        if name == "00_base":
            base_post_lp = post_lp
            entry["post_dp"]["bootstrap_vs_00_base"] = _paired_bootstrap(
                post_lp, post_lp, y_tr, p_code, W_boot)
        else:
            entry["post_dp"]["bootstrap_vs_00_base"] = _paired_bootstrap(
                post_lp, base_post_lp, y_tr, p_code, W_boot)  # type: ignore[arg-type]
        b = entry["post_dp"]["bootstrap_vs_00_base"]
        _log(f"[{name}] postDP BA={post['BA']} NLL={post['NLL']} "
             f"dBA={b['dBA']} P(dBA>0)={b['P_dBA_gt_0']} dNLL={b['dNLL']} P(dNLL<0)={b['P_dNLL_lt_0']}")
        candidates[name] = entry

    # ---- one-shot zero-tuning vault transfer ----------------------------
    vault_block: dict[str, Any] | None = None
    standalone_va: dict[str, Any] | None = None
    finite_va: dict[str, Any] | None = None
    vault_base_key: str | None = None
    vault_groups_src: str | None = None
    vault_n: int | None = None
    if args.vault_sib_npz:
        vdf = pd.read_parquet(args.vault_parquet)
        vault_ids = vdf["id"].astype(str).tolist()
        vault_n = len(vault_ids)
        y_va = np.array([IDX[m] for m in vdf["model"].astype(str)], dtype=np.int64)
        sib_va = _load_npz(args.vault_sib_npz)
        _assert_ids_equal(_decode_ids(sib_va["ids"]), vault_ids, "vault sib")
        rt_va = _rt_arrays(sib_va, len(vault_ids), "vault sib")
        y_sib_va = np.array([F_LABELS.index(LABELS[int(v)]) if int(v) in F_COLS else -1
                             for v in y_va], dtype=np.int64)
        if "y_sib" in sib_va and not np.array_equal(np.asarray(sib_va["y_sib"]).ravel(), y_sib_va):
            raise ValueError("vault sib y_sib disagrees with vault parquet labels")
        finite_va = _rt_finite_audit(rt_va)
        base_va_npz = _load_npz(args.vault_base_npz)
        _assert_ids_equal(_decode_ids(base_va_npz["ids"]), vault_ids, "vault base")
        vault_base_key, base_va_raw = _pick_base_key(
            base_va_npz, ("best_pre_lp", "u_6r_reflm", "lp", "u"), "vault base")
        ds_va = _build_ds(vault_ids, y_va, base_va_raw, rt_va)
        standalone_va = _standalone_metrics(sib_va, y_sib_va)
        for p, s in standalone_va.items():
            _log(f"[standalone vault {p}] head={s['primary_head']} BA3={s['ba3']} "
                 f"NLL3={s['nll3']} memAUC={s['mem_auc']} n_scored={s['n_scored']}")
        groups_va, vault_groups_src = _load_groups(
            base_va_npz, Path(args.vault_base_npz), vault_ids, "vault")
        rows_va = _groups_to_rows(groups_va) if groups_va is not None else None
        _log(f"[vault] N={len(vault_ids)} base_key={vault_base_key} groups={vault_groups_src}")
        all_idx = np.arange(N)
        vault_cands: dict[str, Any] = {}
        vault_base_pred = ds_va["base_lp"].argmax(axis=1)
        for name, mode, gate, member_gate in CANDIDATES:
            gp, gc = _fit_gamma(ds_tr, all_idx, mode, gate, member_gate, lam)  # pooled train fit
            lp_va, n_wr = _apply_writeback(
                ds_va, np.arange(len(vault_ids)), mode, gate, member_gate, gp, gc)

            def _va_metrics(lp_in: np.ndarray, include_flips: bool = False) -> dict[str, Any]:
                m = _metrics18(lp_in, y_va)
                m17 = _metrics18(lp_in, y_va, exclude=(QWEN_COL,))
                out_m = {
                    "BA17": m17["BA"], "NLL17": m17["NLL"],
                    "BA18": m["BA"], "NLL18": m["NLL"],
                    "flash3_recall": m["flash3_recall"], "flash3_recalls": m["flash3_recalls"],
                    "gemini_31pro_recall": m["gemini_31pro_recall"],
                }
                if include_flips:
                    out_m.update(_flip_counts(vault_base_pred, _lsm(lp_in).argmax(axis=1), y_va))
                return out_m

            entry_va: dict[str, Any] = {
                "mode": mode, "gate": gate, "member_gate": bool(member_gate),
                "gamma_p": _f(gp), "gamma_c": _f(gc), "gamma_eff": _f(gp + gc),
                "alpha": _f(gc / (gp + gc)) if (gp + gc) > 0 else 0.0,
                "n_written": int(n_wr),
                "pre_dp": _va_metrics(lp_va, include_flips=True),
                "post_dp": None,
            }
            if rows_va is not None:
                entry_va["post_dp"] = _va_metrics(_stage7_soft_dp(lp_va, rows_va))
            _log(f"[vault {name}] gp={gp:.4f} gc={gc:.4f} n_written={n_wr} "
                 f"preDP BA17={entry_va['pre_dp']['BA17']} BA18={entry_va['pre_dp']['BA18']}"
                 + (f" postDP BA17={entry_va['post_dp']['BA17']}" if entry_va["post_dp"] else " postDP=n/a"))
            vault_cands[name] = entry_va
        vault_block = {
            "note": "one-shot zero-tuning: (gamma_p,gamma_c) refit pooled on ALL official "
                    "train.csv rows; ZERO vault labels used in fitting; applied to vault best_pre_lp",
            "vault_base_key": vault_base_key,
            "groups_source": vault_groups_src,
            "candidates": vault_cands,
        }

    report = {
        "meta": {
            "script": "scripts/audit_sib_flash3_offline.py",
            "train_csv": str(args.train_csv),
            "train_sib_npz": str(args.train_sib_npz),
            "train_base_npz": str(args.train_base_npz),
            "train_base_key": train_base_key,
            "train_groups_source": groups_tr_src,
            "vault_sib_npz": str(args.vault_sib_npz) if args.vault_sib_npz else None,
            "vault_parquet": str(args.vault_parquet) if args.vault_sib_npz else None,
            "vault_base_npz": str(args.vault_base_npz) if args.vault_sib_npz else None,
            "vault_base_key": vault_base_key,
            "n_train": int(N),
            "n_vault": vault_n,
            "l2_lambda": lam,
            "l2_formula": "balanced conditional NLL + 0.5*l2_lambda*(gamma_p^2+gamma_c^2), "
                          "bounds [0,5] per gamma in actual (gamma_p,gamma_c) space",
            "cv": "StratifiedGroupKFold(5).split(arange(N), y, prompt_id), no shuffle (litmus parity)",
            "dp": {"impl": "ntllm.injective_dp.soft_em_injective_ba_decode; Stage-7 decode "
                           "mirroring kaggle_submit_v1._apply_soft_dp_decode (pigeonhole "
                           "guard/coverage/lam ramp, group_stab=None)",
                   "groups": "hyb75_me78_62 from g_me78 (cap=18, thr=0.78, min_edge=0.62)",
                   "rho": DP_RHO, "kappa": DP_KAPPA, "min_group_size": DP_MIN_GROUP,
                   "lam_low": DP_LAM_LO, "lam_high": DP_LAM_HI, "T": DP_TEMP, "rho_d": DP_RHO_D},
            "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "unit": "prompt_id",
                          "reference": "00_base post-DP"},
            "flip_definitions": "by pred transition vs frozen base: in_fam pred0,pred1 in F; "
                                "outside_to_F pred0 not in F -> pred1 in F; F_to_outside "
                                "pred0 in F -> pred1 not in F; fixes wrong->correct, "
                                "breaks correct->wrong within each category",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "standalone_train_sib": standalone_tr,
        "standalone_vault_sib": standalone_va,
        "finite_audit": {"train": finite_tr, "vault": finite_va},
        "candidates": candidates,
        "vault_transfer": vault_block,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"[done] wrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
