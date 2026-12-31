"""0-GPU parallelized offline audit of Wave-4 `sib_gpt56` (Phi-4 14B, cols 12/13/14).

Evaluates `sib_gpt56` (`gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`) across:
  1. Standalone zero-exposure 3-class BA/NLL + memAUC on official `train.csv` & read-only Vault.
  2. Official `train.csv` prompt-grouped 5-fold CV (`StratifiedGroupKFold(5)`) with exact
     family-mass-preserving write-back (`ntllm.sib_stage.apply_multi_sibling_writeback`)
     and exact production Stage-7 Soft-DP (`hyb75_me78_62`, rho=0.05) + 2000x paired prompt
     bootstrap on BOTH:
       - `u_6r_reflm` (`v59_6r + 5-LM`, apples-to-apples vs `sib_flash3`)
       - `base_plus_own2v2_4head` (`v59_6r + 5-LM + own_g4_v2 + own_phi4_v1` 5-fold OOF)
  3. One-shot ZERO-TUNING read-only Vault transfer (gammas fitted pooled on ALL official
     train rows, zero vault labels used) onto BOTH:
       - `v60` (`v59 + 4xPublic BiCL + 5-LM`, postDP BA17=0.79412)
       - `v60 + 15% Own2_v2` (new frontier, postDP BA17=0.80039)
  4. Strict safety checks: `11_base_sharpen_negctrl`, `gpt-5.5` & `gpt-6-astra` recall,
     and `in_fam / outside_to_F / F_to_outside` flip accounting.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _e in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_e, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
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
C = len(LABELS)
QWEN_COL = IDX["qwen3.8-max"]
G56_COLS = tuple(SS.SIBLING_SPECS["sib_gpt56"]["full_cols"])  # (12, 13, 14)
G56_LABELS = [LABELS[c] for c in G56_COLS]
GPT55_COL = IDX["gpt-5.5"]
ASTRA_COL = IDX["gpt-6-astra"]
FAMILIES = {
    "Claude": [0, 1, 2, 3, 4],
    "Gemini": [5, 6, 7, 8],
    "GLM": [9, 10],
    "GPT": [11, 12, 13, 14, 15],
    "Kimi": [16],
    "Qwen": [17],
}
_FAM_ATLAS_COLS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (11, 12, 13, 14, 15))
DP_RHO, DP_KAPPA, DP_MIN_GROUP = 0.05, 400.0, 3
DP_TEMP, DP_LAM_LO, DP_LAM_HI = 1.0, 0.50, 0.80
N_BOOT, BOOT_SEED = 2000, 42

# Pre-registered candidates (strict argmax_in_F default for GPT56 per audit + m50 probe + negctrl)
CANDIDATES: list[tuple[str, str, str, bool]] = [
    ("01_convex50_arg", "convex50", "argmax", False),
    ("02_convex50_mem_arg", "convex50", "argmax", True),
    ("03_twin015_arg", "twin015", "argmax", False),
    ("04_twin015_mem_arg", "twin015", "argmax", True),
    ("05_free2_arg", "free2", "argmax", False),
    ("06_free2_mem_arg", "free2", "argmax", True),
    ("09_convex50_m50", "convex50", "m50_or_argmax", False),
    ("11_base_sharpen_negctrl", "negctrl", "argmax", False),
]


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _decode_ids(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in np.asarray(arr).tolist()]


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _align(npz: dict[str, np.ndarray], target_ids: list[str], tag: str) -> dict[str, np.ndarray]:
    got = _decode_ids(npz["ids"])
    if got == target_ids:
        return npz
    im = {eid: i for i, eid in enumerate(got)}
    if len(im) != len(got) or any(eid not in im for eid in target_ids):
        raise ValueError(f"{tag}: cannot align IDs ({len(got)} vs {len(target_ids)})")
    ord_i = np.array([im[eid] for eid in target_ids], dtype=np.int64)
    return {
        k: (v[ord_i] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(got) else v)
        for k, v in npz.items()
    }


def _head_blend(plain: np.ndarray, cent: np.ndarray, multi: np.ndarray, mode: str = "convex50") -> np.ndarray:
    p, c = _lsm(plain), _lsm(cent)
    m = np.asarray(multi, dtype=bool)[:, None]
    if mode == "convex50":
        return _lsm(np.where(m, 0.5 * p + 0.5 * c, p))
    if mode == "blend015":
        return _lsm(p + 0.15 * np.where(m, c, 0.0))
    return p


def _metrics18(lp: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    lp = _lsm(lp)
    pred = lp.argmax(axis=1)
    recs, nlls, per_cls = [], [], {}
    for c in range(C):
        mc = y == c
        if mc.any():
            r = float((pred[mc] == c).mean())
            nl = float(-lp[mc, c].mean())
            recs.append((c, r))
            nlls.append((c, nl))
            per_cls[LABELS[c]] = round(r, 4)
    return {
        "ba18": round(float(np.mean([r for _, r in recs])), 5),
        "nll18": round(float(np.mean([nl for _, nl in nlls])), 5),
        "ba17": round(float(np.mean([r for c, r in recs if c != QWEN_COL])), 5),
        "nll17": round(float(np.mean([nl for c, nl in nlls if c != QWEN_COL])), 5),
        "fam_ba": {fn: round(float(np.mean([r for c, r in recs if c in cols])), 4) for fn, cols in FAMILIES.items()},
        "gpt55": per_cls.get("gpt-5.5"),
        "luna": per_cls.get("gpt-5.6-luna"),
        "sol": per_cls.get("gpt-5.6-sol"),
        "terra": per_cls.get("gpt-5.6-terra"),
        "astra": per_cls.get("gpt-6-astra"),
    }


def _flip_counts(lp0: np.ndarray, lp1: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p0 = _lsm(lp0).argmax(axis=1)
    p1 = _lsm(lp1).argmax(axis=1)
    in0 = np.isin(p0, list(G56_COLS))
    in1 = np.isin(p1, list(G56_COLS))
    chg = p0 != p1
    out = {}
    for name, m in [
        ("in_fam", chg & in0 & in1),
        ("outside_to_F", chg & (~in0) & in1),
        ("F_to_outside", chg & in0 & (~in1)),
    ]:
        fixes = int((m & (p0 != y) & (p1 == y)).sum())
        breaks = int((m & (p0 == y) & (p1 != y)).sum())
        out[name] = {"total": int(m.sum()), "fixes": fixes, "breaks": breaks, "net": fixes - breaks}
    return out


def _standalone_sib(sib: dict[str, np.ndarray], y: np.ndarray) -> dict[str, Any]:
    y_sib = np.array([list(G56_COLS).index(int(v)) if int(v) in G56_COLS else -1 for v in y], dtype=np.int64)
    res: dict[str, Any] = {}
    for pfx in ("k1", "k3", "k4", "rt"):
        if f"{pfx}_plain" not in sib or f"{pfx}_scored" not in sib:
            continue
        sc = np.asarray(sib[f"{pfx}_scored"], dtype=bool)
        heads: dict[str, Any] = {}
        for hm in ("plain", "cent", "blend", "convex50"):
            if hm == "convex50":
                if f"{pfx}_cent" not in sib:
                    continue
                multi = np.asarray(sib.get(f"{pfx}_multi", np.ones(len(y), dtype=bool)), dtype=bool)
                blk = _head_blend(sib[f"{pfx}_plain"], sib[f"{pfx}_cent"], multi, mode="convex50")
            else:
                if f"{pfx}_{hm}" not in sib:
                    continue
                blk = _lsm(sib[f"{pfx}_{hm}"])
            m = sc & (y_sib >= 0) & np.isfinite(blk).all(axis=1)
            if not m.any():
                continue
            pr = blk[m].argmax(axis=1)
            yt = y_sib[m]
            recs = [float((pr[yt == j] == j).mean()) for j in range(3) if (yt == j).any()]
            nlls = [float(-blk[m][yt == j, j].mean()) for j in range(3) if (yt == j).any()]
            heads[hm] = {
                "ba3": round(float(np.mean(recs)), 5),
                "nll3": round(float(np.mean(nlls)), 5),
                "per_cls": [round(x, 4) for x in recs],
                "n_tgt": int(m.sum()),
            }
        mem_auc = None
        if f"{pfx}_mem" in sib:
            mem = np.asarray(sib[f"{pfx}_mem"], dtype=np.float64)
            mm = sc & np.isfinite(mem)
            if mm.any() and len(np.unique((y_sib[mm] >= 0).astype(int))) == 2:
                mem_auc = round(float(roc_auc_score((y_sib[mm] >= 0).astype(int), mem[mm])), 4)
        res[pfx] = {"n_scored": int(sc.sum()), "mem_auc": mem_auc, "heads": heads}
    return res


def _build_hyb75_me_groups(soup_npz: str | Path, base_npz: str | Path, target_ids: list[str]) -> np.ndarray:
    def _norm(p: str | Path) -> np.ndarray:
        z = _align(_load_npz(p), target_ids, str(p))
        E = np.asarray(z["emb_fp16"], dtype=np.float32)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    es, eb = _norm(soup_npz), _norm(base_npz)
    return capped_agglo(0.75 * (es @ es.T) + 0.25 * (eb @ eb.T), cap=18, thr=0.78, min_edge=0.62)


def _apply_prod_soft_dp(lp: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = _lsm(lp).copy()
    n = len(out)
    by_g: dict[int, list[int]] = {}
    for i, g in enumerate(np.asarray(groups, dtype=np.int64).tolist()):
        by_g.setdefault(int(g), []).append(i)
    rows_list = [by_g[g] for g in sorted(by_g)]
    p_u = np.exp(out)
    r_list: list[float] = []
    for rr in rows_list:
        if len(rr) < DP_MIN_GROUP:
            r_list.append(0.0)
            continue
        r_g = 0.0
        for fcols in _FAM_ATLAS_COLS:
            f_cap = len(fcols) + 2
            if len(rr) >= f_cap:
                pf = np.sort(p_u[rr][:, list(fcols)].sum(axis=1))[::-1]
                r_f = max(0.0, 1.0 - float((1.0 - pf[:f_cap]).sum()))
                if r_f > r_g:
                    r_g = r_f
        r_list.append(r_g)
    clean_rows = sum(len(r) for r, rg in zip(rows_list, r_list) if len(r) >= DP_MIN_GROUP and rg <= 0.5)
    cov_scale = min(1.0, (clean_rows / max(n, 1) / 0.45) ** 2) if clean_rows else 0.0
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
    res = IDP.soft_em_injective_ba_decode(unary, kappa=DP_KAPPA, rho=DP_RHO, min_group_size=DP_MIN_GROUP)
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
        delta = _lsm(np.log(np.clip(ba_arr, 1e-300, None))) - unary[epos]
        out[rows] = _lsm(out[rows] + lam_eff * delta)
    return out


def _dp_worker(job: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, float]:
    key, lp, groups = job
    t1 = time.time()
    return key, _apply_prod_soft_dp(lp, groups), time.time() - t1


def _run_dp_batch(jobs: dict[str, tuple[np.ndarray, np.ndarray]], max_workers: int = 6) -> dict[str, np.ndarray]:
    t0 = time.time()
    items = [(k, lp, grp) for k, (lp, grp) in jobs.items()]
    print(f"  [DP-BATCH] launching {len(items)} exact Soft-DP jobs across {min(max_workers, len(items))} workers...", flush=True)
    res: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        for k, dp_lp, dt in ex.map(_dp_worker, items):
            res[k] = dp_lp
            print(f"    [DP DONE] {k} ({dt:.1f}s)", flush=True)
    print(f"  [DP-BATCH DONE] {len(items)} jobs in {time.time()-t0:.1f}s wall", flush=True)
    return res


def _paired_prompt_bootstrap(lp0: np.ndarray, lp1: np.ndarray, y: np.ndarray, prompts: np.ndarray, *, exclude_qwen: bool = False) -> dict[str, Any]:
    u0, u1 = _lsm(lp0), _lsm(lp1)
    p0, p1 = u0.argmax(axis=1), u1.argmax(axis=1)
    nll0, nll1 = -u0[np.arange(len(y)), y], -u1[np.arange(len(y)), y]
    uniq_p, p_inv = np.unique(prompts, return_inverse=True)
    n_p = len(uniq_p)
    use_cols = [c for c in range(C) if not (exclude_qwen and c == QWEN_COL)]
    col_map = {c: j for j, c in enumerate(use_cols)}
    n_c = len(use_cols)
    cnt = np.zeros((n_p, n_c)); cor0 = np.zeros((n_p, n_c)); cor1 = np.zeros((n_p, n_c))
    nl0 = np.zeros((n_p, n_c)); nl1 = np.zeros((n_p, n_c))
    for i in range(len(y)):
        ci = int(y[i])
        if ci not in col_map:
            continue
        pi, j = int(p_inv[i]), col_map[ci]
        cnt[pi, j] += 1.0; cor0[pi, j] += float(p0[i] == ci); cor1[pi, j] += float(p1[i] == ci)
        nl0[pi, j] += float(nll0[i]); nl1[pi, j] += float(nll1[i])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_p, size=(N_BOOT, n_p))
    dba = np.empty(N_BOOT); dnll = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = draws[b]
        sc = cnt[idx].sum(axis=0); ok = sc > 0
        dba[b] = (cor1[idx].sum(axis=0)[ok] / sc[ok]).mean() - (cor0[idx].sum(axis=0)[ok] / sc[ok]).mean()
        dnll[b] = (nl1[idx].sum(axis=0)[ok] / sc[ok]).mean() - (nl0[idx].sum(axis=0)[ok] / sc[ok]).mean()
    return {
        "dBA_mean": round(float(dba.mean()), 5),
        "dBA_ci95": [round(float(np.quantile(dba, 0.025)), 5), round(float(np.quantile(dba, 0.975)), 5)],
        "P_dBA_gt0": round(float((dba > 0).mean()), 4),
        "dNLL_mean": round(float(dnll.mean()), 5),
        "P_dNLL_lt0": round(float((dnll < 0).mean()), 4),
    }


def _fit_nonneg_linpool(channels: list[np.ndarray], y: np.ndarray, *, l2: float = 1e-2) -> np.ndarray:
    K = len(channels)
    cls_cnt = np.bincount(y, minlength=C).astype(np.float64)
    rw = np.where(cls_cnt[y] > 0, 1.0 / np.maximum(cls_cnt[y], 1.0), 0.0)
    rw /= rw.sum()
    X = np.stack([_lsm(ch) for ch in channels], axis=0)
    ar = np.arange(len(y))
    def _lg(w):
        lp = _lsm(np.tensordot(w, X, axes=(0, 0)))
        loss = -float((rw * lp[ar, y]).sum()) + 0.5 * l2 * float((w[0] - 1.0) ** 2 + (w[1:] ** 2).sum())
        diff = np.exp(lp); diff[ar, y] -= 1.0; diff *= rw[:, None]
        grad = np.einsum("knc,nc->k", X, diff) + l2 * w
        grad[0] -= l2
        return loss, grad
    w0 = np.array([1.0] + [0.15] * (K - 1))
    return minimize(_lg, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 3.0)] * K).x


def _gate_mask(base_lp: np.ndarray, elig: np.ndarray, gate: str) -> np.ndarray:
    u0 = _lsm(base_lp)
    arg_in = np.isin(u0.argmax(axis=1), list(G56_COLS))
    if gate == "argmax":
        return elig & arg_in
    mass = np.exp(u0)[:, list(G56_COLS)].sum(axis=1)
    if gate == "m50_or_argmax":
        return elig & (arg_in | (mass >= 0.50))
    raise ValueError(gate)


def _fit_gammas(
    base_lp: np.ndarray, sib: dict[str, np.ndarray], elig: np.ndarray, y: np.ndarray,
    *, mode: str, use_mem: bool, l2: float = 0.05,
) -> tuple[float, float]:
    in_f = np.isin(y, list(G56_COLS)) & elig
    if int(in_f.sum()) < 10:
        return 0.0, 0.0
    yf = np.array([list(G56_COLS).index(int(v)) for v in y[in_f]], dtype=np.int64)
    u0 = _lsm(base_lp[in_f][:, list(G56_COLS)])
    if mode == "negctrl":
        hp = u0 - u0.mean(axis=1, keepdims=True)
        hc = np.zeros_like(hp)
        g_m = np.ones((len(yf), 1), dtype=np.float64)
    else:
        sp = _lsm(sib["rt_plain"][in_f])
        sc = _lsm(sib["rt_cent"][in_f])
        mu = np.asarray(sib["rt_multi"][in_f], dtype=bool)[:, None]
        hp = sp - sp.mean(axis=1, keepdims=True)
        hc = np.where(mu, sc - sc.mean(axis=1, keepdims=True), 0.0)
        g_m = expit(np.asarray(sib["rt_mem"][in_f], dtype=np.float64))[:, None] if use_mem else np.ones((len(yf), 1), dtype=np.float64)
    cnt = np.bincount(yf, minlength=3).astype(np.float64)
    rw = 1.0 / np.maximum(cnt[yf], 1.0); rw /= rw.sum()
    ar = np.arange(len(yf))

    def _obj(g: np.ndarray) -> float:
        if mode == "convex50":
            gp = gc = float(g[0])
            mu_b = np.asarray(sib["rt_multi"][in_f], dtype=bool)[:, None]
            h = np.where(mu_b, gp * hp + gc * hc, (gp + gc) * hp)
        elif mode == "twin015":
            gp, gc = float(g[0]), 0.15 * float(g[0])
            h = gp * hp + gc * hc
        elif mode == "free2":
            gp, gc = float(g[0]), float(g[1])
            h = gp * hp + gc * hc
        elif mode == "negctrl":
            gp, gc = float(g[0]), 0.0
            h = gp * hp
        else:
            raise ValueError(mode)
        lp = _lsm(u0 + g_m * h)
        return float(-(rw * lp[ar, yf]).sum() + 0.5 * l2 * (gp * gp + gc * gc))

    if mode == "free2":
        r = minimize(_obj, np.array([0.1, 0.1]), method="L-BFGS-B", bounds=[(0.0, 5.0), (0.0, 5.0)])
        return float(r.x[0]), float(r.x[1])
    r = minimize(_obj, np.array([0.1]), method="L-BFGS-B", bounds=[(0.0, 5.0)])
    g0 = float(r.x[0])
    if mode == "convex50":
        return g0, g0
    if mode == "twin015":
        return g0, 0.15 * g0
    return g0, 0.0


def _apply_sib(
    base_lp: np.ndarray, sib: dict[str, np.ndarray], elig: np.ndarray,
    gp: float, gc: float, *, mode: str, gate: str, use_mem: bool,
) -> np.ndarray:
    u0 = _lsm(base_lp)
    use = _gate_mask(u0, elig, gate)
    if mode == "negctrl":
        u_f = _lsm(u0[:, list(G56_COLS)])
        so = {"plain": u_f, "cent": np.zeros_like(u_f), "mem": np.zeros(len(u0)),
              "multi": np.zeros(len(u0), dtype=bool), "scored": use,
              "has_member": np.array(False), "panel_sz": np.full(len(u0), 2, dtype=np.int64)}
        out, _ = SS.apply_multi_sibling_writeback(
            u0, [(so, gp, 0.15, 0.0, False)], G56_COLS,
            min_panel_size=2, write_only_argmax_in_fam=False, gate_lp=u0,
        )
        return out
    so = {
        "plain": sib["rt_plain"], "cent": sib["rt_cent"], "mem": sib["rt_mem"],
        "multi": np.asarray(sib["rt_multi"], dtype=bool), "scored": use,
        "has_member": np.array(True), "panel_sz": np.asarray(sib["rt_panel_sz"], dtype=np.int64),
    }
    if mode == "twin015":
        out, _ = SS.apply_multi_sibling_writeback(
            u0, [(so, gp, 0.15, None, use_mem)], G56_COLS,
            min_panel_size=2, write_only_argmax_in_fam=False, gate_lp=u0,
        )
        return out
    g_sum = gp + gc
    alpha = (gc / g_sum) if g_sum > 1e-12 else 0.0
    out, _ = SS.apply_multi_sibling_writeback(
        u0, [(so, g_sum, 0.15, alpha, use_mem)], G56_COLS,
        min_panel_size=2, write_only_argmax_in_fam=False, gate_lp=u0,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sib-npz", required=True)
    ap.add_argument("--vault-sib-npz", required=True)
    ap.add_argument("--g4-v2-dir", default="/tmp/wave4_audit/g4_r2")
    ap.add_argument("--phi4-v1-dir", default="/tmp/wave3_own_phi4_fast")
    ap.add_argument("--out-json", default="runs/v61_sib_gpt56_gpu/audit_sib_gpt56_v1.json")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    # Load Train
    tdf = pd.read_csv(ROOT / "data/train.csv", dtype={"id": str}, keep_default_na=False)
    t_ids = tdf["id"].astype(str).tolist()
    y_tr = np.array([IDX[m] for m in tdf["model"].astype(str).tolist()], dtype=np.int64)
    p_tr = tdf["prompt_id"].astype(str).to_numpy()
    z_tr_base = _align(_load_npz("/tmp/v60_vault_bicl_up/train_6r_reflm_oof.npz"), t_ids, "train_base")
    u_tr_base = _lsm(z_tr_base["u_6r_reflm"])
    g_tr_me = np.asarray(z_tr_base["g_me78"], dtype=np.int64)
    sib_tr = _align(_load_npz(args.train_sib_npz), t_ids, "sib_gpt56_tr")

    # Build 5-fold Own2_v2-augmented base on Train
    g4_v2_tr = _align(_load_npz(Path(args.g4_v2_dir) / "oof_train_bicl_g4_12b.npz"), t_ids, "g4v2_tr")
    phi1_tr = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_train_bicl_phi4_14b.npz"), t_ids, "phi1_tr")
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, p_tr))
    ch_own2 = [
        u_tr_base,
        _lsm(g4_v2_tr["me78_plain"]), np.where(g4_v2_tr["me78_multi"][:, None], _lsm(g4_v2_tr["me78_cent"]), 0.0),
        _lsm(phi1_tr["k8_plain"]), np.where(phi1_tr["k8_multi"][:, None], _lsm(phi1_tr["k8_cent"]), 0.0),
    ]
    u_tr_own2 = np.zeros_like(u_tr_base)
    for tr_i, va_i in folds:
        wf = _fit_nonneg_linpool([x[tr_i] for x in ch_own2], y_tr[tr_i], l2=1e-2)
        z = sum(float(wi) * x[va_i] for wi, x in zip(wf, ch_own2))
        u_tr_own2[va_i] = _lsm(z)

    # Load Vault
    vdf = pd.read_parquet("/tmp/vault_2700/validation_vault_2700.parquet").reset_index(drop=True)
    v_ids = vdf["id"].astype(str).tolist()
    y_va = np.array([IDX[m] for m in vdf["model"].astype(str).tolist()], dtype=np.int64)
    p_va = vdf["prompt_sha256" if "prompt_sha256" in vdf.columns else "prompt"].astype(str).to_numpy()
    z_va_v60 = _align(_load_npz("/tmp/v60_vault_bicl_up/v60_best_vault_lp.npz"), v_ids, "v60_vault")
    u_va_v60 = _lsm(z_va_v60["best_pre_lp"])
    g_va_me = _build_hyb75_me_groups(
        "/tmp/v60_vault_bicl_up/vault_q8_soup50_emb_fp16.npz",
        "/tmp/v60_vault_bicl_up/vault_q8_base_emb_fp16.npz",
        v_ids,
    )
    sib_va = _align(_load_npz(args.vault_sib_npz), v_ids, "sib_gpt56_va")
    g4_v2_va = _align(_load_npz(Path(args.g4_v2_dir) / "oof_vault_bicl_g4_12b.npz"), v_ids, "g4v2_va")
    phi1_va = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_vault_bicl_phi4_14b.npz"), v_ids, "phi1_va")
    own2_va_eq = _lsm(
        0.5 * _head_blend(g4_v2_va["k8_plain"], g4_v2_va["k8_cent"], g4_v2_va["k8_multi"], "convex50")
        + 0.5 * _head_blend(phi1_va["k8_plain"], phi1_va["k8_cent"], phi1_va["k8_multi"], "convex50")
    )
    u_va_v60_own2 = _lsm(0.85 * u_va_v60 + 0.15 * own2_va_eq)

    print("\n=== STANDALONE ZERO-EXPOSURE sib_gpt56 ===", flush=True)
    st_tr = _standalone_sib(sib_tr, y_tr)
    st_va = _standalone_sib(sib_va, y_va)
    print("  TRAIN:", json.dumps(st_tr), flush=True)
    print("  VAULT:", json.dumps(st_va), flush=True)

    elig_tr = (
        np.asarray(sib_tr["rt_scored"], dtype=bool)
        & (np.asarray(sib_tr["rt_panel_sz"], dtype=np.int64) >= 2)
        & np.isfinite(sib_tr["rt_plain"]).all(axis=1)
        & np.isfinite(sib_tr["rt_cent"]).all(axis=1)
        & np.isfinite(sib_tr["rt_mem"])
    )
    elig_va = (
        np.asarray(sib_va["rt_scored"], dtype=bool)
        & (np.asarray(sib_va["rt_panel_sz"], dtype=np.int64) >= 2)
        & np.isfinite(sib_va["rt_plain"]).all(axis=1)
        & np.isfinite(sib_va["rt_cent"]).all(axis=1)
        & np.isfinite(sib_va["rt_mem"])
    )

    # Fit all candidates on BOTH bases (no_bicl & own2v2)
    pre_store: dict[str, Any] = {}
    dp_jobs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "tr::base::no_bicl": (u_tr_base, g_tr_me),
        "tr::base::own2v2": (u_tr_own2, g_tr_me),
        "va::base::v60": (u_va_v60, g_va_me),
        "va::base::v60_own2": (u_va_v60_own2, g_va_me),
    }

    for b_tag, u_tr_b, va_tag, u_va_b in [
        ("no_bicl", u_tr_base, "v60", u_va_v60),
        ("own2v2", u_tr_own2, "v60_own2", u_va_v60_own2),
    ]:
        pre_store[b_tag] = {}
        cands_use = CANDIDATES if b_tag == "no_bicl" else [c for c in CANDIDATES if c[0] in ("01_convex50_arg", "03_twin015_arg", "04_twin015_mem_arg", "05_free2_arg")]
        for cname, mode, gate, use_mem in cands_use:
            oof_tr = np.zeros_like(u_tr_b)
            for tr_i, va_i in folds:
                gp, gc = _fit_gammas(u_tr_b[tr_i], {k: v[tr_i] for k, v in sib_tr.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(y_tr)}, elig_tr[tr_i], y_tr[tr_i], mode=mode, use_mem=use_mem)
                oof_tr[va_i] = _apply_sib(u_tr_b[va_i], {k: v[va_i] for k, v in sib_tr.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(y_tr)}, elig_tr[va_i], gp, gc, mode=mode, gate=gate, use_mem=use_mem)
            gp_all, gc_all = _fit_gammas(u_tr_b, sib_tr, elig_tr, y_tr, mode=mode, use_mem=use_mem)
            va_pre = _apply_sib(u_va_b, sib_va, elig_va, gp_all, gc_all, mode=mode, gate=gate, use_mem=use_mem)
            pre_store[b_tag][cname] = {
                "gp_full": round(gp_all, 4), "gc_full": round(gc_all, 4),
                "oof_tr": oof_tr, "va_pre": va_pre, "va_tag": va_tag,
            }
            dp_jobs[f"tr::{b_tag}::{cname}"] = (oof_tr, g_tr_me)
            dp_jobs[f"va::{b_tag}::{cname}"] = (va_pre, g_va_me)

    dp_res = _run_dp_batch(dp_jobs, max_workers=args.workers)

    out: dict[str, Any] = {"standalone_train": st_tr, "standalone_vault": st_va, "bases": {}}
    for b_tag, u_tr_b, va_tag, u_va_b in [
        ("no_bicl", u_tr_base, "v60", u_va_v60),
        ("own2v2", u_tr_own2, "v60_own2", u_va_v60_own2),
    ]:
        dp_tr0 = dp_res[f"tr::base::{b_tag}"]
        dp_va0 = dp_res[f"va::base::{va_tag}"]
        m_tr0, m_va0 = _metrics18(dp_tr0, y_tr), _metrics18(dp_va0, y_va)
        print(f"\n=== BASE [{b_tag}] TR_dp={m_tr0['ba18']:.5f}/{m_tr0['nll18']:.5f} | VA[{va_tag}]_dp17={m_va0['ba17']:.5f}/{m_va0['nll17']:.5f} ===", flush=True)
        b_out: dict[str, Any] = {"train_base_dp": m_tr0, "vault_base_dp": m_va0, "candidates": {}}
        for cname, info in pre_store[b_tag].items():
            dp_tr1 = dp_res[f"tr::{b_tag}::{cname}"]
            dp_va1 = dp_res[f"va::{b_tag}::{cname}"]
            m_tr_pre, m_tr_dp = _metrics18(info["oof_tr"], y_tr), _metrics18(dp_tr1, y_tr)
            m_va_pre, m_va_dp = _metrics18(info["va_pre"], y_va), _metrics18(dp_va1, y_va)
            b_tr = _paired_prompt_bootstrap(dp_tr0, dp_tr1, y_tr, p_tr)
            b_va = _paired_prompt_bootstrap(dp_va0, dp_va1, y_va, p_va, exclude_qwen=True)
            fl_tr = _flip_counts(u_tr_b, info["oof_tr"], y_tr)
            fl_va = _flip_counts(u_va_b, info["va_pre"], y_va)
            b_out["candidates"][cname] = {
                "gp_full": info["gp_full"], "gc_full": info["gc_full"],
                "train_pre": m_tr_pre, "train_dp": m_tr_dp, "train_boot_dp": b_tr, "train_flips_pre": fl_tr,
                "vault_pre": m_va_pre, "vault_dp": m_va_dp, "vault_boot_dp17": b_va, "vault_flips_pre": fl_va,
            }
            print(
                f"  [{cname:23s}] g=({info['gp_full']:.3f},{info['gc_full']:.3f}) | "
                f"TR_dp={m_tr_dp['ba18']:.5f} ({b_tr['dBA_mean']:+.5f}, P={b_tr['P_dBA_gt0']:.3f}, dNLL={b_tr['dNLL_mean']:+.5f}) | "
                f"VA_dp17={m_va_dp['ba17']:.5f} ({m_va_dp['ba17']-m_va0['ba17']:+.5f}, P={b_va['P_dBA_gt0']:.3f}, dNLL17={b_va['dNLL_mean']:+.5f}) | "
                f"flips_tr={fl_tr['in_fam']['fixes']}/{fl_tr['in_fam']['breaks']} flips_va={fl_va['in_fam']['fixes']}/{fl_va['in_fam']['breaks']}",
                flush=True,
            )
        out["bases"][b_tag] = b_out

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {out_p} in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
