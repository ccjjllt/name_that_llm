"""0-GPU offline audit of Wave-4 `own_g4_12b_v2` (Gemma-4-12B Bi-Cluster r2).

Parallelizes exact production Stage-7 Soft-DP decodes across CPU workers
(zero approximation: identical rho=0.05, kappa=400, tol=1e-6, hyb75_me78_62).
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
from scipy.special import log_softmax as sp_lsm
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
F3_COLS = tuple(SS.SIBLING_SPECS["sib_flash3"]["full_cols"])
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
DP_TEMP, DP_RHO_D, DP_LAM_LO, DP_LAM_HI = 1.0, 1.0, 0.50, 0.80
N_BOOT, BOOT_SEED = 2000, 42


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _decode_ids(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in np.asarray(arr).tolist()]


def _align(npz: dict[str, np.ndarray], target_ids: list[str], tag: str) -> dict[str, np.ndarray]:
    got = _decode_ids(npz["ids"])
    if got == target_ids:
        return npz
    im = {eid: i for i, eid in enumerate(got)}
    if len(im) != len(got) or any(eid not in im for eid in target_ids):
        raise ValueError(f"{tag}: cannot align IDs (got={len(got)}, target={len(target_ids)})")
    ord_i = np.array([im[eid] for eid in target_ids], dtype=np.int64)
    return {
        k: (v[ord_i] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(got) else v)
        for k, v in npz.items()
    }


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _head_blend(plain: np.ndarray, cent: np.ndarray, multi: np.ndarray, *, mode: str = "convex50") -> np.ndarray:
    p = _lsm(plain)
    c = _lsm(cent)
    m = np.asarray(multi, dtype=bool)[:, None]
    if mode == "plain":
        return p
    if mode == "cent":
        return np.where(m, c, p)
    if mode == "blend015":
        return _lsm(p + 0.15 * np.where(m, c, 0.0))
    if mode == "convex50":
        return _lsm(np.where(m, 0.5 * p + 0.5 * c, p))
    raise ValueError(mode)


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
    ba18 = float(np.mean([r for _, r in recs]))
    nll18 = float(np.mean([nl for _, nl in nlls]))
    ba17 = float(np.mean([r for c, r in recs if c != QWEN_COL]))
    nll17 = float(np.mean([nl for c, nl in nlls if c != QWEN_COL]))
    fam_ba = {fn: round(float(np.mean([r for c, r in recs if c in cols])), 4) for fn, cols in FAMILIES.items()}
    return {
        "ba18": round(ba18, 5), "nll18": round(nll18, 5),
        "ba17": round(ba17, 5), "nll17": round(nll17, 5),
        "fam_ba": fam_ba,
        "fable5": per_cls.get("claude-fable-5"),
        "flash36": per_cls.get("gemini-3.6-flash"),
        "flash37": per_cls.get("gemini-3.7-flash"),
        "flash38": per_cls.get("gemini-3.8-flash"),
        "pro31": per_cls.get("gemini-3.1-pro-preview"),
        "gpt56_sol": per_cls.get("gpt-5.6-sol"),
        "gpt56_luna": per_cls.get("gpt-5.6-luna"),
        "gpt56_terra": per_cls.get("gpt-5.6-terra"),
    }


def _build_hyb75_me_groups(soup_npz: str | Path, base_npz: str | Path, target_ids: list[str]) -> np.ndarray:
    def _norm(p: str | Path) -> np.ndarray:
        z = _align(_load_npz(p), target_ids, str(p))
        E = np.asarray(z["emb_fp16"], dtype=np.float32)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    es, eb = _norm(soup_npz), _norm(base_npz)
    return capped_agglo(0.75 * (es @ es.T) + 0.25 * (eb @ eb.T), cap=18, thr=0.78, min_edge=0.62)


def _apply_prod_soft_dp(lp: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mirror production Stage-7 Soft-DP (`hyb75_me78_62`, exact parity with audit_sib_flash3_offline)."""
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
    res = IDP.soft_em_injective_ba_decode(
        unary, kappa=DP_KAPPA, rho=DP_RHO, min_group_size=DP_MIN_GROUP,
    )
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
            out[rows] = _lsm(out[rows] + lam_eff * delta)
        else:
            out[rows] = _lsm(np.log(np.clip(ba_arr, 1e-300, None)))
    return out


def _dp_worker(job: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, float]:
    key, lp, groups = job
    t1 = time.time()
    dp_lp = _apply_prod_soft_dp(lp, groups)
    return key, dp_lp, time.time() - t1


def _run_dp_batch(jobs: dict[str, tuple[np.ndarray, np.ndarray]], max_workers: int = 6) -> dict[str, np.ndarray]:
    if not jobs:
        return {}
    t0 = time.time()
    items = [(k, lp, grp) for k, (lp, grp) in jobs.items()]
    print(f"  [DP-BATCH] launching {len(items)} exact Soft-DP jobs across {min(max_workers, len(items))} workers...", flush=True)
    res_map: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        for k, dp_lp, dt in ex.map(_dp_worker, items):
            res_map[k] = dp_lp
            print(f"    [DP DONE] {k} ({dt:.1f}s)", flush=True)
    print(f"  [DP-BATCH DONE] {len(items)} jobs in {time.time() - t0:.1f}s wall", flush=True)
    return res_map


def _paired_prompt_bootstrap(lp0: np.ndarray, lp1: np.ndarray, y: np.ndarray, prompts: np.ndarray, *, exclude_qwen: bool = False) -> dict[str, Any]:
    u0, u1 = _lsm(lp0), _lsm(lp1)
    p0, p1 = u0.argmax(axis=1), u1.argmax(axis=1)
    nll0 = -u0[np.arange(len(y)), y]
    nll1 = -u1[np.arange(len(y)), y]
    uniq_p, p_inv = np.unique(prompts, return_inverse=True)
    n_p = len(uniq_p)
    use_cols = [c for c in range(C) if not (exclude_qwen and c == QWEN_COL)]
    n_c = len(use_cols)
    cnt = np.zeros((n_p, n_c), dtype=np.float64)
    cor0 = np.zeros((n_p, n_c), dtype=np.float64)
    cor1 = np.zeros((n_p, n_c), dtype=np.float64)
    nl0 = np.zeros((n_p, n_c), dtype=np.float64)
    nl1 = np.zeros((n_p, n_c), dtype=np.float64)
    col_map = {c: j for j, c in enumerate(use_cols)}
    for i in range(len(y)):
        ci = int(y[i])
        if ci not in col_map:
            continue
        pi, j = int(p_inv[i]), col_map[ci]
        cnt[pi, j] += 1.0
        cor0[pi, j] += float(p0[i] == ci)
        cor1[pi, j] += float(p1[i] == ci)
        nl0[pi, j] += float(nll0[i])
        nl1[pi, j] += float(nll1[i])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_p, size=(N_BOOT, n_p))
    dba = np.empty(N_BOOT, dtype=np.float64)
    dnll = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        idx = draws[b]
        sc = cnt[idx].sum(axis=0)
        ok = sc > 0
        dba[b] = (cor1[idx].sum(axis=0)[ok] / sc[ok]).mean() - (cor0[idx].sum(axis=0)[ok] / sc[ok]).mean()
        dnll[b] = (nl1[idx].sum(axis=0)[ok] / sc[ok]).mean() - (nl0[idx].sum(axis=0)[ok] / sc[ok]).mean()
    return {
        "dBA_mean": round(float(dba.mean()), 5),
        "dBA_ci95": [round(float(np.quantile(dba, 0.025)), 5), round(float(np.quantile(dba, 0.975)), 5)],
        "P_dBA_gt0": round(float((dba > 0).mean()), 4),
        "dNLL_mean": round(float(dnll.mean()), 5),
        "dNLL_ci95": [round(float(np.quantile(dnll, 0.025)), 5), round(float(np.quantile(dnll, 0.975)), 5)],
        "P_dNLL_lt0": round(float((dnll < 0).mean()), 4),
    }


def _fit_nonneg_linpool(channels: list[np.ndarray], y: np.ndarray, *, l2: float = 1e-2, anchor_first_1: bool = False) -> np.ndarray:
    K = len(channels)
    cls_cnt = np.bincount(y, minlength=C).astype(np.float64)
    row_w = np.where(cls_cnt[y] > 0, 1.0 / np.maximum(cls_cnt[y], 1.0), 0.0)
    row_w /= row_w.sum()
    X = np.stack([_lsm(ch) for ch in channels], axis=0)
    ar = np.arange(len(y))

    def _loss_grad(w: np.ndarray):
        lp = _lsm(np.tensordot(w, X, axes=(0, 0)))
        p = np.exp(lp)
        loss = -float((row_w * lp[ar, y]).sum())
        reg = 0.5 * l2 * float(((w[1:] ** 2).sum() + (w[0] - 1.0) ** 2) if anchor_first_1 else (w ** 2).sum())
        diff = p.copy()
        diff[ar, y] -= 1.0
        diff *= row_w[:, None]
        grad = np.einsum("knc,nc->k", X, diff)
        g_reg = l2 * w.copy()
        if anchor_first_1:
            g_reg[0] = l2 * (w[0] - 1.0)
        return loss + reg, grad + g_reg

    w0 = np.array([1.0] + [0.15] * (K - 1), dtype=np.float64) if anchor_first_1 else np.full(K, 1.0 / K, dtype=np.float64)
    res = minimize(_loss_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 3.0)] * K)
    return res.x


def _apply_linpool(channels: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    z = np.zeros_like(channels[0], dtype=np.float64)
    for wi, ch in zip(w, channels):
        z += float(wi) * _lsm(ch)
    return _lsm(z)


def _center_corr(a: np.ndarray, b: np.ndarray) -> float:
    ac = _lsm(a) - _lsm(a).mean(axis=1, keepdims=True)
    bc = _lsm(b) - _lsm(b).mean(axis=1, keepdims=True)
    return float(np.corrcoef(ac.ravel(), bc.ravel())[0, 1])


def _fit_sib_flash3_gammas(
    base_lp: np.ndarray, sib_plain: np.ndarray, sib_cent: np.ndarray, sib_multi: np.ndarray,
    elig_mask: np.ndarray, y: np.ndarray, *, mode: str, l2: float = 0.05,
) -> tuple[float, float]:
    in_f = np.isin(y, list(F3_COLS)) & elig_mask
    if int(in_f.sum()) < 10:
        return 0.0, 0.0
    yf = np.array([list(F3_COLS).index(int(v)) for v in y[in_f]], dtype=np.int64)
    u0 = _lsm(base_lp[in_f][:, list(F3_COLS)])
    sp, sc = _lsm(sib_plain[in_f]), _lsm(sib_cent[in_f])
    hp = sp - sp.mean(axis=1, keepdims=True)
    hc = np.where(sib_multi[in_f][:, None], sc - sc.mean(axis=1, keepdims=True), 0.0)
    cnt = np.bincount(yf, minlength=3).astype(np.float64)
    rw = 1.0 / np.maximum(cnt[yf], 1.0)
    rw /= rw.sum()
    ar = np.arange(len(yf))

    def _obj(g: np.ndarray) -> float:
        if mode == "convex50":
            gp = gc = float(g[0])
            h = np.where(sib_multi[in_f][:, None], gp * hp + gc * hc, (gp + gc) * hp)
        elif mode == "twin015":
            gp, gc = float(g[0]), 0.15 * float(g[0])
            h = gp * hp + gc * hc
        elif mode == "free2":
            gp, gc = float(g[0]), float(g[1])
            h = gp * hp + gc * hc
        else:
            raise ValueError(mode)
        lp = _lsm(u0 + h)
        return float(-(rw * lp[ar, yf]).sum() + 0.5 * l2 * (gp * gp + gc * gc))

    if mode == "free2":
        r = minimize(_obj, np.array([0.1, 0.1]), method="L-BFGS-B", bounds=[(0.0, 5.0), (0.0, 5.0)])
        return float(r.x[0]), float(r.x[1])
    r = minimize(_obj, np.array([0.1]), method="L-BFGS-B", bounds=[(0.0, 5.0)])
    g0 = float(r.x[0])
    return (g0, g0) if mode == "convex50" else (g0, 0.15 * g0)


def _apply_sib_flash3(
    base_lp: np.ndarray, sib_plain: np.ndarray, sib_cent: np.ndarray, sib_mem: np.ndarray,
    sib_multi: np.ndarray, elig_mask: np.ndarray, gp: float, gc: float, *, mode: str,
) -> np.ndarray:
    u0 = _lsm(base_lp)
    use = elig_mask & np.isin(u0.argmax(axis=1), list(F3_COLS))
    so = {
        "plain": sib_plain, "cent": sib_cent, "mem": sib_mem,
        "multi": sib_multi, "scored": use, "has_member": np.array(True),
        "panel_sz": np.where(sib_multi, 2, 1).astype(np.int64),
    }
    if mode == "twin015":
        out, _ = SS.apply_multi_sibling_writeback(
            u0, [(so, gp, 0.15, None, False)], F3_COLS,
            min_panel_size=2, write_only_argmax_in_fam=False, gate_lp=u0,
        )
        return out
    g_sum = gp + gc
    alpha = (gc / g_sum) if g_sum > 1e-12 else 0.0
    out, _ = SS.apply_multi_sibling_writeback(
        u0, [(so, g_sum, 0.15, alpha, False)], F3_COLS,
        min_panel_size=2, write_only_argmax_in_fam=False, gate_lp=u0,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g4-v2-dir", default="/tmp/wave4_audit/g4_r2")
    ap.add_argument("--g4-v1-dir", default="/tmp/wave3_own_g4_12b/ntl-bicl-gemma4-12b-v1")
    ap.add_argument("--phi4-v1-dir", default="/tmp/wave3_own_phi4_fast")
    ap.add_argument("--sib-flash3-dir", default="/tmp/wave4_audit/sib_flash3")
    ap.add_argument("--out-json", default="runs/v61_bicl_gemma4_12b_r2_gpu/audit_own_g4_v2.json")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    # Load Official train.csv (2,699)
    tdf = pd.read_csv(ROOT / "data/train.csv", dtype={"id": str}, keep_default_na=False)
    t_ids = tdf["id"].astype(str).tolist()
    y_tr = np.array([IDX[m] for m in tdf["model"].astype(str).tolist()], dtype=np.int64)
    p_tr = tdf["prompt_id"].astype(str).to_numpy()
    z_tr_base = _align(_load_npz("/tmp/v60_vault_bicl_up/train_6r_reflm_oof.npz"), t_ids, "train_6r_reflm")
    u_tr_base = _lsm(z_tr_base["u_6r_reflm"])
    g_tr_me = np.asarray(z_tr_base["g_me78"], dtype=np.int64)

    g4_v1_tr = _align(_load_npz(Path(args.g4_v1_dir) / "oof_train_bicl_g4_12b.npz"), t_ids, "g4_v1_tr")
    g4_v2_tr = _align(_load_npz(Path(args.g4_v2_dir) / "oof_train_bicl_g4_12b.npz"), t_ids, "g4_v2_tr")
    phi_v1_tr = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_train_bicl_phi4_14b.npz"), t_ids, "phi_v1_tr")
    sib_tr = _align(_load_npz(Path(args.sib_flash3_dir) / "oof_train_sib_flash3.npz"), t_ids, "sib_tr")

    # Load Read-Only Vault (2,700)
    vdf = pd.read_parquet("/tmp/vault_2700/validation_vault_2700.parquet").reset_index(drop=True)
    v_ids = vdf["id"].astype(str).tolist()
    y_va = np.array([IDX[m] for m in vdf["model"].astype(str).tolist()], dtype=np.int64)
    p_va = vdf["prompt_sha256" if "prompt_sha256" in vdf.columns else "prompt"].astype(str).to_numpy()
    z_va_v60 = _align(_load_npz("/tmp/v60_vault_bicl_up/v60_best_vault_lp.npz"), v_ids, "v60_vault")
    u_va_v60 = _lsm(z_va_v60["best_pre_lp"])
    z_va_bicl = _align(_load_npz("/tmp/v60_vault_bicl_up/vault_bicl_oofs.npz"), v_ids, "vault_bicl")
    g_va_me = _build_hyb75_me_groups(
        "/tmp/v60_vault_bicl_up/vault_q8_soup50_emb_fp16.npz",
        "/tmp/v60_vault_bicl_up/vault_q8_base_emb_fp16.npz",
        v_ids,
    )

    g4_v1_va = _align(_load_npz(Path(args.g4_v1_dir) / "oof_vault_bicl_g4_12b.npz"), v_ids, "g4_v1_va")
    g4_v2_va = _align(_load_npz(Path(args.g4_v2_dir) / "oof_vault_bicl_g4_12b.npz"), v_ids, "g4_v2_va")
    phi_v1_va = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_vault_bicl_phi4_14b.npz"), v_ids, "phi_v1_va")
    sib_va = _align(_load_npz(Path(args.sib_flash3_dir) / "oof_vault_sib_flash3.npz"), v_ids, "sib_va")

    out: dict[str, Any] = {}

    # === PART A ===
    print("\n=== PART A: Standalone Zero-Exposure Head Decomposition ===", flush=True)
    part_a_tr, part_a_va = {}, {}
    for label, d, pfx in [
        ("own_g4_v1_k8", g4_v1_tr, "k8"),
        ("own_g4_v2_k8", g4_v2_tr, "k8"),
        ("own_g4_v2_me78", g4_v2_tr, "me78"),
        ("own_phi4_v1_k8", phi_v1_tr, "k8"),
    ]:
        part_a_tr[f"{label}_k1"] = _metrics18(d["k1_plain"], y_tr)
        for hm in ("plain", "cent", "blend015", "convex50"):
            m = _metrics18(_head_blend(d[f"{pfx}_plain"], d[f"{pfx}_cent"], d[f"{pfx}_multi"], mode=hm), y_tr)
            part_a_tr[f"{label}_{hm}"] = m
            if hm in ("blend015", "convex50", "cent"):
                print(f"  [TRAIN] {label:15s} {hm:8s}: BA18={m['ba18']:.5f} NLL18={m['nll18']:.5f} | fable5={m['fable5']} f37={m['flash37']} sol={m['gpt56_sol']}", flush=True)

    pub_c50_va = {}
    for rname in ("phi4", "q14", "mistral", "gemma"):
        p_r, c_r, m_r = z_va_bicl[f"p3_bicl_{rname}_k8_plain"], z_va_bicl[f"p3_bicl_{rname}_k8_cent"], z_va_bicl[f"p3_bicl_{rname}_k8_multi"]
        for hm in ("blend015", "convex50"):
            lp_r = _head_blend(p_r, c_r, m_r, mode=hm)
            part_a_va[f"pub_{rname}_{hm}"] = _metrics18(lp_r, y_va)
            if hm == "convex50":
                pub_c50_va[rname] = lp_r

    for label, d in [("own_g4_v1", g4_v1_va), ("own_g4_v2", g4_v2_va), ("own_phi4_v1", phi_v1_va)]:
        part_a_va[f"{label}_k1"] = _metrics18(d["k1_plain"], y_va)
        for hm in ("plain", "cent", "blend015", "convex50"):
            mv = _metrics18(_head_blend(d["k8_plain"], d["k8_cent"], d["k8_multi"], mode=hm), y_va)
            part_a_va[f"{label}_{hm}"] = mv
            if hm in ("blend015", "convex50", "cent"):
                print(f"  [VAULT] {label:15s} {hm:8s}: BA17={mv['ba17']:.5f} NLL17={mv['nll17']:.5f} BA18={mv['ba18']:.5f} | fable5={mv['fable5']} f37={mv['flash37']}", flush=True)

    g4v2_va_c50 = _head_blend(g4_v2_va["k8_plain"], g4_v2_va["k8_cent"], g4_v2_va["k8_multi"], mode="convex50")
    g4v2_va_cent = _head_blend(g4_v2_va["k8_plain"], g4_v2_va["k8_cent"], g4_v2_va["k8_multi"], mode="cent")
    g4v1_va_c50 = _head_blend(g4_v1_va["k8_plain"], g4_v1_va["k8_cent"], g4_v1_va["k8_multi"], mode="convex50")
    phi1_va_c50 = _head_blend(phi_v1_va["k8_plain"], phi_v1_va["k8_cent"], phi_v1_va["k8_multi"], mode="convex50")
    corr_pub = {f"pub_{rn}": round(_center_corr(g4v2_va_c50, pub_c50_va[rn]), 4) for rn in pub_c50_va}
    corr_pub["own_g4_v1"] = round(_center_corr(g4v2_va_c50, g4v1_va_c50), 4)
    corr_pub["own_phi4_v1"] = round(_center_corr(g4v2_va_c50, phi1_va_c50), 4)
    corr_pub["v60_pre"] = round(_center_corr(g4v2_va_c50, u_va_v60), 4)
    print(f"  [VAULT CORR] own_g4_v2(c50) vs: {corr_pub}", flush=True)
    out["part_a"] = {"train": part_a_tr, "vault": part_a_va, "vault_corr_g4v2_c50": corr_pub}

    # === PREP ALL PRE-DP ARRAYS FOR PARTS B, C, D ===
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, p_tr))

    g4v2_tr_p = _lsm(g4_v2_tr["me78_plain"])
    g4v2_tr_c = np.where(g4_v2_tr["me78_multi"][:, None], _lsm(g4_v2_tr["me78_cent"]), 0.0)
    g4v2_tr_c50 = _head_blend(g4_v2_tr["me78_plain"], g4_v2_tr["me78_cent"], g4_v2_tr["me78_multi"], mode="convex50")
    g4v2_tr_k8_c50 = _head_blend(g4_v2_tr["k8_plain"], g4_v2_tr["k8_cent"], g4_v2_tr["k8_multi"], mode="convex50")
    g4v1_tr_c50 = _head_blend(g4_v1_tr["k8_plain"], g4_v1_tr["k8_cent"], g4_v1_tr["k8_multi"], mode="convex50")
    phi1_tr_p = _lsm(phi_v1_tr["k8_plain"])
    phi1_tr_c = np.where(phi_v1_tr["k8_multi"][:, None], _lsm(phi_v1_tr["k8_cent"]), 0.0)
    phi1_tr_c50 = _head_blend(phi_v1_tr["k8_plain"], phi_v1_tr["k8_cent"], phi_v1_tr["k8_multi"], mode="convex50")

    g4v2_va_p = _lsm(g4_v2_va["k8_plain"])
    g4v2_va_c = np.where(g4_v2_va["k8_multi"][:, None], _lsm(g4_v2_va["k8_cent"]), 0.0)
    phi1_va_p = _lsm(phi_v1_va["k8_plain"])
    phi1_va_c = np.where(phi_v1_va["k8_multi"][:, None], _lsm(phi_v1_va["k8_cent"]), 0.0)

    # Standalone Own2
    ch4_tr = [phi1_tr_p, phi1_tr_c, _lsm(g4_v2_tr["k8_plain"]), np.where(g4_v2_tr["k8_multi"][:, None], _lsm(g4_v2_tr["k8_cent"]), 0.0)]
    ch4_va = [phi1_va_p, phi1_va_c, g4v2_va_p, g4v2_va_c]
    oof_own2_4h = np.zeros((len(y_tr), C), dtype=np.float64)
    for tr_i, va_i in folds:
        wf = _fit_nonneg_linpool([x[tr_i] for x in ch4_tr], y_tr[tr_i], l2=1e-2)
        oof_own2_4h[va_i] = _apply_linpool([x[va_i] for x in ch4_tr], wf)
    w4_full = _fit_nonneg_linpool(ch4_tr, y_tr, l2=1e-2)
    va_own2_4h = _apply_linpool(ch4_va, w4_full)
    own2_v2_va_eq = _lsm(0.5 * g4v2_va_c50 + 0.5 * phi1_va_c50)

    part_b_standalone = {
        "own2_v1_eq_train": _metrics18(_lsm(0.5 * g4v1_tr_c50 + 0.5 * phi1_tr_c50), y_tr),
        "own2_v2_eq_train": _metrics18(_lsm(0.5 * g4v2_tr_k8_c50 + 0.5 * phi1_tr_c50), y_tr),
        "own2_v2_4head_5f_train": _metrics18(oof_own2_4h, y_tr),
        "own2_v2_4head_w_full": [round(float(x), 4) for x in w4_full],
        "own2_v1_eq_vault": _metrics18(_lsm(0.5 * g4v1_va_c50 + 0.5 * phi1_va_c50), y_va),
        "own2_v2_eq_vault": _metrics18(own2_v2_va_eq, y_va),
        "own2_v2_4head_0tune_vault": _metrics18(va_own2_4h, y_va),
    }

    # Part B Stacking pre-DP fits (fast)
    stack_specs = {
        "base_plus_g4v1_c50": [u_tr_base, g4v1_tr_c50],
        "base_plus_g4v2_me78_c50": [u_tr_base, g4v2_tr_c50],
        "base_plus_g4v2_me78_2head": [u_tr_base, g4v2_tr_p, g4v2_tr_c],
        "base_plus_own2v2_c50_2ch": [u_tr_base, g4v2_tr_c50, phi1_tr_c50],
        "base_plus_own2v2_4head": [u_tr_base, g4v2_tr_p, g4v2_tr_c, phi1_tr_p, phi1_tr_c],
    }
    oof_stack_map: dict[str, np.ndarray] = {}
    stack_w_meta: dict[str, Any] = {}
    for sname, chs in stack_specs.items():
        oof_s = np.zeros((len(y_tr), C), dtype=np.float64)
        ws = []
        for tr_i, va_i in folds:
            wf = _fit_nonneg_linpool([x[tr_i] for x in chs], y_tr[tr_i], l2=1e-2, anchor_first_1=True)
            ws.append(wf.tolist())
            oof_s[va_i] = _apply_linpool([x[va_i] for x in chs], wf)
        oof_stack_map[sname] = oof_s
        stack_w_meta[sname] = {
            "w_mean": [round(float(x), 4) for x in np.mean(ws, axis=0)],
            "w_std": [round(float(x), 4) for x in np.std(ws, axis=0)],
        }

    # Part C Vault Candidate A pre-DP arrays
    c_blends_pre: dict[str, np.ndarray] = {
        "g4v1_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * g4v1_va_c50),
        "g4v2_c50_w10": _lsm(0.90 * u_va_v60 + 0.10 * g4v2_va_c50),
        "g4v2_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * g4v2_va_c50),
        "g4v2_c50_w20": _lsm(0.80 * u_va_v60 + 0.20 * g4v2_va_c50),
        "g4v2_cent_w15": _lsm(0.85 * u_va_v60 + 0.15 * g4v2_va_cent),
        "own2v2_eq_w15": _lsm(0.85 * u_va_v60 + 0.15 * own2_v2_va_eq),
    }
    pub4_c50_va = _lsm(0.23 * pub_c50_va["phi4"] + 0.25 * pub_c50_va["q14"] + 0.24 * pub_c50_va["mistral"] + 0.28 * pub_c50_va["gemma"])
    bicl5_va = _lsm(0.85 * pub4_c50_va + 0.15 * g4v2_va_c50)

    # Part D Cross-base sib_flash3 recalibration pre-DP fits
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
    u_va_v60_g4w15 = c_blends_pre["g4v2_c50_w15"]
    part_d_pre: dict[str, Any] = {}
    for b_tag, u_tr_b in [
        ("base_plus_g4v2_c50", oof_stack_map["base_plus_g4v2_me78_c50"]),
        ("base_plus_own2v2_4head", oof_stack_map["base_plus_own2v2_4head"]),
    ]:
        part_d_pre[b_tag] = {}
        for smode in ("twin015", "convex50", "free2"):
            oof_sib = np.zeros_like(u_tr_b)
            for tr_i, va_i in folds:
                gp, gc = _fit_sib_flash3_gammas(
                    u_tr_b[tr_i], sib_tr["rt_plain"][tr_i], sib_tr["rt_cent"][tr_i],
                    sib_tr["rt_multi"][tr_i], elig_tr[tr_i], y_tr[tr_i], mode=smode,
                )
                oof_sib[va_i] = _apply_sib_flash3(
                    u_tr_b[va_i], sib_tr["rt_plain"][va_i], sib_tr["rt_cent"][va_i],
                    sib_tr["rt_mem"][va_i], sib_tr["rt_multi"][va_i], elig_tr[va_i], gp, gc, mode=smode,
                )
            gp_all, gc_all = _fit_sib_flash3_gammas(
                u_tr_b, sib_tr["rt_plain"], sib_tr["rt_cent"], sib_tr["rt_multi"], elig_tr, y_tr, mode=smode,
            )
            va_s1 = _apply_sib_flash3(u_va_v60, sib_va["rt_plain"], sib_va["rt_cent"], sib_va["rt_mem"], sib_va["rt_multi"], elig_va, gp_all, gc_all, mode=smode)
            va_s2 = _apply_sib_flash3(u_va_v60_g4w15, sib_va["rt_plain"], sib_va["rt_cent"], sib_va["rt_mem"], sib_va["rt_multi"], elig_va, gp_all, gc_all, mode=smode)
            part_d_pre[b_tag][smode] = {
                "gp_full": round(gp_all, 4), "gc_full": round(gc_all, 4),
                "oof_tr": oof_sib, "va_on_v60": va_s1, "va_on_v60g4": va_s2,
            }

    # === LAUNCH ALL 25 EXACT SOFT-DP JOBS IN PARALLEL ===
    dp_jobs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "tr::base": (u_tr_base, g_tr_me),
        "va::v60_base": (u_va_v60, g_va_me),
    }
    for sname, lp_s in oof_stack_map.items():
        dp_jobs[f"tr::stack::{sname}"] = (lp_s, g_tr_me)
    for cname, lp_c in c_blends_pre.items():
        dp_jobs[f"va::blend::{cname}"] = (lp_c, g_va_me)
    for b_tag, smap in part_d_pre.items():
        for smode, dinfo in smap.items():
            dp_jobs[f"tr::sib::{b_tag}::{smode}"] = (dinfo["oof_tr"], g_tr_me)
            dp_jobs[f"va::sib_v60::{b_tag}::{smode}"] = (dinfo["va_on_v60"], g_va_me)
            if smode in ("twin015", "convex50"):
                dp_jobs[f"va::sib_v60g4::{b_tag}::{smode}"] = (dinfo["va_on_v60g4"], g_va_me)

    dp_res = _run_dp_batch(dp_jobs, max_workers=args.workers)

    # === REPORT PART B ===
    print("\n=== PART B: Candidate B (Own2_v2) & Official 5-Fold Stacking on u_6r_reflm ===", flush=True)
    print(f"  [Own2 Standalone TRAIN] v1_eq={part_b_standalone['own2_v1_eq_train']['ba18']:.5f} -> v2_eq={part_b_standalone['own2_v2_eq_train']['ba18']:.5f} -> v2_4head={part_b_standalone['own2_v2_4head_5f_train']['ba18']:.5f} (w={part_b_standalone['own2_v2_4head_w_full']})", flush=True)
    print(f"  [Own2 Standalone VAULT] v1_eq={part_b_standalone['own2_v1_eq_vault']['ba17']:.5f} -> v2_eq={part_b_standalone['own2_v2_eq_vault']['ba17']:.5f} -> v2_4head={part_b_standalone['own2_v2_4head_0tune_vault']['ba17']:.5f} (NLL17={part_b_standalone['own2_v2_4head_0tune_vault']['nll17']:.5f})", flush=True)
    dp_base_tr = dp_res["tr::base"]
    m_base_pre, m_base_dp = _metrics18(u_tr_base, y_tr), _metrics18(dp_base_tr, y_tr)
    print(f"  [Official Base u_6r_reflm] preDP BA={m_base_pre['ba18']:.5f} NLL={m_base_pre['nll18']:.5f} | postDP BA={m_base_dp['ba18']:.5f} NLL={m_base_dp['nll18']:.5f}", flush=True)
    part_b_stack: dict[str, Any] = {"base_pre": m_base_pre, "base_dp": m_base_dp}
    for sname, oof_s in oof_stack_map.items():
        dp_s = dp_res[f"tr::stack::{sname}"]
        m_pre, m_dp = _metrics18(oof_s, y_tr), _metrics18(dp_s, y_tr)
        boot_pre = _paired_prompt_bootstrap(u_tr_base, oof_s, y_tr, p_tr)
        boot_dp = _paired_prompt_bootstrap(dp_base_tr, dp_s, y_tr, p_tr)
        part_b_stack[sname] = {**stack_w_meta[sname], "pre": m_pre, "dp": m_dp, "boot_pre_vs_base": boot_pre, "boot_dp_vs_base": boot_dp}
        print(
            f"  [STACK {sname:26s}] w={stack_w_meta[sname]['w_mean']} | "
            f"pre={m_pre['ba18']:.5f} ({boot_pre['dBA_mean']:+.5f}, P={boot_pre['P_dBA_gt0']:.3f}) NLL={m_pre['nll18']:.5f} | "
            f"postDP={m_dp['ba18']:.5f} ({boot_dp['dBA_mean']:+.5f}, P={boot_dp['P_dBA_gt0']:.3f}) NLL={m_dp['nll18']:.5f} (P_nll={boot_dp['P_dNLL_lt0']:.3f})",
            flush=True,
        )
    out["part_b"] = {"standalone": part_b_standalone, "stack_official_5f": part_b_stack}

    # === REPORT PART C ===
    print("\n=== PART C: Candidate A (v60 + own_g4_12b_v2) on Read-Only Vault (Zero-Tuning) ===", flush=True)
    dp_va_v60 = dp_res["va::v60_base"]
    m_va_v60_pre, m_va_v60_dp = _metrics18(u_va_v60, y_va), _metrics18(dp_va_v60, y_va)
    print(f"  [VAULT v60 base] preDP BA17={m_va_v60_pre['ba17']:.5f} NLL17={m_va_v60_pre['nll17']:.5f} | postDP BA17={m_va_v60_dp['ba17']:.5f} NLL17={m_va_v60_dp['nll17']:.5f} BA18={m_va_v60_dp['ba18']:.5f}", flush=True)
    part_c: dict[str, Any] = {"v60_pre": m_va_v60_pre, "v60_dp": m_va_v60_dp, "blends": {}}
    for cname, lp_mix in c_blends_pre.items():
        dp_mix = dp_res[f"va::blend::{cname}"]
        mp, md = _metrics18(lp_mix, y_va), _metrics18(dp_mix, y_va)
        b_pre = _paired_prompt_bootstrap(u_va_v60, lp_mix, y_va, p_va, exclude_qwen=True)
        b_dp = _paired_prompt_bootstrap(dp_va_v60, dp_mix, y_va, p_va, exclude_qwen=True)
        part_c["blends"][cname] = {"pre": mp, "dp": md, "boot_pre17": b_pre, "boot_dp17": b_dp}
        print(
            f"  [VAULT {cname:14s}] pre17={mp['ba17']:.5f} ({mp['ba17']-m_va_v60_pre['ba17']:+.5f}, NLL17={mp['nll17']:.5f}) | "
            f"dp17={md['ba17']:.5f} ({md['ba17']-m_va_v60_dp['ba17']:+.5f}, P={b_dp['P_dBA_gt0']:.3f}) NLL17={md['nll17']:.5f} (P_nll={b_dp['P_dNLL_lt0']:.3f})",
            flush=True,
        )
    part_c["pub4_c50_va"] = _metrics18(pub4_c50_va, y_va)
    part_c["bicl5_w15_va"] = _metrics18(bicl5_va, y_va)
    print(f"  [VAULT BiCL-only] 4xPublic(c50) BA17={part_c['pub4_c50_va']['ba17']:.5f} NLL17={part_c['pub4_c50_va']['nll17']:.5f} -> +15% own_g4_v2 BA17={part_c['bicl5_w15_va']['ba17']:.5f} NLL17={part_c['bicl5_w15_va']['nll17']:.5f}", flush=True)
    out["part_c"] = part_c

    # === REPORT PART D ===
    print("\n=== PART D: Recalibrating sib_flash3 on BiCL-Augmented Base -> 0-Tuning Vault Transfer ===", flush=True)
    dp_va_v60_g4w15 = dp_res["va::blend::g4v2_c50_w15"]
    m_va_v60g4_dp = _metrics18(dp_va_v60_g4w15, y_va)
    part_d: dict[str, Any] = {}
    for b_tag, stack_key in [("base_plus_g4v2_c50", "base_plus_g4v2_me78_c50"), ("base_plus_own2v2_4head", "base_plus_own2v2_4head")]:
        dp_tr_b = dp_res[f"tr::stack::{stack_key}"]
        part_d[b_tag] = {"train_base_dp": _metrics18(dp_tr_b, y_tr), "modes": {}}
        for smode, dinfo in part_d_pre[b_tag].items():
            dp_oof_sib = dp_res[f"tr::sib::{b_tag}::{smode}"]
            b_tr_dp = _paired_prompt_bootstrap(dp_tr_b, dp_oof_sib, y_tr, p_tr)
            va_s1_dp = dp_res[f"va::sib_v60::{b_tag}::{smode}"]
            m_tr_dp = _metrics18(dp_oof_sib, y_tr)
            m_v1_pre, m_v1_dp = _metrics18(dinfo["va_on_v60"], y_va), _metrics18(va_s1_dp, y_va)
            b_v1_dp = _paired_prompt_bootstrap(dp_va_v60, va_s1_dp, y_va, p_va, exclude_qwen=True)
            rec = {
                "gp_full": dinfo["gp_full"], "gc_full": dinfo["gc_full"],
                "train_dp": m_tr_dp, "train_boot_dp": b_tr_dp,
                "vault_on_v60_pre": m_v1_pre, "vault_on_v60_dp": m_v1_dp, "vault_on_v60_boot_dp17": b_v1_dp,
            }
            extra = ""
            if f"va::sib_v60g4::{b_tag}::{smode}" in dp_res:
                va_s2_dp = dp_res[f"va::sib_v60g4::{b_tag}::{smode}"]
                m_v2_pre, m_v2_dp = _metrics18(dinfo["va_on_v60g4"], y_va), _metrics18(va_s2_dp, y_va)
                b_v2_dp = _paired_prompt_bootstrap(dp_va_v60_g4w15, va_s2_dp, y_va, p_va, exclude_qwen=True)
                rec.update(vault_on_v60g4_pre=m_v2_pre, vault_on_v60g4_dp=m_v2_dp, vault_on_v60g4_boot_dp17=b_v2_dp)
                extra = f" | VA_v60+g4_dp17={m_v2_dp['ba17']:.5f} ({m_v2_dp['ba17']-m_va_v60g4_dp['ba17']:+.5f}, P={b_v2_dp['P_dBA_gt0']:.3f})"
            part_d[b_tag]["modes"][smode] = rec
            print(
                f"  [{b_tag:22s} | {smode:8s}] g=({dinfo['gp_full']:.3f},{dinfo['gc_full']:.3f}) | "
                f"TR_dp={m_tr_dp['ba18']:.5f} ({b_tr_dp['dBA_mean']:+.5f}, P={b_tr_dp['P_dBA_gt0']:.3f}, dNLL={b_tr_dp['dNLL_mean']:+.5f}) | "
                f"VA_v60_dp17={m_v1_dp['ba17']:.5f} ({m_v1_dp['ba17']-m_va_v60_dp['ba17']:+.5f}, P={b_v1_dp['P_dBA_gt0']:.3f}){extra}",
                flush=True,
            )
    out["part_d"] = part_d
    out["elapsed_s"] = round(time.time() - t0, 2)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full audit JSON -> {out_p} in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
