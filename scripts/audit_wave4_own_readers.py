"""0-GPU offline audit of Wave-4 self-trained Bi-Cluster readers (Own2_r2 & Own3).

Reads strictly from persistent `runs/cache_audit/` (never `/tmp`). Parallelizes
exact production Stage-7 Soft-DP (`hyb75_me78_62`, rho=0.05, kappa=400) across CPU
workers with zero approximation, and reports 2,000-draw paired prompt-cluster
bootstraps on BOTH official 5-fold CV (Candidate B) and Read-Only Vault (Candidate A,
strictly zero-tuning).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _e in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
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
from ntllm.bicl_stage import LABELS, capped_agglo  # noqa: E402

IDX = {s: i for i, s in enumerate(LABELS)}
C = len(LABELS)
QWEN_COL = IDX["qwen3.8-max"]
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


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _decode_ids(arr: np.ndarray) -> list[str]:
    return [
        x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
        for x in np.asarray(arr).tolist()
    ]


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
    if mode == "convex25_75":
        return _lsm(np.where(m, 0.25 * p + 0.75 * c, p))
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
        "ba18": round(ba18, 5),
        "nll18": round(nll18, 5),
        "ba17": round(ba17, 5),
        "nll17": round(nll17, 5),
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
        if lam_eff != 1.0:
            delta = _lsm(np.log(np.clip(ba_arr, 1e-300, None))) - unary[epos]
            out[rows] = _lsm(out[rows] + lam_eff * delta)
        else:
            out[rows] = _lsm(np.log(np.clip(ba_arr, 1e-300, None)))
    return out


def _dp_worker(job: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, float]:
    key, lp, groups = job
    t1 = time.time()
    return key, _apply_prod_soft_dp(lp, groups), time.time() - t1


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


def _paired_prompt_bootstrap(
    lp0: np.ndarray, lp1: np.ndarray, y: np.ndarray, prompts: np.ndarray, *, exclude_qwen: bool = False,
) -> dict[str, Any]:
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


def _extract_tr_heads(d: dict[str, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pfx = "me78" if "me78_plain" in d else "k8"
    p = _lsm(d[f"{pfx}_plain"])
    c_raw = _lsm(d[f"{pfx}_cent"])
    m = np.asarray(d[f"{pfx}_multi"], dtype=bool)
    c_zero = np.where(m[:, None], c_raw, 0.0)
    c_fb = np.where(m[:, None], c_raw, p)
    c50 = _head_blend(p, c_raw, m, mode="convex50")
    return pfx, p, c_zero, c_fb, c50


def _extract_va_heads(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = _lsm(d["k8_plain"])
    c_raw = _lsm(d["k8_cent"])
    m = np.asarray(d["k8_multi"], dtype=bool)
    c_zero = np.where(m[:, None], c_raw, 0.0)
    c_fb = np.where(m[:, None], c_raw, p)
    c50 = _head_blend(p, c_raw, m, mode="convex50")
    return p, c_zero, c_fb, c50


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="runs/cache_audit/v60_vault")
    ap.add_argument("--g4-v2-dir", default="runs/cache_audit/wave4/g4_r2")
    ap.add_argument("--phi4-v1-dir", default="runs/cache_audit/wave4/phi4_v1")
    ap.add_argument("--phi4-v2-dir", default="runs/cache_audit/wave4/phi4_r2")
    ap.add_argument("--q14-dir", default="")
    ap.add_argument("--own3-only", action="store_true")
    ap.add_argument("--out-json", default="runs/v61_bicl_phi4_gpu/audit_wave4_own2_r2.json")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    cache_dir = Path(args.cache_dir)
    tdf = pd.read_csv(ROOT / "data/train.csv", dtype={"id": str}, keep_default_na=False)
    t_ids = tdf["id"].astype(str).tolist()
    y_tr = np.array([IDX[m] for m in tdf["model"].astype(str).tolist()], dtype=np.int64)
    p_tr = tdf["prompt_id"].astype(str).to_numpy()
    z_tr_base = _align(_load_npz(cache_dir / "train_6r_reflm_oof.npz"), t_ids, "train_6r_reflm")
    u_tr_base = _lsm(z_tr_base["u_6r_reflm"])
    g_tr_me = np.asarray(z_tr_base["g_me78"], dtype=np.int64)

    vdf = pd.read_parquet(cache_dir / "validation_vault_2700.parquet").reset_index(drop=True)
    v_ids = vdf["id"].astype(str).tolist()
    y_va = np.array([IDX[m] for m in vdf["model"].astype(str).tolist()], dtype=np.int64)
    p_va = vdf["prompt_sha256" if "prompt_sha256" in vdf.columns else "prompt"].astype(str).to_numpy()
    z_va_v60 = _align(_load_npz(cache_dir / "v60_best_vault_lp.npz"), v_ids, "v60_vault")
    u_va_v60 = _lsm(z_va_v60["best_pre_lp"])
    z_va_bicl = _align(_load_npz(cache_dir / "vault_bicl_oofs.npz"), v_ids, "vault_bicl")
    g_va_me = _build_hyb75_me_groups(
        cache_dir / "vault_q8_soup50_emb_fp16.npz",
        cache_dir / "vault_q8_base_emb_fp16.npz",
        v_ids,
    )

    g4_tr = _align(_load_npz(Path(args.g4_v2_dir) / "oof_train_bicl_g4_12b.npz"), t_ids, "g4_v2_tr")
    g4_va = _align(_load_npz(Path(args.g4_v2_dir) / "oof_vault_bicl_g4_12b.npz"), v_ids, "g4_v2_va")
    phi2_tr = _align(_load_npz(Path(args.phi4_v2_dir) / "oof_train_bicl_phi4_14b.npz"), t_ids, "phi4_v2_tr")
    phi2_va = _align(_load_npz(Path(args.phi4_v2_dir) / "oof_vault_bicl_phi4_14b.npz"), v_ids, "phi4_v2_va")

    has_phi1 = bool(args.phi4_v1_dir) and (Path(args.phi4_v1_dir) / "oof_vault_bicl_phi4_14b.npz").is_file()
    phi1_tr = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_train_bicl_phi4_14b.npz"), t_ids, "phi4_v1_tr") if has_phi1 else None
    phi1_va = _align(_load_npz(Path(args.phi4_v1_dir) / "oof_vault_bicl_phi4_14b.npz"), v_ids, "phi4_v1_va") if has_phi1 else None

    has_q14 = bool(args.q14_dir) and (Path(args.q14_dir) / "oof_vault_bicl_q14.npz").is_file()
    q14_tr = _align(_load_npz(Path(args.q14_dir) / "oof_train_bicl_q14.npz"), t_ids, "q14_v1_tr") if has_q14 else None
    q14_va = _align(_load_npz(Path(args.q14_dir) / "oof_vault_bicl_q14.npz"), v_ids, "q14_v1_va") if has_q14 else None

    out: dict[str, Any] = {"has_q14": has_q14}

    # === PART A: Standalone Zero-Exposure ===
    print("\n=== PART A: Standalone Zero-Exposure Head Decomposition ===", flush=True)
    part_a_tr: dict[str, Any] = {}
    part_a_va: dict[str, Any] = {}

    tr_items: list[tuple[str, dict[str, np.ndarray]]] = [("own_g4_v2", g4_tr), ("own_phi4_v2", phi2_tr)]
    if has_phi1 and phi1_tr is not None:
        tr_items.append(("own_phi4_v1", phi1_tr))
    if has_q14 and q14_tr is not None:
        tr_items.append(("own_q14_v1", q14_tr))

    for rlabel, d in tr_items:
        if "k1_plain" in d:
            part_a_tr[f"{rlabel}_k1"] = _metrics18(d["k1_plain"], y_tr)
        for pfx in ("k8", "me78"):
            if f"{pfx}_plain" not in d:
                continue
            for hm in ("plain", "cent", "blend015", "convex50"):
                m = _metrics18(_head_blend(d[f"{pfx}_plain"], d[f"{pfx}_cent"], d[f"{pfx}_multi"], mode=hm), y_tr)
                part_a_tr[f"{rlabel}_{pfx}_{hm}"] = m
                if hm in ("cent", "convex50"):
                    print(
                        f"  [TRAIN] {rlabel:12s} {pfx:4s} {hm:8s}: BA18={m['ba18']:.5f} NLL18={m['nll18']:.5f} | "
                        f"fable5={m['fable5']} f37={m['flash37']} sol={m['gpt56_sol']} luna={m['gpt56_luna']}",
                        flush=True,
                    )

    pub_c50_va: dict[str, np.ndarray] = {}
    for rn in ("phi4", "q14", "mistral", "gemma"):
        lp_r = _head_blend(
            z_va_bicl[f"p3_bicl_{rn}_k8_plain"],
            z_va_bicl[f"p3_bicl_{rn}_k8_cent"],
            z_va_bicl[f"p3_bicl_{rn}_k8_multi"],
            mode="convex50",
        )
        pub_c50_va[f"pub_{rn}"] = lp_r
        part_a_va[f"pub_{rn}_convex50"] = _metrics18(lp_r, y_va)

    va_items: list[tuple[str, dict[str, np.ndarray]]] = [("own_g4_v2", g4_va), ("own_phi4_v2", phi2_va)]
    if has_phi1 and phi1_va is not None:
        va_items.append(("own_phi4_v1", phi1_va))
    if has_q14 and q14_va is not None:
        va_items.append(("own_q14_v1", q14_va))

    own_c50_va: dict[str, np.ndarray] = {}
    for rlabel, d in va_items:
        if "k1_plain" in d:
            part_a_va[f"{rlabel}_k1"] = _metrics18(d["k1_plain"], y_va)
        for hm in ("plain", "cent", "blend015", "convex50"):
            lp_v = _head_blend(d["k8_plain"], d["k8_cent"], d["k8_multi"], mode=hm)
            mv = _metrics18(lp_v, y_va)
            part_a_va[f"{rlabel}_{hm}"] = mv
            if hm == "convex50":
                own_c50_va[rlabel] = lp_v
            if hm in ("cent", "convex50"):
                print(
                    f"  [VAULT] {rlabel:12s} k8   {hm:8s}: BA17={mv['ba17']:.5f} NLL17={mv['nll17']:.5f} BA18={mv['ba18']:.5f} | "
                    f"fable5={mv['fable5']} f37={mv['flash37']} sol={mv['gpt56_sol']} luna={mv['gpt56_luna']}",
                    flush=True,
                )

    corr_nodes = {**pub_c50_va, **own_c50_va, "v60_pre": u_va_v60}
    corr_mat = {
        a: {b: round(_center_corr(corr_nodes[a], corr_nodes[b]), 4) for b in corr_nodes}
        for a in own_c50_va
    }
    for rn, cmap in corr_mat.items():
        print(f"  [VAULT CORR] {rn:12s} vs: {cmap}", flush=True)

    # Extract per-reader heads
    _, g4_tr_p, g4_tr_cz, g4_tr_cf, g4_tr_c50 = _extract_tr_heads(g4_tr)
    _, p2_tr_p, p2_tr_cz, p2_tr_cf, p2_tr_c50 = _extract_tr_heads(phi2_tr)
    g4_va_p, g4_va_cz, g4_va_cf, g4_va_c50 = _extract_va_heads(g4_va)
    p2_va_p, p2_va_cz, p2_va_cf, p2_va_c50 = _extract_va_heads(phi2_va)

    own2_tr_c50 = _lsm(0.5 * g4_tr_c50 + 0.5 * p2_tr_c50)
    own2_va_c50 = _lsm(0.5 * g4_va_c50 + 0.5 * p2_va_c50)
    own2_va_cent = _lsm(0.5 * g4_va_cf + 0.5 * p2_va_cf)
    own2_va_c2575 = _lsm(0.5 * _head_blend(g4_va["k8_plain"], g4_va["k8_cent"], g4_va["k8_multi"], mode="convex25_75")
                         + 0.5 * _head_blend(phi2_va["k8_plain"], phi2_va["k8_cent"], phi2_va["k8_multi"], mode="convex25_75"))
    part_a_tr["own2_r2_eq_me78_c50"] = _metrics18(own2_tr_c50, y_tr)
    part_a_va["own2_r2_eq_c50"] = _metrics18(own2_va_c50, y_va)
    part_a_va["own2_r2_eq_cent"] = _metrics18(own2_va_cent, y_va)
    print(
        f"  [STANDALONE Own2_r2] TRAIN me78_c50={part_a_tr['own2_r2_eq_me78_c50']['ba18']:.5f} (NLL={part_a_tr['own2_r2_eq_me78_c50']['nll18']:.5f}) | "
        f"VAULT c50={part_a_va['own2_r2_eq_c50']['ba17']:.5f} (NLL17={part_a_va['own2_r2_eq_c50']['nll17']:.5f}) cent={part_a_va['own2_r2_eq_cent']['ba17']:.5f}",
        flush=True,
    )

    if has_q14 and q14_tr is not None and q14_va is not None:
        _, q14_tr_p, q14_tr_cz, q14_tr_cf, q14_tr_c50 = _extract_tr_heads(q14_tr)
        q14_va_p, q14_va_cz, q14_va_cf, q14_va_c50 = _extract_va_heads(q14_va)
        own3_tr_c50 = _lsm((g4_tr_c50 + p2_tr_c50 + q14_tr_c50) / 3.0)
        own3_va_c50 = _lsm((g4_va_c50 + p2_va_c50 + q14_va_c50) / 3.0)
        own3_va_cent = _lsm((g4_va_cf + p2_va_cf + q14_va_cf) / 3.0)
        part_a_tr["own3_eq_me78_c50"] = _metrics18(own3_tr_c50, y_tr)
        part_a_va["own3_eq_c50"] = _metrics18(own3_va_c50, y_va)
        part_a_va["own3_eq_cent"] = _metrics18(own3_va_cent, y_va)
        print(
            f"  [STANDALONE Own3   ] TRAIN me78_c50={part_a_tr['own3_eq_me78_c50']['ba18']:.5f} (NLL={part_a_tr['own3_eq_me78_c50']['nll18']:.5f}) | "
            f"VAULT c50={part_a_va['own3_eq_c50']['ba17']:.5f} (NLL17={part_a_va['own3_eq_c50']['nll17']:.5f}) cent={part_a_va['own3_eq_cent']['ba17']:.5f}",
            flush=True,
        )

    out["part_a"] = {"train": part_a_tr, "vault": part_a_va, "vault_corr": corr_mat}

    # === PART B: Official 5-fold StratifiedGroupKFold(prompt_id) CV on u_6r_reflm ===
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, p_tr))

    stack_specs: dict[str, list[np.ndarray]] = {}
    if not args.own3_only:
        stack_specs.update({
            "plus_phi4v2_2h": [u_tr_base, p2_tr_p, p2_tr_cz],
            "plus_own2r2_c50": [u_tr_base, g4_tr_c50, p2_tr_c50],
            "plus_own2r2_cent": [u_tr_base, g4_tr_cz, p2_tr_cz],
            "plus_own2r2_4h": [u_tr_base, g4_tr_p, g4_tr_cz, p2_tr_p, p2_tr_cz],
        })
    if has_q14 and q14_tr is not None:
        stack_specs["plus_q14v1_2h"] = [u_tr_base, q14_tr_p, q14_tr_cz]
        stack_specs["plus_own3_c50"] = [u_tr_base, g4_tr_c50, p2_tr_c50, q14_tr_c50]
        stack_specs["plus_own3_cent"] = [u_tr_base, g4_tr_cz, p2_tr_cz, q14_tr_cz]
        stack_specs["plus_own3_6h"] = [u_tr_base, g4_tr_p, g4_tr_cz, p2_tr_p, p2_tr_cz, q14_tr_p, q14_tr_cz]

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

    # === PART C: Zero-Tuning Read-Only Vault Blends on v60 ===
    c_blends_pre: dict[str, np.ndarray] = {}
    if not args.own3_only:
        w_own2_cent_tr = np.array(stack_w_meta["plus_own2r2_cent"]["w_mean"][1:], dtype=np.float64)
        w_own2_cent_rel = w_own2_cent_tr / max(w_own2_cent_tr.sum(), 1e-8)
        c_blends_pre.update({
            "phi4v2_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * p2_va_c50),
            "phi4v2_cent_w15": _lsm(0.85 * u_va_v60 + 0.15 * p2_va_cf),
            "own2r2_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * own2_va_c50),
            "own2r2_c50_w20": _lsm(0.80 * u_va_v60 + 0.20 * own2_va_c50),
            "own2r2_c50_w25": _lsm(0.75 * u_va_v60 + 0.25 * own2_va_c50),
            "own2r2_cent_w15": _lsm(0.85 * u_va_v60 + 0.15 * own2_va_cent),
            "own2r2_cent_w20": _lsm(0.80 * u_va_v60 + 0.20 * own2_va_cent),
            "own2r2_c2575_w20": _lsm(0.80 * u_va_v60 + 0.20 * own2_va_c2575),
            "own2r2_cvcent_w20": _lsm(0.80 * u_va_v60 + 0.20 * _lsm(w_own2_cent_rel[0] * g4_va_cf + w_own2_cent_rel[1] * p2_va_cf)),
        })
    if has_q14 and q14_va is not None:
        w3_tr = np.array(stack_w_meta["plus_own3_cent"]["w_mean"][1:], dtype=np.float64)
        w3_rel = w3_tr / max(w3_tr.sum(), 1e-8)
        own3_va_cvcent = _lsm(w3_rel[0] * g4_va_cf + w3_rel[1] * p2_va_cf + w3_rel[2] * q14_va_cf)
        c_blends_pre.update({
            "q14v1_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * q14_va_c50),
            "q14v1_cent_w15": _lsm(0.85 * u_va_v60 + 0.15 * q14_va_cf),
            "own3_c50_w15": _lsm(0.85 * u_va_v60 + 0.15 * own3_va_c50),
            "own3_c50_w20": _lsm(0.80 * u_va_v60 + 0.20 * own3_va_c50),
            "own3_cent_w15": _lsm(0.85 * u_va_v60 + 0.15 * own3_va_cent),
            "own3_cent_w20": _lsm(0.80 * u_va_v60 + 0.20 * own3_va_cent),
            "own3_cvcent_w15": _lsm(0.85 * u_va_v60 + 0.15 * own3_va_cvcent),
        })

    # === LAUNCH ALL EXACT SOFT-DP JOBS IN PARALLEL ===
    dp_jobs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "tr::base": (u_tr_base, g_tr_me),
        "va::v60_base": (u_va_v60, g_va_me),
    }
    for sname, lp_s in oof_stack_map.items():
        dp_jobs[f"tr::stack::{sname}"] = (lp_s, g_tr_me)
    for cname, lp_c in c_blends_pre.items():
        dp_jobs[f"va::blend::{cname}"] = (lp_c, g_va_me)

    dp_res = _run_dp_batch(dp_jobs, max_workers=args.workers)

    # === REPORT PART B ===
    print("\n=== PART B: Candidate B Official 5-Fold CV on u_6r_reflm ===", flush=True)
    dp_base_tr = dp_res["tr::base"]
    m_base_pre, m_base_dp = _metrics18(u_tr_base, y_tr), _metrics18(dp_base_tr, y_tr)
    print(f"  [BASE u_6r_reflm] preDP BA={m_base_pre['ba18']:.5f} NLL={m_base_pre['nll18']:.5f} | postDP BA={m_base_dp['ba18']:.5f} NLL={m_base_dp['nll18']:.5f}", flush=True)
    part_b: dict[str, Any] = {"base_pre": m_base_pre, "base_dp": m_base_dp}
    for sname, oof_s in oof_stack_map.items():
        dp_s = dp_res[f"tr::stack::{sname}"]
        mp, md = _metrics18(oof_s, y_tr), _metrics18(dp_s, y_tr)
        bp = _paired_prompt_bootstrap(u_tr_base, oof_s, y_tr, p_tr)
        bd = _paired_prompt_bootstrap(dp_base_tr, dp_s, y_tr, p_tr)
        part_b[sname] = {**stack_w_meta[sname], "pre": mp, "dp": md, "boot_pre": bp, "boot_dp": bd}
        print(
            f"  [STACK {sname:18s}] w={stack_w_meta[sname]['w_mean']} | "
            f"pre={mp['ba18']:.5f} ({bp['dBA_mean']:+.5f}, P={bp['P_dBA_gt0']:.3f}) NLL={mp['nll18']:.5f} | "
            f"postDP={md['ba18']:.5f} ({bd['dBA_mean']:+.5f}, P={bd['P_dBA_gt0']:.3f}) NLL={md['nll18']:.5f} (P_nll={bd['P_dNLL_lt0']:.3f})",
            flush=True,
        )
    out["part_b"] = part_b

    # === REPORT PART C ===
    print("\n=== PART C: Candidate A (v60 + Own Readers) Zero-Tuning Read-Only Vault ===", flush=True)
    dp_va_v60 = dp_res["va::v60_base"]
    m_v60_pre, m_v60_dp = _metrics18(u_va_v60, y_va), _metrics18(dp_va_v60, y_va)
    print(f"  [VAULT v60 base] pre17={m_v60_pre['ba17']:.5f} NLL17={m_v60_pre['nll17']:.5f} | dp17={m_v60_dp['ba17']:.5f} NLL17={m_v60_dp['nll17']:.5f} BA18={m_v60_dp['ba18']:.5f}", flush=True)
    part_c: dict[str, Any] = {"v60_pre": m_v60_pre, "v60_dp": m_v60_dp, "blends": {}}
    for cname, lp_mix in c_blends_pre.items():
        dp_mix = dp_res[f"va::blend::{cname}"]
        mp, md = _metrics18(lp_mix, y_va), _metrics18(dp_mix, y_va)
        bp = _paired_prompt_bootstrap(u_va_v60, lp_mix, y_va, p_va, exclude_qwen=True)
        bd = _paired_prompt_bootstrap(dp_va_v60, dp_mix, y_va, p_va, exclude_qwen=True)
        part_c["blends"][cname] = {"pre": mp, "dp": md, "boot_pre17": bp, "boot_dp17": bd}
        print(
            f"  [VAULT {cname:18s}] pre17={mp['ba17']:.5f} ({mp['ba17']-m_v60_pre['ba17']:+.5f}, NLL17={mp['nll17']:.5f}) | "
            f"dp17={md['ba17']:.5f} ({md['ba17']-m_v60_dp['ba17']:+.5f}, P={bd['P_dBA_gt0']:.3f}) NLL17={md['nll17']:.5f} (P_nll={bd['P_dNLL_lt0']:.3f})",
            flush=True,
        )
    out["part_c"] = part_c
    out["elapsed_s"] = round(time.time() - t0, 2)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved audit JSON -> {out_p} in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
