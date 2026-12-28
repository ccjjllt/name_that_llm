"""Fast local analyzer for:
  1. Pairing jiyujia/ntl-v60-diag-gpu `v60_diag_preds.npz` with local cached `vault_v59_stages.npz`
     (exact Delta_order, Delta_sparse, Delta_impure, and Pass-E clustering shootout pre-DP & post-DP!).
  2. Evaluating Wave-3 own Bi-Cluster OOFs (`own_phi4_v1`, `own_g4_12b_v1`) on official `train.csv`
     5-fold prompt-grouped CV + read-only `validation_vault_2700` (`2 own` vs `4 public` vs `6 BiCL`!).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax as sp_lsm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import ntllm.kaggle_submit_v1 as KS


def _lsm(z: np.ndarray) -> np.ndarray:
    return sp_lsm(np.asarray(z, dtype=np.float64), axis=1)


def _centered(lp: np.ndarray) -> np.ndarray:
    lp = _lsm(lp)
    return lp - lp.mean(axis=1, keepdims=True)


def _eval_lp(lp: np.ndarray, y: np.ndarray) -> dict[str, float]:
    lp = _lsm(lp)
    pred = lp.argmax(axis=1)
    C = len(KS.LABELS)
    rec, nll = [], []
    for c in range(C):
        m = (y == c)
        rec.append(float((pred[m] == c).mean()) if m.any() else float("nan"))
        nll.append(float(-lp[m, c].mean()) if m.any() else float("nan"))
    q_idx = KS.IDX["qwen3.8-max"]
    clean = [c for c in range(C) if c != q_idx and not math.isnan(rec[c])]
    all_v = [c for c in range(C) if not math.isnan(rec[c])]
    return {
        "BA18": round(float(np.mean([rec[c] for c in all_v])), 5),
        "NLL18": round(float(np.mean([nll[c] for c in all_v])), 5),
        "BA17": round(float(np.mean([rec[c] for c in clean])), 5),
        "NLL17": round(float(np.mean([nll[c] for c in clean])), 5),
    }


def _soft_dp(F, lp: np.ndarray, groups: np.ndarray) -> np.ndarray:
    buckets: dict[int, list[int]] = {}
    for i, g in enumerate(np.asarray(groups, dtype=np.int64).tolist()):
        buckets.setdefault(int(g), []).append(i)
    return _lsm(KS._apply_soft_dp_decode(
        F, _lsm(lp), list(buckets.values()), rho=0.05, kappa=400.0, rho_d=1.0,
        min_group_size=3, dp_temp=1.0, dp_lam=0.5, dp_lam_max=0.8,
    ))


def analyze_diag(diag_dir: Path, v59_npz: Path, out_json: Path | None = None) -> dict[str, Any]:
    F = KS.ntllm_imports()
    preds_p = diag_dir / "v60_diag_preds.npz"
    summ_p = diag_dir / "v60_diag_summary.json"
    dp = np.load(preds_p, allow_pickle=True)
    v59 = np.load(v59_npz, allow_pickle=True)
    s3c_all = _lsm(v59["stage3c_multi_orth_embed"])
    s6k_all = _lsm(v59["stage6k_kimi"])

    rows720 = dp["rows720"].astype(np.int64)
    y720 = dp["y720"].astype(np.int64)
    s6k_720 = _centered(s6k_all[rows720])
    s3c_720 = _centered(s3c_all[rows720])

    out: dict[str, Any] = {"diag_summary_exists": summ_p.is_file(), "passes_720": {}, "passE_sparse": {}}

    for tag, bkey, gkey in (
        ("PassA_orig", "blA", "g_orig720"),
        ("PassB_rand", "blB", "g_orig720"),
        ("PassC_clean9", "blC", "g_clean9"),
        ("PassD_impure9+9", "blD", "g_impure9"),
    ):
        bl = _lsm(dp[bkey])
        gr = dp[gkey].astype(np.int64)
        _, inv, cnts = np.unique(gr, return_inverse=True, return_counts=True)
        is_m = (cnts[inv] >= 2)[:, None]
        bc = _centered(bl)
        f6k = _lsm(np.where(is_m, 0.41 * s6k_720 + 0.56 * bc, 0.75 * s6k_720 + 0.21 * bc))
        f3c = _lsm(np.where(is_m, 0.41 * s3c_720 + 0.56 * bc, 0.75 * s3c_720 + 0.21 * bc))
        f6k_dp = _soft_dp(F, f6k, gr)
        out["passes_720"][tag] = {
            "phi_only": _eval_lp(bl, y720),
            "s3c_plus_phi": _eval_lp(f3c, y720),
            "s6k_plus_phi_preDP": _eval_lp(f6k, y720),
            "s6k_plus_phi_postDP": _eval_lp(f6k_dp, y720),
        }
        r = out["passes_720"][tag]
        print(f"[{tag:16s}] Phi={r['phi_only']['BA17']:.5f} | s3c+Phi={r['s3c_plus_phi']['BA17']:.5f} "
              f"| 6k+Phi preDP={r['s6k_plus_phi_preDP']['BA17']:.5f} postDP={r['s6k_plus_phi_postDP']['BA17']:.5f}")

    p7 = out["passes_720"]
    out["causal_deltas_6kPhi_postDP_BA17"] = {
        "Delta_order": round(p7["PassB_rand"]["s6k_plus_phi_postDP"]["BA17"] - p7["PassA_orig"]["s6k_plus_phi_postDP"]["BA17"], 5),
        "Delta_sparse": round(p7["PassC_clean9"]["s6k_plus_phi_postDP"]["BA17"] - p7["PassB_rand"]["s6k_plus_phi_postDP"]["BA17"], 5),
        "Delta_impure": round(p7["PassD_impure9+9"]["s6k_plus_phi_postDP"]["BA17"] - p7["PassC_clean9"]["s6k_plus_phi_postDP"]["BA17"], 5),
        "Delta_order_preDP": round(p7["PassB_rand"]["s6k_plus_phi_preDP"]["BA17"] - p7["PassA_orig"]["s6k_plus_phi_preDP"]["BA17"], 5),
        "Delta_sparse_preDP": round(p7["PassC_clean9"]["s6k_plus_phi_preDP"]["BA17"] - p7["PassB_rand"]["s6k_plus_phi_preDP"]["BA17"], 5),
        "Delta_impure_preDP": round(p7["PassD_impure9+9"]["s6k_plus_phi_preDP"]["BA17"] - p7["PassC_clean9"]["s6k_plus_phi_preDP"]["BA17"], 5),
    }
    print("CAUSAL DELTAS (6k+Phi BA17):", json.dumps(out["causal_deltas_6kPhi_postDP_BA17"]))

    # Pass E: Sparse real world comparison!
    if "rowsE" in dp.files:
        rowsE = dp["rowsE"].astype(np.int64)
        # Reconstruct yE via vault parquet or v59? Save vault labels lookup from summary or pass via parquet
        va_pq = ROOT / "data" / "validation_vault_2700.parquet"
        y_va = None
        if va_pq.is_file():
            vdf = pd.read_parquet(va_pq)
            y_va = np.array([KS.IDX[m] for m in vdf["model"].astype(str)], dtype=np.int64)
        elif "y" in v59.files:
            y_va = v59["y"].astype(np.int64)
        if y_va is not None:
            yE = y_va[rowsE]
            s6kE = _centered(s6k_all[rowsE])
            out["passE_sparse"]["v59_6k_unary"] = _eval_lp(s6k_all[rowsE], yE)
            for cname, gkey in (("hyb75_0625", "gE_hyb625"), ("me_78_62", "gE_me7862"),
                                ("me_80_65", "gE_me8065"), ("hyb75_inter_hv2", "gE_inter")):
                bkey = f"blE_{cname}"
                if bkey not in dp.files or gkey not in dp.files:
                    continue
                bl = _lsm(dp[bkey])
                gr = dp[gkey].astype(np.int64)
                mu = dp[f"muE_{cname}"].astype(bool) if f"muE_{cname}" in dp.files else None
                _, inv, cnts = np.unique(gr, return_inverse=True, return_counts=True)
                is_m = (mu if mu is not None else (cnts[inv] >= 2))[:, None]
                bc = _centered(bl)
                f6k = _lsm(np.where(is_m, 0.41 * s6kE + 0.56 * bc, 0.75 * s6kE + 0.21 * bc))
                f6k_dp = _soft_dp(F, f6k, gr)
                out["passE_sparse"][cname] = {
                    "phi_only": _eval_lp(bl, yE),
                    "s6k_plus_phi_preDP": _eval_lp(f6k, yE),
                    "s6k_plus_phi_postDP": _eval_lp(f6k_dp, yE),
                }
                rr = out["passE_sparse"][cname]
                print(f"[PassE {cname:16s}] Phi={rr['phi_only']['BA17']:.5f} | 6k+Phi preDP={rr['s6k_plus_phi_preDP']['BA17']:.5f} "
                      f"| postDP={rr['s6k_plus_phi_postDP']['BA17']:.5f}")

    if out_json is not None:
        out_json.write_text(json.dumps(out, indent=2))
    return out


def analyze_wave3(own_dirs: list[Path], v59_npz: Path, pub_bicl_npz: Path, vault_pq: Path | None = None) -> dict[str, Any]:
    """Compare own Wave-3 BiCL readers (2 own vs 4 public vs 6 super-ensemble) on train.csv OOF + read-only vault!"""
    out: dict[str, Any] = {"train_oof": {}, "vault_readonly": {}}
    tr_df = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str})
    tr_ids = tr_df["id"].astype(str).tolist()
    y_tr = np.array([KS.IDX[m] for m in tr_df["model"].astype(str)], dtype=np.int64)

    own_tr: dict[str, np.ndarray] = {}
    own_va: dict[str, np.ndarray] = {}
    for d in own_dirs:
        for p in sorted(d.rglob("oof_train_*.npz")):
            name = p.stem
            with np.load(p, allow_pickle=True) as z:
                z_ids = [str(x) for x in z["ids"].tolist()]
                pos = {eid: i for i, eid in enumerate(z_ids)}
                ord_i = [pos[eid] for eid in tr_ids]
                k_use = next((k for k in ("k8_blend", "blend015", "k8_blend015", "lp") if k in z.files), None)
                if k_use:
                    arr = _lsm(z[k_use][ord_i])
                    own_tr[name] = arr
                    out["train_oof"][name] = _eval_lp(arr, y_tr)
                    print(f"[Wave3 TRAIN OOF] {name}: {out['train_oof'][name]}")
        for p in sorted(d.rglob("oof_vault_*.npz")):
            name = p.stem
            with np.load(p, allow_pickle=True) as z:
                k_use = next((k for k in ("k8_blend", "blend015", "k8_blend015", "lp") if k in z.files), None)
                if k_use:
                    own_va[name] = _lsm(z[k_use])

    if len(own_tr) >= 2:
        names = sorted(own_tr.keys())
        eq_tr = _lsm(sum(own_tr[n] for n in names) / len(names))
        out["train_oof"]["own_equal_blend"] = _eval_lp(eq_tr, y_tr)
        print(f"[Wave3 TRAIN OOF] own_equal_blend ({names}): {out['train_oof']['own_equal_blend']}")

    if pub_bicl_npz.is_file() and v59_npz.is_file() and own_va:
        boof = np.load(pub_bicl_npz, allow_pickle=True)
        v59 = np.load(v59_npz, allow_pickle=True)
        y_va = None
        if vault_pq is not None and vault_pq.is_file():
            vdf = pd.read_parquet(vault_pq)
            y_va = np.array([KS.IDX[m] for m in vdf["model"].astype(str)], dtype=np.int64)
        elif "y" in v59.files:
            y_va = v59["y"].astype(np.int64)
        if y_va is not None:
            s6k = _centered(v59["stage6k_kimi"])
            w_pub = {"bicl_phi4": 0.2191, "bicl_q14": 0.2367, "bicl_mistral": 0.2830, "bicl_gemma": 0.2612}
            pub4 = _lsm(sum(w_pub[r] * _lsm(boof[f"p3_{r}_k8_blend015"]) for r in w_pub))
            for n, arr in sorted(own_va.items()):
                out["vault_readonly"][n] = _eval_lp(arr, y_va)
                print(f"[Wave3 VAULT] {n}: {out['vault_readonly'][n]}")
            own_eq = _lsm(sum(own_va.values()) / len(own_va))
            out["vault_readonly"]["own_bicl_only"] = _eval_lp(own_eq, y_va)
            out["vault_readonly"]["pub4_bicl_only"] = _eval_lp(pub4, y_va)
            out["vault_readonly"]["v59_plus_own_bicl"] = _eval_lp(_lsm(0.41 * s6k + 0.56 * _centered(own_eq)), y_va)
            out["vault_readonly"]["v59_plus_pub4_bicl"] = _eval_lp(_lsm(0.41 * s6k + 0.56 * _centered(pub4)), y_va)
            for w_own in (0.20, 0.30, 0.35, 0.40, 0.50):
                sup = _lsm(w_own * own_eq + (1.0 - w_own) * pub4)
                out["vault_readonly"][f"super6_wown{int(w_own*100)}_bicl_only"] = _eval_lp(sup, y_va)
                out["vault_readonly"][f"v59_plus_super6_wown{int(w_own*100)}"] = _eval_lp(_lsm(0.41 * s6k + 0.56 * _centered(sup)), y_va)
            for k, v in out["vault_readonly"].items():
                print(f"  {k:34s} -> BA17={v['BA17']:.5f} NLL17={v['NLL17']:.5f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-dir", type=Path, default=None)
    ap.add_argument("--own-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--v59-npz", type=Path, default=Path("/tmp/v60_vault_v59_tiny/vault_v59_stages.npz"))
    ap.add_argument("--pub-bicl-npz", type=Path, default=Path("/tmp/v60_vault_bicl_out/vault_bicl_oofs.npz"))
    ap.add_argument("--vault-pq", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    a = ap.parse_args()
    if a.diag_dir is not None:
        analyze_diag(a.diag_dir, a.v59_npz, a.out_json)
    if a.own_dirs:
        analyze_wave3(a.own_dirs, a.v59_npz, a.pub_bicl_npz, a.vault_pq)


if __name__ == "__main__":
    main()
