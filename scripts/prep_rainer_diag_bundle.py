"""Precompute minimal ~2 MB bundle for lean 1xT4 Phi-4 NF4 causal diagnostic on Colab."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ntllm.kaggle_submit_v1 as KS
import ntllm.bicl_stage as BS


def _eval_cl(g_true: np.ndarray, g_pred: np.ndarray) -> dict:
    cl: dict[int, list[int]] = {}
    for i, c in enumerate(g_pred.tolist()):
        cl.setdefault(int(c), []).append(i)
    imp = sum(len(rr) for rr in cl.values() if len(rr) >= 2 and len(np.unique(g_true[rr])) > 1)
    k2 = sum(len(rr) for rr in cl.values() if len(rr) >= 2)
    return {
        "n": int(len(g_true)), "n_cl": len(cl),
        "ari": round(float(adjusted_rand_score(g_true, g_pred)), 4),
        "imp_pct": round(100.0 * imp / max(len(g_true), 1), 2),
        "k2_pct": round(100.0 * k2 / max(len(g_true), 1), 1),
    }


def main() -> None:
    vpq = Path("/tmp/vault_2700/validation_vault_2700.parquet")
    if not vpq.is_file():
        hits = list(Path("/tmp/vault_2700").rglob("*.parquet"))
        assert hits, "validation_vault_2700.parquet missing under /tmp/vault_2700"
        vpq = hits[0]
    vdf = pd.read_parquet(vpq).reset_index(drop=True)
    v_ids = vdf["id"].astype(str).tolist()
    v_texts = vdf["text"].fillna("").astype(str).tolist()
    y_va = np.array([KS.IDX[m] for m in vdf["model"].astype(str)], dtype=np.int64)
    p_va = vdf["prompt_sha256"].astype(str).to_numpy() if "prompt_sha256" in vdf.columns else vdf["prompt"].astype(str).to_numpy()

    E_va_base = np.load("/tmp/v60_vault_bicl_out/vault_q8_base_emb_fp16.npz")["emb_fp16"].astype(np.float32)
    E_va_soup = np.load("/tmp/v60_vault_bicl_out/vault_q8_soup50_emb_fp16.npz")["emb_fp16"].astype(np.float32)
    G_blind_full = np.load("/tmp/v60_vault_bicl_out/vault_blind_groups.npy").astype(np.int64)

    # 40 full vault prompts = 720 rows (exact same seed/selection as run_v60_diag.py!)
    by_p: dict[str, list[int]] = {}
    for i, pr in enumerate(p_va.tolist()):
        by_p.setdefault(pr, []).append(i)
    full_prompts = [pr for pr, rr in sorted(by_p.items()) if len(rr) == 18 and len(np.unique(G_blind_full[rr])) == 1]
    rng = np.random.default_rng(20261227)
    sel_prompts = [full_prompts[j] for j in sorted(rng.choice(len(full_prompts), size=40, replace=False).tolist())]
    rows720 = np.array([i for pr in sel_prompts for i in by_p[pr]], dtype=np.int64)
    texts720 = [v_texts[i] for i in rows720]
    y720 = y_va[rows720]
    g_orig720 = G_blind_full[rows720]

    perm_B = np.arange(720, dtype=np.int64)
    for blk in range(40):
        s0 = blk * 18
        perm_B[s0:s0 + 18] = rng.permutation(perm_B[s0:s0 + 18])

    g_clean9 = np.empty(720, dtype=np.int64)
    halves_a, halves_b = [], []
    for blk in range(40):
        s0 = blk * 18
        p_loc = rng.permutation(18)
        ha, hb = s0 + p_loc[:9], s0 + p_loc[9:]
        g_clean9[ha] = 2 * blk; g_clean9[hb] = 2 * blk + 1
        halves_a.append(ha); halves_b.append(hb)

    g_impure9 = np.empty(720, dtype=np.int64)
    cid = 0
    for pair_idx in range(0, 40, 2):
        g_impure9[halves_a[pair_idx]] = cid; g_impure9[halves_a[pair_idx + 1]] = cid; cid += 1
        g_impure9[halves_b[pair_idx]] = cid; g_impure9[halves_b[pair_idx + 1]] = cid; cid += 1

    # Pass E: Sparse world k in {1,2,3,5,9} across all 150 vault prompts (~597 rows)
    rng_e = np.random.default_rng(999)
    rows_e_list = []
    for pr, rr in sorted(by_p.items()):
        k_draw = int(rng_e.choice([1, 2, 3, 5, 9], p=[0.20, 0.20, 0.20, 0.20, 0.20]))
        rows_e_list.extend(rng_e.choice(rr, size=min(k_draw, len(rr)), replace=False).tolist())
    rowsE = np.array(sorted(rows_e_list), dtype=np.int64)
    textsE = [v_texts[i] for i in rowsE]
    yE = y_va[rowsE]
    pE = p_va[rowsE]
    ShE = 0.75 * (E_va_soup[rowsE] @ E_va_soup[rowsE].T) + 0.25 * (E_va_base[rowsE] @ E_va_base[rowsE].T)
    gE_hyb625 = BS.capped_agglo(ShE, cap=18, thr=0.625)
    gE_me7862 = BS.capped_agglo(ShE, cap=18, thr=0.78, min_edge=0.62)
    gE_me8065 = BS.capped_agglo(ShE, cap=18, thr=0.80, min_edge=0.65)
    permE = rng_e.permutation(len(rowsE)).astype(np.int64)

    cl_stats = {
        "hyb75_0625": _eval_cl(pE, gE_hyb625),
        "me_78_62": _eval_cl(pE, gE_me7862),
        "me_80_65": _eval_cl(pE, gE_me8065),
    }
    print("Pass E clustering stats:", json.dumps(cl_stats, indent=2))

    out_dir = Path("/tmp/rainer_diag_stage")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "rainer_diag_bundle.npz",
        rows720=rows720, y720=y720, g_orig720=g_orig720, perm_B=perm_B,
        g_clean9=g_clean9, g_impure9=g_impure9,
        rowsE=rowsE, yE=yE, permE=permE,
        gE_hyb625=gE_hyb625, gE_me7862=gE_me7862, gE_me8065=gE_me8065,
    )
    (out_dir / "rainer_diag_texts.json").write_text(
        json.dumps({"texts720": texts720, "textsE": textsE, "labels": list(BS.LABELS), "cl_stats": cl_stats}),
        encoding="utf-8",
    )
    (out_dir / "bicl_reader.py").write_bytes(base64.b64decode(BS._BICL_READER_B64))
    for p in sorted(out_dir.iterdir()):
        print(f"  staged {p.name}: {p.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
