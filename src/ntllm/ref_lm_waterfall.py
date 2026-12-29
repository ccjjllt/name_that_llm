"""Multi-LM Reference Causal Likelihood Waterfall (Zero-Leakage 3-Tier Fusion).

Computes exact 24 token-level causal LM likelihood statistics (log-prob quantiles,
entropy, Fast-DetectGPT analytic curvature, surprisal z-score, log-rank, top-k
rates, first/second-half log-prob, bits-per-char) on mounted reference LMs
(Phi-4, Qwen3-14B-Base) and combines them with competition open-weight models
(GLM-5.3, GLM-5.3-Flash, Kimi-K3) via cross-model differences to cancel text
difficulty and form cross-lab perplexity fingerprints.

Verified on 194 blind worlds + Hard-Neg 10w on top of locked v59:
  - KINT3_2F_VOI (existing Kimi-K3 INT3 2-scalar + Phi4/Q14 + GLM/Flash):
      Kimi 4-ref AUC=0.94874 / AP=0.81097
      DUAL ALL194: +0.853 pp [176W/18L] BA, -0.01345 [184W/10L] NLL
  - T3_5LM_VOI_REAL (24-stat Kimi + Phi4/Q14 + GLM/Flash):
      DUAL ALL194: +0.878 pp [176W/18L] BA, -0.01779 [186W/8L] NLL
      S1   ALL194: +0.733 pp [172W/22L] BA, -0.01637 [185W/9L] NLL
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax as sp_lsm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

STAT24: tuple[str, ...] = (
    "n_tok", "lp_mean", "lp_std", "lp_q05", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "lp_min",
    "ent_mean", "ent_std", "fdg", "surprise_mean", "z_mean", "logrank_mean",
    "top1", "top5", "top20", "rank_ge100", "lp_mean_first", "lp_mean_second", "bpc", "tok_per_char",
)

DIFF_KEY_COLS: tuple[str, ...] = (
    "lp_mean", "lp_q50", "lp_q10", "lp_q90", "ent_mean", "fdg",
    "surprise_mean", "z_mean", "logrank_mean", "top1", "top5", "bpc", "tok_per_char",
)

_STAT24_IDX = {c: i for i, c in enumerate(STAT24)}
_DIFF_IDX = [_STAT24_IDX[c] for c in DIFF_KEY_COLS]
_LP_MEAN_IDX = _STAT24_IDX["lp_mean"]
_LP_SECOND_IDX = _STAT24_IDX["lp_mean_second"]


def stats_from_token_arrays(
    lp: np.ndarray,
    h: np.ndarray,
    m2: np.ndarray,
    rank: np.ndarray,
    n_chars: int,
) -> dict[str, float]:
    """Exact 24 per-text likelihood features matching ref_train_*_192.csv & pb115."""
    lp = np.asarray(lp, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    m2 = np.asarray(m2, dtype=np.float64)
    rank = np.asarray(rank, dtype=np.float64)
    n = int(lp.size)
    if n == 0:
        return {k: 0.0 for k in STAT24}
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    denom_c = float(max(int(n_chars), 1))
    return {
        "n_tok": float(n),
        "lp_mean": float(lp.mean()),
        "lp_std": float(lp.std()),
        "lp_q05": float(q[0]),
        "lp_q10": float(q[1]),
        "lp_q25": float(q[2]),
        "lp_q50": float(q[3]),
        "lp_q75": float(q[4]),
        "lp_q90": float(q[5]),
        "lp_min": float(lp.min()),
        "ent_mean": float(h.mean()),
        "ent_std": float(h.std()),
        "fdg": float((lp + h).sum() / np.sqrt(var.sum())),
        "surprise_mean": float((-lp - h).mean()),
        "z_mean": float(((lp + h) / np.sqrt(var)).mean()),
        "logrank_mean": float(np.log1p(rank).mean()),
        "top1": float((rank == 0).mean()),
        "top5": float((rank < 5).mean()),
        "top20": float((rank < 20).mean()),
        "rank_ge100": float((rank >= 100).mean()),
        "lp_mean_first": float(lp[:half].mean()),
        "lp_mean_second": float(lp[half:].mean()) if n > half else float(lp.mean()),
        "bpc": float(-lp.sum() / denom_c / np.log(2.0)),
        "tok_per_char": float(n / denom_c),
    }


def score_ref_lm_192(
    base_dir: str | Path,
    texts: Sequence[str],
    ids: Sequence[str],
    *,
    max_tok: int = 192,
    add_bos: bool = True,
    bs: int = 8,
    mem_frac: float = 0.88,
) -> pd.DataFrame:
    """Score exact 24 causal LM stats on up to `max_tok` tokens per text on GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    base_str = str(base_dir)
    tok = AutoTokenizer.from_pretrained(base_str, local_files_only=True)
    n_gpu = torch.cuda.device_count()
    max_mem = {
        i: f"{int(torch.cuda.get_device_properties(i).total_memory * mem_frac / 2**30)}GiB"
        for i in range(n_gpu)
    } if n_gpu > 0 else None
    kw: dict[str, Any] = dict(local_files_only=True, low_cpu_mem_usage=True)
    if n_gpu > 0:
        kw.update(device_map="auto", max_memory=max_mem)
    try:
        model = AutoModelForCausalLM.from_pretrained(base_str, dtype=torch.float16, **kw).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_str, torch_dtype=torch.float16, **kw).eval()

    first = next(model.parameters()).device
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)

    seqs: list[list[int]] = []
    for t in texts:
        x = tok(str(t), add_special_tokens=False, truncation=True, max_length=max_tok)["input_ids"]
        if add_bos and bos is not None:
            x = [bos] + x[:max_tok]
        else:
            x = x[:max_tok + 1]
        if len(x) < 2:
            x = [bos if bos is not None else pad, pad]
        seqs.append(x)

    order = np.argsort([len(x) for x in seqs], kind="stable")
    rows: list[dict[str, Any] | None] = [None] * len(texts)
    done = 0
    cur_bs = int(bs)
    with torch.inference_mode():
        while done < len(order):
            end = min(len(order), done + cur_bs)
            idx = order[done:end]
            width = max(len(seqs[i]) for i in idx)
            inp = torch.full((len(idx), width), pad, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                L = len(seqs[i])
                inp[r, :L] = torch.tensor(seqs[i], dtype=torch.long)
                att[r, :L] = 1
            try:
                logits = model(input_ids=inp.to(first), attention_mask=att.to(first), use_cache=False).logits
                for r, i in enumerate(idx):
                    L = len(seqs[i]) - 1
                    lg = logits[r, :L, :].float()
                    tg = inp[r, 1:L + 1].to(lg.device)
                    lsm = torch.log_softmax(lg, dim=-1)
                    p = lsm.exp()
                    lp = lsm.gather(-1, tg[:, None])[:, 0]
                    h = -(p * lsm).sum(dim=-1)
                    m2 = (p * (lsm * lsm)).sum(dim=-1)
                    rank = (lsm > lp[:, None]).sum(dim=-1)
                    st = stats_from_token_arrays(
                        lp.cpu().numpy(), h.cpu().numpy(), m2.cpu().numpy(), rank.cpu().numpy(), len(texts[i])
                    )
                    st["id"] = str(ids[i])
                    rows[i] = st
                del logits
                done = end
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)

    del model
    gc.collect()
    if n_gpu > 0:
        torch.cuda.empty_cache()
    _ = time.time() - t0
    return pd.DataFrame(rows)[["id"] + list(STAT24)]


def align_stat24(df: pd.DataFrame, target_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Align a STAT24 dataframe to `target_ids`. Returns (X [N, 24], present_mask [N])."""
    d = df.copy()
    d["id"] = d["id"].astype(str)
    d = d.drop_duplicates(subset=["id"], keep="last").set_index("id")
    N = len(target_ids)
    X = np.zeros((N, len(STAT24)), dtype=np.float64)
    present = np.zeros(N, dtype=bool)
    vals_map = d[list(STAT24)]
    for i, tid in enumerate(target_ids):
        st = str(tid)
        if st in vals_map.index:
            v = vals_map.loc[st].to_numpy(dtype=np.float64)
            if np.isfinite(v).all():
                X[i] = v
                present[i] = True
    return X, present


def _pdiff(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A[:, _DIFF_IDX] - B[:, _DIFF_IDX]


def build_feature_tier(
    tier: int,
    X_phi4: np.ndarray,
    X_q14: np.ndarray,
    *,
    X_glm: np.ndarray | None = None,
    X_fla: np.ndarray | None = None,
    X_pair: np.ndarray | None = None,
    X_kimi: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact cross-LM feature matrix for tier in {1, 2, 3, 4}:
      1: Ref2 only (Phi-4 + Q14 + 13 diffs = 61d)
      2: 4-LM (Ref2 + GLM-5.3 + Flash + paired + 5x13 cross-LM diffs)
      3: 3-LM Kimi+Ref2 (Ref2 + Kimi [2d INT3 or 24d Q2] + diffs)
      4: 5-LM Full (4-LM + Kimi [2d INT3 or 24d Q2] + diffs to Ref2 & GLM/Flash)
    """
    X_t1 = np.hstack([X_phi4, X_q14, _pdiff(X_phi4, X_q14)])
    if tier == 1:
        return X_t1

    if tier in (2, 4):
        assert X_glm is not None and X_fla is not None
        parts = [X_t1, X_glm, X_fla]
        if X_pair is not None and X_pair.shape[1] > 0:
            parts.append(X_pair)
        parts.extend([
            _pdiff(X_glm, X_fla),
            _pdiff(X_glm, X_phi4),
            _pdiff(X_glm, X_q14),
            _pdiff(X_fla, X_phi4),
            _pdiff(X_fla, X_q14),
        ])
        X_t2 = np.hstack(parts)
        if tier == 2:
            return X_t2
    else:
        X_t2 = None

    assert X_kimi is not None
    if X_kimi.shape[1] == len(STAT24):
        k_diff_ref = np.hstack([_pdiff(X_kimi, X_phi4), _pdiff(X_kimi, X_q14)])
        k_diff_glm = (
            np.hstack([_pdiff(X_kimi, X_glm), _pdiff(X_kimi, X_fla)])
            if (tier == 4 and X_glm is not None and X_fla is not None) else None
        )
    else:
        # 2-scalar Kimi-K3 INT3 [kimi_mean, kimi_tail16]
        k_diff_ref = np.column_stack([
            X_kimi[:, 0] - X_phi4[:, _LP_MEAN_IDX], X_kimi[:, 1] - X_phi4[:, _LP_SECOND_IDX],
            X_kimi[:, 0] - X_q14[:, _LP_MEAN_IDX],  X_kimi[:, 1] - X_q14[:, _LP_SECOND_IDX],
            X_kimi[:, 1] - X_kimi[:, 0],
        ])
        k_diff_glm = (
            np.column_stack([
                X_kimi[:, 0] - X_glm[:, _LP_MEAN_IDX], X_kimi[:, 1] - X_glm[:, _LP_SECOND_IDX],
                X_kimi[:, 0] - X_fla[:, _LP_MEAN_IDX], X_kimi[:, 1] - X_fla[:, _LP_SECOND_IDX],
            ])
            if (tier == 4 and X_glm is not None and X_fla is not None) else None
        )

    if tier == 3:
        return np.hstack([X_t1, X_kimi, k_diff_ref])
    assert tier == 4 and X_t2 is not None and k_diff_glm is not None
    return np.hstack([X_t2, X_kimi, k_diff_ref, k_diff_glm])


def fit_predict_18way_oof_and_test(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    C: int,
    *,
    tr_mask: np.ndarray | None = None,
    X_te: np.ndarray | None = None,
    te_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit balanced 0.60*LR + 0.40*HGB 18-class head in 5-fold CV + full-train deploy."""
    N = len(y_tr)
    m_tr = np.ones(N, dtype=bool) if tr_mask is None else np.asarray(tr_mask, dtype=bool)
    oof_lr = np.zeros((N, C), dtype=np.float64)
    oof_hg = np.zeros((N, C), dtype=np.float64)

    for fi, (tr, va) in enumerate(folds):
        tr_m = np.asarray(tr, dtype=np.int64)[m_tr[tr]]
        va_m = np.asarray(va, dtype=np.int64)[m_tr[va]]
        if tr_m.size < 40 or va_m.size == 0:
            continue
        sc = RobustScaler()
        Xtr = np.clip(sc.fit_transform(X_tr[tr_m]), -8.0, 8.0)
        Xva = np.clip(sc.transform(X_tr[va_m]), -8.0, 8.0)

        clf_lr = LogisticRegression(C=0.15, max_iter=1000, class_weight="balanced", random_state=42 + fi)
        clf_lr.fit(Xtr, y_tr[tr_m])
        p_lr = np.full((len(va_m), C), 1e-12, dtype=np.float64)
        p_lr[:, clf_lr.classes_] = np.clip(clf_lr.predict_proba(Xva), 1e-12, 1.0)
        oof_lr[va_m] = np.log(p_lr)

        clf_hg = HistGradientBoostingClassifier(
            max_iter=180, max_depth=4, learning_rate=0.04, min_samples_leaf=25,
            l2_regularization=2.0, random_state=142 + fi,
        )
        clf_hg.fit(Xtr, y_tr[tr_m])
        p_hg = np.full((len(va_m), C), 1e-12, dtype=np.float64)
        p_hg[:, clf_hg.classes_] = np.clip(clf_hg.predict_proba(Xva), 1e-12, 1.0)
        oof_hg[va_m] = np.log(p_hg)

    oof_mix = sp_lsm(0.60 * sp_lsm(oof_lr, axis=1) + 0.40 * sp_lsm(oof_hg, axis=1), axis=1)

    te_mix: np.ndarray | None = None
    if X_te is not None:
        Nt = len(X_te)
        m_te = np.ones(Nt, dtype=bool) if te_mask is None else np.asarray(te_mask, dtype=bool)
        te_mix = np.zeros((Nt, C), dtype=np.float64)
        if m_tr.sum() >= 40 and m_te.any():
            sc_f = RobustScaler()
            Xtr_f = np.clip(sc_f.fit_transform(X_tr[m_tr]), -8.0, 8.0)
            Xte_f = np.clip(sc_f.transform(X_te[m_te]), -8.0, 8.0)

            clf_lr = LogisticRegression(C=0.15, max_iter=1000, class_weight="balanced", random_state=42)
            clf_lr.fit(Xtr_f, y_tr[m_tr])
            p_lr = np.full((int(m_te.sum()), C), 1e-12, dtype=np.float64)
            p_lr[:, clf_lr.classes_] = np.clip(clf_lr.predict_proba(Xte_f), 1e-12, 1.0)

            clf_hg = HistGradientBoostingClassifier(
                max_iter=180, max_depth=4, learning_rate=0.04, min_samples_leaf=25,
                l2_regularization=2.0, random_state=142,
            )
            clf_hg.fit(Xtr_f, y_tr[m_tr])
            p_hg = np.full((int(m_te.sum()), C), 1e-12, dtype=np.float64)
            p_hg[:, clf_hg.classes_] = np.clip(clf_hg.predict_proba(Xte_f), 1e-12, 1.0)

            te_mix[m_te] = sp_lsm(
                0.60 * sp_lsm(np.log(p_lr), axis=1) + 0.40 * sp_lsm(np.log(p_hg), axis=1),
                axis=1,
            )
    return oof_mix, te_mix


def fit_predict_kimi_bin_llr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    tr_mask: np.ndarray,
    X_te: np.ndarray | None = None,
    te_mask: np.ndarray | None = None,
    kimi_col: int = 16,
) -> tuple[np.ndarray, np.ndarray | None]:
    """5-fold prompt-grouped + full-train binary Kimi-vs-nonKimi Bayes LLR."""
    N = len(y_tr)
    m_tr = np.asarray(tr_mask, dtype=bool)
    y_bin = (y_tr == kimi_col).astype(np.int64)
    oof_llr = np.zeros(N, dtype=np.float64)

    for fi, (tr, va) in enumerate(folds):
        tr_m = np.asarray(tr, dtype=np.int64)[m_tr[tr]]
        va_m = np.asarray(va, dtype=np.int64)[m_tr[va]]
        if tr_m.size < 40 or va_m.size == 0 or y_bin[tr_m].sum() < 5:
            continue
        sc = RobustScaler()
        Xtr = np.clip(sc.fit_transform(X_tr[tr_m]), -8.0, 8.0)
        Xva = np.clip(sc.transform(X_tr[va_m]), -8.0, 8.0)
        pi = max(float(y_bin[tr_m].mean()), 1e-4)
        prior_lo = float(np.log(pi / (1.0 - pi)))
        clf_lr = LogisticRegression(C=0.25, max_iter=1000, random_state=42 + fi)
        clf_lr.fit(Xtr, y_bin[tr_m])
        p_lr = np.clip(clf_lr.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)
        clf_hg = HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=20,
            l2_regularization=2.0, random_state=142 + fi,
        )
        clf_hg.fit(Xtr, y_bin[tr_m])
        p_hg = np.clip(clf_hg.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)
        p_m = 0.50 * p_lr + 0.50 * p_hg
        oof_llr[va_m] = np.clip(np.log(p_m / (1.0 - p_m)) - prior_lo, -6.5, 6.5)

    te_llr: np.ndarray | None = None
    if X_te is not None:
        Nt = len(X_te)
        m_te = np.ones(Nt, dtype=bool) if te_mask is None else np.asarray(te_mask, dtype=bool)
        te_llr = np.zeros(Nt, dtype=np.float64)
        if m_tr.sum() >= 40 and y_bin[m_tr].sum() >= 5 and m_te.any():
            sc_f = RobustScaler()
            Xtr_f = np.clip(sc_f.fit_transform(X_tr[m_tr]), -8.0, 8.0)
            Xte_f = np.clip(sc_f.transform(X_te[m_te]), -8.0, 8.0)
            pi = max(float(y_bin[m_tr].mean()), 1e-4)
            prior_lo = float(np.log(pi / (1.0 - pi)))
            clf_lr = LogisticRegression(C=0.25, max_iter=1000, random_state=42)
            clf_lr.fit(Xtr_f, y_bin[m_tr])
            p_lr = np.clip(clf_lr.predict_proba(Xte_f)[:, 1], 1e-6, 1.0 - 1e-6)
            clf_hg = HistGradientBoostingClassifier(
                max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=20,
                l2_regularization=2.0, random_state=142,
            )
            clf_hg.fit(Xtr_f, y_bin[m_tr])
            p_hg = np.clip(clf_hg.predict_proba(Xte_f)[:, 1], 1e-6, 1.0 - 1e-6)
            p_m = 0.50 * p_lr + 0.50 * p_hg
            te_llr[m_te] = np.clip(np.log(p_m / (1.0 - p_m)) - prior_lo, -6.5, 6.5)
    return oof_llr, te_llr


def fit_apply_tiered_scalars(
    base_oof: np.ndarray,
    tier_oofs: dict[int, np.ndarray],
    tier_ids_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    C: int,
    *,
    base_te: np.ndarray | None = None,
    tier_tes: dict[int, np.ndarray] | None = None,
    tier_ids_te: np.ndarray | None = None,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """5-fold cross-fit & full-train deploy of per-tier non-negative scalars beta_t."""
    base_oof = sp_lsm(np.asarray(base_oof, dtype=np.float64), axis=1)
    uniq_t = sorted(int(t) for t in np.unique(tier_ids_tr) if int(t) > 0)
    t2k = {t: k for k, t in enumerate(uniq_t)}
    K_t = len(uniq_t)
    N = len(y_tr)
    if K_t == 0:
        return base_oof, (sp_lsm(base_te, axis=1) if base_te is not None else None), {"betas": {}}

    A_tr = np.zeros((N, C), dtype=np.float64)
    T_tr = np.full(N, -1, dtype=np.int64)
    for t in uniq_t:
        m = (tier_ids_tr == t)
        lp_c = tier_oofs[t] - tier_oofs[t].mean(axis=1, keepdims=True)
        A_tr[m] = lp_c[m]
        T_tr[m] = t2k[t]

    def _bal_w(yy: np.ndarray) -> np.ndarray:
        cnt = np.bincount(yy, minlength=C).astype(np.float64)
        inv = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1.0), 0.0)
        w = inv[yy]
        return w / max(float(w.sum()), 1e-12)

    def _fit_subset(idxs: np.ndarray) -> np.ndarray:
        w = _bal_w(y_tr[idxs])
        rows = np.arange(len(idxs))
        b_s, a_s, t_s, y_s = base_oof[idxs], A_tr[idxs], T_tr[idxs], y_tr[idxs]
        act = (t_s >= 0)

        def _fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            sc = np.where(act, x[np.maximum(t_s, 0)], 0.0)
            Z = b_s + sc[:, None] * a_s
            lp = sp_lsm(Z, axis=1)
            loss = float(-np.sum(w * lp[rows, y_s]) + 0.5 * lam * float(np.sum(x * x)))
            q = np.exp(lp)
            q[rows, y_s] -= 1.0
            per_row = np.sum((q * w[:, None]) * a_s, axis=1)
            g = np.bincount(t_s[act], weights=per_row[act], minlength=K_t) + lam * x
            return loss, g

        res = minimize(_fg, np.zeros(K_t, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=[(0.0, 5.0)] * K_t)
        return res.x.copy()

    oof_out = base_oof.copy()
    fold_b = np.zeros((len(folds), K_t), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        tr_i = np.asarray(tr, dtype=np.int64)
        va_i = np.asarray(va, dtype=np.int64)
        bh = _fit_subset(tr_i)
        fold_b[fi] = bh
        tv = T_tr[va_i]
        sc_v = np.where(tv >= 0, bh[np.maximum(tv, 0)], 0.0)
        oof_out[va_i] = sp_lsm(base_oof[va_i] + sc_v[:, None] * A_tr[va_i], axis=1)

    b_full = _fit_subset(np.arange(N, dtype=np.int64))
    te_out: np.ndarray | None = None
    if base_te is not None and tier_tes is not None and tier_ids_te is not None:
        base_te_n = sp_lsm(np.asarray(base_te, dtype=np.float64), axis=1)
        Nt = len(base_te_n)
        Z_te = base_te_n.copy()
        for t in uniq_t:
            if t not in tier_tes:
                continue
            m = (tier_ids_te == t)
            if m.any():
                lp_c = tier_tes[t] - tier_tes[t].mean(axis=1, keepdims=True)
                Z_te[m] += float(b_full[t2k[t]]) * lp_c[m]
        te_out = sp_lsm(Z_te, axis=1)

    meta = {
        "tiers": uniq_t,
        "beta_full": {int(t): round(float(b_full[t2k[t]]), 5) for t in uniq_t},
        "beta_fold_mean": {int(t): round(float(fold_b[:, t2k[t]].mean()), 5) for t in uniq_t},
        "beta_fold_std": {int(t): round(float(fold_b[:, t2k[t]].std()), 5) for t in uniq_t},
    }
    return oof_out, te_out, meta


def run_ref_lm_192_subprocess(
    base_dir: str | Path,
    query_csv: str | Path,
    out_csv: str | Path,
    work_dir: str | Path,
    *,
    max_tok: int = 192,
    add_bos: bool = True,
    bs: int = 8,
    src_root: str | Path | None = None,
    timeout_s: float | None = None,
) -> pd.DataFrame:
    """Run `score_ref_lm_192` in an isolated GPU subprocess so zero VRAM leaks.

    NOTE: NEVER call `.resolve()` on `__file__` here because Kaggle flat dataset
    mounts use a symlink (`/kaggle/temp/ntllm_src/ntllm -> /kaggle/input/...`)
    and `.resolve()` strips the symlink and breaks `import ntllm`!
    """
    import os
    import subprocess
    import sys

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    out_p = Path(out_csv)
    wpy = wd / f"_ref_lm_sub_{out_p.stem}.py"
    pkg_parent = str(src_root) if src_root is not None else str(Path(__file__).parent.parent)
    wpy.write_text(
        "import sys, pandas as pd\n"
        f"if {pkg_parent!r} not in sys.path: sys.path.insert(0, {pkg_parent!r})\n"
        "from ntllm.ref_lm_waterfall import score_ref_lm_192\n"
        f"df = pd.read_csv({str(query_csv)!r}, dtype={{'id': str}}, keep_default_na=False)\n"
        f"out = score_ref_lm_192({str(base_dir)!r}, df['text'].fillna('').astype(str).tolist(), "
        f"df['id'].astype(str).tolist(), max_tok={int(max_tok)}, add_bos={bool(add_bos)}, bs={int(bs)})\n"
        f"out.to_csv({str(out_p)!r}, index=False)\n",
        encoding="utf-8",
    )
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = pkg_parent + (os.pathsep + prev_pp if prev_pp else "")
    env = dict(
        os.environ,
        PYTHONPATH=pp,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    subprocess.run(
        [sys.executable, "-u", str(wpy)],
        env=env,
        check=True,
        timeout=(max(60.0, float(timeout_s)) if timeout_s is not None else None),
    )
    return pd.read_csv(out_p, dtype={"id": str})


def build_live_pb115_blocks(
    X_phi4: np.ndarray,
    X_q14: np.ndarray,
    X_pb115: np.ndarray,
    X_g37: np.ndarray,
    X_kint3: np.ndarray,
    pb_names: Sequence[str],
    g37_names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Zero-shift live feature blocks matching `pb_train_int4_d9.parquet` + `train_kimi_int3_oof.npz`."""
    pb_l = list(pb_names)
    g37_l = list(g37_names)
    shared_pb = [
        (col, pb_l.index(f"glm53:{col}"), pb_l.index(f"flash:{col}"), _STAT24_IDX[col])
        for col in ("lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "ent_mean", "fdg", "top1", "bpc")
        if f"glm53:{col}" in pb_l and f"flash:{col}" in pb_l
    ]
    shared_g37 = [
        (col, g37_l.index(f"glm53:{col}"), _STAT24_IDX[col])
        for col in ("lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "ent_mean", "fdg", "top1", "bpc")
        if f"glm53:{col}" in g37_l
    ]
    i_gm = g37_l.index("glm53:lp_mean")
    i_gt = g37_l.index("glm53:lp_tail32") if "glm53:lp_tail32" in g37_l else i_gm
    i_gm_pb = pb_l.index("glm53:lp_mean")
    i_gt_pb = pb_l.index("glm53:lp_tail32") if "glm53:lp_tail32" in pb_l else i_gm_pb
    i_fm = pb_l.index("flash:lp_mean")
    i_ft = pb_l.index("flash:lp_tail32") if "flash:lp_tail32" in pb_l else i_fm

    X_t1 = np.hstack([X_phi4, X_q14, _pdiff(X_phi4, X_q14)])
    d_g_p4 = np.column_stack([X_pb115[:, gi] - X_phi4[:, si] for _, gi, _, si in shared_pb])
    d_g_q14 = np.column_stack([X_pb115[:, gi] - X_q14[:, si] for _, gi, _, si in shared_pb])
    d_f_p4 = np.column_stack([X_pb115[:, fi] - X_phi4[:, si] for _, _, fi, si in shared_pb])
    d_f_q14 = np.column_stack([X_pb115[:, fi] - X_q14[:, si] for _, _, fi, si in shared_pb])
    X_t2_pb = np.hstack([X_t1, X_pb115, d_g_p4, d_g_q14, d_f_p4, d_f_q14])

    d_g37_p4 = np.column_stack([X_g37[:, gi] - X_phi4[:, si] for _, gi, si in shared_g37])
    d_g37_q14 = np.column_stack([X_g37[:, gi] - X_q14[:, si] for _, gi, si in shared_g37])
    X_t2_g37 = np.hstack([X_t1, X_g37, d_g37_p4, d_g37_q14])

    kd_ref = np.column_stack([
        X_kint3[:, 0] - X_phi4[:, _LP_MEAN_IDX], X_kint3[:, 1] - X_phi4[:, _LP_SECOND_IDX],
        X_kint3[:, 0] - X_q14[:, _LP_MEAN_IDX],  X_kint3[:, 1] - X_q14[:, _LP_SECOND_IDX],
        X_kint3[:, 1] - X_kint3[:, 0],
    ])
    kd_g37 = np.column_stack([X_kint3[:, 0] - X_g37[:, i_gm], X_kint3[:, 1] - X_g37[:, i_gt]])
    kd_gpb = np.column_stack([X_kint3[:, 0] - X_pb115[:, i_gm_pb], X_kint3[:, 1] - X_pb115[:, i_gt_pb]])
    kd_fla = np.column_stack([X_kint3[:, 0] - X_pb115[:, i_fm], X_kint3[:, 1] - X_pb115[:, i_ft]])

    return {
        "t1_ref2": X_t1,
        "t2_pb115": X_t2_pb,
        "t2_g37": X_t2_g37,
        "t3_k_ref2": np.hstack([X_t1, X_kint3, kd_ref]),
        "t4_k_g37": np.hstack([X_t2_g37, X_kint3, kd_ref, kd_g37]),
        "t4_k_pb115": np.hstack([X_t2_pb, X_kint3, kd_ref, kd_gpb, kd_fla]),
    }


LOO_DIFF_COLS_PB: tuple[str, ...] = (
    "glm53:lp_mean", "glm53:lp_q50", "glm53:fdg", "glm53:bpc", "glm53:ent_mean", "glm53:top1",
    "flash:lp_mean", "flash:lp_q50", "flash:fdg", "flash:bpc", "flash:ent_mean", "flash:top1",
    "pair:lp_mean_diff", "pair:lp_q50_diff", "pair:fdg_diff", "pair:bpc_diff",
)
LOO_DIFF_COLS_G37: tuple[str, ...] = (
    "glm53:lp_mean", "glm53:lp_q50", "glm53:fdg", "glm53:bpc", "glm53:ent_mean", "glm53:top1",
)
LOO_DIFF_COLS_REF: tuple[str, ...] = ("lp_mean", "fdg", "bpc", "ent_mean", "top1")


def cluster_loo_diff(
    X: np.ndarray,
    groups: np.ndarray,
    valid_mask: np.ndarray,
    *,
    shrink: bool = True,
) -> np.ndarray:
    """Zero-DOF Bayesian-shrunk leave-one-out prompt-panel contrast.

    For each valid row `i` in cluster `C` of size `m` (counting valid peers),
    computes `w_m * (x_i - mean_{j in C, j != i, valid[j]} x_j)` with
    `w_m = (m - 1) / (m + 1)` when `shrink=True` (else `1.0`). Rows with no
    other valid cluster peer (`m <= 1`) receive exact `0.0`.
    """
    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups).ravel()
    valid = np.asarray(valid_mask, dtype=bool).ravel()
    out = np.zeros_like(X, dtype=np.float64)
    if X.shape[0] == 0:
        return out
    buckets: dict[Any, list[int]] = {}
    for i, (g, ok) in enumerate(zip(groups.tolist(), valid.tolist())):
        if ok:
            buckets.setdefault(g, []).append(i)
    for idxs in buckets.values():
        m = len(idxs)
        if m < 2:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        sub = X[arr]
        tot = sub.sum(axis=0, keepdims=True)
        loo_mean = (tot - sub) / float(m - 1)
        w_m = float(m - 1) / float(m + 1) if shrink else 1.0
        out[arr] = w_m * (sub - loo_mean)
    return out


def build_live_pb115_loo_blocks(
    X_phi4: np.ndarray,
    X_q14: np.ndarray,
    X_pb115: np.ndarray,
    X_g37: np.ndarray,
    X_kint3: np.ndarray,
    pb_names: Sequence[str],
    g37_names: Sequence[str],
    groups: np.ndarray,
    *,
    valid_pb: np.ndarray,
    valid_g37: np.ndarray,
    valid_kimi: np.ndarray,
    base_blocks: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Append Bayesian-shrunk LOO panel contrasts to all live PB115/G37/Kimi tiers."""
    base = base_blocks if base_blocks is not None else build_live_pb115_blocks(
        X_phi4, X_q14, X_pb115, X_g37, X_kint3, pb_names, g37_names,
    )
    pb_l = list(pb_names)
    g37_l = list(g37_names)
    pb_k = [pb_l.index(c) for c in LOO_DIFF_COLS_PB if c in pb_l]
    g37_k = [g37_l.index(c) for c in LOO_DIFF_COLS_G37 if c in g37_l]
    ref_k = [_STAT24_IDX[c] for c in LOO_DIFF_COLS_REF]
    i_gm_pb = pb_l.index("glm53:lp_mean")
    i_fm_pb = pb_l.index("flash:lp_mean")
    i_gm_g37 = g37_l.index("glm53:lp_mean")

    X_core_ref2 = np.hstack([
        X_phi4[:, ref_k],
        X_q14[:, ref_k],
        X_phi4[:, [_LP_MEAN_IDX]] - X_q14[:, [_LP_MEAN_IDX]],
    ])
    X_core_pb = np.hstack([
        X_pb115[:, pb_k],
        X_phi4[:, ref_k],
        X_q14[:, ref_k],
        X_pb115[:, [i_gm_pb]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_pb115[:, [i_fm_pb]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_pb115[:, [i_gm_pb]] - X_q14[:, [_LP_MEAN_IDX]],
        X_pb115[:, [i_fm_pb]] - X_q14[:, [_LP_MEAN_IDX]],
    ])
    X_core_g37 = np.hstack([
        X_g37[:, g37_k],
        X_phi4[:, ref_k],
        X_q14[:, ref_k],
        X_g37[:, [i_gm_g37]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_g37[:, [i_gm_g37]] - X_q14[:, [_LP_MEAN_IDX]],
    ])
    X_core_k_ref2 = np.hstack([
        X_core_ref2,
        X_kint3,
        X_kint3[:, [0]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_kint3[:, [0]] - X_q14[:, [_LP_MEAN_IDX]],
    ])
    X_core_k_g37 = np.hstack([
        X_core_g37,
        X_kint3,
        X_kint3[:, [0]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_kint3[:, [0]] - X_q14[:, [_LP_MEAN_IDX]],
        X_kint3[:, [0]] - X_g37[:, [i_gm_g37]],
    ])
    X_core_k_pb = np.hstack([
        X_core_pb,
        X_kint3,
        X_kint3[:, [0]] - X_phi4[:, [_LP_MEAN_IDX]],
        X_kint3[:, [0]] - X_q14[:, [_LP_MEAN_IDX]],
        X_kint3[:, [0]] - X_pb115[:, [i_gm_pb]],
    ])

    v_pb = np.asarray(valid_pb, dtype=bool)
    v_g37 = np.asarray(valid_g37, dtype=bool)
    v_k = np.asarray(valid_kimi, dtype=bool)
    return {
        "t1_ref2": base["t1_ref2"],
        "t2_pb115": np.hstack([base["t2_pb115"], cluster_loo_diff(X_core_pb, groups, v_pb, shrink=True)]),
        "t2_g37": np.hstack([base["t2_g37"], cluster_loo_diff(X_core_g37, groups, v_g37, shrink=True)]),
        "t3_k_ref2": np.hstack([base["t3_k_ref2"], cluster_loo_diff(X_core_k_ref2, groups, v_k, shrink=True)]),
        "t4_k_g37": np.hstack([base["t4_k_g37"], cluster_loo_diff(X_core_k_g37, groups, v_k & v_g37, shrink=True)]),
        "t4_k_pb115": np.hstack([base["t4_k_pb115"], cluster_loo_diff(X_core_k_pb, groups, v_k & v_pb, shrink=True)]),
    }
