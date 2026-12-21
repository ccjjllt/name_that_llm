"""Strictly cross-fitted, shrinkage-controlled logit fusion (Blueprint Sec. 6).

All fitters use prompt-grouped 5-fold cross-fitting (GroupKFold on
``prompts``) to produce honest out-of-fold log-probabilities, and return
the parameters refitted on all rows for deployment.  Losses are
class-balanced weighted NLL (weights sum to ``n``) plus an L2 penalty
``l2 * ||params||^2`` on the stated scale.  ``y`` is an integer code
array aligned with the columns of the score matrices (string labels are
mapped by sorted unique order).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, log_softmax, logsumexp

__all__ = [
    "fit_stage1_simplex",
    "apply_stage1_simplex",
    "fit_simplex_blend",
    "fit_simplex_global_temp",
    "apply_simplex_global_temp",
    "fit_offset_stage",
    "apply_offset_stage",
    "fit_family_mass_preserving_offset",
    "apply_family_mass_preserving_offset",
    "fit_shared_family_offset",
    "apply_shared_family_offset",
    "family_topk_mask",
    "fit_hierarchical_cnn_gbw",
    "apply_hierarchical_cnn_gbw",
    "fit_hierarchical_cnn_gbw_nested_cv",
    "GBW_LAMBDA_GRID",
    "combine_three_branches",
    "fit_group_residual_gate",
    "apply_group_residual_gate",
    "fit_orthogonal_stage2_residual",
    "apply_orthogonal_stage2_residual",
    "crossfit_orthogonal_stage2_residual",
    "fit_multi_orthogonal_stage2_residual",
    "apply_multi_orthogonal_stage2_residual",
    "crossfit_multi_orthogonal_stage2_residual",
    "fit_joint_family_experts",
    "apply_joint_family_experts",
    "crossfit_joint_family_experts",
    "apply_xfam_atlas18",
    "crossfit_xfam_atlas18",
]


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def _encode_y(y, C):
    arr = np.asarray(y)
    if arr.dtype.kind in "iub":
        codes = arr.astype(np.int64).ravel()
    elif arr.dtype.kind == "f" and np.isfinite(arr).all() and (arr == np.round(arr)).all():
        codes = arr.astype(np.int64).ravel()
    else:
        _, codes = np.unique(arr.ravel(), return_inverse=True)
        codes = np.asarray(codes).ravel().astype(np.int64)
    if codes.size == 0 or codes.min() < 0 or codes.max() >= C:
        raise ValueError(f"y codes must lie in [0, {C})")
    return codes


def _balanced_weights(codes, C, balanced=True):
    n = codes.size
    if not balanced:
        return np.ones(n, dtype=np.float64)
    counts = np.bincount(codes, minlength=C).astype(np.float64)
    present = int((counts > 0).sum())
    return n / (present * counts[codes])


def _group_folds(prompts, n, n_splits=5):
    if prompts is None:
        return []
    arr = np.asarray(prompts).ravel()
    if arr.size != n or np.unique(arr).size < 2:
        return []
    from sklearn.model_selection import GroupKFold
    k = int(min(int(n_splits), np.unique(arr).size))
    gkf = GroupKFold(n_splits=k)
    return list(gkf.split(np.zeros(n), np.zeros(n), arr))


def _as_scores(x, n, C, name):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (n, C):
        raise ValueError(f"{name} must have shape ({n}, {C}), got {a.shape}")
    if np.isnan(a).any() or np.isposinf(a).any():
        raise ValueError(f"{name} must not contain NaN or +inf")
    return a


def _as_feature_matrix(features, n):
    if hasattr(features, "to_numpy") and hasattr(features, "columns"):
        X = np.asarray(features.to_numpy(dtype=np.float64))
    elif isinstance(features, dict):
        cols = []
        for value in features.values():
            a = np.asarray(value, dtype=np.float64)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            if a.ndim != 2:
                raise ValueError("each feature entry must be 1-D or 2-D")
            cols.append(a)
        if not cols:
            raise ValueError("features dict is empty")
        X = np.hstack(cols)
    else:
        X = np.asarray(features, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[0] != n or not np.isfinite(X).all():
        raise ValueError(f"features must be a finite (n={n}, F) matrix")
    return X


def _maybe_log_probs(a):
    """Probability rows -> log-probs; anything else is taken as log-scores."""
    if (a.min() >= -1e-12 and a.max() <= 1.0 + 1e-9
            and np.allclose(a.sum(axis=1), 1.0, atol=1e-6)):
        return np.log(np.clip(a, 1e-300, None))
    return a


def _log_probs_from_scores(a, name="scores"):
    """Finite (n, C) probs or log-scores -> normalised log-probs."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (n, C) array")
    if np.isnan(a).any() or np.isposinf(a).any():
        raise ValueError(f"{name} must not contain NaN or +inf")
    if (a.min() >= -1e-12 and a.max() <= 1.0 + 1e-9
            and np.allclose(a.sum(axis=1), 1.0, atol=1e-6)):
        return np.log(np.clip(a, 1e-300, None))
    return log_softmax(a, axis=1)


def _probs_from_scores(a, name="scores"):
    return np.exp(_log_probs_from_scores(a, name))


# ----------------------------------------------------------------------
# Stage 1: simplex blend of centred reader log-probs
# ----------------------------------------------------------------------
def _centered_stack(oofs_dict):
    if isinstance(oofs_dict, dict):
        items = list(oofs_dict.items())
    else:
        items = [(str(i), a) for i, a in enumerate(oofs_dict)]
    if not items:
        raise ValueError("oofs_dict must contain at least one reader")
    lps = []
    shape = None
    for _, a in items:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError("each reader output must be a 2-D (n, C) array")
        if shape is None:
            shape = a.shape
        elif a.shape != shape:
            raise ValueError("all reader outputs must share the same (n, C) shape")
        lp = _maybe_log_probs(a)
        lps.append(lp - lp.mean(axis=1, keepdims=True))
    return [k for k, _ in items], np.stack(lps)


def _blend_simplex(stack, alpha, temperature):
    coeff = np.asarray(alpha, dtype=np.float64) / np.asarray(temperature, dtype=np.float64)
    z = np.einsum("m,mnc->nc", coeff, stack)
    return log_softmax(z, axis=1)


def _fit_simplex_core(stack, codes, weights, ridge_temp):
    M = stack.shape[0]
    w = weights / weights.sum()
    rows = np.arange(codes.size)

    def objective(x):
        alpha, logT = x[:M], x[M:]
        z = np.einsum("m,mnc->nc", alpha / np.exp(logT), stack)
        lp = log_softmax(z, axis=1)
        return float(-np.sum(w * lp[rows, codes]) + ridge_temp * np.mean(logT ** 2))

    x0 = np.concatenate([np.full(M, 1.0 / M), np.zeros(M)])
    bounds = [(0.0, 1.0)] * M + [(-2.3, 2.3)] * M
    res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda x: x[:M].sum() - 1.0}],
                   options={"maxiter": 300, "ftol": 1e-12})
    alpha = np.clip(np.asarray(res.x[:M], dtype=np.float64), 0.0, None)
    alpha = alpha / alpha.sum() if alpha.sum() > 0 else np.full(M, 1.0 / M)
    temperature = np.exp(np.clip(np.asarray(res.x[M:], dtype=np.float64), -2.3, 2.3))
    return alpha, temperature


def _fit_simplex_global_core(stack, codes, weights, alpha0=None,
                             lam_alpha=0.0, ridge_temp=0.0):
    """One global temperature: z = (1/T) * sum_m alpha_m * centred_m.

    Minimises the *mean* class-balanced NLL plus
    ``lam_alpha * ||alpha - alpha0||^2 + ridge_temp * log(T)^2``.
    """
    M = stack.shape[0]
    w = weights / weights.sum()
    if alpha0 is None:
        a0 = np.full(M, 1.0 / M)
    else:
        a0 = np.clip(np.asarray(alpha0, dtype=np.float64).ravel(), 0.0, None)
        if a0.size != M or a0.sum() <= 0:
            raise ValueError("alpha0 must be a non-negative vector of length M")
        a0 = a0 / a0.sum()
    rows = np.arange(codes.size)

    def objective(x):
        alpha, logT = x[:M], x[M]
        z = np.einsum("m,mnc->nc", alpha / np.exp(logT), stack)
        lp = log_softmax(z, axis=1)
        pen = float(lam_alpha) * float(np.sum((alpha - a0) ** 2)) \
            + float(ridge_temp) * float(logT ** 2)
        return float(-np.sum(w * lp[rows, codes]) + pen)

    x0 = np.concatenate([a0, [0.0]])
    bounds = [(0.0, 1.0)] * M + [(-2.3, 2.3)]
    res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda x: x[:M].sum() - 1.0}],
                   options={"maxiter": 300, "ftol": 1e-12})
    alpha = np.clip(np.asarray(res.x[:M], dtype=np.float64), 0.0, None)
    alpha = alpha / alpha.sum() if alpha.sum() > 0 else a0.copy()
    temperature = float(np.exp(np.clip(res.x[M], -2.3, 2.3)))
    return alpha, temperature


def apply_stage1_simplex(oofs_dict, alpha, temperature):
    _, stack = _centered_stack(oofs_dict)
    return _blend_simplex(stack, np.asarray(alpha, dtype=np.float64),
                           np.asarray(temperature, dtype=np.float64))


def fit_stage1_simplex(oofs_dict, y, prompts, ridge_temp=0.05, n_splits=5,
                       class_balanced=True, single_temp=True, alpha0=None,
                       lam_alpha=0.0):
    """Temperature-calibrated simplex blend of centred Stage-1 log-probs.

    ``oofs_dict`` maps reader name -> (n, C) log-probs; each is row-centred
    and blended as ``z = sum_m alpha_m * centred_m / T_m`` with
    ``alpha >= 0``, ``sum alpha = 1`` (SLSQP on the mean class-balanced
    NLL).  With ``single_temp=True`` (default; Codex Sec. 2.1A) there is a
    single global ``T`` instead of the redundant per-reader ``T_m`` (only
    ``alpha_m / T_m`` enters the prediction), plus the optional prior
    shrinkage ``lam_alpha * ||alpha - alpha0||^2`` (``alpha0`` defaults to
    uniform).  ``single_temp=False`` restores the legacy per-reader
    temperatures with ``ridge_temp * mean(log T)^2``.
    Returns ``(alpha, temperature, oof_lp)``: ``temperature`` is a float
    when ``single_temp`` else an array aligned with ``list(oofs_dict)``;
    parameters are refitted on all rows and ``oof_lp`` is prompt-grouped
    cross-fitted (in-sample blend if fewer than two prompt groups).
    """
    names, stack = _centered_stack(oofs_dict)
    n, C = stack.shape[1], stack.shape[2]
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match the reader outputs")
    if single_temp:
        alpha, temperature = _fit_simplex_global_core(
            stack, codes, _balanced_weights(codes, C, class_balanced),
            alpha0=alpha0, lam_alpha=float(lam_alpha), ridge_temp=float(ridge_temp))
    else:
        alpha, temperature = _fit_simplex_core(
            stack, codes, _balanced_weights(codes, C, class_balanced), ridge_temp)
    oof_lp = _blend_simplex(stack, alpha, temperature)
    for train_idx, test_idx in _group_folds(prompts, n, n_splits):
        w_tr = _balanced_weights(codes[train_idx], C, class_balanced)
        if single_temp:
            a_tr, t_tr = _fit_simplex_global_core(
                stack[:, train_idx, :], codes[train_idx], w_tr,
                alpha0=alpha0, lam_alpha=float(lam_alpha), ridge_temp=float(ridge_temp))
        else:
            a_tr, t_tr = _fit_simplex_core(
                stack[:, train_idx, :], codes[train_idx], w_tr, ridge_temp)
        oof_lp[test_idx] = _blend_simplex(stack[:, test_idx, :], a_tr, t_tr)
    return alpha, temperature, oof_lp


def fit_simplex_blend(oofs_dict, y, prompts, **kwargs):
    """Alias of :func:`fit_stage1_simplex` (``single_temp=True`` default)."""
    return fit_stage1_simplex(oofs_dict, y, prompts, **kwargs)


def apply_simplex_global_temp(oofs_dict, alpha, temperature):
    """Apply a simplex blend with one global ``temperature`` (scalar)."""
    return apply_stage1_simplex(oofs_dict, alpha, temperature)


def fit_simplex_global_temp(oofs_dict, y, prompts, alpha0=None, lam_alpha=0.0,
                            ridge_temp=0.05, n_splits=5, class_balanced=True,
                            lam=None):
    """Simplex blend with a single global temperature $T$.

    $z = (1/T) \\sum_m \\alpha_m z_m$ on row-centred reader log-probs,
    minimising mean balanced NLL $+\\ \\lambda\\|\\alpha-\\alpha_0\\|_2^2$
    (``lam_alpha``, alias ``lam``; $\\alpha_0$ defaults to uniform) plus
    ``ridge_temp * log(T)^2``.  Returns ``(alpha, T, oof_lp)`` with ``T`` a
    float, prompt-grouped cross-fitted ``oof_lp``.
    """
    if lam is not None:
        lam_alpha = float(lam)
    return fit_stage1_simplex(
        oofs_dict, y, prompts, ridge_temp=ridge_temp, n_splits=n_splits,
        class_balanced=class_balanced, single_temp=True, alpha0=alpha0,
        lam_alpha=float(lam_alpha))


# ----------------------------------------------------------------------
# Fixed-base conditional offset stage
# ----------------------------------------------------------------------
def _allowed_mask(allowed_cols, C):
    if allowed_cols is None:
        return np.ones(C, dtype=bool)
    if isinstance(allowed_cols, (int, np.integer)):
        allowed_cols = [int(allowed_cols)]
    arr = np.asarray(allowed_cols)
    if arr.dtype.kind == "b" and arr.shape == (C,):
        return arr.copy()
    mask = np.zeros(C, dtype=bool)
    cols = arr.ravel().astype(int)
    if cols.min() < 0 or cols.max() >= C:
        raise ValueError(f"allowed_cols indices must lie in [0, {C})")
    mask[cols] = True
    return mask


def _fit_offset_core(base, X, codes, weights, mask, l2):
    n, C = base.shape
    F = X.shape[1]
    cols = np.flatnonzero(mask)
    rows = np.arange(n)

    def fun_grad(wflat):
        Wsub = wflat.reshape(F, cols.size)
        Z = base.copy()
        Z[:, cols] += X @ Wsub
        lp = log_softmax(Z, axis=1)
        loss = float(weights @ (-lp[rows, codes]) + l2 * np.sum(Wsub ** 2))
        D = np.exp(lp)
        D[rows, codes] -= 1.0
        D *= weights[:, None]
        grad = X.T @ D[:, cols] + 2.0 * l2 * Wsub
        return loss, grad.ravel()

    res = minimize(fun_grad, np.zeros(F * cols.size), jac=True, method="L-BFGS-B",
                   options={"maxiter": 300})
    W = np.zeros((F, C), dtype=np.float64)
    W[:, cols] = np.asarray(res.x, dtype=np.float64).reshape(F, cols.size)
    return W


def apply_offset_stage(base_lp, features, W):
    base = np.asarray(base_lp, dtype=np.float64)
    X = _as_feature_matrix(features, base.shape[0])
    W = np.asarray(W, dtype=np.float64)
    return log_softmax(base + X @ W, axis=1)


def fit_offset_stage(base_lp, features, y, prompts, allowed_cols=None, l2=10.0,
                     class_balanced=True, lam=None):
    """Fixed-base conditional offset ``log p ~ base_lp + X W``.

    ``W`` (returned full-size, shape ``(F, C)``) is nonzero only on the
    class columns in ``allowed_cols`` (indices, or a bool mask of length
    ``C``; default all classes).  Trained by L-BFGS on the (class-balanced,
    weights sum to ``n``) NLL plus ``l2 * ||W_allowed||_F^2``, with the base
    coefficient fixed at 1.  Returns ``(W, oof_lp)`` with ``oof_lp``
    cross-fitted by prompt groups.

    Ridge scaling (Codex Sec. 2.4): legacy ``l2`` multiplies the *summed*
    loss.  If ``lam`` is given it is on the *mean*-loss scale and the
    effective penalty per fit is ``l2 = n_train * lam`` (``n_train`` is
    the full row count for the refit and the fold-train count inside
    cross-fitting), overriding ``l2``.
    """
    base = np.asarray(base_lp, dtype=np.float64)
    if base.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    n, C = base.shape
    X = _as_feature_matrix(features, n)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    mask = _allowed_mask(allowed_cols, C)

    def _l2_for(n_train):
        return float(lam) * int(n_train) if lam is not None else float(l2)

    W = _fit_offset_core(base, X, codes, _balanced_weights(codes, C, class_balanced),
                         mask, _l2_for(n))
    oof_lp = apply_offset_stage(base, X, W)
    for train_idx, test_idx in _group_folds(prompts, n):
        W_tr = _fit_offset_core(base[train_idx], X[train_idx], codes[train_idx],
                                _balanced_weights(codes[train_idx], C, class_balanced),
                                mask, _l2_for(len(train_idx)))
        oof_lp[test_idx] = log_softmax(base[test_idx] + X[test_idx] @ W_tr, axis=1)
    return W, oof_lp


# ----------------------------------------------------------------------
# Family-mass-preserving intra-family offset
# ----------------------------------------------------------------------
def _is_collection(v):
    return isinstance(v, (list, tuple, np.ndarray)) and not isinstance(v, (str, bytes))


def _parse_families(family_cols, C):
    families, mode = [], None
    if isinstance(family_cols, dict):
        mode = "dict"
        items = list(family_cols.items())
    elif isinstance(family_cols, np.ndarray) and family_cols.ndim == 1 and family_cols.size == C \
            and family_cols.dtype.kind not in "f":
        mode = "id"
        items = []
        seen = {}
        for c, fid in enumerate(family_cols):
            key = fid.item() if hasattr(fid, "item") else fid
            if key not in seen:
                seen[key] = len(items)
                items.append((key, []))
            items[seen[key]][1].append(c)
    elif _is_collection(family_cols):
        seq = list(family_cols)
        if len(seq) == C and all(not _is_collection(v) for v in seq):
            mode = "id"
            items, seen = [], {}
            for c, fid in enumerate(seq):
                key = fid.item() if hasattr(fid, "item") else fid
                if key not in seen:
                    seen[key] = len(items)
                    items.append((key, []))
                items[seen[key]][1].append(c)
        elif all(_is_collection(v) for v in seq):
            mode = "list"
            items = [(i, [int(c) for c in v]) for i, v in enumerate(seq)]
        elif seq and all(isinstance(v, (int, np.integer)) for v in seq):
            mode = "list"
            items = [(0, [int(c) for c in seq])]
        else:
            raise ValueError("family_cols must be a dict, a list of column lists, "
                             "or a per-class family-id array")
    else:
        raise ValueError("family_cols must be a dict, a list of column lists, "
                         "or a per-class family-id array")
    used = np.zeros(C, dtype=bool)
    for key, cols in items:
        cols = [int(c) for c in cols]
        if not cols or min(cols) < 0 or max(cols) >= C or used[cols].any():
            raise ValueError("families must be non-empty, disjoint, in-range column sets")
        used[cols] = True
        families.append((key, cols))
    return families, mode


def _format_betas(beta_vec, families, mode):
    if mode == "list":
        return np.asarray(beta_vec, dtype=np.float64)
    return {key: float(beta_vec[i]) for i, (key, _) in enumerate(families)}


def _beta_vector(betas, families):
    if isinstance(betas, dict):
        return np.array([float(betas[key]) for key, _ in families], dtype=np.float64)
    vec = np.asarray(betas, dtype=np.float64).ravel()
    if vec.size != len(families):
        raise ValueError("betas length must match the number of families")
    return vec


def _family_apply_logp(base_lp, delta, beta_vec, families):
    base_logp = log_softmax(np.asarray(base_lp, dtype=np.float64), axis=1)
    delta = np.asarray(delta, dtype=np.float64)
    out = base_logp.copy()
    for f, (_, cols) in enumerate(families):
        if len(cols) <= 1:
            continue
        cols_arr = np.asarray(cols)
        log_num = base_logp[:, cols_arr] + beta_vec[f] * delta[:, cols_arr]
        log_mass = logsumexp(base_logp[:, cols_arr], axis=1)
        out[:, cols_arr] = (log_mass[:, None] + log_num
                            - logsumexp(log_num, axis=1)[:, None])
    return out


def _fit_family_core(base_lp, delta, codes, weights, families, l2):
    rows = np.arange(codes.size)

    def objective(beta):
        lp = _family_apply_logp(base_lp, delta, beta, families)
        return float(weights @ (-lp[rows, codes]) + l2 * np.sum(beta ** 2))

    res = minimize(objective, np.zeros(len(families)), method="L-BFGS-B",
                   bounds=[(-20.0, 20.0)] * len(families), options={"maxiter": 200})
    return np.asarray(res.x, dtype=np.float64)


def apply_family_mass_preserving_offset(base_lp, expert_delta, betas, family_cols):
    """Apply ``p'_c = P_f p_c exp(beta_f d_c) / sum_{d in f} p_d exp(beta_f d_d)``."""
    base = np.asarray(base_lp, dtype=np.float64)
    families, _ = _parse_families(family_cols, base.shape[1])
    return _family_apply_logp(base, expert_delta, _beta_vector(betas, families), families)


def fit_family_mass_preserving_offset(base_lp, expert_delta, y, prompts, family_cols,
                                      l2=5.0, class_balanced=True):
    """Learn one ``beta_f`` per family; cross-family mass is preserved exactly.

    ``family_cols`` is a dict ``{family: [class cols]}``, a list of column
    lists, or a per-class family-id array.  Returns ``(betas, oof_lp)`` where
    ``betas`` is a dict keyed by family (dict/id input) or a float array
    aligned with the list of families, refitted on all rows; ``oof_lp`` is
    prompt-group cross-fitted.
    """
    base_raw = np.asarray(base_lp, dtype=np.float64)
    if base_raw.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    base = _as_scores(base_raw, base_raw.shape[0], base_raw.shape[1], "base_lp")
    n, C = base.shape
    delta = _as_scores(expert_delta, n, C, "expert_delta")
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    families, mode = _parse_families(family_cols, C)
    beta = _fit_family_core(base, delta, codes,
                            _balanced_weights(codes, C, class_balanced), families, float(l2))
    oof_lp = _family_apply_logp(base, delta, beta, families)
    for train_idx, test_idx in _group_folds(prompts, n):
        beta_tr = _fit_family_core(base[train_idx], delta[train_idx], codes[train_idx],
                                   _balanced_weights(codes[train_idx], C, class_balanced),
                                   families, float(l2))
        oof_lp[test_idx] = _family_apply_logp(base[test_idx], delta[test_idx], beta_tr, families)
    return _format_betas(beta, families, mode), oof_lp


# ----------------------------------------------------------------------
# Deployment top-k replay mask and shared-coefficient family offset
# (Codex Sec. 2.1D / 2.2)
# ----------------------------------------------------------------------
def family_topk_mask(base_probs, family_cols, topk=3):
    """Exact deployment top-k family-route replay mask $M_{iF}$.

    $M_{iF} = 1\\{F \\cap \\mathrm{TopK}(p_i^{pre}) \\ne \\emptyset\\}$ for
    each family in ``family_cols`` (parsed as in
    :func:`fit_family_mass_preserving_offset`).  Ties are broken by the
    lower column index (stable descending sort), matching a deterministic
    deployment replay; ``base_probs`` may equally be log-probs/log-scores
    (ordering is what matters).  Returns a bool ``(n, F)`` array aligned
    with the parsed family order.
    """
    scores = np.asarray(base_probs, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("base_probs must be a 2-D (n, C) array")
    n, C = scores.shape
    k = int(topk)
    if k < 1 or k > C:
        raise ValueError(f"topk must lie in [1, {C}]")
    families, _ = _parse_families(family_cols, C)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n, len(families)), dtype=bool)
    for f, (_, cols) in enumerate(families):
        mask[:, f] = np.isin(top, np.asarray(cols)).any(axis=1)
    return mask


def _shared_beta_vector(betas):
    if isinstance(betas, dict):
        try:
            beta_l = betas["beta_L"] if "beta_L" in betas else betas["L"]
            beta_c = betas["beta_C"] if "beta_C" in betas else betas["C"]
        except KeyError as exc:
            raise ValueError("betas dict must contain beta_L/L and beta_C/C") from exc
        return np.array([float(beta_l), float(beta_c)], dtype=np.float64)
    vec = np.asarray(betas, dtype=np.float64).ravel()
    if vec.size != 2:
        raise ValueError("betas must be (beta_L, beta_C) or a dict with those keys")
    return vec


def _shared_mask(mask, n, C, families):
    """Normalise a route mask to ('family', (n,F) bool) or ('cols', (n,C))."""
    F = len(families)
    if mask is None:
        return "family", np.ones((n, F), dtype=bool)
    if isinstance(mask, dict):
        fam_mask = np.zeros((n, F), dtype=bool)
        for f, (key, _) in enumerate(families):
            if key not in mask and str(key) not in mask:
                raise ValueError("route mask dict must cover every family")
            v = np.asarray(mask[key] if key in mask else mask[str(key)])
            fam_mask[:, f] = v.ravel().astype(bool) if v.ndim == 1 else v.any(axis=1)
        return "family", fam_mask
    arr = np.asarray(mask)
    if arr.dtype.kind != "b":
        arr = arr.astype(bool)
    if arr.shape == (n, F):
        return "family", arr.copy()
    if arr.shape == (n, C):
        return "cols", arr.copy()
    if arr.shape == (F,):
        return "family", np.broadcast_to(arr, (n, F)).copy()
    if arr.shape == (n,):
        return "family", np.broadcast_to(arr[:, None], (n, F)).copy()
    raise ValueError(f"mask must have shape (n, F)=({n}, {F}) or (n, C)=({n}, {C})")


def _slice_shared_mask(mask_info, idx):
    # _shared_mask always materialises a leading row axis of length n.
    kind, arr = mask_info
    return kind, arr[np.asarray(idx)]


def _shared_family_apply_logp(base_lp, ll_delta, cnn_delta, beta_vec,
                              families, mask_info):
    """$p'_c=P(F)p_c\\exp(M_F d_c)/\\sum_{j\\in F}p_j\\exp(M_F d_j)$ per family.

    ``d = beta_L * ll + beta_C * cnn`` with coefficients shared across all
    families.  A ('cols') mask instead renormalises only over the computed
    candidate subset of each family (inactives keep their base mass).
    """
    kind, mask = mask_info
    base_logp = _log_probs_from_scores(base_lp, "base_lp")
    p = np.exp(base_logp)
    d = float(beta_vec[0]) * np.asarray(ll_delta, dtype=np.float64) \
        + float(beta_vec[1]) * np.asarray(cnn_delta, dtype=np.float64)
    out = p.copy()
    for f, (_, cols) in enumerate(families):
        if len(cols) <= 1:
            continue
        cols_arr = np.asarray(cols, dtype=np.int64)
        if kind == "family":
            active = mask[:, f]
            if not active.any():
                continue
            sub_p = p[np.ix_(active, cols_arr)]
            sub_d = d[np.ix_(active, cols_arr)]
            mass = sub_p.sum(axis=1, keepdims=True)
            wgt = sub_p * np.exp(sub_d - sub_d.max(axis=1, keepdims=True))
            denom = wgt.sum(axis=1, keepdims=True)
            new = np.where(denom > 0, mass * wgt / np.where(denom > 0, denom, 1.0), sub_p)
            out[np.ix_(active, cols_arr)] = new
        else:
            for i in np.flatnonzero(mask[:, cols_arr].any(axis=1)):
                act = cols_arr[mask[i, cols_arr]]
                if act.size <= 1:
                    continue
                sub_p = p[i, act]
                mass = float(sub_p.sum())
                if mass <= 0:
                    continue
                wgt = sub_p * np.exp(d[i, act] - d[i, act].max())
                denom = float(wgt.sum())
                if denom > 0:
                    out[i, act] = mass * wgt / denom
    out = np.clip(out, 0.0, None)
    rows = out.sum(axis=1, keepdims=True)
    out = out / np.where(rows > 0, rows, 1.0)
    return np.log(np.clip(out, 1e-300, None))


def apply_shared_family_offset(base_lp, ll_delta, cnn_delta, betas, family_cols,
                               mask=None, route_mask=None):
    """Shared ``(beta_L, beta_C)`` mass-preserving family offset (Sec. 2.1D).

    $d^F_{ic} = \\beta_L \\widetilde{LL}_{ic} + \\beta_C \\widetilde z^{CNN}_{ic}$
    is shared across the given families (Claude/GPT/Gemini); the family
    mass $P_i(F)$ is preserved exactly when ``mask`` is None or a
    family-level ``(n, F)`` route mask (see :func:`family_topk_mask`).
    Inputs LL/CNN deltas should already be within-family centred and
    scaled on the training fold.  ``betas`` is ``(beta_L, beta_C)`` or a
    dict ``{"beta_L": ..., "beta_C": ...}``.  Returns log-probs.
    """
    if route_mask is not None:
        mask = route_mask
    base = np.asarray(base_lp, dtype=np.float64)
    if base.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    n, C = base.shape
    ll = _as_scores(ll_delta, n, C, "ll_delta")
    cnn = _as_scores(cnn_delta, n, C, "cnn_delta")
    families, _ = _parse_families(family_cols, C)
    return _shared_family_apply_logp(
        base, ll, cnn, _shared_beta_vector(betas), families,
        _shared_mask(mask, n, C, families))


def _fit_shared_family_core(base_logp, ll, cnn, codes, weights, families,
                            mask_info, l2):
    rows = np.arange(codes.size)

    def objective(beta):
        lp = _shared_family_apply_logp(base_logp, ll, cnn, beta, families, mask_info)
        return float(weights @ (-lp[rows, codes]) + float(l2) * np.sum(beta ** 2))

    res = minimize(objective, np.zeros(2), method="L-BFGS-B",
                   bounds=[(-20.0, 20.0)] * 2, options={"maxiter": 200})
    return np.asarray(res.x, dtype=np.float64)


def fit_shared_family_offset(base_lp, ll_delta, cnn_delta, y, prompts, family_cols,
                             mask=None, route_mask=None, l2=5.0, lam=None,
                             class_balanced=True):
    """Fit shared ``(beta_L, beta_C)`` across families (Codex Sec. 2.1D).

    Only routed rows/families receive an offset (``mask`` as in
    :func:`apply_shared_family_offset`); unrouted entries keep the base
    prediction exactly.  Loss is the class-balanced (weights sum to ``n``)
    NLL plus ``l2 * (beta_L^2 + beta_C^2)``; with ``lam`` instead, the
    penalty is on the mean-loss scale, ``l2 = n_train * lam`` per fit.
    Returns ``(betas, oof_lp)`` where ``betas = np.array([beta_L, beta_C])``
    refitted on all rows; ``oof_lp`` is prompt-group cross-fitted.
    """
    if route_mask is not None:
        mask = route_mask
    base_raw = np.asarray(base_lp, dtype=np.float64)
    if base_raw.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    base_logp = _log_probs_from_scores(
        _as_scores(base_raw, base_raw.shape[0], base_raw.shape[1], "base_lp"), "base_lp")
    n, C = base_logp.shape
    ll = _as_scores(ll_delta, n, C, "ll_delta")
    cnn = _as_scores(cnn_delta, n, C, "cnn_delta")
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    families, _ = _parse_families(family_cols, C)
    mask_info = _shared_mask(mask, n, C, families)

    def _l2_for(n_train):
        return float(lam) * int(n_train) if lam is not None else float(l2)

    beta = _fit_shared_family_core(
        base_logp, ll, cnn, codes, _balanced_weights(codes, C, class_balanced),
        families, mask_info, _l2_for(n))
    oof_lp = _shared_family_apply_logp(base_logp, ll, cnn, beta, families, mask_info)
    for train_idx, test_idx in _group_folds(prompts, n):
        beta_tr = _fit_shared_family_core(
            base_logp[train_idx], ll[train_idx], cnn[train_idx], codes[train_idx],
            _balanced_weights(codes[train_idx], C, class_balanced),
            families, _slice_shared_mask(mask_info, train_idx), _l2_for(len(train_idx)))
        oof_lp[test_idx] = _shared_family_apply_logp(
            base_logp[test_idx], ll[test_idx], cnn[test_idx], beta_tr, families,
            _slice_shared_mask(mask_info, test_idx))
    return beta, oof_lp


def fit_shared_coefficient_family_offset(*args, **kwargs):
    """Alias of :func:`fit_shared_family_offset`."""
    return fit_shared_family_offset(*args, **kwargs)


# ----------------------------------------------------------------------
# Gated group-residual fusion
# ----------------------------------------------------------------------
def _fit_gate_core(base, delta_score, X, codes, weights, l2):
    rows = np.arange(codes.size)
    penalty_mask = (X.std(axis=0) > 1e-12).astype(np.float64) if X.shape[1] else np.zeros(0)

    def fun_grad(w):
        gate = expit(X @ w)
        Z = base + gate[:, None] * delta_score
        lp = log_softmax(Z, axis=1)
        loss = float(weights @ (-lp[rows, codes]) + l2 * np.sum(penalty_mask * w ** 2))
        D = np.exp(lp)
        D[rows, codes] -= 1.0
        D *= weights[:, None]
        d_gate = gate * (1.0 - gate) * np.sum(D * delta_score, axis=1)
        grad = X.T @ d_gate + 2.0 * l2 * penalty_mask * w
        return loss, grad

    res = minimize(fun_grad, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 300})
    return np.asarray(res.x, dtype=np.float64)


def apply_group_residual_gate(base_lp, group_lp, meta_feats, w, single_lp=None):
    """``z1 = base + sigma(w^T m) (group - single)``; single defaults to base."""
    base = np.asarray(base_lp, dtype=np.float64)
    group = np.asarray(group_lp, dtype=np.float64)
    single = base if single_lp is None else np.asarray(single_lp, dtype=np.float64)
    X = _as_feature_matrix(meta_feats, base.shape[0])
    gate = expit(X @ np.asarray(w, dtype=np.float64))
    return log_softmax(base + gate[:, None] * (group - single), axis=1)


def fit_group_residual_gate(base_lp, group_lp, meta_feats, y, prompts, l2=10.0,
                            class_balanced=True, single_lp=None):
    """Gated residual fusion ``z^(1) = z^(0) + sigma(w^T m)(z_group - z_single)``.

    ``z_single`` is ``single_lp`` if given, else ``base_lp`` (the Stage-1
    single-reader blend).  ``meta_feats`` should include a constant column
    for the gate intercept (constant columns are exempt from the L2
    penalty).  Returns ``(w, oof_lp)`` with ``oof_lp`` prompt-group
    cross-fitted.
    """
    base = np.asarray(base_lp, dtype=np.float64)
    if base.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    n, C = base.shape
    group = _as_scores(group_lp, n, C, "group_lp")
    single = base if single_lp is None else _as_scores(single_lp, n, C, "single_lp")
    delta_score = group - single
    X = _as_feature_matrix(meta_feats, n)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    w = _fit_gate_core(base, delta_score, X, codes,
                       _balanced_weights(codes, C, class_balanced), float(l2))
    oof_lp = apply_group_residual_gate(base, group, X, w, single_lp=single)
    for train_idx, test_idx in _group_folds(prompts, n):
        w_tr = _fit_gate_core(base[train_idx], delta_score[train_idx], X[train_idx],
                              codes[train_idx],
                              _balanced_weights(codes[train_idx], C, class_balanced),
                              float(l2))
        gate = expit(X[test_idx] @ w_tr)
        oof_lp[test_idx] = log_softmax(
            base[test_idx] + gate[:, None] * delta_score[test_idx], axis=1)
    return w, oof_lp


# ----------------------------------------------------------------------
# Hierarchical 3-parameter CNN update (Codex Sec. 1.2) and three-branch
# convex combination (Sec. 2.3)
# ----------------------------------------------------------------------
def _gbw_grid():
    grid = []
    for lam_g in (1e-4, 1e-3, 1e-2, 1e-1):
        for ratio_b in (1.0, 10.0, np.inf):
            lam_b = np.inf if np.isinf(ratio_b) else lam_g * ratio_b
            for ratio_w in (1.0, 10.0, np.inf):
                lam_w = np.inf if (np.isinf(lam_b) or np.isinf(ratio_w)) \
                    else lam_b * ratio_w
                combo = (float(lam_g), float(lam_b), float(lam_w))
                if combo not in grid:
                    grid.append(combo)
    return tuple(grid)


GBW_LAMBDA_GRID = _gbw_grid()


def _as_col_list(v):
    if isinstance(v, (int, np.integer)):
        return [int(v)]
    arr = np.asarray(v)
    if arr.ndim == 0:
        return [int(arr)]
    return [int(c) for c in arr.ravel()]


def _parse_glm_groups(glm_cols, C, families, labels=None):
    """Return ([glm-main cols], [glm-flash cols]); see fit docstring."""
    def classify(key, cols):
        s = str(key).lower()
        return ("flash", cols) if ("flash" in s and "glm" in s) else ("main", cols)

    main, flash = [], []
    if glm_cols is None:
        if labels is not None:
            labs = list(labels)
            if len(labs) != C:
                raise ValueError("labels length must match the number of classes")
            for c, lab in enumerate(labs):
                s = str(lab).lower()
                if "glm" in s:
                    (flash if "flash" in s else main).append(c)
            return main, flash
        for key, cols in families:
            s = str(key).lower()
            if "glm" in s:
                (flash if "flash" in s else main).extend(cols)
        return main, flash
    if isinstance(glm_cols, dict):
        for key, cols in glm_cols.items():
            kind, cl = classify(key, _as_col_list(cols))
            (flash if kind == "flash" else main).extend(cl)
        return main, flash
    if isinstance(glm_cols, (list, tuple)) and len(glm_cols) == 2 \
            and all(_is_collection(v) or isinstance(v, (int, np.integer))
                    for v in glm_cols):
        return _as_col_list(glm_cols[0]), _as_col_list(glm_cols[1])
    return _as_col_list(glm_cols), []


# Sorted-label 18-class default (np.unique order of the train models):
# Claude x5, Gemini x4, GLM-5.3, GLM-5.3-Flash, GPT x5, Kimi, Qwen.
_GBW_DEFAULT18_FAMILIES = {
    "Claude": [0, 1, 2, 3, 4],
    "Gemini": [5, 6, 7, 8],
    "GLM": [9],
    "GLM-5.3-Flash": [10],
    "GPT": [11, 12, 13, 14, 15],
    "Kimi": [16],
    "Qwen": [17],
}


def _gbw_levels(C, family_cols, glm_cols, labels=None, glm_groups=None):
    """Tree levels [G, B, W]; each level is [(parent_cols, [child_cols])]."""
    if glm_groups is not None:
        glm_cols = glm_groups
    if family_cols is None and glm_cols is None and labels is None and C == 18:
        family_cols = dict(_GBW_DEFAULT18_FAMILIES)
        glm_cols = ([9], [10])
    if family_cols is None and labels is not None:
        fam = {}
        for c, lab in enumerate(labels):
            key = str(lab).lower().split("-")[0].split("_")[0]
            fam.setdefault(key, []).append(c)
        families = list(fam.items())
    elif family_cols is None:
        families = [(c, [c]) for c in range(C)]
    else:
        families, _ = _parse_families(family_cols, C)
    glm_main, glm_flash = _parse_glm_groups(glm_cols, C, families, labels=labels)
    if set(glm_main) & set(glm_flash) or \
            any(c < 0 or c >= C for c in glm_main + glm_flash):
        raise ValueError("glm_cols groups must be disjoint in-range columns")
    glm_set = set(glm_main) | set(glm_flash)
    other = [c for c in range(C) if c not in glm_set]
    g_children = [g for g in (glm_main, glm_flash, other) if g]
    level_g = [(list(range(C)), g_children)] if len(g_children) > 1 else []
    b_children, covered = [], set()
    for _, cols in families:
        sub = [c for c in cols if c in set(other)]
        if sub:
            b_children.append(sub)
            covered.update(sub)
    for c in other:
        if c not in covered:
            b_children.append([c])
    level_b = [(other, b_children)] if other and len(b_children) > 1 else []
    level_w = []
    for grp in list(b_children) + [g for g in (glm_main, glm_flash) if g]:
        if len(grp) > 1:
            level_w.append((list(grp), [[c] for c in grp]))
    return [level_g, level_b, level_w]


def _gbw_beta_vector(betas):
    if isinstance(betas, dict):
        def get(*keys):
            for k in keys:
                if k in betas:
                    return float(betas[k])
            raise ValueError(f"betas dict must contain one of {keys}")
        vec = np.array([get("beta_G", "G"), get("beta_B", "B"),
                        get("beta_W", "W")], dtype=np.float64)
    else:
        vec = np.asarray(betas, dtype=np.float64).ravel()
        if vec.size != 3:
            raise ValueError("betas must be (beta_G, beta_B, beta_W)")
    if not np.isfinite(vec).all() or (vec < -1e-12).any():
        raise ValueError("betas must be finite and >= 0")
    return np.clip(vec, 0.0, None)


def _validate_gbw_lambdas(lambdas, lam_g, lam_b, lam_w):
    if lambdas is not None:
        vals = tuple(float(v) for v in np.asarray(lambdas, dtype=np.float64).ravel())
        if len(vals) != 3:
            raise ValueError("lambdas must be (lambda_G, lambda_B, lambda_W)")
    else:
        vals = (float(lam_g), float(lam_b), float(lam_w))
    if any(np.isnan(v) or v < 0 for v in vals):
        raise ValueError("lambdas must be >= 0 (inf disables a channel)")
    finite = [v for v in vals if np.isfinite(v)]
    if any(a > b for a, b in zip(finite, finite[1:])):
        raise ValueError("finite lambdas must be ordered: lambda_G <= lambda_B <= lambda_W")
    return vals


def _hier_apply_probs(base_p, cnn_p, beta_vec, levels):
    out = np.array(base_p, dtype=np.float64, copy=True)
    for level_idx, parents in enumerate(levels):
        beta = float(beta_vec[level_idx])
        if beta == 0.0:
            continue
        for parent_cols, children in parents:
            if len(children) <= 1:
                continue
            p_child = np.column_stack(
                [out[:, ch].sum(axis=1) for ch in children])
            r_child = np.column_stack(
                [cnn_p[:, ch].sum(axis=1) for ch in children])
            r_parent = r_child.sum(axis=1, keepdims=True)
            sizes = np.array([len(ch) for ch in children], dtype=np.float64)
            uniform = sizes / float(len(parent_cols))
            cond_r = np.where(r_parent > 0, r_child / np.where(r_parent > 0, r_parent, 1.0),
                              uniform[None, :])
            v = np.log(np.clip(cond_r, 1e-300, None)) - np.log(uniform)[None, :]
            logits = beta * v
            exp_w = np.exp(logits - logits.max(axis=1, keepdims=True))
            unnorm = p_child * exp_w
            denom = unnorm.sum(axis=1, keepdims=True)
            p_parent = p_child.sum(axis=1, keepdims=True)
            new_mass = np.where(denom > 0, p_parent * unnorm / np.where(denom > 0, denom, 1.0),
                                p_child)
            ratio = np.where(p_child > 0, new_mass / np.where(p_child > 0, p_child, 1.0), 0.0)
            for j, ch in enumerate(children):
                out[:, ch] = out[:, ch] * ratio[:, j:j + 1]
    return out


def _fit_gbw_core(base_p, cnn_p, codes, weights, levels, lambdas):
    """Mean balanced NLL + sum_h lam_h beta_h^2, beta_h >= 0 (inf -> off)."""
    w = weights / weights.sum()
    rows = np.arange(codes.size)
    active = [h for h, lam in enumerate(lambdas) if np.isfinite(lam)]
    if not active:
        return np.zeros(3)
    lam_arr = np.asarray(lambdas, dtype=np.float64)

    def objective(x):
        beta = np.zeros(3)
        beta[active] = x
        p = _hier_apply_probs(base_p, cnn_p, beta, levels)
        lp = np.log(np.clip(p, 1e-300, None))
        pen = float(np.sum(lam_arr[active] * beta[active] ** 2))
        return float(-np.sum(w * lp[rows, codes]) + pen)

    res = minimize(objective, np.zeros(len(active)), method="L-BFGS-B",
                   bounds=[(0.0, None)] * len(active), options={"maxiter": 200})
    beta = np.zeros(3)
    beta[active] = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, None)
    return beta


def _gbw_probs(base_probs, cnn_probs):
    base_raw = np.asarray(base_probs, dtype=np.float64)
    cnn_raw = np.asarray(cnn_probs, dtype=np.float64)
    if base_raw.ndim != 2 or cnn_raw.shape != base_raw.shape:
        raise ValueError("base_probs and cnn_probs must be matching (n, C) arrays")
    n, C = base_raw.shape
    base_p = _probs_from_scores(_as_scores(base_raw, n, C, "base_probs"), "base_probs")
    cnn_p = _probs_from_scores(_as_scores(cnn_raw, n, C, "cnn_probs"), "cnn_probs")
    return base_p, cnn_p, n, C


def apply_hierarchical_cnn_gbw(base_probs, cnn_probs, betas, family_cols=None,
                               glm_cols=None, *, labels=None, glm_groups=None):
    """Apply the exact 3-parameter tree update (Codex Sec. 1.2).

    $v_{A|P}=\\log r(A|P)-\\log(|A|/|P|)$ and
    $p'(A|P)\\propto p(A|P)\\exp(\\beta_h v_{A|P})$ per level
    $h\\in\\{G,B,W\\}$: G = GLM-5.3 / GLM-5.3-Flash / Other, B = the five
    non-GLM families inside Other, W = authors inside each family.
    ``betas`` is ``(beta_G, beta_B, beta_W)`` (all ``>= 0``) or a dict with
    ``beta_G/beta_B/beta_W`` keys.  ``family_cols``/``glm_cols`` follow
    :func:`fit_hierarchical_cnn_gbw`.  Returns log-probs.
    """
    base_p, cnn_p, n, C = _gbw_probs(base_probs, cnn_probs)
    levels = _gbw_levels(C, family_cols, glm_cols, labels=labels,
                         glm_groups=glm_groups)
    p = _hier_apply_probs(base_p, cnn_p, _gbw_beta_vector(betas), levels)
    return np.log(np.clip(p, 1e-300, None))


def fit_hierarchical_cnn_gbw(base_probs, cnn_probs, y, prompts, family_cols=None,
                             glm_cols=None, *, labels=None, glm_groups=None,
                             lambdas=None, lam_g=1e-3, lam_b=1e-2, lam_w=1e-1,
                             class_balanced=True, n_splits=5):
    """Fit ``(beta_G, beta_B, beta_W)`` for the hierarchical CNN update.

    ``base_probs`` is the fixed PB115-style base $p$, ``cnn_probs`` the
    18-way CNN $r$ (probabilities or log-scores both accepted).  Only
    three supervised parameters are learned, minimising mean balanced NLL
    $+\\lambda_G\\beta_G^2+\\lambda_B\\beta_B^2+\\lambda_W\\beta_W^2$ with
    $\\beta_h\\ge0$ and ordered $\\lambda_G\\le\\lambda_B\\le\\lambda_W$;
    a ``lambda_h = inf`` disables that channel exactly (beta fixed at 0).

    Tree specification: ``family_cols`` as in
    :func:`fit_family_mass_preserving_offset` (all families, or only the
    non-GLM ones); ``glm_cols`` (alias ``glm_groups``) is either a pair
    ``(main_cols, flash_cols)``, a dict keyed by GLM/flash names, or a
    flat column list (main only, no flash split).  If omitted they are
    inferred from ``labels`` (``glm``/``flash`` substrings, family =
    prefix before ``-``/``_``), else from GLM keys in a dict
    ``family_cols``, else the sorted-label 18-class default tree
    (Claude x5, Gemini x4, GLM-5.3, GLM-5.3-Flash, GPT x5, Kimi, Qwen).

    Returns ``(beta, oof_lp)`` with ``beta`` shape ``(3,)`` ordered
    ``(G, B, W)`` refitted on all rows; ``oof_lp`` is the prompt-grouped
    5-fold cross-fitted log-prob (in-sample if <2 prompt groups).  For
    leakage-strict selection over the preset lambda grid use
    :func:`fit_hierarchical_cnn_gbw_nested_cv`.
    """
    lam_td = _validate_gbw_lambdas(lambdas, lam_g, lam_b, lam_w)
    base_p, cnn_p, n, C = _gbw_probs(base_probs, cnn_probs)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_probs")
    levels = _gbw_levels(C, family_cols, glm_cols, labels=labels,
                         glm_groups=glm_groups)
    beta = _fit_gbw_core(base_p, cnn_p, codes,
                         _balanced_weights(codes, C, class_balanced), levels, lam_td)
    oof_lp = np.log(np.clip(_hier_apply_probs(base_p, cnn_p, beta, levels), 1e-300, None))
    for train_idx, test_idx in _group_folds(prompts, n, n_splits):
        beta_tr = _fit_gbw_core(
            base_p[train_idx], cnn_p[train_idx], codes[train_idx],
            _balanced_weights(codes[train_idx], C, class_balanced), levels, lam_td)
        oof_lp[test_idx] = np.log(np.clip(
            _hier_apply_probs(base_p[test_idx], cnn_p[test_idx], beta_tr, levels),
            1e-300, None))
    return beta, oof_lp


def _gbw_mean_balanced_nll(lp, codes, C, class_balanced=True):
    w = _balanced_weights(codes, C, class_balanced)
    w = w / w.sum()
    return float(-np.sum(w * lp[np.arange(codes.size), codes]))


def fit_hierarchical_cnn_gbw_nested_cv(base_probs, cnn_probs, y, prompts,
                                       family_cols=None, glm_cols=None, *,
                                       labels=None, glm_groups=None, grid=None,
                                       outer_splits=5, inner_splits=4,
                                       class_balanced=True, one_se=False):
    """Strict prompt-grouped nested CV over the preset ordered lambda grid.

    Grid: $\\lambda_G\\in\\{10^{-4},10^{-3},10^{-2},10^{-1}\\}$,
    $\\lambda_B/\\lambda_G\\in\\{1,10,\\infty\\}$,
    $\\lambda_W/\\lambda_B\\in\\{1,10,\\infty\\}$ ($\\infty$ disables the
    channel; see ``GBW_LAMBDA_GRID``).  Outer 5-fold / inner 4-fold, all
    splits by prompt: each outer fold selects lambdas by pooled inner-OOF
    mean balanced NLL on the outer-train prompts only, refits on
    outer-train and predicts the untouched outer-test prompts.  With
    ``one_se=True`` the strongest-shrinkage combo within one standard
    error (across inner folds) of the best is selected instead.
    Finally lambdas are re-selected by inner CV on all rows and refit.

    Returns a dict with ``beta`` (deployment fit on all rows),
    ``oof_lp`` (outer nested OOF log-probs), ``selected_lambdas``,
    ``outer_selections`` (per-fold lambdas/beta), ``grid``,
    ``inner_scores`` (final selection scores aligned with ``grid``) and
    ``levels`` tree description inputs echoed as given.
    """
    base_p, cnn_p, n, C = _gbw_probs(base_probs, cnn_probs)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_probs")
    levels = _gbw_levels(C, family_cols, glm_cols, labels=labels,
                         glm_groups=glm_groups)
    combos = [tuple(float(v) for v in c) for c in (grid if grid is not None
                                                    else GBW_LAMBDA_GRID)]
    for c in combos:
        _validate_gbw_lambdas(c, 0.0, 0.0, 0.0)
    outer = _group_folds(prompts, n, int(outer_splits))
    if not outer:
        raise ValueError("nested CV requires at least two prompt groups")

    def inner_select(train_idx):
        tr = np.asarray(train_idx)
        inner = _group_folds(np.asarray(prompts).ravel()[tr], tr.size, int(inner_splits))
        if not inner:
            raise ValueError("inner CV requires at least two prompt groups in train")
        pooled_lp = [np.full((tr.size, C), -np.inf) for _ in combos]
        fold_scores = [[] for _ in combos]
        for itr_rel, ite_rel in inner:
            itr, ite = tr[itr_rel], tr[ite_rel]
            w_tr = _balanced_weights(codes[itr], C, class_balanced)
            for gi, lam_td in enumerate(combos):
                b = _fit_gbw_core(base_p[itr], cnn_p[itr], codes[itr], w_tr, levels, lam_td)
                lp = np.log(np.clip(
                    _hier_apply_probs(base_p[ite], cnn_p[ite], b, levels), 1e-300, None))
                pooled_lp[gi][ite_rel] = lp
                fold_scores[gi].append(
                    _gbw_mean_balanced_nll(lp, codes[ite], C, class_balanced))
        scores = [_gbw_mean_balanced_nll(plp, codes[tr], C, class_balanced)
                  for plp in pooled_lp]
        best = int(np.argmin(scores))
        if one_se and len(inner) > 1:
            fs = np.asarray(fold_scores[best], dtype=np.float64)
            thresh = scores[best] + float(fs.std(ddof=1) / np.sqrt(fs.size))
            eligible = [gi for gi, s in enumerate(scores) if s <= thresh]
            def strength(gi):
                lam_td = combos[gi]
                return (sum(np.isinf(v) for v in lam_td), lam_td[2], lam_td[1], lam_td[0])
            best = max(eligible, key=strength)
        return combos[best], scores

    oof_lp = np.full((n, C), -np.inf)
    selections = []
    for fold, (train_idx, test_idx) in enumerate(outer):
        lam_td, _ = inner_select(train_idx)
        beta_tr = _fit_gbw_core(
            base_p[train_idx], cnn_p[train_idx], codes[train_idx],
            _balanced_weights(codes[train_idx], C, class_balanced), levels, lam_td)
        oof_lp[test_idx] = np.log(np.clip(
            _hier_apply_probs(base_p[test_idx], cnn_p[test_idx], beta_tr, levels),
            1e-300, None))
        selections.append({
            "outer_fold": int(fold),
            "lambdas": tuple(float(v) for v in lam_td),
            "lambda_g": float(lam_td[0]), "lambda_b": float(lam_td[1]),
            "lambda_w": float(lam_td[2]),
            "beta": beta_tr,
        })
    all_idx = np.arange(n)
    lam_final, final_scores = inner_select(all_idx)
    beta_final = _fit_gbw_core(
        base_p, cnn_p, codes, _balanced_weights(codes, C, class_balanced),
        levels, lam_final)
    return {
        "beta": beta_final,
        "betas": beta_final,
        "oof_lp": oof_lp,
        "outer_oof_lp": oof_lp,
        "selected_lambdas": tuple(float(v) for v in lam_final),
        "lambda_g": float(lam_final[0]),
        "lambda_b": float(lam_final[1]),
        "lambda_w": float(lam_final[2]),
        "outer_selections": selections,
        "grid": combos,
        "inner_scores": [float(s) for s in final_scores],
        "levels": levels,
    }


def combine_three_branches(s0, s_group, s_dp, rho_g, rho_d):
    """Non-double-counting convex combination (Codex Sec. 2.3).

    $s=(1-\\rho_G-\\rho_D)s_0+\\rho_G s_G+\\rho_D s_D$ with
    $\\rho_G,\\rho_D\\ge0$, $\\rho_G+\\rho_D\\le1$, where ``s0`` is the
    single-row branch, ``s_group`` the group-residual branch and ``s_dp``
    the injective-DP branch already decoded as $q^{DP}/\\hat\\pi$.
    Branches may be probabilities or log-probs/log-scores; returns
    normalised probabilities (rows sum to 1).
    """
    rg, rd = float(rho_g), float(rho_d)
    if not (np.isfinite(rg) and np.isfinite(rd)) or rg < -1e-12 or rd < -1e-12:
        raise ValueError("rho_g and rho_d must be finite and >= 0")
    rg, rd = max(rg, 0.0), max(rd, 0.0)
    if rg + rd > 1.0 + 1e-12:
        raise ValueError("rho_g + rho_d must be <= 1")
    rg, rd = min(rg, 1.0), min(rd, 1.0 - rg) if rg + rd > 1.0 else rd
    p0_raw = np.asarray(s0, dtype=np.float64)
    if p0_raw.ndim != 2:
        raise ValueError("branches must be 2-D (n, C) arrays")
    n, C = p0_raw.shape
    p0 = _probs_from_scores(_as_scores(p0_raw, n, C, "s0"), "s0")
    pg = _probs_from_scores(_as_scores(np.asarray(s_group, dtype=np.float64), n, C, "s_group"),
                            "s_group")
    pd = _probs_from_scores(_as_scores(np.asarray(s_dp, dtype=np.float64), n, C, "s_dp"),
                            "s_dp")
    s = (1.0 - rg - rd) * p0 + rg * pg + rd * pd
    rows = s.sum(axis=1, keepdims=True)
    return s / np.where(rows > 0, rows, 1.0)


# ----------------------------------------------------------------------
# Fisher-orthogonal frozen-OOS Stage-2 residual (1-DOF beta)
# ----------------------------------------------------------------------
def _orth_X_stack(X_oos_list, n, C):
    if X_oos_list is None:
        return np.empty((0, n, C), dtype=np.float64)
    if isinstance(X_oos_list, np.ndarray):
        if X_oos_list.ndim == 2:
            arrs = [X_oos_list]
        elif X_oos_list.ndim == 3:
            arrs = list(X_oos_list)
        else:
            raise ValueError("X_oos_list must be a list of (n, C) arrays")
    else:
        arrs = list(X_oos_list)
    if not arrs:
        return np.empty((0, n, C), dtype=np.float64)
    mats = []
    for m, x in enumerate(arrs):
        xm = _as_scores(x, n, C, f"X_oos_list[{m}]")
        if not np.isfinite(xm).all():
            raise ValueError(f"X_oos_list[{m}] must be finite")
        mats.append(np.asarray(xm, dtype=np.float64))
    return np.stack(mats)


def _orth_n_prompts(groups, n):
    if groups is None:
        return max(1, int(n))
    if isinstance(groups, (int, np.integer)):
        return max(1, int(groups))
    arr = np.asarray(groups).ravel()
    if arr.size != n:
        raise ValueError("groups length must match the number of rows")
    return max(1, int(np.unique(arr).size))


def _parse_orthogonal_inputs(A_oof, X_oos_list, D0_oof, y=None, weights=None):
    A = np.asarray(A_oof, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("A_oof must be a 2-D (n, C) array")
    n, C = A.shape
    if np.isnan(A).any() or np.isposinf(A).any() or not np.isfinite(A).any(axis=1).all():
        raise ValueError("A_oof must not contain NaN/+inf and each row needs a finite entry")
    D0 = _as_scores(D0_oof, n, C, "D0_oof")
    if not np.isfinite(D0).all():
        raise ValueError("D0_oof must be finite")
    Xstack = _orth_X_stack(X_oos_list, n, C)
    codes = None if y is None else _encode_y(y, C)
    if codes is not None and codes.size != n:
        raise ValueError("y length must match A_oof")
    if weights is None:
        w = _balanced_weights(codes, C, True) if codes is not None \
            else np.ones(n, dtype=np.float64)
        weights_supplied = False
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be a finite non-negative (n,) vector with positive sum")
        weights_supplied = True
    return A, Xstack, np.asarray(D0, dtype=np.float64), codes, w, weights_supplied


def _orth_gamma_and_perp(p, Xstack, D0, w):
    """Fisher projection gamma and D_perp = D0 - sum_m gamma_m X_m."""
    M = Xstack.shape[0]
    if M == 0:
        return np.empty(0, dtype=np.float64), D0.copy()
    # Row Fisher inner product: cov_p(x_m, x_n) and cov_p(x_m, D0).
    PX = np.einsum("nc,mnc->mn", p, Xstack)
    wp = p * w[:, None]
    G = np.einsum("mic,nic->mn", Xstack * wp[None, :, :], Xstack) \
        - (PX * w[None, :]) @ PX.T
    PD = np.einsum("nc,nc->n", p, D0)
    r = np.einsum("mic,ic->m", Xstack * wp[None, :, :], D0) \
        - (PX * w[None, :]) @ PD
    G = 0.5 * (G + G.T) + 1e-6 * np.eye(M, dtype=np.float64)
    try:
        gamma = np.linalg.solve(G, r)
    except np.linalg.LinAlgError:
        gamma = np.linalg.lstsq(G, r, rcond=None)[0]
    gamma = np.asarray(gamma, dtype=np.float64).ravel()
    D_perp = D0 - np.einsum("m,mnc->nc", gamma, Xstack)
    return gamma, D_perp


def _orth_mean_nll(scores, codes, w):
    lp = log_softmax(np.asarray(scores, dtype=np.float64), axis=1)
    wn = w / w.sum()
    return float(-np.sum(wn * lp[np.arange(codes.size), codes]))


def _orth_beta(A, D_perp, codes, w, tau, lam_b):
    """Exact bounded convex 1-DOF fit; returns (beta, R'(0))."""
    rows = np.arange(codes.size)
    wn = w / w.sum()
    D_y = D_perp[rows, codes]

    def deriv(beta):
        p = np.exp(log_softmax(A + beta * D_perp, axis=1))
        dL = float(np.sum(wn * (np.einsum("nc,nc->n", p, D_perp) - D_y)))
        return dL + float(tau) + float(lam_b) * float(beta)

    deriv0 = deriv(0.0)
    if np.isinf(lam_b):
        return 0.0, float(deriv0)
    if deriv0 >= 0.0:
        return 0.0, float(deriv0)
    if deriv(1.0) <= 0.0:
        return 1.0, float(deriv0)
    beta = float(brentq(deriv, 0.0, 1.0, xtol=1e-14, rtol=1e-13))
    return float(np.clip(beta, 0.0, 1.0)), float(deriv0)


def _validate_orth_tau_lam(tau, lam_b):
    tau_f = float(tau)
    if not np.isfinite(tau_f):
        raise ValueError("tau must be finite")
    lam_f = float(lam_b)
    if np.isnan(lam_f) or lam_f < 0.0:
        raise ValueError("lam_b must be >= 0 or inf")
    return tau_f, lam_f


def _fit_orthogonal_core(A, Xstack, D0, codes, w, tau, lam_b):
    p = np.exp(log_softmax(A, axis=1))
    gamma, D_perp = _orth_gamma_and_perp(p, Xstack, D0, w)
    beta, deriv0 = _orth_beta(A, D_perp, codes, w, tau, lam_b)
    lp_after = log_softmax(A + beta * D_perp, axis=1)
    return {
        "gamma": gamma,
        "beta": float(beta),
        "D_perp": D_perp,
        "oof_lp": lp_after,
        "nll_before": _orth_mean_nll(A, codes, w),
        "nll_after": _orth_mean_nll(lp_after, codes, w),
        "Rprime0": float(deriv0),
    }


def fit_orthogonal_stage2_residual(A_oof, X_oos_list, D0_oof, y, groups, *,
                                   tau=0.0, lam_b=None, weights=None):
    """Frozen-OOS Fisher-orthogonal Stage-2 residual with one scalar beta.

    ``A_oof`` is the frozen Stage-A OOS log-prob matrix, ``X_oos_list``
    the list of ``M`` centred OOS reader matrices and ``D0_oof`` the
    RMS-normalised Stage-2 minus Stage-1.5 delta.  With
    ``p = softmax(A)`` and per-row Fisher matrices
    ``V_i = diag(p_i) - p_i p_i^T``, ``gamma`` solves
    ``(sum_i w_i X_i^T V_i X_i + 1e-6 I) gamma = sum_i w_i X_i^T V_i D0_i``
    and ``D_perp = D0 - sum_m gamma_m X_m`` is the Fisher-orthogonal
    residual.  A single ``beta in [0, 1]`` then minimises
    ``L_bal(A + beta D_perp) - L_bal(A) + tau beta + 0.5 lam_b beta^2``
    (``L_bal`` = weighted-mean NLL; ``lam_b`` defaults to
    ``1 / n_prompts``).  The fit is exact at the boundary: if
    ``R'(0) = dL_bal/dbeta|_0 + tau >= 0`` then ``beta = 0``.

    ``weights=None`` uses class-balanced weights (summing to ``n``).
    Returns a dict with ``gamma``, ``beta``, ``D_perp``, ``oof_lp``
    (= ``log_softmax(A + beta D_perp)``), ``nll_before``/``nll_after``
    (weighted-mean balanced NLLs), plus ``tau``, ``lam_b``, ``Rprime0``.
    """
    A, Xstack, D0, codes, w, _supplied = _parse_orthogonal_inputs(
        A_oof, X_oos_list, D0_oof, y=y, weights=weights)
    n = A.shape[0]
    n_prompts = _orth_n_prompts(groups, n)  # also validates groups length
    tau_f, lam_f = _validate_orth_tau_lam(
        tau, lam_b if lam_b is not None else 1.0 / n_prompts)
    fit = _fit_orthogonal_core(A, Xstack, D0, codes, w, tau_f, lam_f)
    fit["tau"] = float(tau_f)
    fit["lam_b"] = float(lam_f)
    fit["derivative_at_0"] = float(fit["Rprime0"])
    return fit


def apply_orthogonal_stage2_residual(A_test, X_oos_test, D0_test, fit):
    """Apply a fitted orthogonal residual: ``log_softmax(A + beta D_perp)``."""
    if not isinstance(fit, dict) or "gamma" not in fit or "beta" not in fit:
        raise ValueError("fit must be the dict returned by fit_orthogonal_stage2_residual")
    A = np.asarray(A_test, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("A_test must be a 2-D (n, C) array")
    n, C = A.shape
    if np.isnan(A).any() or np.isposinf(A).any() or not np.isfinite(A).any(axis=1).all():
        raise ValueError("A_test must not contain NaN/+inf and each row needs a finite entry")
    D0 = _as_scores(D0_test, n, C, "D0_test")
    if not np.isfinite(D0).all():
        raise ValueError("D0_test must be finite")
    Xstack = _orth_X_stack(X_oos_test, n, C)
    gamma = np.asarray(fit["gamma"], dtype=np.float64).ravel()
    if gamma.size != Xstack.shape[0]:
        raise ValueError("fit gamma length must match the number of test readers")
    beta = float(fit["beta"])
    D_perp = np.asarray(D0, dtype=np.float64) - np.einsum("m,mnc->nc", gamma, Xstack) \
        if gamma.size else np.asarray(D0, dtype=np.float64).copy()
    return log_softmax(A + beta * D_perp, axis=1)


def crossfit_orthogonal_stage2_residual(A_oof, X_oos_list, D0_oof, y, groups, *,
                                        tau=0.0, lam_b=None, weights=None,
                                        n_splits=5):
    """Prompt-grouped cross-fitted version of the orthogonal residual.

    Gamma/beta are refitted on each training fold of prompt groups and
    applied to the held-out fold.  Returns the full-data fit dict (with
    ``gamma``/``beta``/``D_perp``) but with ``oof_lp`` replaced by the
    cross-fitted log-probs and ``nll_after`` the matching cross-fitted
    NLL; the full-data pieces are kept under ``fit``/``full_oof_lp`` and
    per-fold parameters under ``fold_betas``/``fold_gammas``.
    """
    A, Xstack, D0, codes, w, weights_supplied = _parse_orthogonal_inputs(
        A_oof, X_oos_list, D0_oof, y=y, weights=weights)
    n, C = A.shape
    n_prompts = _orth_n_prompts(groups, n)
    tau_f, lam_f = _validate_orth_tau_lam(
        tau, lam_b if lam_b is not None else 1.0 / n_prompts)
    full = _fit_orthogonal_core(A, Xstack, D0, codes, w, tau_f, lam_f)
    full["tau"] = float(tau_f)
    full["lam_b"] = float(lam_f)
    full["derivative_at_0"] = float(full["Rprime0"])

    folds = _group_folds(groups, n, int(n_splits))
    if not folds:
        out = dict(full)
        out["fit"] = full
        out["full_oof_lp"] = full["oof_lp"]
        out["oof_lp_crossfit"] = full["oof_lp"]
        out["fold_betas"] = []
        out["fold_gammas"] = []
        return out

    oof_cross = np.empty_like(full["oof_lp"])
    fold_betas, fold_gammas = [], []
    groups_arr = np.asarray(groups).ravel() if groups is not None else None
    for train_idx, test_idx in folds:
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)
        if weights_supplied:
            w_tr = w[train_idx]
        else:
            w_tr = _balanced_weights(codes[train_idx], C, True)
        if lam_b is not None:
            lam_tr = lam_f
        elif groups_arr is not None:
            lam_tr = 1.0 / _orth_n_prompts(groups_arr[train_idx], train_idx.size)
        else:
            lam_tr = lam_f
        core_tr = _fit_orthogonal_core(
            A[train_idx], Xstack[:, train_idx, :], D0[train_idx],
            codes[train_idx], w_tr, tau_f, lam_tr)
        gamma_tr = core_tr["gamma"]
        D_perp_te = D0[test_idx] - np.einsum(
            "m,mnc->nc", gamma_tr, Xstack[:, test_idx, :]) \
            if gamma_tr.size else D0[test_idx]
        oof_cross[test_idx] = log_softmax(
            A[test_idx] + core_tr["beta"] * D_perp_te, axis=1)
        fold_betas.append(float(core_tr["beta"]))
        fold_gammas.append(gamma_tr)

    out = dict(full)
    out["oof_lp"] = oof_cross
    out["oof_lp_crossfit"] = oof_cross
    out["nll_after"] = _orth_mean_nll(oof_cross, codes, w)
    out["crossfit_nll_after"] = float(out["nll_after"])
    out["full_nll_after"] = float(full["nll_after"])
    out["fit"] = full
    out["full_oof_lp"] = full["oof_lp"]
    out["fold_betas"] = fold_betas
    out["fold_gammas"] = fold_gammas
    return out


# ----------------------------------------------------------------------
# Multi-model Joint Fisher-Orthogonal Stage-2 Residual (K deltas)
# ----------------------------------------------------------------------
def _multi_stack(seq, n, C, name):
    """Stack a sequence of (n, C) arrays, defensively row-centring each."""
    if seq is None:
        arrs = []
    elif isinstance(seq, dict):
        arrs = list(seq.values())
    elif isinstance(seq, np.ndarray):
        if seq.ndim == 2:
            arrs = [seq]
        elif seq.ndim == 3:
            arrs = list(seq)
        else:
            raise ValueError(f"{name} must be a sequence of (n, C) arrays")
    else:
        arrs = list(seq)
    if not arrs:
        return np.empty((0, n, C), dtype=np.float64)
    mats = []
    for i, x in enumerate(arrs):
        xm = _as_scores(x, n, C, f"{name}[{i}]")
        if not np.isfinite(xm).all():
            raise ValueError(f"{name}[{i}] must be finite")
        mats.append(xm - xm.mean(axis=1, keepdims=True))
    return np.stack(mats)


def _multi_parse_base(base_lp):
    A = np.asarray(base_lp, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    if np.isnan(A).any() or np.isposinf(A).any() \
            or not np.isfinite(A).any(axis=1).all():
        raise ValueError("base_lp must not contain NaN/+inf and each row "
                         "needs a finite entry")
    return A


def _multi_scaled_D(Ustack, scales, active):
    """(K, N, C) centred deltas -> (N, C, K) RMS-scaled (inactive zeroed)."""
    K, n, C = Ustack.shape
    scales = np.asarray(scales, dtype=np.float64).ravel()
    active = np.asarray(active, dtype=bool).ravel()
    usable = active & (scales > 1e-12) if K else np.zeros(0, dtype=bool)
    D = np.zeros((K, n, C), dtype=np.float64)
    if K and usable.any():
        D[usable] = Ustack[usable] / scales[usable][:, None, None]
    return np.ascontiguousarray(D.transpose(1, 2, 0))


def _multi_R(Xstack, Ustack, scales, active, gamma):
    D = _multi_scaled_D(Ustack, scales, active)
    M, n, C = Xstack.shape
    K = Ustack.shape[0]
    if M and K:
        gamma = np.asarray(gamma, dtype=np.float64)
        if gamma.shape != (M, K):
            raise ValueError("gamma must have shape (n_models, n_deltas)")
        Xtr = Xstack.transpose(1, 2, 0)
        return D - Xtr @ gamma
    return D


def _multi_core(A, Xstack, Ustack, codes, w, G, tau, penalty_k_override=None):
    n, C = A.shape
    M, K = Xstack.shape[0], Ustack.shape[0]
    G = max(1, int(G))
    tau = float(tau)
    scales = np.zeros(K, dtype=np.float64)
    if K:
        norms = np.einsum("knc,knc->kn", Ustack, Ustack)
        scales = np.sqrt(np.maximum(norms @ w, 0.0) / (C * float(w.sum())))
    active = scales > 1e-12
    n_active = int(active.sum())
    if penalty_k_override is None:
        k_pen = float(n_active)
    else:
        k_pen = float(penalty_k_override)
        if not np.isfinite(k_pen) or k_pen < 0.0:
            raise ValueError("penalty_k_override must be finite and >= 0")
    D = _multi_scaled_D(Ustack, scales, active)
    p = np.exp(log_softmax(A, axis=1))
    B_cond = 1.0
    H_R_cond = 1.0
    H_R_erank = 0.0
    if M and K:
        Xtr = np.ascontiguousarray(Xstack.transpose(1, 2, 0))
        PX = np.einsum("nc,ncm->nm", p, Xtr)
        PD = np.einsum("nc,nck->nk", p, D)
        VX = p[:, :, None] * (Xtr - PX[:, None, :])
        VD = p[:, :, None] * (D - PD[:, None, :])
        B = np.einsum("n,ncm,ncq->mq", w, Xtr, VX)
        J = np.einsum("n,ncm,nck->mk", w, Xtr, VD)
        B = 0.5 * (B + B.T)
        # Fisher-norm column scaling B~ = D^{-1} B D^{-1} (well-scaled,
        # scale-invariant pseudoinverse; B^+ = D^{-1} B~^+ D^{-1}).
        d = np.sqrt(np.maximum(np.diag(B), 0.0))
        usable = d > 1e-12
        B_pinv = np.zeros((M, M), dtype=np.float64)
        if usable.any():
            du = d[usable]
            Bt = B[np.ix_(usable, usable)] / np.outer(du, du)
            Bt = 0.5 * (Bt + Bt.T)
            eigvals, eigvecs = np.linalg.eigh(Bt)
            thresh = 1e-8 * max(float(eigvals.max()) if eigvals.size else 0.0, 1.0)
            inv = np.zeros_like(eigvals)
            keep = eigvals >= thresh
            inv[keep] = 1.0 / eigvals[keep]
            Bt_pinv = (eigvecs * inv[None, :]) @ eigvecs.T
            Bt_pinv = 0.5 * (Bt_pinv + Bt_pinv.T)
            B_pinv[np.ix_(usable, usable)] = Bt_pinv / np.outer(du, du)
            emin = float(eigvals.min()) if eigvals.size else 0.0
            emax = float(eigvals.max()) if eigvals.size else 0.0
            B_cond = float(emax / emin) if emin > 0.0 else float("inf")
        gamma = np.asarray(B_pinv @ J, dtype=np.float64)
        R = D - Xtr @ gamma
        # Fisher-orthogonality residual (checked, never fatal when degenerate).
        PR = np.einsum("nc,nck->nk", p, R)
        VR = p[:, :, None] * (R - PR[:, None, :])
        orth_err = float(np.max(np.abs(
            np.einsum("n,ncm,nck->mk", w, Xtr, VR)))) if K else 0.0
    else:
        gamma = np.empty((M, K), dtype=np.float64)
        R = D.copy()
        orth_err = 0.0
    if n_active:
        Ra = R[:, :, active]
        PRa = np.einsum("nc,nck->nk", p, Ra)
        VRa = p[:, :, None] * (Ra - PRa[:, None, :])
        H_R = np.einsum("n,nck,ncl->kl", w, Ra, VRa) / float(w.sum())
        H_R = 0.5 * (H_R + H_R.T)
        eig_R = np.linalg.eigvalsh(H_R)
        rmax = float(eig_R.max()) if eig_R.size else 0.0
        rmin = float(eig_R.min()) if eig_R.size else 0.0
        H_R_cond = float(rmax / rmin) if rmax > 0.0 and rmin > 0.0 \
            else float("inf")
        tr_R = float(np.trace(H_R))
        denom_R = float(np.sum(eig_R ** 2))
        if denom_R > 0.0 and tr_R > 0.0:
            H_R_erank = float(min(max(tr_R ** 2 / denom_R, 0.0),
                                  float(n_active)))
    rows = np.arange(n)
    wn = w / w.sum()

    def obj_grad(beta):
        if K:
            Z = A + np.einsum("nck,k->nc", R, beta)
        else:
            Z = A
        lp = log_softmax(Z, axis=1)
        loss = float(-np.sum(wn * lp[rows, codes])
                     + tau * float(np.sum(beta))
                     + (k_pen / (2.0 * G)) * float(np.sum(beta ** 2)))
        if not K:
            return loss, np.empty(0, dtype=np.float64)
        q = np.exp(lp)
        q[rows, codes] -= 1.0
        grad = np.einsum("nck,nc->k", R, q * wn[:, None]) \
            + tau + (k_pen / G) * beta
        return loss, np.asarray(grad, dtype=np.float64)

    beta = np.zeros(K, dtype=np.float64)
    if K and n_active:
        bounds = [(0.0, None) if a else (0.0, 0.0) for a in active]
        cons = [{"type": "ineq",
                 "fun": lambda b: 1.0 - float(np.sum(b)),
                 "jac": lambda b: -np.ones_like(b)}]
        res = minimize(obj_grad, beta, jac=True, method="SLSQP",
                       bounds=bounds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-12})
        beta = np.clip(np.asarray(res.x, dtype=np.float64).ravel(), 0.0, None)
        beta[~active] = 0.0
        if beta.sum() > 1.0:
            beta = beta / beta.sum()
    loss, _ = obj_grad(beta)
    if K:
        lp_after = log_softmax(A + np.einsum("nck,k->nc", R, beta), axis=1)
    else:
        lp_after = log_softmax(A, axis=1)
    return {"beta": beta, "gamma": gamma, "scales": scales,
            "active": active, "n_prompts": int(G), "n_active": n_active,
            "k_pen": float(k_pen),
            "loss": float(loss), "oof_lp": lp_after, "R": R,
            "orth_err": float(orth_err), "B_cond": float(B_cond),
            "H_R_cond": float(H_R_cond), "H_R_erank": float(H_R_erank)}


def _multi_public_fit(core):
    return {"beta": core["beta"], "gamma": core["gamma"],
            "scales": core["scales"], "active": core["active"],
            "n_prompts": int(core["n_prompts"]),
            "n_active": int(core["n_active"]),
            "k_pen": float(core.get("k_pen", core["n_active"])),
            "loss": float(core["loss"]),
            "oof_lp": core["oof_lp"], "B_cond": float(core["B_cond"]),
            "H_R_cond": float(core["H_R_cond"]),
            "H_R_erank": float(core["H_R_erank"])}


def _multi_mean_nll(lp, codes, w):
    wn = w / w.sum()
    return float(-np.sum(wn * lp[np.arange(codes.size), codes]))


def fit_multi_orthogonal_stage2_residual(base_lp, oos_list, deltas_raw, y,
                                         prompts=None, tau=0.0, n_splits=5,
                                         groups=None,
                                         penalty_k_override=None):
    """Joint Fisher-orthogonal Stage-2 residual for K deltas.

    ``base_lp`` is ``[N, C]`` frozen OOS log-probs ``A``; ``oos_list`` is a
    sequence of ``M`` ``[N,C]`` OOS reader matrices (row-centred here
    defensively); ``deltas_raw`` is a sequence of ``K`` ``[N,C]`` raw
    ``S2 - S1`` deltas (each row-centred to ``U_k = H_C(S2_k - S1_k)``).
    Class-balanced weights ``w_i = N / (C_present * n_{y_i})`` and
    ``G = len(unique(prompts))``.  Per-delta weighted RMS
    ``s_k = sqrt(sum_i w_i ||U_ik||^2 / (C sum_i w_i))``; deltas with
    ``s_k <= 1e-12`` are inactive (zeroed).  With ``p = softmax(A)``,
    ``V_i = diag(p_i) - p_i p_i^T``, ``B = sum_i w_i X_i^T V_i X_i`` and
    ``J = sum_i w_i X_i^T V_i D_i`` (computed via
    ``V_i Z_i = p_i * (Z_i - p_i^T Z_i)``), gamma is the exact eigh
    pseudoinverse solution of ``B gamma = J`` computed in Fisher-norm
    scaled coordinates: with ``d_j = sqrt(max(B_jj, 0))`` (columns with
    ``d_j <= 1e-12`` skipped), ``Bt = D^{-1} B D^{-1}`` is
    eigendecomposed dropping eigenvalues ``< 1e-8 * max(max_eig, 1)``,
    and ``B^+ = D^{-1} Bt^+ D^{-1}`` unscales exactly (scale-invariant,
    identical when well-conditioned).  ``R = D - X gamma`` is Fisher
    orthogonal.  ``beta >= 0`` (inactive ``beta_k = 0``), ``sum beta <= 1``
    minimises ``L_bal(A + sum_k beta_k R_k) + tau sum beta
    + (K_active / (2G)) ||beta||^2`` by SLSQP with exact gradient.
    Returns ``{"beta", "gamma", "scales", "active", "n_prompts",
    "n_active", "loss", "oof_lp", "B_cond", "H_R_cond", "H_R_erank"}``
    with ``oof_lp`` the in-sample applied log-probs; ``B_cond`` is
    ``max/min`` eigenvalue of active ``Bt`` (``inf`` if singular,
    ``1.0`` if empty), ``H_R_cond`` the analogous condition number of
    ``H_R = R^T V R / sum(w)`` over active columns, and ``H_R_erank``
    its effective rank ``tr(H_R)^2 / tr(H_R @ H_R)`` (0 if degenerate).
    ``n_splits`` is accepted for symmetry (use
    :func:`crossfit_multi_orthogonal_stage2_residual` for OOF).
    """
    if prompts is None:
        prompts = groups
    A = _multi_parse_base(base_lp)
    n, C = A.shape
    Xstack = _multi_stack(oos_list, n, C, "oos_list")
    Ustack = _multi_stack(deltas_raw, n, C, "deltas_raw")
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    tau_f = float(tau)
    if not np.isfinite(tau_f):
        raise ValueError("tau must be finite")
    G = _orth_n_prompts(prompts, n)
    core = _multi_core(A, Xstack, Ustack, codes,
                       _balanced_weights(codes, C, True), G, tau_f,
                       penalty_k_override=penalty_k_override)
    return _multi_public_fit(core)


def apply_multi_orthogonal_stage2_residual(base_lp, oos_list, deltas_raw, fit):
    """Apply a multi-model orthogonal fit to new rows (log-probs)."""
    if not isinstance(fit, dict) or not {"beta", "gamma", "scales", "active"} <= set(fit):
        raise ValueError("fit must be the dict returned by "
                         "fit_multi_orthogonal_stage2_residual")
    A = _multi_parse_base(base_lp)
    n, C = A.shape
    Xstack = _multi_stack(oos_list, n, C, "oos_list")
    Ustack = _multi_stack(deltas_raw, n, C, "deltas_raw")
    beta = np.asarray(fit["beta"], dtype=np.float64).ravel()
    gamma = np.asarray(fit["gamma"], dtype=np.float64)
    scales = np.asarray(fit["scales"], dtype=np.float64).ravel()
    active = np.asarray(fit["active"], dtype=bool).ravel()
    if beta.size != Ustack.shape[0] or scales.size != Ustack.shape[0] \
            or active.size != Ustack.shape[0]:
        raise ValueError("fit beta/scales/active lengths must match deltas_raw")
    if gamma.shape != (Xstack.shape[0], Ustack.shape[0]):
        raise ValueError("fit gamma must have shape (n_models, n_deltas)")
    if not Ustack.shape[0]:
        return log_softmax(A, axis=1)
    R = _multi_R(Xstack, Ustack, scales, active, gamma)
    return log_softmax(A + np.einsum("nck,k->nc", R, beta), axis=1)


def crossfit_multi_orthogonal_stage2_residual(base_lp, oos_list, deltas_raw, y,
                                              prompts=None, tau=0.0,
                                              n_splits=5, groups=None,
                                              penalty_k_override=None):
    """Strict prompt-grouped cross-fitting of the multi-model residual.

    Scales, gamma and beta are refitted inside each fold-train and applied
    to the held-out fold.  Returns ``{"oof_lp", "fit", "fold_betas",
    "oof_nll", "base_nll"}`` where ``fit`` is the full-train fit (including
    ``B_cond``/``H_R_cond``/``H_R_erank`` diagnostics), NLLs are
    class-balanced weighted-mean NLLs (same weights as the fit), and
    ``fold_betas`` holds one ``beta`` array per fold.
    """
    if prompts is None:
        prompts = groups
    A = _multi_parse_base(base_lp)
    n, C = A.shape
    Xstack = _multi_stack(oos_list, n, C, "oos_list")
    Ustack = _multi_stack(deltas_raw, n, C, "deltas_raw")
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    tau_f = float(tau)
    if not np.isfinite(tau_f):
        raise ValueError("tau must be finite")
    w = _balanced_weights(codes, C, True)
    G = _orth_n_prompts(prompts, n)
    full = _multi_core(A, Xstack, Ustack, codes, w, G, tau_f,
                       penalty_k_override=penalty_k_override)
    base_nll = _multi_mean_nll(log_softmax(A, axis=1), codes, w)
    folds = _group_folds(prompts, n, int(n_splits)) if prompts is not None else []
    if not folds:
        oof_lp = full["oof_lp"]
        return {"oof_lp": oof_lp, "fit": _multi_public_fit(full),
                "fold_betas": [],
                "oof_nll": _multi_mean_nll(oof_lp, codes, w),
                "base_nll": float(base_nll)}
    prompts_arr = np.asarray(prompts).ravel()
    oof_lp = np.empty_like(full["oof_lp"])
    fold_betas = []
    for train_idx, test_idx in folds:
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)
        w_tr = _balanced_weights(codes[train_idx], C, True)
        G_tr = _orth_n_prompts(prompts_arr[train_idx], train_idx.size)
        core_tr = _multi_core(A[train_idx], Xstack[:, train_idx, :],
                              Ustack[:, train_idx, :], codes[train_idx],
                              w_tr, G_tr, tau_f,
                              penalty_k_override=penalty_k_override)
        if Ustack.shape[0]:
            R_te = _multi_R(Xstack[:, test_idx, :], Ustack[:, test_idx, :],
                            core_tr["scales"], core_tr["active"],
                            core_tr["gamma"])
            oof_lp[test_idx] = log_softmax(
                A[test_idx] + np.einsum("nck,k->nc", R_te, core_tr["beta"]),
                axis=1)
        else:
            oof_lp[test_idx] = log_softmax(A[test_idx], axis=1)
        fold_betas.append(np.array(core_tr["beta"], dtype=np.float64))
    return {"oof_lp": oof_lp, "fit": _multi_public_fit(full),
            "fold_betas": fold_betas,
            "oof_nll": _multi_mean_nll(oof_lp, codes, w),
            "base_nll": float(base_nll)}


# ----------------------------------------------------------------------
# Joint 3-DOF Family-Mass-Preserving Expert Fusion
# ----------------------------------------------------------------------
def _joint_channel_lists(channels, n, C):
    if isinstance(channels, dict):
        names = list(channels.keys())
        raw = [channels[k] for k in names]
    else:
        raw = list(channels)
        names = [str(i) for i in range(len(raw))]
    lists = []
    for name, v in zip(names, raw):
        if isinstance(v, np.ndarray):
            subs = [v] if v.ndim == 2 else list(v) if v.ndim == 3 else None
            if subs is None:
                raise ValueError(f"channels[{name!r}] must be [N, C] arrays")
        elif isinstance(v, (list, tuple)):
            subs = list(v)
        else:
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 2:
                subs = [arr]
            elif arr.ndim == 3:
                subs = list(arr)
            else:
                raise ValueError(f"channels[{name!r}] must be [N, C] arrays")
        block = []
        for e, s in enumerate(subs):
            a = np.asarray(s, dtype=np.float64)
            if a.shape != (n, C):
                raise ValueError(f"channels[{name!r}][{e}] must have shape "
                                 f"({n}, {C}), got {a.shape}")
            block.append(a)
        lists.append(block)
    return names, lists


def _joint_slice_channels(lists, idx):
    return [[a[idx] for a in subs] for subs in lists]


def _joint_topk_mask(base_scores, families, topk):
    n, C = base_scores.shape
    k = int(topk)
    if k < 1 or k > C:
        raise ValueError(f"topk must lie in [1, {C}]")
    top = np.argsort(-base_scores, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n, len(families)), dtype=bool)
    for f, (_, cols) in enumerate(families):
        mask[:, f] = np.isin(top, np.asarray(cols)).any(axis=1)
    return mask


def _joint_lookup_scale(scales_in, ch_name, e, fam_key):
    if not isinstance(scales_in, dict):
        return 0.0, 0.0
    for ch_key in (ch_name, str(ch_name)):
        if ch_key not in scales_in:
            continue
        ch_block = scales_in[ch_key]
        if not isinstance(ch_block, dict):
            continue
        for e_key in (e, str(e)):
            if e_key not in ch_block:
                continue
            fam_block = ch_block[e_key]
            if not isinstance(fam_block, dict):
                continue
            for f_key in (fam_key, str(fam_key)):
                if f_key in fam_block:
                    pair = fam_block[f_key]
                    try:
                        return float(pair[0]), float(pair[1])
                    except Exception:
                        return 0.0, 0.0
    return 0.0, 0.0


def _joint_deltas(base_logp, lists, names, families, mask, w,
                  scales_in=None, denom_counts=None, subtractive=True):
    """Channel deltas (H, N, C) and (s0|eF, seF) scales per sub-expert.

    ``s_{eF}`` / ``s_{0|e,F}`` are weighted RMS values on valid rows
    (``denominator |F| * sum_valid w``); degenerate/empty cases give 0.
    When ``subtractive=True`` (legacy convex mode), a sub-expert contributes
    ``(s0/se) u_e - u_0`` on valid rows when ``se > 1e-12`` and 0 otherwise.
    When ``subtractive=False`` (additive F2 log-opinion-pool mode), it
    contributes ``(s0/se) u_e`` directly without shrinking ``u_0``.
    Across sub-experts within a channel, each ``(row, family)`` contribution is
    averaged by ``max(1, sum_e m_{ie})`` (the number of finite valid
    contributing sub-experts on that row/family) rather than fixed
    ``len(subs)``, preventing silent shrinkage when one sub-expert is missing
    or timed out on a row.
    """
    del denom_counts  # retained in signature for backward compatibility
    n, C = base_logp.shape
    H = len(names)
    Dstack = np.zeros((H, n, C), dtype=np.float64)
    has_expert = np.zeros((n, len(families)), dtype=bool)
    scales = {}
    counts = []
    for hi, ch_name in enumerate(names):
        subs = lists[hi] if hi < len(lists) else []
        counts.append(int(len(subs)))
        ch_valid_cnt = np.zeros((n, len(families)), dtype=np.int64)
        ch_scales = {}
        scales[ch_name] = ch_scales
        for e, S in enumerate(subs):
            e_scales = {}
            ch_scales[e] = e_scales
            for f, (fam_key, cols) in enumerate(families):
                cols_arr = np.asarray(cols, dtype=np.int64)
                Sf = S[:, cols_arr]
                valid = mask[:, f] & np.isfinite(Sf).all(axis=1)
                baseF = base_logp[:, cols_arr]
                u0 = baseF - baseF.mean(axis=1, keepdims=True)
                u0 = np.where(np.isfinite(u0), u0, 0.0)
                S_clean = np.where(np.isfinite(Sf), Sf, 0.0)
                ue = S_clean - S_clean.mean(axis=1, keepdims=True)
                if scales_in is None:
                    if valid.any() and float(w[valid].sum()) > 0.0:
                        wv = w[valid]
                        dw = float(wv.sum()) * float(cols_arr.size)
                        se = float(np.sqrt(
                            float(np.sum(wv * np.sum(ue[valid] ** 2, axis=1))) / dw))
                        s0 = float(np.sqrt(
                            float(np.sum(wv * np.sum(u0[valid] ** 2, axis=1))) / dw))
                    else:
                        s0 = se = 0.0
                else:
                    s0, se = _joint_lookup_scale(scales_in, ch_name, e, fam_key)
                e_scales[fam_key] = (float(s0), float(se))
                if valid.any() and se > 1e-12:
                    idx = np.flatnonzero(valid)
                    has_expert[idx, f] = True
                    ch_valid_cnt[idx, f] += 1
                    if subtractive:
                        d_valid = (s0 / se) * ue[idx] - u0[idx]
                    else:
                        d_valid = (s0 / se) * ue[idx]
                    Dstack[hi][np.ix_(idx, cols_arr)] += d_valid
        for f, (_, cols) in enumerate(families):
            active_f = ch_valid_cnt[:, f] > 1
            if active_f.any():
                cols_arr = np.asarray(cols, dtype=np.int64)
                idx_f = np.flatnonzero(active_f)
                Dstack[hi][np.ix_(idx_f, cols_arr)] /= (
                    ch_valid_cnt[idx_f, f][:, None].astype(np.float64)
                )
    return Dstack, scales, counts, has_expert


def _joint_apply_from_deltas(base_logp, Dstack, b, families, mask,
                             base_scale_offset=0.0, has_expert=None):
    out = np.array(base_logp, dtype=np.float64, copy=True)
    a0 = float(base_scale_offset)
    b = np.asarray(b, dtype=np.float64).ravel() if Dstack.shape[0] else np.empty(0)
    if (Dstack.shape[0] == 0 or not np.any(b)) and a0 == 0.0:
        return out
    delta_all = np.einsum("h,hnc->nc", b, Dstack) if (Dstack.shape[0] and np.any(b)) else None
    for f, (_, cols) in enumerate(families):
        if len(cols) <= 1:
            continue
        active = mask[:, f] if has_expert is None else (mask[:, f] & has_expert[:, f])
        if not active.any():
            continue
        cols_arr = np.asarray(cols, dtype=np.int64)
        baseF = base_logp[np.ix_(active, cols_arr)]
        u0 = baseF - baseF.mean(axis=1, keepdims=True)
        log_num = (1.0 + a0) * u0
        if delta_all is not None:
            log_num = log_num + delta_all[np.ix_(active, cols_arr)]
        log_mass = logsumexp(baseF, axis=1)
        out[np.ix_(active, cols_arr)] = (
            log_mass[:, None] + log_num - logsumexp(log_num, axis=1)[:, None])
    return out


def _joint_predict(base_logp, lists, names, families, topk, scales,
                   counts, b, mode="subtractive", a0=0.0):
    mask = _joint_topk_mask(base_logp, families, topk)
    w_dummy = np.ones(base_logp.shape[0], dtype=np.float64)
    subtractive = (str(mode) != "additive")
    Dstack, _, _, has_expert = _joint_deltas(
        base_logp, lists, names, families, mask,
        w_dummy, scales_in=scales,
        denom_counts=counts, subtractive=subtractive)
    return _joint_apply_from_deltas(
        base_logp, Dstack, b, families, mask,
        base_scale_offset=(0.0 if subtractive else float(a0)),
        has_expert=(None if subtractive else has_expert))


def _joint_fit_core(base_logp, lists, names, codes, w, families, topk, l2,
                    mode="subtractive", l2_a=20.0):
    n, C = base_logp.shape
    l2 = float(l2)
    l2_a = float(l2_a)
    mode_s = str(mode).strip().lower()
    if mode_s not in ("subtractive", "additive"):
        raise ValueError(f"mode must be 'subtractive' or 'additive', got {mode!r}")
    if not np.isfinite(l2) or l2 < 0.0 or not np.isfinite(l2_a) or l2_a < 0.0:
        raise ValueError("l2 and l2_a must be finite and >= 0")
    subtractive = (mode_s != "additive")
    mask = _joint_topk_mask(base_logp, families, topk)
    Dstack, scales, counts, has_expert = _joint_deltas(
        base_logp, lists, names, families,
        mask, w, subtractive=subtractive)
    H = len(names)
    rows = np.arange(n)
    pos_maps = []
    for _, cols in families:
        pm = np.full(C, -1, dtype=np.int64)
        pm[np.asarray(cols)] = np.arange(len(cols))
        pos_maps.append(pm)

    a0 = 0.0
    b = np.zeros(H, dtype=np.float64)
    if subtractive:
        def obj_grad(b_in):
            b_vec = np.asarray(b_in, dtype=np.float64).ravel()
            lp = _joint_apply_from_deltas(base_logp, Dstack, b_vec, families, mask)
            loss = float(-(w @ lp[rows, codes]) + l2 * float(np.sum(b_vec ** 2)))
            grad = 2.0 * l2 * b_vec.copy()
            if H:
                delta_all = np.einsum("h,hnc->nc", b_vec, Dstack)
                for f, (_, cols) in enumerate(families):
                    if len(cols) <= 1:
                        continue
                    cols_arr = np.asarray(cols, dtype=np.int64)
                    idx = np.flatnonzero(mask[:, f] & (pos_maps[f][codes] >= 0))
                    if idx.size == 0:
                        continue
                    baseF = base_logp[np.ix_(idx, cols_arr)]
                    log_num = baseF + delta_all[np.ix_(idx, cols_arr)]
                    r = np.exp(log_softmax(log_num, axis=1))
                    Dsub = Dstack[:, idx, :][:, :, cols_arr]
                    exp_d = np.einsum("nl,hnl->nh", r, Dsub)
                    pos_y = pos_maps[f][codes[idx]]
                    d_y = Dsub[:, np.arange(idx.size), pos_y].T
                    grad = grad + w[idx] @ (exp_d - d_y)
            return loss, np.asarray(grad, dtype=np.float64)

        if H:
            cons = [{"type": "ineq",
                     "fun": lambda x: 1.0 - float(np.sum(x)),
                     "jac": lambda x: -np.ones_like(x)}]
            res = minimize(obj_grad, b, jac=True, method="SLSQP",
                           bounds=[(0.0, None)] * H, constraints=cons,
                           options={"maxiter": 500, "ftol": 1e-12})
            b = np.clip(np.asarray(res.x, dtype=np.float64).ravel(), 0.0, None)
            if b.sum() > 1.0:
                b = b / b.sum()
    else:
        # F2 additive independent-base-temperature log-opinion-pool:
        # z_F = (1 + a0) * u_0 + sum_h b_h * (s0/se) * u_h, b_h >= 0.
        fam_idx = []
        fam_pos = []
        fam_u0 = []
        fam_D = []
        for f, (_, cols) in enumerate(families):
            if len(cols) <= 1:
                continue
            cols_arr = np.asarray(cols, dtype=np.int64)
            idx = np.flatnonzero(mask[:, f] & has_expert[:, f] & (pos_maps[f][codes] >= 0))
            if idx.size == 0:
                continue
            baseF = base_logp[np.ix_(idx, cols_arr)]
            u0 = baseF - baseF.mean(axis=1, keepdims=True)
            fam_idx.append(idx)
            fam_pos.append(pos_maps[f][codes[idx]])
            fam_u0.append(u0)
            fam_D.append(Dstack[:, idx, :][:, :, cols_arr])

        def obj_grad_add(theta):
            th = np.asarray(theta, dtype=np.float64).ravel()
            a_v = float(th[0])
            b_v = th[1:]
            loss = l2_a * (a_v ** 2) + l2 * float(np.sum(b_v ** 2))
            ga = 2.0 * l2_a * a_v
            gb = 2.0 * l2 * b_v.copy()
            for idx, py, u0, Dsub in zip(fam_idx, fam_pos, fam_u0, fam_D):
                wi = w[idx]
                z = (1.0 + a_v) * u0
                if H:
                    z = z + np.einsum("h,hnl->nl", b_v, Dsub)
                ls = log_softmax(z, axis=1)
                r = np.exp(ls)
                loss -= float(wi @ ls[np.arange(idx.size), py])
                diff = r
                diff[np.arange(idx.size), py] -= 1.0
                wdiff = wi[:, None] * diff
                ga += float(np.sum(wdiff * u0))
                if H:
                    gb = gb + np.einsum("nl,hnl->h", wdiff, Dsub)
            return float(loss), np.concatenate([[ga], gb]).astype(np.float64)

        if fam_idx:
            x0 = np.zeros(1 + H, dtype=np.float64)
            bnds = [(-0.8, 3.0)] + [(0.0, 4.0)] * H
            res = minimize(obj_grad_add, x0, jac=True, method="L-BFGS-B",
                           bounds=bnds, options={"maxiter": 400, "ftol": 1e-12})
            th_opt = np.asarray(res.x, dtype=np.float64).ravel()
            a0 = float(np.clip(th_opt[0], -0.8, 3.0))
            b = np.clip(th_opt[1:], 0.0, 4.0)

    lp_after = _joint_apply_from_deltas(
        base_logp, Dstack, b, families, mask, base_scale_offset=a0,
        has_expert=(None if subtractive else has_expert))
    loss = float(-(w @ lp_after[rows, codes]) + l2 * float(np.sum(b ** 2))
                 + (0.0 if subtractive else l2_a * (a0 ** 2)))
    return {"b": b, "a0": float(a0), "mode": mode_s, "l2_a": float(l2_a),
            "loss": loss, "oof_lp": lp_after, "scales": scales,
            "expert_counts": counts}


def _joint_fit_dict(core, names, families, topk, l2):
    fam_dict = {key: [int(c) for c in cols] for key, cols in families}
    scales = core["scales"]
    base_rms, expert_rms = {}, {}
    for ch_name, ch_block in scales.items():
        base_rms[ch_name], expert_rms[ch_name] = {}, {}
        for e, fam_block in ch_block.items():
            base_rms[ch_name][e] = {fk: float(v[0]) for fk, v in fam_block.items()}
            expert_rms[ch_name][e] = {fk: float(v[1]) for fk, v in fam_block.items()}
    b = core["b"]
    return {"b": b, "beta": b, "betas": b,
            "a0": float(core.get("a0", 0.0)),
            "mode": str(core.get("mode", "subtractive")),
            "l2_a": float(core.get("l2_a", 20.0)),
            "channel_names": list(names), "channels": list(names),
            "family_cols": fam_dict, "families": fam_dict,
            "topk": int(topk), "l2": float(l2),
            "scales": scales, "scale_pairs": scales,
            "expert_scales": scales,
            "base_scales": base_rms, "base_rms": base_rms,
            "expert_rms": expert_rms,
            "expert_counts": list(core["expert_counts"]),
            "channel_expert_counts": list(core["expert_counts"]),
            "n_channels": int(len(names)), "loss": float(core["loss"]),
            "oof_lp": core["oof_lp"]}


def _joint_parse_base(base_lp):
    raw = np.asarray(base_lp, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    n, C = raw.shape
    lp = _log_probs_from_scores(_as_scores(raw, n, C, "base_lp"), "base_lp")
    if not np.isfinite(lp).all():
        if np.isnan(lp).any() or np.isposinf(lp).any():
            raise ValueError("base_lp contains NaN or +inf")
        if (~np.isfinite(lp)).all(axis=1).any():
            raise ValueError("base_lp contains an all-(-inf) row")
        lp = log_softmax(np.maximum(lp, np.log(1e-300)), axis=1)
    return lp


def fit_joint_family_experts(base_lp, channels, y, prompts, family_cols,
                             topk=2, l2=5.0, class_balanced=True,
                             mode="subtractive", l2_a=20.0):
    """Joint family-mass-preserving expert fusion with shared ``b >= 0``.

    Supports ``mode="subtractive"`` (legacy convex interpolation, ``sum b <= 1``)
    and ``mode="additive"`` (F2 independent shared-temperature log-opinion-pool
    ``z_F = (1 + a0) u_0 + sum_h b_h (s0/se) u_h``, ``b >= 0``, regularized by
    ``l2_a * a0^2 + l2 * ||b||^2``).
    """
    base_logp = _joint_parse_base(base_lp)
    n, C = base_logp.shape
    names, lists = _joint_channel_lists(channels, n, C)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    families, _ = _parse_families(family_cols, C)
    w = _balanced_weights(codes, C, bool(class_balanced))
    core = _joint_fit_core(base_logp, lists, names, codes, w, families,
                           topk, l2, mode=mode, l2_a=l2_a)
    return _joint_fit_dict(core, names, families, topk, l2)


def apply_joint_family_experts(base_lp, channels, fit):
    """Apply a joint family-expert fit (saved scales/b/a0/mode) to new rows."""
    if not isinstance(fit, dict):
        raise ValueError("fit must be the dict returned by fit_joint_family_experts")
    b = fit.get("b", fit.get("beta", fit.get("betas")))
    if b is None:
        raise ValueError("fit must contain b/beta")
    b = np.asarray(b, dtype=np.float64).ravel()
    names_fit = fit.get("channel_names") or fit.get("channels") or []
    fam_fit = fit.get("family_cols", fit.get("families"))
    if fam_fit is None:
        raise ValueError("fit must contain family_cols")
    topk = fit.get("topk", 2)
    scales = fit.get("scales", fit.get("expert_scales",
                                       fit.get("scale_pairs")))
    counts = fit.get("expert_counts", fit.get("channel_expert_counts"))
    mode = str(fit.get("mode", "subtractive"))
    a0 = float(fit.get("a0", 0.0))
    base_logp = _joint_parse_base(base_lp)
    n, C = base_logp.shape
    names_passed, lists_passed = _joint_channel_lists(channels, n, C)
    if names_fit:
        is_dict = isinstance(channels, dict)
        lists_use = []
        for pos, name in enumerate(names_fit):
            hit = None
            for cand in (name, str(name)):
                if cand in names_passed:
                    hit = lists_passed[names_passed.index(cand)]
                    break
            if hit is None:
                hit = [] if is_dict else (lists_passed[pos] if pos < len(lists_passed) else [])
            lists_use.append(hit)
        names_use = list(names_fit)
    else:
        names_use, lists_use = names_passed, lists_passed
    families, _ = _parse_families(fam_fit, C)
    return _joint_predict(base_logp, lists_use, names_use, families, topk,
                          scales, counts, b, mode=mode, a0=a0)


def crossfit_joint_family_experts(base_lp, channels, y, prompts, family_cols,
                                  topk=2, l2=5.0, n_splits=5,
                                  class_balanced=True,
                                  mode="subtractive", l2_a=20.0):
    """Prompt-grouped cross-fitting of the joint family-expert fusion.

    Scales, ``a0`` (in additive mode) and ``b`` are refitted on each
    fold-train and applied to the held-out fold (routing is per-row from the
    frozen base).  Returns a dict with cross-fitted ``oof_lp``, the full-train
    ``fit``, ``fold_betas`` (one ``b`` array per fold; aliases
    ``fold_b``/``fold_bs``), ``fold_a0``, ``a0``, ``b``/``beta`` (full fit)
    and weighted-mean ``oof_nll``/``base_nll``.
    """
    base_logp = _joint_parse_base(base_lp)
    n, C = base_logp.shape
    names, lists = _joint_channel_lists(channels, n, C)
    codes = _encode_y(y, C)
    if codes.size != n:
        raise ValueError("y length must match base_lp")
    families, _ = _parse_families(family_cols, C)
    w_full = _balanced_weights(codes, C, bool(class_balanced))
    full = _joint_fit_core(base_logp, lists, names, codes, w_full, families,
                           topk, l2, mode=mode, l2_a=l2_a)
    full_fit = _joint_fit_dict(full, names, families, topk, l2)
    base_nll = _multi_mean_nll(base_logp, codes, w_full)
    folds = _group_folds(prompts, n, int(n_splits)) if prompts is not None else []
    if not folds:
        oof_lp = full["oof_lp"]
        return {"oof_lp": oof_lp, "fit": full_fit, "fold_betas": [],
                "fold_b": [], "fold_bs": [], "fold_a0": [],
                "a0": float(full.get("a0", 0.0)), "mode": str(full.get("mode", mode)),
                "b": full["b"], "beta": full["b"],
                "oof_nll": _multi_mean_nll(oof_lp, codes, w_full),
                "base_nll": float(base_nll)}
    oof_lp = np.empty_like(full["oof_lp"])
    fold_bs = []
    fold_a0s = []
    for train_idx, test_idx in folds:
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)
        w_tr = _balanced_weights(codes[train_idx], C, bool(class_balanced))
        core_tr = _joint_fit_core(base_logp[train_idx],
                                  _joint_slice_channels(lists, train_idx),
                                  names, codes[train_idx], w_tr, families,
                                  topk, l2, mode=mode, l2_a=l2_a)
        oof_lp[test_idx] = _joint_predict(
            base_logp[test_idx], _joint_slice_channels(lists, test_idx),
            names, families, topk, core_tr["scales"],
            core_tr["expert_counts"], core_tr["b"],
            mode=core_tr.get("mode", mode), a0=core_tr.get("a0", 0.0))
        fold_bs.append(np.array(core_tr["b"], dtype=np.float64))
        fold_a0s.append(float(core_tr.get("a0", 0.0)))
    return {"oof_lp": oof_lp, "fit": full_fit, "fold_betas": fold_bs,
            "fold_b": fold_bs, "fold_bs": fold_bs, "fold_a0": fold_a0s,
            "a0": float(full.get("a0", 0.0)), "mode": str(full.get("mode", mode)),
            "b": full["b"], "beta": full["b"],
            "oof_nll": _multi_mean_nll(oof_lp, codes, w_full),
            "base_nll": float(base_nll)}


# ----------------------------------------------------------------------
# 1-DOF Binary-Branch Mass-Preserving Cross-Family Offset (Codex B*)
# ----------------------------------------------------------------------
def binary_branch_route_mask(base_lp, branch_a, branch_b, mode="narrow", topk=2):
    """Deterministic frozen routing mask for binary-branch offset ``B*``.

    ``branch_a`` and ``branch_b`` are disjoint class-column sequences (e.g.
    ``[0]`` for Fable-5 vs ``[9, 10]`` for GLM-5.3/Flash).
    - ``mode="narrow"`` (Codex preferred): True iff Top-``topk`` (stable
      descending sort) contains at least one column from ``branch_a`` AND at
      least one column from ``branch_b`` (for ``topk=2``, exact cross-branch
      Top-2 collision).
    - ``mode="wide"``: True iff Top-``topk`` intersects ``branch_a | branch_b``.
    """
    scores = np.asarray(base_lp, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("base_lp must be a 2-D (n, C) array")
    n, C = scores.shape
    a_cols = np.asarray([int(c) for c in branch_a], dtype=np.int64)
    b_cols = np.asarray([int(c) for c in branch_b], dtype=np.int64)
    if a_cols.size == 0 or b_cols.size == 0:
        raise ValueError("branch_a and branch_b must be non-empty")
    if set(a_cols.tolist()) & set(b_cols.tolist()):
        raise ValueError("branch_a and branch_b must be disjoint")
    top = np.argsort(-scores, axis=1, kind="stable")[:, :int(topk)]
    hit_a = np.isin(top, a_cols).any(axis=1)
    hit_b = np.isin(top, b_cols).any(axis=1)
    if mode == "narrow":
        return hit_a & hit_b
    if mode == "wide":
        return hit_a | hit_b
    raise ValueError(f"mode must be 'narrow' or 'wide', got {mode!r}")


def _binary_branch_ratios(base_logp, expert_lp, a_cols, b_cols):
    """Base log-odds ``r0``, expert log-odds ``re``, and finite expert mask."""
    la_0 = logsumexp(base_logp[:, a_cols], axis=1)
    lb_0 = logsumexp(base_logp[:, b_cols], axis=1)
    r0 = la_0 - lb_0
    sub_a = expert_lp[:, a_cols]
    sub_b = expert_lp[:, b_cols]
    fin = np.isfinite(sub_a).all(axis=1) & np.isfinite(sub_b).all(axis=1)
    re = np.zeros_like(r0)
    if fin.any():
        re[fin] = logsumexp(sub_a[fin], axis=1) - logsumexp(sub_b[fin], axis=1)
    return r0, re, fin


def _binary_branch_apply(base_logp, r0, re, active, a_cols, b_cols, s0, se, beta):
    """Exact branch-odds update preserving total branch mass and intra-branch ratios."""
    out = np.array(base_logp, dtype=np.float64, copy=True)
    beta_f = float(beta)
    if beta_f == 0.0 or float(se) <= 1e-12 or not np.any(active):
        return out
    idx = np.flatnonzero(active)
    la_0 = logsumexp(base_logp[np.ix_(idx, a_cols)], axis=1)
    lb_0 = logsumexp(base_logp[np.ix_(idx, b_cols)], axis=1)
    log_m = np.logaddexp(la_0, lb_0)
    d = (float(s0) / float(se)) * re[idx] - r0[idx]
    r_new = r0[idx] + beta_f * d
    # log(sigmoid(r_new)) = -softplus(-r_new), log(1 - sigmoid(r_new)) = -softplus(r_new)
    log_pa = log_m - np.logaddexp(0.0, -r_new)
    log_pb = log_m - np.logaddexp(0.0, r_new)
    out[np.ix_(idx, a_cols)] = (
        base_logp[np.ix_(idx, a_cols)] - la_0[:, None] + log_pa[:, None])
    out[np.ix_(idx, b_cols)] = (
        base_logp[np.ix_(idx, b_cols)] - lb_0[:, None] + log_pb[:, None])
    return out


def _binary_branch_fit_core(base_logp, expert_lp, codes, w, a_cols, b_cols,
                            route_mode, topk, l2):
    mask = binary_branch_route_mask(base_logp, a_cols, b_cols,
                                    mode=route_mode, topk=topk)
    r0, re, fin = _binary_branch_ratios(base_logp, expert_lp, a_cols, b_cols)
    active = mask & fin
    if active.any() and float(w[active].sum()) > 0.0:
        wv = w[active]
        s0 = float(np.sqrt(float(np.sum(wv * (r0[active] ** 2))) / float(wv.sum())))
        se = float(np.sqrt(float(np.sum(wv * (re[active] ** 2))) / float(wv.sum())))
    else:
        s0 = se = 0.0
    beta = 0.0
    rows = np.arange(codes.size)
    if active.any() and se > 1e-12:
        l2_f = float(l2)
        def obj(x):
            b = float(x[0])
            lp = _binary_branch_apply(base_logp, r0, re, active, a_cols, b_cols, s0, se, b)
            return float(-(w @ lp[rows, codes]) + l2_f * (b ** 2))
        res = minimize(obj, np.array([0.0]), method="L-BFGS-B",
                       bounds=[(0.0, 1.0)], options={"maxiter": 200, "ftol": 1e-12})
        beta = float(np.clip(res.x[0], 0.0, 1.0))
    oof_lp = _binary_branch_apply(base_logp, r0, re, active, a_cols, b_cols, s0, se, beta)
    return {"beta": beta, "s0": s0, "se": se, "n_active": int(active.sum()),
            "oof_lp": oof_lp}


def apply_binary_branch_offset(base_lp, expert_lp, fit):
    """Apply a fitted 1-DOF binary-branch ``B*`` offset to new rows."""
    base_logp = _joint_parse_base(base_lp)
    exp_arr = np.asarray(expert_lp, dtype=np.float64)
    if exp_arr.shape != base_logp.shape:
        raise ValueError(f"expert_lp shape {exp_arr.shape} != base_lp {base_logp.shape}")
    a_cols = np.asarray(fit["branch_a"], dtype=np.int64)
    b_cols = np.asarray(fit["branch_b"], dtype=np.int64)
    mask = binary_branch_route_mask(base_logp, a_cols, b_cols,
                                    mode=fit.get("route_mode", "narrow"),
                                    topk=int(fit.get("topk", 2)))
    r0, re, fin = _binary_branch_ratios(base_logp, exp_arr, a_cols, b_cols)
    return _binary_branch_apply(base_logp, r0, re, mask & fin, a_cols, b_cols,
                                float(fit["s0"]), float(fit["se"]), float(fit["beta"]))


def crossfit_binary_branch_offset(base_lp, expert_lp, y, prompts,
                                  branch_a, branch_b, *, route_mode="narrow",
                                  topk=2, l2=5.0, n_splits=5,
                                  class_balanced=True):
    """Strict prompt-grouped 5-fold cross-fitting of Codex 1-DOF ``B*`` offset."""
    base_logp = _joint_parse_base(base_lp)
    n, C = base_logp.shape
    exp_arr = np.asarray(expert_lp, dtype=np.float64)
    if exp_arr.shape != (n, C):
        raise ValueError(f"expert_lp shape {exp_arr.shape} != base_lp {(n, C)}")
    codes = _encode_y(y, C)
    a_cols = np.asarray([int(c) for c in branch_a], dtype=np.int64)
    b_cols = np.asarray([int(c) for c in branch_b], dtype=np.int64)
    w_full = _balanced_weights(codes, C, bool(class_balanced))
    full = _binary_branch_fit_core(base_logp, exp_arr, codes, w_full,
                                   a_cols, b_cols, route_mode, topk, l2)
    full_fit = {"beta": float(full["beta"]), "s0": float(full["s0"]),
                "se": float(full["se"]), "branch_a": a_cols.tolist(),
                "branch_b": b_cols.tolist(), "route_mode": str(route_mode),
                "topk": int(topk), "l2": float(l2),
                "n_active": int(full["n_active"])}
    base_nll = _multi_mean_nll(base_logp, codes, w_full)
    folds = _group_folds(prompts, n, int(n_splits)) if prompts is not None else []
    if not folds:
        return {"oof_lp": full["oof_lp"], "fit": full_fit, "beta": full["beta"],
                "fold_betas": [], "oof_nll": _multi_mean_nll(full["oof_lp"], codes, w_full),
                "base_nll": float(base_nll)}
    oof_lp = np.empty_like(full["oof_lp"])
    fold_betas = []
    for train_idx, test_idx in folds:
        tr, te = np.asarray(train_idx), np.asarray(test_idx)
        w_tr = _balanced_weights(codes[tr], C, bool(class_balanced))
        core_tr = _binary_branch_fit_core(base_logp[tr], exp_arr[tr], codes[tr], w_tr,
                                          a_cols, b_cols, route_mode, topk, l2)
        fit_tr = dict(full_fit, beta=core_tr["beta"], s0=core_tr["s0"], se=core_tr["se"])
        oof_lp[te] = apply_binary_branch_offset(base_logp[te], exp_arr[te], fit_tr)
        fold_betas.append(float(core_tr["beta"]))
    return {"oof_lp": oof_lp, "fit": full_fit, "beta": float(full["beta"]),
            "fold_betas": fold_betas,
            "oof_nll": _multi_mean_nll(oof_lp, codes, w_full),
            "base_nll": float(base_nll)}


# ----------------------------------------------------------------------
# v58: 1-DOF Uncentered Mass-Preserving Cross-Family ATLAS-18 Fusion
# ----------------------------------------------------------------------
def _xfam_fam_of_col(family_cols, C):
    fam_of = np.arange(int(C), dtype=np.int64)
    if isinstance(family_cols, dict):
        items = list(family_cols.values())
    else:
        items = list(family_cols)
    for fi, cols in enumerate(items):
        for c in cols:
            fam_of[int(c)] = int(fi)
    return fam_of


def _xfam_route_top2(base_logp, scores, fam_of_col, tau):
    order = np.argsort(-base_logp, axis=1)
    c1 = order[:, 0].astype(np.int64)
    c2 = order[:, 1].astype(np.int64)
    rows = np.arange(base_logp.shape[0])
    margin = base_logp[rows, c1] - base_logp[rows, c2]
    diff_fam = fam_of_col[c1] != fam_of_col[c2]
    fin = np.isfinite(scores[rows, c1]) & np.isfinite(scores[rows, c2])
    elig = diff_fam & fin & (margin < float(tau))
    return elig, c1, c2, margin


def _xfam_route_top3(base_logp, scores, fam_of_col, tau):
    order = np.argsort(-base_logp, axis=1)
    t3 = order[:, :3].astype(np.int64)
    rows = np.arange(base_logp.shape[0])
    margin = base_logp[rows, t3[:, 0]] - base_logp[rows, t3[:, 1]]
    f0, f1, f2 = fam_of_col[t3[:, 0]], fam_of_col[t3[:, 1]], fam_of_col[t3[:, 2]]
    spans_2plus = ~((f0 == f1) & (f1 == f2))
    fin3 = np.isfinite(scores[rows[:, None], t3]).all(axis=1)
    elig = spans_2plus & fin3 & (margin < float(tau))
    return elig, t3, margin


def _xfam_apply_top2(base_logp, scores, elig, c1, c2, s0, se, beta):
    out = np.asarray(base_logp, dtype=np.float64).copy()
    if float(beta) <= 0.0 or float(se) <= 1e-12 or not np.any(elig):
        return out
    idx = np.flatnonzero(elig)
    a, b = c1[idx], c2[idx]
    z1, z2 = out[idx, a], out[idx, b]
    L12 = np.logaddexp(z1, z2)
    ell0 = z1 - z2
    s_diff = scores[idx, a] - scores[idx, b]
    ell_new = ell0 + (float(beta) * float(s0) / float(se)) * s_diff
    out[idx, a] = L12 - np.logaddexp(0.0, -ell_new)
    out[idx, b] = L12 - np.logaddexp(0.0, ell_new)
    return out


def _xfam_fit_top2_fold(base_logp, scores, elig, c1, c2, codes, w, l2=5.0):
    n_el = int(elig.sum())
    if n_el < 5:
        return {"beta": 0.0, "eff_b": 0.0, "s0": 0.0, "se": 0.0, "n_elig": n_el}
    idx = np.flatnonzero(elig)
    a, b = c1[idx], c2[idx]
    ell0 = base_logp[idx, a] - base_logp[idx, b]
    s_diff = scores[idx, a] - scores[idx, b]
    w_el = w[idx]
    s0 = float(np.sqrt(float(np.sum(w_el * (0.25 * ell0 * ell0))) / float(w_el.sum())))
    se = float(np.sqrt(float(np.sum(w_el * (0.25 * s_diff * s_diff))) / float(w_el.sum())))
    if se <= 1e-12 or s0 <= 1e-12:
        return {"beta": 0.0, "eff_b": 0.0, "s0": s0, "se": se, "n_elig": n_el}
    y_el = codes[idx]
    in_pair = (y_el == a) | (y_el == b)
    if int(in_pair.sum()) < 3:
        return {"beta": 0.0, "eff_b": 0.0, "s0": s0, "se": se, "n_elig": n_el}
    t_p = (y_el[in_pair] == a[in_pair]).astype(np.float64)
    ell0_p = ell0[in_pair]
    sd_p = (s0 / se) * s_diff[in_pair]
    w_p = w_el[in_pair]
    l2_f = float(l2)

    def _obj_grad(x):
        bv = float(x[0])
        ell = ell0_p + bv * sd_p
        loss = float(np.sum(w_p * (np.logaddexp(0.0, ell) - t_p * ell)) + l2_f * bv * bv)
        grad = float(np.sum(w_p * (expit(ell) - t_p) * sd_p) + 2.0 * l2_f * bv)
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        _obj_grad, np.array([0.0], dtype=np.float64), jac=True,
        method="L-BFGS-B", bounds=[(0.0, 10.0)], options={"maxiter": 200, "ftol": 1e-13},
    )
    beta = float(np.clip(res.x[0], 0.0, 10.0))
    return {"beta": beta, "eff_b": float(beta * s0 / se), "s0": s0, "se": se, "n_elig": n_el}


def _xfam_apply_top3(base_logp, scores, elig, t3_cols, fam_of_col, s0, se, beta,
                     pure_xfam_odds=True):
    out = np.asarray(base_logp, dtype=np.float64).copy()
    if float(beta) <= 0.0 or float(se) <= 1e-12 or not np.any(elig):
        return out
    idx = np.flatnonzero(elig)
    scale = float(beta) * float(s0) / float(se)
    if not pure_xfam_odds:
        cols = t3_cols[idx]
        z3 = out[idx[:, None], cols]
        s3 = scores[idx[:, None], cols]
        L3 = logsumexp(z3, axis=1, keepdims=True)
        u_e = s3 - s3.mean(axis=1, keepdims=True)
        out[idx[:, None], cols] = L3 + log_softmax(z3 + scale * u_e, axis=1)
        return out
    for r in idx.tolist():
        cols = t3_cols[r]
        z3 = out[r, cols]
        s3 = scores[r, cols]
        L3 = float(logsumexp(z3))
        fams = [int(fam_of_col[int(c)]) for c in cols]
        if len(set(fams)) == 3:
            u_e = s3 - s3.mean()
            out[r, cols] = L3 + log_softmax(z3 + scale * u_e)
        else:
            if fams[0] == fams[1]:
                dup_i, solo_i = [0, 1], 2
            elif fams[0] == fams[2]:
                dup_i, solo_i = [0, 2], 1
            else:
                dup_i, solo_i = [1, 2], 0
            z_dup = z3[dup_i]
            L_dup = float(logsumexp(z_dup))
            w_dup = np.exp(z_dup - L_dup)
            s_dup = float(np.dot(w_dup, s3[dup_i]))
            s_solo = float(s3[solo_i])
            ell_new = (L_dup - float(z3[solo_i])) + scale * (s_dup - s_solo)
            L_dup_new = L3 - float(np.logaddexp(0.0, -ell_new))
            L_solo_new = L3 - float(np.logaddexp(0.0, ell_new))
            out[r, cols[dup_i[0]]] = (z_dup[0] - L_dup) + L_dup_new
            out[r, cols[dup_i[1]]] = (z_dup[1] - L_dup) + L_dup_new
            out[r, cols[solo_i]] = L_solo_new
    return out


def _xfam_fit_top3_fold(base_logp, scores, elig, t3_cols, codes, w, fam_of_col,
                        pure_xfam_odds=True, l2=5.0):
    n_el = int(elig.sum())
    if n_el < 5:
        return {"beta": 0.0, "eff_b": 0.0, "s0": 0.0, "se": 0.0, "n_elig": n_el}
    idx = np.flatnonzero(elig)
    w_el = w[idx]
    if not pure_xfam_odds:
        cols_e = t3_cols[idx]
        z3_e = base_logp[idx[:, None], cols_e]
        s3_e = scores[idx[:, None], cols_e]
        u0_e = z3_e - z3_e.mean(axis=1, keepdims=True)
        ue_e = s3_e - s3_e.mean(axis=1, keepdims=True)
        sq0 = np.mean(u0_e * u0_e, axis=1)
        sqe = np.mean(ue_e * ue_e, axis=1)
    else:
        sq0 = np.zeros(idx.size, dtype=np.float64)
        sqe = np.zeros(idx.size, dtype=np.float64)
        for ii, r in enumerate(idx.tolist()):
            cols = t3_cols[r]
            z3 = base_logp[r, cols]
            s3 = scores[r, cols]
            fams = [int(fam_of_col[int(c)]) for c in cols]
            if len(set(fams)) == 3:
                u0 = z3 - z3.mean()
                ue = s3 - s3.mean()
                sq0[ii] = float(np.mean(u0 * u0))
                sqe[ii] = float(np.mean(ue * ue))
            else:
                if fams[0] == fams[1]:
                    dup_i, solo_i = [0, 1], 2
                elif fams[0] == fams[2]:
                    dup_i, solo_i = [0, 2], 1
                else:
                    dup_i, solo_i = [1, 2], 0
                z_dup = z3[dup_i]
                L_dup = float(logsumexp(z_dup))
                w_dup = np.exp(z_dup - L_dup)
                s_dup = float(np.dot(w_dup, s3[dup_i]))
                d0 = L_dup - float(z3[solo_i])
                de = s_dup - float(s3[solo_i])
                sq0[ii] = 0.25 * d0 * d0
                sqe[ii] = 0.25 * de * de
    s0 = float(np.sqrt(float(np.sum(w_el * sq0)) / float(w_el.sum())))
    se = float(np.sqrt(float(np.sum(w_el * sqe)) / float(w_el.sum())))
    if se <= 1e-12 or s0 <= 1e-12:
        return {"beta": 0.0, "eff_b": 0.0, "s0": s0, "se": se, "n_elig": n_el}
    ratio = s0 / se
    tri_z3, tri_u3, tri_pos, tri_w = [], [], [], []
    bin_ell0, bin_sd, bin_t, bin_w = [], [], [], []
    for r in idx.tolist():
        cols = t3_cols[r]
        yr = int(codes[r])
        pos = -1
        for j in range(3):
            if int(cols[j]) == yr:
                pos = j
                break
        if pos < 0:
            continue
        z3 = base_logp[r, cols]
        s3 = scores[r, cols]
        wr = float(w[r])
        fams = [int(fam_of_col[int(c)]) for c in cols]
        if (not pure_xfam_odds) or len(set(fams)) == 3:
            tri_z3.append(z3)
            tri_u3.append(ratio * (s3 - s3.mean()))
            tri_pos.append(pos)
            tri_w.append(wr)
        else:
            if fams[0] == fams[1]:
                dup_i, solo_i = [0, 1], 2
            elif fams[0] == fams[2]:
                dup_i, solo_i = [0, 2], 1
            else:
                dup_i, solo_i = [1, 2], 0
            z_dup = z3[dup_i]
            L_dup = float(logsumexp(z_dup))
            w_dup = np.exp(z_dup - L_dup)
            s_dup = float(np.dot(w_dup, s3[dup_i]))
            bin_ell0.append(L_dup - float(z3[solo_i]))
            bin_sd.append(ratio * (s_dup - float(s3[solo_i])))
            bin_t.append(1.0 if pos in dup_i else 0.0)
            bin_w.append(wr)
    if len(tri_pos) + len(bin_t) < 3:
        return {"beta": 0.0, "eff_b": 0.0, "s0": s0, "se": se, "n_elig": n_el}
    has_tri = len(tri_pos) > 0
    has_bin = len(bin_t) > 0
    if has_tri:
        Z3 = np.asarray(tri_z3, dtype=np.float64)
        U3 = np.asarray(tri_u3, dtype=np.float64)
        P3 = np.asarray(tri_pos, dtype=np.int64)
        W3 = np.asarray(tri_w, dtype=np.float64)
        R3 = np.arange(len(P3))
    if has_bin:
        E0 = np.asarray(bin_ell0, dtype=np.float64)
        SD = np.asarray(bin_sd, dtype=np.float64)
        TB = np.asarray(bin_t, dtype=np.float64)
        WB = np.asarray(bin_w, dtype=np.float64)
    l2_f = float(l2)

    def _obj_grad(x):
        bv = float(x[0])
        loss = l2_f * bv * bv
        grad = 2.0 * l2_f * bv
        if has_tri:
            lp = log_softmax(Z3 + bv * U3, axis=1)
            q = np.exp(lp)
            loss += float(-np.sum(W3 * lp[R3, P3]))
            grad += float(np.sum(W3 * (np.sum(q * U3, axis=1) - U3[R3, P3])))
        if has_bin:
            ell = E0 + bv * SD
            loss += float(np.sum(WB * (np.logaddexp(0.0, ell) - TB * ell)))
            grad += float(np.sum(WB * (expit(ell) - TB) * SD))
        return float(loss), np.array([float(grad)], dtype=np.float64)

    res = minimize(
        _obj_grad, np.array([0.0], dtype=np.float64), jac=True,
        method="L-BFGS-B", bounds=[(0.0, 10.0)], options={"maxiter": 200, "ftol": 1e-13},
    )
    beta = float(np.clip(res.x[0], 0.0, 10.0))
    return {"beta": beta, "eff_b": float(beta * ratio), "s0": s0, "se": se, "n_elig": n_el}


def apply_xfam_atlas18(base_lp, scores, fit, family_cols):
    """Apply a fitted 1-DOF uncentered cross-family ATLAS-18 update (v58)."""
    base_logp = _joint_parse_base(base_lp)
    S = np.asarray(scores, dtype=np.float64)
    if S.shape != base_logp.shape:
        raise ValueError(f"scores shape {S.shape} != base_lp {base_logp.shape}")
    C = base_logp.shape[1]
    fam_of_col = _xfam_fam_of_col(family_cols, C)
    mode = str(fit.get("mode", "top3_purexf"))
    tau = float(fit.get("tau", 2.5))
    s0, se, beta = float(fit["s0"]), float(fit["se"]), float(fit["beta"])
    if mode == "top2":
        elig, c1, c2, _ = _xfam_route_top2(base_logp, S, fam_of_col, tau)
        return _xfam_apply_top2(base_logp, S, elig, c1, c2, s0, se, beta)
    if mode in ("top3_purexf", "top3_3cls"):
        elig, t3, _ = _xfam_route_top3(base_logp, S, fam_of_col, tau)
        return _xfam_apply_top3(base_logp, S, elig, t3, fam_of_col, s0, se, beta,
                                pure_xfam_odds=(mode == "top3_purexf"))
    raise ValueError(f"Unknown xfam mode: {mode!r}")


def crossfit_xfam_atlas18(base_lp, scores, y, prompts, family_cols, *,
                          mode="top3_purexf", tau=2.5, l2=5.0, n_splits=5,
                          class_balanced=True):
    """Strict 5-fold prompt-grouped 1-DOF uncentered cross-family ATLAS-18 fusion.

    Supports ``mode="top3_purexf"`` (v58 primary lock: updates only cross-family
    odds inside eligible top-3 while strictly preserving intra-family odds and
    top-3 mass) and ``mode="top2"`` (budget-conservative pairwise fallback).
    """
    base_logp = _joint_parse_base(base_lp)
    n, C = base_logp.shape
    S = np.asarray(scores, dtype=np.float64)
    if S.shape != (n, C):
        raise ValueError(f"scores shape {S.shape} != base_lp {(n, C)}")
    codes = _encode_y(y, C)
    fam_of_col = _xfam_fam_of_col(family_cols, C)
    w_full = _balanced_weights(codes, C, bool(class_balanced))
    base_nll = _multi_mean_nll(base_logp, codes, w_full)

    def _fit_one(blp, sc, cd, wv):
        if mode == "top2":
            el, c1, c2, _ = _xfam_route_top2(blp, sc, fam_of_col, tau)
            return _xfam_fit_top2_fold(blp, sc, el, c1, c2, cd, wv, l2=l2)
        if mode in ("top3_purexf", "top3_3cls"):
            el, t3, _ = _xfam_route_top3(blp, sc, fam_of_col, tau)
            return _xfam_fit_top3_fold(blp, sc, el, t3, cd, wv, fam_of_col,
                                       pure_xfam_odds=(mode == "top3_purexf"), l2=l2)
        raise ValueError(f"Unknown xfam mode: {mode!r}")

    full = _fit_one(base_logp, S, codes, w_full)
    full_fit = {
        "mode": str(mode), "tau": float(tau), "l2": float(l2),
        "beta": float(full["beta"]), "eff_b": float(full["eff_b"]),
        "s0": float(full["s0"]), "se": float(full["se"]),
        "n_elig": int(full["n_elig"]),
    }
    folds = _group_folds(prompts, n, int(n_splits)) if prompts is not None else []
    if not folds:
        oof_lp = apply_xfam_atlas18(base_logp, S, full_fit, family_cols)
        return {
            "oof_lp": oof_lp, "fit": full_fit,
            "beta": float(full["beta"]), "eff_b": float(full["eff_b"]),
            "fold_betas": [], "fold_eff_b": [],
            "oof_nll": _multi_mean_nll(oof_lp, codes, w_full),
            "base_nll": float(base_nll),
        }
    oof_lp = np.empty_like(base_logp)
    fold_betas, fold_eff_b = [], []
    for train_idx, test_idx in folds:
        tr, te = np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)
        w_tr = _balanced_weights(codes[tr], C, bool(class_balanced))
        core_tr = _fit_one(base_logp[tr], S[tr], codes[tr], w_tr)
        fit_tr = dict(full_fit, beta=core_tr["beta"], eff_b=core_tr["eff_b"],
                      s0=core_tr["s0"], se=core_tr["se"])
        oof_lp[te] = apply_xfam_atlas18(base_logp[te], S[te], fit_tr, family_cols)
        fold_betas.append(float(core_tr["beta"]))
        fold_eff_b.append(float(core_tr["eff_b"]))
    return {
        "oof_lp": oof_lp, "fit": full_fit,
        "beta": float(full["beta"]), "eff_b": float(full["eff_b"]),
        "fold_betas": fold_betas, "fold_eff_b": fold_eff_b,
        "oof_nll": _multi_mean_nll(oof_lp, codes, w_full),
        "base_nll": float(base_nll),
    }
