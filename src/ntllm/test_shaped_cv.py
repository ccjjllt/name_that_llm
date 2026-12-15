"""Outcome reporting and test-shaped Monte-Carlo validation (Blueprint Sec. 7).

``evaluate_predictions`` summarises one prediction set (overall / short /
long balanced accuracy, NLL, per-class recall, family confusion, and
fixed/harmed counts against a reference).  Balanced accuracy always means
the mean recall over the classes *present* in the evaluated slice — a
class missing from a small slice is never scored as recall 0.

``simulate_test_shaped_regimes`` implements Regime B (Sec. 7.3): for each
repeat it draws a Dirichlet class propensity, samples a variable-size
group per prompt without replacement, and re-runs ``probs_fn`` on the
sampled rows only (never on a precomputed full-grid prediction), then
pools all sampled rows of the repeat before computing BA.  Uncertainty
uses prompt-block bootstrap within each repeat.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_softmax

__all__ = [
    "evaluate_predictions",
    "simulate_test_shaped_regimes",
    "paired_prompt_bootstrap_delta",
    "simulate_private_split_shift",
]

_LAYOUTS = {
    "sparse": ((1, 1, 0.45), (2, 3, 0.30), (4, 5, 0.15), (6, 9, 0.07), (10, 18, 0.03)),
    "medium": ((1, 1, 0.20), (2, 3, 0.30), (4, 5, 0.25), (6, 9, 0.15), (10, 18, 0.10)),
    "dense": ((1, 1, 0.05), (2, 3, 0.10), (4, 5, 0.20), (6, 9, 0.30), (10, 18, 0.35)),
}


def _family_of(label):
    s = str(label).lower()
    for fam in ("claude", "gemini", "glm", "gpt", "kimi", "qwen"):
        if s.startswith(fam):
            return fam
    return s.split("-")[0].split("_")[0] or s


def _encode_with_labels(values, labels):
    arr = np.asarray(values).ravel()
    if arr.dtype.kind in "iub":
        codes = arr.astype(np.int64)
        if codes.size and (codes.min() < 0 or codes.max() >= len(labels)):
            raise ValueError("integer codes must lie in [0, len(labels))")
        return codes
    if arr.dtype.kind == "f" and np.isfinite(arr).all() and (arr == np.round(arr)).all():
        codes = arr.astype(np.int64)
        if codes.size and (codes.min() < 0 or codes.max() >= len(labels)):
            raise ValueError("integer codes must lie in [0, len(labels))")
        return codes
    forward = {lab: i for i, lab in enumerate(labels)}
    forward_str = {str(lab): i for i, lab in enumerate(labels)}
    codes = np.empty(arr.size, dtype=np.int64)
    for i, v in enumerate(arr):
        if v in forward:
            codes[i] = forward[v]
        elif str(v) in forward_str:
            codes[i] = forward_str[str(v)]
        else:
            raise ValueError(f"label {v!r} is not in labels")
    return codes


def _to_probs(scores):
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("probs_or_logits must be a 2-D (n, C) array")
    if (a.min() >= -1e-12 and a.max() <= 1.0 + 1e-9
            and np.allclose(a.sum(axis=1), 1.0, atol=1e-5)):
        p = np.clip(a, 0.0, None)
        s = p.sum(axis=1, keepdims=True)
        return p / np.where(s > 0, s, 1.0)
    return np.exp(log_softmax(a, axis=1))


def _word_counts(texts, n):
    if texts is None:
        return np.full(n, 100, dtype=np.int64)
    arr = np.asarray(texts, dtype=object).ravel()
    if arr.size != n:
        raise ValueError("texts length must match y_true")
    if arr.dtype.kind in "iuf" and arr.size:
        return arr.astype(np.int64)
    counts = np.empty(n, dtype=np.int64)
    for i, t in enumerate(arr):
        if isinstance(t, (int, float, np.integer, np.floating)):
            counts[i] = int(t)
        elif isinstance(t, bytes):
            counts[i] = len(t.decode("utf-8", "ignore").split())
        else:
            counts[i] = len(str(t).split())
    return counts


def _balanced_accuracy(codes, pred, mask=None):
    if mask is None:
        mask = np.ones(codes.size, dtype=bool)
    if not mask.any():
        return None
    recalls = []
    for c in np.unique(codes[mask]):
        sel = mask & (codes == c)
        recalls.append(float((pred[sel] == c).mean()))
    return float(np.mean(recalls)) if recalls else None


def evaluate_predictions(y_true, probs_or_logits, texts, labels, ref_preds=None):
    """Summarise one prediction set against ``labels`` (length C).

    ``y_true`` / ``ref_preds`` may be label strings or integer codes into
    ``labels``; ``ref_preds`` may also be a (n, C) prob/logit matrix.
    Word counts come from ``texts`` (strings or numeric counts); short is
    ``< 100`` words, long is ``>= 100``.

    Returns a dict with ``balanced_accuracy``, ``short_balanced_accuracy``,
    ``long_balanced_accuracy``, ``nll``, ``per_class_recall`` (label ->
    recall or None), ``per_class_support``, ``family_confusion``
    (``matrix`` true-family x pred-family counts, ``within_family_errors``,
    ``cross_family_errors``, ``per_true_family_recall``,
    ``balanced_family_accuracy``), and — when ``ref_preds`` is given —
    ``fixed`` / ``harmed`` / ``net`` counts plus ``ref_balanced_accuracy``
    and ``net_balanced_accuracy``.
    """
    labels = list(labels)
    C = len(labels)
    codes = _encode_with_labels(y_true, labels)
    n = codes.size
    probs = _to_probs(probs_or_logits)
    if probs.shape != (n, C):
        raise ValueError(f"probs_or_logits must have shape ({n}, {C})")
    pred = probs.argmax(axis=1)
    counts = _word_counts(texts, n)
    short_mask = counts < 100
    long_mask = counts >= 100

    per_class_recall, per_class_support = {}, {}
    for c, lab in enumerate(labels):
        sel = codes == c
        per_class_support[str(lab)] = int(sel.sum())
        per_class_recall[str(lab)] = float((pred[sel] == c).mean()) if sel.any() else None

    p_true = np.clip(probs[np.arange(n), codes], 1e-300, 1.0)
    true_fam = np.array([_family_of(labels[c]) for c in codes])
    pred_fam = np.array([_family_of(labels[c]) for c in pred])
    errors = pred != codes
    matrix = {}
    for tf in sorted(set(true_fam.tolist())):
        row = {}
        for pf in sorted(set(pred_fam.tolist())):
            row[pf] = int(((true_fam == tf) & (pred_fam == pf)).sum())
        matrix[tf] = row
    fam_recall = {}
    for tf in sorted(set(true_fam.tolist())):
        sel = true_fam == tf
        fam_recall[tf] = float((pred_fam[sel] == tf).mean()) if sel.any() else None
    fam_present = [v for v in fam_recall.values() if v is not None]

    result = {
        "n": int(n),
        "balanced_accuracy": _balanced_accuracy(codes, pred),
        "short_balanced_accuracy": _balanced_accuracy(codes, pred, short_mask),
        "long_balanced_accuracy": _balanced_accuracy(codes, pred, long_mask),
        "n_short": int(short_mask.sum()),
        "n_long": int(long_mask.sum()),
        "nll": float(-np.log(p_true).mean()) if n else None,
        "per_class_recall": per_class_recall,
        "per_class_support": per_class_support,
        "family_confusion": {
            "matrix": matrix,
            "within_family_errors": int((errors & (true_fam == pred_fam)).sum()),
            "cross_family_errors": int((errors & (true_fam != pred_fam)).sum()),
            "per_true_family_recall": fam_recall,
            "balanced_family_accuracy": float(np.mean(fam_present)) if fam_present else None,
        },
    }
    if ref_preds is not None:
        ref_arr = np.asarray(ref_preds, dtype=object)
        if ref_arr.ndim == 2:
            ref_probs = _to_probs(np.asarray(ref_preds, dtype=np.float64))
            if ref_probs.shape != (n, C):
                raise ValueError(f"ref_preds matrix must have shape ({n}, {C})")
            ref_pred = ref_probs.argmax(axis=1)
        else:
            ref_pred = _encode_with_labels(ref_preds, labels)
            if ref_pred.size != n:
                raise ValueError("ref_preds length must match y_true")
        new_correct = pred == codes
        ref_correct = ref_pred == codes
        result["fixed"] = int((~ref_correct & new_correct).sum())
        result["harmed"] = int((ref_correct & ~new_correct).sum())
        result["net"] = int(result["fixed"] - result["harmed"])
        result["ref_balanced_accuracy"] = _balanced_accuracy(codes, ref_pred)
        result["net_balanced_accuracy"] = (
            None if result["balanced_accuracy"] is None
            or result["ref_balanced_accuracy"] is None
            else float(result["balanced_accuracy"] - result["ref_balanced_accuracy"]))
    return result


def _alpha_key(alpha):
    return "inf" if alpha is None else str(alpha)


_PLACKETT_LUCE_ALIASES = {"plackett_luce", "plackett-luce", "gumbel_topk",
                          "gumbel-top-k", "gumbel", "luce"}
_PRODUCT_SUBSET_ALIASES = {"product_subset", "product-subset", "product", "subset"}


def _normalize_sampling_mode(sampling_mode):
    """``"plackett_luce"`` (Gumbel-top-k) or ``"product_subset"`` (Sec. 4)."""
    mode = str(sampling_mode).strip().lower().replace(" ", "_")
    if mode in _PLACKETT_LUCE_ALIASES:
        return "plackett_luce"
    if mode in _PRODUCT_SUBSET_ALIASES:
        return "product_subset"
    raise ValueError(f"unknown sampling_mode {sampling_mode!r}; choose "
                     "'plackett_luce' or 'product_subset'")


def _sample_product_subset_positions(weights, k, rng):
    """Exact sample of a k-subset with P(S) $\\propto\\prod_{c\\in S}w_c$.

    Sequential conditional inclusion using suffix elementary symmetric
    polynomials: author $j$ is included with probability
    $w_j e_{r-1}(w_{>j})/e_r(w_{\\ge j})$ given $r$ still to pick.
    Returns positions into ``weights`` in increasing order.
    """
    w = np.asarray(weights, dtype=np.float64)
    A = w.size
    k = int(k)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= A:
        return np.arange(A, dtype=np.int64)
    with np.errstate(divide="ignore"):
        logw = np.log(np.clip(w, 0.0, None))
    # suff[j, r] = log e_r(w[j:]) for r = 0..k
    suff = np.full((A + 1, k + 1), -np.inf)
    suff[A, 0] = 0.0
    for j in range(A - 1, -1, -1):
        suff[j, 0] = 0.0
        for r in range(1, k + 1):
            suff[j, r] = np.logaddexp(suff[j + 1, r], suff[j + 1, r - 1] + logw[j])
    chosen = []
    remaining = k
    for j in range(A):
        if remaining == 0:
            break
        log_den = suff[j, remaining]
        if not np.isfinite(log_den):
            p_inc = 0.0
        else:
            log_num = logw[j] + suff[j + 1, remaining - 1]
            p_inc = float(np.exp(log_num - log_den)) if np.isfinite(log_num) else 0.0
        if rng.random() < min(max(p_inc, 0.0), 1.0):
            chosen.append(j)
            remaining -= 1
    if len(chosen) < k:  # numerical fallback: fill from the tail
        for j in range(A - 1, -1, -1):
            if j not in chosen:
                chosen.append(j)
            if len(chosen) >= k:
                break
        chosen = sorted(chosen[:k])
    return np.asarray(chosen, dtype=np.int64)


def _sample_authors(avail, k, theta, rng, sampling_mode="plackett_luce"):
    """Sample ``k`` distinct authors from ``avail`` without replacement."""
    avail = np.asarray(avail, dtype=np.int64)
    if sampling_mode == "product_subset":
        pos = _sample_product_subset_positions(theta[avail], int(k), rng)
        return avail[pos]
    # Plackett-Luce successive sampling == Gumbel top-k (legacy behaviour,
    # identical RNG consumption to the original implementation).
    log_theta = np.log(np.clip(theta, 1e-300, None))
    keys = log_theta[avail] + rng.gumbel(size=avail.size)
    if k < avail.size:
        top = np.argpartition(keys, -int(k))[-int(k):]
    else:
        top = np.arange(avail.size)
    return avail[top]


def _prompt_author_index(codes, prompt_code):
    prompt_rows, prompt_authors = {}, {}
    for p in np.unique(prompt_code).tolist():
        rows = np.flatnonzero(prompt_code == p).tolist()
        prompt_rows[int(p)] = rows
        by_author = {}
        for r in rows:
            by_author.setdefault(int(codes[r]), []).append(int(r))
        prompt_authors[int(p)] = by_author
    return prompt_rows, prompt_authors


def _draw_group_rows(by_author, layout, bin_probs, theta, rng, sampling_mode):
    """Draw one prompt group: size from layout, authors, one row each."""
    avail = np.array(sorted(by_author.keys()), dtype=np.int64)
    if avail.size == 0:
        return []
    b = int(rng.choice(len(layout), p=bin_probs))
    lo, hi, _ = layout[b]
    k = int(rng.integers(lo, hi + 1))
    k = max(1, min(k, avail.size))
    chosen_authors = _sample_authors(avail, k, theta, rng, sampling_mode)
    group_rows = []
    for author in chosen_authors:
        rows_for_author = by_author[int(author)]
        pick = rows_for_author[int(rng.integers(len(rows_for_author)))]
        group_rows.append(int(pick))
    return group_rows


def _general_codes(values):
    """Encode labels/codes to (codes, labels) like simulate_* does."""
    arr = np.asarray(values).ravel()
    if arr.dtype.kind in "iub":
        codes = arr.astype(np.int64)
        labels = list(range(int(codes.max()) + 1)) if codes.size else []
        return codes, labels
    if arr.dtype.kind == "f" and arr.size and np.isfinite(arr).all() \
            and (arr == np.round(arr)).all():
        codes = arr.astype(np.int64)
        return codes, list(range(int(codes.max()) + 1))
    class_values, codes = np.unique(arr, return_inverse=True)
    return np.asarray(codes).ravel().astype(np.int64), list(class_values)


def _encode_pred_aligned(pred_values, codes_ref, labels):
    arr = np.asarray(pred_values).ravel()
    if arr.dtype.kind in "iub":
        codes = arr.astype(np.int64)
    elif arr.dtype.kind == "f" and arr.size and np.isfinite(arr).all() \
            and (arr == np.round(arr)).all():
        codes = arr.astype(np.int64)
    else:
        forward = {lab: i for i, lab in enumerate(labels)}
        forward_str = {str(lab): i for i, lab in enumerate(labels)}
        codes = np.empty(arr.size, dtype=np.int64)
        for i, v in enumerate(arr):
            if v in forward:
                codes[i] = forward[v]
            elif str(v) in forward_str:
                codes[i] = forward_str[str(v)]
            else:
                raise ValueError(f"predicted label {v!r} is not in labels")
        return codes
    if codes.size and (codes.min() < 0 or codes.max() >= len(labels)):
        raise ValueError("integer predicted codes must lie in [0, len(labels))")
    return codes


def _call_probs_fn(probs_fn, indices, group_indices=None):
    """Call a Regime-B probs callable on sampled rows only.

    One-argument callables receive ``indices``; two-argument callables
    additionally receive the per-prompt global index groups (for pooled
    unsupervised EM/DP inference).  A full ``(n, C)`` array is sliced.
    A callable returning per-group arrays is stacked in group order.
    """
    if isinstance(probs_fn, np.ndarray):
        return np.asarray(probs_fn, dtype=np.float64)[indices]
    if not callable(probs_fn):
        raise TypeError("probs_fn must be callable or a full (n, C) score array")
    import inspect
    try:
        params = [p for p in inspect.signature(probs_fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        nargs = len(params)
    except (TypeError, ValueError):
        nargs = 1
    if nargs >= 2 and group_indices is not None:
        result = probs_fn(indices, group_indices)
    else:
        result = probs_fn(indices)
    if isinstance(result, (list, tuple)) and result \
            and all(isinstance(r, np.ndarray) and r.ndim == 2 for r in result):
        return np.vstack(result)
    return np.asarray(result, dtype=np.float64)


def simulate_test_shaped_regimes(y_true, prompt_ids, probs_fn,
                                 regimes=("sparse", "medium", "dense"),
                                 alphas=(2.0, 5.0, 20.0, None),
                                 n_repeats=10, seed=42, intruder_frac=0.0,
                                 n_bootstrap=200, sampling_mode="plackett_luce"):
    """Regime-B test-shaped CV (Blueprint Sec. 7.3).

    For every ``(regime, alpha, repeat)``: draw
    ``theta ~ Dirichlet(alpha * 1_C)`` (uniform if ``alpha is None``); for
    each prompt draw a group size from the regime layout (percentages of
    groups: sparse 45/30/15/7/3, medium 20/30/25/15/10, dense
    5/10/20/30/35 over size bins 1, 2-3, 4-5, 6-9, 10-18, capped at the
    prompt's available authors); sample that many distinct authors
    without replacement according to ``sampling_mode``: ``"plackett_luce"``
    (default, successive sampling == Gumbel-top-k, legacy behaviour) or
    ``"product_subset"`` with $P(S)\\propto\\prod_{c\\in S}\\theta_c$ over
    size-$k$ subsets (the injective-DP prior; Codex Sec. 4) — both are
    stress-tested because they differ for non-uniform $\\theta$; with
    probability ``intruder_frac`` replace one member of a group of size
    >= 2 by a row from a different prompt.  ``probs_fn(indices)`` is then
    called fresh on the sampled index array only — it must recompute any
    grouping/centering from those rows — or ``probs_fn`` may be a full
    ``(n, C)`` score matrix that is sliced (no regrouping).

    All sampled rows of a repeat are pooled before BA is computed, so a
    class missing within one prompt never enters as recall 0.  The 95%
    CI per (regime, alpha) pools prompt-block bootstrap BA values
    (``n_bootstrap`` resamples of prompt blocks within each repeat).

    Returns ``{regime: {alpha_key: {"ba_mean", "ba_std", "ba_ci95",
    "mean_n", "repeats": [{"repeat", "balanced_accuracy", "n",
    "n_prompts", "classes_present"}]}}}`` with ``alpha_key`` = ``"inf"``
    for ``alpha=None``.
    """
    y_arr = np.asarray(y_true).ravel()
    n = y_arr.size
    prompts_arr = np.asarray(prompt_ids).ravel()
    if prompts_arr.size != n:
        raise ValueError("prompt_ids length must match y_true")
    if isinstance(probs_fn, np.ndarray):
        full_scores = np.asarray(probs_fn, dtype=np.float64)
    else:
        full_scores = None
    if y_arr.dtype.kind in "iub" or (y_arr.dtype.kind == "f" and np.isfinite(y_arr).all()):
        codes = y_arr.astype(np.int64)
        class_values = list(range(int(codes.max()) + 1)) if n else []
    else:
        class_values, codes = np.unique(y_arr, return_inverse=True)
        codes = np.asarray(codes).ravel().astype(np.int64)
        class_values = list(class_values)
    C = len(class_values)
    if C == 0:
        raise ValueError("y_true must be non-empty")
    _, prompt_code = np.unique(prompts_arr, return_inverse=True)
    prompt_code = np.asarray(prompt_code).ravel().astype(np.int64)
    n_prompts = int(prompt_code.max()) + 1 if n else 0

    prompt_rows, prompt_authors = _prompt_author_index(codes, prompt_code)

    sampling_mode = _normalize_sampling_mode(sampling_mode)
    if int(n_repeats) < 1:
        raise ValueError("n_repeats must be >= 1")
    for regime in regimes:
        if regime not in _LAYOUTS:
            raise ValueError(f"unknown regime {regime!r}; choose from {sorted(_LAYOUTS)}")
    rng = np.random.default_rng(seed)
    results = {}
    for regime in regimes:
        layout = _LAYOUTS[regime]
        bin_probs = np.array([b[2] for b in layout], dtype=np.float64)
        bin_probs = bin_probs / bin_probs.sum()
        results[regime] = {}
        for alpha in alphas:
            repeat_records = []
            boot_pool = []
            for rep in range(int(n_repeats)):
                if alpha is None:
                    theta = np.full(C, 1.0 / C)
                else:
                    theta = rng.dirichlet(np.full(C, float(alpha)))
                selected = []
                selected_groups = []
                selected_set = set()
                for p in range(n_prompts):
                    by_author = prompt_authors[p]
                    if not by_author:
                        continue
                    group_rows = _draw_group_rows(
                        by_author, layout, bin_probs, theta, rng, sampling_mode)
                    if intruder_frac > 0 and len(group_rows) >= 2 and rng.random() < float(intruder_frac):
                        for _try in range(10):
                            other = int(rng.integers(n_prompts))
                            if other == p:
                                continue
                            cand_rows = prompt_rows[other]
                            cand = int(cand_rows[int(rng.integers(len(cand_rows)))])
                            if cand not in selected_set and cand not in group_rows:
                                group_rows[-1] = cand
                                break
                    selected_groups.append(list(group_rows))
                    for r in group_rows:
                        selected.append(r)
                        selected_set.add(r)
                indices = np.array(selected, dtype=np.int64)
                if full_scores is not None:
                    scores = full_scores[indices]
                elif callable(probs_fn):
                    scores = _call_probs_fn(
                        probs_fn, indices,
                        [np.asarray(g, dtype=np.int64) for g in selected_groups])
                else:
                    raise TypeError("probs_fn must be callable or a full (n, C) score array")
                probs = _to_probs(scores)
                pred = probs.argmax(axis=1)
                ysel = codes[indices]
                ba = _balanced_accuracy(ysel, pred)
                block_codes, block_inv = np.unique(prompt_code[indices], return_inverse=True)
                block_inv = np.asarray(block_inv).ravel().astype(np.int64)
                present_classes = np.unique(ysel)
                class_pos = {int(c): j for j, c in enumerate(present_classes)}
                cls_idx = np.array([class_pos[int(c)] for c in ysel], dtype=np.int64)
                P, K = block_inv.max() + 1 if indices.size else 0, present_classes.size
                if P and K:
                    tot = np.zeros((P, K), dtype=np.float64)
                    corr = np.zeros((P, K), dtype=np.float64)
                    np.add.at(tot, (block_inv, cls_idx), 1.0)
                    np.add.at(corr, (block_inv, cls_idx), (pred == ysel).astype(np.float64))
                    for _b in range(int(n_bootstrap)):
                        draw = rng.integers(0, P, size=P)
                        cnt = np.bincount(draw, minlength=P).astype(np.float64)
                        class_tot = cnt @ tot
                        class_corr = cnt @ corr
                        valid = class_tot > 0
                        if valid.any():
                            boot_pool.append(float(np.mean(class_corr[valid] / class_tot[valid])))
                repeat_records.append({
                    "repeat": int(rep),
                    "balanced_accuracy": ba,
                    "n": int(indices.size),
                    "n_prompts": int(P) if indices.size else 0,
                    "classes_present": int(K),
                })
            bas = np.array([r["balanced_accuracy"] for r in repeat_records
                            if r["balanced_accuracy"] is not None], dtype=np.float64)
            ci = ([float(np.percentile(boot_pool, 2.5)), float(np.percentile(boot_pool, 97.5))]
                  if boot_pool else [None, None])
            results[regime][_alpha_key(alpha)] = {
                "ba_mean": float(bas.mean()) if bas.size else None,
                "ba_std": float(bas.std(ddof=1)) if bas.size > 1 else 0.0,
                "ba_ci95": ci,
                "mean_n": float(np.mean([r["n"] for r in repeat_records])) if repeat_records else 0.0,
                "sampling_mode": sampling_mode,
                "repeats": repeat_records,
            }
    return results


def _pred_and_nll_parts(values, codes, labels, name):
    """(pred codes, per-row NLL or None) for a matrix or 1-D predictions."""
    arr = np.asarray(values)
    if arr.ndim == 2:
        probs = _to_probs(np.asarray(values, dtype=np.float64))
        if probs.shape != (codes.size, len(labels)):
            raise ValueError(f"{name} matrix must have shape ({codes.size}, {len(labels)})")
        pred = probs.argmax(axis=1)
        nll = -np.log(np.clip(probs[np.arange(codes.size), codes], 1e-300, None))
        return pred, nll
    if arr.ndim == 1:
        pred = _encode_pred_aligned(arr, codes, labels)
        if pred.size != codes.size:
            raise ValueError(f"{name} length must match y_true")
        return pred, None
    raise ValueError(f"{name} must be a (n, C) matrix or a 1-D prediction array")


def paired_prompt_bootstrap_delta(y_true, candidate=None, reference=None,
                                  prompt_ids=None, *, n_boot=20000, seed=42,
                                  prompts=None, candidate_probs=None,
                                  reference_probs=None, cand_probs=None,
                                  ref_probs=None):
    """Paired prompt-block bootstrap of candidate-vs-reference deltas.

    Candidate and reference (each a ``(n, C)`` prob/logit matrix, or a
    1-D prediction array) are scored on *identical* prompt-block
    resamples: prompt blocks are drawn with replacement, rows pooled,
    and balanced accuracy recomputed per resample (classes absent from
    a resample are excluded, never scored 0).  Deltas are
    candidate-minus-reference for both metrics, so
    ``delta_nll_mean < 0`` is an improvement.

    Returns a dict with ``delta_ba_mean`` (bootstrap mean BA delta),
    ``delta_ba_se``, ``ci95`` (BA delta percentile interval, alias
    ``delta_ba_ci95``), ``delta_nll_mean`` (None for prediction-only
    inputs), ``p_pos`` = fraction of bootstrap BA deltas > 0, plus
    point estimates ``delta_ba_point``/``delta_nll_point``, bootstrap
    means ``candidate_ba_mean``/``reference_ba_mean`` (and NLL means),
    ``n_boot``, ``n_prompts`` and ``n``.
    """
    if candidate is None:
        candidate = candidate_probs if candidate_probs is not None else cand_probs
    if reference is None:
        reference = reference_probs if reference_probs is not None else ref_probs
    if prompt_ids is None:
        prompt_ids = prompts
    if candidate is None or reference is None or prompt_ids is None:
        raise TypeError("paired_prompt_bootstrap_delta requires candidate, "
                        "reference and prompt_ids")
    codes, labels = _general_codes(y_true)
    C = len(labels)
    n = codes.size
    if n == 0:
        raise ValueError("y_true must be non-empty")
    prompts_arr = np.asarray(prompt_ids).ravel()
    if prompts_arr.size != n:
        raise ValueError("prompt_ids length must match y_true")
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")
    cand_pred, cand_nll = _pred_and_nll_parts(candidate, codes, labels, "candidate")
    ref_pred, ref_nll = _pred_and_nll_parts(reference, codes, labels, "reference")
    _, prompt_code = np.unique(prompts_arr, return_inverse=True)
    prompt_code = np.asarray(prompt_code).ravel().astype(np.int64)
    P = int(prompt_code.max()) + 1

    tot = np.zeros((P, C), dtype=np.float64)
    corr_c = np.zeros((P, C), dtype=np.float64)
    corr_r = np.zeros((P, C), dtype=np.float64)
    np.add.at(tot, (prompt_code, codes), 1.0)
    np.add.at(corr_c, (prompt_code, codes), (cand_pred == codes).astype(np.float64))
    np.add.at(corr_r, (prompt_code, codes), (ref_pred == codes).astype(np.float64))
    block_n = tot.sum(axis=1)
    have_nll = cand_nll is not None and ref_nll is not None
    if have_nll:
        nllsum_c = np.zeros(P, dtype=np.float64)
        nllsum_r = np.zeros(P, dtype=np.float64)
        np.add.at(nllsum_c, prompt_code, cand_nll)
        np.add.at(nllsum_r, prompt_code, ref_nll)

    rng = np.random.default_rng(seed)
    dba = np.empty(int(n_boot), dtype=np.float64)
    dnll = np.empty(int(n_boot), dtype=np.float64) if have_nll else None
    ba_c_boot = np.empty(int(n_boot), dtype=np.float64)
    ba_r_boot = np.empty(int(n_boot), dtype=np.float64)
    nll_c_boot = np.empty(int(n_boot), dtype=np.float64) if have_nll else None
    nll_r_boot = np.empty(int(n_boot), dtype=np.float64) if have_nll else None
    for b in range(int(n_boot)):
        draw = rng.integers(0, P, size=P)
        cnt = np.bincount(draw, minlength=P).astype(np.float64)
        class_tot = cnt @ tot
        valid = class_tot > 0
        ba_c = float(np.mean((cnt @ corr_c)[valid] / class_tot[valid])) \
            if valid.any() else np.nan
        ba_r = float(np.mean((cnt @ corr_r)[valid] / class_tot[valid])) \
            if valid.any() else np.nan
        ba_c_boot[b], ba_r_boot[b] = ba_c, ba_r
        dba[b] = ba_c - ba_r
        if have_nll:
            denom = float(cnt @ block_n)
            if denom > 0:
                nll_c_boot[b] = float(cnt @ nllsum_c) / denom
                nll_r_boot[b] = float(cnt @ nllsum_r) / denom
                dnll[b] = nll_c_boot[b] - nll_r_boot[b]
            else:
                nll_c_boot[b] = nll_r_boot[b] = dnll[b] = np.nan
    finite = np.isfinite(dba)
    ci95 = [float(np.percentile(dba[finite], 2.5)),
            float(np.percentile(dba[finite], 97.5))] if finite.any() else [None, None]
    point_ba_c = _balanced_accuracy(codes, cand_pred)
    point_ba_r = _balanced_accuracy(codes, ref_pred)
    result = {
        "delta_ba_mean": float(np.nanmean(dba)) if finite.any() else None,
        "delta_ba_se": float(np.nanstd(dba, ddof=1)) if finite.sum() > 1 else 0.0,
        "ci95": ci95,
        "delta_ba_ci95": ci95,
        "delta_nll_mean": float(np.nanmean(dnll)) if have_nll else None,
        "p_pos": float(np.mean(dba[finite] > 0)) if finite.any() else None,
        "delta_ba_point": (None if point_ba_c is None or point_ba_r is None
                           else float(point_ba_c - point_ba_r)),
        "candidate_ba_mean": float(np.nanmean(ba_c_boot)) if finite.any() else None,
        "reference_ba_mean": float(np.nanmean(ba_r_boot)) if finite.any() else None,
        "delta_nll_point": (float(cand_nll.mean() - ref_nll.mean())
                            if have_nll else None),
        "candidate_nll_mean": float(np.nanmean(nll_c_boot)) if have_nll else None,
        "reference_nll_mean": float(np.nanmean(nll_r_boot)) if have_nll else None,
        "candidate_nll_point": float(cand_nll.mean()) if have_nll else None,
        "reference_nll_point": float(ref_nll.mean()) if have_nll else None,
        "n_boot": int(n_boot),
        "n_prompts": int(P),
        "n": int(n),
    }
    return result


def simulate_private_split_shift(y_true, prompt_ids, probs_fn, *,
                                 public_frac=0.4, alpha_public=5.0,
                                 alpha_private=2.0, regime="medium",
                                 sampling_mode="plackett_luce",
                                 n_repeats=10, seed=42,
                                 reference_probs_fn=None):
    """40% Public / 60% Private prior-shift stress test (Codex Sec. 4 #3).

    Per repeat: prompt blocks are split ``public_frac`` / rest (by
    prompt count); two *different* Dirichlet class propensities are
    drawn, $\\theta^{pub}\\sim\\mathrm{Dirichlet}(\\alpha_{pub})$ and
    $\\theta^{priv}\\sim\\mathrm{Dirichlet}(\\alpha_{priv})$ (``None`` =
    uniform); each prompt's group is sampled (Regime-B layout,
    ``sampling_mode`` = ``"plackett_luce"`` or ``"product_subset"``)
    from its split's $\\theta$.  ``probs_fn`` is then run *pooled on
    100% of the sampled rows* — a two-argument callable receives
    ``(indices, group_indices)`` for unsupervised EM/DP inference over
    all groups jointly, a one-argument callable receives ``indices``,
    a full matrix is sliced — and balanced accuracy is scored
    *strictly on the Private subset* (public/pooled BA are reported
    for context only).  With ``reference_probs_fn`` the paired
    per-repeat Private BA delta (candidate - reference) is summarised
    by its mean and 5th percentile.

    Returns a dict with ``ba_private_mean``/``balanced_accuracy_private_mean``,
    ``ba_private_std``, ``ba_public_mean``, ``ba_pooled_mean``,
    ``mean_n_private``, split/alpha/regime/sampling metadata and
    per-repeat ``repeats`` records (including the drawn thetas).
    """
    if not (0.0 < float(public_frac) < 1.0):
        raise ValueError("public_frac must lie in (0, 1)")
    if regime not in _LAYOUTS:
        raise ValueError(f"unknown regime {regime!r}; choose from {sorted(_LAYOUTS)}")
    if int(n_repeats) < 1:
        raise ValueError("n_repeats must be >= 1")
    sampling_mode = _normalize_sampling_mode(sampling_mode)
    y_arr = np.asarray(y_true).ravel()
    n = y_arr.size
    prompts_arr = np.asarray(prompt_ids).ravel()
    if prompts_arr.size != n:
        raise ValueError("prompt_ids length must match y_true")
    codes, class_values = _general_codes(y_arr)
    C = len(class_values)
    if C == 0:
        raise ValueError("y_true must be non-empty")
    _, prompt_code = np.unique(prompts_arr, return_inverse=True)
    prompt_code = np.asarray(prompt_code).ravel().astype(np.int64)
    n_prompts = int(prompt_code.max()) + 1
    prompt_rows, prompt_authors = _prompt_author_index(codes, prompt_code)
    layout = _LAYOUTS[regime]
    bin_probs = np.array([b[2] for b in layout], dtype=np.float64)
    bin_probs = bin_probs / bin_probs.sum()
    rng = np.random.default_rng(seed)

    def _draw_theta(alpha):
        if alpha is None:
            return np.full(C, 1.0 / C)
        return rng.dirichlet(np.full(C, float(alpha)))

    repeats = []
    for rep in range(int(n_repeats)):
        theta_public = _draw_theta(alpha_public)
        theta_private = _draw_theta(alpha_private)
        perm = rng.permutation(n_prompts)
        n_public_prompts = int(round(float(public_frac) * n_prompts))
        n_public_prompts = min(max(n_public_prompts, 1), n_prompts - 1) \
            if n_prompts >= 2 else 1
        is_public_prompt = np.zeros(n_prompts, dtype=bool)
        is_public_prompt[perm[:n_public_prompts]] = True
        selected, groups, flags = [], [], []
        for p in range(n_prompts):
            theta = theta_public if is_public_prompt[p] else theta_private
            group_rows = _draw_group_rows(
                prompt_authors[p], layout, bin_probs, theta, rng, sampling_mode)
            if not group_rows:
                continue
            grp = np.asarray(group_rows, dtype=np.int64)
            groups.append(grp)
            selected.extend(group_rows)
            flags.extend([bool(is_public_prompt[p])] * len(group_rows))
        indices = np.asarray(selected, dtype=np.int64)
        pub_mask = np.asarray(flags, dtype=bool)
        priv_mask = ~pub_mask
        group_arrays = [np.asarray(g, dtype=np.int64) for g in groups]
        scores = _call_probs_fn(probs_fn, indices, group_arrays)
        probs = _to_probs(scores)
        if probs.shape != (indices.size, C):
            raise ValueError("probs_fn must return an (n_sampled, C) score matrix")
        pred = probs.argmax(axis=1)
        ysel = codes[indices]
        ba_priv = _balanced_accuracy(ysel, pred, priv_mask)
        ba_pub = _balanced_accuracy(ysel, pred, pub_mask)
        ba_pool = _balanced_accuracy(ysel, pred)
        record = {
            "repeat": int(rep),
            "balanced_accuracy_private": ba_priv,
            "ba_private": ba_priv,
            "balanced_accuracy_public": ba_pub,
            "balanced_accuracy_pooled": ba_pool,
            "n": int(indices.size),
            "n_public": int(pub_mask.sum()),
            "n_private": int(priv_mask.sum()),
            "n_prompts_public": int(is_public_prompt.sum()),
            "n_prompts_private": int((~is_public_prompt).sum()),
            "classes_present_private": int(np.unique(ysel[priv_mask]).size),
            "classes_present_public": int(np.unique(ysel[pub_mask]).size),
            "theta_public": theta_public.tolist(),
            "theta_private": theta_private.tolist(),
        }
        if reference_probs_fn is not None:
            ref_scores = _call_probs_fn(reference_probs_fn, indices, group_arrays)
            ref_pred = _to_probs(ref_scores).argmax(axis=1)
            ref_ba_priv = _balanced_accuracy(ysel, ref_pred, priv_mask)
            record["reference_balanced_accuracy_private"] = ref_ba_priv
            record["delta_balanced_accuracy_private"] = (
                None if ba_priv is None or ref_ba_priv is None
                else float(ba_priv - ref_ba_priv))
        repeats.append(record)

    def _mean(key):
        vals = [r[key] for r in repeats if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def _std(key):
        vals = [r[key] for r in repeats if r.get(key) is not None]
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    out = {
        "public_frac": float(public_frac),
        "private_frac": float(1.0 - public_frac),
        "alpha_public": alpha_public,
        "alpha_private": alpha_private,
        "regime": regime,
        "sampling_mode": sampling_mode,
        "ba_private_mean": _mean("balanced_accuracy_private"),
        "balanced_accuracy_private_mean": _mean("balanced_accuracy_private"),
        "ba_private_std": _std("balanced_accuracy_private"),
        "ba_public_mean": _mean("balanced_accuracy_public"),
        "ba_pooled_mean": _mean("balanced_accuracy_pooled"),
        "mean_n_private": float(np.mean([r["n_private"] for r in repeats])),
        "mean_n_public": float(np.mean([r["n_public"] for r in repeats])),
        "repeats": repeats,
    }
    if reference_probs_fn is not None:
        deltas = np.array([r["delta_balanced_accuracy_private"] for r in repeats
                           if r.get("delta_balanced_accuracy_private") is not None],
                          dtype=np.float64)
        out["delta_ba_private_mean"] = float(deltas.mean()) if deltas.size else None
        out["delta_ba_private_p5"] = float(np.percentile(deltas, 5)) if deltas.size else None
        out["delta_ba_private_std"] = float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0
    return out
