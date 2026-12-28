"""Exact injective (author-distinct) inference for one pure prompt block.

Blueprint Section 2.8, Algorithm A (author-subset DP) and Algorithm B
(passage-subset DP), plus the elementary symmetric normalisation of
Section 2.4 and the Empirical-Bayes EM for a non-uniform author prior.

Notation: a pure block has ``m`` rows and ``C`` candidate authors,
``u[i, c]`` is the unary log-score for row ``i`` being author ``c``,
``theta`` is the (unnormalised is fine) author propensity, and

    p(y | m, theta) = 1[y injective] * prod theta[y_i] / (m! e_m(theta))

with ``e_m(theta)`` the elementary symmetric polynomial.  An optional
``terminal_fn(S_mask) -> G(S)`` multiplies each author set ``S`` by
``exp(G(S))`` (e.g. the Gaussian shared-prompt term of Section 2.7).

All arithmetic is FP64.  The forward DPs are row-/layer-scaled linear
recurrences (the scale factors are tracked in log space), which keeps
the dominant paths at O(1) and is exact up to ordinary round-off.
Marginals are exact reverse-mode derivatives
``q[i, c] = d log L_B / d u[i, c]``.
"""
from __future__ import annotations

import math
import os
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit, gammaln, log_softmax, logsumexp

__all__ = [
    "ElementarySymmetric",
    "PassageSubsetResult",
    "elementary_symmetric",
    "row_prior_from_theta",
    "author_subset_dp",
    "passage_subset_dp",
    "ba_decode_from_dp",
    "fit_em_nonuniform_prior",
    "em_injective_ba_decode",
    "soft_exact_marginals",
    "soft_prior_normalizer_and_row_prior",
    "soft_em_injective_ba_decode",
    "soft_dp_pairwise_marginals",
    "soft_dp_anchor_pairwise",
    "apply_conditional_swap_verifier",
]

ElementarySymmetric = namedtuple("ElementarySymmetric", ["e", "leave_one_out"])
PassageSubsetResult = namedtuple("PassageSubsetResult", ["log_L", "log_Z", "marginals"])

_AuthorForward = namedtuple(
    "_AuthorForward",
    ["layers", "taus", "w", "rowmax_sum", "cumlog", "masks_m", "logF", "terminal_G"],
)

_TRANSITION_CACHE = {}
_ROW_TRANSITION_CACHE = {}


# ----------------------------------------------------------------------
# Elementary symmetric polynomials (log space)
# ----------------------------------------------------------------------
def _log_elementary_from_log(logt):
    """log e_m for m=0..C from log-values, by the subset DP."""
    logt = np.asarray(logt, dtype=np.float64)
    C = logt.size
    loge = np.full(C + 1, -np.inf)
    loge[0] = 0.0
    for v in logt:
        for d in range(C, 0, -1):
            loge[d] = np.logaddexp(loge[d], loge[d - 1] + v)
    return loge


def _log_leave_one_out_from_log(logt):
    """loo[m, c] = log e_{m-1}(theta_{-c}) for m>=1 (row 0 unused, -inf)."""
    logt = np.asarray(logt, dtype=np.float64)
    C = logt.size
    loo = np.full((C + 1, C), -np.inf)
    idx = np.arange(C)
    for c in range(C):
        loo[1:, c] = _log_elementary_from_log(logt[idx != c])[:C]
    return loo


def elementary_symmetric(theta):
    """Elementary symmetric polynomials of ``theta`` and leave-one-out values.

    Returns ``(e, loo)`` where ``e[m] = e_m(theta)`` for ``m = 0..C`` and
    ``loo[m, c] = e_{m-1}(theta_{-c})`` for ``m >= 1`` (``loo[0, :] = 0``).
    Computed in log space; the returned arrays are the linear values
    (``exp`` of the log-space DP), so extreme inputs should be read
    through the internal log helpers.
    """
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 1 or theta.size == 0:
        raise ValueError("theta must be a non-empty 1-D array")
    if not np.isfinite(theta).all() or (theta < 0).any():
        raise ValueError("theta entries must be finite and non-negative")
    with np.errstate(divide="ignore"):
        logt = np.log(theta)
    loge = _log_elementary_from_log(logt)
    loo_log = _log_leave_one_out_from_log(logt)
    with np.errstate(over="ignore", under="ignore"):
        e = np.exp(loge)
        loo = np.exp(loo_log)
    loo[0, :] = 0.0
    return ElementarySymmetric(e=e, leave_one_out=loo)


def row_prior_from_theta(theta, group_sizes):
    """Exact implied row-level prior $\\pi$ from author propensity $\\theta$.

    With $a_{mc}=\\theta_c e_{m-1}(\\theta_{-c})/e_m(\\theta)$ the
    probability author $c$ appears in a size-$m$ injective block, and
    $B_m$ blocks of size $m$ (Codex Sec. 3.2),

        $\\pi_c = \\sum_m B_m a_{mc} / \\sum_m m B_m$,

    using exact elementary symmetric polynomials in log space (scale of
    ``theta`` is irrelevant).  ``group_sizes`` may be a per-group size
    array/list, a scalar size, or a dict ``{m: B_m}``.  Zero-size groups
    contribute no rows; if there are no rows at all the uniform prior is
    returned.
    """
    t = np.asarray(theta, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("theta must be a non-empty 1-D array")
    if not np.isfinite(t).all() or (t < 0).any() or t.sum() <= 0:
        raise ValueError("theta must be finite, non-negative, with positive sum")
    C = t.size
    t = t / t.sum()
    if isinstance(group_sizes, dict):
        counts = {}
        for m_raw, b_raw in group_sizes.items():
            m_f, b_f = float(m_raw), float(b_raw)
            if not (np.isfinite(m_f) and np.isfinite(b_f)) or m_f < 0 or b_f < 0 \
                    or m_f != int(m_f) or b_f != int(b_f):
                raise ValueError("group_sizes dict keys/values must be non-negative integers")
            if int(b_f):
                counts[int(m_f)] = counts.get(int(m_f), 0) + int(b_f)
        items = sorted(counts.items())
    elif isinstance(group_sizes, (int, np.integer)):
        items = [(int(group_sizes), 1)]
    else:
        arr = np.asarray(group_sizes, dtype=np.float64).ravel()
        if not np.isfinite(arr).all() or (arr < 0).any() or (arr != np.round(arr)).any():
            raise ValueError("group_sizes must be non-negative integers")
        bc = np.bincount(arr.astype(np.int64))
        items = [(int(m), int(bc[m])) for m in range(bc.size) if bc[m] > 0]
    total_rows = sum(m * b for m, b in items)
    if total_rows <= 0:
        return np.full(C, 1.0 / C)
    for m, _ in items:
        if m > C:
            raise ValueError(f"group size {m} exceeds the number of authors {C}")
    with np.errstate(divide="ignore"):
        logt = np.log(t)
    loge = _log_elementary_from_log(logt)
    loo = _log_leave_one_out_from_log(logt)
    pi_num = np.zeros(C, dtype=np.float64)
    for m, b in items:
        if m == 0 or not np.isfinite(loge[m]):
            continue
        with np.errstate(under="ignore", invalid="ignore"):
            a_mc = np.exp(logt + loo[m] - loge[m])
        a_mc = np.where(np.isfinite(a_mc), a_mc, 0.0)
        pi_num += float(b) * a_mc
    pi = pi_num / float(total_rows)
    s = float(pi.sum())
    return pi / s if s > 0 else np.full(C, 1.0 / C)


def _normalised_log_theta(theta, C):
    if theta is None:
        return np.full(C, 1.0 / C), np.full(C, -math.log(C))
    t = np.asarray(theta, dtype=np.float64)
    if t.shape != (C,) or not np.isfinite(t).all() or (t < 0).any() or t.sum() <= 0:
        raise ValueError(f"theta must be a finite non-negative vector of length {C} with positive sum")
    t = t / t.sum()
    with np.errstate(divide="ignore"):
        return t, np.log(t)


def _independent_marginals(u, theta_norm, logt):
    return np.exp(log_softmax(u + logt[None, :], axis=1))


def _mask_log_sum(logt, masks):
    """Sum of logt over the bits set in each mask (array), exact -inf handling."""
    out = np.zeros(masks.shape[0], dtype=np.float64)
    bad = np.zeros(masks.shape[0], dtype=bool)
    for c, lv in enumerate(logt):
        bit = ((masks >> c) & 1).astype(bool)
        if np.isfinite(lv):
            out[bit] += lv
        else:
            bad |= bit
    out[bad] = -np.inf
    return out


def _terminal_log_weights(terminal_fn, masks):
    """G(S) for each mask; tries a vectorised call, falls back to per-mask calls."""
    if terminal_fn is None:
        return np.zeros(masks.shape[0], dtype=np.float64)
    try:
        out = np.asarray(terminal_fn(masks), dtype=np.float64)
        if out.shape == masks.shape:
            return out
    except Exception:
        pass
    return np.array([float(terminal_fn(int(s))) for s in masks], dtype=np.float64)


# ----------------------------------------------------------------------
# Author-subset DP (Algorithm A)
# ----------------------------------------------------------------------
def _transitions(C):
    """Cached (popcount, masks_by_popcount, transitions[(j, c)] = (src, dst))."""
    hit = _TRANSITION_CACHE.get(C)
    if hit is not None:
        return hit
    masks = np.arange(1 << C, dtype=np.int32)
    pop = np.zeros(1 << C, dtype=np.int32)
    for bit in range(C):
        pop += ((masks >> bit) & 1).astype(np.int32)
    masks_by_pop = [masks[pop == j] for j in range(C + 1)]
    trans = {}
    for c in range(C):
        bit = np.int32(1 << c)
        for j in range(C + 1):
            src = masks_by_pop[j][(masks_by_pop[j] & bit) == 0]
            trans[(j, c)] = (src, src | bit)
    hit = (pop, masks_by_pop, trans)
    _TRANSITION_CACHE[C] = hit
    return hit


def _validate_unary(unary):
    u = np.asarray(unary, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError("unary must be a 2-D array of shape (m, C)")
    if np.isnan(u).any() or np.isposinf(u).any():
        raise ValueError("unary entries must not be NaN or +inf (-inf is allowed)")
    return u


def _author_forward(u, terminal_fn=None):
    """Scaled forward DP; returns layers F_k and terminal log-weights info."""
    m, C = u.shape
    _, masks_by_pop, trans = _transitions(C)
    rowmax = u.max(axis=1) if m else np.empty(0)
    if m and not np.isfinite(rowmax).all():
        raise ValueError("each unary row must have at least one finite entry")
    with np.errstate(under="ignore"):
        w = np.exp(u - rowmax[:, None]) if m else np.empty((0, C))
    Fprev = np.zeros(1 << C, dtype=np.float64)
    Fprev[0] = 1.0
    layers = [Fprev]
    taus = []
    cumlog = 0.0
    for k in range(m):
        Fnew = np.zeros_like(Fprev)
        wk = w[k]
        for c in range(C):
            if wk[c] == 0.0:
                continue
            src, dst = trans[(k, c)]
            Fnew[dst] += Fprev[src] * wk[c]
        tau = float(Fnew.max()) if Fnew.size else 0.0
        if not np.isfinite(tau) or tau <= 0.0:
            raise FloatingPointError("author DP forward pass underflowed to zero")
        Fnew /= tau
        cumlog += math.log(tau)
        taus.append(tau)
        layers.append(Fnew)
        Fprev = Fnew
    masks_m = masks_by_pop[m]
    vals = Fprev[masks_m]
    logF = np.full(masks_m.shape[0], -np.inf)
    pos = vals > 0
    logF[pos] = np.log(vals[pos])
    G = _terminal_log_weights(terminal_fn, masks_m)
    return _AuthorForward(layers, taus, w, float(rowmax.sum()), cumlog, masks_m, logF, G)


def author_subset_dp(unary, theta=None, terminal_fn=None):
    """Exact evidence and marginals for a pure injective block.

    ``log L_B = log sum_{|S|=m} F_m(S) exp(G_B(S)) prod_{c in S} theta_c
    - log(m! e_m(theta))`` where ``F_m`` is the author-subset DP over
    ``exp(u)``.  Returns ``(log_evidence, marginals)`` with
    ``marginals[i, c] = d log L_B / d u[i, c]`` (rows sum to 1), computed
    by exact reverse-mode differentiation of the DP.
    """
    u = _validate_unary(unary)
    m, C = u.shape
    theta_norm, logt = _normalised_log_theta(theta, C)
    if m > C:
        raise ValueError(f"injective block of {m} rows cannot fit into {C} authors")
    if m == 0:
        g = _terminal_log_weights(terminal_fn, np.array([0], dtype=np.int64))[0]
        return float(g), np.empty((0, C))
    loge = _log_elementary_from_log(logt)
    if not np.isfinite(loge[m]):
        return -np.inf, _independent_marginals(u, theta_norm, logt)

    fwd = _author_forward(u, terminal_fn)
    logT = _mask_log_sum(logt, fwd.masks_m) + fwd.terminal_G
    combo = fwd.logF + logT
    if not np.isfinite(combo).any():
        return -np.inf, _independent_marginals(u, theta_norm, logt)
    log_den_tilde = float(logsumexp(combo))
    log_ev = fwd.rowmax_sum + fwd.cumlog + log_den_tilde - float(gammaln(m + 1)) - float(loge[m])

    _, _, trans = _transitions(C)
    lam = np.zeros(1 << C, dtype=np.float64)
    log_lam_m = logT - log_den_tilde
    finite = np.isfinite(log_lam_m)
    if finite.any():
        lam[fwd.masks_m[finite]] = np.exp(log_lam_m[finite] - log_lam_m[finite].max())
    marginals = np.zeros((m, C), dtype=np.float64)
    for k in range(m, 0, -1):
        tau = fwd.taus[k - 1]
        Fprev = fwd.layers[k - 1]
        wk = fwd.w[k - 1]
        row = np.zeros(C, dtype=np.float64)
        for c in range(C):
            if wk[c] == 0.0:
                continue
            src, dst = trans[(k - 1, c)]
            row[c] = wk[c] * float(np.dot(Fprev[src], lam[dst])) / tau
        total = row.sum()
        if np.isfinite(total) and total > 0:
            marginals[k - 1] = row / total
        else:
            denom = float(theta_norm @ wk)
            marginals[k - 1] = (theta_norm * wk) / denom if denom > 0 else wk / wk.sum()
        if k == 1:
            break
        lam_new = np.zeros_like(lam)
        for c in range(C):
            if wk[c] == 0.0:
                continue
            src, dst = trans[(k - 1, c)]
            lam_new[src] += lam[dst] * wk[c]
        lam_new /= tau
        mx = float(lam_new.max()) if lam_new.size else 0.0
        if mx > 0:
            lam_new /= mx
        lam = lam_new
    return float(log_ev), marginals


# ----------------------------------------------------------------------
# Passage-subset DP (Algorithm B)
# ----------------------------------------------------------------------
def _subset_transitions_by_row(n):
    masks = np.arange(1 << n, dtype=np.int64)
    by_row = []
    for i in range(n):
        src = masks[((masks >> i) & 1) == 0]
        by_row.append((src, src | (1 << i)))
    return masks, by_row


def passage_subset_dp(unary, theta=None, partition_log_weights=None):
    """Exact passage-subset DP for a small candidate group.

    One author sweep ``D_c(T) = D_{c-1}(T) + sum_{i in T} D_{c-1}(T\\{i})
    theta_c exp(u_ic)`` yields the pure-block evidence of *every* subset
    ``L(T) = D_C(T) / (|T|! e_{|T|}(theta))``.

    ``partition_log_weights`` optionally gives ``log omega_A`` for the
    canonical bipartitions ``A subseteq G`` with row 0 not in ``A``
    (array indexed by mask, or dict ``{mask: log_weight}``); the weighted
    evidence is ``Z_G = sum_A omega_A L(A) L(G\\A)``.  Default is the
    pure group only (``A = empty``).

    Returns ``PassageSubsetResult(log_L, log_Z, marginals)``: ``log_L``
    has shape ``(2^n,)`` indexed by subset mask, ``log_Z`` is the
    (weighted) evidence, and ``marginals`` is ``(n, C)`` given by exact
    reverse-mode differentiation of ``log Z_G`` w.r.t. ``u``.
    """
    u = _validate_unary(unary)
    n, C = u.shape
    theta_norm, logt = _normalised_log_theta(theta, C)
    if n == 0:
        return PassageSubsetResult(np.array([0.0]), 0.0, np.empty((0, C)))
    if n > 18:
        raise ValueError("passage-subset DP is for small groups (n <= 18, fast for n <= 10)")
    masks, by_row = _subset_transitions_by_row(n)
    size = 1 << n
    pop = np.zeros(size, dtype=np.int64)
    rowmax_sum_mask = np.zeros(size, dtype=np.float64)
    rowmax = u.max(axis=1)
    if not np.isfinite(rowmax).all():
        raise ValueError("each unary row must have at least one finite entry")
    for i in range(n):
        bit = ((masks >> i) & 1).astype(bool)
        pop += bit
        rowmax_sum_mask[bit] += rowmax[i]
    with np.errstate(under="ignore"):
        a = theta_norm[None, :] * np.exp(u - rowmax[:, None])

    Dprev = np.zeros(size, dtype=np.float64)
    Dprev[0] = 1.0
    layers = [Dprev]
    taus = []
    cumlog = 0.0
    for c in range(C):
        Dnew = Dprev.copy()
        acol = a[:, c]
        for i in range(n):
            if acol[i] == 0.0:
                continue
            src, dst = by_row[i]
            Dnew[dst] += Dprev[src] * acol[i]
        tau = float(Dnew.max())
        if not np.isfinite(tau) or tau <= 0.0:
            raise FloatingPointError("passage DP forward pass underflowed to zero")
        Dnew /= tau
        cumlog += math.log(tau)
        taus.append(tau)
        layers.append(Dnew)
        Dprev = Dnew

    loge = _log_elementary_from_log(logt)
    Dtilde = layers[-1]
    logD = np.full(size, -np.inf)
    pos = Dtilde > 0
    logD[pos] = np.log(Dtilde[pos])
    with np.errstate(invalid="ignore"):
        log_L = logD + cumlog + rowmax_sum_mask - gammaln(pop + 1) - loge[pop]
    log_L[~np.isfinite(loge[pop])] = -np.inf

    full = size - 1
    canon = masks[((masks >> 0) & 1) == 0]
    if partition_log_weights is None:
        log_omega = np.full(size, -np.inf)
        log_omega[0] = 0.0
    elif isinstance(partition_log_weights, dict):
        log_omega = np.full(size, -np.inf)
        for mk, val in partition_log_weights.items():
            log_omega[int(mk)] = float(val)
    else:
        log_omega = np.asarray(partition_log_weights, dtype=np.float64)
        if log_omega.shape != (size,):
            raise ValueError(f"partition_log_weights must have shape ({size},)")
    log_terms = log_omega[canon] + log_L[canon] + log_L[full ^ canon]
    if not np.isfinite(log_terms).any():
        return PassageSubsetResult(log_L, -np.inf, _independent_marginals(u, theta_norm, logt))
    log_Z = float(logsumexp(log_terms))
    post = np.where(np.isfinite(log_terms), np.exp(log_terms - log_Z), 0.0)

    w_block = np.zeros(size, dtype=np.float64)
    w_block[canon] += post
    w_block[full ^ canon] += post
    lam = np.zeros(size, dtype=np.float64)
    sel = (w_block > 0) & (Dtilde > 0)
    lam[sel] = w_block[sel] / Dtilde[sel]
    mx = float(lam.max()) if lam.size else 0.0
    if mx > 0:
        lam /= mx

    marginals = np.zeros((n, C), dtype=np.float64)
    for c in range(C - 1, -1, -1):
        tau = taus[c]
        Dprev = layers[c]
        acol = a[:, c]
        for i in range(n):
            if acol[i] == 0.0:
                continue
            src, dst = by_row[i]
            marginals[i, c] = acol[i] * float(np.dot(Dprev[src], lam[dst])) / tau
        lam_new = lam.copy()
        for i in range(n):
            if acol[i] == 0.0:
                continue
            src, dst = by_row[i]
            lam_new[src] += acol[i] * lam[dst]
        lam = lam_new / tau
    for i in range(n):
        total = marginals[i].sum()
        if np.isfinite(total) and total > 0:
            marginals[i] /= total
        else:
            marginals[i] = _independent_marginals(u[i:i + 1], theta_norm, logt)[0]
    return PassageSubsetResult(log_L, log_Z, marginals)


# ----------------------------------------------------------------------
# Empirical-Bayes EM for non-uniform theta = softmax(b)
# ----------------------------------------------------------------------
def fit_em_nonuniform_prior(groups_unary, kappa=400.0, max_iter=15, theta0=None,
                              pi0=None, terminal_fn=None, return_marginals=False,
                              tol=1e-9, return_pi=False, return_dict=False):
    """EM for the author propensity ``theta = softmax(b)`` over pure blocks.

    E-step: with the exact gradient ingredients
    ``nbar_c = sum_i q_ic`` (computed from the cached terminal author-set
    weights via inclusion probabilities, no backward pass needed) and
    ``Bbar_m`` = number of blocks of size ``m``.  M-step maximises

        Q(b) = sum_c nbar_c b_c - sum_m Bbar_m log e_m(exp(b))
               + kappa sum_c pi0_c log theta_c

    whose gradient is ``nbar_c - sum_m Bbar_m a_mc + kappa (pi0_c - theta_c)``
    with ``a_mc = theta_c e_{m-1}(theta_{-c}) / e_m(theta)`` (L-BFGS).
    ``pi0`` defaults to uniform; ``kappa = inf`` returns ``pi0`` unchanged.

    Only the forward terminal weights ``F_m(S) exp(G(S))`` are cached per
    group; theta enters them only through ``prod_{c in S} theta_c``.  The
    expensive backward pass is deferred: it runs once per group at the
    end iff ``return_marginals=True``, in which case the return value is
    ``(theta, [marginals per group])``; by default only ``theta`` (shape
    ``(C,)``, sums to 1) is returned.

    The implied row-level prior ``pi`` (Codex Sec. 3.2; note ``pi`` here
    is *not* the shrinkage target ``pi0``) is obtained via
    :func:`row_prior_from_theta` from the fitted ``theta`` and the group
    sizes: ``return_pi=True`` returns ``(theta, pi)`` (or
    ``(theta, pi, marginals)`` with ``return_marginals=True``);
    ``return_dict=True`` returns a dict with keys ``theta``, ``pi``,
    ``row_prior`` (alias), ``pi0``, ``kappa``, ``group_sizes`` and, when
    requested, ``marginals``/``q_dp``.  Defaults preserve the legacy
    return shapes exactly.  ``kappa=inf`` forces the uniform propensity
    ``theta = pi0`` (uniform by default).
    """
    if isinstance(groups_unary, np.ndarray) and groups_unary.ndim == 2:
        groups = [groups_unary]
    else:
        groups = [_validate_unary(g) for g in groups_unary]
    if not groups:
        raise ValueError("groups_unary must contain at least one group")
    C = groups[0].shape[1]
    if any(g.shape[1] != C for g in groups):
        raise ValueError("all groups must share the same number of authors C")
    if any(g.shape[0] > C for g in groups):
        raise ValueError("a pure injective block cannot have more rows than authors")

    if pi0 is None:
        pi0_arr = np.full(C, 1.0 / C)
    else:
        pi0_arr = np.asarray(pi0, dtype=np.float64)
        if pi0_arr.shape != (C,) or not np.isfinite(pi0_arr).all() or (pi0_arr < 0).any() or pi0_arr.sum() <= 0:
            raise ValueError("pi0 must be a finite non-negative vector of length C")
        pi0_arr = pi0_arr / pi0_arr.sum()
    sizes = np.array([g.shape[0] for g in groups], dtype=np.int64)

    def _pack(theta_arr):
        pi_row = row_prior_from_theta(theta_arr, sizes)
        marginals = None
        if return_marginals:
            marginals = [author_subset_dp(g, theta_arr, terminal_fn)[1] for g in groups]
        if return_dict:
            out = {
                "theta": theta_arr,
                "pi": pi_row,
                "row_prior": pi_row,
                "pi0": pi0_arr,
                "kappa": float(kappa),
                "group_sizes": sizes,
            }
            if return_marginals:
                out["marginals"] = marginals
                out["q_dp"] = marginals
            return out
        if return_pi and return_marginals:
            return theta_arr, pi_row, marginals
        if return_pi:
            return theta_arr, pi_row
        if return_marginals:
            return theta_arr, marginals
        return theta_arr

    if math.isinf(float(kappa)):
        return _pack(pi0_arr.copy())

    _, masks_by_pop, _ = _transitions(C)
    counts = np.bincount(sizes, minlength=C + 1).astype(np.float64)
    active_sizes = np.nonzero(counts > 0)[0]
    active_sizes = active_sizes[active_sizes > 0]

    bin_cache = {}
    G_cache = {}
    cache = []  # (logF_raw(S) + G(S), binary design over masks_m)
    for g in groups:
        m = g.shape[0]
        if m not in bin_cache:
            masks_m = masks_by_pop[m]
            bin_cache[m] = ((masks_m[:, None] >> np.arange(C)[None, :]) & 1).astype(np.float64)
            G_cache[m] = _terminal_log_weights(terminal_fn, masks_m)
        fwd = _author_forward(g, None)
        logF_raw = fwd.rowmax_sum + fwd.cumlog + fwd.logF + G_cache[m]
        cache.append((logF_raw, bin_cache[m]))

    if theta0 is None:
        b = np.zeros(C)
    else:
        t0 = np.asarray(theta0, dtype=np.float64)
        if t0.shape != (C,) or not np.isfinite(t0).all() or (t0 < 0).any() or t0.sum() <= 0:
            raise ValueError("theta0 must be a finite non-negative vector of length C")
        b = np.log(np.maximum(t0 / t0.sum(), 1e-12))
        b -= b.mean()

    def neg_Q_factory(nbar):
        def neg_Q(bv):
            loge = _log_elementary_from_log(bv)
            loo = _log_leave_one_out_from_log(bv)
            theta_b = np.exp(bv - logsumexp(bv))
            grad = nbar + float(kappa) * (pi0_arr - theta_b)
            Q = float(nbar @ bv) + float(kappa) * float(pi0_arr @ (bv - logsumexp(bv)))
            for m in active_sizes:
                if np.isfinite(loge[m]):
                    a_mc = np.exp(np.minimum(bv + loo[m] - loge[m], 0.0))
                else:
                    a_mc = np.zeros(C)
                Q -= counts[m] * float(loge[m])
                grad -= counts[m] * a_mc
            return -Q, -grad
        return neg_Q

    from scipy.optimize import minimize

    for _ in range(int(max_iter)):
        theta_b = np.exp(b - logsumexp(b))
        with np.errstate(divide="ignore"):
            logtheta = np.log(theta_b)
        nbar = np.zeros(C, dtype=np.float64)
        for logF_raw, Bmat in cache:
            logw = logF_raw + Bmat @ logtheta
            if not np.isfinite(logw).any():
                continue
            p_S = np.exp(logw - logsumexp(logw))
            nbar += Bmat.T @ p_S
        res = minimize(neg_Q_factory(nbar), b, jac=True, method="L-BFGS-B",
                       bounds=[(-30.0, 30.0)] * C, options={"maxiter": 100})
        b_new = np.asarray(res.x, dtype=np.float64)
        b_new -= b_new.mean()
        delta = float(np.max(np.abs(b_new - b))) if C else 0.0
        b = b_new
        if delta < tol:
            break
    theta = np.exp(b - logsumexp(b))
    theta = theta / theta.sum()
    return _pack(theta)


# ----------------------------------------------------------------------
# Balanced-accuracy decode of DP marginals: argmax_c q_ic / pi_c (Sec. 3.2)
# ----------------------------------------------------------------------
def ba_decode_from_dp(q_groups, pi):
    """BA-optimal decode of DP marginals via ``q / pi`` (Codex Sec. 3.2).

    Scores are ``q_ic / pi_c``; per-row normalised scores are returned as
    probabilities and their argmax is the BA-optimal decision (rows may
    repeat an author across a group).  Entries with ``pi_c = 0`` get
    score 0; a row whose scores all vanish falls back to ``q`` itself.
    Accepts one ``(m, C)`` marginal matrix (returns arrays) or a list of
    them (returns lists).  Returns ``(ba_probs, ba_pred)``.
    """
    pi_arr = np.asarray(pi, dtype=np.float64)
    single = isinstance(q_groups, np.ndarray) and q_groups.ndim == 2
    groups = [q_groups] if single else list(q_groups)
    if pi_arr.ndim != 1 or pi_arr.size == 0 or not np.isfinite(pi_arr).all() \
            or (pi_arr < 0).any() or pi_arr.sum() <= 0:
        raise ValueError("pi must be a finite non-negative vector with positive sum")
    pi_arr = pi_arr / pi_arr.sum()
    probs_list, pred_list = [], []
    for q in groups:
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim != 2 or q_arr.shape[1] != pi_arr.size:
            raise ValueError("each q group must have shape (m, len(pi))")
        scores = np.zeros_like(q_arr)
        np.divide(q_arr, pi_arr[None, :], out=scores, where=pi_arr[None, :] > 0)
        row_sum = scores.sum(axis=1, keepdims=True)
        probs = np.where(row_sum > 0, scores / np.where(row_sum > 0, row_sum, 1.0),
                         q_arr)
        q_sum = probs.sum(axis=1, keepdims=True)
        probs = np.where(q_sum > 0, probs / np.where(q_sum > 0, q_sum, 1.0),
                         1.0 / pi_arr.size)
        probs_list.append(probs)
        pred_list.append(probs.argmax(axis=1))
    if single:
        return probs_list[0], pred_list[0]
    return probs_list, pred_list


def em_injective_ba_decode(groups_unary, kappa=400.0, max_iter=15, theta0=None,
                           pi0=None, terminal_fn=None, tol=1e-9):
    """EM propensity + exact DP marginals + BA decode ``q_dp / pi``.

    Runs :func:`fit_em_nonuniform_prior` (``kappa=inf`` gives the uniform
    propensity ``theta = pi0``), computes the implied row-level prior
    ``pi`` via :func:`row_prior_from_theta`, the exact injective-DP
    marginals ``q_dp`` per group, and the BA decode of
    :func:`ba_decode_from_dp`.  ``pi0`` is the shrinkage target (uniform
    by default), distinct from the returned implied ``pi``.

    Returns a dict with ``theta``, ``pi``/``row_prior``, ``pi0``,
    ``kappa``, ``group_sizes``, ``q_dp``/``marginals``, ``ba_probs``,
    ``ba_scores`` (unnormalised ``q/pi``) and ``ba_pred``/``pred``.
    A single ``(m, C)`` unary array yields arrays; a list of groups
    yields per-group lists.
    """
    single = isinstance(groups_unary, np.ndarray) and groups_unary.ndim == 2
    groups = [groups_unary] if single else list(groups_unary)
    fit = fit_em_nonuniform_prior(
        groups, kappa=kappa, max_iter=max_iter, theta0=theta0, pi0=pi0,
        terminal_fn=terminal_fn, return_marginals=True, tol=tol,
        return_dict=True)
    theta, pi_row, q_groups = fit["theta"], fit["pi"], fit["marginals"]
    ba_probs, ba_pred = ba_decode_from_dp(q_groups, pi_row)
    pi_norm = pi_row / pi_row.sum()
    ba_scores = []
    for q in q_groups:
        sc = np.zeros_like(np.asarray(q, dtype=np.float64))
        np.divide(q, pi_norm[None, :], out=sc, where=pi_norm[None, :] > 0)
        ba_scores.append(sc)
    if single:
        q_groups, ba_probs, ba_pred, ba_scores = \
            q_groups[0], ba_probs[0], ba_pred[0], ba_scores[0]
    return {
        "theta": theta,
        "pi": pi_row,
        "row_prior": pi_row,
        "pi0": fit["pi0"],
        "kappa": fit["kappa"],
        "group_sizes": fit["group_sizes"],
        "q_dp": q_groups,
        "marginals": q_groups,
        "ba_probs": ba_probs,
        "ba_scores": ba_scores,
        "ba_pred": ba_pred,
        "pred": ba_pred,
    }


# ----------------------------------------------------------------------
# Soft-collision DP: extra repeats of an author are penalised by rho
# ----------------------------------------------------------------------
def _validate_soft_rho(rho):
    try:
        rho_f = float(rho)
    except (TypeError, ValueError) as exc:
        raise ValueError("rho must be a scalar in [0, 1]") from exc
    if not np.isfinite(rho_f) or rho_f < 0.0 or rho_f > 1.0:
        raise ValueError("rho must lie in [0, 1]")
    return rho_f


def _row_transitions(k):
    """Cached (src, dst) row-subset masks for each row i (bit i unset/set)."""
    hit = _ROW_TRANSITION_CACHE.get(k)
    if hit is not None:
        return hit
    masks = np.arange(1 << k, dtype=np.int64)
    trans = []
    for i in range(k):
        src = masks[((masks >> i) & 1) == 0]
        trans.append((src, src | (1 << i)))
    _ROW_TRANSITION_CACHE[k] = trans
    return trans


def _validate_soft_b(b, C):
    b_arr = np.asarray(b, dtype=np.float64)
    if b_arr.shape != (C,):
        raise ValueError(f"b must have shape ({C},)")
    if np.isnan(b_arr).any() or np.isposinf(b_arr).any():
        raise ValueError("b entries must not be NaN or +inf (-inf is allowed)")
    return b_arr


def _row_softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D array")
    C = scores.shape[1]
    mx = scores.max(axis=1, keepdims=True) if C else np.empty((scores.shape[0], 1))
    finite_mx = np.isfinite(mx)
    with np.errstate(under="ignore", invalid="ignore"):
        e = np.where(finite_mx, np.exp(scores - np.where(finite_mx, mx, 0.0)), 0.0)
    s = e.sum(axis=1, keepdims=True)
    return np.where(s > 0, e / np.where(s > 0, s, 1.0), 1.0 / C if C else e)


def _soft_exact_marginals_h(u_arr, b_arr, rho_f):
    """Original (Dprev, H) form; used for ``rho < _SOFT_A_MIN_RHO``.

    Assumes validated ``u_arr``/``b_arr``/``rho_f`` with ``k >= 1``.

    An assignment ``y`` of the ``k`` rows to authors has weight

        prod_i exp(b[y_i] + u[i, y_i])
        * prod_c rho ** max(count_c(y) - 1, 0),

    so ``rho = 1`` is independent assignment and ``rho = 0`` is the hard
    injective model (zero weight if any author repeats).  The DP sweeps
    authors ``c = 0..C-1`` over row-subset masks ``D`` (size ``2^k``);
    within author ``c`` the auxiliary ``H`` is built row by row via
    ``H[dst] += v[i, c] * (D[src] + rho * H[src])`` with
    ``v[i, c] = exp(b[c] + u[i, c] - row_shift[i])`` and each layer is
    rescaled by ``tau_c = max(D + H)`` (tracked in log space).  The
    returned ``q[i, c] = d log Z / d u[i, c]`` is the exact reverse-mode
    gradient: per-author layers ``D_prev`` are saved and ``H`` is
    recomputed in the backward sweep, keeping memory ``O(C * 2^k)``.

    Implementation note (exact, zero approximation): bit-``i`` updates
    use zero-copy stride views ``A.reshape(-1, 2, 1 << i)`` (``[:, 0]``
    is the ``src`` set, ``[:, 1]`` the ``dst`` set) with pre-allocated
    scratch buffers, so the ``C x k`` loops perform no large
    allocations and no fancy-index gathers.  Backward ``H`` snapshots
    go into one pre-allocated ``(k+1, 2^k)`` buffer (skipped entirely
    for ``rho = 0``, where the ``H`` term vanishes), and the ``q`` dot
    products run on contiguous pre-allocated copies, keeping the
    arithmetic identical to the reference fancy-index implementation.
    Only ``v == 0.0`` entries are skipped.

    Returns ``(log_Z, q)``.  If the model is infeasible (``rho = 0`` and
    ``k > C``) returns ``(-inf, independent softmax(b + u))``.
    """
    k, C = u_arr.shape
    scores = u_arr + b_arr[None, :]
    row_shift = scores.max(axis=1)
    if not np.isfinite(row_shift).all():
        raise ValueError("each row of b + u must have at least one finite entry")
    with np.errstate(under="ignore"):
        v = np.exp(scores - row_shift[:, None])

    size = 1 << k
    full = size - 1
    # Pre-allocated buffers: per-author D layers (read-only in backward),
    # one H scratch, one Dnext scratch, two half-size temporaries and
    # ping-pong adjoint buffers.  Bit-i slices via reshape views:
    # A.reshape(-1, 2, step)[:, 0] is bit i == 0 (src), [:, 1] is dst.
    layers_buf = np.zeros((C + 1, size), dtype=np.float64)
    layers_buf[0, 0] = 1.0
    Hbuf = np.zeros(size, dtype=np.float64)
    Dnext = np.empty(size, dtype=np.float64)
    tmp_half = np.empty(size // 2, dtype=np.float64)
    tmp2_half = np.empty(size // 2, dtype=np.float64)
    taus: list[float] = []
    cumlog = 0.0
    for c in range(C):
        Dprev = layers_buf[c]
        Hbuf.fill(0.0)
        vc = v[:, c]
        for i in range(k):
            vi = vc[i]
            if vi == 0.0:
                continue
            step = 1 << i
            H0 = Hbuf.reshape(-1, 2, step)[:, 0, :]
            if rho_f == 0.0:
                # Same products as copy-then-scale, one pass fewer.
                np.multiply(Dprev.reshape(-1, 2, step)[:, 0, :], vi,
                            out=tmp_half.reshape(H0.shape))
            else:
                if rho_f == 1.0:
                    np.add(Dprev.reshape(-1, 2, step)[:, 0, :], H0, out=tmp_half.reshape(H0.shape))
                else:
                    np.multiply(H0, rho_f, out=tmp_half.reshape(H0.shape))
                    tmp_half.reshape(H0.shape)[:] += Dprev.reshape(-1, 2, step)[:, 0, :]
                tmp_half *= vi
            Hbuf.reshape(-1, 2, step)[:, 1, :] += tmp_half.reshape(H0.shape)
        np.add(Dprev, Hbuf, out=Dnext)
        tau = float(Dnext.max()) if size else 0.0
        if not np.isfinite(tau) or tau <= 0.0:
            raise FloatingPointError("soft DP forward pass underflowed to zero")
        Dnext /= tau
        np.copyto(layers_buf[c + 1], Dnext)
        taus.append(tau)
        cumlog += math.log(tau)

    D_final = layers_buf[C]
    if D_final[full] <= 0.0 or not np.isfinite(D_final[full]):
        return -np.inf, _row_softmax(scores)
    log_Z = float(row_shift.sum() + cumlog + math.log(float(D_final[full])))

    # Exact reverse mode.  Treating every tau_c as a fixed constant is
    # exact: with constants tau_c* the scaled recursion computes the
    # unscaled value divided by prod tau_c*, and the +log tau_c* terms
    # in log Z cancel that divisor.  lam is rescaled per layer for
    # stability; q_scale tracks the product of those rescalings so every
    # author layer is recorded on one common scale (rescaling lam alone
    # would otherwise scale each author column differently).
    q = np.zeros((k, C), dtype=np.float64)
    lam_src = np.zeros(size, dtype=np.float64)
    lam_src[full] = 1.0
    adj_D = np.empty(size, dtype=np.float64)
    adj_H = np.empty(size, dtype=np.float64)
    # Pre-allocated H snapshots (rho > 0 only) and a contiguous g_dst
    # copy buffer so q uses the same BLAS dot as the reference code.
    Hs_buf = np.empty((k + 1, size), dtype=np.float64) if rho_f != 0.0 else None
    g_buf = np.empty(size // 2, dtype=np.float64)
    q_scale = 1.0
    for c in range(C - 1, -1, -1):
        Dprev = layers_buf[c]
        tau = taus[c]
        vc = v[:, c]
        if rho_f != 0.0:
            # Recompute H snapshots H^(0..k) into the pre-allocated
            # buffer (same values/arithmetic as the forward pass).
            assert Hs_buf is not None
            Hs_buf[0].fill(0.0)
            for i in range(k):
                np.copyto(Hs_buf[i + 1], Hs_buf[i])
                vi = vc[i]
                if vi == 0.0:
                    continue
                step = 1 << i
                Hcur0 = Hs_buf[i].reshape(-1, 2, step)[:, 0, :]
                D0 = Dprev.reshape(-1, 2, step)[:, 0, :]
                if rho_f == 1.0:
                    np.add(D0, Hcur0, out=tmp_half.reshape(Hcur0.shape))
                else:
                    np.multiply(Hcur0, rho_f, out=tmp_half.reshape(Hcur0.shape))
                    tmp_half.reshape(Hcur0.shape)[:] += D0
                tmp_half *= vi
                Hs_buf[i + 1].reshape(-1, 2, step)[:, 1, :] += tmp_half.reshape(Hcur0.shape)
        np.divide(lam_src, tau, out=adj_H)
        np.copyto(adj_D, adj_H)
        for i in range(k - 1, -1, -1):
            vi = vc[i]
            if vi == 0.0:
                continue
            step = 1 << i
            D0 = Dprev.reshape(-1, 2, step)[:, 0, :]
            g_dst = adj_H.reshape(-1, 2, step)[:, 1, :]
            g_shape = g_dst.shape
            np.copyto(g_buf.reshape(g_shape), g_dst)
            if rho_f != 0.0:
                assert Hs_buf is not None
                Hold0 = Hs_buf[i].reshape(-1, 2, step)[:, 0, :]
                if rho_f == 1.0:
                    np.add(D0, Hold0, out=tmp_half.reshape(g_shape))
                else:
                    np.multiply(Hold0, rho_f, out=tmp_half.reshape(g_shape))
                    tmp_half.reshape(g_shape)[:] += D0
            else:
                np.copyto(tmp_half.reshape(g_shape), D0)
            q[i, c] = q_scale * vi * float(np.dot(g_buf, tmp_half))
            np.multiply(g_buf, vi, out=tmp2_half)
            adj_D.reshape(-1, 2, step)[:, 0, :] += tmp2_half.reshape(g_shape)
            if rho_f != 0.0:
                # (rho * vi) scalar first, matching the reference order.
                np.multiply(g_buf, rho_f * vi, out=tmp2_half)
                adj_H.reshape(-1, 2, step)[:, 0, :] += tmp2_half.reshape(g_shape)
        lam_src = adj_D
        mx = float(np.max(np.abs(lam_src))) if size else 0.0
        if np.isfinite(mx) and mx > 0.0:
            lam_src /= mx
            q_scale *= mx

    q = np.maximum(q, 0.0)
    fallback = _row_softmax(scores)
    for i in range(k):
        s = float(q[i].sum())
        q[i] = q[i] / s if np.isfinite(s) and s > 0.0 else fallback[i]
    return log_Z, q


# ----------------------------------------------------------------------
# Soft DP fast paths: A-form (rho >= 0.01) and batched CUDA FP64
# ----------------------------------------------------------------------
# The A-form is restricted to rho >= 0.01: its combine step
# (A - Dprev) / rho amplifies FP64 rounding by 1/rho, which at
# rho = 1e-6 would destroy the 1e-12 parity target.  The H-form above
# is kept for smaller rho (including rho = 0).
_SOFT_A_MIN_RHO = 0.01
_SOFT_GPU_MIN_K = 12
_SOFT_GPU_MAX_BYTES = 256 * 1024 * 1024
_TORCH_MOD = None
_TORCH_TRIED = False


def _load_torch():
    """Lazily import torch once (cached); None if unavailable."""
    global _TORCH_MOD, _TORCH_TRIED
    if _TORCH_TRIED:
        return _TORCH_MOD
    _TORCH_TRIED = True
    try:
        import torch as _t
    except Exception:
        _TORCH_MOD = None
        return None
    _TORCH_MOD = _t
    return _t


def _soft_gpu_device():
    """``(torch_mod, cuda:0 device)`` if CUDA is available, else None."""
    mod = _load_torch()
    if mod is None:
        return None
    try:
        if mod.cuda.is_available():
            return mod, mod.device("cuda:0")
    except Exception:
        return None
    return None


def _soft_cpu_marginals(u_arr, b_arr, rho_f):
    """CPU FP64 soft marginals for validated inputs (A- or H-form)."""
    if rho_f >= _SOFT_A_MIN_RHO:
        return _soft_exact_marginals_a(u_arr, b_arr, rho_f)
    return _soft_exact_marginals_h(u_arr, b_arr, rho_f)


def _soft_exact_marginals_a(u_arr, b_arr, rho_f):
    """A-form soft marginals; assumes validated inputs, ``rho >= 0.01``.

    For one author, with ``w_T = rho^|T| prod_{i in T} v_i``,
    ``A[S] = sum_{T subset S} w_T Dprev[S\\T]`` is built row by row
    (``A[dst_i] += (rho * v_i) * A[src_i]``, two passes over the half
    slice instead of the H-form's four), and the unscaled next layer
    is ``Dprev + (A - Dprev) / rho`` exactly (for ``rho = 1`` this is
    just ``A``).  Every term in ``A`` is a nonnegative sum.  The
    backward sweep recomputes ``A`` for the author once, storing only
    the ``A^(i)[src_i]`` slices needed for ``q`` and the adjoint
    update ``adj[src_i] += (rho * v_i) * adj[dst_i]`` (the adjoint of
    ``A[dst_i] += (rho * v_i) * A[src_i]``), with
    ``adj_Dprev = adj_u * (1 - 1/rho) + adj_A^(0)`` from the combine.
    Only ``v == 0.0`` entries are skipped.
    """
    k, C = u_arr.shape
    scores = u_arr + b_arr[None, :]
    row_shift = scores.max(axis=1)
    if not np.isfinite(row_shift).all():
        raise ValueError("each row of b + u must have at least one finite entry")
    with np.errstate(under="ignore"):
        v = np.exp(scores - row_shift[:, None])

    size = 1 << k
    full = size - 1
    layers_buf = np.zeros((C + 1, size), dtype=np.float64)
    layers_buf[0, 0] = 1.0
    Abuf = np.empty(size, dtype=np.float64)
    Dnext = np.empty(size, dtype=np.float64)
    tmp_half = np.empty(size // 2, dtype=np.float64)
    taus: list[float] = []
    cumlog = 0.0
    for c in range(C):
        Dprev = layers_buf[c]
        np.copyto(Abuf, Dprev)
        vc = v[:, c]
        for i in range(k):
            vi = vc[i]
            if vi == 0.0:
                continue
            step = 1 << i
            Av = Abuf.reshape(-1, 2, step)
            np.multiply(Av[:, 0, :], rho_f * vi,
                        out=tmp_half.reshape(Av[:, 0, :].shape))
            Av[:, 1, :] += tmp_half.reshape(Av[:, 0, :].shape)
        if rho_f == 1.0:
            np.copyto(Dnext, Abuf)
        else:
            np.subtract(Abuf, Dprev, out=Dnext)
            Dnext /= rho_f
            Dnext += Dprev
        tau = float(Dnext.max()) if size else 0.0
        if not np.isfinite(tau) or tau <= 0.0:
            raise FloatingPointError("soft DP forward pass underflowed to zero")
        Dnext /= tau
        np.copyto(layers_buf[c + 1], Dnext)
        taus.append(tau)
        cumlog += math.log(tau)

    D_final = layers_buf[C]
    if D_final[full] <= 0.0 or not np.isfinite(D_final[full]):
        return -np.inf, _row_softmax(scores)
    log_Z = float(row_shift.sum() + cumlog + math.log(float(D_final[full])))

    # Reverse mode for the A-form (tau treated as constants; lam
    # rescaling tracked in q_scale exactly as in the H-form).
    q = np.zeros((k, C), dtype=np.float64)
    lam = np.zeros(size, dtype=np.float64)
    lam[full] = 1.0
    adjA = np.empty(size, dtype=np.float64)
    tmp2_half = np.empty(size // 2, dtype=np.float64)
    g_buf = np.empty(size // 2, dtype=np.float64)
    snap_buf = np.empty((k, size // 2), dtype=np.float64)
    q_scale = 1.0
    for c in range(C - 1, -1, -1):
        Dprev = layers_buf[c]
        tau = taus[c]
        vc = v[:, c]
        if rho_f == 1.0:
            np.divide(lam, tau, out=adjA)
            lam.fill(0.0)
        else:
            np.divide(lam, tau * rho_f, out=adjA)
            lam /= tau
            lam *= (1.0 - 1.0 / rho_f)
        np.copyto(Abuf, Dprev)
        for i in range(k):
            vi = vc[i]
            if vi == 0.0:
                continue
            step = 1 << i
            Av = Abuf.reshape(-1, 2, step)
            np.copyto(snap_buf[i].reshape(Av[:, 0, :].shape), Av[:, 0, :])
            np.multiply(Av[:, 0, :], rho_f * vi,
                        out=tmp_half.reshape(Av[:, 0, :].shape))
            Av[:, 1, :] += tmp_half.reshape(Av[:, 0, :].shape)
        for i in range(k - 1, -1, -1):
            vi = vc[i]
            if vi == 0.0:
                continue
            step = 1 << i
            g_dst = adjA.reshape(-1, 2, step)[:, 1, :]
            g_shape = g_dst.shape
            np.copyto(g_buf.reshape(g_shape), g_dst)
            q[i, c] = q_scale * (rho_f * vi) * float(np.dot(g_buf, snap_buf[i]))
            np.multiply(g_buf, rho_f * vi, out=tmp2_half)
            adjA.reshape(-1, 2, step)[:, 0, :] += tmp2_half.reshape(g_shape)
        lam += adjA
        mx = float(np.max(np.abs(lam))) if size else 0.0
        if np.isfinite(mx) and mx > 0.0:
            lam /= mx
            q_scale *= mx

    q = np.maximum(q, 0.0)
    fallback = _row_softmax(scores)
    for i in range(k):
        s = float(q[i].sum())
        q[i] = q[i] / s if np.isfinite(s) and s > 0.0 else fallback[i]
    return log_Z, q


def _soft_gpu_batch_size(k, C):
    """Batch size keeping batched-torch allocations under 256 MB."""
    size = 1 << k
    # (C+1) layers + Abuf/Dnext/adjA/lam buffers, plus the half-size
    # dot-product temporary and small [B, k, C] tensors (margin).
    per_cluster = (C + 8) * size * 8 + (size // 2) * 8 + k * C * 8 * 4
    cap = 16 if k <= 16 else 32
    return max(1, min(cap, _SOFT_GPU_MAX_BYTES // max(per_cluster, 1)))


def _soft_exact_marginals_torch_batched(torch_mod, u_list, b_arr, rho_f, device):
    """Batched A-form soft marginals in FP64 torch on ``device``.

    ``u_list`` holds same-shape ``(k, C)`` validated arrays and
    ``rho_f >= _SOFT_A_MIN_RHO``.  Returns ``[(log_Z, q), ...]`` in
    input order.  This is the same A-form recurrence as the CPU path
    (per-batch-element ``tau``/``q_scale`` vectors); the backward
    sweep undoes each author step in place
    (``A[dst_i] -= (rho * v_i) * A[src_i]`` after the ``q``/adjoint
    updates for row ``i``) instead of storing snapshots, which keeps
    peak memory at ``O(C * 2^k)`` per cluster.  A row update is only
    skipped when ``v`` is zero for the whole batch; otherwise a zero
    ``v`` for one element multiplies exact zeros (operands finite).
    """
    if rho_f < _SOFT_A_MIN_RHO:
        raise ValueError("torch soft path requires rho >= 0.01")
    if not u_list:
        return []
    k, C = u_list[0].shape
    B = len(u_list)
    if any(u.shape != (k, C) for u in u_list):
        raise ValueError("batched soft inputs must share one shape")
    b_arr = np.asarray(b_arr, dtype=np.float64)
    if b_arr.shape != (C,):
        raise ValueError(f"b must have shape ({C},)")
    size = 1 << k
    full = size - 1
    scores_list = []
    row_shift_sum = np.empty(B, dtype=np.float64)
    v_np = np.empty((B, k, C), dtype=np.float64)
    for bi, u in enumerate(u_list):
        scores = u + b_arr[None, :]
        row_shift = scores.max(axis=1)
        if not np.isfinite(row_shift).all():
            raise ValueError("each row of b + u must have at least one finite entry")
        scores_list.append(scores)
        row_shift_sum[bi] = float(row_shift.sum())
        with np.errstate(under="ignore"):
            v_np[bi] = np.exp(scores - row_shift[:, None])
    all_zero = np.all(v_np == 0.0, axis=0)  # (k, C), over the batch
    dev = torch_mod.device(device)
    with torch_mod.no_grad():
        v = torch_mod.tensor(v_np, dtype=torch_mod.float64, device=dev)
        s_all = v * rho_f
        layers = torch_mod.zeros((B, C + 1, size), dtype=torch_mod.float64, device=dev)
        layers[:, 0, 0] = 1.0
        Abuf = torch_mod.empty((B, size), dtype=torch_mod.float64, device=dev)
        Dnext = torch_mod.empty((B, size), dtype=torch_mod.float64, device=dev)
        taus = []
        for c in range(C):
            Dprev = layers[:, c]
            Abuf.copy_(Dprev)
            for i in range(k):
                if all_zero[i, c]:
                    continue
                step = 1 << i
                Av = Abuf.reshape(B, -1, 2, step)
                Av[:, :, 1, :].addcmul_(Av[:, :, 0, :],
                                         s_all[:, i, c].view(B, 1, 1))
            if rho_f == 1.0:
                Dnext.copy_(Abuf)
            else:
                torch_mod.mul(Dprev, (rho_f - 1.0) / rho_f, out=Dnext)
                Dnext.add_(Abuf, alpha=1.0 / rho_f)
            tau = Dnext.amax(dim=1)
            taus.append(tau.clone())
            Dnext.div_(tau.view(B, 1))
            layers[:, c + 1].copy_(Dnext)
        taus_np = torch_mod.stack(taus, dim=1).cpu().numpy() if C else np.empty((B, 0))
        if C and (not np.isfinite(taus_np).all() or (taus_np <= 0.0).any()):
            raise FloatingPointError("soft DP forward pass underflowed to zero")
        Dfull_np = layers[:, C, full].cpu().numpy()
        feasible = np.isfinite(Dfull_np) & (Dfull_np > 0.0)
        q_t = torch_mod.zeros((B, k, C), dtype=torch_mod.float64, device=dev)
        lam = torch_mod.zeros((B, size), dtype=torch_mod.float64, device=dev)
        lam[:, full].copy_(
            torch_mod.tensor(feasible.astype(np.float64),
                             dtype=torch_mod.float64, device=dev))
        adjA = torch_mod.empty((B, size), dtype=torch_mod.float64, device=dev)
        q_scale = torch_mod.ones(B, dtype=torch_mod.float64, device=dev)
        for c in range(C - 1, -1, -1):
            Dprev = layers[:, c]
            tau = taus[c]
            torch_mod.div(lam, (tau * rho_f).view(B, 1), out=adjA)
            if rho_f == 1.0:
                lam.zero_()
            else:
                lam.div_(tau.view(B, 1))
                lam.mul_(1.0 - 1.0 / rho_f)
            sq = s_all * q_scale.view(B, 1, 1)
            Abuf.copy_(Dprev)
            for i in range(k):
                if all_zero[i, c]:
                    continue
                step = 1 << i
                Av = Abuf.reshape(B, -1, 2, step)
                Av[:, :, 1, :].addcmul_(Av[:, :, 0, :],
                                         s_all[:, i, c].view(B, 1, 1))
            for i in range(k - 1, -1, -1):
                if all_zero[i, c]:
                    continue
                step = 1 << i
                adjv = adjA.reshape(B, -1, 2, step)
                Av = Abuf.reshape(B, -1, 2, step)
                dot = (adjv[:, :, 1, :] * Av[:, :, 0, :]).sum(dim=(1, 2))
                torch_mod.mul(dot, sq[:, i, c], out=q_t[:, i, c])
                adjv[:, :, 0, :].addcmul_(adjv[:, :, 1, :],
                                          s_all[:, i, c].view(B, 1, 1))
                Av[:, :, 1, :].addcmul_(Av[:, :, 0, :],
                                        s_all[:, i, c].view(B, 1, 1), value=-1.0)
            lam.add_(adjA)
            mx = lam.abs().amax(dim=1)
            safe = torch_mod.where(mx > 0, mx, torch_mod.ones_like(mx))
            lam.div_(safe.view(B, 1))
            q_scale.mul_(safe)
        q_np = q_t.cpu().numpy().copy()
    cumlog = np.log(taus_np).sum(axis=1) if C else np.zeros(B)
    out = []
    for bi in range(B):
        if feasible[bi]:
            log_Z = float(row_shift_sum[bi] + cumlog[bi]
                          + math.log(float(Dfull_np[bi])))
        else:
            log_Z = -np.inf
        q = np.maximum(q_np[bi], 0.0)
        fallback = _row_softmax(scores_list[bi])
        for i in range(k):
            s = float(q[i].sum())
            q[i] = q[i] / s if np.isfinite(s) and s > 0.0 else fallback[i]
        out.append((log_Z, q))
    return out


def _soft_torch_batched_qs(torch_mod, device, u_list, b_arr, rho_f):
    """Chunked batched-torch ``q`` matrices for same-shape inputs."""
    if not u_list:
        return []
    k, C = u_list[0].shape
    bs = _soft_gpu_batch_size(k, C)
    out = []
    for start in range(0, len(u_list), bs):
        chunk = u_list[start:start + bs]
        out.extend(q for _lz, q in _soft_exact_marginals_torch_batched(
            torch_mod, chunk, b_arr, rho_f, device))
    return out


def soft_exact_marginals(u, b, rho):
    """Exact soft-collision marginals for one block (FP64, author sweep).

    An assignment ``y`` of the ``k`` rows to authors has weight

        prod_i exp(b[y_i] + u[i, y_i])
        * prod_c rho ** max(count_c(y) - 1, 0),

    so ``rho = 1`` is independent assignment and ``rho = 0`` is the hard
    injective model (zero weight if any author repeats).  The DP sweeps
    authors ``c = 0..C-1`` over row-subset masks ``D`` (size ``2^k``)
    with ``v[i, c] = exp(b[c] + u[i, c] - row_shift[i])``; layers are
    rescaled by ``tau_c`` (tracked in log space) and
    ``q[i, c] = d log Z / d u[i, c]`` is the exact reverse-mode
    gradient.  For ``rho < 0.01`` the original ``(Dprev, H)`` recurrence
    ``H[dst] += v[i, c] * (D[src] + rho * H[src])`` is used.  For
    ``rho >= 0.01`` the algebraically identical A-form is used:
    ``A[dst_i] += (rho * v_i) * A[src_i]`` row by row from ``Dprev``,
    then ``Dnext = Dprev + (A - Dprev) / rho`` (just ``A`` at
    ``rho = 1``); this is two passes per row slice instead of four.
    The ``1/rho`` combine amplifies rounding by ``1/rho``, hence the
    ``rho >= 0.01`` restriction (``rho = 1e-6`` would lose ~6 digits).
    Bit-``i`` updates use zero-copy stride views
    ``A.reshape(-1, 2, 1 << i)``; only ``v == 0.0`` entries are skipped.

    For ``k >= 12`` and ``rho >= 0.01``, when CUDA is available, the
    A-form runs batched in FP64 PyTorch on ``cuda:0`` (batch size
    capped by a 256 MB budget; see
    :func:`_soft_exact_marginals_torch_batched`), falling back to the
    CPU implementation on allocation/runtime errors.

    Returns ``(log_Z, q)``.  If the model is infeasible (``rho = 0`` and
    ``k > C``) returns ``(-inf, independent softmax(b + u))``.
    """
    u_arr = _validate_unary(u)
    k, C = u_arr.shape
    rho_f = _validate_soft_rho(rho)
    b_arr = _validate_soft_b(b, C)
    if k == 0:
        return 0.0, np.empty((0, C), dtype=np.float64)
    if C == 0:
        raise ValueError("at least one author column is required when k > 0")
    if k > 24:
        raise ValueError("soft-collision DP state 2^k is limited to k <= 24 rows")
    if rho_f >= _SOFT_A_MIN_RHO and k >= _SOFT_GPU_MIN_K:
        gpu = _soft_gpu_device()
        if gpu is not None:
            torch_mod, dev = gpu
            try:
                return _soft_exact_marginals_torch_batched(
                    torch_mod, [u_arr], b_arr, rho_f, dev)[0]
            except (MemoryError, RuntimeError):
                try:
                    torch_mod.cuda.empty_cache()
                except Exception:
                    pass
    return _soft_cpu_marginals(u_arr, b_arr, rho_f)


def _soft_log_terms(b_c, rho_f, kmax):
    """log f_c[j] = (j-1) log rho + j b_c - log(j!) for j >= 1 (f_c[0] = 1)."""
    terms = np.full(kmax + 1, -np.inf, dtype=np.float64)
    terms[0] = 0.0
    if kmax >= 1:
        if rho_f == 0.0:
            terms[1] = b_c
        else:
            js = np.arange(1, kmax + 1, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                terms[1:] = ((js - 1.0) * math.log(rho_f) + js * float(b_c)
                             - gammaln(js + 1.0))
    return terms


def _log_poly_mul(a, b, kmax):
    """Log-space polynomial product truncated to degree kmax."""
    out = np.full(kmax + 1, -np.inf, dtype=np.float64)
    for t in range(kmax + 1):
        vals = a[:t + 1] + b[t::-1]
        if np.isfinite(vals).any():
            out[t] = float(logsumexp(vals))
    return out


def soft_prior_normalizer_and_row_prior(k_counts, b, rho):
    """Exact soft prior normaliser ``sum_g A_{k_g}`` and row prior ``pi``.

    With ``f_c(z) = 1 + sum_{j>=1} rho^(j-1) exp(j b_c) z^j / j!``,

        A_k = log(k! [z^k] prod_c f_c(z)),
        a_kc = d A_k / d b_c
             = expected count of author c in a size-k soft block,

    computed in ``O(C k^2)`` log-space convolutions (prefix/suffix
    products give each leave-one-author-out polynomial).  Returns
    ``(sum_g A_{k_g}, pi)`` with ``pi_c = (1/N) sum_g a_{k_g,c}`` and
    ``N`` the total number of rows.  ``rho = 0`` reduces to the hard
    injective elementary-symmetric normaliser; an infeasible size
    (e.g. ``rho = 0`` and ``k > C``) raises ``ValueError``.
    """
    rho_f = _validate_soft_rho(rho)
    b_arr = np.asarray(b, dtype=np.float64)
    if b_arr.ndim != 1 or b_arr.size == 0:
        raise ValueError("b must be a non-empty 1-D array")
    if np.isnan(b_arr).any() or np.isposinf(b_arr).any():
        raise ValueError("b entries must not be NaN or +inf (-inf is allowed)")
    C = b_arr.size
    if not isinstance(k_counts, dict):
        raise ValueError("k_counts must be a dict {group_size: n_groups}")
    counts = {}
    for k_raw, n_raw in k_counts.items():
        k_f, n_f = float(k_raw), float(n_raw)
        if not (np.isfinite(k_f) and np.isfinite(n_f)) or k_f < 0 or n_f < 0 \
                or k_f != int(k_f) or n_f != int(n_f):
            raise ValueError("k_counts keys/values must be non-negative integers")
        if int(n_f):
            counts[int(k_f)] = counts.get(int(k_f), 0) + int(n_f)
    kmax = max(counts, default=0)
    total_rows = sum(k * n for k, n in counts.items())
    if kmax == 0 or total_rows == 0:
        return 0.0, np.full(C, 1.0 / C)

    terms = [_soft_log_terms(b_arr[c], rho_f, kmax) for c in range(C)]
    delta = np.full(kmax + 1, -np.inf, dtype=np.float64)
    delta[0] = 0.0
    prefix = [delta]
    for c in range(C):
        prefix.append(_log_poly_mul(prefix[c], terms[c], kmax))
    suffix = [None] * (C + 1)
    suffix[C] = delta
    for c in range(C - 1, -1, -1):
        suffix[c] = _log_poly_mul(terms[c], suffix[c + 1], kmax)

    full = prefix[C]
    A_by_k = {}
    total_A = 0.0
    for k in sorted(counts):
        if k == 0:
            A_by_k[k] = 0.0
            continue
        if not np.isfinite(full[k]):
            raise ValueError(
                f"soft prior is infeasible for group size {k} with rho={rho_f}")
        A_by_k[k] = float(full[k] + gammaln(k + 1.0))
        total_A += counts[k] * A_by_k[k]

    pi_num = np.zeros(C, dtype=np.float64)
    active_k = [k for k in sorted(counts) if k > 0]
    for c in range(C):
        loo = _log_poly_mul(prefix[c], suffix[c + 1], kmax)
        tc = terms[c]
        for k in active_k:
            logits = tc[:k + 1] + loo[k::-1]
            if not np.isfinite(logits).any():
                continue
            probs = np.exp(logits - float(logsumexp(logits)))
            a_kc = float(np.arange(k + 1, dtype=np.float64) @ probs)
            pi_num[c] += counts[k] * a_kc
    pi = pi_num / float(total_rows)
    s = float(pi.sum())
    pi = pi / s if s > 0 else np.full(C, 1.0 / C)
    return float(total_A), pi


def _validate_min_group_size(min_group_size):
    if isinstance(min_group_size, bool):
        raise ValueError("min_group_size must be a positive integer")
    try:
        mgs = int(min_group_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_group_size must be a positive integer") from exc
    if mgs != min_group_size or mgs < 1:
        raise ValueError("min_group_size must be a positive integer")
    return mgs


def soft_em_injective_ba_decode(unary_groups, *, kappa=100.0, rho=0.01,
                                max_iter=25, tol=1e-6, min_group_size=3):
    """Joint global soft-collision EM + balanced-accuracy decode.

    One prior ``b`` is fitted across all *active* groups at once
    (groups with ``len(group) >= max(min_group_size, 2)``).  Each
    E-step uses :func:`soft_exact_marginals` for active groups; each
    M-step maximises the concave

        Q(b) = nbar @ b - sum_{active g} A_{k_g}(b, rho)
               + kappa * mean(log_softmax(b))

    by L-BFGS with exact gradient
    ``nbar - N_active*pi(b, rho) + kappa * (1/C - softmax(b))``, where
    ``nbar = sum_i q_i`` over active rows only and ``pi`` (returned)
    comes from :func:`soft_prior_normalizer_and_row_prior` over the
    active group sizes only.  ``kappa = inf`` fixes the uniform prior.
    Execution only: same-size active groups are batched together on
    CUDA FP64 when available (``k >= 12``, ``rho >= 0.01``, 256 MB
    budget, CPU fallback on failure), else evaluated on a small CPU
    thread pool for large workloads; group order and the ``nbar``
    summation order are unchanged.

    Exact singleton / bypass neutrality: groups with
    ``len(group) < max(min_group_size, 2)`` always bypass EM, the DP
    and the ``pi`` BA decode.  Their marginals, BA log-probs/probs and
    predictions are exactly the normalised input single-passage
    probabilities ``softmax(u)`` (no ``b``/``pi`` drift, unchanged
    argmax), and they contribute neither to ``nbar`` nor to the prior
    counts.  In particular singletons are neutral for every
    ``min_group_size >= 1`` (``k = 1`` has no pairs anyway);
    ``min_group_size=2`` restores DP treatment of pairs, while the
    default ``3`` leaves pairs (``k = 2``) untouched as well.

    The final E-step for active groups uses ``ba_score[i, c] =
    log(q[i, c] + 1e-30) - log(pi[c] + 1e-30)``, row-normalised to
    log-probs.  Returns a dict with ``b``, ``theta`` (= softmax(b)),
    ``pi``, ``marginals`` (per-group ``q``), ``ba_logprobs``, ``rho``,
    ``kappa``, ``min_group_size``, plus ``ba_probs``/``ba_pred``
    aliases.
    """
    rho_f = _validate_soft_rho(rho)
    min_group_size = _validate_min_group_size(min_group_size)
    try:
        kappa_f = float(kappa)
    except (TypeError, ValueError) as exc:
        raise ValueError("kappa must be a non-negative scalar or inf") from exc
    if np.isnan(kappa_f) or kappa_f < 0.0:
        raise ValueError("kappa must be >= 0 or inf")
    if isinstance(unary_groups, np.ndarray) and unary_groups.ndim == 2:
        groups = [_validate_unary(unary_groups)]
    else:
        groups = [_validate_unary(g) for g in unary_groups]
    if not groups:
        raise ValueError("unary_groups must contain at least one group")
    C = groups[0].shape[1]
    if any(g.shape[1] != C for g in groups):
        raise ValueError("all groups must share the same number of authors C")
    sizes = [g.shape[0] for g in groups]
    active_threshold = max(2, int(min_group_size))
    is_active = [k >= active_threshold for k in sizes]
    N_active = int(sum(k for k, a in zip(sizes, is_active) if a))
    k_counts = {}
    for k, a in zip(sizes, is_active):
        if a:
            k_counts[k] = k_counts.get(k, 0) + 1

    # Bypassed marginals are b-independent: compute once, reuse every
    # E-step (identical values, no redundant softmax work per iteration).
    bypass_q = [_row_softmax(g) if (g.shape[0] > 0 and not a) else None
                for g, a in zip(groups, is_active)]

    # Fast E-step resources, decided once: batched CUDA FP64 for
    # large same-size active groups when available; otherwise a CPU
    # thread-pool width for sufficiently large workloads (NumPy
    # ufuncs on 2^k arrays release the GIL).  Marginal placement and
    # the nbar summation below always follow the original group
    # order, so results are identical to the sequential E-step.
    _gpu = None
    _gpu_ok = [False]
    _active_k = [sizes[gi] for gi, a in enumerate(is_active) if a]
    if _active_k and rho_f >= _SOFT_A_MIN_RHO \
            and max(_active_k) >= _SOFT_GPU_MIN_K:
        _gpu = _soft_gpu_device()
        _gpu_ok[0] = _gpu is not None
    _thread_workers = 0
    if _gpu is None and len(_active_k) >= 4 and max(_active_k, default=0) >= 10 \
            and sum(1 << k for k in _active_k) >= (1 << 16):
        try:
            _ncpu = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            _ncpu = os.cpu_count() or 1
        _thread_workers = min(4, _ncpu, len(_active_k))
        if _thread_workers < 2:
            _thread_workers = 0

    def e_step(bv):
        marginals = [None] * len(groups)
        active_gis = []
        for gi, (g, active) in enumerate(zip(groups, is_active)):
            k = g.shape[0]
            if k == 0:
                marginals[gi] = np.empty((0, C), dtype=np.float64)
            elif not active:
                # Exact singleton/bypass copy: normalised input only.
                marginals[gi] = bypass_q[gi]
            else:
                active_gis.append(gi)
        if active_gis:
            def _cpu_q(g):
                if _gpu is not None:
                    return _soft_cpu_marginals(g, bv, rho_f)[1]
                return soft_exact_marginals(g, bv, rho_f)[1]

            by_k = {}
            for gi in active_gis:
                by_k.setdefault(sizes[gi], []).append(gi)
            for kk, gis in by_k.items():
                us = [groups[gi] for gi in gis]
                qs = None
                if _gpu_ok[0] and kk >= _SOFT_GPU_MIN_K:
                    try:
                        qs = _soft_torch_batched_qs(_gpu[0], _gpu[1], us, bv, rho_f)
                    except (MemoryError, RuntimeError):
                        _gpu_ok[0] = False
                        try:
                            _gpu[0].cuda.empty_cache()
                        except Exception:
                            pass
                        qs = None
                if qs is None:
                    if _thread_workers >= 2 and len(gis) >= 2:
                        with ThreadPoolExecutor(
                                max_workers=min(_thread_workers, len(gis))) as ex:
                            futs = [ex.submit(_cpu_q, g) for g in us]
                            qs = [f.result() for f in futs]
                    else:
                        qs = [_cpu_q(g) for g in us]
                for gi, q in zip(gis, qs):
                    marginals[gi] = q
        nbar = np.zeros(C, dtype=np.float64)
        for gi in active_gis:
            nbar += marginals[gi].sum(axis=0)
        return marginals, nbar

    _e_b = None
    _e_marginals = None
    if N_active == 0 or math.isinf(kappa_f):
        b = np.zeros(C, dtype=np.float64)
    else:
        from scipy.optimize import minimize

        b = np.zeros(C, dtype=np.float64)
        _e_b = None
        _e_marginals = None
        for _ in range(int(max_iter)):
            _e_marginals, nbar = e_step(b)
            _e_b = b.copy()

            def neg_Q(bv, nbar=nbar):
                total_A, pi_row = soft_prior_normalizer_and_row_prior(
                    k_counts, bv, rho_f)
                logsm = bv - float(logsumexp(bv))
                theta_b = np.exp(logsm)
                Q = float(nbar @ bv) - float(total_A) \
                    + kappa_f * float(np.mean(logsm))
                grad = nbar - float(N_active) * pi_row \
                    + kappa_f * (1.0 / C - theta_b)
                return -Q, -grad

            res = minimize(neg_Q, b, jac=True, method="L-BFGS-B",
                           bounds=[(-30.0, 30.0)] * C,
                           options={"maxiter": 100})
            b_new = np.asarray(res.x, dtype=np.float64)
            b_new -= b_new.mean()
            delta = float(np.max(np.abs(b_new - b))) if C else 0.0
            b = b_new
            if delta < float(tol):
                break

    # Reuse the last E-step only when b is bit-identical (delta == 0 exit
    # or unchanged); neg_Q never calls e_step, and convergence otherwise
    # already breaks without an extra DP call beyond this final E-step.
    if _e_b is not None and np.array_equal(_e_b, b):
        marginals = _e_marginals
    else:
        marginals, _nbar = e_step(b)
    if k_counts:
        _total_A, pi = soft_prior_normalizer_and_row_prior(k_counts, b, rho_f)
    else:
        pi = np.full(C, 1.0 / C)
    theta = np.exp(b - float(logsumexp(b))) if C else np.empty(0)
    theta = theta / theta.sum() if theta.sum() > 0 else np.full(C, 1.0 / C)

    ba_lps, ba_probs, ba_pred = [], [], []
    log_pi = np.log(pi + 1e-30)
    for g, q, active in zip(groups, marginals, is_active):
        if q.shape[0] == 0:
            ba_lps.append(np.empty((0, C), dtype=np.float64))
            ba_probs.append(np.empty((0, C), dtype=np.float64))
            ba_pred.append(np.empty((0,), dtype=np.int64))
            continue
        if not active:
            # Bypassed rows: BA output is the exact input posterior.
            ba_lp = log_softmax(g, axis=1)
            ba_lps.append(ba_lp)
            ba_probs.append(q)
            ba_pred.append(ba_lp.argmax(axis=1))
            continue
        ba_scores = np.log(q + 1e-30) - log_pi[None, :]
        ba_lp = ba_scores - logsumexp(ba_scores, axis=1, keepdims=True)
        ba_lps.append(ba_lp)
        ba_probs.append(np.exp(ba_lp))
        ba_pred.append(ba_lp.argmax(axis=1))
    return {
        "b": b,
        "theta": theta,
        "pi": pi,
        "marginals": marginals,
        "ba_logprobs": ba_lps,
        "ba_probs": ba_probs,
        "ba_pred": ba_pred,
        "pred": ba_pred,
        "rho": rho_f,
        "kappa": kappa_f,
        "min_group_size": int(min_group_size),
    }


# ----------------------------------------------------------------------
# Exact Soft-DP pairwise marginals and conditional swap verifier
# ----------------------------------------------------------------------
def soft_dp_pairwise_marginals(u, b, rho):
    """Exact pairwise marginals $Q_{ij}(a,b)=P(y_i=a,y_j=b)$ under Soft-DP.

    Uses the joint of :func:`soft_exact_marginals`,

        $P(y) \\propto \\prod_l e^{b[y_l]+u[l,y_l]}
        \\prod_c \\rho^{\\max(count_c(y)-1,0)}$,

    enumerated exactly over all $C^k$ assignments (small clusters only,
    $k\\in\\{2,3,4\\}$ intended; ``C**k`` is capped).  Returns ``Q`` of
    shape ``(k, k, C, C)`` with ``Q[i, j, a, b]``; diagonal blocks
    ``Q[i, i]`` are ``diag`` of the row marginal.  Summing axes
    reproduces ``soft_exact_marginals`` marginals.  If the model is
    infeasible (``rho=0``, ``k>C``) the independent ``softmax(b+u)``
    outer product is returned (its off-diagonal blocks still satisfy
    the swap ratio below).
    """
    u_arr = _validate_unary(u)
    k, C = u_arr.shape
    rho_f = _validate_soft_rho(rho)
    b_arr = _validate_soft_b(b, C)
    if k == 0:
        return np.empty((0, 0, C, C), dtype=np.float64)
    scores = u_arr + b_arr[None, :]
    if k == 1:
        q = _row_softmax(scores)
        Q = np.zeros((1, 1, C, C), dtype=np.float64)
        Q[0, 0] = np.diag(q[0])
        return Q
    n_assign = int(C) ** int(k)
    if n_assign > 4_000_000:
        raise ValueError("exact pairwise enumeration requires C**k <= 4_000_000 "
                         f"for k={k}, C={C}")
    assign = np.column_stack(np.unravel_index(
        np.arange(n_assign), (C,) * k)).astype(np.int64)
    rows = np.arange(k)
    logw = scores[rows[None, :], assign].sum(axis=1)
    distinct = np.ones(n_assign, dtype=np.int64)
    for t in range(1, k):
        distinct += ~(assign[:, :t] == assign[:, t:t + 1]).any(axis=1)
    if rho_f == 0.0:
        logw = np.where(distinct < k, -np.inf, logw)
    elif rho_f < 1.0:
        logw = logw + (k - distinct) * math.log(rho_f)
    if not np.isfinite(logw).any():
        p = _row_softmax(scores)
        Q = np.zeros((k, k, C, C), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                Q[i, j] = np.diag(p[i]) if i == j else np.outer(p[i], p[j])
        return Q
    wts = np.exp(logw - float(logsumexp(logw)))
    Q = np.zeros((k, k, C, C), dtype=np.float64)
    for i in range(k):
        Q[i, i] = np.diag(np.bincount(assign[:, i], weights=wts,
                                      minlength=C))
        for j in range(k):
            if i == j:
                continue
            flat = np.bincount(assign[:, i] * C + assign[:, j],
                               weights=wts, minlength=C * C)
            Q[i, j] = flat.reshape(C, C)
    return Q


def soft_dp_anchor_pairwise(u, b, rho, anchor_idx, anchor_cls, *, base_q=None):
    """Exact pairwise joint $P(Y_i=a, Y_j=b)$ for arbitrary cluster size $k$ via 1 extra DP call.

    Given anchor row ``i = anchor_idx`` and class ``a = anchor_cls``, adding
    ``log(2)`` to ``u[i, a]`` doubles the weight of every assignment with
    ``Y_i = a`` while leaving all other assignments unchanged. Hence:

        $\\tilde Z = Z (1 + q_{ia})$,
        $\\tilde q_{jb} = \\frac{q_{jb} + P(Y_i=a, Y_j=b)}{1 + q_{ia}}$,
        $P(Y_i=a, Y_j=b) = (1 + q_{ia}) \\tilde q_{jb} - q_{jb}$.

    Works for any cluster size ``k`` supported by :func:`soft_exact_marginals`
    (including ``k = 18``), with exact machine precision (~1e-14).
    Returns array ``P_joint`` of shape ``(k, C)`` where ``P_joint[j, b] = P(Y_i=a, Y_j=b)``.
    """
    u_arr = _validate_unary(u)
    k, C = u_arr.shape
    rho_f = _validate_soft_rho(rho)
    b_arr = _validate_soft_b(b, C)
    i = int(anchor_idx)
    a = int(anchor_cls)
    if not (0 <= i < k):
        raise ValueError(f"anchor_idx {i} out of range [0, {k})")
    if not (0 <= a < C):
        raise ValueError(f"anchor_cls {a} out of range [0, {C})")
    if base_q is None:
        _, q = soft_exact_marginals(u_arr, b_arr, rho_f)
    else:
        q = np.asarray(base_q, dtype=np.float64)
        if q.shape != (k, C):
            raise ValueError(f"base_q must have shape ({k}, {C})")
    u_pert = u_arr.copy()
    u_pert[i, a] += math.log(2.0)
    _, q_pert = soft_exact_marginals(u_pert, b_arr, rho_f)
    p_joint = (1.0 + float(q[i, a])) * q_pert - q
    p_joint = np.clip(p_joint, 0.0, 1.0)
    # Diagonal row i is exact: P(Y_i=a, Y_i=b) = q[i, a] * 1[b == a]
    p_joint[i, :] = 0.0
    p_joint[i, a] = float(q[i, a])
    return p_joint


def apply_conditional_swap_verifier(u, b, rho, h, lam=0.0, *,
                                    min_group_size=1):
    """1-DOF author-multiset-preserving conditional swap verifier.

    For each pair $(i,j)$ and unordered author pair $\\{a,b\\}$, $a\\ne b$,
    let $Q_{ij}(a,b)$ be the exact Soft-DP pairwise marginal
    (:func:`soft_dp_pairwise_marginals`), $M_{ij}^{ab}=Q_{ij}(a,b)+
    Q_{ij}(b,a)$, and

        $m_{ij}^{ab}=u_{ia}+u_{jb}-u_{ib}-u_{ja}$

    with the same unary ``u`` entering the DP (``b`` cancels: the two
    swapped assignments have identical $\\{a,b\\}$ multiset, identical
    $b_a+b_b$ and identical $\\rho$ count penalty, for every fixed
    assignment of the remaining rows).  Hence exactly

        $Q_{ij}(a,b)/M_{ij}^{ab}=\\sigma(m_{ij}^{ab})$,

    so with antisymmetric verifier scores $h_{ij}^{ab}=-h_{ji}^{ab}$
    (equivalently $h_{ij}^{ba}=-h_{ij}^{ab}$) and $\\lambda\\in[0,1]$,

        $Q'_{ij}(a,b)=M_{ij}^{ab}\\,\\sigma(m_{ij}^{ab}+\\lambda h_{ij}^{ab})$,
        $Q'_{ij}(b,a)=M_{ij}^{ab}-Q'_{ij}(a,b)$,  $Q'_{ij}(a,a)=Q_{ij}(a,a)$

    preserves every unordered author-multiset marginal exactly and is
    the identity at $\\lambda=0$ (to round-off, $<10^{-15}$).  ``h`` is
    an array of shape ``(k,k,C,C)`` (or ``None`` for zeros); the
    $(j,i)$ block is folded in via $h^{eff}_{ij}=\\tfrac12(h_{ij}+
    h_{ji}^\\top)$ so ordered blocks stay consistent.  Per-passage
    posteriors are the partner-marginalised $q_i^{(j)}(a)=\\sum_b
    Q'_{ij}(a,b)$ convexly averaged over the $k-1$ partners $j\\ne i$
    (the single partner when $k=2$).

    ``k=1`` is exact identity against the Soft-DP marginal, i.e.
    ``softmax(b+u)``, and any ``k<min_group_size`` returns the Soft-DP
    marginals untouched (no swap; distinct from the ``soft_em`` decode
    bypass, which also skips the DP itself).  Returns ``(k,C)``
    probabilities with rows summing to 1.
    """
    u_arr = _validate_unary(u)
    k, C = u_arr.shape
    rho_f = _validate_soft_rho(rho)
    b_arr = _validate_soft_b(b, C)
    min_group_size = _validate_min_group_size(min_group_size)
    try:
        lam_f = float(lam)
    except (TypeError, ValueError) as exc:
        raise ValueError("lam must be a scalar in [0, 1]") from exc
    if not np.isfinite(lam_f) or lam_f < 0.0 or lam_f > 1.0:
        raise ValueError("lam must lie in [0, 1]")
    scores = u_arr + b_arr[None, :]
    if k == 0:
        return np.empty((0, C), dtype=np.float64)
    if C == 0:
        raise ValueError("at least one author column is required when k > 0")
    if k == 1:
        return _row_softmax(scores)
    if k < min_group_size:
        return soft_exact_marginals(u_arr, b_arr, rho_f)[1]
    if h is None:
        H = np.zeros((k, k, C, C), dtype=np.float64)
    else:
        H = np.asarray(h, dtype=np.float64)
        if H.shape != (k, k, C, C):
            raise ValueError(f"h must have shape ({k}, {k}, {C}, {C})")
        if not np.isfinite(H).all():
            raise ValueError("h entries must be finite")
    Q = soft_dp_pairwise_marginals(u_arr, b_arr, rho_f)
    acc = np.zeros((k, C), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            Qij = Q[i, j]
            Mij = Qij + Qij.T
            m = (u_arr[i][:, None] + u_arr[j][None, :]
                 - u_arr[i][None, :] - u_arr[j][:, None])
            heff = 0.5 * (H[i, j] + H[j, i].T)
            Qp = Qij.copy()
            for a in range(C):
                for bb in range(a + 1, C):
                    mass = float(Mij[a, bb])
                    if mass <= 0.0 or not np.isfinite(m[a, bb]):
                        continue
                    new_ab = mass * float(expit(m[a, bb]
                                                  + lam_f * heff[a, bb]))
                    Qp[a, bb] = new_ab
                    Qp[bb, a] = mass - new_ab
            acc[i] += Qp.sum(axis=1)
            acc[j] += Qp.sum(axis=0)
    out = acc / float(k - 1)
    out = np.maximum(out, 0.0)
    row_sum = out.sum(axis=1, keepdims=True)
    fallback = _row_softmax(scores)
    return np.where(row_sum > 0, out / np.where(row_sum > 0, row_sum, 1.0),
                    fallback)
