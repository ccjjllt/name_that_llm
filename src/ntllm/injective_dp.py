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
from collections import namedtuple

import numpy as np
from scipy.special import gammaln, log_softmax, logsumexp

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
]

ElementarySymmetric = namedtuple("ElementarySymmetric", ["e", "leave_one_out"])
PassageSubsetResult = namedtuple("PassageSubsetResult", ["log_L", "log_Z", "marginals"])

_AuthorForward = namedtuple(
    "_AuthorForward",
    ["layers", "taus", "w", "rowmax_sum", "cumlog", "masks_m", "logF", "terminal_G"],
)

_TRANSITION_CACHE = {}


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
