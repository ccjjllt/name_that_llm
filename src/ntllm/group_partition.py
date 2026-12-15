"""Candidate-group construction and partition-aware author inference.

Blueprint Section 2.3: for a small candidate group, integrate exactly
over all bipartitions ``A | (G\\A)`` with prior weights built from the
pairwise same-prompt probabilities ``w_ij``; for a larger group use an
average-linkage tree with bottom-up evidence
``Z_v = s_v L_v + (1 - s_v) Z_l Z_r`` and top-down reach probabilities.
``L(T)`` is always the exact pure-block (injective) evidence from
``injective_dp`` including the ``m! e_m(theta)`` normalisation.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
from scipy.special import logsumexp

from .injective_dp import author_subset_dp, passage_subset_dp

__all__ = ["bipartition_marginals", "tree_partition_marginals", "predict_groups_soft"]

_EPS = 1e-9


def _check_group(unary, sim_matrix):
    u = np.asarray(unary, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError("unary must be a 2-D array of shape (n, C)")
    n = u.shape[0]
    if sim_matrix is None:
        return u, None, n
    sim = np.asarray(sim_matrix, dtype=np.float64)
    if sim.shape != (n, n):
        raise ValueError(f"sim_matrix must have shape ({n}, {n})")
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)
    return u, sim, n


def _within_eta_sums(eta):
    """within[mask] = sum_{i<j in mask} eta_ij for every subset mask."""
    n = eta.shape[0]
    within = np.zeros(1 << n, dtype=np.float64)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        prev = mask ^ lsb
        s = within[prev]
        rest = prev
        while rest:
            bit = rest & -rest
            s += eta[i, bit.bit_length() - 1]
            rest ^= bit
        within[mask] = s
    return within


def bipartition_marginals(unary, sim_matrix, tau=1.0, rho_split=0.0, theta=None,
                          log_rho=None):
    """Exact Bayesian bipartition integral for a small group (n <= 8 by design).

    ``Z_G = sum_{A subseteq G, 0 not in A} omega_A L(A) L(G\\A)`` where,
    with ``eta_ij = logit(clip(w_ij))``,

        log omega_A = log rho_{|A|} + log rho_{|G\\A|}
                      + tau * (within-eta of A + within-eta of G\\A)

    (``A = empty`` is the single pure block ``G``), and ``rho_split`` is
    an extra log-weight added to every genuine two-block split.
    ``log_rho[m]`` defaults to 0 (``rho_m = 1``).

    Returns ``(log_Z, marginals[n, C], p_pure)``; ``p_pure`` is the
    posterior weight of the unsplit group.
    """
    u, sim, n = _check_group(unary, sim_matrix)
    if n == 0:
        return 0.0, np.empty((0, u.shape[1])), 1.0
    if sim is None:
        raise ValueError("sim_matrix (pairwise same-prompt probabilities) is required")
    C = u.shape[1]
    if log_rho is None:
        log_rho_arr = np.zeros(n + 1)
    else:
        log_rho_arr = np.asarray(log_rho, dtype=np.float64)
        if log_rho_arr.shape != (n + 1,):
            raise ValueError(f"log_rho must have length {n + 1}")
    w = np.clip(sim, _EPS, 1.0 - _EPS)
    eta = np.log(w / (1.0 - w))
    np.fill_diagonal(eta, 0.0)
    within = _within_eta_sums(eta)

    size = 1 << n
    masks = np.arange(size)
    pop = np.zeros(size, dtype=np.int64)
    for i in range(n):
        pop += (masks >> i) & 1
    full = size - 1
    canon = masks[((masks >> 0) & 1) == 0] if n else masks
    log_omega = np.full(size, -np.inf)
    for A in canon:
        A = int(A)
        if A == 0:
            log_omega[A] = log_rho_arr[n] + tau * within[full]
        else:
            B = full ^ A
            log_omega[A] = (log_rho_arr[pop[A]] + log_rho_arr[pop[B]]
                            + tau * (within[A] + within[B]) + float(rho_split))
    res = passage_subset_dp(u, theta=theta, partition_log_weights=log_omega)
    if np.isfinite(res.log_Z):
        p_pure = float(np.exp(log_omega[0] + res.log_L[0] + res.log_L[full] - res.log_Z))
    else:
        p_pure = 0.0
    return float(res.log_Z), res.marginals, p_pure


# ----------------------------------------------------------------------
# Hierarchical tree posterior for larger groups
# ----------------------------------------------------------------------
def _resolve_stop(stop_fn, indices, cross_sim):
    """Stop probability for one tree node; default clips the cross similarity."""
    n_cross = float(cross_sim) if cross_sim is not None and np.isfinite(cross_sim) else 0.5
    if stop_fn is None:
        return float(np.clip(n_cross, 1e-6, 1.0 - 1e-6))
    if not callable(stop_fn):  # mapping mask -> s or indices-tuple -> s
        mask = 0
        for i in indices:
            mask |= 1 << int(i)
        for key in (mask, tuple(indices), tuple(sorted(indices))):
            if key in stop_fn:
                return float(np.clip(float(stop_fn[key]), 0.0, 1.0))
        return float(np.clip(n_cross, 1e-6, 1.0 - 1e-6))
    args = None
    try:
        params = [p for p in inspect.signature(stop_fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        k = len(params)
        if k <= 1:
            args = (tuple(indices),)
        elif k == 2:
            args = (tuple(indices), float(n_cross))
        else:
            args = (tuple(indices), float(n_cross), len(indices))
    except (TypeError, ValueError):
        args = (tuple(indices),)
    return float(np.clip(float(stop_fn(*args)), 0.0, 1.0))


def _average_linkage_tree(sim):
    """Binary average-linkage merging by maximum mean cross similarity.

    Returns node records in creation order (leaves first); each internal
    node records its children and the mean cross similarity at its merge.
    """
    n = sim.shape[0]
    nodes = [{"indices": (i,), "children": None, "cross": np.nan} for i in range(n)]
    active = list(range(n))
    while len(active) > 1:
        best = None
        for ai in range(len(active)):
            for bi in range(ai + 1, len(active)):
                A = nodes[active[ai]]["indices"]
                B = nodes[active[bi]]["indices"]
                cross = float(sim[np.ix_(A, B)].mean())
                if best is None or cross > best[0]:
                    best = (cross, ai, bi)
        cross, ai, bi = best
        left, right = active[ai], active[bi]
        nodes.append({
            "indices": tuple(sorted(nodes[left]["indices"] + nodes[right]["indices"])),
            "children": (left, right),
            "cross": cross,
        })
        new_id = len(nodes) - 1
        active = [a for j, a in enumerate(active) if j not in (ai, bi)] + [new_id]
    return nodes, (len(nodes) - 1 if nodes else -1)


def tree_partition_marginals(unary, sim_matrix, stop_fn=None, theta=None):
    """Exact tree posterior for a larger group (9 <= n <= 18 by design).

    Builds one average-linkage tree from ``sim_matrix`` (pairwise
    same-prompt probabilities/similarities).  For an internal node ``v``
    with children ``l, r``, ``Z_v = s_v L_v + (1 - s_v) Z_l Z_r`` in log
    space, where ``L_v`` is the pure-block evidence of the node's rows
    and ``s_v`` is the stop probability: by default the clipped mean
    cross similarity between the children; if ``stop_fn`` is given it is
    called as ``stop_fn(indices)``, ``stop_fn(indices, cross_sim)`` or
    ``stop_fn(indices, cross_sim, size)`` according to its arity (or it
    may be a mapping from subset mask / index tuple to a probability).

    Returns ``(log_Z, marginals[n, C], node_posteriors)`` where
    ``node_posteriors`` maps subset mask -> dict with ``indices``,
    ``size``, ``stop_prob``, ``log_pure``, ``log_Z``, ``gamma``
    (posterior stop probability ``s_v L_v / Z_v``), ``reach`` (top-down
    arrival probability) and ``block_weight = reach * gamma``.
    """
    u, sim, n = _check_group(unary, sim_matrix)
    C = u.shape[1]
    if n == 0:
        return 0.0, np.empty((0, C)), {}
    if n > C:
        raise ValueError("tree pure blocks are injective: need n <= C")
    if sim is None:
        logits = u - u.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        norms = np.linalg.norm(probs, axis=1, keepdims=True)
        Xn = probs / np.where(norms > 0, norms, 1.0)
        sim = np.clip(Xn @ Xn.T, 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)

    if theta is None:
        theta_norm = np.full(C, 1.0 / C)
    else:
        theta_norm = np.asarray(theta, dtype=np.float64)
        theta_norm = theta_norm / theta_norm.sum()
    with np.errstate(divide="ignore"):
        log_theta = np.log(theta_norm)

    nodes, root = _average_linkage_tree(sim)
    pure_cache = {}

    def pure_block(indices):
        key = tuple(indices)
        if key in pure_cache:
            return pure_cache[key]
        rows = u[list(indices)]
        if len(indices) == 1:
            lw = log_theta + rows[0]
            log_L = float(logsumexp(lw))
            marg = np.exp(lw - log_L)
        else:
            log_L, marg = author_subset_dp(rows, theta=theta)
        pure_cache[key] = (float(log_L), marg)
        return pure_cache[key]

    info = [None] * len(nodes)
    for vid, node in enumerate(nodes):
        log_L, _ = pure_block(node["indices"])
        if node["children"] is None:
            s_v, log_Z, gamma = 1.0, log_L, 1.0
        else:
            left, right = node["children"]
            s_v = _resolve_stop(stop_fn, node["indices"], node["cross"])
            log_s = math.log(s_v) if s_v > 0 else -math.inf
            log_1ms = math.log(1.0 - s_v) if s_v < 1 else -math.inf
            term_stop = log_s + log_L
            term_split = log_1ms + info[left]["log_Z"] + info[right]["log_Z"]
            log_Z = float(np.logaddexp(term_stop, term_split))
            gamma = float(np.exp(term_stop - log_Z)) if np.isfinite(log_Z) else 0.0
        info[vid] = {"log_pure": log_L, "log_Z": float(log_Z), "stop_prob": float(s_v),
                     "gamma": float(gamma), "reach": 0.0,
                     "indices": tuple(node["indices"])}
    info[root]["reach"] = 1.0
    marginals = np.zeros((n, C), dtype=np.float64)
    for vid in range(len(nodes) - 1, -1, -1):
        node = nodes[vid]
        if node["children"] is not None:
            child_reach = info[vid]["reach"] * (1.0 - info[vid]["gamma"])
            for ch in node["children"]:
                info[ch]["reach"] = float(child_reach)
        weight = info[vid]["reach"] * info[vid]["gamma"]
        if weight > 0:
            _, marg = pure_block(node["indices"])
            idx = list(node["indices"])
            marginals[idx] += weight * marg

    node_posteriors = {}
    for vid, node in enumerate(nodes):
        mask = 0
        for i in node["indices"]:
            mask |= 1 << int(i)
        node_posteriors[int(mask)] = {
            "indices": tuple(int(i) for i in node["indices"]),
            "size": len(node["indices"]),
            "stop_prob": info[vid]["stop_prob"],
            "log_pure": info[vid]["log_pure"],
            "log_Z": info[vid]["log_Z"],
            "gamma": info[vid]["gamma"],
            "reach": info[vid]["reach"],
            "block_weight": float(info[vid]["reach"] * info[vid]["gamma"]),
        }
    return float(info[root]["log_Z"]), marginals, node_posteriors


# ----------------------------------------------------------------------
# Capped average-linkage grouping for candidate construction
# ----------------------------------------------------------------------
def _capped_average_linkage(sim, cap, thr):
    n = sim.shape[0]
    if n == 0:
        return np.empty(0, dtype=int)
    affinity = np.array(sim, dtype=np.float64, copy=True)
    np.fill_diagonal(affinity, -np.inf)
    size = np.ones(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    groups = np.arange(n)
    while True:
        valid = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        scores = np.where(valid, affinity, -np.inf)
        i, j = divmod(int(np.argmax(scores)), n)
        if not np.isfinite(scores[i, j]) or scores[i, j] < thr:
            break
        updated = (size[i] * affinity[i] + size[j] * affinity[j]) / (size[i] + size[j])
        affinity[i], affinity[:, i] = updated, updated
        affinity[i, i] = -np.inf
        affinity[j], affinity[:, j] = -np.inf, -np.inf
        size[i] += size[j]
        alive[j] = False
        groups[groups == j] = i
    mapping = {}
    out = np.empty(n, dtype=int)
    for pos, rep in enumerate(groups):
        if rep not in mapping:
            mapping[rep] = len(mapping)
        out[pos] = mapping[rep]
    return out


def predict_groups_soft(embeddings, texts=None, cap=18, thr=0.70):
    """Capped average-linkage clustering -> ``(group_ids, sim_submatrices)``.

    Similarity is the cosine of ``embeddings`` (row-normalised); if
    ``embeddings`` is None and ``texts`` is given, TF-IDF cosine over the
    texts is used instead.  Merging stops when the best average linkage
    falls below ``thr`` or the combined group would exceed ``cap``.
    ``sim_submatrices[g]`` is the within-group similarity block
    (cosine clipped to [0, 1], diagonal 1) for group ``g``, in
    ``group_ids`` order of first appearance.
    """
    if embeddings is not None:
        X = np.asarray(embeddings, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("embeddings must be a 2-D array (n, d)")
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = X / np.where(norms > 0, norms, 1.0)
        sim = Xn @ Xn.T
    elif texts is not None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = list(texts)
        vec = TfidfVectorizer(sublinear_tf=True)
        feats = vec.fit_transform(texts)
        sim = (feats @ feats.T).toarray()
    else:
        raise ValueError("either embeddings or texts must be provided")
    sim = 0.5 * (sim + sim.T)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    group_ids = _capped_average_linkage(sim, int(cap), float(thr))
    submatrices = []
    for g in range(int(group_ids.max()) + 1 if group_ids.size else 0):
        idx = np.flatnonzero(group_ids == g)
        submatrices.append(sim[np.ix_(idx, idx)].copy())
    return group_ids, submatrices
