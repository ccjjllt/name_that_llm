"""Anti-overfit Kaggle 2xT4 submission for Name That LLM (offline).

Every fit uses prompt-grouped OOF on train.csv only. Valid
submission.parquet is atomically checkpointed after every stage under a
7.8h hard budget, so timeouts never lose the submission.

Stage 1 inlines the exact capped agglomerative clustering and reads the
manifest from the ntl-native-q8-multidepth-fivefold dataset only.
Stage 2 runs the public LoRA readers, offline ModernBERT-large and any
attached Dec-2026 nextgen readers (dual single_lp/lp readers enter the
Stage-A simplex via single_lp only; the group residual is a separate
prompt-grouped gated scalar in Stage 3b). The zero-train-exposure
Dec-2026 lexical readers (ntl-stylo-v3-dec2026, ntl-tfidf-idf-v4-dec2026)
run cleanly on CPU at the head of Stage 2 and enter the Stage-A simplex
via their aligned sibling oof_s1_oos.npz; every attached Stage-2-minus-
Stage-1 pair (q38r4, plus NextGen full-minus-stage15 under
NTLLM_PREFER_OOS=1) enters separately as a prompt-grouped cross-fitted
multi-model Fisher-orthogonal residual (Stage 3c). Stage 6 ATLAS and the
Stage-5b family-CLM + trajectory-CNN channels (plus one shared CPU
tagdiff-head channel when attached, +1 DOF) are then fused jointly in
one family-mass-preserving call when train OOF is available
(ATLAS-only checkpoint first; sequential 1-DOF scalars as fallback).
Stage 6s then adds sanpier's public class-tagged GPT4 LM (when its
assets are attached) as a 1-DOF GPT4 sub-family mass-preserving offset
on the post-ATLAS/CLM base, followed by Stage-6x XFam, Stage-6t 1-DOF
post-F2 length-temperature calibration, Stage-6k Kimi INT3 + layer-69
probe, and the Stage-7 DP decode.
Stage 4 uses only real public assets:
glm_stage.py/pbfeat.py with GLM-5.3 INT4, the ntl-segrun binary over the
Flash IQ3 segments (decoupled with GLM-5.3-only fallback), and our cols4
cnn3/cnn18 trajectory readers. Stage 6 is gated by
exact top-k=2 routing. Missing assets skip a stage (loud log).
"""
from __future__ import annotations

import argparse, inspect, json, math, os, re, shutil, struct, subprocess, sys, time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
LABELS = ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max")
C = len(LABELS)
IDX = {s: i for i, s in enumerate(LABELS)}
GLM_COLS = [IDX["glm-5.3"], IDX["glm-5.3-flash"]]
KIMI_COL = IDX["kimi-k3"]
FAM_ALL = {"Claude": list(range(5)), "Gemini": list(range(5, 9)),
           "GLM": GLM_COLS, "GPT": list(range(11, 16)),
           "Kimi": [16], "Qwen": [17]}
FAM_ATLAS = {k: FAM_ALL[k] for k in ("Claude", "Gemini", "GPT")}
T0 = time.time()
HARD_BUDGET_S = float(os.environ.get("NTLLM_HARD_BUDGET_S", 7.8 * 3600))
RESERVE_S = 180.0
RUN6A_WEIGHT = 0.18   # fixed shrinkage; run6a full OOF unavailable
LAM_ALPHA = 0.05      # simplex shrinkage to uniform
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path(".")
SCRATCH = WORK / "_ntllm_scratch"; OUT_PATH = WORK / "submission.parquet"
_INDEX: list[Path] | None = None
_SRC: Path | None = None
_BNB_DIR: Path | None = None

def kaggle_temp(name: str) -> Path:
    """Scratch dir under /kaggle/temp on Kaggle, else under SCRATCH."""
    base = Path("/kaggle/temp") if Path("/kaggle").exists() else SCRATCH
    return base / name

def log(tag: str, /, **kw) -> None:
    print(f"[{tag}] t={time.time()-T0:.0f}s "
          + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

def remaining_s() -> float:
    return HARD_BUDGET_S - (time.time() - T0)

def has_time(min_s: float) -> bool:
    return remaining_s() > min_s + RESERVE_S

def _kimi_is_attached() -> bool:
    if os.environ.get("NTLLM_SKIP_KIMI", "0") == "1":
        return False
    return (find_file("kimi_stage.py") is not None
            and any("kimi-k3-int3-t4" in str(p) for p in index_files()))

def _stage_reserve_s(env_key: str, default_with_kimi: float,
                     default_no_kimi: float) -> float:
    raw = os.environ.get(env_key, "").strip()
    if raw:
        return max(0.0, float(raw))
    if _kimi_is_attached() and HARD_BUDGET_S >= 18000.0:
        return float(default_with_kimi)
    return float(default_no_kimi)

def _transformers_major() -> int:
    try:
        import transformers
        m = re.match(r"(\d+)", str(getattr(transformers, "__version__", "0")))
        return int(m.group(1)) if m else 0
    except Exception:
        return 0

def index_files() -> list[Path]:
    global _INDEX
    if _INDEX is None:
        roots = [Path("/kaggle/input"), Path("data"), Path(".")]
        if os.environ.get("NTLLM_INPUT_ROOT"):
            roots.insert(0, Path(os.environ["NTLLM_INPUT_ROOT"]))
        seen, _INDEX = set(), []
        for root in roots:
            if root.exists():
                for p in root.rglob("*"):
                    if p.is_file() and str(p) not in seen:
                        seen.add(str(p)); _INDEX.append(p)
    return _INDEX

def find_file(name: str) -> Path | None:
    hits = [p for p in index_files() if p.name == name]
    return hits[0] if hits else None

def find_named(token: str, suffixes=(".npz", ".parquet")) -> list[Path]:
    t = token.lower()
    return [p for p in index_files()
            if t in p.name.lower() and p.suffix.lower() in suffixes]

def find_dir(name: str) -> Path | None:
    return next((p.parent for p in index_files() if p.parent.name == name), None)

def find_model_dir(tokens: Sequence[str]) -> Path | None:
    """config.json dir whose path contains every token as a bounded segment (best match).

    Uses non-alphanumeric boundaries so ``4b-base`` never matches ``14b-base``.
    """
    pats = [re.compile(rf"(?<![a-z0-9]){re.escape(t.lower())}(?![a-z0-9])") for t in tokens]
    best, best_n = None, -1
    for p in index_files():
        if p.name == "config.json":
            s = str(p.parent).lower()
            if all(pat.search(s) for pat in pats):
                n = len(pats)
                if n > best_n:
                    best, best_n = p.parent, n
    return best

def _capped_agglo(S, cap=18, thr=0.7):
    n = len(S)
    A = np.asarray(S, dtype=np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf
        A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab

def find_manifest() -> Path | None:
    """manifest.json inside an ntl-native-q8-multidepth-fivefold dir only."""
    hits = [p for p in index_files() if p.name == "manifest.json"
            and "ntl-native-q8-multidepth-fivefold" in str(p.parent).lower()]
    return hits[0] if hits else None

def find_ntllm_src() -> Path | None:
    global _SRC
    if _SRC is None:
        cands = [Path("/kaggle/temp/ntllm_src"), Path("/kaggle/temp/ntllm_pkg"),
                 Path("src").resolve(), Path(__file__).resolve().parent.parent]
        cands += [p.parent.parent for p in index_files()
                  if p.name == "__init__.py" and p.parent.name == "ntllm"]
        _SRC = next((c for c in cands
                     if (c / "ntllm" / "offset_fusion.py").exists()), None)
    return _SRC
def ntllm_imports() -> dict:
    src = find_ntllm_src()
    if src is not None and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ntllm.offset_fusion import (  # noqa: E402
        apply_family_mass_preserving_offset, apply_group_residual_gate,
        apply_hierarchical_cnn_gbw, apply_offset_stage,
        apply_simplex_global_temp, combine_three_branches, family_topk_mask,
        fit_family_mass_preserving_offset, fit_group_residual_gate,
        fit_hierarchical_cnn_gbw, fit_offset_stage, fit_simplex_global_temp,
        apply_orthogonal_stage2_residual, crossfit_orthogonal_stage2_residual,
        fit_orthogonal_stage2_residual,
        fit_multi_orthogonal_stage2_residual,
        crossfit_multi_orthogonal_stage2_residual,
        apply_multi_orthogonal_stage2_residual,
        fit_joint_family_experts,
        crossfit_joint_family_experts, apply_joint_family_experts)
    try:
        from ntllm.offset_fusion import (  # noqa: F401, E402
            apply_binary_branch_offset, binary_branch_route_mask,
            crossfit_binary_branch_offset)
    except Exception:
        apply_binary_branch_offset = binary_branch_route_mask = crossfit_binary_branch_offset = None  # noqa: F841
    try:
        from ntllm.offset_fusion import (  # noqa: F401, E402
            apply_xfam_atlas18, crossfit_xfam_atlas18)
    except Exception:
        apply_xfam_atlas18 = crossfit_xfam_atlas18 = None  # noqa: F841
    from ntllm.trajectory_reader import (  # noqa: E402
        build_pair_channels, load_glm_cols4_tsv_pair, load_reader,
        multiclass_channels_from_clm, predict_logprobs)
    try:
        from ntllm.trajectory_reader import predict_clm_tagdiff_head  # noqa: F401, E402
    except Exception:
        predict_clm_tagdiff_head = None  # noqa: F841
    try:
        from ntllm.trajectory_reader import predict_joint_clm_tagdiff_head  # noqa: F401, E402
    except Exception:
        predict_joint_clm_tagdiff_head = None  # noqa: F841
    from ntllm.injective_dp import em_injective_ba_decode  # noqa: E402
    try:
        from ntllm.injective_dp import soft_em_injective_ba_decode  # noqa: E402
    except Exception:
        soft_em_injective_ba_decode = None  # noqa: F841
    return locals()

_TORCHAO_GUARD_SRC = '''"""Auto-loaded via PYTHONPATH to block broken Kaggle torchao 0.10.0 (<0.16.0) in peft."""
import importlib.metadata as _im
import importlib.util as _iu

_orig_find_spec = _iu.find_spec
def _guard_find_spec(name, package=None):
    if name == "torchao" or (isinstance(name, str) and name.startswith("torchao.")):
        return None
    return _orig_find_spec(name, package)
_iu.find_spec = _guard_find_spec

_orig_version = _im.version
def _guard_version(dist_name):
    if dist_name == "torchao":
        raise _im.PackageNotFoundError("torchao")
    return _orig_version(dist_name)
_im.version = _guard_version
'''


def prep_bnb() -> Path | None:
    """Install offline bitsandbytes wheel + torchao-0.10 peft guard; prepend to sys.path/PYTHONPATH."""
    global _BNB_DIR
    if _BNB_DIR is not None:
        return _BNB_DIR
    target = kaggle_temp("py_bnb")
    target.mkdir(parents=True, exist_ok=True)
    # Always write sitecustomize.py so every child subprocess (infer_lora.py,
    # infer_nextgen_reader.py, etc.) ignores incompatible torchao 0.10.0 in peft.
    try:
        sc = target / "sitecustomize.py"
        if not sc.exists():
            sc.write_text(_TORCHAO_GUARD_SRC)
        exec(compile(_TORCHAO_GUARD_SRC, str(sc), "exec"), {})
    except Exception as exc:
        log("bnb", status="torchao-guard-failed", err=repr(exc)[:120])
    wheel = next((p for p in find_named("bitsandbytes", (".whl",))), None)
    if wheel is None:
        log("bnb", status="wheel-not-found")
    elif not (target / "bitsandbytes").exists():
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                                "--target", str(target), str(wheel)],
                               capture_output=True, text=True, timeout=900)
            log("bnb", wheel=wheel.name, rc=r.returncode,
                tail=((r.stdout or "") + (r.stderr or "")).replace("\n", " ")[-160:])
        except Exception as exc:
            log("bnb", status="install-failed", err=repr(exc)[:140])
    _BNB_DIR = target
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    return _BNB_DIR

def base_for(*token_sets: Sequence[str]) -> Path | None:
    """First matching base-model dir that is not an embedding model."""
    for toks in token_sets:
        d = find_model_dir(list(toks))
        if d is not None and "embedding" not in str(d).lower():
            return d
    return None

def to_logprobs(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.min() >= -1e-12 and a.max() <= 1.0 + 1e-9 and \
            np.allclose(a.sum(axis=1), 1.0, atol=1e-5):
        return np.log(np.clip(a, 1e-300, None))
    z = a - a.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def centered(lp: np.ndarray) -> np.ndarray:
    return lp - lp.mean(axis=1, keepdims=True)

def _load_npz(path: Path):
    """Open .npz safely: supports unicode and object-dtype string id/label arrays."""
    return np.load(Path(path), allow_pickle=True)


def load_raw(path: Path):
    """(arr, ids|None, cols|None) from a .npz/.parquet score file."""
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        cols = [c[6:] for c in df.columns if c.startswith("prob__")]
        if not cols:
            return None, None, None
        arr = df[[f"prob__{c}" for c in cols]].to_numpy(np.float64)
        ids = df["id"].astype(str).tolist() if "id" in df else None
        return arr, ids, cols
    with _load_npz(path) as z:
        key = next((k for k in ("lp", "logprobs", "oof_logprobs", "logits",
                                "probs", "p", "scores") if k in z.files), None)
        if key is None:
            return None, None, None
        arr = np.asarray(z[key], dtype=np.float64)
        ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
        cols = None
        for k in ("label_names", "classes", "labels", "label_names_"):
            if k in z.files:
                cand = [str(x) for x in z[k].tolist()]
                if len(cand) == C and set(cand) == set(LABELS):
                    cols = cand
                    break
    return arr, ids, cols

def _permute18(arr, ids, cols, target_ids: list[str]) -> np.ndarray | None:
    """[N,18] scores -> log-probs in LABELS order, rows reordered to target_ids."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != C or not np.isfinite(arr).all():
        return None
    if cols is not None and len(cols) == C and set(cols) == set(LABELS) and list(cols) != list(LABELS):
        arr = arr[:, [cols.index(s) for s in LABELS]]
    if ids is None:
        if arr.shape[0] != len(target_ids):
            return None
    else:
        pos = {v: i for i, v in enumerate(ids)}
        if any(t not in pos for t in target_ids):
            return None
        arr = arr[[pos[t] for t in target_ids]]
    return to_logprobs(arr)

def align_scores(path: Path | None, target_ids: list[str]) -> np.ndarray | None:
    """18-way log-probs permuted to LABELS and reordered to target_ids."""
    if path is None or not Path(path).exists():
        return None
    try:
        arr, ids, cols = load_raw(Path(path))
    except Exception as exc:
        log("align", file=Path(path).name, err=repr(exc)[:100]); return None
    if arr is None:
        return None
    return _permute18(arr, ids, cols, target_ids)

def _align_dual_scores(path: Path | None, target_ids: list[str]):
    """(lp18, single_lp18|None) from a NextGen .npz carrying both keys."""
    if path is None or not Path(path).exists():
        return None, None
    try:
        with _load_npz(path) as z:
            ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
            cols = None
            for k in ("label_names", "labels", "classes", "label_names_"):
                if k in z.files:
                    try:
                        cols = [str(x) for x in z[k].tolist()]
                    except Exception:
                        cols = None
                    break
            lp_arr = np.asarray(z["lp"], dtype=np.float64) if "lp" in z.files else None
            if "single_lp" in z.files:
                sg_arr = np.asarray(z["single_lp"], dtype=np.float64)
            elif "single_logits" in z.files:
                # New train_nextgen_reader.py output; _permute18 log-softmaxes it.
                sg_arr = np.asarray(z["single_logits"], dtype=np.float64)
            else:
                sg_arr = None
    except Exception as exc:
        log("align-dual", file=Path(path).name, err=repr(exc)[:100]); return None, None
    lp = _permute18(lp_arr, ids, cols, target_ids) if lp_arr is not None else None
    sg = _permute18(sg_arr, ids, cols, target_ids) if sg_arr is not None else None
    return lp, sg

def _align_embeds(path: Path | None, target_ids: list[str],
                  key: str = "embeds") -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read 2D float64 embeddings from .npz, aligned strictly by ids to target_ids.

    Tries ``allow_pickle=False`` first and falls back to ``allow_pickle=True``
    only for legacy object-dtype ``ids`` arrays (e.g. ``oof_mb_s1.npz``).
    Missing, non-finite, or zero-norm (<= 1e-6, e.g. deadline-unscored) rows
    get ``finite_mask[i] = False`` and zero vectors without crashing.
    """
    if path is None or not Path(path).is_file():
        return None, None
    p = Path(path)

    def _read(allow_pickle: bool):
        with np.load(p, allow_pickle=allow_pickle) as z:
            ek = key if key in z.files else (
                "embeds" if "embeds" in z.files else (
                    "emb_fp16" if "emb_fp16" in z.files else None))
            if ek is None:
                return None, None
            arr = np.asarray(z[ek], dtype=np.float64)
            ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
            return arr, ids

    try:
        try:
            arr, ids = _read(False)
        except ValueError:
            arr, ids = _read(True)
    except Exception as exc:
        log("align-embeds", file=p.name, err=repr(exc)[:120])
        return None, None
    if arr is None or arr.ndim != 2 or int(arr.shape[1]) <= 0:
        return None, None
    n_tgt = len(target_ids)
    dim = int(arr.shape[1])
    E = np.zeros((n_tgt, dim), dtype=np.float64)
    ok = np.zeros(n_tgt, dtype=bool)
    if ids is None:
        if int(arr.shape[0]) != n_tgt:
            return None, None
        fin = np.isfinite(arr).all(axis=1)
        norms = np.zeros(n_tgt, dtype=np.float64)
        if fin.any():
            norms[fin] = np.linalg.norm(arr[fin], axis=1)
        good = fin & (norms > 1e-6)
        if good.any():
            E[good] = arr[good]
            ok[good] = True
        return E, ok
    if len(ids) != int(arr.shape[0]):
        return None, None
    pos = {tid: i for i, tid in enumerate(ids)}
    hit_t: list[int] = []
    hit_s: list[int] = []
    for j, tid in enumerate(target_ids):
        idx = pos.get(str(tid))
        if idx is not None:
            hit_t.append(j)
            hit_s.append(idx)
    if hit_t:
        sub = arr[np.asarray(hit_s, dtype=np.int64)]
        fin = np.isfinite(sub).all(axis=1)
        norms = np.zeros(sub.shape[0], dtype=np.float64)
        if fin.any():
            norms[fin] = np.linalg.norm(sub[fin], axis=1)
        good = fin & (norms > 1e-6)
        if good.any():
            t_arr = np.asarray(hit_t, dtype=np.int64)[good]
            E[t_arr] = sub[good]
            ok[t_arr] = True
    return E, ok

def _lse(a: np.ndarray, axis: int = 1) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def _balanced_nll(lp: np.ndarray, y) -> float:
    """Class-balanced mean NLL (weights sum to n, as in offset_fusion)."""
    codes = np.asarray(y, dtype=np.int64).ravel()
    n = codes.size
    counts = np.bincount(codes, minlength=C).astype(np.float64)
    present = int((counts > 0).sum())
    if n == 0 or present == 0:
        return float("inf")
    w = n / (present * counts[codes])
    return float(-(w * lp[np.arange(n), codes]).sum() / w.sum())

def write_submission(test_ids: list[str], lp: np.ndarray, stage: str) -> None:
    lp = np.asarray(lp, dtype=np.float64)
    assert lp.shape == (len(test_ids), C), f"{stage}: shape {lp.shape}"
    assert np.isfinite(lp).all(), f"{stage}: non-finite"
    df = pd.DataFrame({"id": test_ids, "model": [LABELS[int(j)] for j in lp.argmax(1)]})
    assert list(df.columns) == ["id", "model"] and len(df) == len(test_ids)
    assert df["model"].isin(LABELS).all() and not df.isna().any().any()
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, OUT_PATH)
    log("checkpoint", stage=stage, rows=len(df), out=str(OUT_PATH))

def run_cmd(cmd: list[str], expect, cap_s: float, env_extra: dict | None = None) -> bool:
    """Run one exact verified command; success = expected outputs exist."""
    env = dict(os.environ)
    paths = [str(_BNB_DIR)] if _BNB_DIR else []
    src = find_ntllm_src()
    if src is not None:
        paths.append(str(src))
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths) + os.pathsep + env.get("PYTHONPATH", "")
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    script = cmd[2] if len(cmd) > 2 and cmd[1] == "-u" else (cmd[1] if len(cmd) > 1 else cmd[0])
    timeout = min(remaining_s() - RESERVE_S, cap_s)
    if timeout <= 30:
        log("run", script=Path(script).name, status="budget-skip"); return False
    try:
        r = subprocess.run(cmd, timeout=timeout, env=env, capture_output=True, text=True)
        rc, tail = r.returncode, ((r.stdout or "") + (r.stderr or ""))
    except subprocess.TimeoutExpired as exc:
        out_s = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or ""))
        err_s = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or ""))
        t_tail = (out_s + "\n" + err_s).replace("\n", " ")[-300:]
        log("run", script=Path(script).name, err=f"TimeoutExpired({round(timeout)}s)", tail=t_tail); return False
    except Exception as exc:
        log("run", script=Path(script).name, err=repr(exc)[:140]); return False
    ok = any(Path(e).exists() and Path(e).stat().st_size > 0 for e in expect)
    log("run", script=Path(script).name, rc=rc, ok=ok, tail=tail.replace("\n", " ")[-140:])
    return bool(ok and rc == 0)

def load_lp_npy(path: Path | None, n_rows: int) -> np.ndarray | None:
    """Load an [N, 18] .npy score file (rows in test.csv order) as log-probs."""
    if path is None or not Path(path).exists(): return None
    try:
        arr = np.load(path).astype(np.float64)
    except Exception as exc:
        log("load_lp", file=Path(path).name, err=repr(exc)[:100]); return None
    if arr.ndim != 2 or not np.isfinite(arr).all(): return None
    if arr.shape == (C, n_rows) and n_rows != C:
        arr = arr.T
    if arr.shape != (n_rows, C): return None
    return to_logprobs(arr)

def _balanced_chunks(ordered: list[int]) -> list[list[int]]:
    """Balanced <=4 chunks: sizes differ by at most one row."""
    s = len(ordered)
    if s <= 4:
        return [list(ordered)] if s else []
    n_chunks = -(-s // 4)
    base, rem = divmod(s, n_chunks)
    out, start = [], 0
    for c in range(n_chunks):
        take = base + (1 if c < rem else 0)
        out.append(ordered[start:start + take]); start += take
    return out

_QWEN_EMB_WORKER_SRC = r"""import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--tok_budget", type=int, default=8192)
    p.add_argument("--mem_frac", type=float, default=0.88)
    a = p.parse_args()
    started = time.time()
    frame = pd.read_csv(a.query, dtype={"id": str})
    texts = frame.text.fillna("").astype(str).tolist()
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    auto = tok("hello")["input_ids"]
    plain = tok("hello", add_special_tokens=False)["input_ids"]
    eos = auto[-1] if (len(auto) > len(plain) and auto[-1] != plain[-1]) else (
        tok.eos_token_id if tok.eos_token_id is not None else 151643)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    gpus = torch.cuda.device_count()
    assert gpus >= 1, "CUDA GPU required for Qwen3-Embedding-8B"
    max_memory = {i: f"{int(torch.cuda.get_device_properties(i).total_memory * a.mem_frac / 2**30)}GiB"
                  for i in range(gpus)}
    try:
        model = AutoModel.from_pretrained(
            a.base, local_files_only=True, dtype=torch.float16,
            device_map="auto", max_memory=max_memory).eval()
    except TypeError:
        model = AutoModel.from_pretrained(
            a.base, local_files_only=True, torch_dtype=torch.float16,
            device_map="auto", max_memory=max_memory).eval()
    first = next(model.parameters()).device
    ids = []
    for t in texts:
        x = tok(t, truncation=True, max_length=a.max_len - 1)["input_ids"]
        ids.append(x if (x and x[-1] == eos) else x + [eos])
    order = np.argsort([len(x) for x in ids], kind="stable")
    hdim = int(getattr(model.config, "hidden_size", 0)
               or model.config.get_text_config().hidden_size)
    emb = np.zeros((len(texts), hdim), np.float16)
    budget, done, ooms = a.tok_budget, 0, 0
    with torch.inference_mode():
        while done < len(order):
            end = done + 1
            while end < len(order) and (end - done + 1) * len(ids[order[end]]) <= budget:
                end += 1
            idx = order[done:end]
            try:
                width = max(len(ids[i]) for i in idx)
                inp = torch.full((len(idx), width), pad, dtype=torch.long)
                att = torch.zeros((len(idx), width), dtype=torch.long)
                for r, i in enumerate(idx):
                    inp[r, :len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
                    att[r, :len(ids[i])] = 1
                hidden = model(input_ids=inp.to(first), attention_mask=att.to(first),
                               use_cache=False).last_hidden_state
                vec = hidden[torch.arange(len(idx), device=hidden.device),
                             (att.sum(1) - 1).to(hidden.device)].float()
                emb[idx] = torch.nn.functional.normalize(vec, dim=-1).cpu().numpy().astype(np.float16)
                del hidden, vec, inp, att
                done = end
            except torch.cuda.OutOfMemoryError:
                if len(idx) == 1:
                    raise
                torch.cuda.empty_cache()
                ooms += 1
                budget = max(len(ids[order[done]]), budget // 2)
                print(f"qwen_emb_worker: OOM, token budget -> {budget}", flush=True)
    assert np.isfinite(emb).all()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out, emb)
    print(f"qwen_emb_worker: {len(texts)} rows, dim {emb.shape[1]}, {ooms} OOM retries, {time.time() - started:.0f}s", flush=True)

if __name__ == "__main__":
    main()
"""


def _ids_sha256(ids: Sequence[str]) -> str:
    """Short order-sensitive SHA-256 digest over a sequence of string IDs."""
    import hashlib
    h = hashlib.sha256()
    for tid in ids:
        h.update(str(tid).encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def _validate_emb_array(E: np.ndarray, expected_n: int,
                        expected_dim: int | None = None,
                        chunk: int = 512) -> tuple[bool, str]:
    """Validate embedding matrix shape, finiteness, and positive norms in chunks."""
    if getattr(E, "ndim", 0) != 2:
        return False, f"ndim={getattr(E, 'ndim', None)}"
    if int(E.shape[0]) != int(expected_n):
        return False, f"rows={E.shape[0]}!=expected={expected_n}"
    if int(E.shape[1]) <= 0:
        return False, f"dim={E.shape[1]}"
    if expected_dim is not None and int(E.shape[1]) != int(expected_dim):
        return False, f"dim={E.shape[1]}!=expected={expected_dim}"
    for s in range(0, int(expected_n), chunk):
        e = min(int(expected_n), s + chunk)
        blk = np.asarray(E[s:e], dtype=np.float32)
        if not np.isfinite(blk).all():
            return False, "non-finite"
        if not (np.linalg.norm(blk, axis=1) > 1e-6).all():
            return False, "zero-norm"
    return True, "ok"


def stage1_groups(test_csv: Path, test_ids: list[str]) -> pd.DataFrame | None:
    """Qwen3-Embedding-8B blind clustering; writes groups.json + mates.json.

    Uses ``qwen_groups.py`` when the optional ``ntl-native-q8-multidepth-fivefold``
    manifest is attached, and otherwise runs our self-contained direct
    ``Qwen3-Embedding-8B`` subprocess worker (exact same FP16 EOS-pooled
    L2-normalized embeddings, zero manifest dependency).

    The returned frame carries ``group_id`` (balanced <=4 chunks for GPU group
    readers), ``cluster_id`` (unchunked capped-agglomerative clusters cap=18,
    thr=0.7 for Stage-7 Soft-DP), and ``cluster_cohesion`` (mean off-diagonal
    cosine similarity per cluster).
    """
    cached = SCRATCH / "test_groups.csv"
    meta_p = SCRATCH / "test_groups.meta.json"
    emb_cache = SCRATCH / "qwen3_emb_test.npy"
    emb_meta_p = SCRATCH / "qwen3_emb_test.meta.json"
    workdir = kaggle_temp("qgroups")
    emb_out = workdir / "group_emb.npy"
    emb = find_model_dir(["embedding", "8b"]) or find_model_dir(["embedding"])
    script = find_file("qwen_groups.py")
    manifest = find_manifest()  # optional; direct emb worker runs cleanly when None
    force_direct_emb = os.environ.get("NTLLM_FORCE_DIRECT_EMB", "1") == "1"
    use_manifest_worker = (not force_direct_emb) and (script is not None and manifest is not None)
    emb_mode = "qwen_groups_manifest" if use_manifest_worker else "direct_qwen_emb_8b"
    import hashlib
    cache_sig: str | None = None
    ids_csv_ok = False
    ids_sig = _ids_sha256(test_ids)
    try:
        _sig_h = hashlib.sha256()
        _f_chk = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        _csv_ids = _f_chk["id"].astype(str).tolist()
        ids_csv_ok = (_csv_ids == test_ids and len(set(test_ids)) == len(test_ids))
        _tmap = dict(zip(_csv_ids, _f_chk["text"].astype(str)))
        for _tid in test_ids:
            _sig_h.update(_tid.encode("utf-8", "ignore"))
            _sig_h.update(b"\x00")
            _sig_h.update(_tmap.get(_tid, "").encode("utf-8", "ignore"))
            _sig_h.update(b"\x01")
        _sig_h.update(f"|{emb_mode}|{emb}|cap18|thr0.7".encode("utf-8", "ignore"))
        cache_sig = _sig_h.hexdigest()[:24]
    except Exception:
        cache_sig = None
    if (cache_sig is not None and ids_csv_ok and cached.exists() and meta_p.exists()
            and (WORK / "groups.json").exists() and (WORK / "mates.json").exists()
            and emb_cache.exists() and emb_meta_p.exists()):
        try:
            meta_obj = json.loads(meta_p.read_text())
            emb_meta = json.loads(emb_meta_p.read_text())
            meta_ok = (meta_obj.get("sig") == cache_sig and meta_obj.get("mode") == emb_mode)
            emb_dim = int(emb_meta.get("dim", 0))
            emb_meta_ok = (
                emb_meta.get("sig") == cache_sig
                and int(emb_meta.get("n", -1)) == len(test_ids)
                and emb_dim > 0
                and emb_meta.get("ids_sha256") == ids_sig
            )
            g = pd.read_csv(cached, dtype={"id": str})
            e_hdr = np.load(emb_cache, mmap_mode="r")
            e_ok, _ = _validate_emb_array(e_hdr, len(test_ids), expected_dim=emb_dim)
            if (meta_ok and emb_meta_ok and e_ok and "group_id" in g
                    and "cluster_id" in g and len(g) == len(test_ids)
                    and set(g["id"]) == set(test_ids)):
                return g
        except Exception:
            pass
    # Invalidate stale cache artifacts (including group_emb.npy and qwen3_emb_test.*)
    # before recomputing so downstream never reads stale files on failure.
    for _stale in (
        cached, meta_p, WORK / "groups.json", WORK / "mates.json",
        emb_cache, emb_meta_p, emb_out,
        SCRATCH / "qwen3_emb_test.tmp.npy", emb_meta_p.with_suffix(".json.tmp"),
    ):
        try:
            if _stale.exists():
                _stale.unlink()
        except OSError:
            pass
    if emb is None:
        log("stage1", status="skipped-no-emb-model", script=bool(script),
            emb=False, manifest=bool(manifest))
        return None
    SCRATCH.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    use_soup50 = os.environ.get("NTLLM_USE_SOUP50_GROUPS", "0") == "1"
    soup_adapter = None
    if use_soup50:
        try:
            from ntllm import bicl_stage as _BS
            if os.environ.get("NTLLM_OWN_EMB_ONLY", "0") == "1":
                soup_adapter = _BS.find_input_file("adapter_model.safetensors", must_have=("ntl-own-prompt-emb-q8",))
            else:
                soup_adapter = (
                    _BS.find_input_file("adapter_model.safetensors", must_have=("ntl-own-prompt-emb-q8",))
                    if os.environ.get("NTLLM_PREFER_OWN_EMB", "0") == "1"
                    else None
                ) or _BS.find_input_file("adapter_model.safetensors", must_have=("prompt_emb_q8_soup50",))
        except Exception:
            soup_adapter = None
    if use_soup50 and soup_adapter is not None:
        try:
            from ntllm import bicl_stage as _BS
            res_emb = _BS.extract_base_and_soup50_embeddings(
                test_csv, workdir / "soup50_emb", base_dir=emb, adapter_file=soup_adapter,
            )
            E = np.asarray(res_emb["base_eos_fp16"], dtype=np.float64)
            E_soup = np.asarray(res_emb["soup50_mean_fp16"], dtype=np.float32)
            if E_soup.ndim != 2 or E_soup.shape[0] != len(test_ids) or not np.isfinite(E_soup).all():
                raise ValueError(f"bad E_soup shape/finiteness: {E_soup.shape}")
            if not np.isfinite(E).all():
                raise ValueError(f"bad E_base finiteness: {E.shape}")
            E_base_f32 = E.astype(np.float32)
            S_soup = E_soup @ E_soup.T
            S_hyb75 = 0.75 * S_soup + 0.25 * (E_base_f32 @ E_base_f32.T)
            del S_soup
            thr_s = float(os.environ.get("NTLLM_SOUP50_THR", "0.625"))
            thr_me = float(os.environ.get("NTLLM_HYB75_ME_THR", "0.78"))
            me_floor = float(os.environ.get("NTLLM_HYB75_ME_FLOOR", "0.62"))
            g_hyb75 = _BS.capped_agglo(S_hyb75, cap=18, thr=thr_s)
            g_hyb75_me = _BS.capped_agglo(S_hyb75, cap=18, thr=thr_me, min_edge=me_floor)
            del S_hyb75
            np.save(SCRATCH / "soup50_emb_test.npy", E_soup.astype(np.float16))
            np.save(SCRATCH / "hyb75_groups.npy", g_hyb75.astype(np.int64))
            np.save(SCRATCH / "hyb75_me_groups.npy", g_hyb75_me.astype(np.int64))
            (SCRATCH / "hyb75_groups.meta.json").write_text(json.dumps({
                "n": len(test_ids), "ids_sha256": ids_sig,
                "thr_raw": thr_s, "thr_me": thr_me, "me_floor": me_floor,
            }))
            emb_mode = "soup50_hyb75_dual"
            log("stage1", status="soup50-hyb75-ok",
                n_cl_hyb75=int(len(np.unique(g_hyb75))),
                n_cl_hyb75_me=int(len(np.unique(g_hyb75_me))),
                thr_raw=thr_s, thr_me=thr_me, me_floor=me_floor)
        except Exception as exc:
            log("stage1", status="soup50-failed-fallback-base", err=repr(exc)[:160])
            soup_adapter = None
    if not (use_soup50 and soup_adapter is not None):
        if use_manifest_worker:
            cmd = [sys.executable, "-u", str(script), "--base", str(emb),
                   "--assets", str(manifest.parent), "--query", str(test_csv),
                   "--out", str(emb_out), "--work", str(workdir)]
            emb_mode = "qwen_groups_manifest"
        else:
            direct_script = workdir / "qwen_emb_worker.py"
            direct_script.write_text(_QWEN_EMB_WORKER_SRC)
            cmd = [sys.executable, "-u", str(direct_script), "--base", str(emb),
                   "--query", str(test_csv), "--out", str(emb_out)]
            emb_mode = "direct_qwen_emb_8b"
        if not run_cmd(cmd, [emb_out], cap_s=3600):
            log("stage1", status="skipped-run-failed", mode=emb_mode); return None
        E = np.load(emb_out).astype(np.float64)
    if E.ndim != 2 or E.shape[0] != len(test_ids) or E.shape[1] <= 0:
        log("stage1", status="bad-emb-shape", shape=E.shape); return None
    if not np.isfinite(E).all():
        log("stage1", status="bad-emb-nonfinite", shape=E.shape); return None
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    if not (norms > 1e-6).all():
        log("stage1", status="bad-emb-zero-norm", min_norm=float(norms.min())); return None
    En = E / norms
    if ids_csv_ok:
        tmp_emb = SCRATCH / "qwen3_emb_test.tmp.npy"
        tmp_emb_meta = emb_meta_p.with_suffix(".json.tmp")
        try:
            En_f16 = En.astype(np.float16)
            f16_ok, f16_reason = _validate_emb_array(
                En_f16, len(test_ids), expected_dim=int(En.shape[1]))
            if not f16_ok:
                raise ValueError(f"fp16-emb-invalid:{f16_reason}")
            np.save(tmp_emb, En_f16)
            os.replace(tmp_emb, emb_cache)
            tmp_emb_meta.write_text(json.dumps({
                "sig": cache_sig,
                "n": len(test_ids),
                "dim": int(En.shape[1]),
                "ids_sha256": ids_sig,
            }))
            os.replace(tmp_emb_meta, emb_meta_p)
        except Exception as exc:
            for _bad in (tmp_emb, tmp_emb_meta, emb_cache, emb_meta_p):
                try:
                    if _bad.exists():
                        _bad.unlink()
                except OSError:
                    pass
            log("stage1", status="emb-cache-save-failed", path=str(emb_cache),
                err=repr(exc)[:160])
    else:
        log("stage1", status="emb-cache-skipped-id-mismatch", n_test=len(test_ids))
    S = En @ En.T
    if use_soup50 and soup_adapter is None:
        try:
            from ntllm import bicl_stage as _BS
            # Calibrated raw base-embedding thresholds (0.72/0.58 -> ARI 0.920 vs shattered 0.798 at 0.78/0.62)
            thr_me_fb = float(os.environ.get("NTLLM_BASE_ME_THR", "0.72"))
            me_floor_fb = float(os.environ.get("NTLLM_BASE_ME_FLOOR", "0.58"))
            g_base_me = _BS.capped_agglo(S.astype(np.float32), cap=18, thr=thr_me_fb, min_edge=me_floor_fb)
            np.save(SCRATCH / "hyb75_me_groups.npy", g_base_me.astype(np.int64))
            (SCRATCH / "hyb75_groups.meta.json").write_text(json.dumps({
                "n": len(test_ids), "ids_sha256": ids_sig,
                "mode": "base_only_me_fallback", "thr_me": thr_me_fb, "me_floor": me_floor_fb,
            }))
            lab = g_base_me
            log("stage1", status="base-only-me-fallback-ok",
                n_cl_base_me=int(len(np.unique(g_base_me))), thr_me=thr_me_fb, me_floor=me_floor_fb)
        except Exception as exc_fb:
            log("stage1", status="base-only-me-fallback-err", err=repr(exc_fb)[:140])
            lab = _capped_agglo(S, cap=18, thr=0.7)
    else:
        lab = _capped_agglo(S, cap=18, thr=0.7)
    clusters: dict[int, list[int]] = {}
    for i, v in enumerate(np.asarray(lab).tolist()):
        clusters.setdefault(int(v), []).append(i)
    cluster_list = sorted(clusters.values(), key=lambda g: g[0])
    cluster_ids = cluster_list
    cluster_coh: dict[int, float] = {}
    for ki, cl in enumerate(cluster_ids):
        if len(cl) < 2:
            cluster_coh[ki] = 0.0
        else:
            sub_s = S[np.ix_(cl, cl)]
            cluster_coh[ki] = float((sub_s.sum() - len(cl)) / (len(cl) * (len(cl) - 1)))
    test_groups_chunked: list[list[int]] = []
    for cl in cluster_list:
        if 2 <= len(cl) <= 18:
            sub = S[np.ix_(cl, cl)]
            seed_pos = int(np.argmax(sub.mean(axis=1)))
            seed = cl[seed_pos]
            ordered = [seed] + sorted((j for j in cl if j != seed),
                                       key=lambda j: -float(S[seed, j]))
            test_groups_chunked.extend(_balanced_chunks(ordered))
        else:
            test_groups_chunked.extend([[i] for i in cl])
    (WORK / "groups.json").write_text(json.dumps(
        [[int(i) for i in ch] for ch in test_groups_chunked]))
    mates: list[list[int]] = []
    for i in range(len(test_ids)):
        o = sorted((j for j in clusters[int(np.asarray(lab)[i])] if j != i),
                   key=lambda j: -float(S[i, j]))
        if 1 <= len(o) <= 17:
            mates.append([int(j) for j in o[:3]][::-1])
        else:
            mates.append([])
    (WORK / "mates.json").write_text(json.dumps(mates))
    cluster_of = {i: ki for ki, cl in enumerate(cluster_ids) for i in cl}
    rows = [{"id": test_ids[i], "group_id": f"g{ci}",
             "cluster_id": f"c{cluster_of[i]}",
             "cluster_cohesion": round(cluster_coh[cluster_of[i]], 5)}
            for ci, ch in enumerate(test_groups_chunked) for i in ch]
    g = pd.DataFrame(rows, columns=["id", "group_id", "cluster_id", "cluster_cohesion"])
    g.to_csv(cached, index=False)
    if cache_sig is not None:
        try:
            _tmp_meta = meta_p.with_suffix(".json.tmp")
            _tmp_meta.write_text(json.dumps({"sig": cache_sig, "mode": emb_mode, "n": len(test_ids)}))
            _tmp_meta.replace(meta_p)
        except Exception:
            pass
    n_ge3 = sum(1 for cl in cluster_ids if len(cl) >= 3)
    rows_ge3 = sum(len(cl) for cl in cluster_ids if len(cl) >= 3)
    log("stage1", status="ok", mode=emb_mode, force_direct=force_direct_emb,
        clusters=len(cluster_ids),
        clusters_ge3=n_ge3, rows_ge3=rows_ge3,
        chunks=len(test_groups_chunked),
        max_cluster_size=max((len(cl) for cl in cluster_ids), default=0),
        groups_json=str(WORK / "groups.json"), mates_json=str(WORK / "mates.json"))
    return g

READERS = [  # name, state file, base token sets, script, OOF token
    ("q14_seth", "q14_seth__full.pt", (["14b-base"], ["qwen-3", "14b"], ["14b"]), "infer_lora.py", "q14_seth"),
    ("q14_gfls1", "q14_gfls1__full.pt", (["14b-base"], ["qwen-3", "14b"], ["14b"]), "infer_lora.py", "q14_gfl"),
    ("q25_v5e2s1", "q25_v5e2s1__full.pt", (["qwen2.5", "14b"], ["qwen2-5", "14b"]), "infer_lora.py", "q25_v5e2"),
    ("q8_mixs1", "q8_mixs1__full.pt", (["8b-base"], ["qwen-3", "8b"], ["8b"]), "infer_lora.py", "q8_mix"),
]

def reader_args_json(name: str) -> Path | None:
    hit = find_file(f"{name}__args.json")
    if hit: return hit
    for p in find_named(name, (".json",)):
        if "args" in p.name.lower(): return p
    return None

def infer_lora_one(name, script_name, state_name, base, test_csv, test_ids, args_name=None):
    """Exact: python -u <script> --one '<json>' <test_csv> 0 -> lp_{name}.npy."""
    script, state, args = find_file(script_name), find_file(state_name), reader_args_json(args_name or name)
    if script is None or state is None or args is None or base is None:
        log("stage2", reader=name, status="missing-asset", script=bool(script),
            state=bool(state), args=bool(args), base=bool(base)); return None
    out = WORK / f"lp_{name}.npy"
    if not out.exists():
        payload = json.dumps({"name": name, "base": str(base), "state": str(state), "args": str(args), "bs": 16})
        cmd = [sys.executable, "-u", str(script), "--one", payload, str(test_csv), "0"]
        if not run_cmd(cmd, [out], cap_s=5400):
            log("stage2", reader=name, status="run-failed"); return None
    return load_lp_npy(out, len(test_ids))


_Q38R_DUAL_WORKER_SRC = r"""import argparse, json, os, shutil, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def triangular_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **_kwargs,
):
    '''T4-safe (sm_75) FP32 chunked gated delta rule via solve_triangular.'''
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1.0 / (k_head_dim ** 0.5))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, -1, chunk_size).cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    mask_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )
    eye = torch.eye(chunk_size, dtype=torch.float32, device=query.device)
    L_mat = ((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_diag, 0.0)
    A_sys = eye + L_mat
    rhs = torch.cat([v_beta, k_beta * g.exp().unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(A_sys, rhs, upper=False, unitriangular=True)
    value = sol[..., :v_head_dim]
    k_cumdecay = sol[..., v_head_dim:]

    last_recurrent_state = (
        torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim,
            device=value.device, dtype=torch.float32,
        )
        if initial_state is None
        else initial_state.to(device=value.device, dtype=torch.float32)
    )
    core_attn_out = torch.zeros_like(value)
    mask_upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=1,
    )
    num_chunks = total_sequence_length // chunk_size
    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        g_i = g[:, :, i]
        attn_i = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill(mask_upper, 0.0)
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g_i.exp().unsqueeze(-1)) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        g_last = g_i[:, :, -1]
        last_recurrent_state = (
            last_recurrent_state * g_last.exp().unsqueeze(-1).unsqueeze(-1)
            + (k_i * (g_last.unsqueeze(-1) - g_i).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new
        )
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _torch_causal_conv1d_fn(x, weight, bias=None, activation=None, **_kwargs):
    '''Pure-PyTorch causal depthwise conv1d matching transformers 5.x causal_conv1d_fn.'''
    w = weight if weight.ndim == 3 else weight.unsqueeze(1)
    k = w.shape[-1]
    w = w.to(dtype=x.dtype, device=x.device)
    b = bias.to(dtype=x.dtype, device=x.device) if bias is not None else None
    out = F.conv1d(x, w, b, padding=k - 1, groups=x.shape[1])[..., :x.shape[-1]]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out


def _patch_qwen35_modules():
    for mname in (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen3_5_text.modeling_qwen3_5_text",
    ):
        try:
            qm = __import__(mname, fromlist=["*"])
            if hasattr(qm, "FusedRMSNormGated"):
                qm.FusedRMSNormGated = None
            if hasattr(qm, "causal_conv1d_fn"):
                qm.causal_conv1d_fn = _torch_causal_conv1d_fn
            if hasattr(qm, "chunk_gated_delta_rule"):
                qm.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
            if hasattr(qm, "torch_chunk_gated_delta_rule"):
                qm.torch_chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
        except Exception:
            pass


def _preread_shards(base_dir, workers=8, chunk_bytes=4 * 1024 * 1024):
    shards = sorted(
        os.path.join(base_dir, f) for f in os.listdir(base_dir)
        if f.endswith(".safetensors") and os.path.isfile(os.path.join(base_dir, f))
    )
    if not shards:
        return
    t_pr = time.time()

    def _touch(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            sz = os.fstat(fd).st_size
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                try:
                    os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_WILLNEED)
                except OSError:
                    pass
            off = 0
            while off < sz:
                n = min(chunk_bytes, sz - off)
                if hasattr(os, "pread"):
                    chunk = os.pread(fd, n, off)
                else:
                    os.lseek(fd, off, os.SEEK_SET)
                    chunk = os.read(fd, n)
                if not chunk:
                    break
                off += len(chunk)
            return off
        finally:
            os.close(fd)

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(shards)))) as ex:
        tot = sum(ex.map(_touch, shards))
    print("q38r-dual preread %.1f GiB (%d shards) in %.1f s" % (
        tot / 2 ** 30, len(shards), time.time() - t_pr), flush=True)


_LORA_PREFIXES = (
    "bb.base_model.model.model.language_model.",
    "bb.base_model.model.language_model.",
    "bb.base_model.model.model.",
    "bb.base_model.model.",
    "base_model.model.model.language_model.",
    "base_model.model.language_model.",
    "base_model.model.model.",
    "base_model.model.",
    "bb.model.language_model.",
    "bb.language_model.",
    "bb.model.",
    "bb.",
    "model.language_model.",
    "language_model.",
    "model.",
)


def _strip_lora_prefix(raw_mod: str) -> str:
    rel = raw_mod
    for pref in _LORA_PREFIXES:
        if rel.startswith(pref):
            return rel[len(pref):]
    return rel


def _attach_lora_hooks(lm: nn.Module, sd: dict, args: dict):
    '''Attach removable LoRA forward hooks onto ``lm`` submodules; return (handles, consumed_keys).'''
    lora_a_keys = sorted(k for k in sd if ".lora_A." in k and k.endswith(".weight"))
    assert len(lora_a_keys) > 0, "no *.lora_A*.weight keys in checkpoint state_dict"
    handles, consumed = [], set()
    matched = 0
    for ka in lora_a_keys:
        kb = ka.replace(".lora_A.", ".lora_B.", 1)
        assert kb in sd, f"missing matching lora_B key for {ka}: {kb}"
        raw_mod = ka.split(".lora_A.", 1)[0]
        rel = _strip_lora_prefix(raw_mod)
        mod = lm.get_submodule(rel)
        dev_m = next(mod.parameters()).device
        a = sd[ka]
        b = sd[kb]
        r_val = int(args.get("r") or a.shape[0])
        if int(a.shape[0]) != r_val:
            r_val = int(a.shape[0])
        alpha_val = float(args.get("lora_alpha", 2 * r_val))
        scale = alpha_val / float(r_val)
        hook_dtype = torch.float16 if dev_m.type == "cuda" else torch.float32
        a_w = a.detach().to(device=dev_m, dtype=hook_dtype).contiguous()
        b_w = (b.detach().float() * scale).to(device=dev_m, dtype=hook_dtype).contiguous()

        def _make_hook(aw, bw):
            def _hook(_mod, inp, out):
                x = inp[0]
                dx = F.linear(F.linear(x.to(aw.dtype), aw), bw)
                return out + dx.to(out.dtype)
            return _hook

        handles.append(mod.register_forward_hook(_make_hook(a_w, b_w)))
        consumed.add(ka)
        consumed.add(kb)
        matched += 1
    assert matched == len(lora_a_keys), f"matched {matched} != {len(lora_a_keys)} lora_A keys"
    return handles, consumed


class ClfHead(nn.Module):
    def __init__(self, hidden, layers, n_cls=18):
        super().__init__()
        self.layers = list(layers)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in layers])
        self.lw = nn.Parameter(torch.zeros(len(layers)))
        self.head = nn.Linear(hidden, n_cls)


def _load_state_cpu(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    a_cli = ap.parse_args()
    spec = json.load(open(a_cli.spec))
    t0 = time.time()
    t_mono0 = time.monotonic()
    deadline_s = float(spec.get("deadline_s", 0.0) or 0.0)
    deadline_at = (t_mono0 + deadline_s) if deadline_s > 0.0 else None
    args = json.load(open(spec["args"]))
    if spec.get("eos") is not None:
        args["eos_id"] = int(spec["eos"])
    spec_bs = int(spec.get("bs", 8))
    bs = min(int(args.get("infer_bs", spec_bs)), spec_bs)
    bs = max(1, bs)
    base_path = spec["base"]
    targets = list(spec["targets"])
    if not targets:
        return

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    _patch_qwen35_modules()
    try:
        from ntllm.infer_nextgen_reader import install_t4_gated_delta_fallback
        install_t4_gated_delta_fallback()
        _patch_qwen35_modules()
    except Exception as exc:
        print("q38r-dual t4 fallback note:", repr(exc)[:140], flush=True)

    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    cfg = AutoConfig.from_pretrained(base_path, local_files_only=True)
    model_type = str(getattr(cfg, "model_type", "") or "")
    text_cfg = getattr(cfg, "text_config", None) or cfg
    is_vlm = (model_type == "qwen3_5") or (
        getattr(cfg, "text_config", None) is not None and not hasattr(cfg, "num_hidden_layers")
    )
    keep = int(args.get("keep") or text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    text_cfg.num_hidden_layers = keep
    if getattr(text_cfg, "layer_types", None):
        text_cfg.layer_types = text_cfg.layer_types[:keep]
    cfg.use_cache = False
    text_cfg.use_cache = False

    ngpu = torch.cuda.device_count()
    assert ngpu >= 1, "CUDA GPU required for q38r dual worker"
    has_baked_quant = getattr(cfg, "quantization_config", None) is not None
    if has_baked_quant:
        try:
            cap0 = torch.cuda.get_device_capability(0)
        except Exception:
            cap0 = (7, 5)
        if cap0 < (8, 0):
            qc = getattr(cfg, "quantization_config", None)
            if isinstance(qc, dict) and qc.get("bnb_4bit_compute_dtype") in ("bfloat16", torch.bfloat16):
                qc["bnb_4bit_compute_dtype"] = "float16"
            elif qc is not None and hasattr(qc, "bnb_4bit_compute_dtype") \
                    and qc.bnb_4bit_compute_dtype in ("bfloat16", torch.bfloat16):
                qc.bnb_4bit_compute_dtype = torch.float16

    model_cls = AutoModel
    if is_vlm:
        try:
            base_cls = AutoModel._model_mapping[type(cfg)]
        except KeyError:
            base_cls = None
        if base_cls is not None:
            class TextOnly(base_cls):
                def __init__(self, config):
                    super().__init__(config)
                    if hasattr(self, "visual"):
                        del self.visual
                    if hasattr(self, "model") and hasattr(self.model, "visual"):
                        del self.model.visual
            model_cls = TextOnly

    from accelerate import init_empty_weights
    with init_empty_weights():
        mm = model_cls(cfg) if model_cls is not AutoModel else AutoModel.from_config(cfg)
    if hasattr(mm, "language_model"):
        lm_prefix, lm_mm = "language_model.", mm.language_model
    elif hasattr(mm, "model") and hasattr(mm.model, "language_model"):
        lm_prefix, lm_mm = "model.language_model.", mm.model.language_model
    elif hasattr(mm, "layers"):
        lm_prefix, lm_mm = "", mm
    elif hasattr(mm, "model") and hasattr(mm.model, "layers"):
        lm_prefix, lm_mm = "model.", mm.model
    else:
        raise RuntimeError(f"Cannot locate language_model/layers on {type(mm)}")

    quant = args.get("quant", "")
    if ngpu == 1:
        dmap = {"": 0}
    else:
        dmap = {}
        for cname, _ in lm_mm.named_children():
            if cname == "layers":
                continue
            dmap[f"{lm_prefix}{cname}"] = (ngpu - 1) if cname == "norm" else 0
        for cname, _ in mm.named_children():
            if lm_prefix and cname == lm_prefix.split(".", 1)[0]:
                continue
            if cname not in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
                dmap.setdefault(cname, 0)
        if is_vlm and keep == 64 and ngpu == 2:
            for i in range(keep):
                dmap[f"{lm_prefix}layers.{i}"] = 0 if i < 30 else 1
        else:
            emb = sum(p.numel() for p in lm_mm.embed_tokens.parameters())
            lay = [sum(p.numel() for p in l.parameters()) for l in lm_mm.layers]
            if quant or has_baked_quant:
                emb, lay = (emb * 2.0, [v * 0.56 for v in lay])
            target = (emb + sum(lay)) / ngpu
            g, used = 0, emb
            for i in range(keep):
                if used + lay[i] > target * 1.02 and g < ngpu - 1:
                    g, used = g + 1, 0
                dmap[f"{lm_prefix}layers.{i}"] = g
                used += lay[i]
    del mm, lm_mm
    print("q38r-dual model_type=%s is_vlm=%s baked_quant=%s lm_prefix=%r layers_per_gpu=%s" % (
        model_type, is_vlm, has_baked_quant, lm_prefix,
        [sum(1 for k, v in dmap.items() if k.startswith(f"{lm_prefix}layers.") and v == j)
         for j in range(ngpu)]), flush=True)

    _preread_shards(base_path, workers=8)

    load_kw = {
        "config": cfg,
        "device_map": dmap,
        "attn_implementation": "sdpa",
        "local_files_only": True,
    }
    if quant and not has_baked_quant:
        from transformers import BitsAndBytesConfig
        assert quant == "nf4", quant
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    try:
        bb = model_cls.from_pretrained(base_path, dtype=torch.float16, **load_kw)
    except TypeError:
        bb = model_cls.from_pretrained(base_path, torch_dtype=torch.float16, **load_kw)
    bb.config.use_cache = False
    if getattr(bb.config, "text_config", None) is not None:
        bb.config.text_config.use_cache = False
    bb.eval()

    if hasattr(bb, "language_model"):
        lm = bb.language_model
    elif hasattr(bb, "model") and hasattr(bb.model, "language_model"):
        lm = bb.model.language_model
    elif hasattr(bb, "layers"):
        lm = bb
    elif hasattr(bb, "model") and hasattr(bb.model, "layers"):
        lm = bb.model
    else:
        raise RuntimeError(f"Cannot locate language_model/layers on {type(bb)}")
    dec = lm.layers
    assert len(dec) == keep, f"loaded {len(dec)} layers != keep={keep}"

    n_la_patched = 0
    for layer in dec:
        la = getattr(layer, "linear_attn", None)
        if la is not None:
            la.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
            if hasattr(la, "causal_conv1d_fn"):
                la.causal_conv1d_fn = _torch_causal_conv1d_fn
            n_la_patched += 1
    print("q38r-dual loaded in %.0f s | linear_attn_patched=%d | GPU memory %s" % (
        time.time() - t0, n_la_patched,
        [round(torch.cuda.memory_allocated(i) / 2 ** 30, 1) for i in range(ngpu)]), flush=True)

    K = keep
    layers = sorted(set([max(1, round(K * f)) for f in (0.25, 0.4, 0.55, 0.7, 0.85)] + [K - 1]))
    hdev = torch.device(f"cuda:{ngpu - 1}")
    clf_head = ClfHead(hidden_size, layers, n_cls=len(LABELS)).to(device=hdev, dtype=torch.float32)
    clf_head.eval()
    head_expected = set(clf_head.state_dict().keys())

    dev0 = next(dec[0].parameters()).device
    devs = sorted({next(l.parameters()).device for l in dec} | {hdev}, key=str)
    mcache, pooled, cur = {}, {}, {}
    if len(devs) > 1:
        from accelerate.hooks import remove_hook_from_module

        def mover(dev):
            def mv(t):
                if isinstance(t, torch.Tensor) and t.device != dev:
                    k = (id(t), dev)
                    if k not in mcache:
                        mcache[k] = (t, t.to(dev))
                    return mcache[k][1]
                if isinstance(t, (tuple, list)):
                    return type(t)(mv(u) for u in t)
                if isinstance(t, dict):
                    return {kk: mv(vv) for kk, vv in t.items()}
                return t

            def pre(mod, a, kw):
                for k in [k for k, v in pooled.items() if v.device != dev and dev == hdev]:
                    pooled[k] = pooled[k].to(dev)
                return (tuple(mv(x) for x in a), {k: mv(v) for k, v in kw.items()})
            return pre

        for layer in dec:
            dv = next(layer.parameters()).device
            if dv != dev0:
                remove_hook_from_module(layer)
                layer.register_forward_pre_hook(mover(dv), with_kwargs=True)
        norm_mod = getattr(lm, "norm", None)
        if norm_mod is not None:
            try:
                dv_n = next(norm_mod.parameters()).device
                if dv_n != dev0:
                    remove_hook_from_module(norm_mod)
                    norm_mod.register_forward_pre_hook(mover(dv_n), with_kwargs=True)
            except StopIteration:
                pass

    def pool_hook(l):
        def hook(mod, a, out):
            h = out[0] if isinstance(out, tuple) else out
            m = cur["m"][h.device]
            pooled[l] = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return hook

    for l in layers:
        if l == 0:
            lm.embed_tokens.register_forward_hook(pool_hook(l))
        elif l == K and getattr(lm, "norm", None) is not None:
            lm.norm.register_forward_hook(pool_hook(l))
        else:
            dec[l - 1].register_forward_hook(pool_hook(l))

    test_df = pd.read_csv(spec["test_csv"])
    texts = test_df["text"].fillna("").astype(str).tolist()
    max_len = int(args.get("max_len", 384))
    nb = 1 if args.get("bos", 0) and tok.bos_token_id is not None else 0
    enc = tok(texts, truncation=True, max_length=max_len - 1 - nb, add_special_tokens=False)["input_ids"]
    eos = int(args["eos_id"]) if args.get("eos_id") is not None else tok.eos_token_id
    print("q38r-dual eos id", eos, "(tokenizer says", tok.eos_token_id, ")", flush=True)
    enc = [[tok.bos_token_id] * nb + e + [eos] for e in enc]
    order = np.argsort([len(e) for e in enc])
    pad_tok = tok.pad_token_id if tok.pad_token_id is not None else eos
    oom_types = (torch.cuda.OutOfMemoryError, torch.OutOfMemoryError) if hasattr(torch, "OutOfMemoryError") else (torch.cuda.OutOfMemoryError,)

    def score(b):
        L = max(len(enc[j]) for j in b)
        ids = torch.full((len(b), L), pad_tok, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            ids[r, :len(enc[j])] = torch.tensor(enc[j])
            mask[r, :len(enc[j])] = 1
        mp = mask.clone()
        mp[:, 0] = 0
        mp = mp.unsqueeze(-1).float().pin_memory()
        cur["m"] = {d: mp.to(d, non_blocking=True) for d in devs}
        mcache.clear()
        pooled.clear()
        lm(input_ids=ids.pin_memory().to(dev0, non_blocking=True),
           attention_mask=mask.pin_memory().to(dev0, non_blocking=True),
           use_cache=False)
        w = torch.softmax(clf_head.lw.float(), 0)
        z = 0
        for i, l in enumerate(clf_head.layers):
            z = z + w[i] * clf_head.norms[i](pooled[l].to(hdev))
        return torch.log_softmax(clf_head.head(z).float(), -1)

    def score_safe(b, t_name):
        try:
            return [(b, score(b))]
        except oom_types:
            if len(b) == 1:
                raise
            mcache.clear()
            pooled.clear()
            torch.cuda.empty_cache()
            print(t_name, "out of memory at batch size", len(b), "-> two halves", flush=True)
            h = len(b) // 2
            return score_safe(b[:h], t_name) + score_safe(b[h:], t_name)

    for t_idx, tgt in enumerate(targets):
        t_name, state_path, out_path = tgt["name"], tgt["state"], tgt["out"]
        if t_idx > 0 and deadline_at is not None and time.monotonic() >= deadline_at:
            print(f"q38r-dual soft-deadline reached before {t_name}, stopping cleanly", flush=True)
            break
        t_c = time.time()
        sd = _load_state_cpu(state_path)
        sd_keys = set(sd.keys())
        missing_head = head_expected - sd_keys
        assert not missing_head, f"{t_name}: missing head keys {sorted(missing_head)}"
        handles = []
        aborted_deadline = False
        try:
            handles, consumed_lora = _attach_lora_hooks(lm, sd, args)
            unexpected = sd_keys - consumed_lora - head_expected
            assert not unexpected, f"{t_name}: unexpected keys ({len(unexpected)}), sample={sorted(unexpected)[:5]}"
            head_sd = {k: sd[k].detach().to(device=hdev, dtype=torch.float32) for k in head_expected}
            clf_head.load_state_dict(head_sd, strict=True)
            clf_head.eval()
            print(t_name, "state keys", len(sd_keys), "lora_hooks", len(handles),
                  "head_keys", len(head_expected), flush=True)
            del sd, head_sd
            out = np.zeros((len(texts), len(LABELS)), np.float32)
            with torch.inference_mode():
                for s in range(0, len(order), bs):
                    if t_idx > 0 and deadline_at is not None and (
                            time.monotonic() >= deadline_at or (time.time() - t0) >= deadline_s):
                        print(f"q38r-dual soft-deadline reached mid-{t_name} at {s}/{len(order)}, stopping cleanly", flush=True)
                        aborted_deadline = True
                        break
                    for b_sub, lp in score_safe(order[s:s + bs], t_name):
                        out[b_sub] = lp.cpu().numpy()
        finally:
            for h in handles:
                h.remove()
            handles.clear()
            mcache.clear()
            pooled.clear()
            cur.clear()
            torch.cuda.empty_cache()
        if aborted_deadline:
            break
        assert np.isfinite(out).all(), f"{t_name}: non-finite output"
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp_out = out_path + ".tmp.npy"
        np.save(tmp_out, out)
        os.replace(tmp_out, out_path)
        print(t_name, "done in %.1f min (total %.1f min)" % (
            (time.time() - t_c) / 60, (time.time() - t0) / 60), flush=True)

    del clf_head, lm, bb
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
"""


def infer_lora5_multi(base, args_name, targets, test_csv, test_ids, bs=8):
    """Single-load multi-checkpoint NF4 LoRA worker (text-only + VLM qwen3_5).

    ``targets`` is a list of ``(name, state_filename, out_path)`` tuples.
    Loads the 27B NF4 backbone once with T4-safe triangular gated-delta rule,
    then scores every pending checkpoint via removable LoRA forward hooks and
    atomic saves. Returns ``(results_dict, worker_ok)``.
    """
    args_p = reader_args_json(args_name)
    if base is None or args_p is None:
        log("stage2", reader=args_name, status="dual-missing-asset",
            base=bool(base), args=bool(args_p))
        return {}, False
    resolved, pending = [], []
    for t_name, state_name, out_p in targets:
        out_path = Path(out_p)
        resolved.append((t_name, out_path))
        if out_path.exists():
            continue
        state_p = find_file(state_name)
        if state_p is None:
            log("stage2", reader=t_name, status="dual-missing-state", state=state_name)
            return {}, False
        pending.append({"name": t_name, "state": str(state_p), "out": str(out_path)})
    worker_ok = True
    if pending:
        work_d = SCRATCH / "q38r_dual"
        work_d.mkdir(parents=True, exist_ok=True)
        script_p = work_d / "q38r_dual_worker.py"
        script_p.write_text(_Q38R_DUAL_WORKER_SRC)
        spec_p = work_d / "q38r_dual_spec.json"
        q38r_max_cap = float(os.environ.get("NTLLM_Q38R_CAP_S", "7200"))
        cap_s = min(q38r_max_cap, max(600.0, remaining_s() - RESERVE_S))
        sd_env = os.environ.get("NTLLM_Q38R_SOFT_DEADLINE_S", "").strip()
        soft_deadline_s = (
            min(cap_s - 120.0, max(300.0, float(sd_env)))
            if sd_env else max(300.0, cap_s - 600.0)
        )
        spec = {
            "base": str(base),
            "args": str(args_p),
            "test_csv": str(test_csv),
            "bs": int(bs),
            "deadline_s": float(soft_deadline_s),
            "targets": pending,
        }
        spec_p.write_text(json.dumps(spec))
        cmd = [sys.executable, "-u", str(script_p), "--spec", str(spec_p)]
        worker_ok = run_cmd(cmd, [Path(t["out"]) for t in pending], cap_s=cap_s)
        if not worker_ok:
            log("stage2", reader=args_name, status="dual-worker-failed",
                targets=[t["name"] for t in pending])
    results = {t_name: load_lp_npy(out_path, len(test_ids)) for t_name, out_path in resolved}
    return results, worker_ok

def _build_q27_header_index(shard_paths: list[Path]) -> dict:
    """Build HF model.safetensors.index.json dict directly from safetensors headers."""
    weight_map: dict[str, str] = {}
    total_size = 0
    for s_path in shard_paths:
        with open(s_path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                raise ValueError(f"truncated safetensors header in {s_path}")
            hlen = struct.unpack("<Q", raw)[0]
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            weight_map[str(k)] = s_path.name
            if isinstance(v, dict) and "data_offsets" in v:
                try:
                    s0, s1 = v["data_offsets"]
                    total_size += int(s1) - int(s0)
                except Exception:
                    pass
    return {"metadata": {"total_size": int(total_size)}, "weight_map": weight_map}


def assemble_q27() -> Path | None:
    """Resolve/assemble clean 27B NF4 base directory in strict priority order.

    Priority 1: Exact ``t6a_reader.py`` text-only NF4 base from the 4
    ``nischaydnk/ntl-27b-nf4-shard1..4`` shards + ``takasuh168`` ``base``
    config/tokenizer -> ``/kaggle/temp/q27_nf4_text`` with header-derived
    ``model.safetensors.index.json``.
    Priority 2: Single complete directory containing ``config.json``,
    ``tokenizer.json``, and ``model-00001-of-*.safetensors`` under
    ``takasuh168`` or ``qwen38-27b-nf4`` (excluding ``gsq3``).
    Priority 3: Exact directory containing ``check_l63_mean.npy`` +
    ``config.json`` (Siddhant native text-only base).
    """
    files = index_files()

    # Priority 1: nischaydnk 4 shards + takasuh168 base config/tokenizer -> q27_nf4_text
    wanted = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    p1_shards: list[Path] = []
    for name in wanted:
        hits = sorted(
            (p for p in files
             if p.name == name
             and "ntl-27b-nf4-shard" in str(p).lower()
             and "gsq3" not in str(p).lower()),
            key=str,
        )
        if hits:
            p1_shards.append(hits[0])
    p1_cfg_dirs = sorted(
        {p.parent for p in files
         if p.name == "config.json"
         and (p.parent / "tokenizer.json").is_file()
         and "gsq3" not in str(p.parent).lower()
         and ("takasuh168" in str(p.parent).lower()
              or "qwen38-27b-nf4" in str(p.parent).lower())},
        key=lambda d: (
            0 if (("takasuh168" in str(d).lower()
                   or "qwen38-27b-nf4-name-that-llm" in str(d).lower())
                  and d.name == "base")
            else 1 if ("takasuh168" in str(d).lower()
                       or "qwen38-27b-nf4-name-that-llm" in str(d).lower())
            else 2 if d.name == "base"
            else 3,
            str(d),
        ),
    )
    if len(p1_shards) == 4 and p1_cfg_dirs:
        dest = kaggle_temp("q27_nf4_text")
        if all((dest / w).exists() for w in wanted) \
                and (dest / "config.json").is_file() \
                and (dest / "tokenizer.json").is_file() \
                and (dest / "model.safetensors.index.json").is_file():
            return dest
        cfg_dir = p1_cfg_dirs[0]
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for old in list(dest.glob("model-*.safetensors")):
                old.unlink(missing_ok=True)
            for s_path in p1_shards:
                dst_s = dest / s_path.name
                if os.path.lexists(dst_s):
                    dst_s.unlink()
                try:
                    os.symlink(str(s_path.resolve()), str(dst_s))
                except OSError:
                    shutil.copy2(s_path, dst_s)
            for entry in sorted(cfg_dir.iterdir()):
                if not entry.is_file():
                    continue
                if entry.name.startswith("model") and (
                    entry.name.endswith(".safetensors")
                    or entry.name.endswith(".safetensors.index.json")
                ):
                    continue
                shutil.copy2(entry, dest / entry.name)
            idx_payload = _build_q27_header_index(p1_shards)
            idx_path = dest / "model.safetensors.index.json"
            if idx_path.is_symlink():
                idx_path.unlink()
            tmp_idx = idx_path.with_suffix(".json.tmp")
            tmp_idx.write_text(json.dumps(idx_payload, indent=2) + "\n")
            os.replace(tmp_idx, idx_path)
            log("stage2", reader="q38r", priority="p1-nischaydnk-takasuh168",
                assembled=str(dest), shards=len(p1_shards),
                tensors=len(idx_payload["weight_map"]), cfg=str(cfg_dir))
            return dest
        except Exception as exc:
            log("stage2", reader="q38r", status="p1-assemble-failed", err=repr(exc)[:160])

    # Priority 2: single complete directory under takasuh168 or qwen38-27b-nf4 (NOT gsq3)
    p2_cands: list[Path] = []
    for p in sorted(files, key=str):
        if p.name.startswith("model-00001-of-") and p.suffix == ".safetensors":
            d = p.parent
            s_low = str(d).lower()
            if "gsq3" in s_low:
                continue
            if not ("takasuh168" in s_low or "qwen38-27b-nf4" in s_low):
                continue
            if not ((d / "config.json").is_file() and (d / "tokenizer.json").is_file()):
                continue
            m_tot = re.search(r"-of-(\d+)\.safetensors$", p.name)
            if m_tot:
                expected_n = int(m_tot.group(1))
                found_n = len(list(d.glob(f"model-*-of-{m_tot.group(1)}.safetensors")))
                if found_n < expected_n:
                    continue
            if d not in p2_cands:
                p2_cands.append(d)
    if p2_cands:
        d = p2_cands[0]
        if (d / "model.safetensors.index.json").is_file():
            log("stage2", reader="q38r", priority="p2-single-dir", assembled=str(d))
            return d
        dest2 = kaggle_temp("q27_nf4_p2")
        try:
            shards2 = sorted(d.glob("model-*.safetensors"))
            dest2.mkdir(parents=True, exist_ok=True)
            for s_path in shards2:
                dst_s = dest2 / s_path.name
                if not os.path.lexists(dst_s):
                    try:
                        os.symlink(str(s_path.resolve()), str(dst_s))
                    except OSError:
                        shutil.copy2(s_path, dst_s)
            for entry in sorted(d.iterdir()):
                if entry.is_file() and not (
                    entry.name.startswith("model")
                    and (entry.name.endswith(".safetensors")
                         or entry.name.endswith(".safetensors.index.json"))
                ):
                    shutil.copy2(entry, dest2 / entry.name)
            idx_payload = _build_q27_header_index(shards2)
            (dest2 / "model.safetensors.index.json").write_text(
                json.dumps(idx_payload, indent=2) + "\n")
            log("stage2", reader="q38r", priority="p2-single-dir-indexed",
                assembled=str(dest2), shards=len(shards2))
            return dest2
        except Exception as exc:
            log("stage2", reader="q38r", status="p2-assemble-failed", err=repr(exc)[:160])

    # Priority 3: Siddhant native text-only base (check_l63_mean.npy + config.json)
    p3_dirs = sorted(
        {p.parent for p in files
         if p.name == "check_l63_mean.npy" and (p.parent / "config.json").is_file()},
        key=str,
    )
    if p3_dirs:
        log("stage2", reader="q38r", priority="p3-native-text", assembled=str(p3_dirs[0]))
        return p3_dirs[0]

    log("stage2", reader="q38r", status="no-nf4-shards")
    return None

def run_t6a(test_csv, test_ids):
    """Exact t6a_reader.py flow; returns log_softmax(lp_t6a) or None."""
    attached = [p for p in index_files() if "run6a" in str(p).lower()]
    if not attached: log("stage2", reader="t6a", status="not-attached"); return None
    script = find_file("t6a_reader.py")
    if script is None: log("stage2", reader="t6a", status="no-script"); return None
    dest = WORK / "t6a_reader.py"
    text = script.read_text()
    if any("ntl-run6a-final" in str(p) for p in attached):
        text = text.replace("ntl-run6a-closest-fold0", "ntl-run6a-final")
    if not dest.exists() or dest.read_text() != text: dest.write_text(text)
    out = WORK / "lp_t6a.npy"
    if not out.exists():
        budget = str(int(max(60.0, remaining_s() - RESERVE_S)))
        cmd = [sys.executable, "-u", str(dest), str(test_csv), str(out)]
        if not run_cmd(cmd, [out], cap_s=5400, env_extra={"T6A_LIMIT_S": budget}):
            log("stage2", reader="t6a", status="run-failed"); return None
    return load_lp_npy(out, len(test_ids))

def reader_oof(token: str, train_ids: list[str]) -> np.ndarray | None:
    # S1 purity: under NTLLM_PREFER_OOS=1 (default) prefer stage1 OOF files
    # so a Stage-2 OOF is never silently picked over a Stage-1 OOF; with
    # NTLLM_PREFER_OOS=0 keep preferring non-stage1 files as before.
    prefer_oos = os.environ.get("NTLLM_PREFER_OOS", "1") == "1"
    cands_all = [p for p in find_named(token) if "oof" in p.name.lower()]
    if prefer_oos:
        key = lambda p: ("stage1" not in p.name.lower(), p.name)
    else:
        key = lambda p: ("stage1" in p.name.lower(), p.name)
    for p in sorted(cands_all, key=key):
        lp = align_scores(p, train_ids)
        if lp is not None: return lp
    return None

# ----------------------------------------------------------------------
# Zero-train-exposure Dec-2026 lexical readers (CPU, pickle-free):
#   ntl-stylo-v3-dec2026  (stylo_v3_weights.npz + sibling oof_s1_oos.npz)
#   ntl-tfidf-idf-v4-dec2026 (tfidf_v4_weights.npz + vocab.json + sibling
#                             oof_s1_oos.npz)
# Both enter the Stage-A OOS simplex via {oof_d, test_d} in stage2_readers.
# ----------------------------------------------------------------------
STYLO_FUNC_WORDS = ["the", "and", "that", "this", "with", "from", "which",
                    "while", "however", "moreover", "furthermore", "therefore",
                    "thus", "although", "though", "yet", "still", "rather",
                    "indeed", "perhaps", "often", "typically", "essentially",
                    "ultimately", "particularly", "especially", "notably",
                    "specifically", "importantly", "interestingly", "crucially",
                    "overall", "meanwhile", "nonetheless", "nevertheless",
                    "consequently", "instead", "otherwise", "whether",
                    "because", "since", "despite", "beyond", "within",
                    "across", "through", "toward", "towards", "among",
                    "amongst", "between", "against", "without"]  # 53 words
_WORD_TOKEN_PATTERN = r"(?u)\b\w+\b|[.,;:!?—–\"'()\-]"


def _stylo_continuous(texts, func_words):
    """Exact stylo_v3 continuous block: 32 stats + per-function-word rates."""
    from collections import Counter
    rows = []
    for raw in texts:
        s = str(raw)
        n_c = max(len(s), 1)
        words = re.findall(r"[A-Za-z0-9']+", s)
        n_w = max(len(words), 1)
        sents = [x.strip() for x in re.split(r"[.!?]+", s) if x.strip()]
        n_s = max(len(sents), 1)
        slens = [len(re.findall(r"[A-Za-z0-9']+", x)) for x in sents] or [0]
        wlens = [len(w) for w in words] or [0]
        w_low = [w.lower() for w in words]
        cnt = Counter(w_low)
        n_u = len(set(w_low))
        upper_c = sum(1 for ch in s if ch.isupper())
        digit_c = sum(1 for ch in s if ch.isdigit())
        non_ascii = sum(1 for ch in s if ord(ch) > 127)
        stats = [np.log1p(n_c), np.log1p(n_w), np.log1p(n_s), n_w / n_s,
                 float(np.std(slens)),
                 float(np.max(slens) / max(np.mean(slens), 1.0)),
                 float(np.mean(wlens)), float(np.std(wlens)), n_u / n_w,
                 sum(1 for w in words if len(w) >= 8) / n_w,
                 sum(1 for w in words if len(w) <= 3) / n_w,
                 upper_c / n_c, digit_c / n_c, non_ascii / n_c,
                 s.count(",") * 100.0 / n_c, s.count(".") * 100.0 / n_c,
                 s.count(";") * 100.0 / n_c, s.count(":") * 100.0 / n_c,
                 s.count("?") * 100.0 / n_c, s.count("!") * 100.0 / n_c,
                 s.count("-") * 100.0 / n_c, s.count("—") * 100.0 / n_c,
                 s.count("–") * 100.0 / n_c, s.count("(") * 100.0 / n_c,
                 s.count('"') * 100.0 / n_c,
                 (s.count("“") + s.count("”")) * 100.0 / n_c,
                 s.count("'") * 100.0 / n_c,
                 (s.count("’") + s.count("‘")) * 100.0 / n_c,
                 sum(1 for w in words if "'" in w or "’" in w) / n_w,
                 s.count("\n") * 100.0 / n_c,
                 len(re.findall(r"\b[A-Z][a-z]+\b", s)) / n_w,
                 len(re.findall(r"\b[a-z]+-[a-z]+\b", s)) / n_w]
        stats.extend(cnt.get(fw, 0) * 100.0 / n_w for fw in func_words)
        rows.append(stats)
    if not rows:
        return np.empty((0, 32 + len(func_words)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def build_stylo_v3_features(texts, scaler_mean=None, scaler_scale=None):
    """[Xc(char 2-5, 2^20), Xb(char_wb 3-6, 2^19), Xw(word 1-3, 2^19), Xs*0.08].

    D = 2097232 + 32 + len(func_words) = 2097237 for the shipped 53-word
    list (scaler of length 85). If the attached scaler is shorter, only
    that many leading function words are emitted so D still matches coef.
    """
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer
    texts = [str(t) for t in texts]
    if scaler_mean is not None:
        n_func = int(np.asarray(scaler_mean).ravel().size) - 32
        if n_func < 0 or n_func > len(STYLO_FUNC_WORDS):
            raise ValueError(f"stylo scaler length implies n_func={n_func}")
        func_words = STYLO_FUNC_WORDS[:n_func]
    else:
        func_words = list(STYLO_FUNC_WORDS)
    n_cont = 32 + len(func_words)
    if not texts:
        return sparse.csr_matrix((0, (1 << 20) + (1 << 19) + (1 << 19) + n_cont))
    vec_c = HashingVectorizer(analyzer="char", ngram_range=(2, 5),
                              n_features=1 << 20, alternate_sign=True,
                              norm="l2", lowercase=False)
    vec_b = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 6),
                              n_features=1 << 19, alternate_sign=True,
                              norm="l2", lowercase=False)
    vec_w = HashingVectorizer(analyzer="word", ngram_range=(1, 3),
                              n_features=1 << 19, alternate_sign=True,
                              norm="l2", lowercase=False,
                              token_pattern=_WORD_TOKEN_PATTERN)
    cont = _stylo_continuous(texts, func_words)
    if scaler_mean is not None:
        mean = np.asarray(scaler_mean, dtype=np.float64).ravel()
        scale = np.asarray(scaler_scale, dtype=np.float64).ravel()
        if mean.shape != cont.shape[1:] or scale.shape != cont.shape[1:]:
            raise ValueError(f"stylo scaler shape {mean.shape}/{scale.shape} "
                             f"vs continuous {cont.shape[1:]}")
        cont = (cont - mean) / np.where(scale == 0, 1.0, scale)
        cont = np.clip(cont, -8.0, 8.0) * 0.08
    return sparse.hstack([vec_c.transform(texts), vec_b.transform(texts),
                          vec_w.transform(texts), sparse.csr_matrix(cont)],
                         format="csr")


def _reorder_lp_labels(lp, labels) -> np.ndarray:
    """Permute [N,18] log-probs from `labels` order into LABELS order."""
    lp = np.asarray(lp, dtype=np.float64)
    if labels is None:
        return lp
    cols = [str(c) for c in labels]
    if set(cols) == set(LABELS) and list(cols) != list(LABELS):
        lp = lp[:, [cols.index(s) for s in LABELS]]
    return lp


def predict_stylo_v3_lp(texts, weights_path) -> np.ndarray:
    """CPU inference for ntl-stylo-v3-dec2026 weights (pickle-free .npz)."""
    with _load_npz(weights_path) as z:
        coef_log = np.asarray(z["coef_log"])
        coef_huber = np.asarray(z["coef_huber"])
        intercept_log = np.asarray(z["intercept_log"], dtype=np.float64).ravel()
        intercept_huber = np.asarray(z["intercept_huber"], dtype=np.float64).ravel()
        scaler_mean = np.asarray(z["scaler_mean"], dtype=np.float64).ravel() \
            if "scaler_mean" in z.files else None
        scaler_scale = np.asarray(z["scaler_scale"], dtype=np.float64).ravel() \
            if "scaler_scale" in z.files else None
        blend = np.asarray(z["blend_scales"], dtype=np.float64).ravel() \
            if "blend_scales" in z.files else np.array([1.0, 1.0])
        labels = [str(x) for x in z["labels"].tolist()] if "labels" in z.files else None
    X = build_stylo_v3_features(texts, scaler_mean, scaler_scale)
    assert X.shape[1] == coef_log.shape[1], \
        f"stylo_v3: feature D={X.shape[1]} != coef_log D={coef_log.shape[1]}"
    z_log = X @ coef_log.astype(np.float32).T + intercept_log
    z_hub = X @ coef_huber.astype(np.float32).T + intercept_huber
    z_log = np.asarray(z_log, dtype=np.float64)
    z_hub = np.asarray(z_hub, dtype=np.float64)
    z_log = z_log - z_log.mean(axis=1, keepdims=True)
    z_hub = z_hub - z_hub.mean(axis=1, keepdims=True)
    b0 = float(blend[0]) if blend.size > 0 else 1.0
    b1 = float(blend[1]) if blend.size > 1 else 0.0
    lp = to_logprobs(b0 * z_log + b1 * z_hub)
    return _reorder_lp_labels(lp, labels)


def _picklefree_tfidf(tokens, idf, analyzer, ngram_range, token_pattern=None):
    """Unfitted TfidfVectorizer over a fixed vocabulary (no pickle/fit).

    Sets vocabulary_/idf_/_tfidf._idf_diag so transform() works directly;
    verified against sklearn's TfidfVectorizer attribute handling.
    """
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    tokens = [str(t) for t in tokens]
    vocab = {t: i for i, t in enumerate(tokens)}
    idf_arr = np.asarray(idf, dtype=np.float64).ravel()
    if idf_arr.shape != (len(tokens),):
        raise ValueError(f"tfidf idf length {idf_arr.shape} != vocab {len(tokens)}")
    kw = dict(analyzer=analyzer, ngram_range=tuple(int(v) for v in ngram_range),
              vocabulary=vocab, sublinear_tf=True, lowercase=False,
              use_idf=True, norm="l2")
    if token_pattern is not None:
        kw["token_pattern"] = token_pattern
    vec = TfidfVectorizer(**kw)
    vec.vocabulary_ = vocab
    vec.fixed_vocab_ = True
    vec.idf_ = idf_arr
    vec._tfidf.idf_ = idf_arr
    vec._tfidf._idf_diag = sparse.diags(idf_arr).tocsr()
    if not hasattr(vec, "stop_words_"):
        vec.stop_words_ = set()
    return vec


def build_tfidf_v4_features(texts, vocab, char_idf, word_idf):
    """Pickle-free [Xc, Xw] TF-IDF stack for ntl-tfidf-idf-v4-dec2026."""
    from scipy import sparse
    texts = [str(t) for t in texts]
    char_tokens = list(vocab.get("char_tokens") or vocab.get("char_vocabulary") or [])
    word_tokens = list(vocab.get("word_tokens") or vocab.get("word_vocabulary") or [])
    if not char_tokens or not word_tokens:
        raise ValueError("vocab.json needs char_tokens and word_tokens")
    vec_c = _picklefree_tfidf(char_tokens, char_idf, "char",
                              vocab.get("char_ngram") or (2, 5))
    word_pattern = vocab.get("word_token_pattern") or _WORD_TOKEN_PATTERN
    vec_w = _picklefree_tfidf(word_tokens, word_idf, "word",
                              vocab.get("word_ngram") or (1, 3),
                              token_pattern=word_pattern)
    if not texts:
        return sparse.csr_matrix((0, len(char_tokens) + len(word_tokens)))
    return sparse.hstack([vec_c.transform(texts), vec_w.transform(texts)],
                         format="csr")


def predict_tfidf_v4_lp(texts, weights_path, vocab_path) -> np.ndarray:
    """CPU inference for ntl-tfidf-idf-v4-dec2026 (pickle-free .npz/.json)."""
    vocab = json.loads(Path(vocab_path).read_text())
    with _load_npz(weights_path) as z:
        W = np.asarray(z["W"])
        b = np.asarray(z["b"], dtype=np.float64).ravel() \
            if "b" in z.files else np.zeros(W.shape[0], dtype=np.float64)
        char_idf = np.asarray(z["char_idf"], dtype=np.float64).ravel()
        word_idf = np.asarray(z["word_idf"], dtype=np.float64).ravel()
        labels = [str(x) for x in z["labels"].tolist()] if "labels" in z.files else None
    X = build_tfidf_v4_features(texts, vocab, char_idf, word_idf)
    assert X.shape[1] == W.shape[1], \
        f"tfidf_v4: feature D={X.shape[1]} != W D={W.shape[1]}"
    z = np.asarray(X @ W.astype(np.float32).T, dtype=np.float64) + b
    return _reorder_lp_labels(to_logprobs(z), labels)


def _sibling_oof(weights_path: Path) -> Path | None:
    p = Path(weights_path).parent / "oof_s1_oos.npz"
    return p if p.is_file() else None


def stage2_lexical_readers(test_csv, train_ids, test_ids):
    """Dec-2026 stylo_v3 + tfidf_v4 readers: aligned sibling OOF + CPU test lp.

    Auto-discovers stylo_v3_weights.npz / tfidf_v4_weights.npz anywhere
    under the indexed inputs (normally /kaggle/input) and pairs each with
    its sibling oof_s1_oos.npz. Missing/unalignable assets skip loudly;
    failures never block the remaining readers.
    """
    oof_d, test_d = {}, {}
    texts: list[str] | None = None

    def _texts() -> list[str]:
        nonlocal texts
        if texts is None:
            frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
            by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
            texts = [by_id.get(i, "") for i in test_ids]
        return texts

    # ntl-stylo-v3-dec2026
    wp = find_file("stylo_v3_weights.npz")
    if wp is None:
        log("stage2", reader="ntl-stylo-v3-dec2026", status="not-attached")
    else:
        try:
            oof = align_scores(_sibling_oof(wp), train_ids)
            if oof is None:
                log("stage2", reader="ntl-stylo-v3-dec2026",
                    status="skipped-no-aligned-oof", weights=str(wp))
            else:
                lp = predict_stylo_v3_lp(_texts(), wp)
                if lp.shape == (len(test_ids), C) and np.isfinite(lp).all():
                    oof_d["stylo_v3"], test_d["stylo_v3"] = oof, lp
                    log("stage2", reader="ntl-stylo-v3-dec2026", status="ok",
                        rows=len(test_ids))
                else:
                    log("stage2", reader="ntl-stylo-v3-dec2026", status="bad-test-lp")
        except Exception as exc:
            log("stage2", reader="ntl-stylo-v3-dec2026", status="failed",
                err=repr(exc)[:160])
    # ntl-tfidf-idf-v4-dec2026
    wp = find_file("tfidf_v4_weights.npz")
    if wp is None:
        log("stage2", reader="ntl-tfidf-idf-v4-dec2026", status="not-attached")
    else:
        try:
            vocab_path = Path(wp).parent / "vocab.json"
            if not vocab_path.is_file():
                vocab_path = find_file("vocab.json")
            oof = align_scores(_sibling_oof(wp), train_ids)
            if vocab_path is None or oof is None:
                log("stage2", reader="ntl-tfidf-idf-v4-dec2026",
                    status="skipped-no-aligned-oof",
                    vocab=bool(vocab_path), weights=str(wp))
            else:
                lp = predict_tfidf_v4_lp(_texts(), wp, vocab_path)
                if lp.shape == (len(test_ids), C) and np.isfinite(lp).all():
                    oof_d["tfidf_v4"], test_d["tfidf_v4"] = oof, lp
                    log("stage2", reader="ntl-tfidf-idf-v4-dec2026", status="ok",
                        rows=len(test_ids))
                else:
                    log("stage2", reader="ntl-tfidf-idf-v4-dec2026", status="bad-test-lp")
        except Exception as exc:
            log("stage2", reader="ntl-tfidf-idf-v4-dec2026", status="failed",
                err=repr(exc)[:160])
    return oof_d, test_d


def _rms_centered_delta(s2, s1, scale=None):
    """Row-centred (s2 - s1) divided by its (OOF) RMS scalar."""
    d = np.asarray(s2, dtype=np.float64) - np.asarray(s1, dtype=np.float64)
    d = d - d.mean(axis=1, keepdims=True)
    if scale is None:
        scale = float(np.sqrt(np.mean(d * d))) if d.size else 0.0
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        return d, scale
    return d / scale, scale


def _npz_test_lp(path: Path | None, target_ids: list[str]) -> np.ndarray | None:
    """Aligned [N,18] test log-probs from explicit test keys in an .npz."""
    if path is None or not Path(path).is_file():
        return None
    try:
        with _load_npz(path) as z:
            key = next((k for k in ("test_lp", "lp_test", "test_logprobs",
                                    "logprobs_test", "test_scores")
                        if k in z.files), None)
            if key is None:
                return None
            arr = np.asarray(z[key], dtype=np.float64)
            ids = [str(x) for x in z["test_ids"].tolist()] \
                if "test_ids" in z.files else None
            cols = None
            for k in ("labels", "label_names", "classes"):
                if k in z.files:
                    cols = [str(x) for x in z[k].tolist()]; break
    except Exception:
        return None
    return _permute18(arr, ids, cols, target_ids)


def _embed_source_tokens() -> list[str]:
    raw = os.environ.get("NTLLM_STAGE3C_EMBED_SOURCES", "gemma4")
    return [t.strip().lower() for t in str(raw).split(",") if t.strip()]


def _lda_source_tokens() -> list[str]:
    raw = os.environ.get("NTLLM_STAGE3C_LDA_SOURCES", "")
    return [t.strip().lower() for t in str(raw).split(",") if t.strip()]


def _voi_routing_mode() -> str:
    raw = (os.environ.get("NTLLM_VOI_ROUTING", "raw") or "raw").strip().lower()
    if raw in ("raw", "hybrid_sqrt"):
        return raw
    log("voi_routing", status="unknown-mode-fallback-raw", got=raw)
    return "raw"


def _embed_source_matches(name: str, tokens: Sequence[str]) -> bool:
    if not tokens:
        return False
    if any(t in ("*", "all") for t in tokens):
        return True
    nl = str(name).lower()
    return any(t in nl for t in tokens)


def _emb_group_folds(prompts, n: int, n_splits: int = 5):
    if prompts is None:
        return []
    arr = np.asarray(prompts).ravel()
    n_u = int(np.unique(arr).size)
    if arr.size != n or n_u < 2:
        return []
    from sklearn.model_selection import GroupKFold
    k = int(min(int(n_splits), n_u))
    return list(GroupKFold(n_splits=k).split(np.zeros(n), np.zeros(n), arr))


def _build_nested_stage_a_folds(F, oof_d: dict[str, np.ndarray], y, prompts,
                                lam_alpha: float = LAM_ALPHA) -> list[dict]:
    """Precompute strict Outer-5 x Inner-4 x Inner-3 Stage-A offsets once."""
    N = int(len(y))
    folds5 = _emb_group_folds(prompts, N, n_splits=5)
    if not folds5:
        return []
    prompts_arr = np.asarray(prompts).ravel()
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    out: list[dict] = []
    for fi, (tr5, va5) in enumerate(folds5):
        tr5 = np.asarray(tr5, dtype=np.int64)
        va5 = np.asarray(va5, dtype=np.int64)
        sa_tr5 = {k: v[tr5] for k, v in oof_d.items()}
        sa_va5 = {k: v[va5] for k, v in oof_d.items()}
        n_in4 = min(4, int(np.unique(prompts_arr[tr5]).size))
        a5, t5, A_tr5_oof = F["fit_simplex_global_temp"](
            sa_tr5, y_arr[tr5], prompts_arr[tr5],
            lam_alpha=lam_alpha, n_splits=max(2, n_in4))
        A_va5 = F["apply_simplex_global_temp"](sa_va5, a5, t5)
        inner4: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for tr4, va4 in _emb_group_folds(prompts_arr[tr5], len(tr5), n_splits=4):
            tr4 = np.asarray(tr4, dtype=np.int64)
            va4 = np.asarray(va4, dtype=np.int64)
            idx_tr4 = tr5[tr4]
            sa_tr4 = {k: v[idx_tr4] for k, v in oof_d.items()}
            n_in3 = min(3, int(np.unique(prompts_arr[idx_tr4]).size))
            _, _, A_tr4_oof = F["fit_simplex_global_temp"](
                sa_tr4, y_arr[idx_tr4], prompts_arr[idx_tr4],
                lam_alpha=lam_alpha, n_splits=max(2, n_in3))
            inner4.append((tr4, va4, A_tr4_oof))
        out.append({
            "fold": fi, "tr5": tr5, "va5": va5,
            "A_tr5_oof": A_tr5_oof, "A_va5": A_va5, "inner4": inner4,
        })
    return out


def _prep_centered_l2_blocks(blocks_tr: Sequence[np.ndarray],
                             blocks_ev: Sequence[np.ndarray],
                             tr_ok_list: Sequence[np.ndarray] | None = None,
                             ev_ok_list: Sequence[np.ndarray] | None = None
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Fold-mean center strictly on valid train rows, L2-normalize, concat with 1/sqrt(M)."""
    M = len(blocks_tr)
    inv_sqrt_m = 1.0 / np.sqrt(float(M))
    Xtr_list: list[np.ndarray] = []
    Xev_list: list[np.ndarray] = []
    for mi, (h_tr, h_ev) in enumerate(zip(blocks_tr, blocks_ev)):
        h_tr = np.asarray(h_tr, dtype=np.float64)
        h_ev = np.asarray(h_ev, dtype=np.float64)
        ok_tr = (np.ones(h_tr.shape[0], dtype=bool)
                 if tr_ok_list is None else np.asarray(tr_ok_list[mi], dtype=bool).ravel())
        ok_ev = (np.ones(h_ev.shape[0], dtype=bool)
                 if ev_ok_list is None else np.asarray(ev_ok_list[mi], dtype=bool).ravel())
        c_tr = np.zeros_like(h_tr, dtype=np.float64)
        c_ev = np.zeros_like(h_ev, dtype=np.float64)
        if ok_tr.any():
            mu = h_tr[ok_tr].mean(axis=0, keepdims=True)
            sub_tr = h_tr[ok_tr] - mu
            sub_tr /= np.maximum(np.linalg.norm(sub_tr, axis=1, keepdims=True), 1e-8)
            c_tr[ok_tr] = sub_tr * inv_sqrt_m
            if ok_ev.any():
                sub_ev = h_ev[ok_ev] - mu
                sub_ev /= np.maximum(np.linalg.norm(sub_ev, axis=1, keepdims=True), 1e-8)
                c_ev[ok_ev] = sub_ev * inv_sqrt_m
        Xtr_list.append(c_tr)
        Xev_list.append(c_ev)
    return (Xtr_list[0] if M == 1 else np.hstack(Xtr_list),
            Xev_list[0] if M == 1 else np.hstack(Xev_list))


def _fit_emb_offset_W(X_tr: np.ndarray, A_tr: np.ndarray, y_tr: np.ndarray,
                      lam_w: float = 1.0,
                      row_mask: np.ndarray | None = None) -> np.ndarray:
    """Zero-intercept L-BFGS-B: min_W sum_i w_i CE(A_i + X_i W, y_i) + 0.5*lam_w*||W||_F^2."""
    from scipy.optimize import minimize
    from scipy.special import log_softmax as _sp_lsm

    X = np.asarray(X_tr, dtype=np.float64)
    A = np.asarray(A_tr, dtype=np.float64)
    codes = np.asarray(y_tr, dtype=np.int64).ravel()
    if row_mask is not None:
        m = np.asarray(row_mask, dtype=bool).ravel()
        X, A, codes = X[m], A[m], codes[m]
    n_tr, D = X.shape
    n_cls = int(A.shape[1])
    if n_tr == 0 or D == 0:
        return np.zeros((D, n_cls), dtype=np.float64)
    counts = np.bincount(codes, minlength=n_cls).astype(np.float64)
    present = int((counts > 0).sum())
    if present == 0:
        return np.zeros((D, n_cls), dtype=np.float64)
    w = n_tr / (present * counts[codes])
    rows = np.arange(n_tr)
    lam_f = float(lam_w)

    def _fg(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W = w_flat.reshape(D, n_cls)
        Z = A + X @ W
        lp = _sp_lsm(Z, axis=1)
        loss = float(-np.sum(w * lp[rows, codes]) + 0.5 * lam_f * np.sum(W * W))
        q = np.exp(lp)
        q[rows, codes] -= 1.0
        q *= w[:, None]
        G = X.T @ q + lam_f * W
        return loss, G.ravel()

    res = minimize(
        _fg, np.zeros(D * n_cls, dtype=np.float64),
        jac=True, method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-12},
    )
    W = np.asarray(res.x, dtype=np.float64).reshape(D, n_cls)
    if not np.isfinite(W).all():
        raise RuntimeError(f"Non-finite W from L-BFGS-B: {res.message}")
    return W


def _fit_nested_embed_offset_probe(F, oof_d, y, prompts, tr_emb, te_emb, te_ok,
                                   lam_w: float = 1.0, *,
                                   oof_lp: np.ndarray | None = None,
                                   nested_sa: list[dict] | None = None,
                                   tr_ok=None) -> dict:
    """Strict Outer-5 x Inner-4 x Inner-3 leak-free embedding offset probe.

    Matches ``run_v55_embed_fisher.py`` & Codex P0 bit-for-bit:
      - Outer fold k fits ``W_k`` on ``tr_k`` using inner-4 Stage-A OOF ``A_tr_k``
        and fold-``tr_k`` mean-centered L2-normalized embeddings, scoring
        ``Z_oof[va_k] = X_va_k @ W_k``.
      - Inner-4 x Inner-3 produces strictly leak-free ``Z_tr_k`` inside ``tr_k``
        so Stage-3c Fisher-orthogonal fitting on ``tr_k`` never sees ``va_k``.
      - Full-train deploy fits ``W_full`` on all rows with 5-fold Stage-A
        ``oof_lp`` as offset, scoring ``Z_test[te_ok] = X_test[te_ok] @ W_full``
        and strictly zeroing ``Z_test[~te_ok] = 0.0``.
    Accepts either single arrays ``(tr_emb, te_emb, te_ok)`` or sequences of
    blocks (for ``concat`` mode with ``1/sqrt(M)`` L2-norm concatenation).
    """
    if isinstance(tr_emb, (list, tuple)):
        tr_blocks = [np.asarray(b, dtype=np.float64) for b in tr_emb]
        te_blocks = [np.asarray(b, dtype=np.float64) for b in te_emb]
        te_ok_raw = list(te_ok)
    else:
        tr_blocks = [np.asarray(tr_emb, dtype=np.float64)]
        te_blocks = [np.asarray(te_emb, dtype=np.float64)]
        te_ok_raw = [te_ok]
    if tr_ok is None:
        tr_ok_list = [
            np.isfinite(b).all(axis=1)
            & (np.linalg.norm(np.where(np.isfinite(b), b, 0.0), axis=1) > 1e-6)
            for b in tr_blocks
        ]
    elif isinstance(tr_ok, (list, tuple)) and len(tr_ok) == len(tr_blocks) \
            and not isinstance(tr_ok[0], (bool, np.bool_)):
        tr_ok_list = [
            np.asarray(m, dtype=bool).ravel() & np.isfinite(b).all(axis=1)
            for m, b in zip(tr_ok, tr_blocks)
        ]
    else:
        m0 = np.asarray(tr_ok, dtype=bool).ravel()
        tr_ok_list = [m0 & np.isfinite(b).all(axis=1) for b in tr_blocks]
    te_ok_list = [
        (np.isfinite(b).all(axis=1)
         & (np.linalg.norm(np.where(np.isfinite(b), b, 0.0), axis=1) > 1e-6))
        if m is None else (np.asarray(m, dtype=bool).ravel() & np.isfinite(b).all(axis=1))
        for m, b in zip(te_ok_raw, te_blocks)
    ]
    tr_ok_joint = np.logical_and.reduce(tr_ok_list)
    te_ok_joint = np.logical_and.reduce(te_ok_list)

    y_arr = np.asarray(y, dtype=np.int64).ravel()
    N = int(y_arr.size)
    N_te = int(te_blocks[0].shape[0])
    if nested_sa is None:
        nested_sa = _build_nested_stage_a_folds(F, oof_d, y_arr, prompts, lam_alpha=LAM_ALPHA)
    if oof_lp is None:
        if nested_sa:
            oof_lp = np.zeros((N, C), dtype=np.float64)
            for f_info in nested_sa:
                oof_lp[f_info["va5"]] = f_info["A_va5"]
        else:
            _, _, oof_lp = F["fit_simplex_global_temp"](
                oof_d, y_arr, prompts, lam_alpha=LAM_ALPHA)
    base_full_oof = np.asarray(oof_lp, dtype=np.float64)

    Z_oof = np.zeros((N, C), dtype=np.float64)
    fold_z: list[tuple[np.ndarray, np.ndarray]] = []
    for f_info in nested_sa:
        tr5 = f_info["tr5"]
        va5 = f_info["va5"]
        A_tr5_oof = f_info["A_tr5_oof"]
        tr5_ok_l = [m[tr5] for m in tr_ok_list]
        va5_ok_l = [m[va5] for m in tr_ok_list]
        tr5_ok_j = tr_ok_joint[tr5]
        va5_ok_j = tr_ok_joint[va5]
        X_tr5, X_va5 = _prep_centered_l2_blocks(
            [b[tr5] for b in tr_blocks], [b[va5] for b in tr_blocks],
            tr_ok_list=tr5_ok_l, ev_ok_list=va5_ok_l)
        W5 = _fit_emb_offset_W(X_tr5, A_tr5_oof, y_arr[tr5], lam_w=lam_w, row_mask=tr5_ok_j)
        Z_va5 = np.zeros((len(va5), C), dtype=np.float64)
        if va5_ok_j.any():
            Z_va5[va5_ok_j] = X_va5[va5_ok_j] @ W5
        Z_oof[va5] = Z_va5

        Z_tr5 = np.zeros((len(tr5), C), dtype=np.float64)
        for tr4, va4, A_tr4_oof in f_info["inner4"]:
            idx_tr4 = tr5[tr4]
            idx_va4 = tr5[va4]
            tr4_ok_l = [m[idx_tr4] for m in tr_ok_list]
            va4_ok_l = [m[idx_va4] for m in tr_ok_list]
            tr4_ok_j = tr_ok_joint[idx_tr4]
            va4_ok_j = tr_ok_joint[idx_va4]
            X_tr4, X_va4 = _prep_centered_l2_blocks(
                [b[idx_tr4] for b in tr_blocks], [b[idx_va4] for b in tr_blocks],
                tr_ok_list=tr4_ok_l, ev_ok_list=va4_ok_l)
            W4 = _fit_emb_offset_W(X_tr4, A_tr4_oof, y_arr[idx_tr4], lam_w=lam_w, row_mask=tr4_ok_j)
            if va4_ok_j.any():
                Z_tr5[va4[va4_ok_j]] = X_va4[va4_ok_j] @ W4
        fold_z.append((Z_tr5, Z_va5))

    Z_test = np.zeros((N_te, C), dtype=np.float64)
    if tr_ok_joint.any() and te_ok_joint.any():
        X_full, X_te_ok = _prep_centered_l2_blocks(
            tr_blocks, [b[te_ok_joint] for b in te_blocks],
            tr_ok_list=tr_ok_list,
            ev_ok_list=[np.ones(int(te_ok_joint.sum()), dtype=bool) for _ in te_blocks])
        W_full = _fit_emb_offset_W(X_full, base_full_oof, y_arr, lam_w=lam_w, row_mask=tr_ok_joint)
        Z_test[te_ok_joint] = X_te_ok @ W_full
    Z_test[~te_ok_joint] = 0.0
    return {
        "Z_oof": Z_oof,
        "Z_test": Z_test,
        "fold_z": fold_z,
        "te_ok": te_ok_joint,
        "dim_total": int(sum(int(b.shape[1]) for b in tr_blocks)),
        "te_ok_count": int(te_ok_joint.sum()),
        "te_total": int(N_te),
    }


def _fit_shrink_lda_delta(
    blocks_tr: Sequence[np.ndarray],
    y_tr: np.ndarray,
    blocks_ev: Sequence[np.ndarray],
    n_cls: int = C,
    alpha: float = 0.50,
    tr_ok_list: Sequence[np.ndarray] | None = None,
    ev_ok_list: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-leakage Shrink-LDA residual (row zero-centered, NO class intercept/prior).

    Matches ``run_v57_lda768_shootout.py`` bit-for-bit:
      1. Center on valid train-split mean ``mu_raw`` and row L2-normalize.
      2. Compute per-class centroids ``mu_c`` on valid train rows.
      3. Shared within-class covariance ``Cov = (R^T R) / n_tr`` symmetrized.
      4. Shrinkage ``C_lam = (1 - alpha) * Cov + alpha * (tr(Cov) / D) * I``.
      5. Solve ``C_lam W = mu^T`` via Cholesky positive-definite solve (with
         safe ``lstsq`` fallback), score ``delta = X_ev @ W``, row-center,
         and strictly zero ``delta[~ev_ok] = 0.0``.
    """
    from scipy import linalg as sp_linalg

    X_tr, X_ev = _prep_centered_l2_blocks(
        blocks_tr, blocks_ev, tr_ok_list=tr_ok_list, ev_ok_list=ev_ok_list)
    n_ev = int(X_ev.shape[0])
    tr_ok_j = (np.ones(X_tr.shape[0], dtype=bool) if tr_ok_list is None
               else np.logical_and.reduce([np.asarray(m, dtype=bool).ravel() for m in tr_ok_list]))
    ev_ok_j = (np.ones(n_ev, dtype=bool) if ev_ok_list is None
               else np.logical_and.reduce([np.asarray(m, dtype=bool).ravel() for m in ev_ok_list]))
    X_fit = X_tr[tr_ok_j]
    y_fit = np.asarray(y_tr, dtype=np.int64).ravel()[tr_ok_j]
    n_tr, D = X_fit.shape
    delta = np.zeros((n_ev, int(n_cls)), dtype=np.float64)
    if n_tr == 0 or D == 0 or not ev_ok_j.any():
        return delta, 0.0
    mu = np.zeros((int(n_cls), D), dtype=np.float64)
    for c in range(int(n_cls)):
        m = (y_fit == c)
        if m.any():
            mu[c] = X_fit[m].mean(axis=0)
    R = X_fit - mu[y_fit]
    Cov = (R.T @ R) / float(n_tr)
    Cov = 0.5 * (Cov + Cov.T)
    tr_mean = float(np.trace(Cov)) / float(D)
    a = float(np.clip(alpha, 0.0, 1.0))
    C_lam = (1.0 - a) * Cov
    C_lam[np.diag_indices(D)] += a * tr_mean
    try:
        W = sp_linalg.solve(C_lam, mu.T, assume_a="pos")
        if W.shape != (D, int(n_cls)) or not np.isfinite(W).all():
            raise sp_linalg.LinAlgError("non-finite Shrink-LDA W")
    except Exception:
        W = np.linalg.lstsq(C_lam, mu.T, rcond=None)[0]
    if W.shape != (D, int(n_cls)) or not np.isfinite(W).all():
        raise RuntimeError(f"Non-finite Shrink-LDA W (alpha={a}, D={D})")
    d_ok = X_ev[ev_ok_j] @ W
    d_ok -= d_ok.mean(axis=1, keepdims=True)
    delta[ev_ok_j] = d_ok
    return delta, float(np.linalg.norm(W))


def _fit_nested_shrink_lda_probe(F, oof_d, y, prompts, tr_emb, te_emb, te_ok,
                                 alpha: float = 0.50, *,
                                 nested_sa: list[dict] | None = None,
                                 tr_ok=None) -> dict:
    """Strict Outer-5 x Inner-4 leak-free Shrink-LDA embedding probe + full-train deploy."""
    if isinstance(tr_emb, (list, tuple)):
        tr_blocks = [np.asarray(b, dtype=np.float64) for b in tr_emb]
        te_blocks = [np.asarray(b, dtype=np.float64) for b in te_emb]
        te_ok_raw = list(te_ok)
    else:
        tr_blocks = [np.asarray(tr_emb, dtype=np.float64)]
        te_blocks = [np.asarray(te_emb, dtype=np.float64)]
        te_ok_raw = [te_ok]
    if tr_ok is None:
        tr_ok_list = [
            np.isfinite(b).all(axis=1)
            & (np.linalg.norm(np.where(np.isfinite(b), b, 0.0), axis=1) > 1e-6)
            for b in tr_blocks
        ]
    elif isinstance(tr_ok, (list, tuple)) and len(tr_ok) == len(tr_blocks) \
            and not isinstance(tr_ok[0], (bool, np.bool_)):
        tr_ok_list = [
            np.asarray(m, dtype=bool).ravel() & np.isfinite(b).all(axis=1)
            for m, b in zip(tr_ok, tr_blocks)
        ]
    else:
        m0 = np.asarray(tr_ok, dtype=bool).ravel()
        tr_ok_list = [m0 & np.isfinite(b).all(axis=1) for b in tr_blocks]
    te_ok_list = [
        (np.isfinite(b).all(axis=1)
         & (np.linalg.norm(np.where(np.isfinite(b), b, 0.0), axis=1) > 1e-6))
        if m is None else (np.asarray(m, dtype=bool).ravel() & np.isfinite(b).all(axis=1))
        for m, b in zip(te_ok_raw, te_blocks)
    ]
    tr_ok_joint = np.logical_and.reduce(tr_ok_list)
    te_ok_joint = np.logical_and.reduce(te_ok_list)

    y_arr = np.asarray(y, dtype=np.int64).ravel()
    N = int(y_arr.size)
    N_te = int(te_blocks[0].shape[0])
    if nested_sa is None:
        nested_sa = _build_nested_stage_a_folds(F, oof_d, y_arr, prompts, lam_alpha=LAM_ALPHA)

    Z_oof = np.zeros((N, C), dtype=np.float64)
    fold_z: list[tuple[np.ndarray, np.ndarray]] = []
    for f_info in nested_sa:
        tr5 = f_info["tr5"]
        va5 = f_info["va5"]
        tr5_ok_l = [m[tr5] for m in tr_ok_list]
        va5_ok_l = [m[va5] for m in tr_ok_list]
        Z_va5, _ = _fit_shrink_lda_delta(
            [b[tr5] for b in tr_blocks], y_arr[tr5], [b[va5] for b in tr_blocks],
            n_cls=C, alpha=alpha, tr_ok_list=tr5_ok_l, ev_ok_list=va5_ok_l)
        Z_oof[va5] = Z_va5

        Z_tr5 = np.zeros((len(tr5), C), dtype=np.float64)
        for tr4, va4, _A_tr4_oof in f_info["inner4"]:
            idx_tr4 = tr5[tr4]
            idx_va4 = tr5[va4]
            tr4_ok_l = [m[idx_tr4] for m in tr_ok_list]
            va4_ok_l = [m[idx_va4] for m in tr_ok_list]
            Z_va4, _ = _fit_shrink_lda_delta(
                [b[idx_tr4] for b in tr_blocks], y_arr[idx_tr4], [b[idx_va4] for b in tr_blocks],
                n_cls=C, alpha=alpha, tr_ok_list=tr4_ok_l, ev_ok_list=va4_ok_l)
            Z_tr5[va4] = Z_va4
        fold_z.append((Z_tr5, Z_va5))

    Z_test = np.zeros((N_te, C), dtype=np.float64)
    w_norm_full = 0.0
    if tr_ok_joint.any() and te_ok_joint.any():
        Z_te_ok, w_norm_full = _fit_shrink_lda_delta(
            tr_blocks, y_arr, [b[te_ok_joint] for b in te_blocks],
            n_cls=C, alpha=alpha, tr_ok_list=tr_ok_list,
            ev_ok_list=[np.ones(int(te_ok_joint.sum()), dtype=bool) for _ in te_blocks])
        Z_test[te_ok_joint] = Z_te_ok
    Z_test[~te_ok_joint] = 0.0
    return {
        "Z_oof": Z_oof,
        "Z_test": Z_test,
        "fold_z": fold_z,
        "te_ok": te_ok_joint,
        "dim_total": int(sum(int(b.shape[1]) for b in tr_blocks)),
        "te_ok_count": int(te_ok_joint.sum()),
        "te_total": int(N_te),
        "w_norm_full": float(w_norm_full),
    }


def _apply_multi_orth_masked(base_test: np.ndarray, x_test: Sequence[np.ndarray],
                             deltas_test: Sequence[np.ndarray], fit: dict,
                             ok_masks: Sequence[np.ndarray]) -> np.ndarray:
    """Apply multi-orthogonal residual while strictly zeroing R[:, :, k] where ~ok_masks[k]."""
    A = np.asarray(base_test, dtype=np.float64)
    n, n_cls = A.shape
    K = len(deltas_test)
    if K == 0:
        return to_logprobs(A)
    beta = np.asarray(fit["beta"], dtype=np.float64).ravel()
    gamma = np.asarray(fit["gamma"], dtype=np.float64)
    scales = np.asarray(fit["scales"], dtype=np.float64).ravel()
    active = np.asarray(fit["active"], dtype=bool).ravel()
    Xtr = (np.stack([centered(np.asarray(x, dtype=np.float64)) for x in x_test], axis=2)
           if x_test else np.empty((n, n_cls, 0), dtype=np.float64))
    adj = np.zeros((n, n_cls), dtype=np.float64)
    for k in range(K):
        bk = float(beta[k])
        if bk == 0.0 or not active[k] or float(scales[k]) <= 1e-12:
            continue
        ok_k = np.asarray(ok_masks[k], dtype=bool).ravel()
        if not ok_k.any():
            continue
        uk = centered(np.asarray(deltas_test[k], dtype=np.float64))
        rk = uk / float(scales[k])
        if Xtr.shape[2] > 0:
            rk = rk - Xtr @ gamma[:, k]
        adj[ok_k] += bk * rk[ok_k]
    return to_logprobs(A + adj)


def stage3c_q38r4_residual(F, oof_d, test_d, oof_lp, test_lp, y, prompts,
                           train_ids, test_ids, extra_pairs=None,
                           embed_entries=None):
    """Multi-model Fisher-orthogonal Stage-2 residual on the frozen simplex.

    Collects every available Stage-2-minus-Stage-1 pair: the q38r4 pair
    (when its test delta exists, exactly as before) plus any Dec-2026
    NextGen/encoder ``full_best - stage1_best`` pairs supplied via
    ``extra_pairs`` by ``stage2_readers`` (only built under
    ``NTLLM_PREFER_OOS=1``).  When ``NTLLM_STAGE3C_EMBED_RESID=1`` and
    pure Stage-1 embeddings are supplied via ``embed_entries`` (filtered by
    ``NTLLM_STAGE3C_EMBED_SOURCES``, default ``"gemma4"``), also fits
    strictly leak-free Outer-5 x Inner-4 x Inner-3 nested embedding offset
    probes and fuses them jointly via Fisher-orthogonal Stage-3c.  Uses the
    multi-model cross-fitted fitter whenever available, falling back to the
    single-delta fitter on the first pair for older packages.  Applied only
    on a strict cross-fitted balanced-NLL gain with ``np.any(beta > 0)``.
    Absence is a loud no-op.
    """
    if oof_lp is None or test_lp is None:
        log("stage3c", status="skipped-no-base"); return oof_lp, test_lp
    use_multi = all(k in F for k in ("crossfit_multi_orthogonal_stage2_residual",
                                     "apply_multi_orthogonal_stage2_residual"))
    use_single = all(k in F for k in ("crossfit_orthogonal_stage2_residual",
                                      "apply_orthogonal_stage2_residual"))
    if not use_multi and not use_single:
        log("stage3c", status="skipped-no-orthogonal-fitters"); return oof_lp, test_lp
    try:
        # (label, centred-unscaled OOF delta, centred-unscaled test delta)
        pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
        extra_names = {
            str(item.get("name", "")) if isinstance(item, dict) else (str(item[4]) if len(item) > 4 else "")
            for item in (extra_pairs or [])
        }
        if "q38r4" not in extra_names:
            s1_path = find_file("oof__q38r4__stage1_on_train.npz")
            s2_path = find_file("oof__q38r4__oof.npz")
            if s1_path is None or s2_path is None:
                log("stage3c", status="q38r4-not-attached",
                    stage1=bool(s1_path), stage2=bool(s2_path))
            else:
                s1 = align_scores(s1_path, train_ids)
                s2 = align_scores(s2_path, train_ids)
                if s1 is None or s2 is None:
                    log("stage3c", status="q38r4-unaligned-oof")
                else:
                    s1_test = _npz_test_lp(s1_path, test_ids)
                    s2_test = _npz_test_lp(s2_path, test_ids)
                    if s1_test is None:
                        s1_test = test_d["q38r4_stage1"] if "q38r4_stage1" in test_d else test_d.get("q38r_stage1")
                    if s2_test is None:
                        s2_test = test_d["q38r4"] if "q38r4" in test_d else test_d.get("q38r")
                    if s1_test is None or s2_test is None:
                        log("stage3c", status="q38r4-no-test-delta",
                            s1_test=s1_test is not None, s2_test=s2_test is not None)
                    else:
                        d_oof, _ = _rms_centered_delta(s2, s1, scale=1.0)
                        d_test, _ = _rms_centered_delta(s2_test, s1_test, scale=1.0)
                        pairs.append(("q38r4", d_oof, d_test))
        if extra_pairs and os.environ.get("NTLLM_PREFER_OOS", "1") == "1":
            for item in extra_pairs:
                try:
                    if isinstance(item, dict):
                        label = str(item.get("name", "nextgen"))
                        p_s1, p_s2 = item["s1_oof"], item["s2_oof"]
                        p_s1t, p_s2t = item["s1_test"], item["s2_test"]
                    else:
                        label = str(item[4]) if len(item) > 4 else "nextgen"
                        p_s1, p_s2, p_s1t, p_s2t = item[0], item[1], item[2], item[3]
                    p_s1, p_s2 = np.asarray(p_s1, dtype=np.float64), np.asarray(p_s2, dtype=np.float64)
                    p_s1t, p_s2t = np.asarray(p_s1t, dtype=np.float64), np.asarray(p_s2t, dtype=np.float64)
                    if p_s1.shape != np.asarray(oof_lp).shape or p_s2.shape != p_s1.shape \
                            or p_s1t.shape != np.asarray(test_lp).shape \
                            or p_s2t.shape != p_s1t.shape \
                            or not np.isfinite(p_s1).all() or not np.isfinite(p_s2).all() \
                            or not np.isfinite(p_s1t).all() or not np.isfinite(p_s2t).all():
                        log("stage3c", reader=label, status="extra-pair-skipped-bad-shape")
                        continue
                    d_oof, _ = _rms_centered_delta(p_s2, p_s1, scale=1.0)
                    d_test, _ = _rms_centered_delta(p_s2t, p_s1t, scale=1.0)
                    pairs.append((label, d_oof, d_test))
                except Exception as exc:
                    log("stage3c", status="extra-pair-failed", err=repr(exc)[:140])

        names = [k for k in oof_d if k in test_d]
        x_oof = [centered(oof_d[k]) for k in names]
        x_test = [centered(test_d[k]) for k in names]
        base_oof = np.asarray(oof_lp, dtype=np.float64)
        base_test = np.asarray(test_lp, dtype=np.float64)

        # Optional 0-GPU nested Fisher-orthogonal embedding offset & Shrink-LDA residuals
        embed_resid_on = os.environ.get("NTLLM_STAGE3C_EMBED_RESID", "0").strip() == "1"
        lda_tokens = _lda_source_tokens()
        lda_resid_on = bool(lda_tokens)
        try:
            lda_alpha = float(os.environ.get("NTLLM_STAGE3C_LDA_ALPHA", "0.50") or "0.50")
            if not np.isfinite(lda_alpha) or not (0.0 <= lda_alpha <= 1.0):
                raise ValueError(f"bad lda_alpha={lda_alpha}")
        except Exception:
            log("stage3c", status="lda-bad-alpha-fallback-0.50")
            lda_alpha = 0.50
        lda_fixk = os.environ.get("NTLLM_STAGE3C_LDA_FIXK", "1").strip() == "1"

        emb_pairs_info: list[tuple[str, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = []
        lda_pairs_info: list[tuple[str, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = []
        nested_sa: list[dict] = []
        emb_mode = "separate"
        lam_w = 1.0
        t_emb0 = time.time()

        def _filter_valid_embeds(tokens: Sequence[str], tag_prefix: str) -> list[dict]:
            out_m = []
            for e in (embed_entries or []):
                if not isinstance(e, dict) or not _embed_source_matches(str(e.get("name", "")), tokens):
                    continue
                try:
                    tr_e = np.asarray(e["tr_emb"], dtype=np.float64)
                    te_e = np.asarray(e["te_emb"], dtype=np.float64)
                    if (tr_e.ndim == 2 and te_e.ndim == 2
                            and int(tr_e.shape[0]) == int(base_oof.shape[0])
                            and int(te_e.shape[0]) == int(base_test.shape[0])
                            and int(tr_e.shape[1]) > 0
                            and int(tr_e.shape[1]) == int(te_e.shape[1])):
                        out_m.append(e)
                    else:
                        log("stage3c", reader=str(e.get("name", "")),
                            status=f"{tag_prefix}-skipped-bad-shape",
                            tr_shape=tr_e.shape, te_shape=te_e.shape)
                except Exception as exc:
                    log("stage3c", reader=str(e.get("name", "")),
                        status=f"{tag_prefix}-skipped-invalid", err=repr(exc)[:120])
            return out_m

        matched_log: list[dict] = []
        matched_lda: list[dict] = []
        if embed_entries and names:
            if embed_resid_on:
                emb_tokens = _embed_source_tokens()
                try:
                    lam_w = float(os.environ.get("NTLLM_STAGE3C_EMBED_LAM", "1.0") or "1.0")
                    if not np.isfinite(lam_w) or lam_w <= 0.0:
                        raise ValueError(f"bad lam_w={lam_w}")
                except Exception:
                    log("stage3c", status="embed-bad-lam-fallback-1.0")
                    lam_w = 1.0
                emb_mode = (os.environ.get("NTLLM_STAGE3C_EMBED_MODE", "separate") or "separate").strip().lower()
                if emb_mode not in ("separate", "concat"):
                    log("stage3c", status="embed-bad-mode-fallback-separate", mode=emb_mode)
                    emb_mode = "separate"
                matched_log = _filter_valid_embeds(emb_tokens, "embed")
                if not matched_log:
                    log("stage3c", status="embed-no-match", sources=emb_tokens,
                        available=[str(e.get("name", "")) for e in embed_entries if isinstance(e, dict)])
            if lda_resid_on:
                matched_lda = _filter_valid_embeds(lda_tokens, "lda")
                if not matched_lda:
                    log("stage3c", status="lda-no-match", sources=lda_tokens,
                        available=[str(e.get("name", "")) for e in embed_entries if isinstance(e, dict)])

            if matched_log or matched_lda:
                sa_oof_d = {k: oof_d[k] for k in names}
                nested_sa = _build_nested_stage_a_folds(F, sa_oof_d, y, prompts, lam_alpha=LAM_ALPHA)

            if matched_log:
                if emb_mode == "concat":
                    g_name = (str(matched_log[0]["name"]) if len(matched_log) == 1
                              else "emb_concat_" + "_".join(
                                  str(e["name"]).removeprefix("emb_") for e in matched_log))
                    groups = [(g_name, matched_log)]
                else:
                    groups = [(str(e["name"]), [e]) for e in matched_log]
                for g_name, g_entries in groups:
                    try:
                        tr_list = [e["tr_emb"] for e in g_entries]
                        te_list = [e["te_emb"] for e in g_entries]
                        te_ok_list = [e.get("te_ok") for e in g_entries]
                        tr_ok_vals = [e.get("tr_ok") for e in g_entries]
                        tr_ok_arg = (tr_ok_vals if all(v is not None for v in tr_ok_vals)
                                     else None)
                        if len(g_entries) == 1:
                            probe = _fit_nested_embed_offset_probe(
                                F, sa_oof_d, y, prompts,
                                tr_list[0], te_list[0], te_ok_list[0],
                                lam_w=lam_w, oof_lp=base_oof, nested_sa=nested_sa,
                                tr_ok=(tr_ok_arg[0] if tr_ok_arg is not None else None))
                        else:
                            probe = _fit_nested_embed_offset_probe(
                                F, sa_oof_d, y, prompts,
                                tr_list, te_list, te_ok_list,
                                lam_w=lam_w, oof_lp=base_oof, nested_sa=nested_sa,
                                tr_ok=tr_ok_arg)
                        z_oof = probe["Z_oof"]
                        z_test = probe["Z_test"]
                        te_ok_j = probe["te_ok"]
                        if not np.isfinite(z_oof).all() or not np.isfinite(z_test).all():
                            log("stage3c", reader=g_name, status="embed-skipped-nonfinite")
                            continue
                        d_oof_z, _ = _rms_centered_delta(z_oof, np.zeros_like(z_oof), scale=1.0)
                        d_test_z, _ = _rms_centered_delta(z_test, np.zeros_like(z_test), scale=1.0)
                        d_test_z[~te_ok_j] = 0.0
                        emb_pairs_info.append((g_name, d_oof_z, d_test_z, probe["fold_z"], te_ok_j))
                        log("stage3c", reader=g_name, status="embed-probe-ok",
                            dim=probe["dim_total"], mode=emb_mode, lam=lam_w,
                            te_ok=f"{probe['te_ok_count']}/{probe['te_total']}")
                    except Exception as exc:
                        log("stage3c", reader=g_name, status="embed-probe-failed",
                            err=repr(exc)[:140])

            if matched_lda:
                for e in matched_lda:
                    l_name = f"lda_{str(e['name'])}"
                    try:
                        probe = _fit_nested_shrink_lda_probe(
                            F, sa_oof_d, y, prompts,
                            e["tr_emb"], e["te_emb"], e.get("te_ok"),
                            alpha=lda_alpha, nested_sa=nested_sa,
                            tr_ok=e.get("tr_ok"))
                        z_oof = probe["Z_oof"]
                        z_test = probe["Z_test"]
                        te_ok_j = probe["te_ok"]
                        if not np.isfinite(z_oof).all() or not np.isfinite(z_test).all():
                            log("stage3c", reader=l_name, status="lda-skipped-nonfinite")
                            continue
                        d_oof_z, _ = _rms_centered_delta(z_oof, np.zeros_like(z_oof), scale=1.0)
                        d_test_z, _ = _rms_centered_delta(z_test, np.zeros_like(z_test), scale=1.0)
                        d_test_z[~te_ok_j] = 0.0
                        lda_pairs_info.append((l_name, d_oof_z, d_test_z, probe["fold_z"], te_ok_j))
                        log("stage3c", reader=l_name, status="lda-probe-ok",
                            dim=probe["dim_total"], alpha=lda_alpha,
                            w_norm=round(probe["w_norm_full"], 4),
                            te_ok=f"{probe['te_ok_count']}/{probe['te_total']}")
                    except Exception as exc:
                        log("stage3c", reader=l_name, status="lda-probe-failed",
                            err=repr(exc)[:140])

        all_emb_info = emb_pairs_info + lda_pairs_info
        n_lda = len(lda_pairs_info)
        if not pairs and not all_emb_info:
            log("stage3c", status="skipped-no-pairs"); return oof_lp, test_lp
        before = _balanced_nll(base_oof, y)

        def _resolve_k_pen(d_list: Sequence[np.ndarray]) -> int | None:
            if not (lda_fixk and n_lda > 0):
                return None
            total_k = len(d_list)
            lda_start = total_k - n_lda
            n_act_all = 0
            n_act_lda = 0
            for idx_d, d_arr in enumerate(d_list):
                dc = np.asarray(d_arr, dtype=np.float64)
                dc = dc - dc.mean(axis=1, keepdims=True)
                if dc.size and float(np.sqrt(np.mean(dc * dc))) > 1e-12:
                    n_act_all += 1
                    if idx_d >= lda_start:
                        n_act_lda += 1
            return max(1, n_act_all - n_act_lda)

        fit_multi_fn = F.get("fit_multi_orthogonal_stage2_residual")
        supports_k_pen = (
            fit_multi_fn is not None
            and "penalty_k_override" in inspect.signature(fit_multi_fn).parameters
        )
        if use_multi and all_emb_info and nested_sa and (fit_multi_fn is not None):
            all_names = [p[0] for p in pairs] + [e[0] for e in all_emb_info]
            y_arr = np.asarray(y, dtype=np.int64).ravel()
            prompts_arr = np.asarray(prompts).ravel()
            oof_after = np.zeros_like(base_oof)
            fold_betas: list[np.ndarray] = []
            for fi, f_info in enumerate(nested_sa):
                tr5 = f_info["tr5"]
                va5 = f_info["va5"]
                A_tr5 = f_info["A_tr5_oof"]
                A_va5 = f_info["A_va5"]
                d_tr = [d[tr5] for _, d, _ in pairs] + [e[3][fi][0] for e in all_emb_info]
                d_va = [d[va5] for _, d, _ in pairs] + [e[3][fi][1] for e in all_emb_info]
                k_pen_tr = _resolve_k_pen(d_tr)
                fit_kw = {"prompts": prompts_arr[tr5]}
                if k_pen_tr is not None and supports_k_pen:
                    fit_kw["penalty_k_override"] = k_pen_tr
                fit_tr = fit_multi_fn(
                    A_tr5, [x[tr5] for x in x_oof], d_tr, y_arr[tr5], **fit_kw)
                fold_betas.append(np.asarray(fit_tr["beta"], dtype=np.float64).ravel())
                oof_after[va5] = F["apply_multi_orthogonal_stage2_residual"](
                    A_va5, [x[va5] for x in x_oof], d_va, fit_tr)
            oof_after = to_logprobs(oof_after)
            d_full_oof = [d for _, d, _ in pairs] + [e[1] for e in all_emb_info]
            d_full_test = [d for _, _, d in pairs] + [e[2] for e in all_emb_info]
            k_pen_full = _resolve_k_pen(d_full_oof)
            full_kw = {"prompts": prompts_arr}
            if k_pen_full is not None and supports_k_pen:
                full_kw["penalty_k_override"] = k_pen_full
            full = fit_multi_fn(
                base_oof, x_oof, d_full_oof, y_arr, **full_kw)
            beta = np.asarray(full.get("beta", []), dtype=np.float64).ravel() \
                if isinstance(full, dict) else np.empty(0)
            after = _balanced_nll(oof_after, y)
            if not np.any(beta > 0) or not np.isfinite(after) or after >= before - 1e-12:
                log("stage3c", status="skipped-no-cv-gain",
                    beta=[round(float(b), 4) for b in beta],
                    pairs=all_names, k_pen=k_pen_full,
                    nll_before=round(float(before), 6), nll_after=round(float(after), 6))
                return oof_lp, test_lp
            te_ok_masks = ([np.ones(len(test_ids), dtype=bool) for _ in pairs]
                           + [e[4] for e in all_emb_info])
            if all(bool(m.all()) for m in te_ok_masks):
                cand = to_logprobs(F["apply_multi_orthogonal_stage2_residual"](
                    base_test, x_test, d_full_test, full))
            else:
                cand = _apply_multi_orth_masked(
                    base_test, x_test, d_full_test, full, te_ok_masks)
            write_submission(test_ids, cand, "stage3c-multi-orth-embed")
            fold_b_mean = (np.mean(np.stack(fold_betas, axis=0), axis=0)
                           if fold_betas else beta)
            log("stage3c", status="ok-multi-embed",
                beta=[round(float(b), 4) for b in beta],
                beta_cv=[round(float(b), 4) for b in fold_b_mean],
                pairs=all_names,
                embed_mode=emb_mode, embed_lam=round(lam_w, 4),
                lda_sources=lda_tokens, lda_alpha=round(lda_alpha, 4),
                lda_fixk=lda_fixk, k_pen=full.get("k_pen", k_pen_full),
                nll_before=round(float(before), 6), nll_after=round(float(after), 6),
                readers=len(names), embed_s=round(time.time() - t_emb0, 2))
            return oof_after, cand
        te_ok_fallback = [np.ones(len(test_ids), dtype=bool) for _ in pairs]
        if all_emb_info:
            pairs.extend((e[0], e[1], e[2]) for e in all_emb_info)
            te_ok_fallback.extend(e[4] for e in all_emb_info)
        if use_multi:
            d_oof_list = [d for _, d, _ in pairs]
            cf_fn = F["crossfit_multi_orthogonal_stage2_residual"]
            cf_kw = {}
            k_pen_cf = _resolve_k_pen(d_oof_list)
            if k_pen_cf is not None and "penalty_k_override" in inspect.signature(cf_fn).parameters:
                cf_kw["penalty_k_override"] = k_pen_cf
            fit = cf_fn(base_oof, x_oof, d_oof_list, y, prompts, **cf_kw)
            full = fit.get("fit", fit) if isinstance(fit, dict) else {}
            beta = np.asarray(full.get("beta", []), dtype=np.float64).ravel() \
                if isinstance(full, dict) else np.empty(0)
            oof_after = np.asarray(fit.get("oof_lp", oof_lp), dtype=np.float64) \
                if isinstance(fit, dict) else base_oof
            after = _balanced_nll(oof_after, y)
            if not np.any(beta > 0) or not np.isfinite(after) or after >= before - 1e-12:
                log("stage3c", status="skipped-no-cv-gain",
                    beta=[round(float(b), 4) for b in beta],
                    pairs=[p[0] for p in pairs],
                    nll_before=round(float(before), 6), nll_after=round(float(after), 6))
                return oof_lp, test_lp
            d_test_list = [d for _, _, d in pairs]
            if all(bool(m.all()) for m in te_ok_fallback):
                cand = to_logprobs(F["apply_multi_orthogonal_stage2_residual"](
                    base_test, x_test, d_test_list, full))
            else:
                cand = _apply_multi_orth_masked(
                    base_test, x_test, d_test_list, full, te_ok_fallback)
            write_submission(test_ids, cand, "stage3c-multi-orth")
            log("stage3c", status="ok-multi",
                beta=[round(float(b), 4) for b in beta], pairs=[p[0] for p in pairs],
                nll_before=round(float(before), 6), nll_after=round(float(after), 6),
                readers=len(names))
            return oof_after, cand
        # Legacy single-delta fallback (first pair only), RMS-normalised.
        label, d_oof_raw, d_test_raw = pairs[0]
        scale = float(np.sqrt(np.mean(d_oof_raw * d_oof_raw))) if d_oof_raw.size else 0.0
        if not np.isfinite(scale) or scale <= 0:
            log("stage3c", status="skipped-degenerate-delta", pair=label)
            return oof_lp, test_lp
        d0_oof = d_oof_raw / scale
        fit = F["crossfit_orthogonal_stage2_residual"](
            base_oof, x_oof, d0_oof, y, prompts)
        full = fit.get("fit", fit) if isinstance(fit, dict) else {}
        beta = float(full.get("beta", 0.0)) if isinstance(full, dict) else 0.0
        oof_after = np.asarray(fit.get("oof_lp", oof_lp), dtype=np.float64) \
            if isinstance(fit, dict) else base_oof
        after = _balanced_nll(oof_after, y)
        if beta <= 0 or not np.isfinite(after) or after >= before - 1e-12:
            log("stage3c", status="skipped-no-cv-gain", pair=label, beta=round(beta, 4),
                nll_before=round(float(before), 6), nll_after=round(float(after), 6))
            return oof_lp, test_lp
        cand = to_logprobs(F["apply_orthogonal_stage2_residual"](
            base_test, x_test, d_test_raw / scale, full))
        write_submission(test_ids, cand, "stage3c-q38r4-orth")
        log("stage3c", status="ok", pair=label, beta=round(beta, 4),
            nll_before=round(float(before), 6), nll_after=round(float(after), 6),
            readers=len(names))
        return oof_after, cand
    except Exception as exc:
        log("stage3c", status="failed", err=repr(exc)[:160])
        return oof_lp, test_lp


def stage2_readers(test_csv, train_ids, test_ids, resid_sink=None, embed_sink=None):
    """Exact infer_lora{,5}/t6a readers + optional ModernBERT/Gemma-4.

    ``resid_sink`` (optional list) collects NextGen ``full - stage15``
    single-or-lp OOF/test pairs for the Stage-3c multi-model residual;
    populated only under ``NTLLM_PREFER_OOS=1`` when both checkpoints and
    both OOF files exist (both checkpoints scored in one base load).
    ``embed_sink`` (optional list) collects pure Stage-1 embeddings from
    NextGen/encoder readers (and opt-in Qwen3-Embedding-8B) for the
    Stage-3c nested Fisher-orthogonal embedding residual.
    """
    SCRATCH.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    def _maybe_collect_embed(emb_name: str, tr_npz: Path, te_npz: Path, tag: str) -> None:
        if embed_sink is None:
            return
        try:
            tr_E, tr_ok = _align_embeds(tr_npz, train_ids)
            if tr_E is None or tr_ok is None or not tr_ok.any():
                return
            te_E, te_ok = _align_embeds(te_npz, test_ids)
            if te_E is None or te_ok is None or int(tr_E.shape[1]) != int(te_E.shape[1]):
                return
            if not tr_ok.all():
                log("stage2", reader=tag, status="embed-partial-train",
                    emb_name=emb_name, tr_ok=f"{int(tr_ok.sum())}/{len(tr_ok)}")
            if not te_ok.any():
                log("stage2", reader=tag, status="embed-skipped-no-valid-test",
                    emb_name=emb_name)
                return
            embed_sink.append({
                "name": emb_name,
                "tr_emb": tr_E,
                "tr_ok": tr_ok,
                "te_emb": te_E,
                "te_ok": te_ok,
            })
            log("stage2", reader=tag, status="embed-collected",
                emb_name=emb_name, dim=int(tr_E.shape[1]),
                te_ok=f"{int(te_ok.sum())}/{len(te_ok)}")
        except Exception as exc:
            log("stage2", reader=tag, status="embed-failed", err=repr(exc)[:140])
    # Zero-train-exposure lexical readers first: pure CPU (~seconds), so
    # they reach the Stage-A simplex even if heavy GPU readers budget out.
    try:
        _lex_oof, _lex_test = stage2_lexical_readers(test_csv, train_ids, test_ids)
    except Exception as exc:
        log("stage2", stage="lexical", status="failed", err=repr(exc)[:160])
        _lex_oof, _lex_test = {}, {}
    prep_bnb()  # before infer_lora5 / ModernBERT / Gemma (PYTHONPATH in run_cmd)
    oof_d, test_d, dual_d = {}, {}, {}
    oof_d.update(_lex_oof); test_d.update(_lex_test)
    # Optional zero-slot Qwen3-Embedding-8B linear+diff head (0.05s CPU on Stage-1 embeddings)
    try:
        eh_p = find_file("qwen3_emb_head_v1.npz")
        e_test_p = SCRATCH / "qwen3_emb_test.npy"
        if eh_p is not None and e_test_p.is_file():
            eoof_p = eh_p.parent / "oof_s1_oos.npz"
            if not eoof_p.is_file():
                eoof_p = eh_p.parent / "qwen3_emb_oof_s1_oos.npz"
            if eoof_p.is_file():
                e_oof = align_scores(eoof_p, train_ids)
                E_te = np.load(e_test_p).astype(np.float64)
                with _load_npz(eh_p) as zh:
                    W_e = np.asarray(zh["W"], dtype=np.float64)
                    b_e = np.asarray(zh["b"], dtype=np.float64).ravel()
                    lbl_e = [str(x) for x in zh["labels"].tolist()] if "labels" in zh.files else list(LABELS)
                if e_oof is not None and E_te.shape == (len(test_ids), W_e.shape[1]) and set(lbl_e) == set(LABELS):
                    perm_e = [lbl_e.index(s) for s in LABELS]
                    W_e = W_e[perm_e]; b_e = b_e[perm_e]
                    lp_e = to_logprobs(E_te @ W_e.T + b_e)
                    if np.isfinite(lp_e).all():
                        oof_d["qwen3_emb_head"] = e_oof
                        test_d["qwen3_emb_head"] = lp_e
                        log("stage2", reader="qwen3_emb_head", status="ok", dim=int(W_e.shape[1]))
    except Exception as exc:
        log("stage2", reader="qwen3_emb_head", status="failed", err=repr(exc)[:140])
    for name, wfile, tokens, script, otok in READERS:
        if otok == "q25_v5e2" and os.environ.get("NTLLM_INCLUDE_Q25", "0") != "1":
            log("stage2", reader=name, status="skipped-q25-disabled"); continue
        if otok == "q14_gfl" and os.environ.get("NTLLM_SKIP_Q14_GFL", "0") == "1":
            log("stage2", reader=name, status="skipped-q14-gfl-disabled"); continue
        if otok == "q14_seth" and os.environ.get("NTLLM_SKIP_Q14_SETH", "0") == "1":
            log("stage2", reader=name, status="skipped-q14-seth-disabled"); continue
        if otok == "q8_mix" and os.environ.get("NTLLM_SKIP_Q8_MIX", "0") == "1":
            log("stage2", reader=name, status="skipped-q8-mix-disabled"); continue
        if not has_time(120):
            log("stage2", status="budget-skip", reader=name); break
        oof = reader_oof(otok, train_ids)
        if oof is None:
            log("stage2", reader=name, status="no-full-oof"); continue
        lp = infer_lora_one(name, script, wfile, base_for(*tokens), test_csv, test_ids)
        if lp is not None:
            oof_d[name], test_d[name] = oof, lp
    if os.environ.get("NTLLM_SKIP_Q38R", "0") == "1":
        log("stage2", reader="q38r", status="skipped-q38r-disabled")
    elif has_time(120):
        prefer_oos_q38 = os.environ.get("NTLLM_PREFER_OOS", "1") == "1"
        skip_q38r_s2 = os.environ.get("NTLLM_SKIP_Q38R_S2", "0") == "1"
        q38r_s2_max_rows = int(os.environ.get("NTLLM_Q38R_S2_MAX_ROWS", "0") or "0")
        if not skip_q38r_s2 and q38r_s2_max_rows > 0 and len(test_ids) > q38r_s2_max_rows:
            skip_q38r_s2 = True
            log("stage2", reader="q38r", status="q38r-s2-auto-disabled-large-test",
                n_test=len(test_ids), max_rows=q38r_s2_max_rows)
        tf_major = _transformers_major()

        def _q38r_legacy_fallback(t_name, wfile, base_dir, args_name=None):
            if tf_major >= 5:
                log("stage2", reader="q38r", target=t_name,
                    status="dual-failed-skip-legacy-infer-lora5-on-tf5",
                    transformers_major=tf_major)
                return None
            log("stage2", reader="q38r", target=t_name,
                status="dual-fallback-to-infer-lora-one")
            return infer_lora_one(t_name, "infer_lora5.py", wfile,
                                  base_dir, test_csv, test_ids, args_name=args_name)

        oof = reader_oof("q38r", train_ids)
        if oof is None:
            log("stage2", reader="q38r", status="no-full-oof")
        else:
            base = assemble_q27()
            if prefer_oos_q38 and find_file("q38r__stage1.pt") is not None:
                if skip_q38r_s2:
                    log("stage2", reader="q38r",
                        status="q38r-s2-disabled-single-pass-s1-only")
                    s2_oof = None
                    s2_state = None
                else:
                    s2_oof_p = find_file("oof__q38r4__oof.npz") if resid_sink is not None else None
                    s2_oof = align_scores(s2_oof_p, train_ids) if s2_oof_p is not None else None
                    s2_state = find_file("q38r__full.pt") if s2_oof is not None else None
                lp_s1 = lp_s2 = None
                if base is not None and s2_state is not None:
                    dual_res, dual_ok = infer_lora5_multi(
                        base, "q38r",
                        [("q38r_stage1", "q38r__stage1.pt", WORK / "lp_q38r_stage1.npy"),
                         ("q38r", "q38r__full.pt", WORK / "lp_q38r.npy")],
                        test_csv, test_ids)
                    lp_s1 = dual_res.get("q38r_stage1")
                    lp_s2 = dual_res.get("q38r")
                    if lp_s1 is None:
                        lp_s1 = _q38r_legacy_fallback(
                            "q38r_stage1", "q38r__stage1.pt", base, args_name="q38r")
                    if lp_s1 is not None and lp_s2 is None and not dual_ok and has_time(120):
                        lp_s2 = _q38r_legacy_fallback("q38r", "q38r__full.pt", base)
                elif base is not None:
                    res1, _ = infer_lora5_multi(
                        base, "q38r",
                        [("q38r_stage1", "q38r__stage1.pt", WORK / "lp_q38r_stage1.npy")],
                        test_csv, test_ids)
                    lp_s1 = res1.get("q38r_stage1")
                    if lp_s1 is None:
                        lp_s1 = _q38r_legacy_fallback(
                            "q38r_stage1", "q38r__stage1.pt", base, args_name="q38r")
                if lp_s1 is not None:
                    oof_d["q38r"], test_d["q38r"] = oof, lp_s1
                if resid_sink is not None and s2_oof is not None and lp_s1 is not None and lp_s2 is not None:
                    resid_sink.append({"name": "q38r4", "s1_oof": oof, "s2_oof": s2_oof,
                                       "s1_test": lp_s1, "s2_test": lp_s2})
                    log("stage2", reader="q38r4", status="resid-pair-collected-s1-s2")
            elif base is not None:
                res_full, _ = infer_lora5_multi(
                    base, "q38r",
                    [("q38r", "q38r__full.pt", WORK / "lp_q38r.npy")],
                    test_csv, test_ids)
                lp = res_full.get("q38r")
                if lp is None:
                    lp = _q38r_legacy_fallback("q38r", "q38r__full.pt", base)
                if lp is not None:
                    oof_d["q38r"], test_d["q38r"] = oof, lp
    # Auto-discover ALL attached encoder readers (ModernBERT-large,
    # DeBERTa-v3-large, BGE-M3, etc.). S1 purity under NTLLM_PREFER_OOS=1
    # (default): a dataset with BOTH stage1_best+oof_s1_oos.npz AND
    # full_best+oof_logits.npz routes stage1 into Stage-A and registers
    # (full_best - stage1_best) in resid_sink for Stage-3c. An S2-only
    # encoder is admitted to Stage-A only when
    # NTLLM_ALLOW_S2_ENCODERS_IN_STAGE_A allows it (default "0" when
    # NTLLM_PREFER_OOS=1, "1" when NTLLM_PREFER_OOS=0), logged loudly.
    prefer_oos = os.environ.get("NTLLM_PREFER_OOS", "1") == "1"
    allow_s2_enc = os.environ.get(
        "NTLLM_ALLOW_S2_ENCODERS_IN_STAGE_A",
        "0" if prefer_oos else "1") == "1"
    enc_roots: dict[str, dict] = {}
    _enc_seen: set[Path] = set()
    for p in sorted((q for q in index_files()
                     if q.name in ("oof_logits.npz", "oof_s1_oos.npz")), key=str):
        root = p.parent
        if root in _enc_seen:
            continue
        _enc_seen.add(root)
        s1_dir = root / "stage1_best"
        s1_ckpt = s1_dir if s1_dir.is_dir() else None
        s2_ckpt = root / "full_best" if (root / "full_best").is_dir() else root
        has_s1 = s1_ckpt is not None and (root / "oof_s1_oos.npz").is_file()
        has_s2 = (root / "oof_logits.npz").is_file()
        is_enc = False
        for cfg_dir in (s1_ckpt, root / "full_best", root):
            if cfg_dir is None:
                continue
            cfg_p = cfg_dir / "config.json"
            if cfg_p.is_file():
                try:
                    if json.loads(cfg_p.read_text()).get("format") == "ntllm-encoder-reader-v1":
                        is_enc = True; break
                except Exception:
                    pass
        if not is_enc and any(t in str(p).lower()
                              for t in ("modernbert", "deberta", "bge-m3", "bge_m3")):
            is_enc = True
        if not is_enc:
            continue
        hf_base = root / "hf_base"
        if not ((hf_base / "config.json").is_file() and (
            (hf_base / "tokenizer.json").is_file()
            or (hf_base / "spm.model").is_file()
            or (hf_base / "sentencepiece.bpe.model").is_file()
        )):
            if "bge" in str(p).lower():
                hf_base = find_model_dir(["bge-m3"]) or find_model_dir(["bge"])
            elif "deberta" in str(p).lower():
                hf_base = find_model_dir(["deberta"])
            else:
                hf_base = find_model_dir(["modernbert"])
        key = re.sub(r"[^0-9A-Za-z]+", "_", root.name).strip("_") or "encoder"
        enc_roots.setdefault(key, {"root": root, "hf_base": hf_base,
                                   "s1_ckpt": s1_ckpt, "s2_ckpt": s2_ckpt,
                                   "has_s1": has_s1, "has_s2": has_s2})
    for key in sorted(enc_roots):
        if not has_time(120):
            log("stage2", status="budget-skip", reader=key); break
        info = enc_roots[key]
        root, hf_base = info["root"], info["hf_base"]
        dual_enc = bool(prefer_oos and info["has_s1"] and info["has_s2"])
        extra_ckpt = extra_oof_p = None
        if dual_enc:
            stagea_ckpt, stagea_oof_p = info["s1_ckpt"], root / "oof_s1_oos.npz"
            extra_ckpt, extra_oof_p = info["s2_ckpt"], root / "oof_logits.npz"
            log("stage2", reader=f"enc_{key}", status="prefer-oos-dual",
                stageA="stage1_best/oof_s1_oos.npz",
                stage3c_pair="full_best-stage1_best")
        elif info["has_s1"] and (prefer_oos or not info["has_s2"]):
            stagea_ckpt, stagea_oof_p = info["s1_ckpt"], root / "oof_s1_oos.npz"
        elif info["has_s2"]:
            if prefer_oos and not allow_s2_enc:
                log("stage2", reader=f"enc_{key}",
                    status="SKIPPED-S2-only-encoder-not-admitted-to-stageA",
                    reason="NTLLM_ALLOW_S2_ENCODERS_IN_STAGE_A=0")
                continue
            stagea_ckpt, stagea_oof_p = info["s2_ckpt"], root / "oof_logits.npz"
            log("stage2", reader=f"enc_{key}",
                status="ADMITTED-S2-only-encoder-to-stageA",
                allow_s2_enc=allow_s2_enc, prefer_oos=prefer_oos)
        else:
            log("stage2", reader=f"enc_{key}", status="skipped-no-s1-or-s2-oof",
                has_s1=info["has_s1"], has_s2=info["has_s2"])
            continue

        def _enc_score(ckpt_dir, outd):
            if not (outd / "logits.npz").exists():
                cmd = [sys.executable, "-m", "ntllm.train_encoder_reader",
                       "--infer-csv", str(test_csv), "--ckpt", str(ckpt_dir),
                       "--infer-out", str(outd), "--dtype", "fp16",
                       "--device", "cuda:0"]
                if hf_base: cmd += ["--base", str(hf_base)]
                run_cmd(cmd, [outd / "logits.npz"], cap_s=3600)
            return align_scores(outd / "logits.npz", test_ids)

        if dual_enc:
            s1_out = SCRATCH / f"enc_{key}_s1_out"
            s1_oof = align_scores(stagea_oof_p, train_ids)
            s1_test = _enc_score(stagea_ckpt, s1_out) \
                if s1_oof is not None else None
            if s1_oof is not None and s1_test is not None:
                oof_d[f"enc_{key}"], test_d[f"enc_{key}"] = s1_oof, s1_test
                _maybe_collect_embed(
                    f"emb_{key}", stagea_oof_p, s1_out / "logits.npz", f"enc_{key}")
            else:
                log("stage2", reader=f"enc_{key}",
                    status="stage1-not-admitted-missing-oof-or-test")
            s2_oof = align_scores(extra_oof_p, train_ids)
            s2_test = _enc_score(extra_ckpt, SCRATCH / f"enc_{key}_full_out") \
                if s2_oof is not None else None
            if resid_sink is not None and all(x is not None for x in (s1_oof, s2_oof, s1_test, s2_test)):
                resid_sink.append({"name": f"enc_{key}",
                                   "s1_oof": s1_oof, "s2_oof": s2_oof,
                                   "s1_test": s1_test, "s2_test": s2_test})
                log("stage2", reader=f"enc_{key}", status="resid-pair-collected")
            elif resid_sink is not None:
                log("stage2", reader=f"enc_{key}",
                    status="resid-pair-skipped-missing",
                    s1_oof=s1_oof is not None, s2_oof=s2_oof is not None,
                    s1_test=s1_test is not None, s2_test=s2_test is not None)
        else:
            s1_out = SCRATCH / f"enc_{key}_out"
            oof = align_scores(stagea_oof_p, train_ids)
            lp = _enc_score(stagea_ckpt, s1_out) \
                if oof is not None else None
            if oof is not None and lp is not None:
                oof_d[f"enc_{key}"], test_d[f"enc_{key}"] = oof, lp
                if Path(stagea_oof_p).name == "oof_s1_oos.npz":
                    _maybe_collect_embed(
                        f"emb_{key}", stagea_oof_p, s1_out / "logits.npz", f"enc_{key}")
    # Zero-exposure public ModernBERT-large (lightningv08 document-modernbert-07nov,
    # 235k x 2 ep external-only; standard HF AutoModelForSequenceClassification).
    if has_time(180) and os.environ.get("NTLLM_SKIP_PUB_MB", "0") != "1":
        pub_mb_oofs = [p for p in index_files()
                       if p.name == "external-epoch2-official.npz"
                       and "modernbert" in str(p).lower()]
        for pm_oof_p in pub_mb_oofs[:1]:
            pm_dir = pm_oof_p.parent / "final"
            if not ((pm_dir / "config.json").is_file()
                    and (pm_dir / "model.safetensors").is_file()):
                continue
            pm_oof = align_scores(pm_oof_p, train_ids)
            if pm_oof is None:
                log("stage2", reader="pub_mb", status="skipped-unaligned-oof")
                continue
            pm_out = SCRATCH / "pub_mb_out" / "logits.npz"
            if not pm_out.is_file():
                pm_out.parent.mkdir(parents=True, exist_ok=True)
                pm_script = SCRATCH / "pub_mb_worker.py"
                pm_script.write_text(
                    "import json, sys\n"
                    "from pathlib import Path\n"
                    "import numpy as np, pandas as pd, torch\n"
                    "from transformers import AutoModelForSequenceClassification, AutoTokenizer\n"
                    "ckpt, csv_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]\n"
                    "df = pd.read_csv(csv_p, dtype={'id': str}, keep_default_na=False)\n"
                    "texts = df['text'].astype(str).tolist(); ids = df['id'].astype(str).tolist()\n"
                    "tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)\n"
                    "st_p = Path(ckpt) / 'model.safetensors'\n"
                    "if st_p.is_file():\n"
                    "    buf = bytearray(16 * 1024 * 1024)\n"
                    "    with open(st_p, 'rb', buffering=0) as _fh:\n"
                    "        while _fh.readinto(buf):\n"
                    "            pass\n"
                    "    del buf\n"
                    "dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
                    "dtype = torch.float16 if dev.startswith('cuda') else torch.float32\n"
                    "model = AutoModelForSequenceClassification.from_pretrained(\n"
                    "    ckpt, local_files_only=True, dtype=dtype).to(dev).eval()\n"
                    "id2l = getattr(model.config, 'id2label', None) or {}\n"
                    "labels = [str(id2l.get(i, id2l.get(str(i), i))) for i in range(int(model.config.num_labels))]\n"
                    "order = sorted(range(len(texts)), key=lambda i: len(texts[i]))\n"
                    "logits = np.empty((len(texts), len(labels)), dtype=np.float32)\n"
                    "bs = 32\n"
                    "with torch.no_grad():\n"
                    "    for s in range(0, len(order), bs):\n"
                    "        idx = order[s:s + bs]\n"
                    "        enc = tok([texts[i] for i in idx], padding=True, truncation=True,\n"
                    "                  max_length=1024, return_tensors='pt')\n"
                    "        enc = {k: v.to(dev) for k, v in enc.items()}\n"
                    "        out = model(**enc).logits.float().cpu().numpy()\n"
                    "        logits[idx] = out\n"
                    "np.savez(out_p, ids=np.array(ids), logits=logits, labels=np.array(labels))\n"
                )
                run_cmd([sys.executable, "-u", str(pm_script), str(pm_dir),
                         str(test_csv), str(pm_out)], [pm_out], cap_s=1800)
            pm_test = align_scores(pm_out, test_ids) if pm_out.is_file() else None
            if pm_test is not None:
                oof_d["pub_mb"], test_d["pub_mb"] = pm_oof, pm_test
                log("stage2", reader="pub_mb", status="ok", rows=len(test_ids))
            else:
                log("stage2", reader="pub_mb", status="failed-test-score")
    # Any attached Dec-2026 nextgen readers. Under NTLLM_PREFER_OOS=1
    # (default) only oof_s15_oos.npz + stage15_best may enter Stage-A
    # (full_best, when present, is scored jointly for Stage-3c); an
    # S2-only package (oof_logits.npz + full_best with no stage15 pair)
    # is logged loudly and skipped -- never admitted to Stage-A.
    # NTLLM_PREFER_OOS=0 preserves the oof_logits.npz + full_best pairing.
    prefer_oos = os.environ.get("NTLLM_PREFER_OOS", "1") == "1"

    def _nextgen_pair(root: Path):
        """(ckpt, oof_path, extra_full_ckpt|None); extra set only for the
        prefer-OOS dual case (stage15/stage1 to simplex + full scored jointly)."""
        root = Path(root)
        def _done(d: Path) -> bool:
            return (d / "adapter_and_head.safetensors").is_file()
        has_full = _done(root / "full_best") and (root / "oof_logits.npz").is_file()
        has_s15 = _done(root / "stage15_best") and (root / "oof_s15_oos.npz").is_file()
        s1_oof = (root / "oof_s1_oos.npz" if (root / "oof_s1_oos.npz").is_file()
                  else (root / "oof_s15_oos.npz"
                        if (not _done(root / "stage15_best") and (root / "oof_s15_oos.npz").is_file())
                        else None))
        has_s1 = _done(root / "stage1_best") and s1_oof is not None
        if prefer_oos:
            if has_s15:
                extra = root / "full_best" if has_full else None
                return root / "stage15_best", root / "oof_s15_oos.npz", extra
            if has_s1:
                extra = root / "full_best" if has_full else None
                return root / "stage1_best", s1_oof, extra
            return None  # S2-only: never fall back into Stage-A (logged by caller)
        if has_full:
            return root / "full_best", root / "oof_logits.npz", None
        if has_s15:
            return root / "stage15_best", root / "oof_s15_oos.npz", None
        if has_s1:
            return root / "stage1_best", s1_oof, None
        return None

    nextgen: dict[str, tuple[Path, Path]] = {}
    pkg_roots = sorted({p.parent for p in index_files()
                        if p.name in ("oof_logits.npz", "oof_s15_oos.npz", "oof_s1_oos.npz")}, key=str)
    for root in pkg_roots:
        pair = _nextgen_pair(root)
        if pair is None:
            # pkg_roots also contains encoder datasets (oof_logits.npz);
            # only NextGen-like roots get the loud skip (S2-only guard).
            _ng_like = ((root / "full_best" / "adapter_and_head.safetensors").is_file()
                        or (root / "stage15_best" / "adapter_and_head.safetensors").is_file()
                        or (root / "stage1_best" / "adapter_and_head.safetensors").is_file()
                        or (root / "oof_s15_oos.npz").is_file())
            if _ng_like:
                log("stage2", reader=root.name,
                    status="SKIPPED-no-pure-nextgen-pair-not-admitted-to-stageA",
                    prefer_oos=prefer_oos,
                    has_s15_pair=((root / "stage15_best" / "adapter_and_head.safetensors").is_file()
                                  and (root / "oof_s15_oos.npz").is_file()),
                    has_s1_pair=((root / "stage1_best" / "adapter_and_head.safetensors").is_file()
                                 and ((root / "oof_s1_oos.npz").is_file() or (root / "oof_s15_oos.npz").is_file())))
            continue
        key = re.sub(r"[^0-9A-Za-z]+", "_", root.name).strip("_") or "nextgen"
        nextgen.setdefault(key, pair)
    # Legacy fallback: checkpoint dir itself holding / sibling to oof_logits.npz.
    for p in sorted((q for q in index_files() if q.name == "adapter_and_head.safetensors"), key=str):
        root = p.parent if (p.parent / "oof_logits.npz").exists() else \
            (p.parent.parent if (p.parent.parent / "oof_logits.npz").exists() else None)
        if root is None:
            continue
        key = re.sub(r"[^0-9A-Za-z]+", "_", root.name).strip("_") or "nextgen"
        if key in nextgen:
            continue
        pair = _nextgen_pair(root)
        if pair is None and prefer_oos:
            # Legacy S2-only location must not bypass the prefer-OOS gate.
            log("stage2", reader=key,
                status="SKIPPED-legacy-S2-only-nextgen-not-admitted-to-stageA",
                prefer_oos=prefer_oos)
            continue
        nextgen[key] = pair if pair is not None else (p.parent, root / "oof_logits.npz", None)

    def _resolve_nextgen_base(backbone_name: str) -> Path | None:
        bn = str(backbone_name).lower()
        if "harrier" in bn:
            return base_for(["harrier-oss-v1-27b"], ["microsoftharrier-oss-v1-27b"],
                            ["harrier-27b"], ["harrier"])
        if "embedding" in bn:
            return (find_model_dir(["qwen-3-embedding", "8b"])
                    or find_model_dir(["embedding", "8b"])
                    or find_model_dir(["qwen3-embedding"])
                    or find_model_dir(["embedding"]))
        if "gemma-4-e4b" in bn or "gemma4e4b" in bn or "e4b" in bn:
            return base_for(["gemma-4", "e4b"], ["gemma4", "e4b"], ["gemma", "e4b"])
        if "gemma-4-e2b" in bn or "gemma4e2b" in bn or "e2b" in bn:
            return base_for(["gemma-4", "e2b"], ["gemma4", "e2b"], ["gemma", "e2b"])
        if ("gemma" in bn and "31b" in bn) or "gemma-4-31b" in bn or "gemma4-31b" in bn:
            return base_for(["gemma-4", "31b"], ["gemma4", "31b"], ["gemma", "31b"])
        if ("gemma" in bn and "12b" in bn) or "gemma4" in bn:
            return base_for(["gemma-4", "12b"], ["gemma4", "12b"], ["gemma", "12b"])
        if "27b" in bn or "qwen3.8" in bn or "qwen3_5" in bn:
            return assemble_q27()
        if "14b" in bn and "2.5" not in bn:
            return base_for(["14b-base"], ["qwen-3", "14b"], ["14b"])
        if "8b" in bn:
            return base_for(["8b-base"], ["qwen-3", "8b"], ["8b"])
        if "4b" in bn:
            return base_for(["4b-base"], ["qwen-3", "4b"], ["4b"])
        return None

    for key in sorted(nextgen):
        if not has_time(120):
            log("stage2", status="budget-skip", reader=key); break
        ckpt_dir, oof_path, full_dir = nextgen[key]
        oof, oof_single = _align_dual_scores(oof_path, train_ids)
        if oof is None:
            log("stage2", reader=key, status="no-full-oof"); continue
        cfg_file = ckpt_dir / "config.json"
        cfg_ng = json.loads(cfg_file.read_text()) if cfg_file.is_file() else {}
        base_dir = _resolve_nextgen_base(cfg_ng.get("backbone", key))
        if base_dir is None:
            log("stage2", reader=key, status="missing-base", backbone=cfg_ng.get("backbone")); continue
        name = f"nextgen_{key}"
        outd = SCRATCH / f"{name}_out"
        # Prefer-OOS dual case: score full_best in the SAME base load.
        expect_outs = [outd / f"{ckpt_dir.name}.npz"]
        if full_dir is not None:
            expect_outs.append(outd / f"{full_dir.name}.npz")
        if not all(p.exists() for p in expect_outs):
            bn_low = str(cfg_ng.get("backbone", key)).lower()
            # Word-boundary size match: "14b" must never classify as small 4B.
            is_small_fp16 = (str(cfg_ng.get("quant", "")).lower() == "none"
                             and re.search(r'(?<![0-9])(1\.7|3|4)b(?![0-9])', bn_low) is not None)
            is_gemma_12b = ("gemma" in bn_low
                            and re.search(r'(?<![0-9])12b(?![0-9])', bn_low) is not None)
            ng_quant = "none" if (is_small_fp16 or is_gemma_12b) else "nf4"
            _large_hay = " ".join([bn_low, str(base_dir).lower(), str(ckpt_dir).lower()])
            extra_flags: list[str] = []
            if is_gemma_12b:
                extra_flags += ["--layout", "split", "--max-tokens-per-batch", "1024"]
            elif re.search(r'(?<![0-9])(27|31|32)b(?![0-9])', _large_hay) \
                    or re.search(r'(?<![A-Za-z0-9])q(27|31|32)(?![0-9])', _large_hay):
                extra_flags += ["--layout", "split"]

            def _run_ng(ckpts_batch, mode_str, expect_batch):
                cmd = [sys.executable, "-m", "ntllm.infer_nextgen_reader", "--input", str(test_csv),
                       "--checkpoints", *[str(c) for c in ckpts_batch], "--base", str(base_dir),
                       "--quant", ng_quant, "--dtype", "fp16",
                       "--out-dir", str(outd), "--local-files-only",
                       "--deadline-s", str(max(60.0, remaining_s() - RESERVE_S)),
                       *extra_flags]
                if mode_str in ("set_group", "causal_group") and (SCRATCH / "test_groups.csv").exists():
                    cmd += ["--groups-csv", str(SCRATCH / "test_groups.csv")]
                run_cmd(cmd, expect_batch, cap_s=5400)

            full_cfg_p = (full_dir / "config.json") if full_dir is not None else None
            full_cfg = json.loads(full_cfg_p.read_text()) if (full_cfg_p and full_cfg_p.is_file()) else {}
            same_mode = (full_dir is not None and full_cfg.get("mode", cfg_ng.get("mode")) == cfg_ng.get("mode"))
            if full_dir is not None and same_mode:
                _run_ng([ckpt_dir, full_dir], cfg_ng.get("mode"), expect_outs)
            else:
                if not (outd / f"{ckpt_dir.name}.npz").exists():
                    _run_ng([ckpt_dir], cfg_ng.get("mode"), [outd / f"{ckpt_dir.name}.npz"])
                if full_dir is not None and not (outd / f"{full_dir.name}.npz").exists() and has_time(120):
                    _run_ng([full_dir], full_cfg.get("mode"), [outd / f"{full_dir.name}.npz"])
        primary_out = outd / f"{ckpt_dir.name}.npz"
        if not primary_out.exists():
            got = sorted(outd.glob("*.npz"))
            primary_out = got[0] if got else primary_out
        lp, test_single = _align_dual_scores(primary_out, test_ids)
        is_group_mode = cfg_ng.get("mode") in ("set_group", "causal_group")
        if lp is not None:
            if oof_single is not None and test_single is not None:
                # Simplex sees ONLY single_lp (zero group double-counting);
                # (S1.5_group - S1.5_single) enters later strictly via the
                # Stage-3b group-residual gate (dual_d), never Stage-3c.
                oof_d[name], test_d[name] = oof_single, test_single
                dual_d[name] = (oof_single, oof, test_single, lp)
            else:
                oof_d[name], test_d[name] = oof, lp
                if is_group_mode:
                    log("stage2", reader=name,
                        status="no-single-lp-group-lp-to-stageA-no-dual-residual")
            if (Path(oof_path).name in ("oof_s1_oos.npz", "oof_s15_oos.npz")
                    and str(cfg_ng.get("mode", "single")) != "causal_group"):
                _maybe_collect_embed(f"emb_{name}", oof_path, primary_out, name)
        if full_dir is not None and resid_sink is not None and lp is not None:
            try:
                full_lp, full_single = _align_dual_scores(
                    outd / f"{full_dir.name}.npz", test_ids)
                full_oof, full_oof_single = _align_dual_scores(
                    Path(full_dir).parent / "oof_logits.npz", train_ids)
                if is_group_mode:
                    # Stage-3c pair is (S2_single - S1.5_single) only; the
                    # group residual stays strictly in Stage-3b (above),
                    # so never fall back to group lp on either side.
                    s1_oof, s1_test = oof_single, test_single
                    s2_oof, s2_test = full_oof_single, full_single
                else:
                    s1_oof = oof_single if oof_single is not None else oof
                    s1_test = test_single if test_single is not None else lp
                    s2_oof = full_oof_single if full_oof_single is not None else full_oof
                    s2_test = full_single if full_single is not None else full_lp
                if all(x is not None for x in (s1_oof, s2_oof, s1_test, s2_test)):
                    resid_sink.append({"name": f"nextgen_{key}",
                                       "s1_oof": s1_oof, "s2_oof": s2_oof,
                                       "s1_test": s1_test, "s2_test": s2_test})
                    log("stage2", reader=name, status="resid-pair-collected",
                        pair="single-single" if is_group_mode else "lp-fallback")
                else:
                    log("stage2", reader=name, status="resid-pair-skipped-missing",
                        group_mode=is_group_mode,
                        s1_oof=s1_oof is not None, s2_oof=s2_oof is not None,
                        s1_test=s1_test is not None, s2_test=s2_test is not None)
            except Exception as exc:
                log("stage2", reader=name, status="resid-pair-failed",
                    err=repr(exc)[:140])
    # Optional opt-in Stage-1 Qwen3-Embedding-8B (loaded only when explicitly selected by filter)
    if embed_sink is not None and _embed_source_matches(
            "emb_qwen3_emb", _embed_source_tokens() + _lda_source_tokens()):
        try:
            e_test_p = SCRATCH / "qwen3_emb_test.npy"
            off_e_p = find_file("off_qwen3_emb_fp16.npz")
            if e_test_p.is_file() and off_e_p is not None:
                emb_meta_p = SCRATCH / "qwen3_emb_test.meta.json"
                meta_ok = True
                if emb_meta_p.is_file():
                    try:
                        em = json.loads(emb_meta_p.read_text())
                        meta_ok = (int(em.get("n", -1)) == len(test_ids)
                                   and em.get("ids_sha256") == _ids_sha256(test_ids))
                    except Exception:
                        meta_ok = False
                if meta_ok:
                    tr_E, tr_ok = _align_embeds(off_e_p, train_ids, key="emb_fp16")
                    te_raw = np.load(e_test_p).astype(np.float64)
                    if (tr_E is not None and tr_ok is not None and tr_ok.all()
                            and te_raw.ndim == 2
                            and te_raw.shape == (len(test_ids), int(tr_E.shape[1]))):
                        te_fin = np.isfinite(te_raw).all(axis=1)
                        te_norms = np.zeros(len(test_ids), dtype=np.float64)
                        if te_fin.any():
                            te_norms[te_fin] = np.linalg.norm(te_raw[te_fin], axis=1)
                        te_ok = te_fin & (te_norms > 1e-6)
                        te_E = np.zeros_like(te_raw)
                        if te_ok.any():
                            te_E[te_ok] = te_raw[te_ok]
                            embed_sink.append({
                                "name": "emb_qwen3_emb",
                                "tr_emb": tr_E,
                                "tr_ok": tr_ok,
                                "te_emb": te_E,
                                "te_ok": te_ok,
                            })
                            log("stage2", reader="qwen3_emb", status="embed-collected",
                                emb_name="emb_qwen3_emb", dim=int(tr_E.shape[1]),
                                te_ok=f"{int(te_ok.sum())}/{len(te_ok)}")
        except Exception as exc:
            log("stage2", reader="qwen3_emb", status="embed-failed", err=repr(exc)[:140])
    include_t6a = os.environ.get("NTLLM_INCLUDE_T6A", "0") == "1"
    run6a_lp = run_t6a(test_csv, test_ids) if (include_t6a and has_time(120)) else None
    if not include_t6a:
        log("stage2", reader="t6a", status="skipped-t6a-disabled")
    log("stage2", readers=sorted(test_d), dual=sorted(dual_d),
        embeds=([str(e.get("name", "")) for e in embed_sink] if embed_sink is not None else []),
        t6a=run6a_lp is not None)
    return oof_d, test_d, run6a_lp, dual_d

def stage3_simplex(F, oof_d, test_d, run6a_lp, y, prompts, test_ids):
    """Single-global-temperature simplex strictly on OOF (+run6a fixed)."""
    names = [k for k in oof_d if k in test_d]
    if not names:
        log("stage3", status="skipped-no-readers"); return None, None
    alpha, temp, oof_lp = F["fit_simplex_global_temp"](
        {k: oof_d[k] for k in names}, y, prompts, lam_alpha=LAM_ALPHA)
    test_lp = F["apply_simplex_global_temp"]({k: test_d[k] for k in names}, alpha, temp)
    log("stage3", alpha={k: round(float(a), 3) for k, a in zip(names, alpha)}, T=round(float(temp), 3))
    if run6a_lp is not None:
        z = (1 - RUN6A_WEIGHT) * centered(test_lp) + RUN6A_WEIGHT * centered(run6a_lp)
        test_lp = to_logprobs(z)
    write_submission(test_ids, test_lp, "stage3-simplex")
    return oof_lp, test_lp

def stage3b_group_gate(F, dual_d, y, prompts, test_ids, oof_lp, test_lp):
    """Non-double-counting group residual gate for dual single_lp/lp readers.

    Only single_lp entered the Stage-A simplex. Here the centered group
    residual r = (lp - single_lp) - rowmean(lp - single_lp) enters through
    offset_fusion.fit_group_residual_gate with a constant-only meta feature
    (1-scalar gate sigma(w) >= 0, prompt-grouped CV inside the fitter):
    z = base + sigma(w) * (group - single), equal modulo a per-row constant
    to adding sigma(w) * centered r. Applied only if the cross-fitted OOF
    balanced NLL improves over the current ensemble.
    """
    if not dual_d or oof_lp is None or test_lp is None:
        log("stage3b", status="skipped-no-dual-readers"); return oof_lp, test_lp
    cur_oof, cur_test = oof_lp, test_lp
    for name in sorted(dual_d):
        if not has_time(120):
            log("stage3b", status="budget-skip", reader=name); break
        o_single, o_group, t_single, t_group = dual_d[name]
        try:
            ones_o = np.ones((len(o_single), 1), dtype=np.float64)
            ones_t = np.ones((len(t_single), 1), dtype=np.float64)
            w_gate, oof_gated = F["fit_group_residual_gate"](
                cur_oof, o_group, ones_o, y, prompts, l2=10.0, single_lp=o_single)
            before = _balanced_nll(cur_oof, y)
            after = _balanced_nll(oof_gated, y)
            if not np.isfinite(after) or after >= before - 1e-12:
                log("stage3b", reader=name, status="skipped-no-cv-gain",
                    nll_before=round(before, 6), nll_after=round(after, 6))
                continue
            gate = float(1.0 / (1.0 + np.exp(-float(np.clip(np.asarray(w_gate).ravel()[0], -60.0, 60.0)))))
            cur_test = F["apply_group_residual_gate"](
                cur_test, t_group, ones_t, w_gate, single_lp=t_single)
            cur_oof = oof_gated
            write_submission(test_ids, cur_test, f"stage3b-groupgate-{name}")
            log("stage3b", reader=name, status="ok", gate=round(gate, 4),
                nll_before=round(before, 6), nll_after=round(after, 6))
        except Exception as exc:
            log("stage3b", reader=name, status="failed", err=repr(exc)[:160])
    return cur_oof, cur_test

def expand_cnn3(lp3: np.ndarray) -> np.ndarray:
    """(Other, glm-5.3, glm-5.3-flash) -> 18-way, Other spread uniform."""
    p = np.exp(to_logprobs(np.asarray(lp3, dtype=np.float64)))
    out = np.zeros((p.shape[0], C))
    out[:, GLM_COLS[0]], out[:, GLM_COLS[1]] = p[:, 1], p[:, 2]
    other = [c for c in range(C) if c not in GLM_COLS]
    out[:, other] = (p[:, 0] / len(other))[:, None]
    return np.log(np.clip(out, 1e-300, None))

def cnn_final(kind: str) -> Path | None:
    hits = [p for p in index_files() if p.name == "final.pt" and p.parent.name.endswith(kind)]
    return hits[0] if hits else None

def cnn_oof(kind: str, train_ids) -> np.ndarray | None:
    fin = cnn_final(kind)
    if fin is None or not (fin.parent / "oof.npz").exists(): return None
    with _load_npz(fin.parent / "oof.npz") as z:
        if "oof_logprobs" not in z.files: return None
        arr = np.asarray(z["oof_logprobs"], dtype=np.float64)
    if arr.shape[0] != len(train_ids) or not np.isfinite(arr).all(): return None
    return expand_cnn3(arr) if kind == "cnn3" else to_logprobs(arr)

def _seg_num(path: Path) -> int:
    m = re.search(r"-seg(\d+)", path.name)
    return int(m.group(1)) if m else -1

def _escape_tsv(text) -> str:
    return (str(text).replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\t", "\\t").replace("\r", "\\r"))

def _topk_rows(lp: np.ndarray, cols, k: int = 3) -> np.ndarray:
    # Stable descending sort: ties keep the lower column index, exactly
    # matching _joint_topk_mask / family_topk_mask in offset_fusion.
    return np.flatnonzero(
        np.isin(np.argsort(-lp, 1, kind="stable")[:, :k], list(cols)).any(1))

def _write_ntlk(path: Path, seqs_ids: list[list[int]], n_prefix: int) -> None:
    """Exact segio.py NTLK layout: interleaved (<II len, n_prefix) + <i4 ids per seq."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sI", b"NTLK", len(seqs_ids)))
        for ids in seqs_ids:
            arr = np.asarray(ids, dtype="<i4")
            fh.write(struct.pack("<II", int(arr.size), int(n_prefix)))
            fh.write(arr.tobytes())

def _read_ntlp(path: Path) -> dict[int, np.ndarray]:
    data = Path(path).read_bytes()
    if data[:4] != b"NTLP":
        raise ValueError(f"bad NTLP magic in {path}")
    n, nf = struct.unpack_from("<II", data, 4)
    off, out = 12, {}
    for i in range(n):
        ns = struct.unpack_from("<I", data, off)[0]; off += 4
        out[i] = np.frombuffer(data, dtype="<f4", count=ns * nf,
                               offset=off).reshape(ns, nf).copy()
        off += ns * nf * 4
    return out

def _bin_top1(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)[:, :4].copy()
    a[:, 3] = (a[:, 3] == 0).astype(np.float64)  # rank01 -> top1, binary_top1_only
    return a

def _load_pbfeat(pbfeat_path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pbfeat_mod", pbfeat_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def _clip_feats(X: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(np.asarray(X, dtype=np.float64),
                                  nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4)

def _select_glm_stage4_rows(
    cur_test: np.ndarray,
    est: dict[int, int],
    glm_cand: Sequence[int],
    kimi_cand: Sequence[int],
    glm_cols: Sequence[int],
    flash_tok_cap: int,
    glm_tok_cap: int,
    *,
    joint_1pass: bool = True,
    glm_1pass_cap: int = 199500,
    glm_floor_frac: float = 0.65,
    voi_routing: str = "raw",
) -> tuple[list[int], list[int], list[int], int, int]:
    """Select GLM-5.3 INT4 and Flash IQ3 candidate rows.

    Returns ``(glm_int4_sel, flash_sel, kimi_only_sel, flash_tok, glm_int4_tok)``.
    When ``joint_1pass=True`` (Codex 1-pass joint schedule):
    - Under ``voi_routing="raw"`` (v56 default): ranks the union
      ``glm_cand | kimi_cand`` by ``r_i = max(u_i, v_i)`` where
      ``u_i = max_{c in glm_cols} p_ic`` (for ``i in glm_cand``, else 0) and
      ``v_i = p_{i, KIMI_COL}`` (for ``i in kimi_cand``, else 0).
    - Under ``voi_routing="hybrid_sqrt"`` (v57 ``P2_HYBRID_SQRT`` fractional-
      knapsack VOI): ranks union by ``max(sqrt(u_i * voi_gf_i), sqrt(v_i * voi_k_i)) / sqrt(1 + L_i)``
      and Flash subset by ``sqrt(u_i * voi_gf_i) / sqrt(max(1, L_i))``.
    - Caps total GLM INT4 tokens ``sum(1 + L_i)`` strictly at
      ``min(glm_tok_cap, glm_1pass_cap)`` (default 199.5k -> guaranteed single
      217 GB pass on 2xT4).
    - Protects GLM/Flash/Fable with a token floor
      ``req_glm_tok = min(int(eff_cap * glm_floor_frac), glm_demand)`` so
      Kimi-only rows cannot starve GLM/Flash/Fable at N=6,000 while matching
      pure order at N<=4,000.
    - Runs Flash IQ3 ONLY on selected GLM/Flash/Fable candidates (never on
      Kimi-only rows), capped at ``flash_tok_cap``.
    """
    glm_cand_list = list(glm_cand)
    kimi_cand_list = list(kimi_cand)
    glm_cand_set = set(glm_cand_list)
    kimi_cand_set = set(kimi_cand_list)
    glm_cols_list = [int(c) for c in glm_cols]

    if not joint_1pass:
        glm_prio = cur_test[:, glm_cols_list].max(axis=1)
        glm_sel, glm_tok = [], 0
        for i in sorted(glm_cand_list, key=lambda idx: -float(glm_prio[idx])):
            if glm_tok + est[i] > flash_tok_cap:
                continue
            glm_sel.append(i); glm_tok += est[i]
        glm_sel_set = set(glm_sel)
        kimi_extra = sorted((i for i in kimi_cand_list if i not in glm_sel_set),
                            key=lambda idx: -float(cur_test[idx, KIMI_COL]))
        glm_int4_sel = list(glm_sel)
        kimi_sel, glm_int4_tok = [], glm_tok
        for i in kimi_extra:
            if glm_int4_tok + est[i] > glm_tok_cap:
                continue
            glm_int4_sel.append(i); kimi_sel.append(i); glm_int4_tok += est[i]
        return glm_int4_sel, sorted(glm_sel), kimi_sel, int(glm_tok), int(glm_int4_tok)

    probs = np.exp(to_logprobs(cur_test))
    eff_glm_cap = min(int(glm_tok_cap), int(glm_1pass_cap))
    all_cand = sorted(glm_cand_set | kimi_cand_set)
    u_raw = {
        i: (float(probs[i, glm_cols_list].max()) if i in glm_cand_set else 0.0)
        for i in all_cand
    }
    v_raw = {
        i: (float(probs[i, KIMI_COL]) if i in kimi_cand_set else 0.0)
        for i in all_cand
    }
    routing = str(voi_routing or "raw").strip().lower()
    if routing == "hybrid_sqrt":
        glm_cols_sorted = sorted(glm_cols_list)
        glm_cols_set = set(glm_cols_sorted)
        other_gf = [c for c in range(probs.shape[1]) if c not in glm_cols_set]
        other_k = [c for c in range(probs.shape[1]) if c != KIMI_COL]
        m_O = probs[:, other_gf].max(axis=1)
        m_notK = probs[:, other_k].max(axis=1)
        p_g_cols = [probs[:, c] for c in glm_cols_sorted]
        p_g_sum = p_g_cols[0].copy()
        for _pg in p_g_cols[1:]:
            p_g_sum = p_g_sum + _pg
        V_GF_all = np.maximum(0.0, p_g_sum + m_O - np.maximum.reduce(p_g_cols + [m_O]))
        V_K4_all = np.maximum(0.0, np.minimum(probs[:, KIMI_COL], m_notK))
        r_score: dict[int, float] = {}
        f_score: dict[int, float] = {}
        for i in all_cand:
            vgf = float(V_GF_all[i]) if i in glm_cand_set else 0.0
            vk4 = float(V_K4_all[i]) if i in kimi_cand_set else 0.0
            lg = int(est[i])
            tg = float(max(1, 1 + lg))
            tf = float(max(1, lg))
            h_gf = math.sqrt(max(u_raw[i] * vgf, 0.0))
            h_k4 = math.sqrt(max(v_raw[i] * vk4, 0.0))
            r_score[i] = max(h_gf, h_k4) / math.sqrt(tg)
            f_score[i] = h_gf / math.sqrt(tf)
    else:
        r_score = {i: max(u_raw[i], v_raw[i]) for i in all_cand}
        f_score = dict(u_raw)
    ordered = sorted(all_cand, key=lambda i: (-r_score[i], -u_raw[i], -v_raw[i], i))

    floor_frac = float(np.clip(glm_floor_frac, 0.0, 1.0))
    glm_demand = sum(1 + int(est[i]) for i in glm_cand_set)
    req_glm_tok = min(int(eff_glm_cap * floor_frac), glm_demand)
    max_kimi_only_tok = max(0, eff_glm_cap - req_glm_tok)

    glm_int4_sel: list[int] = []
    sel_set: set[int] = set()
    deferred: list[int] = []
    glm_int4_tok = 0
    kimi_only_tok = 0
    for i in ordered:
        cost = 1 + int(est[i])
        if glm_int4_tok + cost > eff_glm_cap:
            continue
        if i not in glm_cand_set:
            if kimi_only_tok + cost > max_kimi_only_tok:
                deferred.append(i)
                continue
            kimi_only_tok += cost
        glm_int4_sel.append(i)
        sel_set.add(i)
        glm_int4_tok += cost
    for i in deferred:
        if i in sel_set:
            continue
        cost = 1 + int(est[i])
        if glm_int4_tok + cost > eff_glm_cap:
            continue
        glm_int4_sel.append(i)
        sel_set.add(i)
        glm_int4_tok += cost

    glm_picked = [i for i in glm_int4_sel if i in glm_cand_set]
    flash_picked: list[int] = []
    flash_tok = 0
    for i in sorted(glm_picked, key=lambda idx: (-f_score[idx], idx)):
        tok_i = int(est[i])
        if flash_tok + tok_i > flash_tok_cap:
            continue
        flash_picked.append(i)
        flash_tok += tok_i
    kimi_only_sel = [i for i in glm_int4_sel if i not in glm_cand_set]
    return glm_int4_sel, sorted(flash_picked), kimi_only_sel, int(flash_tok), int(glm_int4_tok)


def _fit_glm_pb37_offset(
    F,
    base_oof: np.ndarray,
    pb_train_path: Path,
    pbfeat,
    train_ids: list[str],
    y,
    prompts,
    sg: dict[int, np.ndarray],
    texts: Sequence[str],
    target_rows: Sequence[int],
    oof_mask_rows: np.ndarray | None = None,
    route_mask_oof: bool = True,
) -> dict | None:
    """Fit 37-d GLM-5.3-only PB37 offset on ``base_oof`` (lam=0.01) for ``target_rows``."""
    rows = sorted(
        int(i) for i in target_rows
        if i in sg and sg[i].ndim == 2 and sg[i].shape[1] >= 4
        and len(sg[i]) > 0 and np.isfinite(sg[i]).all()
    )
    if not rows:
        return None
    pb_df = pd.read_parquet(pb_train_path)
    if "id" not in pb_df:
        raise ValueError("pb_train parquet needs id")
    pb_df = pb_df.set_index(pb_df["id"].astype(str))
    g_names = [f"glm53:{k}" for k in pbfeat.F54] + [f"glm53:{k}" for k in pbfeat.X13]
    Xtr_g = _clip_feats(pb_df.loc[train_ids, g_names].to_numpy(np.float64))
    Xg = _clip_feats(np.array([
        [float(d1[k]) for k in pbfeat.F54] + [float(d2[k]) for k in pbfeat.X13]
        for i in rows
        for s_arr in (np.asarray(sg[i], dtype=np.float64)[:512],)
        for d1, d2 in ((pbfeat.one(s_arr, len(texts[i])), pbfeat.single_extra(s_arr)),)
    ], dtype=np.float64))
    W_g, g_oof = F["fit_offset_stage"](base_oof, Xtr_g, y, prompts,
                                       allowed_cols=GLM_COLS, lam=0.01)
    if route_mask_oof and oof_mask_rows is not None:
        g_oof_use = np.asarray(base_oof, dtype=np.float64).copy()
        g_oof_use[oof_mask_rows] = g_oof[oof_mask_rows]
    else:
        g_oof_use = g_oof
    before_g = float(_balanced_nll(base_oof, y))
    after_g = float(_balanced_nll(g_oof_use, y))
    return {
        "rows": rows,
        "W": W_g,
        "Xg": Xg,
        "oof_lp": g_oof_use,
        "nll_before": before_g,
        "nll_after": after_g,
        "improved": bool(np.isfinite(after_g) and after_g < before_g - 1e-12),
    }

def stage_glm_and_kimi(F, test_csv, train_ids, test_ids, y, prompts, oof_lp, test_lp):
    """Real public GLM-5.3 INT4 + decoupled Flash IQ3 (pbfeat/CNN + GLM-only fallback).

    Persists per-row GLM-5.3 INT4 ``[mean, tail16, tail32]`` stats into
    ``SCRATCH/stage4_glm/glm_int4_stats.npz`` right after GLM-5.3 INT4 finishes so
    standalone ``stage6k_kimi`` always has matched GLM features even if Flash fails.
    """
    if test_lp is None or oof_lp is None:
        log("stage4", status="skipped-no-base"); return oof_lp, test_lp
    cur_oof, cur_test = oof_lp, np.asarray(test_lp, dtype=np.float64).copy()
    try:
        frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        text_by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
        texts = [text_by_id.get(i, "") for i in test_ids]
    except Exception as exc:
        log("stage4", status="skipped-no-texts", err=repr(exc)[:120]); return cur_oof, cur_test
    glm_stage = find_file("glm_stage.py")
    pbfeat_path = find_file("pbfeat.py")
    glm_prefix = find_file("glm_prefix_ids.txt")
    pb_train_path = find_file("pb_train_int4_d9.parquet")
    _segrun_hits = [p for p in index_files() if p.name == "ntl-segrun"]
    segrun_src = next((p for p in _segrun_hits if (p.parent / "lib").is_dir()),
                      _segrun_hits[0] if _segrun_hits else None)
    int4_roots = sorted({p.parent for p in index_files()
                         if p.name in ("layer_000.safetensors", "layer_00.safetensors", "top.safetensors")
                         and "int4" in str(p).lower()
                         and (p.parent / "tokenizer.json").exists()}, key=str)
    tokenizer_json = None
    for r in int4_roots:
        if "int4-g64-p1" in str(r).lower():
            tokenizer_json = r / "tokenizer.json"; break
    if tokenizer_json is None and int4_roots:
        tokenizer_json = int4_roots[0] / "tokenizer.json"
    flash_segs = sorted([p for p in index_files()
                         if p.name.startswith("flash_iq3xxs-seg") and p.suffix == ".gguf"],
                        key=lambda p: (_seg_num(p), p.name))  # ASCENDING seg00..seg05
    has_flash = (segrun_src is not None and bool(flash_segs))
    kimi_attached = _kimi_is_attached()
    missing = dict(glm_stage=bool(glm_stage), pbfeat=bool(pbfeat_path),
                   prefix=bool(glm_prefix), pb_train=bool(pb_train_path),
                   segrun=bool(segrun_src), int4_roots=len(int4_roots),
                   flash_segs=len(flash_segs), has_flash=has_flash, kimi=kimi_attached)
    if glm_stage is None or pbfeat_path is None or glm_prefix is None \
            or pb_train_path is None or tokenizer_json is None or not has_time(900):
        log("stage4", status="skipped-missing-assets", **missing); return cur_oof, cur_test
    # Freeze pre-Stage-4 train routing masks so OOF calibration updates match test routing.
    glm_cols = [IDX["glm-5.3"], IDX["glm-5.3-flash"], IDX["claude-fable-5"]]
    kimi_topk = max(3, int(os.environ.get("NTLLM_KIMI_TOPK", "5")))
    route_mask_oof = os.environ.get("NTLLM_PB115_OOF_ROUTE_MASK", "1") == "1"
    oof_glm_rows = _topk_rows(cur_oof, glm_cols, k=3)
    oof_kimi_rows = _topk_rows(cur_oof, [KIMI_COL], k=kimi_topk) if kimi_attached else np.empty(0, dtype=np.int64)
    oof_glm_int4_rows = np.unique(np.concatenate([oof_glm_rows, oof_kimi_rows])) if oof_kimi_rows.size else oof_glm_rows
    glm_cand = _topk_rows(cur_test, glm_cols, k=3).tolist()
    kimi_cand = _topk_rows(cur_test, [KIMI_COL], k=kimi_topk).tolist() if kimi_attached else []
    all_cand = sorted(set(glm_cand) | set(kimi_cand))
    tok, est = None, {}
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_json))
    except Exception as exc:
        log("stage4", tokenizer=repr(exc)[:120])
    for i in all_cand:
        if tok is not None:
            est[i] = min(512, len(tok.encode(texts[i], add_special_tokens=False).ids))
        else:
            est[i] = max(1, min(512, len(texts[i]) // 4))
    flash_tok_cap = int(os.environ.get("NTLLM_FLASH_TOK_CAP", "184000"))
    joint_1pass = os.environ.get("NTLLM_GLM_JOINT_1PASS", "1") == "1"
    glm_1pass_cap = int(os.environ.get("NTLLM_GLM_1PASS_CAP", "199500"))
    glm_floor_frac = float(os.environ.get("NTLLM_GLM_1PASS_GLM_FLOOR_FRAC", "0.65"))
    glm_tok_cap_raw = int(os.environ.get("NTLLM_GLM_TOK_CAP", "220000"))
    glm_tok_cap = glm_tok_cap_raw if joint_1pass else max(flash_tok_cap, glm_tok_cap_raw)
    voi_routing = _voi_routing_mode()
    glm_int4_sel, flash_sel, kimi_sel, glm_tok, glm_int4_tok = _select_glm_stage4_rows(
        cur_test, est, glm_cand, kimi_cand, glm_cols, flash_tok_cap, glm_tok_cap,
        joint_1pass=joint_1pass, glm_1pass_cap=glm_1pass_cap,
        glm_floor_frac=glm_floor_frac, voi_routing=voi_routing)
    if not glm_int4_sel:
        log("stage4", status="skipped-no-candidates", glm_cand=len(glm_cand), kimi_cand=len(kimi_cand))
        return cur_oof, cur_test
    work4 = SCRATCH / "stage4_glm"; work4.mkdir(parents=True, exist_ok=True)
    try:
        pbfeat = _load_pbfeat(pbfeat_path)
    except Exception as exc:
        log("stage4", status="skipped-pbfeat-import", err=repr(exc)[:140]); return cur_oof, cur_test
    # a) GLM-5.3 INT4 via glm_stage.py --cols4 (priority order; 1-pass capped <= 199.5k when joint_1pass=1)
    texts_tsv = work4 / "texts.tsv"
    texts_tsv.write_text("".join(f"{i}\t{_escape_tsv(texts[i])}\n" for i in glm_int4_sel))
    glm_out = work4 / "glm_out.tsv"
    glm_run_ok = True
    if not glm_out.exists():
        glm_bud = int(max(600.0, min(3600.0, remaining_s() - RESERVE_S - 1800.0)))
        cmd = [sys.executable, "-u", str(glm_stage), str(texts_tsv), str(glm_out),
               "--prefix", str(glm_prefix), "--cols4", "--max_tokens", "512",
               "--budget", str(glm_bud)]
        glm_run_ok = run_cmd(cmd, [glm_out], cap_s=glm_bud + 600)
    sg: dict[int, np.ndarray] = {}
    if glm_out.exists():
        for line in glm_out.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = pbfeat.parse_m2(line)
            except Exception:
                continue
            if isinstance(r, dict):
                for k2, v2 in r.items():
                    arr = np.asarray(v2, dtype=np.float64)
                    if arr.size > 0 and np.isfinite(arr).all():
                        sg[int(k2)] = arr
            elif isinstance(r, (tuple, list)) and len(r) == 2:
                arr = np.asarray(r[1], dtype=np.float64)
                if arr.size > 0 and np.isfinite(arr).all():
                    sg[int(r[0])] = arr
            else:
                try:
                    arr = np.asarray(r, dtype=np.float64)
                    if arr.size > 0 and np.isfinite(arr).all():
                        sg[int(line.split("\t", 1)[0].split()[0])] = arr
                except Exception:
                    continue
    if not glm_run_ok:
        if len(sg) >= 20:
            log("stage4", status="glm-int4-partial-recovered",
                parsed_rows=len(sg), requested_rows=len(glm_int4_sel))
        else:
            log("stage4", status="glm-stage-failed",
                rows=len(glm_int4_sel), parsed_rows=len(sg))
            return cur_oof, cur_test
    elif not sg:
        log("stage4", status="glm-stage-empty-output", rows=len(glm_int4_sel))
        return cur_oof, cur_test
    # Only score Flash IQ3 on GLM/Fable rows that actually have parsed GLM INT4 outputs.
    flash_sel = [i for i in flash_sel if i in sg]
    # Persist GLM-5.3 INT4 per-row [mean_lp, tail16_lp, tail32_lp] immediately for stage6k_kimi
    # (independent of whether Flash IQ3 succeeds or fails; tail32_lp matches pbfeat.single_extra["lp_tail32"]).
    try:
        tail_k = 16
        _f_p = find_file("kint3_fusion_d9i_top3_kp69.json")
        if _f_p is not None:
            try:
                tail_k = int(json.loads(_f_p.read_text()).get("tail_from", 16))
            except Exception:
                tail_k = 16
        st_rows, st_vals = [], []
        for ridx in sorted(sg):
            col0 = np.asarray(sg[ridx], dtype=np.float64)[:, 0]
            if col0.size > 0 and np.isfinite(col0).all():
                m_val = float(col0.mean())
                t_val = float(col0[tail_k:].mean()) if col0.size > tail_k else m_val
                t32_val = float(col0[-min(32, col0.size):].mean())
                st_rows.append(int(ridx)); st_vals.append([m_val, t_val, t32_val])
        stats_p = work4 / "glm_int4_stats.npz"
        tmp_st = stats_p.with_suffix(".tmp.npz")
        np.savez(tmp_st,
                 rows=np.asarray(st_rows, dtype=np.int64),
                 stats=np.asarray(st_vals, dtype=np.float64).reshape(-1, 3),
                 tail_from=np.int64(tail_k))
        os.replace(tmp_st, stats_p)
        # Also persist exact live 37-feature GLM-5.3 matrix matching pb_train_int4_d9 for Stage-6r 5-LM waterfall!
        try:
            g37_names = [f"glm53:{k}" for k in pbfeat.F54] + [f"glm53:{k}" for k in pbfeat.X13]
            g37_rows, g37_vals = [], []
            for ridx in sorted(sg):
                d1 = pbfeat.one(sg[ridx], len(texts[ridx]))
                d2 = pbfeat.single_extra(sg[ridx])
                g37_rows.append(int(ridx))
                g37_vals.append([float(d1[k]) for k in pbfeat.F54] + [float(d2[k]) for k in pbfeat.X13])
            np.savez(
                work4 / "g37_live_test.npz",
                rows=np.asarray(g37_rows, dtype=np.int64),
                X=_clip_feats(np.asarray(g37_vals, dtype=np.float64)).astype(np.float32),
                names=np.asarray(g37_names, dtype="U"),
            )
        except Exception as _g37e:
            log("stage4", status="g37-live-save-warn", err=repr(_g37e)[:120])
        log("stage4", status="glm-int4-ok", joint_1pass=joint_1pass,
            routing=voi_routing,
            sg_rows=len(sg), stats_rows=len(st_rows),
            glm_sel=len(flash_sel), kimi_extra=len(kimi_sel),
            flash_tok=glm_tok, glm_int4_tok=glm_int4_tok)
    except Exception as exc:
        log("stage4", status="glm-stats-save-failed", err=repr(exc)[:140])

    # Save pre-PB115 Stage-3c OOF so defensive PB37 fallback fits on untouched Stage-3c distribution.
    pre_pb115_oof = np.asarray(cur_oof, dtype=np.float64).copy()
    # Flash IQ3 via ntl-segrun over NTLK tokens (glm_sel ONLY), segments ASCENDING.
    flash_reserve_s = float(os.environ.get("NTLLM_FLASH_RESERVE_S", "2400"))
    flash_seg_cap_s = float(os.environ.get("NTLLM_FLASH_SEG_CAP_S", "900"))
    pb115_ok = False
    matched: list[int] = []
    sf: dict[int, np.ndarray] = {}
    if not has_flash:
        log("stage4", status="flash-skipped-missing-assets",
            segrun=bool(segrun_src), flash_segs=len(flash_segs))
    elif not flash_sel:
        log("stage4", status="flash-skipped-no-glm-rows")
    elif (remaining_s() - RESERVE_S - flash_reserve_s) < 300.0:
        log("stage4", status="flash-skipped-low-budget",
            remaining_s=round(remaining_s()), reserve_s=round(flash_reserve_s))
    else:
        prefix = list(map(int, glm_prefix.read_text().split()))
        seqs_ids = []
        for i in flash_sel:
            ids = tok.encode(texts[i], add_special_tokens=False).ids[:512] if tok is not None else []
            seqs_ids.append(prefix + list(ids))
        ctk = work4 / "flash_tokens.ntlk"
        _write_ntlk(ctk, seqs_ids, len(prefix))
        v1_bin = (Path("/kaggle/temp") / "v1_bin") if Path("/kaggle").exists() else (SCRATCH / "v1_bin")
        v1_bin.mkdir(parents=True, exist_ok=True)
        segrun = v1_bin / "ntl-segrun"
        shutil.copy2(segrun_src, segrun); os.chmod(segrun, 0o755)
        lib_dir = segrun_src.parent / "lib"
        ld = str(lib_dir) + (":" + os.environ.get("LD_LIBRARY_PATH", "") if os.environ.get("LD_LIBRARY_PATH") else "")
        try:
            import torch as _torch
            n_gpu = int(_torch.cuda.device_count())
        except Exception:
            n_gpu = 0
        st_paths = [work4 / "flash_state_0.bin", work4 / "flash_state_1.bin"]
        sc_path = work4 / "flash_scores.ntlp"
        seq_batch = 8
        flash_ok = True
        for k, seg in enumerate(flash_segs):
            last = k == len(flash_segs) - 1
            st_in = st_paths[(k - 1) % 2]
            out_path = sc_path if last else st_paths[k % 2]
            while True:
                avail_flash = remaining_s() - RESERVE_S - flash_reserve_s
                seg_cap = min(flash_seg_cap_s, avail_flash)
                if seg_cap < 120.0:
                    log("stage4", status="flash-budget-stop", seg=k,
                        remaining_s=round(remaining_s()), reserve_s=round(flash_reserve_s))
                    flash_ok = False; break
                out_path.unlink(missing_ok=True)
                cmd = [str(segrun), "run", "--model", str(seg), "--tokens", str(ctk),
                       "--threads", "4", "--seq-batch", str(seq_batch),
                       "--state-dtype", "bf16", "--pack", "--ubatch-div", "2",
                       *(["--split-mid"] if n_gpu >= 2 else []),
                       *(["--state-in", str(st_in)] if k > 0 else []),
                       "--out", str(out_path)]
                t_seg = time.monotonic()
                ok_seg = run_cmd(cmd, [out_path], cap_s=seg_cap, env_extra={"LD_LIBRARY_PATH": ld})
                el_seg = time.monotonic() - t_seg
                if ok_seg:
                    if k > 0 and st_in.exists():
                        st_in.unlink(missing_ok=True)
                    break
                out_path.unlink(missing_ok=True)
                if el_seg >= 0.9 * seg_cap:
                    log("stage4", status="flash-seg-timeout-abort", seg=k,
                        elapsed_s=round(el_seg, 1), seg_cap=round(seg_cap, 1),
                        seq_batch=seq_batch)
                    flash_ok = False; break
                if seq_batch > 1:
                    seq_batch //= 2; continue  # retry halved: 8 -> 4 -> 2 -> 1 (non-timeout only)
                flash_ok = False; break
            if not flash_ok:
                break
        for _sp in st_paths:
            _sp.unlink(missing_ok=True)
        if not flash_ok or not sc_path.exists():
            log("stage4", status="flash-failed", segs=len(flash_segs))
            pb115_ok = False
        else:
            raw_sf = None
            try:
                raw_sf = _read_ntlp(sc_path)
            except Exception as exc:
                log("stage4", status="bad-ntlp", err=repr(exc)[:120])
                pb115_ok = False
            if raw_sf is not None:
                sf = {flash_sel[pos]: arr for pos, arr in raw_sf.items() if 0 <= pos < len(flash_sel)}
                matched = sorted(i for i in flash_sel if i in sg and i in sf and len(sg[i]) == len(sf[i]) > 0)
                if not matched:
                    log("stage4", status="skipped-no-matched", glm=len(sg), flash=len(sf))
                    pb115_ok = False
                else:
                    # PB115 strictly regularized 2-column GLM offset, fit on train OOF only.
                    try:
                        pb_df = pd.read_parquet(pb_train_path)
                        if "id" not in pb_df:
                            raise ValueError("pb_train parquet needs id")
                        pb_df = pb_df.set_index(pb_df["id"].astype(str))
                        names = list(pbfeat.NAMES)
                        Xtr = _clip_feats(pb_df.loc[train_ids, names].to_numpy(np.float64))
                        rows_x = []
                        for i in matched:
                            out = pbfeat.features(sf[i], sg[i], len(texts[i]), max_tokens=512)
                            if hasattr(out, "columns") and hasattr(out, "loc"):
                                vals = out.loc[:, names].to_numpy(np.float64).ravel()
                            elif isinstance(out, dict):
                                vals = np.concatenate([np.asarray(out[k], dtype=np.float64).ravel() for k in names])
                            else:
                                vals = np.asarray(out, dtype=np.float64).ravel()
                            if vals.size != len(names):
                                raise ValueError("pbfeat.features size mismatch vs pbfeat.NAMES")
                            rows_x.append(vals)
                        Xpb = _clip_feats(np.stack(rows_x))
                        try:
                            np.savez(
                                work4 / "pb115_live_test.npz",
                                rows=np.asarray(matched, dtype=np.int64),
                                X=Xpb.astype(np.float32),
                                names=np.asarray(names, dtype="U"),
                            )
                        except Exception as _pbe:
                            log("stage4", status="pb115-live-save-warn", err=repr(_pbe)[:120])
                        W_pb, pb_oof = F["fit_offset_stage"](cur_oof, Xtr, y, prompts,
                                                             allowed_cols=GLM_COLS, lam=0.01)
                        m = np.array(matched, dtype=np.int64)
                        cur_test = cur_test.copy()
                        cur_test[m] = F["apply_offset_stage"](cur_test[m], Xpb, W_pb)
                        if route_mask_oof:
                            pb_oof_use = cur_oof.copy()
                            pb_oof_use[oof_glm_rows] = pb_oof[oof_glm_rows]
                            cur_oof = pb_oof_use
                        else:
                            cur_oof = pb_oof
                        pb115_ok = True
                        write_submission(test_ids, cur_test, "stage4-pb115")
                        log("stage4", status="pb115-ok", matched=len(matched),
                            oof_routed=(int(oof_glm_rows.size) if route_mask_oof else len(train_ids)))
                    except Exception as exc:
                        log("stage4", status="pb115-failed", err=repr(exc)[:160])
                        pb115_ok = False

    # GLM-5.3-only 37-feature OOF fallback when Flash/PB115 failed (strict OOF NLL gate).
    if not pb115_ok and sg:
        try:
            pb37_res = _fit_glm_pb37_offset(
                F, cur_oof, pb_train_path, pbfeat, train_ids, y, prompts,
                sg, texts, sorted(sg.keys()),
                oof_mask_rows=oof_glm_int4_rows, route_mask_oof=route_mask_oof)
            if pb37_res is not None:
                if pb37_res["improved"]:
                    gm = np.array(pb37_res["rows"], dtype=np.int64)
                    cur_test = cur_test.copy()
                    cur_test[gm] = F["apply_offset_stage"](cur_test[gm], pb37_res["Xg"], pb37_res["W"])
                    cur_oof = pb37_res["oof_lp"]
                    write_submission(test_ids, cur_test, "stage4-glm53-only")
                    log("stage4", status="glm53-only-fallback-ok", rows=len(pb37_res["rows"]),
                        oof_routed=(int(oof_glm_int4_rows.size) if route_mask_oof else len(train_ids)),
                        nll_before=round(pb37_res["nll_before"], 6),
                        nll_after=round(pb37_res["nll_after"], 6))
                else:
                    log("stage4", status="glm53-only-fallback-no-cv-gain",
                        nll_before=round(pb37_res["nll_before"], 6),
                        nll_after=round(pb37_res["nll_after"], 6))
        except Exception as exc:
            log("stage4", status="glm53-only-fallback-failed", err=repr(exc)[:160])

    # Bit-identical cols4 12-channel CNNs, trained layout (INT4=a, Flash=b).
    if pb115_ok and matched:
        try:
            m = np.array(matched, dtype=np.int64)
            seqs_a = [_bin_top1(sg[i]) for i in matched]
            seqs_b = [_bin_top1(sf[i]) for i in matched]
            seqs, _names, _swap, _flip = F["build_pair_channels"](
                seqs_a, seqs_b, columns_a=("lp", "ent", "m2", "top1"),
                columns_b=("lp", "ent", "m2", "top1"))
            import torch
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            for kind, lams, pos in (("cnn3", (1e-3, float("inf"), float("inf")), 0),
                                    ("cnn18", (float("inf"), 1e-2, float("inf")), 1)):
                if not has_time(120):
                    break
                fin = cnn_final(kind)
                coof = cnn_oof(kind, train_ids)
                if fin is None or coof is None:
                    log("stage4", cnn=kind, status="skipped-no-assets"); continue
                model, _meta = F["load_reader"](fin, device=dev)
                lp_cnn = F["predict_logprobs"](model, seqs, mode="multiclass")
                ctest = expand_cnn3(lp_cnn) if kind == "cnn3" else to_logprobs(lp_cnn)
                # Strict parity: both tracks take the same single-level
                # update on the running pair (CNN3:G, then CNN18:B only).
                # CNN18 fits on cur_oof (post-CNN3:G, or pb_oof if cnn3 was
                # skipped), never on pb_oof directly, with inf G/W lambdas
                # so beta_G = beta_W = 0 exactly (cnn3 likewise has
                # beta_B = beta_W = 0); bt_t below is then exactly the
                # transformation cross-fitted into _boof.
                beta, _boof = F["fit_hierarchical_cnn_gbw"](
                    cur_oof, coof, y, prompts,
                    family_cols=FAM_ALL, glm_cols=([9], [10]), lambdas=lams)
                beta = np.asarray(beta, dtype=np.float64).ravel()
                assert beta.shape == (3,)
                assert float(beta[2]) == 0.0  # beta_W = 0 strictly
                if kind == "cnn3":
                    assert float(beta[1]) == 0.0  # beta_B = 0 strictly (G-only)
                else:
                    assert float(beta[0]) == 0.0  # beta_G = 0 strictly (B-only)
                bt = [0.0, 0.0, 0.0]; bt[pos] = float(beta[pos])
                bt_t = tuple(bt)
                cur_test = cur_test.copy()
                cur_test[m] = F["apply_hierarchical_cnn_gbw"](
                    cur_test[m], ctest, bt_t, family_cols=FAM_ALL, glm_cols=([9], [10]))
                # Strict OOF (P0): train track takes the fitter's prompt-grouped
                # cross-fitted log-probs (_boof), masked to oof_glm_rows when
                # route_mask_oof=1 so train/test routing matches. Test rows keep
                # the exact full-fit bt_t application above.
                _boof_arr = np.asarray(_boof, dtype=np.float64)
                if route_mask_oof:
                    _cnn_oof_use = cur_oof.copy()
                    _cnn_oof_use[oof_glm_rows] = _boof_arr[oof_glm_rows]
                    cur_oof = _cnn_oof_use
                else:
                    cur_oof = _boof_arr
                write_submission(test_ids, cur_test, f"stage4-cnn-{kind}")
                log("stage4", cnn=kind, beta=round(float(beta[pos]), 4), matched=len(matched),
                    oof_routed=(int(oof_glm_rows.size) if route_mask_oof else len(train_ids)),
                    strict_oof=True)
        except Exception as exc:
            log("stage4", status="cnn-failed", err=repr(exc)[:160])

    # Mutually exclusive defensive PB37 fallback on uncovered GLM candidates (G \ F) ∩ R_G.
    if pb115_ok and sg and os.environ.get("NTLLM_GLM_PB37_FALLBACK", "0").strip() == "1":
        try:
            glm_cand_set = set(glm_cand)
            matched_set = set(matched)
            pb37_cand = sorted(
                i for i in sg
                if i in glm_cand_set and i not in matched_set
                and sg[i].ndim == 2 and sg[i].shape[1] >= 4
                and len(sg[i]) > 0 and np.isfinite(sg[i]).all()
            )
            assert matched_set.isdisjoint(pb37_cand), \
                "PB37 defensive fallback rows must be strictly disjoint from PB115 matched!"
            if not pb37_cand:
                log("stage4", status="pb37-fallback-skip", pb37_fallback_rows=0)
            else:
                pb37_res = _fit_glm_pb37_offset(
                    F, pre_pb115_oof, pb_train_path, pbfeat, train_ids, y, prompts,
                    sg, texts, pb37_cand,
                    oof_mask_rows=oof_glm_rows, route_mask_oof=route_mask_oof)
                if pb37_res is not None and pb37_res["improved"]:
                    pm = np.array(pb37_res["rows"], dtype=np.int64)
                    assert matched_set.isdisjoint(pb37_res["rows"]), \
                        "PB37 defensive fallback rows overlapped PB115 matched!"
                    cur_test = cur_test.copy()
                    cur_test[pm] = F["apply_offset_stage"](cur_test[pm], pb37_res["Xg"], pb37_res["W"])
                    write_submission(test_ids, cur_test, "stage4-pb37-fallback")
                    log("stage4", status="pb37-fallback-ok",
                        pb37_fallback_rows=len(pb37_res["rows"]),
                        nll_before=round(pb37_res["nll_before"], 6),
                        nll_after=round(pb37_res["nll_after"], 6))
                else:
                    log("stage4", status="pb37-fallback-no-cv-gain",
                        pb37_fallback_rows=len(pb37_cand),
                        nll_before=(round(pb37_res["nll_before"], 6) if pb37_res else None),
                        nll_after=(round(pb37_res["nll_after"], 6) if pb37_res else None))
        except Exception as exc:
            log("stage4", status="pb37-fallback-failed", err=repr(exc)[:160])
    return cur_oof, cur_test

def json_cfg(name: str) -> dict:
    p = find_file(name)
    try: return json.loads(p.read_text()) if p else {}
    except Exception: return {}

def _center_family_delta(delta: np.ndarray, counts: np.ndarray) -> np.ndarray:
    out = np.asarray(delta, dtype=np.float64).copy()
    for cols in FAM_ATLAS.values():
        block = out[:, cols]
        has = counts[:, cols] > 0 if counts is not None else np.ones(block.shape, bool)
        mean = np.where(has, block, 0.0).sum(axis=1, keepdims=True) / \
            np.maximum(has.sum(axis=1, keepdims=True), 1)
        out[:, cols] = np.where(has, block - mean, 0.0)
    return out

def _atlas14_include_gemini() -> bool:
    return os.environ.get("NTLLM_ATLAS14_GEMINI", "0") == "1"

def _find_atl8_oof() -> Path | None:
    return find_file("train_atl8_18col_oof.npz") or find_file("train_atl8_oof.npz")

def _atlas_train_delta(train_ids, *, include_a8: bool = True,
                       include_a14: bool = True) -> np.ndarray | None:
    """Centered (N,18) train delta matching active ATLAS sub-experts and test routing."""
    sum_delta = np.zeros((len(train_ids), C), dtype=np.float64)
    counts = np.zeros((len(train_ids), C), dtype=np.float64)
    a14_fams = (("Claude", "claude"), ("Gemini", "gemini"), ("GPT", "gpt")) \
        if _atlas14_include_gemini() else (("Claude", "claude"), ("GPT", "gpt"))
    specs = []
    if include_a8:
        specs.append(("__atl8__", (("Claude", "claude"), ("GPT", "gpt"))))
    if include_a14:
        specs.append(("train_atl14_oof.npz", a14_fams))
    if not specs:
        return None
    for fname, fam_pairs in specs:
        path = _find_atl8_oof() if fname == "__atl8__" else find_file(fname)
        if path is None:
            continue
        try:
            with _load_npz(path) as z:
                ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
                pos = {v: i for i, v in enumerate(ids)} if ids else None
                if pos is not None and any(t not in pos for t in train_ids):
                    continue
                for fam, key in fam_pairs:
                    if key not in z.files:
                        continue
                    arr = np.asarray(z[key], dtype=np.float64)
                    cols = FAM_ATLAS[fam]
                    if arr.ndim != 2 or arr.shape[1] != len(cols):
                        continue
                    if pos is not None:
                        arr = arr[[pos[t] for t in train_ids]]
                    elif arr.shape[0] != len(train_ids):
                        continue
                    sum_delta[:, cols] += arr - arr.mean(axis=1, keepdims=True)
                    counts[:, cols] += 1.0
        except Exception as exc:
            log("stage6", file=fname, err=repr(exc)[:120])
    if not (counts > 0).any():
        return None
    return np.where(counts > 0, sum_delta / np.maximum(counts, 1.0), 0.0)

def _atlas_train_channels(train_ids) -> dict[str, np.ndarray]:
    """Per-sub-expert [N,18] train arrays (NaN = unscored) for joint fusion.

    ``a8_gc`` and (by default) ``a14_gc`` carry Claude+GPT blocks (Gemini
    stays NaN so dedicated Gemini CLM tagdiff owns Gemini without dilution
    and ATLAS-14B skips Gemini on Kaggle test). Set ``NTLLM_ATLAS14_GEMINI=1``
    to include Gemini in ``a14``.
    """
    channels: dict[str, np.ndarray] = {}
    inc_gem = _atlas14_include_gemini()
    a14_key = "a14" if inc_gem else "a14_gc"
    a14_fams = (("Claude", "claude"), ("Gemini", "gemini"), ("GPT", "gpt")) \
        if inc_gem else (("Claude", "claude"), ("GPT", "gpt"))
    specs = (
        ("a8_gc", "__atl8__", (("Claude", "claude"), ("GPT", "gpt"))),
        (a14_key, "train_atl14_oof.npz", a14_fams),
    )
    for ch_name, fname, fam_pairs in specs:
        path = _find_atl8_oof() if fname == "__atl8__" else find_file(fname)
        if path is None:
            continue
        arr18 = np.full((len(train_ids), C), np.nan, dtype=np.float64)
        ok = False
        try:
            with _load_npz(path) as z:
                ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
                pos = {v: i for i, v in enumerate(ids)} if ids else None
                if pos is not None and any(t not in pos for t in train_ids):
                    continue
                for fam, key in fam_pairs:
                    if key not in z.files:
                        continue
                    arr = np.asarray(z[key], dtype=np.float64)
                    cols = FAM_ATLAS[fam]
                    if arr.ndim != 2 or arr.shape[1] != len(cols):
                        continue
                    if pos is not None:
                        arr = arr[[pos[t] for t in train_ids]]
                    elif arr.shape[0] != len(train_ids):
                        continue
                    arr18[:, cols] = arr
                    ok = True
        except Exception as exc:
            log("stage6", file=fname, err=repr(exc)[:120])
        if ok:
            channels[ch_name] = arr18
    return channels


def _atlas_test_channel(jobs, n_rows: int) -> np.ndarray:
    """[N,18] NaN-filled raw ATLAS test blocks from (rows, out_path, cols) jobs."""
    arr18 = np.full((n_rows, C), np.nan, dtype=np.float64)
    for rows, out_path, cols in jobs:
        if not Path(out_path).exists() or len(rows) == 0:
            continue
        try:
            arr = np.load(out_path).astype(np.float64)
        except Exception as exc:
            log("stage6", job=Path(out_path).name, err=repr(exc)[:100]); continue
        if arr.shape == (len(rows), C):
            block = arr[:, cols]
        elif arr.shape == (len(rows), len(cols)):
            block = arr
        elif arr.shape == (len(cols), len(rows)):
            block = arr.T
        else:
            log("stage6", job=Path(out_path).name, bad_shape=arr.shape); continue
        rows_arr = np.asarray(rows, dtype=np.int64)
        ok_r = np.isfinite(block).all(axis=1)
        if ok_r.any():
            arr18[np.ix_(rows_arr[ok_r], cols)] = block[ok_r]
    return arr18


def _atl_std(x: np.ndarray, mean, scale) -> np.ndarray:
    m = np.asarray(mean, dtype=np.float64) if mean is not None else 0.0
    s = np.asarray(scale, dtype=np.float64) if scale is not None else 1.0
    return (x - m) / np.where(s == 0, 1.0, s)

def _atl_apply2(base_lp, delta8, counts8, delta14, counts14, cfg2, cfg1):
    """Exact Siddhant fallback (_atl_apply2 from run_cell.py): GPT + Claude 8B+14B."""
    out = np.asarray(base_lp, dtype=np.float64).copy()
    for fam_key, fam_name in (("gpt", "GPT"), ("claude", "Claude")):
        f2 = cfg2.get(fam_key) if isinstance(cfg2, dict) else None
        f1 = cfg1.get(fam_key) if isinstance(cfg1, dict) else None
        if not isinstance(f2, dict) and not isinstance(f1, dict):
            continue
        cols = (f2 or f1).get("cols", FAM_ATLAS[fam_name])
        topk = int((f2 or f1).get("topk", 2))
        ok1 = (counts8[:, cols] > 0).all(axis=1)
        ok2 = ok1 & (counts14[:, cols] > 0).all(axis=1)
        r = np.isin(np.argsort(-out, axis=1)[:, :topk], cols).any(axis=1)
        r2, r1 = r & ok2, r & ok1 & ~ok2
        if r2.any() and isinstance(f2, dict) and "W" in f2:
            a = delta8[np.ix_(r2, cols)]
            b = delta14[np.ix_(r2, cols)]
            a = a - a.mean(axis=1, keepdims=True)
            b = b - b.mean(axis=1, keepdims=True)
            x = _atl_std(a, f2.get("z1_mean"), f2.get("z1_std")) + _atl_std(b, f2.get("z2_mean"), f2.get("z2_std"))
            out[np.ix_(r2, cols)] += _atl_std(x, f2.get("mean"), f2.get("scale")) @ np.asarray(f2["W"], dtype=np.float64)
        if r1.any() and isinstance(f1, dict) and "W" in f1:
            a = delta8[np.ix_(r1, cols)]
            a = a - a.mean(axis=1, keepdims=True)
            out[np.ix_(r1, cols)] += _atl_std(a, f1.get("mean"), f1.get("scale")) @ np.asarray(f1["W"], dtype=np.float64)
    return to_logprobs(out)

def _atl_apply_gem(base_lp, delta14, counts14, cfg2):
    """Exact Siddhant fallback (_atl_apply_gem from run_cell.py): Gemini 14B."""
    out = np.asarray(base_lp, dtype=np.float64).copy()
    f = cfg2.get("gemini") if isinstance(cfg2, dict) else None
    if not isinstance(f, dict) or "W" not in f:
        return to_logprobs(out)
    cols = f.get("cols", FAM_ATLAS["Gemini"])
    topk = int(f.get("topk", 2))
    r = np.isin(np.argsort(-out, axis=1)[:, :topk], cols).any(axis=1) & (counts14[:, cols] > 0).all(axis=1)
    if r.any():
        x = delta14[np.ix_(r, cols)]
        x = x - x.mean(axis=1, keepdims=True)
        out[np.ix_(r, cols)] += _atl_std(x, f.get("mean"), f.get("scale")) @ np.asarray(f["W"], dtype=np.float64)
    return to_logprobs(out)

def stage6_atlas(F, test_csv, train_ids, test_ids, y, prompts, oof_lp, test_lp,
                 channels_sink=None):
    """ATLAS experts routed by exact topk=2; OOF family-mass fit or JSON fallback.

    ``channels_sink`` (optional dict) receives the separated ATLAS
    sub-expert channels ``{"train": [a8_gc?, a14?], "test": [...]}`` for
    the later joint family fusion in Stage 5b; the ATLAS-only fit and
    its checkpoint here are unchanged (budget-safe intermediate).
    """
    if not has_time(240) or test_lp is None:
        log("stage6", status="skipped"); return oof_lp, test_lp
    skip_a8 = os.environ.get("NTLLM_SKIP_ATLAS8", "0") == "1"
    skip_a14 = os.environ.get("NTLLM_SKIP_ATLAS14", "0") == "1"
    if skip_a8 and skip_a14:
        log("stage6", status="skipped-both-atlas-disabled")
        return oof_lp, test_lp
    try:
        script = find_file("atlas_member2.py")
        w8, w14 = find_file("atl8_stage1.safetensors"), find_file("atl14_stage1.safetensors")
        base8 = base_for(["8b-base"], ["qwen-3", "8b"], ["8b"])
        base14 = base_for(["14b-base"], ["qwen-3", "14b"], ["14b"])
        run_a8 = (not skip_a8) and (w8 is not None and base8 is not None)
        run_a14 = (not skip_a14) and (w14 is not None and base14 is not None)
        if skip_a8:
            log("stage6", model="atlas8", status="skipped-atlas8-disabled")
        if skip_a14:
            log("stage6", model="atlas14", status="skipped-atlas14-disabled")
        if script is None or (not run_a8 and not run_a14):
            log("stage6", status="skipped-missing-assets", script=bool(script),
                w8=bool(w8), w14=bool(w14), base8=bool(base8), base14=bool(base14),
                skip_a8=skip_a8, skip_a14=skip_a14)
            return oof_lp, test_lp
        SCRATCH.mkdir(parents=True, exist_ok=True)
        # Exact topk=2 routing (NOT argmax): any family intersecting top-2 gets experts.
        rows_by_fam = {fam: np.flatnonzero(np.isin(np.argsort(-test_lp, 1)[:, :2], cols).any(1)).astype(np.int64)
                       for fam, cols in FAM_ATLAS.items()}
        rows_g, rows_c, rows_m = rows_by_fam["GPT"], rows_by_fam["Claude"], rows_by_fam["Gemini"]
        rg, rc, rm = (SCRATCH / "atlas_rows_g.npy", SCRATCH / "atlas_rows_c.npy",
                      SCRATCH / "atlas_rows_m.npy")
        for path, rows in ((rg, rows_g), (rc, rows_c), (rm, rows_m)):
            if not path.exists():
                np.save(path, rows)
        og, oc = SCRATCH / "atlas8_out_g.npy", SCRATCH / "atlas8_out_c.npy"
        om, og2, oc2 = (SCRATCH / "atlas14_out_m.npy", SCRATCH / "atlas14_out_g.npy",
                        SCRATCH / "atlas14_out_c.npy")
        py = sys.executable
        if run_a8 and not (og.exists() and oc.exists()):
            a8_default_kimi = 9000.0 if not run_a14 else 10800.0
            a8_res = _stage_reserve_s("NTLLM_ATLAS8_RESERVE_S", a8_default_kimi, 3000.0)
            a8_cap = remaining_s() - RESERVE_S - a8_res
            if a8_cap >= 300.0:
                bud = int(max(60.0, a8_cap - 180.0))
                cmd = [py, "-u", str(script), str(test_csv), str(base8), str(w8),
                       "--budget", str(bud), "--bs", "16", "--lchunk", "32",
                       "--job", f"{rg}:11,12,13,14,15:{og}",
                       "--job", f"{rc}:0,1,2,3,4:{oc}"]
                run_cmd(cmd, [og, oc], cap_s=a8_cap)
            else:
                log("stage6", model="atlas8", status="budget-skip-preserve-downstream",
                    remaining_s=round(remaining_s()), reserve_s=round(a8_res))
        inc_gem = _atlas14_include_gemini()
        a14_needed = [om, og2, oc2] if inc_gem else [og2, oc2]
        if run_a14 and not all(p.exists() for p in a14_needed):
            a14_res = _stage_reserve_s("NTLLM_ATLAS14_RESERVE_S", 9000.0, 2400.0)
            a14_cap = remaining_s() - RESERVE_S - a14_res
            if a14_cap >= 300.0:
                bud = int(max(60.0, a14_cap - 180.0))
                cmd = [py, "-u", str(script), str(test_csv), str(base14), str(w14),
                       "--budget", str(bud), "--emb_cpu", "--bs", "8", "--lchunk", "16"]
                if inc_gem:
                    cmd += ["--job", f"{rm}:5,6,7,8:{om}"]
                cmd += ["--job", f"{rg}:11,12,13,14,15:{og2}",
                        "--job", f"{rc}:0,1,2,3,4:{oc2}"]
                run_cmd(cmd, a14_needed, cap_s=a14_cap)
            else:
                log("stage6", model="atlas14", status="budget-skip-preserve-downstream",
                    remaining_s=round(remaining_s()), reserve_s=round(a14_res))

        def _collect(jobs):
            delta = np.zeros((len(test_ids), C)); counts = np.zeros((len(test_ids), C))
            for rows, out_path, cols in jobs:
                if not Path(out_path).exists() or len(rows) == 0:
                    continue
                try:
                    arr = np.load(out_path).astype(np.float64)
                except Exception as exc:
                    log("stage6", job=Path(out_path).name, err=repr(exc)[:100]); continue
                if arr.shape == (len(rows), C):
                    block = arr[:, cols]
                elif arr.shape == (len(rows), len(cols)):
                    block = arr
                elif arr.shape == (len(cols), len(rows)):
                    block = arr.T
                else:
                    log("stage6", job=Path(out_path).name, bad_shape=arr.shape); continue
                rows_arr = np.asarray(rows, dtype=np.int64)
                ok_r = np.isfinite(block).all(axis=1)
                n_bad = int((~ok_r).sum())
                if n_bad > 0:
                    log("stage6", job=Path(out_path).name, status="masked-nonfinite-rows",
                        bad_rows=n_bad, total_rows=len(rows_arr))
                if ok_r.any():
                    delta[np.ix_(rows_arr[ok_r], cols)] += block[ok_r]
                    counts[np.ix_(rows_arr[ok_r], cols)] += 1.0
            delta = np.where(counts > 0, delta / np.maximum(counts, 1.0), 0.0)
            return _center_family_delta(delta, counts), counts

        a14_jobs = ([(rows_m, om, FAM_ATLAS["Gemini"])] if inc_gem else []) + [
            (rows_g, og2, FAM_ATLAS["GPT"]), (rows_c, oc2, FAM_ATLAS["Claude"])]
        if run_a8:
            delta8, counts8 = _collect([(rows_g, og, FAM_ATLAS["GPT"]), (rows_c, oc, FAM_ATLAS["Claude"])])
        else:
            delta8, counts8 = np.zeros((len(test_ids), C)), np.zeros((len(test_ids), C))
        if run_a14:
            delta14, counts14 = _collect(a14_jobs)
        else:
            delta14, counts14 = np.zeros((len(test_ids), C)), np.zeros((len(test_ids), C))
        has_a8_test = bool((counts8 > 0).any())
        has_a14_test = bool((counts14 > 0).any())
        if not (has_a8_test or has_a14_test):
            log("stage6", status="skipped-no-outputs"); return oof_lp, test_lp
        if channels_sink is not None:
            train_atl = _atlas_train_channels(train_ids)
            a14_key = "a14" if inc_gem else "a14_gc"
            test_atl = {}
            if has_a8_test:
                test_atl["a8_gc"] = _atlas_test_channel(
                    [(rows_g, og, FAM_ATLAS["GPT"]), (rows_c, oc, FAM_ATLAS["Claude"])],
                    len(test_ids))
            if has_a14_test:
                test_atl[a14_key] = _atlas_test_channel(a14_jobs, len(test_ids))
            # Strict train/test sub-expert parity: only include sub-experts that
            # are enabled AND produced finite test scores, and mask train family
            # columns that produced 0 finite test rows. Row-level partial coverage
            # is handled cleanly by _joint_deltas per-row valid denominator.
            _order = [k for k in ("a8_gc", a14_key)
                      if k in train_atl and k in test_atl and np.isfinite(test_atl[k]).any()]
            tr_list, te_list = [], []
            for k in _order:
                tr_a = train_atl[k].copy()
                te_a = test_atl[k]
                for cols in FAM_ATLAS.values():
                    if np.isfinite(tr_a[:, cols]).any() and not np.isfinite(te_a[:, cols]).any():
                        tr_a[:, cols] = np.nan
                tr_list.append(tr_a)
                te_list.append(te_a)
            if _order:
                channels_sink["train"] = tr_list
                channels_sink["test"] = te_list
            log("stage6", status="channels-collected", sub_experts=_order,
                atlas14_gemini=inc_gem, has_a8=has_a8_test, has_a14=has_a14_test)
        # Averaged centered test delta (8B+14B where available), like train averaging.
        both = (counts8 > 0) & (counts14 > 0)
        delta_test = np.where(both, 0.5 * (delta8 + delta14), np.where(counts8 > 0, delta8, delta14))
        gate = np.isin(np.argsort(-test_lp, 1)[:, :2],
                       [c for cols in FAM_ATLAS.values() for c in cols]).any(1)
        delta_train = _atlas_train_delta(
            train_ids, include_a8=has_a8_test, include_a14=has_a14_test)
        if delta_train is not None and oof_lp is not None:
            # Exact topk=2 family mask applied to train and test deltas.
            fam_mask_train = F["family_topk_mask"](oof_lp, FAM_ATLAS, topk=2)
            fam_mask_test = F["family_topk_mask"](test_lp, FAM_ATLAS, topk=2)
            dtr = delta_train.copy(); dte = delta_test.copy()
            for fi, cols in enumerate(FAM_ATLAS.values()):
                dtr[np.ix_(~fam_mask_train[:, fi], cols)] = 0.0
                dte[np.ix_(~fam_mask_test[:, fi], cols)] = 0.0
            betas, _oof6 = F["fit_family_mass_preserving_offset"](
                oof_lp, dtr, y, prompts, family_cols=FAM_ATLAS, l2=10.0)
            cand = F["apply_family_mass_preserving_offset"](test_lp, dte, betas, FAM_ATLAS)
            out = to_logprobs(np.where(gate[:, None], cand, test_lp))
            gate_oof = np.isin(np.argsort(-oof_lp, 1)[:, :2],
                               [c for cols in FAM_ATLAS.values() for c in cols]).any(1)
            oof_out = to_logprobs(np.where(gate_oof[:, None], _oof6, oof_lp))
            write_submission(test_ids, out, "stage6-atlas")
            log("stage6", status="ok-oof", gated=int(gate.sum()),
                rows_g=len(rows_g), rows_c=len(rows_c), rows_m=len(rows_m))
            return oof_out, out
        # JSON fallback ONLY when no train_atl*_oof.npz is attached at all.
        if _find_atl8_oof() is not None \
                or find_file("train_atl14_oof.npz") is not None:
            log("stage6", status="skipped-unaligned-atlas-oof-no-json-fallback")
            return oof_lp, test_lp
        # Fallback: Siddhant fusion JSONs with exact _atl_apply2 / _atl_apply_gem.
        cfg1 = json_cfg("atl_fusion_s1_s1set4_t4.json")
        cfg2 = json_cfg("atl_fusion_avg14g_s1set4_t4.json") or json_cfg("atl_fusion_avg14g_r_t4.json")
        if not cfg1 and not cfg2:
            log("stage6", status="skipped-no-betas"); return oof_lp, test_lp
        out = _atl_apply2(test_lp, delta8, counts8, delta14, counts14, cfg2, cfg1)
        out = _atl_apply_gem(out, delta14, counts14, cfg2)
        write_submission(test_ids, out, "stage6-atlas-json")
        log("stage6", status="ok-json-fallback", gated=int(gate.sum()),
            rows_g=len(rows_g), rows_c=len(rows_c), rows_m=len(rows_m))
        return oof_lp, out
    except Exception as exc:
        log("stage6", status="atlas-failed-keep-prev", err=repr(exc)[:180])
        return oof_lp, test_lp

# ----------------------------------------------------------------------
# Stage 6s: sanpier public class-tagged GPT4 LM (sanpier/ntl-classlm-gpt4)
# as a 1-DOF GPT4 sub-family mass-preserving offset. Exact inference is
# reproduced from sanpier C17_7 clm_member.py in a subprocess worker
# (FP16 LoRA merge in fp32, prefix-token + 8-row reference drift checks,
# 54 tag-difference feats, logistic head, full-passage p_full), scoring
# only topk=2 GPT4-routed test rows. Train side uses the attached
# sanpier_gpt4_train_oof.npz (zero train exposure, Pure-OOS p_full).
# Fusion is crossfit_joint_family_experts with dict channels
# {"sanpier_gpt4": [delta]} (offset_fusion channels: name -> [sub-experts]).
# ----------------------------------------------------------------------
FAM_GPT4 = {"GPT4": [11, 12, 13, 14]}
SANPIER_GPT4_COLS = [11, 12, 13, 14]
SANPIER_GPT4_CLASSES = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]

_SANPIER_GPT4_WORKER_SRC = r'''
# sanpier class-tagged GPT LM worker (C17_7 clm_member.py, full passages).
# Exact FP16 LoRA merge in fp32, prefix token check, 54 feats, logistic
# head, 8-row reference drift check (exit 5 on mismatch), p_full output.
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse, itertools, json, re, sys, time
import numpy as np, pandas as pd, torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

G = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
CH = 512
START = time.monotonic()
T0 = time.time()

def log(*x):
    print("[sanpier-gpt4 %6.0fs]" % (time.time() - T0), *x, flush=True)

def feats(lp):
    D = lp - lp.mean(0, keepdims=True); T = D.shape[1]; f = []
    best = D.argmax(0)
    for c in range(4):
        d = D[c]
        f += [d.mean(), d.std(), *np.percentile(d, [10, 25, 50, 75, 90]),
              d[:16].mean(), d[:32].mean(), d[:64].mean(), d[T // 2:].mean(),
              (best == c).mean()]
    for a_, b_ in itertools.combinations(range(4), 2):
        e = lp[a_] - lp[b_]
        f.append(e.mean() / (e.std() / np.sqrt(T) + 1e-6))
    return f

def head_proba(X, H):
    z = ((X - np.asarray(H["mean"])) / np.asarray(H["scale"])) @ np.asarray(H["coef"]).T + np.asarray(H["intercept"])
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def load_model(base, dtype, device):
    v = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    kw = {("dtype" if v >= (4, 56) else "torch_dtype"): dtype,
          "attn_implementation": "sdpa", "local_files_only": True,
          "device_map": {"": device}}
    m = AutoModelForCausalLM.from_pretrained(base, **kw)
    m.eval(); m.config.use_cache = False
    return m

def merge_lora(model, path, scale):
    sd = load_file(path)
    mods = dict(model.named_modules())
    names = sorted({k.rsplit(".", 1)[0] for k in sd})
    with torch.no_grad():
        for n in names:
            lin = mods[n]; dev = lin.weight.device
            A = sd[n + ".lora_A"].to(dev, torch.float32)
            B = sd[n + ".lora_B"].to(dev, torch.float32)
            assert A.shape == (A.shape[0], lin.in_features) and B.shape == (lin.out_features, A.shape[0]), n
            w = lin.weight.data.float(); w.add_(B @ A, alpha=scale)
            lin.weight.data.copy_(w.to(lin.weight.dtype)); del w
    return len(names)

def token_lp(model, items, pad, device):
    L = max(len(ids) for ids, _ in items); n = len(items)
    x = torch.full((n, L), pad, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    lab = torch.full((n, L), -100, dtype=torch.long)
    for r, (ids, h) in enumerate(items):
        x[r, :len(ids)] = torch.tensor(ids); att[r, :len(ids)] = 1
        lab[r, h:len(ids)] = torch.tensor(ids[h:])
    x, att, lab = x.to(device), att.to(device), lab.to(device)
    with torch.no_grad():
        h = model.model(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]; m = tgt != -100
        rows = m.nonzero(as_tuple=False)[:, 0]
        hs, tg = h[m], tgt[m]; wt = model.lm_head.weight; parts = []
        for a in range(0, len(tg), CH):
            parts.append(torch.log_softmax((hs[a:a + CH] @ wt.t()).float(), -1).gather(-1, tg[a:a + CH, None])[:, 0])
        v = torch.cat(parts).cpu().numpy(); rows = rows.cpu().numpy()
    return [v[rows == r] for r in range(n)]

def lp_split(model, items, pad, device):
    try:
        return token_lp(model, items, pad, device)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
        torch.cuda.empty_cache(); h = len(items) // 2
        return lp_split(model, items[:h], pad, device) + lp_split(model, items[h:], pad, device)

def read(model, tok_ids, enc, pad, device, bs, min_tok, deadline_at=None):
    n = len(tok_ids); out = [[None] * 4 for _ in range(n)]
    jobs = sorted([(i, c) for i in range(n) for c in range(4) if len(tok_ids[i]) >= min_tok],
                  key=lambda j: (-len(tok_ids[j[0]]), j[0], j[1]))
    done = 0; nxt = .25
    for b in range(0, len(jobs), bs):
        if deadline_at is not None and time.monotonic() > deadline_at:
            log(f"deadline-stop done={done} jobs={len(jobs)}"); break
        jb = jobs[b:b + bs]
        vs = lp_split(model, [enc(tok_ids[i], c) for i, c in jb], pad, device)
        for (i, c), v in zip(jb, vs):
            assert len(v) == len(tok_ids[i]); out[i][c] = v
        done += len(jb)
        if done / max(1, len(jobs)) >= nxt:
            log("%d/%d sequences" % (done, len(jobs))); nxt += .25
    res = []
    for i in range(n):
        if any(v is None for v in out[i]):
            res.append(None); continue
        lp = np.stack(out[i]).astype(np.float64)
        res.append(lp if np.isfinite(lp).all() else None)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--assets", required=True)
    ap.add_argument("--train-csv", required=True); ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--deadline-s", type=float, default=0.0)
    a = ap.parse_args()
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    except Exception:
        pass
    info = {"status": "started", "torch": torch.__version__, "transformers": transformers.__version__}
    out_base = a.out[:-4] if a.out.endswith(".npz") else a.out
    def save_info(**kw):
        info.update(kw)
        json.dump(info, open(out_base + ".json", "w"), indent=1)
    def finish(code, status, **kw):
        save_info(status=status, **kw); log("status", status); sys.exit(code)
    H = json.load(open(os.path.join(a.assets, "ntl_classlm_head.json")))
    if not (H.get("format") == "ntl-classlm-head-1" and H.get("classes") == G and H.get("prefix") == "Model: {c}\n"):
        finish(5, "bad-head-schema")
    MAXT = int(H["max_text_tokens"]); MIN_TOK = int(H.get("min_text_tokens", 16))
    ad = os.path.join(a.assets, "ntl_classlm_adapter.safetensors")
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    pad = tok.pad_token_id or 0
    head = {c: tok(H["prefix"].format(c=c), add_special_tokens=False).input_ids for c in G}
    if [head[c] for c in G] != H["prefix_ids"]:
        finish(5, "prefix_token_mismatch")
    enc = lambda ids, c: (head[G[c]] + ids, len(head[G[c]]))
    text_ids = lambda texts: [tok(str(t), add_special_tokens=False).input_ids for t in texts]
    R = json.load(open(os.path.join(a.assets, "ntl_classlm_reference.json")))
    tr = pd.read_csv(a.train_csv, dtype={"id": str}).set_index("id")
    if any(i not in tr.index for i in R["ids"]):
        finish(5, "ref_ids_missing_from_train_csv")
    ref_ids = [ids[:MAXT] for ids in text_ids(tr.loc[R["ids"], "text"].tolist())]
    if ref_ids != R["tok_ids"]:
        finish(5, "ref_tokens_differ")
    t = time.time()
    model = load_model(a.base, torch.float16, a.device)
    n_lora = merge_lora(model, ad, float(H["lora_scale"]))
    if int(H.get("lora_modules", n_lora)) != n_lora:
        finish(5, "lora_module_count_mismatch", n_lora=n_lora)
    info["load_s"] = time.time() - t
    log("model fp16 on", a.device, "+", n_lora, "LoRA projections merged in %.0fs" % info["load_s"])
    t = time.time(); lr = read(model, ref_ids, enc, pad, a.device, a.bs, MIN_TOK)
    bad = [i for i, v in enumerate(lr) if v is None]
    if bad:
        finish(5, "ref_not_finite", ref_bad=bad)
    Xr = np.array([feats(v) for v in lr]); Pr = head_proba(Xr, H)
    dz = np.abs((Xr - np.asarray(R["feats"])) / np.asarray(H["scale"]))
    dp = np.abs(Pr - np.asarray(R["p"]))
    info["ref"] = {"rows": len(lr), "max_abs_dfeat_z": float(dz.max()),
                   "mean_abs_dfeat_z": float(dz.mean()), "max_abs_dp": float(dp.max()),
                   "argmax_equal": int((Pr.argmax(1) == np.asarray(R["p"]).argmax(1)).sum()),
                   "tol_p": R["tol_p"], "s": time.time() - t}
    log("reference check", json.dumps(info["ref"]))
    if dp.max() > R["tol_p"] or info["ref"]["argmax_equal"] < len(lr):
        finish(5, "ref_mismatch")
    d = pd.read_csv(a.texts, dtype={"id": str}); d["text"] = d.text.fillna("").astype(str)
    T = text_ids(d.text); nt = np.array([len(x) for x in T])
    deadline_at = (START + a.deadline_s) if a.deadline_s and a.deadline_s > 0 else None
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.time(); lps = read(model, T, enc, pad, a.device, a.bs, MIN_TOK, deadline_at)
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    el = time.time() - t
    ok = np.array([v is not None for v in lps])
    X = np.full((len(d), 54), np.nan); M = np.full((len(d), 4), np.nan); P = np.full((len(d), 4), np.nan)
    if ok.any():
        X[ok] = np.array([feats(v) for v in lps if v is not None])
        M[ok] = np.array([v.mean(1) for v in lps if v is not None])
        P[ok] = head_proba(X[ok], H)
    status = "done" if bool(ok.all()) else "partial"
    tmp = out_base + ".tmp.npz"
    np.savez(tmp, ids=d.id.to_numpy().astype("U"), ok=ok, ntok=nt, mean_lp=M, feats=X, p_full=P)
    os.replace(tmp, a.out)
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    save_info(status=status, texts=len(d), ok=int(ok.sum()), short=int((nt < MIN_TOK).sum()),
              seconds=el, mean_tokens=float(nt.mean()) if len(nt) else 0.0, bs=a.bs)
    log("done", status, "rows", len(d), "ok", int(ok.sum()))

if __name__ == "__main__":
    main()
'''


def _sanpier_id_str(x) -> str:
    return x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else str(x)


def _sanpier_p4(path, target_ids):
    """(p4 [len(target_ids),4] aligned, ok) from a sanpier .npz, or (None, None).

    Prefers ``p_full`` (then ``p``/prob keys, then log-score keys); ``ids``
    reorder when present, otherwise rows must already match ``target_ids``
    in count. A 4th/18th label order, when stored, is honoured.
    """
    if path is None or not Path(path).exists():
        log("stage6s", status="p4-file-missing", file=None if path is None else Path(path).name)
        return None, None
    try:
        with _load_npz(path) as z:
            files = list(z.files)
            ids = [_sanpier_id_str(x) for x in z["ids"].tolist()] if "ids" in files else None
            ok_src = np.asarray(z["ok"]).astype(bool).ravel() if "ok" in files else None
            col_labels = None
            for k in ("label_names", "classes", "labels"):
                if k in files:
                    try:
                        cand = [_sanpier_id_str(x) for x in z[k].tolist()]
                    except Exception:
                        cand = None
                    if cand and len(cand) in (4, C):
                        col_labels = cand; break
            arr, src_key = None, None
            for k in ("p_full", "p", "proba", "probs", "prob", "p4",
                      "lp", "logprobs", "logits", "scores"):
                if k in files:
                    cand = np.asarray(z[k], dtype=np.float64)
                    if cand.ndim == 2 and cand.shape[1] in (4, C):
                        arr, src_key = cand, k; break
    except Exception as exc:
        log("stage6s", status="p4-load-failed", file=Path(path).name, err=repr(exc)[:140])
        return None, None
    if arr is None:
        log("stage6s", status="p4-no-prob-key", file=Path(path).name, keys=files)
        return None, None
    n = len(target_ids)
    if ids is not None and len(ids) == arr.shape[0]:
        pos = {v: i for i, v in enumerate(ids)}
        if any(t not in pos for t in target_ids):
            log("stage6s", status="p4-ids-mismatch", file=Path(path).name)
            return None, None
        idx = np.array([pos[t] for t in target_ids], dtype=np.int64)
        A = arr[idx]
        ok_al = ok_src[idx] if ok_src is not None and len(ok_src) == len(ids) else None
    elif arr.shape[0] == n:
        A, ok_al = arr, ok_src if ok_src is not None and len(ok_src) == n else None
    else:
        log("stage6s", status="p4-bad-rows", file=Path(path).name,
            rows=int(arr.shape[0]), want=n)
        return None, None
    if col_labels is not None and len(col_labels) == A.shape[1] and set(col_labels) == set(LABELS):
        A = A[:, [col_labels.index(s) for s in LABELS]]
    if A.shape[1] == C:
        A = A[:, SANPIER_GPT4_COLS]
    elif A.shape[1] == 4 and col_labels is not None and len(col_labels) == 4 \
            and set(col_labels) == set(SANPIER_GPT4_CLASSES):
        A = A[:, [col_labels.index(s) for s in SANPIER_GPT4_CLASSES]]
    if A.shape[1] != 4:
        log("stage6s", status="p4-bad-cols", file=Path(path).name, cols=int(A.shape[1]))
        return None, None
    finite = np.isfinite(A).all(axis=1)
    is_prob = bool(finite.any() and A[finite].min() >= -1e-9 and A[finite].max() <= 1.0 + 1e-6)
    if is_prob:
        P = np.clip(A, 0.0, None)
        s = P.sum(axis=1, keepdims=True)
        P = np.where(s > 0, P / np.where(s > 0, s, 1.0), np.nan)
    else:
        Af = np.where(np.isfinite(A), A, -np.inf)
        mx = Af.max(axis=1, keepdims=True)
        E = np.exp(np.where(np.isfinite(mx), Af - mx, -np.inf))
        s = E.sum(axis=1, keepdims=True)
        P = np.where(s > 0, E / np.where(s > 0, s, 1.0), np.nan)
    ok = finite & np.isfinite(P).all(axis=1)
    if ok_al is not None:
        ok = ok & np.asarray(ok_al, dtype=bool).ravel()
    log("stage6s", file=Path(path).name, key=src_key, rows_ok=int(ok.sum()), rows=n)
    return P, ok


def _sanpier_gpt4_delta(p4, ok):
    """Centered log p_full in GPT4 cols (NaN outside and where ~ok)."""
    p4 = np.asarray(p4, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool).ravel() & np.isfinite(p4).all(axis=1)
    d = np.full((p4.shape[0], C), np.nan, dtype=np.float64)
    blk = np.full((p4.shape[0], 4), np.nan, dtype=np.float64)
    if ok.any():
        lp = np.log(np.clip(p4[ok], 1e-12, 1.0))
        blk[ok] = lp - lp.mean(axis=1, keepdims=True)
    d[:, SANPIER_GPT4_COLS] = blk
    return d


def _sanpier_train_feats(path, target_ids):
    """(feats [len(target_ids), D] aligned, ok) from sanpier train OOF .npz, or (None, None)."""
    if path is None or not Path(path).exists():
        return None, None
    try:
        with _load_npz(path) as z:
            files = list(z.files)
            if "feats" not in files:
                return None, None
            feats = np.asarray(z["feats"], dtype=np.float64)
            ids = [_sanpier_id_str(x) for x in z["ids"].tolist()] if "ids" in files else None
            ok_src = np.asarray(z["ok"]).astype(bool).ravel() if "ok" in files else None
    except Exception as exc:
        log("stage6s", status="train-feats-load-failed", file=Path(path).name, err=repr(exc)[:140])
        return None, None
    if feats.ndim != 2 or feats.shape[1] < 4:
        return None, None
    n = len(target_ids)
    if ids is not None and len(ids) == feats.shape[0]:
        pos = {v: i for i, v in enumerate(ids)}
        if any(t not in pos for t in target_ids):
            return None, None
        idx = np.array([pos[t] for t in target_ids], dtype=np.int64)
        X = feats[idx]
        ok_al = ok_src[idx] if ok_src is not None and len(ok_src) == len(ids) else None
    elif feats.shape[0] == n:
        X = feats
        ok_al = ok_src if ok_src is not None and len(ok_src) == n else None
    else:
        return None, None
    ok = np.isfinite(X).all(axis=1)
    if ok_al is not None:
        ok = ok & np.asarray(ok_al, dtype=bool).ravel()
    return X, ok


def _sanpier_crossfit_p4_from_feats(feats, ok, y, prompts, C_reg: float = 0.03,
                                    subset_idx=None, n_splits: int = 5):
    """Strict global-prompt-grouped OOF p4 [N, 4] fit ONLY on GPT4 rows inside each train fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    idx_sub = np.arange(n, dtype=np.int64) if subset_idx is None else np.asarray(subset_idx, dtype=np.int64)
    p4_out = np.full((n, 4), np.nan, dtype=np.float64)
    ok_out = np.zeros(n, dtype=bool)
    p_sub = np.asarray(prompts).ravel()[idx_sub]
    n_uniq = int(np.unique(p_sub).size)
    if n_uniq < 2:
        return p4_out, ok_out
    k = int(min(int(n_splits), n_uniq))
    g4_map = {int(c): j for j, c in enumerate(SANPIER_GPT4_COLS)}
    is_g4 = np.isin(y, SANPIER_GPT4_COLS) & ok & np.isfinite(feats).all(axis=1)
    gkf = GroupKFold(n_splits=k)
    for tr_rel, va_rel in gkf.split(np.zeros(idx_sub.size), np.zeros(idx_sub.size), p_sub):
        tr_g = idx_sub[tr_rel]
        va_g = idx_sub[va_rel]
        tr_g4 = tr_g[is_g4[tr_g]]
        va_ok = va_g[ok[va_g] & np.isfinite(feats[va_g]).all(axis=1)]
        if tr_g4.size < 8 or va_ok.size == 0:
            continue
        y_tr4 = np.array([g4_map[int(c)] for c in y[tr_g4]], dtype=np.int64)
        if np.unique(y_tr4).size < 4:
            continue
        sc = StandardScaler().fit(feats[tr_g4])
        clf = LogisticRegression(C=float(C_reg), max_iter=1000).fit(sc.transform(feats[tr_g4]), y_tr4)
        p4_out[va_ok] = clf.predict_proba(sc.transform(feats[va_ok]))
        ok_out[va_ok] = True
    return p4_out, ok_out


def _sanpier_fit_nested_and_deploy(F, cur_oof, feats, ok, y, prompts, C_reg: float,
                                   fusion_mode: str, l2_a: float,
                                   extra_train_channels: dict | None = None):
    """Leak-free nested 5x4-fold outer OOF gate + global 5-fold deploy fit for GPT4 sublayer.

    Never uses in-sample train.csv `p_full`. Outer fold k evaluates strictly using
    inner 4-fold OOF inside tr_k to fit (a4_k, b_k) and a tr_k-only GPT4 head
    on va_k. Any extra zero-exposure GPT4 classlm_v2 channels enter jointly in the
    same GPT4 sublayer (3-DOF when 1 v2 channel joins sanpier). Deploy fit uses
    the global 5-fold OOF p4 on all rows.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    p_arr = np.asarray(prompts).ravel()
    k_out = int(min(5, np.unique(p_arr).size))
    g4_map = {int(c): j for j, c in enumerate(SANPIER_GPT4_COLS)}
    is_g4 = np.isin(y, SANPIER_GPT4_COLS) & ok & np.isfinite(feats).all(axis=1)
    fit_kw: dict = dict(family_cols=FAM_GPT4, topk=2, l2=5.0)
    try:
        if "mode" in inspect.signature(F["fit_joint_family_experts"]).parameters:
            fit_kw["mode"] = fusion_mode
            fit_kw["l2_a"] = l2_a
    except Exception:
        pass
    extra_tr = extra_train_channels or {}

    def _slice_extra(idx):
        return {k: [arr[idx] for arr in vs] for k, vs in extra_tr.items()}

    # 1) Strict nested 5x4-fold outer OOF (zero leakage from va_k into tr_k head or fusion!)
    oof_nested = np.asarray(cur_oof, dtype=np.float64).copy()
    p4_global = np.full((n, 4), np.nan, dtype=np.float64)
    ok_global = np.zeros(n, dtype=bool)
    gkf = GroupKFold(n_splits=k_out)
    for tr_i, va_i in gkf.split(np.zeros(n), np.zeros(n), p_arr):
        tr_g4 = tr_i[is_g4[tr_i]]
        va_ok = va_i[ok[va_i] & np.isfinite(feats[va_i]).all(axis=1)]
        if tr_g4.size < 12 or va_ok.size == 0:
            continue
        y_tr4 = np.array([g4_map[int(c)] for c in y[tr_g4]], dtype=np.int64)
        if np.unique(y_tr4).size < 4:
            continue
        sc_o = StandardScaler().fit(feats[tr_g4])
        clf_o = LogisticRegression(C=float(C_reg), max_iter=1000).fit(sc_o.transform(feats[tr_g4]), y_tr4)
        p4_va = np.full((len(va_i), 4), np.nan, dtype=np.float64)
        ok_va = np.zeros(len(va_i), dtype=bool)
        va_pos = np.isin(va_i, va_ok)
        if va_pos.any():
            probs_va = clf_o.predict_proba(sc_o.transform(feats[va_i[va_pos]]))
            p4_va[va_pos] = probs_va
            ok_va[va_pos] = True
            p4_global[va_i[va_pos]] = probs_va
            ok_global[va_i[va_pos]] = True
        p4_in, ok_in = _sanpier_crossfit_p4_from_feats(
            feats, ok, y, p_arr, C_reg=C_reg, subset_idx=tr_i, n_splits=max(2, k_out - 1))
        d_tr = _sanpier_gpt4_delta(p4_in[tr_i], ok_in[tr_i])
        ch_tr = {"sanpier_gpt4": [d_tr], **_slice_extra(tr_i)}
        fit_k = F["fit_joint_family_experts"](
            cur_oof[tr_i], ch_tr, y[tr_i], p_arr[tr_i], **fit_kw)
        d_va = _sanpier_gpt4_delta(p4_va, ok_va)
        ch_va = {"sanpier_gpt4": [d_va], **_slice_extra(va_i)}
        oof_nested[va_i] = to_logprobs(
            F["apply_joint_family_experts"](cur_oof[va_i], ch_va, fit_k))

    # 2) Deploy fit using global 5-fold leak-free OOF p4 across all rows
    d_global = _sanpier_gpt4_delta(p4_global, ok_global)
    ch_full = {"sanpier_gpt4": [d_global], **extra_tr}
    full_fit = F["fit_joint_family_experts"](
        cur_oof, ch_full, y, p_arr, **fit_kw)
    return oof_nested, full_fit


def stage6s_sanpier_gpt4(F, train_csv, test_csv, train_ids, test_ids, y, prompts,
                         cur_oof, cur_test):
    """Optional Sanpier GPT4 sub-family offset on the pre-DP base (strict nested OOF).

    Scores only topk=2 GPT4-routed test rows with the exact public
    class-tagged LM in a subprocess worker (VRAM freed on exit). On train.csv,
    NEVER uses in-sample `p_full`: fits strict nested 5x4-fold global-prompt-grouped
    OOF from `feats` (matching the exact head regularization C=0.03) for the CV
    gate and global 5-fold OOF for final test-deploy (a4, b_sp) calibration.
    """
    tag = "stage6s"
    if os.environ.get("NTLLM_SKIP_SANPIER", "0") == "1":
        log(tag, status="skipped-sanpier-disabled"); return cur_oof, cur_test
    if cur_oof is None or cur_test is None:
        log(tag, status="skipped-no-base"); return cur_oof, cur_test
    if not has_time(420):
        log(tag, status="skipped-low-time", remaining_s=round(remaining_s())); return cur_oof, cur_test
    if not all(k in F for k in ("fit_joint_family_experts", "crossfit_joint_family_experts",
                                "apply_joint_family_experts", "family_topk_mask")):
        log(tag, status="skipped-no-joint-fitters"); return cur_oof, cur_test
    try:
        import torch as _torch
        cuda_ok = bool(_torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    if not cuda_ok:
        log(tag, status="skipped-no-cuda"); return cur_oof, cur_test
    try:
        adapter = find_file("ntl_classlm_adapter.safetensors")
        head_p = find_file("ntl_classlm_head.json")
        ref_p = find_file("ntl_classlm_reference.json")
        oof_p = find_file("sanpier_gpt4_train_oof.npz")
        assets_dir = adapter.parent if adapter is not None else \
            (head_p.parent if head_p is not None else None)
        if assets_dir is not None:
            if (assets_dir / "ntl_classlm_head.json").is_file():
                head_p = assets_dir / "ntl_classlm_head.json"
            if (assets_dir / "ntl_classlm_reference.json").is_file():
                ref_p = assets_dir / "ntl_classlm_reference.json"
            if (assets_dir / "ntl_classlm_adapter.safetensors").is_file():
                adapter = assets_dir / "ntl_classlm_adapter.safetensors"
        base = base_for(["qwen-3", "4b-base"], ["qwen3", "4b-base"], ["4b-base"])
        missing = dict(adapter=adapter is not None, head=head_p is not None,
                       reference=ref_p is not None, train_oof=oof_p is not None,
                       base_4b=base is not None)
        if not all(missing.values()):
            log(tag, status="skipped-missing-assets", **missing,
                assets=None if assets_dir is None else assets_dir.name); return cur_oof, cur_test
        try:
            head_cfg = json.loads(Path(head_p).read_text())
            head_ok = (head_cfg.get("format") == "ntl-classlm-head-1"
                       and list(head_cfg.get("classes", [])) == SANPIER_GPT4_CLASSES)
        except Exception as exc:
            log(tag, status="skipped-bad-head-json", err=repr(exc)[:120]); return cur_oof, cur_test
        if not head_ok:
            log(tag, status="skipped-head-schema-mismatch",
                classes=head_cfg.get("classes")); return cur_oof, cur_test
        mask = np.asarray(F["family_topk_mask"](cur_test, FAM_GPT4, topk=2), dtype=bool)
        routed = np.flatnonzero(mask[:, 0]).astype(np.int64) if mask.ndim == 2 else np.empty(0, np.int64)
        if routed.size == 0:
            log(tag, status="skipped-no-gpt4-routed-rows"); return cur_oof, cur_test
        feats_train, ok_feats = _sanpier_train_feats(oof_p, train_ids)
        if feats_train is None or int(ok_feats.sum()) < 50:
            log(tag, status="skipped-no-leakfree-train-feats",
                note="refusing in-sample p_full fallback for anti-overfit purity")
            return cur_oof, cur_test
        c_reg = float(head_cfg.get("C", 0.03))
        SCRATCH.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
        routed_ids = [test_ids[int(i)] for i in routed]
        routed_csv = SCRATCH / "sanpier_gpt4_texts.csv"
        pd.DataFrame({"id": routed_ids,
                      "text": [by_id.get(i, "") for i in routed_ids]}).to_csv(routed_csv, index=False)
        script = SCRATCH / "sanpier_gpt4_worker.py"
        script.write_text(_SANPIER_GPT4_WORKER_SRC)
        out_npz = SCRATCH / "sanpier_gpt4_out.npz"
        info_json = Path(str(out_npz)[:-4] + ".json")
        for stale in (out_npz, info_json):
            stale.unlink(missing_ok=True)
        sp_res = _stage_reserve_s("NTLLM_SANPIER_RESERVE_S", 6600.0, 1200.0)
        sp_cap = remaining_s() - RESERVE_S - sp_res
        if sp_cap < 180.0:
            log(tag, status="skipped-preserve-downstream", remaining_s=round(remaining_s()),
                reserve_s=round(sp_res))
            return cur_oof, cur_test
        deadline_s = int(max(60.0, sp_cap - 120.0))
        cmd = [sys.executable, "-u", str(script), "--base", str(base),
               "--assets", str(assets_dir), "--train-csv", str(train_csv),
               "--texts", str(routed_csv), "--out", str(out_npz),
               "--bs", "8", "--device", "cuda:0", "--deadline-s", str(deadline_s)]
        ok_run = run_cmd(cmd, [out_npz], cap_s=sp_cap)
        info = {}
        if info_json.is_file():
            try:
                info = json.loads(info_json.read_text())
            except Exception:
                info = {}
        ref_info = info.get("ref", {}) if isinstance(info, dict) else {}
        if not ok_run:
            log(tag, status="skipped-worker-failed-or-ref-abort",
                worker_status=info.get("status") if isinstance(info, dict) else None,
                max_abs_dp=ref_info.get("max_abs_dp"), tol_p=ref_info.get("tol_p"),
                routed=int(routed.size)); return cur_oof, cur_test
        log(tag, status="worker-done", worker_status=info.get("status") if isinstance(info, dict) else None,
            max_abs_dp=ref_info.get("max_abs_dp"), tol_p=ref_info.get("tol_p"),
            ok=info.get("ok") if isinstance(info, dict) else None)
        p4_routed, ok_routed = _sanpier_p4(out_npz, routed_ids)
        if p4_routed is None:
            log(tag, status="skipped-bad-worker-out"); return cur_oof, cur_test
        p4_test = np.full((len(test_ids), 4), np.nan, dtype=np.float64)
        ok_test = np.zeros(len(test_ids), dtype=bool)
        p4_test[routed] = p4_routed; ok_test[routed] = ok_routed
        rows_scored = int(ok_test.sum())
        if rows_scored == 0:
            log(tag, status="skipped-no-scored-rows", routed=int(routed.size)); return cur_oof, cur_test
        test_delta = _sanpier_gpt4_delta(p4_test, ok_test)
        # Optionally score & jointly fuse any attached standalone 4-class GPT4 classlm_v2 packages!
        extra_tr_ch: dict = {}
        extra_te_ch: dict = {}
        v2_scored_tags: list[str] = []
        gpt4_v2_pkgs = _discover_gpt4_clm_v2_packages()
        if gpt4_v2_pkgs and F.get("predict_clm_tagdiff_head") is not None and has_time(300):
            texts_all = [by_id.get(i, "") for i in test_ids]
            g4_order = routed[np.argsort(-cur_test[routed][:, SANPIER_GPT4_COLS].max(axis=1))]
            v2_jobs: list[dict] = []
            for gpkg in gpt4_v2_pkgs:
                bdir, qmode = _resolve_clm_base_and_quant(gpkg["backbone"], gpkg["tag"])
                if bdir is None:
                    log(tag, gpt4_v2=gpkg["tag"], status="skipped-no-base"); continue
                tr_d18 = _tagdiff_train_delta18(gpkg["eval_path"], train_ids, SANPIER_GPT4_COLS, gpkg["tag"])
                if tr_d18 is None:
                    continue
                v2_jobs.append({
                    "idx": len(v2_jobs), "pkg": gpkg, "tag": gpkg["tag"],
                    "base_dir": bdir, "clm_quant": qmode,
                    "fam_cols": list(SANPIER_GPT4_COLS), "order": g4_order,
                    "tr_d18": tr_d18,
                })
            n_gpu_s6 = int(_torch.cuda.device_count()) if cuda_ok else 0
            use_par_v2 = (
                n_gpu_s6 >= 2 and len(v2_jobs) >= 2
                and os.environ.get("NTLLM_CLM_PARALLEL_2GPU", "1") == "1"
            )
            par_v2: dict[int, tuple] = {}
            if use_par_v2:
                log(tag, status="gpt4-v2-parallel-2gpu-dispatch",
                    jobs=[j["tag"] for j in v2_jobs], n_gpu=n_gpu_s6)
                par_v2 = _score_clm_jobs_parallel_2gpu(
                    v2_jobs, texts_all, reserve_s=sp_res, log_tag="stage6s-par")
            v2_tr_sum = np.zeros((len(train_ids), C), dtype=np.float64)
            v2_tr_cnt = np.zeros((len(train_ids), C), dtype=np.float64)
            v2_te_sum = np.zeros((len(test_ids), C), dtype=np.float64)
            v2_te_cnt = np.zeros((len(test_ids), C), dtype=np.float64)
            v2_tr_avg = np.full((len(train_ids), C), np.nan, dtype=np.float64)
            v2_te_avg = np.full((len(test_ids), C), np.nan, dtype=np.float64)

            def _accum_v2(sum_a, cnt_a, dst_a, arr18):
                blk = np.asarray(arr18[:, SANPIER_GPT4_COLS], dtype=np.float64)
                ok_r = np.isfinite(blk).all(axis=1)
                if not ok_r.any():
                    return
                idx_r = np.flatnonzero(ok_r)
                sum_a[np.ix_(idx_r, SANPIER_GPT4_COLS)] += blk[idx_r]
                cnt_a[np.ix_(idx_r, SANPIER_GPT4_COLS)] += 1.0
                dst_a[np.ix_(idx_r, SANPIER_GPT4_COLS)] = (
                    sum_a[np.ix_(idx_r, SANPIER_GPT4_COLS)]
                    / cnt_a[np.ix_(idx_r, SANPIER_GPT4_COLS)])

            for j in v2_jobs:
                gpkg = j["pkg"]
                if use_par_v2:
                    if j["idx"] not in par_v2:
                        log(tag, gpt4_v2=j["tag"], status="skipped-par-worker-no-result")
                        continue
                    _ll, _chks, _sc = par_v2[j["idx"]]
                else:
                    rem_b = max(120.0, remaining_s() - RESERVE_S - sp_res)
                    if rem_b < 180.0:
                        log(tag, gpt4_v2=j["tag"], status="skipped-low-time"); break
                    _ll, _chks, _sc = _score_clm_rows(
                        gpkg["adapter_dir"], j["base_dir"], SANPIER_GPT4_COLS, texts_all,
                        g4_order.tolist(), quant=j["clm_quant"], budget_s=rem_b)
                if _ll is None or not _sc:
                    continue
                te_d18, n_ok_v2 = _tagdiff_test_delta18(
                    F, _chks, _sc, gpkg["head_path"], SANPIER_GPT4_COLS, len(test_ids), j["tag"])
                if te_d18 is not None and n_ok_v2 > 0:
                    _accum_v2(v2_tr_sum, v2_tr_cnt, v2_tr_avg, j["tr_d18"])
                    _accum_v2(v2_te_sum, v2_te_cnt, v2_te_avg, te_d18)
                    v2_scored_tags.append(j["tag"])
                    log(tag, gpt4_v2=j["tag"], status="scored",
                        rows_ok=n_ok_v2, quant=j["clm_quant"])
            if v2_scored_tags and np.isfinite(v2_tr_avg).any() and np.isfinite(v2_te_avg).any():
                # Exact per-row mean across all scored GPT4 ClassLM v2 backbones (0 extra DOF).
                extra_tr_ch["gpt4_clm_v2"] = [v2_tr_avg]
                extra_te_ch["gpt4_clm_v2"] = [v2_te_avg]
        fusion_mode = os.environ.get("NTLLM_JOINT_FUSION_MODE", "additive").strip().lower()
        l2_a = float(os.environ.get("NTLLM_JOINT_L2_A", "20.0"))
        oof_after, full = _sanpier_fit_nested_and_deploy(
            F, cur_oof, feats_train, ok_feats, y, prompts, c_reg, fusion_mode, l2_a,
            extra_train_channels=extra_tr_ch)
        b = np.asarray(full.get("b", []) if isinstance(full, dict) else [],
                       dtype=np.float64).ravel()
        a0_v = float(full.get("a0", 0.0)) if isinstance(full, dict) else 0.0
        beta0 = float(b[0]) if b.size else 0.0
        before = float(_balanced_nll(cur_oof, y))
        after = float(_balanced_nll(oof_after, y))
        if not (np.isfinite(after) and np.isfinite(before) and after < before and (np.any(b > 1e-4))):
            log(tag, status="skipped-no-cv-gain", mode=fusion_mode, nested_oof=True,
                gpt4_v2_tags=v2_scored_tags,
                a0=round(a0_v, 4), beta=[round(float(v), 4) for v in b],
                beta0=round(beta0, 4), nll_before=round(before, 6), nll_after=round(after, 6),
                rows_scored=rows_scored, routed=int(routed.size))
            return cur_oof, cur_test
        cand = to_logprobs(F["apply_joint_family_experts"](
            cur_test, {"sanpier_gpt4": [test_delta], **extra_te_ch}, full))
        write_submission(test_ids, cand, "stage6s-sanpier-gpt4")
        log(tag, status="ok", mode=fusion_mode, nested_oof=True, c_reg=c_reg,
            channels=["sanpier_gpt4", *list(extra_te_ch.keys())],
            gpt4_v2_tags=v2_scored_tags,
            a0=round(a0_v, 4), beta=[round(float(v), 4) for v in b], beta0=round(beta0, 4),
            nll_before=round(before, 6), nll_after=round(after, 6),
            rows_scored=rows_scored, routed=int(routed.size))
        return oof_after, cand
    except Exception as exc:
        log(tag, status="failed", err=repr(exc)[:160])
        return cur_oof, cur_test

CLM_FAM_COLS = {"gemini": [5, 6, 7, 8], "claude": [0, 1, 2, 3, 4],
                "gpt": [11, 12, 13, 14, 15]}
CLM_FAMILIES = CLM_FAM_COLS
CLM_LAM = 1e-3  # L2 (mean-NLL scale) on the 1-DOF family scalars

def _clm_variant_and_ver(slug: str, prefix: str, fam: str) -> tuple[str, int]:
    """Split a matched CLM slug into (backbone_variant, version_int).

    Examples:
      ntl-clm-gemini-dec2026           -> ("", 0)
      ntl-clm-gemini-v4-dec2026        -> ("", 4)
      ntl-clm-gemini-g4e4b-dec2026     -> ("g4e4b", 0)
      ntl-clm-gemini-g4e4b-v2-dec2026  -> ("g4e4b", 2)
    """
    mid = slug
    head = f"{prefix}-{fam}"
    if mid.startswith(head):
        mid = mid[len(head):]
    if mid.endswith("-dec2026"):
        mid = mid[:-len("-dec2026")]
    toks = [t for t in mid.strip("-").split("-") if t]
    ver = 0
    keep = []
    for t in toks:
        m = re.fullmatch(r"v([0-9]+)", t)
        if m:
            ver = max(ver, int(m.group(1)))
        else:
            keep.append(t)
    return "-".join(keep), ver


def _clm_pkg_meta(adapter_path: Path) -> tuple[str, list[str], bool]:
    """Return (backbone_name, candidates, is_v2) from clm_v2_config.json or clm_config.json."""
    adapter_dir = adapter_path.parent
    is_v2 = (adapter_path.name == "clm_v2_adapter.safetensors")
    cfg_p = adapter_dir / ("clm_v2_config.json" if is_v2 else "clm_config.json")
    backbone_name = ""
    candidates: list[str] = []
    if cfg_p.is_file():
        try:
            raw = json.loads(cfg_p.read_text())
            cfg = raw.get("config", raw) if isinstance(raw, dict) else {}
            backbone_name = str(cfg.get("backbone_name") or raw.get("backbone_name") or "")
            cand_raw = cfg.get("candidates") or raw.get("candidates") or []
            candidates = [str(c) for c in cand_raw]
        except Exception:
            pass
    return backbone_name, candidates, is_v2


_CLM_SKIP_SUBDIRS = frozenset({
    "latest", "epoch1", "epoch2", "epoch3", "checkpoints", "ckpt", "resume",
})


def _is_clm_ckpt_dir(ad_dir: Path) -> bool:
    """True for intermediate/duplicate checkpoint dirs (epoch1/latest/step_N or redundant final/)."""
    for name in (ad_dir.name.lower(), ad_dir.parent.name.lower()):
        if name in _CLM_SKIP_SUBDIRS or re.fullmatch(r"(?:epoch|step|ckpt)[_-]?[0-9]+", name):
            return True
    if ad_dir.name.lower() == "final" and (ad_dir.parent / "clm_v2_adapter.safetensors").is_file():
        return True
    return False


def _discover_clm_packages() -> list[dict]:
    """Attached ntl-clm-{fam}* & ntl-classlm-v2* packages (supports v1 + v2 merged-LoRA & multi-backbone)."""
    pkgs = []
    seen_dirs: set[str] = set()
    seen_slugs: set[str] = set()
    adapter_names = ("clm_v2_adapter.safetensors", "clm_adapter.safetensors")
    all_adapters = sorted(
        (p for p in index_files()
         if p.name in adapter_names and not _is_clm_ckpt_dir(p.parent)),
        key=str,
    )
    for fam in ("gemini", "claude", "gpt"):
        want_set = set(LABELS[c] for c in CLM_FAM_COLS[fam])
        for prefix in ("ntl-clm", "ntl-clm17b"):
            # Match ntl-clm-{fam}[-<variant>][-vN]-dec2026
            pat = re.compile(rf"{re.escape(prefix)}-{fam}(?:-[a-z0-9]+)*-dec2026")
            by_variant: dict[str, list[tuple[int, int, int, str, Path]]] = {}
            for p in all_adapters:
                m = pat.search(str(p).lower())
                if not m:
                    continue
                _, cands, is_v2 = _clm_pkg_meta(p)
                if cands and set(cands) != want_set:
                    # Exclude 4-class GPT4 packages from 5-class Stage-5b GPT channel
                    continue
                slug = m.group(0)
                variant, ver = _clm_variant_and_ver(slug, prefix, fam)
                is_final_sub = 1 if p.parent.name.lower() == "final" else 0
                by_variant.setdefault(variant, []).append(
                    (-ver, 0 if is_v2 else 1, is_final_sub, str(p), p))
            for variant in sorted(by_variant):
                cands_l = sorted(by_variant[variant],
                                 key=lambda item: (item[0], item[1], item[2], item[3]))
                ad_file = cands_l[0][4]
                adapter_dir = ad_file.parent
                pkg_root = adapter_dir.parent if adapter_dir.name.lower() in ("final", "adapter") else adapter_dir
                if str(adapter_dir) in seen_dirs or str(pkg_root) in seen_dirs:
                    continue
                seen_dirs.add(str(adapter_dir))
                seen_dirs.add(str(pkg_root))
                matched_slug = pat.search(str(adapter_dir).lower()).group(0)
                seen_slugs.add(matched_slug)
                roots = [adapter_dir, adapter_dir.parent] if adapter_dir.parent != adapter_dir else [adapter_dir]
                eval_npz = next((r / "eval_scores.npz" for r in roots
                                 if (r / "eval_scores.npz").is_file()), None)
                if eval_npz is None:
                    cand = [p for p in index_files()
                            if p.name == "eval_scores.npz" and matched_slug in str(p).lower()]
                    eval_npz = cand[0] if cand else None
                traj_dir = next((r / "traj_cnn" for r in roots
                                 if (r / "traj_cnn" / "oof.npz").is_file()), None)
                if traj_dir is None:
                    traj_dir = next((r / "traj_cnn" for r in roots
                                     if (r / "traj_cnn" / "tagdiff_head.json").is_file()), None)
                if traj_dir is None:
                    cand = [p.parent for p in index_files()
                            if p.name in ("oof.npz", "tagdiff_head.json")
                            and p.parent.name == "traj_cnn"
                            and matched_slug in str(p).lower()]
                    traj_dir = cand[0] if cand else None
                backbone_name, _, is_v2 = _clm_pkg_meta(ad_file)
                tag = f"{prefix}-{fam}" + (f"-{variant}" if variant else "")
                pkgs.append({"family": fam, "tag": tag, "variant": variant,
                             "matched_slug": matched_slug, "is_v2": is_v2,
                             "is_bundled": False,
                             "adapter_dir": adapter_dir, "backbone": backbone_name,
                             "eval_npz": eval_npz, "traj_dir": traj_dir})
    # Also discover bundled classlm_v2 datasets (e.g. ntl-classlm-v2-dec2026/<subdir>/clm_v2_adapter.safetensors)
    used_tags = {pk["tag"] for pk in pkgs}
    for p in all_adapters:
        if p.name != "clm_v2_adapter.safetensors":
            continue
        p_low = str(p).lower()
        if any(s in p_low for s in seen_slugs):
            continue
        adapter_dir = p.parent
        pkg_root = adapter_dir.parent if adapter_dir.name.lower() == "final" else adapter_dir
        if str(adapter_dir) in seen_dirs or str(pkg_root) in seen_dirs:
            continue
        backbone_name, cands, _ = _clm_pkg_meta(p)
        if not cands:
            continue
        cset = set(cands)
        matched_fam = next((f for f in ("gemini", "claude", "gpt")
                            if cset == set(LABELS[c] for c in CLM_FAM_COLS[f])), None)
        if matched_fam is None:
            continue
        seen_dirs.add(str(adapter_dir))
        seen_dirs.add(str(pkg_root))
        search_roots = [adapter_dir, pkg_root] if pkg_root != adapter_dir else [adapter_dir]
        eval_npz = next((r / "eval_scores.npz" for r in search_roots
                         if (r / "eval_scores.npz").is_file()), None)
        traj_dir = next((r / "traj_cnn" for r in search_roots
                         if (r / "traj_cnn" / "oof.npz").is_file()
                         or (r / "traj_cnn" / "tagdiff_head.json").is_file()), None)
        rel_tag = f"classlm-v2-{matched_fam}-{pkg_root.name}"
        if rel_tag in used_tags:
            rel_tag = f"classlm-v2-{matched_fam}-{pkg_root.parent.name}-{pkg_root.name}"
        used_tags.add(rel_tag)
        pkgs.append({"family": matched_fam, "tag": rel_tag, "variant": pkg_root.name,
                     "matched_slug": pkg_root.name.lower(), "is_v2": True,
                     "is_bundled": True,
                     "adapter_dir": adapter_dir, "backbone": backbone_name,
                     "eval_npz": eval_npz, "traj_dir": traj_dir})
    return pkgs


def _discover_gpt4_clm_v2_packages() -> list[dict]:
    """Discover standalone 4-class GPT4 classlm_v2 packages for the Stage-6s GPT4 sublayer."""
    want = set(SANPIER_GPT4_CLASSES)
    pkgs: list[dict] = []
    seen_roots: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    used_tags: set[str] = set()
    all_v2 = sorted(
        (p for p in index_files()
         if p.name == "clm_v2_adapter.safetensors" and not _is_clm_ckpt_dir(p.parent)),
        key=str,
    )
    for p in all_v2:
        ad_dir = p.parent
        pkg_root = ad_dir.parent if ad_dir.name.lower() == "final" else ad_dir
        if str(ad_dir) in seen_roots or str(pkg_root) in seen_roots:
            continue
        backbone_name, cands, _ = _clm_pkg_meta(p)
        if set(cands) != want:
            continue
        search_roots = [ad_dir, pkg_root] if pkg_root != ad_dir else [ad_dir]
        cand_dirs: list[Path] = []
        for r in search_roots:
            for d in (r, r / "traj_cnn"):
                if d not in cand_dirs:
                    cand_dirs.append(d)
        head_p = eval_p = None
        for d in cand_dirs:
            hp, ep = d / "tagdiff_head.json", d / "tagdiff_zero_shot_eval.npz"
            if hp.is_file() and ep.is_file():
                head_p, eval_p = hp, ep
                break
        if head_p is None or eval_p is None:
            continue
        pair_key = (str(head_p.resolve()), str(eval_p.resolve()))
        if pair_key in seen_pairs:
            continue
        seen_roots.add(str(ad_dir))
        seen_roots.add(str(pkg_root))
        seen_pairs.add(pair_key)
        g_tag = f"classlm-v2-gpt4-{pkg_root.name}"
        if g_tag in used_tags:
            g_tag = f"classlm-v2-gpt4-{pkg_root.parent.name}-{pkg_root.name}"
        used_tags.add(g_tag)
        pkgs.append({
            "tag": g_tag,
            "adapter_dir": ad_dir,
            "backbone": backbone_name,
            "head_path": head_p,
            "eval_path": eval_p,
        })
    return pkgs


def _resolve_clm_base_and_quant(backbone_name: str, tag: str) -> tuple[Path | None, str]:
    """Resolve local Kaggle base dir + quant ('none' for <=4B FP16, 'nf4' for >=8B)."""
    bn = f"{backbone_name} {tag}".lower()
    if "gemma-4-e4b" in bn or "g4e4b" in bn or ("gemma" in bn and "e4b" in bn):
        base = (find_model_dir(["gemma-4", "e4b"])
                or find_model_dir(["gemma-4-e4b"])
                or base_for(["gemma-4-e4b"], ["gemma-4", "e4b"], ["gemma4", "e4b"]))
        return base, "none"
    if "gemma-4-e2b" in bn or "g4e2b" in bn or ("gemma" in bn and "e2b" in bn):
        base = (find_model_dir(["gemma-4", "e2b"])
                or find_model_dir(["gemma-4-e2b"])
                or base_for(["gemma-4-e2b"], ["gemma-4", "e2b"], ["gemma4", "e2b"]))
        return base, "none"
    if "gemma-4-12b" in bn or "g412b" in bn or ("gemma" in bn and "12b" in bn):
        base = (find_model_dir(["gemma-4", "12b"])
                or find_model_dir(["gemma-4-12b"])
                or base_for(["gemma-4-12b"], ["gemma-4", "12b"], ["gemma4", "12b"], ["gemma", "12b"]))
        return base, "none"
    if "1.7b" in bn or "clm17b" in bn:
        base = (find_model_dir(["qwen-3", "1.7b"])
                or find_model_dir(["qwen3", "1.7b"])
                or base_for(["1.7b-base"], ["1.7b"]))
        return base, "none"
    if re.search(r"(?<![0-9])14b(?![0-9])", bn):
        return base_for(["14b-base"], ["qwen-3", "14b"], ["14b"]), "nf4"
    if re.search(r"(?<![0-9])4b(?![0-9])", bn):
        return base_for(["4b-base"], ["qwen-3", "4b"], ["4b"]), "none"
    base8 = (find_model_dir(["qwen3", "8b", "base"])
             or base_for(["8b-base"], ["qwen-3", "8b"], ["8b"]))
    return base8, "nf4"

def _align_clm_ll(npz_path: Path | None, target_ids: list[str], fam_cols):
    """(ll [N,K] in fam_cols author order, eval_ids) from a CLM scores .npz."""
    if npz_path is None or not Path(npz_path).is_file():
        return None, None
    with _load_npz(npz_path) as z:
        ll = np.asarray(z["ll"], dtype=np.float64)
        ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
        authors = [str(x) for x in z["authors"].tolist()] \
            if "authors" in z.files else None
    fam_labels = [LABELS[c] for c in fam_cols]
    if ll.ndim != 2 or not np.isfinite(ll).all():
        return None, None
    if authors is None or set(authors) != set(fam_labels):
        return None, None
    ll = ll[:, [authors.index(s) for s in fam_labels]]
    if ids is None or ll.shape[0] != len(ids):
        # Positional rows only usable when counts match the train frame.
        if ll.shape[0] != len(target_ids):
            return None, None
        return ll, list(target_ids)
    pos = {v: i for i, v in enumerate(ids)}
    if any(t not in pos for t in target_ids):
        return None, None
    return ll[[pos[t] for t in target_ids]], ids

def _align_clm_scaled(npz_path: Path | None, target_ids: list[str], fam_cols):
    """(sqrt(n_tok)*ll [N,K] in fam_cols order, eval_ids) from a CLM .npz."""
    if npz_path is None or not Path(npz_path).is_file():
        return None, None
    with _load_npz(npz_path) as z:
        if "ll" not in z.files or "n_tok" not in z.files:
            return None, None
        ll = np.asarray(z["ll"], dtype=np.float64)
        n_tok = np.asarray(z["n_tok"], dtype=np.float64).ravel()
        ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
        authors = [str(x) for x in z["authors"].tolist()] \
            if "authors" in z.files else None
    fam_labels = [LABELS[c] for c in fam_cols]
    if ll.ndim != 2 or not np.isfinite(ll).all():
        return None, None
    if authors is None or set(authors) != set(fam_labels):
        return None, None
    ll = ll[:, [authors.index(s) for s in fam_labels]]
    if ids is None or ll.shape[0] != len(ids) or n_tok.size != ll.shape[0]:
        if ll.shape[0] != len(target_ids) or n_tok.size != len(target_ids):
            return None, None
        return np.sqrt(np.maximum(n_tok, 0.0))[:, None] * ll, list(target_ids)
    pos = {v: i for i, v in enumerate(ids)}
    if any(t not in pos for t in target_ids):
        return None, None
    rows = [pos[t] for t in target_ids]
    return np.sqrt(np.maximum(n_tok[rows], 0.0))[:, None] * ll[rows], ids

def _align_traj_oof(traj_dir: Path | None, eval_ids, target_ids: list[str], fam_cols):
    """Traj-CNN OOF family block [N,K] (cols 1..K of oof.npz) on target_ids."""
    if traj_dir is None or eval_ids is None:
        return None
    path = Path(traj_dir) / "oof.npz"
    if not path.is_file():
        return None
    with _load_npz(path) as z:
        if "oof_logprobs" not in z.files or "classes" not in z.files:
            return None
        arr = np.asarray(z["oof_logprobs"], dtype=np.float64)
        classes = [str(c) for c in z["classes"].tolist()]
    fam_labels = [LABELS[c] for c in fam_cols]
    if not classes or classes[0] != "Other" or set(classes[1:]) != set(fam_labels):
        return None
    if arr.ndim != 2 or arr.shape != (len(eval_ids), len(classes)) \
            or not np.isfinite(arr).all():
        return None
    block_eval = arr[:, [1 + classes[1:].index(s) for s in fam_labels]]
    pos = {v: i for i, v in enumerate(eval_ids)}
    if any(t not in pos for t in target_ids):
        return None
    return block_eval[[pos[t] for t in target_ids]]

def _fam_block_apply(base_lp: np.ndarray, rows_idx, delta_rows: np.ndarray,
                     fam_cols, w: float) -> np.ndarray:
    """Family-mass-preserving apply: inside-family offset, exact mass kept."""
    out = np.asarray(base_lp, dtype=np.float64).copy()
    rows_idx = np.asarray(rows_idx, dtype=np.int64)
    if rows_idx.size == 0 or float(w) == 0.0:
        return out
    old = out[np.ix_(rows_idx, list(fam_cols))]
    new_logits = old + float(w) * np.asarray(delta_rows, dtype=np.float64)
    out[np.ix_(rows_idx, list(fam_cols))] = (
        _lse(old, axis=1)[:, None] + new_logits - _lse(new_logits, axis=1)[:, None])
    return out

def _fit_clm_scalar(base_lp, delta_block, fam_cols, routed_mask, y, prompts,
                    lam: float = CLM_LAM):
    """1-DOF w>=0 on centered family scores; prompt-grouped cross-fitted OOF.

    Returns (w_full, oof_lp, improved): oof_lp uses per-fold w fit on the
    fold-train routed rows; improved requires pooled routed-row balanced
    NLL of the cross-fitted lp to beat the base.
    """
    base = np.asarray(base_lp, dtype=np.float64)
    delta = np.asarray(delta_block, dtype=np.float64)
    codes_all = np.asarray(y, dtype=np.int64).ravel()
    routed = np.flatnonzero(np.asarray(routed_mask, dtype=bool))
    if routed.size < 10:
        return 0.0, base, False

    def _weights(codes):
        counts = np.bincount(codes, minlength=C).astype(np.float64)
        present = int((counts > 0).sum())
        return codes.size / np.maximum(present * counts[codes], 1.0)

    def _objective(w: float, idx) -> float:
        codes = codes_all[idx]
        cand = _fam_block_apply(base[idx], np.arange(len(idx)), delta[idx],
                                fam_cols, float(w))
        wts = _weights(codes)
        nll = -(wts * cand[np.arange(len(idx)), codes]).sum() / wts.sum()
        return float(nll + lam * float(w) ** 2)

    def _fit_w(idx) -> float:
        grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0,
                3.0, 4.0, 6.0, 8.0, 12.0]
        vals = [_objective(w, idx) for w in grid]
        best = int(np.argmin(vals))
        lo = grid[best - 1] if best > 0 else 0.0
        hi = grid[best + 1] if best < len(grid) - 1 else grid[best] * 1.5 + 0.1
        # Golden-section refinement on [lo, hi] (w >= 0 by construction).
        gr = (np.sqrt(5.0) - 1.0) / 2.0
        a, b = float(lo), float(max(hi, lo + 1e-9))
        c1, c2 = b - gr * (b - a), a + gr * (b - a)
        f1, f2 = _objective(c1, idx), _objective(c2, idx)
        for _ in range(48):
            if f1 > f2:
                a, c1, f1, c2, f2 = c1, c2, f2, a + gr * (b - a), _objective(a + gr * (b - a), idx)
            else:
                b, c2, f2, c1, f1 = c2, c1, f1, b - gr * (b - a), _objective(b - gr * (b - a), idx)
        w_ref = 0.5 * (a + b)
        return float(w_ref if _objective(w_ref, idx) <= vals[best] else grid[best])

    w_full = _fit_w(routed)
    oof_lp = base.copy()
    folds = None
    try:
        from sklearn.model_selection import GroupKFold
        groups = np.asarray(prompts).ravel()[routed]
        if np.unique(groups).size >= 2:
            k = int(min(5, np.unique(groups).size))
            folds = list(GroupKFold(k).split(
                np.zeros(len(routed)), codes_all[routed], groups))
    except Exception:
        folds = None
    if folds:
        for tr_rel, va_rel in folds:
            w_tr = _fit_w(routed[np.asarray(tr_rel)])
            va = routed[np.asarray(va_rel)]
            # _fam_block_apply on base[va] returns full updated rows for va.
            oof_lp[va] = _fam_block_apply(base[va], np.arange(len(va)),
                                          delta[va], fam_cols, w_tr)
    else:
        oof_lp = _fam_block_apply(base, routed, delta[routed], fam_cols, w_full)
    wts = _weights(codes_all[routed])
    rows = np.arange(len(routed))
    base_nll = float(-(wts * base[routed][rows, codes_all[routed]]).sum() / wts.sum())
    new_nll = float(-(wts * oof_lp[routed][rows, codes_all[routed]]).sum() / wts.sum())
    improved = bool(w_full > 0 and new_nll < base_nll - 1e-9)
    return float(w_full), oof_lp, improved

def _clm_reorder_authors(d: dict, authors, target_authors) -> dict:
    """Repack a CLM inference dict with authors permuted to target order."""
    authors = [str(a) for a in authors]
    target_authors = [str(a) for a in target_authors]
    if authors == target_authors:
        out = dict(d); out["authors"] = np.array(target_authors); return out
    perm = [authors.index(s) for s in target_authors]
    ll = np.asarray(d["ll"], dtype=np.float32)[:, perm]
    n_rows, n_auth = np.asarray(d["ll"]).shape
    offs = np.asarray(d["traj_offsets"]).astype(np.int64)
    starts = offs[:-1].reshape(n_rows, n_auth); ends = offs[1:].reshape(n_rows, n_auth)
    lp = np.asarray(d["traj_lp"]); ent = np.asarray(d["traj_ent"]); top1 = np.asarray(d["traj_top1"])
    lens, plp, pent, ptop = [], [], [], []
    for i in range(n_rows):
        for c_new, c_old in enumerate(perm):
            s, e = int(starts[i, c_old]), int(ends[i, c_old])
            lens.append(e - s); plp.append(lp[s:e]); pent.append(ent[s:e]); ptop.append(top1[s:e])
    new_offs = np.zeros(n_rows * n_auth + 1, dtype=np.int32)
    new_offs[1:] = np.cumsum(np.asarray(lens, dtype=np.int64))
    return {"ll": ll, "n_tok": np.asarray(d["n_tok"]), "traj_offsets": new_offs,
            "traj_lp": np.concatenate(plp) if plp else lp[:0],
            "traj_ent": np.concatenate(pent) if pent else ent[:0],
            "traj_top1": np.concatenate(ptop) if ptop else top1[:0],
            "authors": np.array(target_authors)}

def _score_clm_rows(adapter_dir: Path, base_dir: Path, fam_cols, texts_rows, row_order,
                    quant: str = "nf4", budget_s: float | None = None):
    """Chunked CLM scoring of routed test rows; returns (ll, chunk_dicts, scored_rows).

    Supports both ``classlm_v2`` (merged 7-proj LoRA, ``clm_v2_adapter.safetensors``)
    and legacy ``FamilyCLM`` (routed LoRA, ``clm_adapter.safetensors``).
    ``row_order`` is the priority order of global test row indices; scoring
    stops when the remaining global or per-job ``budget_s`` is low (unscored rows keep delta 0).
    """
    if quant == "nf4":
        prep_bnb()
    from transformers import AutoTokenizer
    import torch
    if not torch.cuda.is_available():
        log("stage5b", status="skipped-no-cuda"); return None, [], []
    device = "cuda:0"
    t_start_score = time.time()
    is_v2 = (Path(adapter_dir) / "clm_v2_adapter.safetensors").is_file()
    is_gemma = ("gemma" in str(base_dir).lower())
    if is_v2:
        from ntllm.train_classlm_v2 import infer_classlm_v2_scores, load_classlm_v2
        model, config = load_classlm_v2(
            adapter_dir, backbone_name=str(base_dir), device=device,
            dtype_name="float16", quant=quant, local_files_only=True,
            merge=(quant == "none"), cpu_ple=is_gemma)
    else:
        from ntllm.train_family_clm import infer_scores, load_family_clm, tokenize_frame
        model, config = load_family_clm(adapter_dir, device=device, dtype_name="float16",
                                        backbone_name=str(base_dir), quant=quant,
                                        local_files_only=True)
    target_authors = [LABELS[c] for c in fam_cols]
    ll_parts, chunk_dicts, scored = [], [], []
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer needs EOS")
        pad_id = int(tokenizer.pad_token_id)
        # Windowed length sorting: process priority windows of 128 rows sorted by
        # passage length inside each window (~45% less padding waste on T4 while
        # preserving priority ordering if time budget stops early).
        win_n = 128
        for ws in range(0, len(row_order), win_n):
            if not has_time(240) or (budget_s is not None and (time.time() - t_start_score) >= float(budget_s)):
                log("stage5b", status="score-budget-stop", scored=len(scored))
                break
            win_rows = sorted(list(row_order[ws:ws + win_n]),
                              key=lambda idx: len(texts_rows[int(idx)]))
            texts = [texts_rows[i] for i in win_rows]
            if is_v2:
                infer_bs = min(max(1, int(getattr(config, "infer_batch_size", 8))),
                               4 if is_gemma else 16)
                res = infer_classlm_v2_scores(
                    model, tokenizer, config, texts, device,
                    infer_batch_size=infer_bs)
            else:
                tokens = tokenize_frame(tokenizer, texts, int(config.max_len),
                                        int(tokenizer.eos_token_id))
                res = infer_scores(model, tokens, list(range(len(tokens))), pad_id, device)
            d = _clm_reorder_authors(res, list(config.candidates), target_authors)
            ll_parts.append(np.asarray(d["ll"], dtype=np.float64))
            chunk_dicts.append(d)
            scored.extend(win_rows)
    finally:
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if not ll_parts:
        return None, [], []
    return np.concatenate(ll_parts, axis=0), chunk_dicts, scored


def _pack_clm_chunks_single(chunk_dicts, scored) -> dict:
    """Concatenate chunk_dicts (identical author order) into one packed CLM dict."""
    if not chunk_dicts:
        raise ValueError("empty chunk_dicts")
    ll = np.concatenate([np.asarray(d["ll"], dtype=np.float32) for d in chunk_dicts], axis=0)
    ntok = np.concatenate([np.asarray(d["n_tok"], dtype=np.int32).ravel() for d in chunk_dicts], axis=0)
    lp_parts, ent_parts, top_parts, off_parts = [], [], [], [np.zeros(1, dtype=np.int64)]
    cur = 0
    for d in chunk_dicts:
        offs = np.asarray(d["traj_offsets"], dtype=np.int64).ravel()
        off_parts.append(offs[1:] + cur)
        cur = int(off_parts[-1][-1])
        lp_parts.append(np.asarray(d["traj_lp"], dtype=np.float16).ravel())
        ent_parts.append(np.asarray(d["traj_ent"], dtype=np.float16).ravel())
        top_parts.append(np.asarray(d["traj_top1"], dtype=np.float16).ravel())
    empty16 = np.empty(0, dtype=np.float16)
    return {
        "ll": ll,
        "n_tok": ntok,
        "traj_offsets": np.concatenate(off_parts).astype(np.int64),
        "traj_lp": np.concatenate(lp_parts) if lp_parts else empty16,
        "traj_ent": np.concatenate(ent_parts) if ent_parts else empty16,
        "traj_top1": np.concatenate(top_parts) if top_parts else empty16,
        "authors": np.asarray(chunk_dicts[0]["authors"]),
        "scored": np.asarray(scored, dtype=np.int64).ravel(),
    }


def _run_clm_worker_from_spec(spec_path: Path, out_npz: Path) -> None:
    """Isolated subprocess entry point for single-GPU CLM scoring (2xT4 parallel Stage-5b/6s)."""
    global START, HARD_BUDGET_S
    spec = json.loads(Path(spec_path).read_text())
    budget_s = float(spec.get("budget_s", 3600.0))
    START = time.monotonic()
    HARD_BUDGET_S = max(600.0, budget_s + RESERVE_S)
    texts_rows = json.loads(Path(spec["texts_file"]).read_text())
    ll_test, chunk_dicts, scored = _score_clm_rows(
        Path(spec["adapter_dir"]), Path(spec["base_dir"]),
        [int(c) for c in spec["fam_cols"]],
        texts_rows, [int(r) for r in spec["row_order"]],
        quant=str(spec.get("quant", "nf4")),
        budget_s=budget_s,
    )
    if ll_test is None or not chunk_dicts or not scored:
        log("stage5b-worker", tag=spec.get("tag", "?"), status="no-scores")
        return
    packed = _pack_clm_chunks_single(chunk_dicts, scored)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp, **packed)
    os.replace(tmp, out_npz)
    log("stage5b-worker", tag=spec.get("tag", "?"), status="ok",
        scored=int(len(scored)), quant=spec.get("quant", "nf4"))


def _score_clm_jobs_parallel_2gpu(run_jobs: list[dict], texts_rows: list[str],
                                  reserve_s: float | None = None,
                                  log_tag: str = "stage5b-par") -> dict[int, tuple]:
    """Score multiple single-T4 CLM jobs across 2 GPUs in isolated subprocesses.

    Returns ``{job_idx: (ll_test, [packed_dict], scored_list)}`` for every job
    that completes cleanly. Uses LPT ordering (slowest/NF4/largest first) so
    both T4s finish together with 100% OS-level VRAM reclamation per job.
    """
    import concurrent.futures
    import queue

    SCRATCH.mkdir(parents=True, exist_ok=True)
    tag_slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(log_tag))
    texts_file = SCRATCH / f"{tag_slug}_parallel_texts.json"
    texts_file.write_text(json.dumps(texts_rows))
    gpu_q: queue.Queue[int] = queue.Queue()
    gpu_q.put(0); gpu_q.put(1)

    py_paths = []
    src_dir = find_ntllm_src()
    if src_dir is not None:
        py_paths.append(str(src_dir))
    for sp in sys.path:
        if sp and sp not in py_paths:
            py_paths.append(sp)
    base_pypath = os.pathsep.join(py_paths)

    def _job_cost(j: dict) -> tuple[int, int]:
        tl = f"{j['tag']} {j.get('base_dir', '')}".lower()
        is_heavy = 1 if ("gemma" in tl or "g4e4b" in tl or j["clm_quant"] == "nf4") else 0
        return (is_heavy, len(j["order"]) * len(j["fam_cols"]))

    ordered = sorted(run_jobs, key=_job_cost, reverse=True)
    results: dict[int, tuple] = {}

    def _run_one(j: dict):
        gid = gpu_q.get()
        try:
            clm_res = (_stage_reserve_s("NTLLM_CLM_RESERVE_S", 7200.0, 1500.0)
                       if reserve_s is None else float(reserve_s))
            cap_s = remaining_s() - RESERVE_S - clm_res
            min_cap = 180.0 if reserve_s is not None else 300.0
            if cap_s < min_cap:
                log(log_tag, tag=j["tag"], gpu=gid, status="budget-skip-preserve-downstream",
                    remaining_s=round(remaining_s()), reserve_s=round(clm_res))
                return j["idx"], None
            jtag = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(j["tag"]))
            spec_p = SCRATCH / f"{tag_slug}_{j['idx']}_{jtag}.json"
            out_p = SCRATCH / f"{tag_slug}_{j['idx']}_{jtag}.npz"
            rem_budget = max(60.0, cap_s - 90.0) if cap_s < 300.0 else max(120.0, cap_s - 120.0)
            spec = {
                "tag": j["tag"],
                "adapter_dir": str(j["pkg"]["adapter_dir"]),
                "base_dir": str(j["base_dir"]),
                "fam_cols": [int(c) for c in j["fam_cols"]],
                "texts_file": str(texts_file),
                "row_order": [int(r) for r in j["order"].tolist()],
                "quant": str(j["clm_quant"]),
                "budget_s": rem_budget,
            }
            spec_p.write_text(json.dumps(spec))
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            env["PYTHONPATH"] = base_pypath
            cmd = [sys.executable, "-u", "-m", "ntllm.kaggle_submit_v1",
                   "--clm-worker-spec", str(spec_p), "--clm-worker-out", str(out_p)]
            log(log_tag, tag=j["tag"], gpu=gid, status="launch",
                rows=len(j["order"]), quant=j["clm_quant"], budget_s=round(rem_budget, 0))
            t0 = time.monotonic()
            proc = subprocess.run(cmd, env=env, timeout=cap_s)
            el = time.monotonic() - t0
            if proc.returncode != 0 or not out_p.is_file():
                log(log_tag, tag=j["tag"], gpu=gid, status="worker-failed",
                    rc=proc.returncode, elapsed_s=round(el, 1))
                return j["idx"], None
            with np.load(out_p, allow_pickle=True) as z:
                packed = {k: z[k] for k in z.files if k != "scored"}
                scored_l = [int(r) for r in np.asarray(z["scored"], dtype=np.int64).ravel().tolist()]
            ll_arr = np.asarray(packed["ll"], dtype=np.float64)
            log(log_tag, tag=j["tag"], gpu=gid, status="done",
                scored=len(scored_l), elapsed_s=round(el, 1))
            return j["idx"], (ll_arr, [packed], scored_l)
        except Exception as exc:
            log(log_tag, tag=j["tag"], gpu=gid, status="exception",
                err=repr(exc)[:160])
            return j["idx"], None
        finally:
            gpu_q.put(gid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_one, j) for j in ordered]
        for fut in concurrent.futures.as_completed(futs):
            idx_k, res_v = fut.result()
            if res_v is not None:
                results[idx_k] = res_v
    return results

def _traj_cnn_test_block(F, traj_dir: Path | None, chunk_dicts, fam_cols):
    """Ensemble-mean Traj-CNN family log-probs [m,K] (cols 1..K) for scored rows."""
    if traj_dir is None or not chunk_dicts:
        return None
    traj_dir = Path(traj_dir)
    ckpts = sorted(traj_dir.glob("fold*.pt"))
    if not ckpts:
        for name in ("final.pt", "model.pt"):
            if (traj_dir / name).is_file():
                ckpts = [traj_dir / name]; break
    if not ckpts:
        return None
    fam_labels = [LABELS[c] for c in fam_cols]
    seqs = []
    for d in chunk_dicts:
        s_c, _names, _chosen = F["multiclass_channels_from_clm"](d)
        seqs.extend(s_c)
    try:
        import torch
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu"
    preds = []
    for ck in ckpts:
        m_cnn, meta = F["load_reader"](ck, device=dev)
        classes = (meta or {}).get("classes") if isinstance(meta, dict) else None
        if classes is not None and [str(c) for c in classes] != ["Other", *fam_labels]:
            log("stage5b", status="traj-classes-mismatch", ckpt=ck.name)
            return None
        preds.append(F["predict_logprobs"](m_cnn, seqs, mode="multiclass"))
    if not preds:
        return None
    mean_lp = np.mean(np.stack(preds, axis=0), axis=0)
    if mean_lp.ndim != 2 or mean_lp.shape[1] != len(fam_labels) + 1 \
            or not np.isfinite(mean_lp).all():
        return None
    return mean_lp[:, 1:]

def _apply_joint_family_fusion(F, base_oof, base_test, train_channels,
                               test_channels, y, prompts, test_ids):
    """ONE joint family-mass fusion from the clean pre-fusion base (3 DOF, +1/+2 with tagdiff).

    ``train_channels``/``test_channels`` map channel name ("atlas",
    "clm", "traj_cnn", optional "tagdiff" or tokenizer-split
    "tagdiff_qwen"/"tagdiff_gemma") to lists of [N,18] sub-expert
    arrays (NaN = missing/unscored).  Cross-fitted with topk=2, l2=5.0; applied and
    checkpointed only on a strict cross-fitted balanced-NLL gain with
    ``np.any(b > 0)``.  Returns (oof_after, test_after) or None.
    """
    if base_oof is None or base_test is None or not train_channels:
        return None
    if not all(k in F for k in ("crossfit_joint_family_experts",
                                "apply_joint_family_experts")):
        log("stage5b-joint", status="skipped-no-joint-fitters"); return None
    try:
        base_oof = np.asarray(base_oof, dtype=np.float64)
        base_test = np.asarray(base_test, dtype=np.float64)
        fusion_mode = os.environ.get("NTLLM_JOINT_FUSION_MODE", "additive").strip().lower()
        l2_a = float(os.environ.get("NTLLM_JOINT_L2_A", "20.0"))
        cf_kw: dict = dict(family_cols=FAM_ATLAS, topk=2, l2=5.0)
        try:
            if "mode" in inspect.signature(F["crossfit_joint_family_experts"]).parameters:
                cf_kw["mode"] = fusion_mode
                cf_kw["l2_a"] = l2_a
        except Exception:
            pass
        fit = F["crossfit_joint_family_experts"](
            base_oof, train_channels, y, prompts, **cf_kw)
        full = fit.get("fit", fit) if isinstance(fit, dict) else {}
        b = np.asarray(fit.get("b", full.get("b", [])) if isinstance(fit, dict) else [],
                       dtype=np.float64).ravel()
        a0_v = float(fit.get("a0", full.get("a0", 0.0))) if isinstance(fit, dict) else 0.0
        oof_after = np.asarray(fit.get("oof_lp", base_oof), dtype=np.float64) \
            if isinstance(fit, dict) else base_oof
        before = _balanced_nll(base_oof, y)
        after = _balanced_nll(oof_after, y)
        if not np.any(b > 0) or not np.isfinite(after) or after >= before - 1e-12:
            log("stage5b-joint", status="skipped-no-cv-gain", mode=fusion_mode,
                a0=round(a0_v, 4), channels=list(train_channels),
                b=[round(float(v), 4) for v in b],
                nll_before=round(float(before), 6), nll_after=round(float(after), 6))
            return None
        cand = to_logprobs(F["apply_joint_family_experts"](
            base_test, test_channels, full))
        write_submission(test_ids, cand, "stage5b-joint-family")
        log("stage5b-joint", status="ok", mode=fusion_mode, a0=round(a0_v, 4),
            channels=list(train_channels),
            b=[round(float(v), 4) for v in b],
            nll_before=round(float(before), 6), nll_after=round(float(after), 6))
        return oof_after, cand
    except Exception as exc:
        log("stage5b-joint", status="failed", err=repr(exc)[:160])
        return None

def _tagdiff_assets_for_pkg(pkg):
    """(head_json, eval_npz) pair in one matching dir for a CLM package.

    Checks the traj_cnn dir / package root locations produced by
    fit_clm_tagdiff_head (traj_dir, its parent, adapter_dir siblings),
    then a global same-dir fallback. Returns (None, None) when absent.
    """
    dirs: list[Path] = []

    def _add(p) -> None:
        if p is not None:
            pp = Path(p)
            if pp not in dirs:
                dirs.append(pp)

    traj_dir, adapter_dir = pkg.get("traj_dir"), pkg.get("adapter_dir")
    is_bundled = bool(pkg.get("is_bundled"))
    if traj_dir is not None:
        _add(traj_dir)
    if adapter_dir is not None:
        ad_p = Path(adapter_dir)
        _add(ad_p / "traj_cnn")
        _add(ad_p)
        if not is_bundled or ad_p.name.lower() in ("final", "adapter"):
            _add(ad_p.parent / "traj_cnn")
            _add(ad_p.parent)
    if traj_dir is not None and not is_bundled:
        _add(Path(traj_dir).parent)
    prefer_sa = os.environ.get("NTLLM_TAGDIFF_PREFER_STRAT_A", "0").strip() == "1"
    pairs = (
        (("tagdiff_head_strat_a.json", "tagdiff_zero_shot_eval_strat_a.npz"),
         ("tagdiff_head.json", "tagdiff_zero_shot_eval.npz"))
        if prefer_sa else
        (("tagdiff_head.json", "tagdiff_zero_shot_eval.npz"),)
    )
    for h_name, e_name in pairs:
        for d in dirs:
            h, e = d / h_name, d / e_name
            if h.is_file() and e.is_file():
                return h, e
    slug = str(pkg.get("matched_slug") or "").lower()
    if slug and not is_bundled:
        for h_name, e_name in pairs:
            heads = [p for p in index_files()
                     if p.name == h_name and slug in str(p).lower()]
            for h in heads:
                e = h.parent / e_name
                if e.is_file():
                    return h, e
    return None, None


def _tagdiff_train_delta18(eval_path, train_ids, fam_cols, tag):
    """Centered [N_train,18] tagdiff delta from tagdiff_zero_shot_eval.npz.

    ``logprobs`` (else ``probs``) columns are permuted from the file's
    ``authors`` order to fam_cols order and rows aligned to train_ids
    via ``ids`` (positional only when row count matches and ids do not
    cover train_ids, e.g. index-string ids). NaN outside fam cols; zero
    inside fam cols where present-but-~ok; NaN where absent.
    """
    if eval_path is None or not Path(eval_path).is_file():
        return None
    fam_labels = [LABELS[c] for c in fam_cols]
    K = len(fam_cols)
    try:
        with _load_npz(eval_path) as z:
            files = list(z.files)
            if "logprobs" in files:
                block = np.asarray(z["logprobs"], dtype=np.float64); is_log = True
            elif "probs" in files:
                block = np.asarray(z["probs"], dtype=np.float64); is_log = False
            else:
                log("stage5b", family=tag, tagdiff="train-no-logprobs-or-probs",
                    keys=files); return None
            ok_src = np.asarray(z["ok"]).astype(bool).ravel() if "ok" in files else None
            authors = [str(x) for x in z["authors"].tolist()] if "authors" in files \
                else list(fam_labels)
            ids = [x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_))
                   else str(x) for x in z["ids"].tolist()] if "ids" in files else None
    except Exception as exc:
        log("stage5b", family=tag, tagdiff="train-load-failed", err=repr(exc)[:140])
        return None
    if block.ndim != 2 or block.shape[1] != K or len(authors) != K \
            or set(authors) != set(fam_labels):
        log("stage5b", family=tag, tagdiff="train-bad-shape-or-authors",
            shape=getattr(block, "shape", None), authors=authors); return None
    if not is_log:
        block = np.log(np.clip(block, 1e-15, None))
    block = block[:, [authors.index(s) for s in fam_labels]]
    n = len(train_ids)
    full_block = np.full((n, K), np.nan, dtype=np.float64)
    present = np.zeros(n, dtype=bool); ok = np.zeros(n, dtype=bool)
    pos = {v: i for i, v in enumerate(ids)} if ids is not None and len(ids) == block.shape[0] else {}
    hit = np.array([t in pos for t in train_ids], dtype=bool)
    if hit.any():
        dest = np.flatnonzero(hit)
        rows = np.array([pos[train_ids[int(i)]] for i in dest], dtype=np.int64)
        full_block[dest] = block[rows]; present[dest] = True
        if ok_src is not None and len(ok_src) == block.shape[0]:
            ok[dest] = ok_src[rows]
        else:
            ok[dest] = True
    elif block.shape[0] == n:
        full_block[:] = block; present[:] = True
        ok[:] = ok_src if ok_src is not None and len(ok_src) == n else True
    else:
        log("stage5b", family=tag, tagdiff="train-ids-mismatch",
            rows=int(block.shape[0]), want=n); return None
    delta = np.full((n, C), np.nan, dtype=np.float64)
    blk = np.full((n, K), np.nan, dtype=np.float64)
    valid = present & ok & np.isfinite(full_block).all(axis=1)
    if valid.any():
        v = full_block[valid]
        blk[valid] = v - v.mean(axis=1, keepdims=True)
    # Invalid/unscored rows stay NaN so _joint_deltas treats them as exact no-ops.
    delta[:, list(fam_cols)] = blk
    log("stage5b", family=tag, tagdiff="train-aligned",
        rows_ok=int(valid.sum()), present=int(present.sum()))
    return delta


def _tagdiff_test_delta18(F, chunk_dicts, scored, head_path, fam_cols, n_test, tag):
    """Centered [N_test,18] tagdiff delta for scored rows, CPU-only.

    ``chunk_dicts`` are the packed CLM dicts from _score_clm_rows (rows in
    ``scored`` global test-row order); each is scored with
    ``predict_clm_tagdiff_head`` (pure NumPy, no extra GPU work). Returns
    (delta, n_ok) or (None, 0) on any mismatch/failure.
    """
    if not chunk_dicts or scored is None or len(scored) == 0:
        return None, 0
    fam_labels = [LABELS[c] for c in fam_cols]
    K = len(fam_cols)
    try:
        head_authors = [str(a) for a in json.loads(Path(head_path).read_text()).get("authors", [])]
    except Exception as exc:
        log("stage5b", family=tag, tagdiff="test-bad-head-json", err=repr(exc)[:120])
        return None, 0
    if len(head_authors) != K or set(head_authors) != set(fam_labels):
        log("stage5b", family=tag, tagdiff="test-head-authors-mismatch",
            head_authors=head_authors, fam=fam_labels); return None, 0
    try:
        lp_parts, ok_parts = [], []
        for d in chunk_dicts:
            dd = _clm_reorder_authors(d, fam_labels, head_authors) \
                if head_authors != fam_labels else d
            lp_td, _p_td, ok_td = F["predict_clm_tagdiff_head"](dd, head_path)
            lp_td = np.asarray(lp_td, dtype=np.float64)
            ok_td = np.asarray(ok_td, dtype=bool).ravel()
            if lp_td.ndim != 2 or lp_td.shape[1] != K or ok_td.size != lp_td.shape[0]:
                log("stage5b", family=tag, tagdiff="test-bad-predict-shape",
                    shape=getattr(lp_td, "shape", None)); return None, 0
            if head_authors != fam_labels:
                lp_td = lp_td[:, [head_authors.index(s) for s in fam_labels]]
            lp_parts.append(lp_td); ok_parts.append(ok_td)
    except Exception as exc:
        log("stage5b", family=tag, tagdiff="test-predict-failed", err=repr(exc)[:160])
        return None, 0
    lp_all = np.concatenate(lp_parts, axis=0) if lp_parts else np.empty((0, K))
    ok_all = np.concatenate(ok_parts, axis=0) if ok_parts else np.empty(0, bool)
    scored = np.asarray(scored, dtype=np.int64).ravel()
    if lp_all.shape != (len(scored), K) or ok_all.size != len(scored):
        log("stage5b", family=tag, tagdiff="test-row-count-mismatch",
            lp_shape=lp_all.shape, scored=int(len(scored))); return None, 0
    delta = np.full((n_test, C), np.nan, dtype=np.float64)
    blk = np.full((len(scored), K), np.nan, dtype=np.float64)
    valid = ok_all & np.isfinite(lp_all).all(axis=1)
    if valid.any():
        v = lp_all[valid]
        blk[valid] = v - v.mean(axis=1, keepdims=True)
    # Invalid/unscored rows stay NaN so _joint_deltas treats them as exact no-ops.
    delta[np.ix_(scored, list(fam_cols))] = blk
    return delta, int(valid.sum())


_TAGDIFF_GEMMA_RE = re.compile(r"gemma|g4[_-]?(?:e[24]b|12b)")


def _tagdiff_tok_bucket(pkg: dict) -> str:
    """Classify a Stage-5b CLM package into its tokenizer-family tagdiff bucket.

    Returns ``"tagdiff_gemma"`` for Gemma-family CLM backbones (``gemma`` or
    ``g4e4b``/``g4e2b``/``g412b`` in backbone/tag/matched_slug/variant), and
    ``"tagdiff_qwen"`` otherwise (covering ``ntl-clm-{gemini,claude,gpt}``,
    ``q4b``, ``q8b``, ``clm17b``, and Qwen backbones).
    """
    hay = " ".join(
        str(pkg.get(k) or "")
        for k in ("backbone", "tag", "matched_slug", "variant")
    ).lower()
    if _TAGDIFF_GEMMA_RE.search(hay):
        return "tagdiff_gemma"
    return "tagdiff_qwen"


def _joint_tagdiff_assets_for_family(fam_pkgs: list[dict]):
    """Find (joint_head_json, joint_eval_npz) pair inside a family's CLM packages."""
    pairs = (
        ("tagdiff_joint_head.json", "tagdiff_joint_zero_shot_eval.npz"),
        ("joint_tagdiff_head.json", "joint_tagdiff_zero_shot_eval.npz"),
    )
    dirs: list[Path] = []
    slugs: list[str] = []
    def _add(p) -> None:
        if p is not None:
            pp = Path(p)
            if pp not in dirs:
                dirs.append(pp)
    for pkg in fam_pkgs:
        slug = str(pkg.get("matched_slug") or "").lower()
        if slug and slug not in slugs:
            slugs.append(slug)
        traj_dir, adapter_dir = pkg.get("traj_dir"), pkg.get("adapter_dir")
        if traj_dir is not None:
            _add(traj_dir); _add(Path(traj_dir).parent)
        if adapter_dir is not None:
            _add(Path(adapter_dir).parent / "traj_cnn")
            _add(Path(adapter_dir) / "traj_cnn")
            _add(Path(adapter_dir).parent); _add(adapter_dir)
    for d in dirs:
        for hname, ename in pairs:
            h, e = d / hname, d / ename
            if h.is_file() and e.is_file():
                return h, e
    for slug in slugs:
        for hname, ename in pairs:
            heads = [p for p in index_files()
                     if p.name == hname and slug in str(p).lower()]
            for h in heads:
                e = h.parent / ename
                if e.is_file():
                    return h, e
    return None, None


def _pack_clm_chunks_aligned(chunk_dicts, scored, target_rows, fam_labels, head_authors):
    """Pack chunked CLM dicts for a subset of ``scored`` rows aligned to ``target_rows``."""
    scored_list = [int(r) for r in np.asarray(scored, dtype=np.int64).ravel().tolist()]
    n_auth = len(fam_labels)
    row_map: dict[int, tuple] = {}
    pos = 0
    for d in chunk_dicts:
        dd = _clm_reorder_authors(d, fam_labels, head_authors) \
            if list(head_authors) != list(fam_labels) else d
        ll = np.asarray(dd["ll"], dtype=np.float32)
        ntok = np.asarray(dd["n_tok"], dtype=np.int32).ravel()
        offs = np.asarray(dd["traj_offsets"], dtype=np.int64)
        lp = np.asarray(dd["traj_lp"], dtype=np.float16)
        ent = np.asarray(dd["traj_ent"], dtype=np.float16)
        top1 = np.asarray(dd["traj_top1"], dtype=np.float16)
        n_c = int(ll.shape[0])
        starts = offs[:-1].reshape(n_c, n_auth)
        ends = offs[1:].reshape(n_c, n_auth)
        for j in range(n_c):
            gid = scored_list[pos + j]
            segs = [(lp[int(starts[j, c]):int(ends[j, c])],
                     ent[int(starts[j, c]):int(ends[j, c])],
                     top1[int(starts[j, c]):int(ends[j, c])])
                    for c in range(n_auth)]
            row_map[gid] = (ll[j], int(ntok[j]), segs)
        pos += n_c
    ll_out, ntok_out, lens, plp, pent, ptop = [], [], [], [], [], []
    for gid in target_rows:
        ll_r, nt_r, segs = row_map[int(gid)]
        ll_out.append(ll_r); ntok_out.append(nt_r)
        for s_lp, s_ent, s_top in segs:
            lens.append(int(len(s_lp)))
            plp.append(s_lp); pent.append(s_ent); ptop.append(s_top)
    new_offs = np.zeros(len(target_rows) * n_auth + 1, dtype=np.int32)
    if lens:
        new_offs[1:] = np.cumsum(np.asarray(lens, dtype=np.int64))
    empty16 = np.empty(0, dtype=np.float16)
    return {
        "ll": np.stack(ll_out, axis=0) if ll_out else np.empty((0, n_auth), np.float32),
        "n_tok": np.asarray(ntok_out, dtype=np.int32),
        "traj_offsets": new_offs,
        "traj_lp": np.concatenate(plp) if plp else empty16,
        "traj_ent": np.concatenate(pent) if pent else empty16,
        "traj_top1": np.concatenate(ptop) if ptop else empty16,
        "authors": np.array(list(head_authors)),
    }


def _match_joint_backbone_entries(fam_entries: list[dict], backbone_names: list[str]):
    """Uniquely match each joint-head backbone name to one scored family CLM entry."""
    used: set[int] = set()
    matched: list[dict] = []
    for bn in backbone_names:
        b_low = str(bn).strip().lower()
        best_idx = None
        best_score = -1
        for idx, entry in enumerate(fam_entries):
            if idx in used:
                continue
            pkg = entry["pkg"]
            slug = str(pkg.get("matched_slug") or "").lower()
            tag = str(pkg.get("tag") or "").lower()
            variant = str(pkg.get("variant") or "").lower()
            bb = str(pkg.get("backbone") or "").lower()
            hay = f"{slug} {tag} {variant} {bb}"
            score = -1
            if b_low in (slug, tag, bb) or (variant and b_low == variant):
                score = 100
            elif b_low and (b_low in slug or b_low in bb or b_low in tag):
                score = 50
            elif ("gemma" in b_low or "g4e4b" in b_low) and ("gemma" in hay or "g4e4b" in hay):
                score = 30
            elif ("qwen" in b_low or "q3" in b_low) and ("qwen" in hay and "gemma" not in hay):
                score = 30
            if score > best_score:
                best_score = score; best_idx = idx
        if best_idx is None or best_score < 0:
            return None
        used.add(best_idx)
        matched.append(fam_entries[best_idx])
    return matched


def stage5b_clm_traj(F, test_csv, train_ids, test_ids, y, prompts, oof_lp, test_lp,
                     atlas_channels=None, base_oof=None, base_test=None):
    """Family CLM + trajectory 1D-CNN stage (after ATLAS, before DP decode).

    Scores every attached ntl-clm-*-dec2026 package on exact topk=2 test
    rows and collects the intra-family expert channels (ATLAS from
    ``atlas_channels``, CLM ``sqrt(n_tok)*ll``, traj-CNN log-probs; NaN =
    missing/unscored).  Packages with a tagdiff head
    (``tagdiff_head.json`` + sibling ``tagdiff_zero_shot_eval.npz``)
    additionally contribute a CPU-scored centered tagdiff delta, merged
    across non-overlapping families into one shared ``tagdiff`` channel
    by default (``NTLLM_S5B_SEP_TOK=0``), or split by tokenizer family
    into ``tagdiff_qwen`` and ``tagdiff_gemma`` when
    ``NTLLM_S5B_SEP_TOK=1`` (+1 DOF when both tokenizer families are
    present, falling back to non-empty buckets otherwise).
    When any channel with train OOF is available, all
    channels are fused JOINTLY in one family-mass-preserving call
    from the clean pre-ATLAS base (``base_oof``/``base_test``; defaults to
    the incoming arrays) and checkpointed; sequential per-package 1-DOF
    checkpoints (the previous behaviour) remain the fallback.
    """
    if oof_lp is None or test_lp is None:
        log("stage5b", status="skipped-no-base"); return oof_lp, test_lp
    try:
        pkgs = _discover_clm_packages()
    except Exception as exc:
        log("stage5b", status="discover-failed", err=repr(exc)[:160])
        pkgs = []
    if not pkgs:
        log("stage5b", status="skipped-no-packages")
        if atlas_channels and atlas_channels.get("train") \
                and base_oof is not None and base_test is not None:
            joint = _apply_joint_family_fusion(
                F, base_oof, base_test,
                {"atlas": list(atlas_channels["train"])},
                {"atlas": list(atlas_channels.get("test") or [])},
                y, prompts, test_ids)
            if joint is not None:
                return joint
        return oof_lp, test_lp
    try:
        frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        text_by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
        texts_rows = [text_by_id.get(i, "") for i in test_ids]
    except Exception as exc:
        log("stage5b", status="skipped-no-texts", err=repr(exc)[:120])
        return oof_lp, test_lp
    cur_oof = np.asarray(oof_lp, dtype=np.float64).copy()
    cur_test = np.asarray(test_lp, dtype=np.float64).copy()
    joint_base_oof = base_oof if base_oof is not None else oof_lp
    joint_base_test = base_test if base_test is not None else test_lp
    collect_joint = bool(atlas_channels and atlas_channels.get("train")) or any(
        p.get("eval_npz") is not None or p.get("traj_dir") is not None
        or _tagdiff_assets_for_pkg(p)[0] is not None for p in pkgs)
    train_clm18 = np.full((len(train_ids), C), np.nan)
    test_clm18 = np.full((len(test_ids), C), np.nan)
    train_traj18 = np.full((len(train_ids), C), np.nan)
    test_traj18 = np.full((len(test_ids), C), np.nan)
    # Tagdiff slots: per-family centered deltas accumulated across backbones
    # within each bucket via exact per-row mean (auto row-level fallback if one
    # backbone times out, and proven stronger than joint_v2 in strict CV).
    # Default NTLLM_S5B_SEP_TOK=0 keeps the legacy shared "tagdiff" channel;
    # NTLLM_S5B_SEP_TOK=1 routes Qwen vs Gemma CLMs into separate channels
    # ("tagdiff_qwen", "tagdiff_gemma", +1 DOF when both are present).
    sep_tok = os.environ.get("NTLLM_S5B_SEP_TOK", "0") == "1"
    td_bucket_order = ("tagdiff_qwen", "tagdiff_gemma") if sep_tok else ("tagdiff",)
    td_buckets: dict[str, dict[str, np.ndarray]] = {
        bk: {
            "tr_sum": np.zeros((len(train_ids), C), dtype=np.float64),
            "tr_cnt": np.zeros((len(train_ids), C), dtype=np.float64),
            "tr": np.full((len(train_ids), C), np.nan, dtype=np.float64),
            "te_sum": np.zeros((len(test_ids), C), dtype=np.float64),
            "te_cnt": np.zeros((len(test_ids), C), dtype=np.float64),
            "te": np.full((len(test_ids), C), np.nan, dtype=np.float64),
        }
        for bk in td_bucket_order
    }
    td_available = callable(F.get("predict_clm_tagdiff_head")) if hasattr(F, "get") else False
    jtd_available = callable(F.get("predict_joint_clm_tagdiff_head")) if hasattr(F, "get") else False
    scored_by_fam: dict[str, list[dict]] = {}

    def _fill_block(dst, rows, cols, block):
        rows_arr = np.arange(dst.shape[0]) if rows is None else np.asarray(rows)
        cur = dst[np.ix_(rows_arr, list(cols))].copy()
        blk = np.asarray(block, dtype=np.float64)
        fill = np.isnan(cur) & np.isfinite(blk)
        cur[fill] = blk[fill]
        dst[np.ix_(rows_arr, list(cols))] = cur

    def _accum_tagdiff(sum_arr, cnt_arr, dst_arr, rows, cols, block):
        rows_arr = np.arange(sum_arr.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
        blk = np.asarray(block, dtype=np.float64)
        ok_row = np.isfinite(blk).all(axis=1)
        if not ok_row.any():
            return
        r_ok = rows_arr[ok_row]
        b_ok = blk[ok_row]
        sum_arr[np.ix_(r_ok, list(cols))] += b_ok
        cnt_arr[np.ix_(r_ok, list(cols))] += 1.0
        dst_arr[np.ix_(r_ok, list(cols))] = (
            sum_arr[np.ix_(r_ok, list(cols))] / cnt_arr[np.ix_(r_ok, list(cols))])

    prep_jobs: list[dict] = []
    for pkg_idx, pkg in enumerate(pkgs):
        fam = pkg["family"]; fam_cols = CLM_FAM_COLS[fam]
        tag = pkg.get("tag", fam)
        base_dir, clm_quant = _resolve_clm_base_and_quant(pkg.get("backbone", ""), tag)
        try:
            ll_oof, eval_ids = _align_clm_ll(pkg["eval_npz"], train_ids, fam_cols)
            td_head = td_eval = None
            if collect_joint and td_available:
                td_head, td_eval = _tagdiff_assets_for_pkg(pkg)
                if td_head is None:
                    log("stage5b", family=tag, tagdiff="not-attached")
            td_delta_train_staged = None
            if collect_joint:
                try:
                    scaled_oof, _eids = _align_clm_scaled(
                        pkg["eval_npz"], train_ids, fam_cols)
                    if scaled_oof is not None:
                        _fill_block(train_clm18, None, fam_cols, scaled_oof)
                    traj_oof_blk = _align_traj_oof(
                        pkg["traj_dir"], eval_ids, train_ids, fam_cols)
                    if traj_oof_blk is not None:
                        _fill_block(train_traj18, None, fam_cols, traj_oof_blk)
                    if td_eval is not None:
                        # Stage train tagdiff on the job; accumulate ONLY after
                        # this backbone also succeeds on test (strict train/test parity).
                        td_delta_train_staged = _tagdiff_train_delta18(
                            td_eval, train_ids, fam_cols, tag)
                except Exception as exc:
                    log("stage5b", family=tag, status="joint-train-collect-failed",
                        err=repr(exc)[:140])
            if ll_oof is None:
                if td_head is not None and td_delta_train_staged is not None:
                    delta_oof = np.nan_to_num(
                        td_delta_train_staged[:, list(fam_cols)], nan=0.0)
                else:
                    log("stage5b", family=tag, status="skipped-no-aligned-ll")
                    continue
            else:
                delta_oof = ll_oof - ll_oof.mean(axis=1, keepdims=True)
            route_oof_src = joint_base_oof if collect_joint else cur_oof
            route_test_src = joint_base_test if collect_joint else cur_test
            mask_oof = np.zeros(len(train_ids), dtype=bool)
            mask_oof[_topk_rows(route_oof_src, fam_cols, k=2)] = True
            routed_test = _topk_rows(route_test_src, fam_cols, k=2)
            clm_res_chk = _stage_reserve_s("NTLLM_CLM_RESERVE_S", 7200.0, 1500.0)
            if len(routed_test) == 0 or base_dir is None or (remaining_s() - RESERVE_S - clm_res_chk) < 300.0:
                log("stage5b", family=tag, status="skipped-test-scoring",
                    routed_test=int(len(routed_test)), base=bool(base_dir),
                    backbone=pkg.get("backbone", ""), remaining_s=round(remaining_s()))
                continue
            order = routed_test[np.argsort(-route_test_src[np.ix_(routed_test, fam_cols)].max(axis=1))]
            prep_jobs.append({
                "idx": pkg_idx, "pkg": pkg, "fam": fam, "fam_cols": fam_cols,
                "tag": tag, "base_dir": base_dir, "clm_quant": clm_quant,
                "eval_ids": eval_ids, "td_head": td_head,
                "td_delta_train": td_delta_train_staged,
                "delta_oof": delta_oof, "mask_oof": mask_oof, "order": order,
            })
        except Exception as exc:
            log("stage5b", family=tag, status="prep-failed", err=repr(exc)[:180])

    n_gpu_clm = 0
    try:
        import torch as _t_clm
        n_gpu_clm = int(_t_clm.cuda.device_count()) if _t_clm.cuda.is_available() else 0
    except Exception:
        n_gpu_clm = 0
    use_par_2gpu = (
        n_gpu_clm >= 2 and len(prep_jobs) >= 2
        and os.environ.get("NTLLM_CLM_PARALLEL_2GPU", "1") == "1"
    )
    par_results: dict[int, tuple] = {}
    if use_par_2gpu:
        log("stage5b", status="parallel-2gpu-dispatch", jobs=[j["tag"] for j in prep_jobs],
            n_gpu=n_gpu_clm)
        par_results = _score_clm_jobs_parallel_2gpu(prep_jobs, texts_rows)

    for j in prep_jobs:
        pkg = j["pkg"]; fam = j["fam"]; fam_cols = j["fam_cols"]
        tag = j["tag"]; base_dir = j["base_dir"]; clm_quant = j["clm_quant"]
        eval_ids = j["eval_ids"]; td_head = j["td_head"]
        delta_oof = j["delta_oof"]; mask_oof = j["mask_oof"]; order = j["order"]
        try:
            w_clm, oof_after, improved = _fit_clm_scalar(
                cur_oof, delta_oof, fam_cols, mask_oof, y, prompts)
            if not improved and not collect_joint:
                log("stage5b", family=tag, status="skipped-clm-no-cv-gain",
                    w=round(float(w_clm), 4), routed=int(mask_oof.sum()))
                continue
            if not improved:
                log("stage5b", family=tag, status="clm-no-cv-gain-collecting-for-joint",
                    w=round(float(w_clm), 4), routed=int(mask_oof.sum()))
            if use_par_2gpu:
                if j["idx"] not in par_results:
                    log("stage5b", family=tag, status="skipped-par-worker-no-result")
                    continue
                ll_test, chunk_dicts, scored = par_results[j["idx"]]
            else:
                clm_res_s = _stage_reserve_s("NTLLM_CLM_RESERVE_S", 7200.0, 1500.0)
                ser_cap = remaining_s() - RESERVE_S - clm_res_s
                if ser_cap < 300.0:
                    log("stage5b", family=tag, status="skipped-low-time-serial",
                        remaining_s=round(remaining_s()), reserve_s=round(clm_res_s))
                    continue
                ll_test, chunk_dicts, scored = _score_clm_rows(
                    pkg["adapter_dir"], base_dir, fam_cols, texts_rows, order.tolist(),
                    quant=clm_quant, budget_s=max(120.0, ser_cap - 120.0))
            if ll_test is None or len(scored) == 0:
                log("stage5b", family=tag, status="skipped-no-test-scores")
                continue
            scored = np.asarray(scored, dtype=np.int64)
            scored_by_fam.setdefault(fam, []).append(
                {"pkg": pkg, "chunk_dicts": chunk_dicts, "scored": scored})
            _td_only = (
                collect_joint
                and os.environ.get("NTLLM_STAGE5B_TAGDIFF_ONLY", "1") == "1"
                and td_head is not None
                and j.get("td_delta_train") is not None
            )
            traj_block = None if _td_only else _align_traj_oof(pkg["traj_dir"], eval_ids, train_ids, fam_cols)
            cnn_test = _traj_cnn_test_block(F, pkg["traj_dir"], chunk_dicts, fam_cols) \
                if traj_block is not None else None
            cnn_ok = cnn_test is not None \
                and np.asarray(cnn_test).shape == (len(scored), len(fam_cols))
            if collect_joint:
                try:
                    ntok_test = np.concatenate([
                        np.asarray(d["n_tok"], dtype=np.float64).ravel()
                        for d in chunk_dicts]) if chunk_dicts else np.empty(0)
                    if ntok_test.size == len(scored):
                        scaled_test = np.sqrt(np.maximum(ntok_test, 0.0))[:, None] * ll_test
                        _fill_block(test_clm18, scored, fam_cols, scaled_test)
                    if cnn_ok:
                        _fill_block(test_traj18, scored, fam_cols, cnn_test)
                    if td_head is not None and j.get("td_delta_train") is not None:
                        td_delta_test, td_ok_n = _tagdiff_test_delta18(
                            F, chunk_dicts, scored, td_head, fam_cols,
                            len(test_ids), tag)
                        if td_delta_test is not None and int(td_ok_n) > 0:
                            td_bucket = _tagdiff_tok_bucket(pkg) if sep_tok else "tagdiff"
                            bk = td_buckets[td_bucket]
                            _accum_tagdiff(bk["tr_sum"], bk["tr_cnt"],
                                           bk["tr"], None, fam_cols,
                                           j["td_delta_train"][:, list(fam_cols)])
                            _accum_tagdiff(bk["te_sum"], bk["te_cnt"],
                                           bk["te"], scored, fam_cols,
                                           td_delta_test[np.ix_(scored, list(fam_cols))])
                            log("stage5b", family=tag, tagdiff="paired-train-test-accum",
                                bucket=td_bucket, ok=int(td_ok_n), scored=int(len(scored)))
                except Exception as exc:
                    log("stage5b", family=tag, status="joint-test-collect-failed",
                        err=repr(exc)[:140])
            # Sequential 1-DOF path (fallback; checkpointed per package).
            delta_test = np.zeros((len(test_ids), len(fam_cols)), dtype=np.float64)
            delta_test[scored] = ll_test - ll_test.mean(axis=1, keepdims=True)
            if improved:
                cand_test = _fam_block_apply(cur_test, scored, delta_test[scored],
                                             fam_cols, w_clm)
                cur_oof = oof_after
            else:
                cand_test = cur_test
            # Second 1-DOF scalar: ensemble-mean traj-CNN family log-probs.
            if traj_block is not None and cnn_ok and improved:
                delta_cnn_oof = traj_block - traj_block.mean(axis=1, keepdims=True)
                w_cnn, oof_after2, improved2 = _fit_clm_scalar(
                    cur_oof, delta_cnn_oof, fam_cols, mask_oof, y, prompts)
                if improved2:
                    delta_cnn_test = cnn_test - cnn_test.mean(axis=1, keepdims=True)
                    cand_test = _fam_block_apply(cand_test, scored, delta_cnn_test,
                                                 fam_cols, w_cnn)
                    cur_oof = oof_after2
                    log("stage5b", family=tag, traj_cnn="applied",
                        w_cnn=round(float(w_cnn), 4))
                else:
                    log("stage5b", family=tag, traj_cnn="skipped-no-cv-gain",
                        w_cnn=round(float(w_cnn), 4))
            cur_test = cand_test
            write_submission(test_ids, cur_test, f"stage5b-clm-{tag}")
            log("stage5b", family=tag, status="ok", w=round(float(w_clm), 4),
                quant=clm_quant, routed_oof=int(mask_oof.sum()), scored_test=int(len(scored)))
        except Exception as exc:
            log("stage5b", family=tag, status="failed", err=repr(exc)[:180])
    # Optional Dual-Backbone Joint Zero-Exposure tagdiff v2 overwrite
    # (opt-in via NTLLM_USE_JOINT_TAGDIFF_V2=1; default "0" uses exact
    # per-row mean of calibrated backbones with automatic row fallback,
    # which beat joint_v2 by P(BA>0)=0.938 / P(NLL<0)=0.960 in strict CV).
    use_joint_td = os.environ.get("NTLLM_USE_JOINT_TAGDIFF_V2", "0") == "1"
    if use_joint_td and sep_tok:
        log("stage5b", status="joint-tagdiff-v2-ignored-under-sep-tok")
        use_joint_td = False
    if collect_joint and jtd_available and use_joint_td:
        for fam, fam_entries in scored_by_fam.items():
            if len(fam_entries) < 2:
                continue
            fam_cols = CLM_FAM_COLS[fam]
            fam_labels = [LABELS[c] for c in fam_cols]
            j_head, j_eval = _joint_tagdiff_assets_for_family(
                [e["pkg"] for e in fam_entries])
            if j_head is None or j_eval is None:
                continue
            try:
                meta_j = json.loads(Path(j_head).read_text())
                if str(meta_j.get("feature_version", "")).strip().lower() != "joint_v2":
                    continue
                head_authors = [str(a) for a in meta_j.get("authors", [])]
                if len(head_authors) != len(fam_labels) or set(head_authors) != set(fam_labels):
                    log("stage5b", family=fam, joint_tagdiff="authors-mismatch")
                    continue
                bb_names = [str(b) for b in (meta_j.get("backbones") or [])]
                if len(bb_names) < 2:
                    continue
                matched = _match_joint_backbone_entries(fam_entries, bb_names)
                if matched is None:
                    log("stage5b", family=fam, joint_tagdiff="missing-required-backbone",
                        want=bb_names, have=[e["pkg"].get("matched_slug") for e in fam_entries])
                    continue
                common_set = set(int(r) for r in matched[0]["scored"].tolist())
                for e in matched[1:]:
                    common_set &= set(int(r) for r in e["scored"].tolist())
                common_rows = [int(r) for r in matched[0]["scored"].tolist() if int(r) in common_set]
                if not common_rows:
                    continue
                j_train = _tagdiff_train_delta18(j_eval, train_ids, fam_cols, f"joint-{fam}")
                if j_train is None:
                    continue
                packed_list = [
                    _pack_clm_chunks_aligned(e["chunk_dicts"], e["scored"], common_rows,
                                             fam_labels, head_authors)
                    for e in matched
                ]
                lp_j, _p_j, ok_j = F["predict_joint_clm_tagdiff_head"](packed_list, j_head)
                lp_j = np.asarray(lp_j, dtype=np.float64)
                ok_j = np.asarray(ok_j, dtype=bool).ravel()
                if lp_j.shape != (len(common_rows), len(fam_labels)) or ok_j.size != len(common_rows):
                    log("stage5b", family=fam, joint_tagdiff="bad-predict-shape")
                    continue
                if head_authors != fam_labels:
                    lp_j = lp_j[:, [head_authors.index(s) for s in fam_labels]]
                valid_j = ok_j & np.isfinite(lp_j).all(axis=1)
                if not valid_j.any():
                    continue
                blk_j = np.full((len(common_rows), len(fam_labels)), np.nan, dtype=np.float64)
                vj = lp_j[valid_j]
                blk_j[valid_j] = vj - vj.mean(axis=1, keepdims=True)
                # Row-preserving overwrite: update ONLY valid common rows so
                # single-backbone scores on rows where one backbone timed out
                # are NEVER wiped to NaN.
                td_buckets["tagdiff"]["tr"][:, list(fam_cols)] = j_train[:, list(fam_cols)]
                ok_rows = np.asarray(common_rows, dtype=np.int64)[valid_j]
                td_buckets["tagdiff"]["te"][np.ix_(ok_rows, list(fam_cols))] = blk_j[valid_j]
                log("stage5b", family=fam, joint_tagdiff="applied",
                    backbones=bb_names, rows_ok=int(valid_j.sum()), common=len(common_rows))
            except Exception as exc:
                log("stage5b", family=fam, joint_tagdiff="failed-keep-single",
                    err=repr(exc)[:160])
    if collect_joint:
        # Strict train/test family parity: drop train columns for any family that
        # failed to produce any finite test scores (independently per tagdiff bucket).
        td_pairs = [(td_buckets[bk]["tr"], td_buckets[bk]["te"]) for bk in td_bucket_order]
        for _fam_cols in CLM_FAM_COLS.values():
            for tr_arr, te_arr in (*td_pairs,
                                   (train_clm18, test_clm18),
                                   (train_traj18, test_traj18)):
                if np.isfinite(tr_arr[:, _fam_cols]).any() and not np.isfinite(te_arr[:, _fam_cols]).any():
                    tr_arr[:, _fam_cols] = np.nan
        train_channels: dict[str, list] = {}
        test_channels: dict[str, list] = {}
        if atlas_channels and atlas_channels.get("train"):
            train_channels["atlas"] = list(atlas_channels["train"])
            _at_test = list(atlas_channels.get("test") or [])
            while len(_at_test) < len(train_channels["atlas"]):
                _at_test.append(np.full((len(test_ids), C), np.nan))
            test_channels["atlas"] = _at_test[:len(train_channels["atlas"])]
        active_td_buckets = [
            bk for bk in td_bucket_order
            if np.isfinite(td_buckets[bk]["tr"]).any() and np.isfinite(td_buckets[bk]["te"]).any()
        ]
        has_td = bool(active_td_buckets)
        td_only = os.environ.get("NTLLM_STAGE5B_TAGDIFF_ONLY", "1") == "1"
        if not (has_td and td_only):
            if np.isfinite(train_clm18).any() and np.isfinite(test_clm18).any():
                train_channels["clm"] = [train_clm18]
                test_channels["clm"] = [test_clm18]
            if np.isfinite(train_traj18).any() and np.isfinite(test_traj18).any():
                train_channels["traj_cnn"] = [train_traj18]
                test_channels["traj_cnn"] = [test_traj18]
        for bk in active_td_buckets:
            # Default (NTLLM_S5B_SEP_TOK=0): one shared "tagdiff" channel (+1 DOF);
            # NTLLM_S5B_SEP_TOK=1: non-empty tokenizer-family buckets
            # ("tagdiff_qwen", "tagdiff_gemma") in deterministic order.
            train_channels[bk] = [td_buckets[bk]["tr"]]
            test_channels[bk] = [td_buckets[bk]["te"]]
        if train_channels:
            joint = _apply_joint_family_fusion(
                F, joint_base_oof, joint_base_test, train_channels, test_channels,
                y, prompts, test_ids)
            if joint is not None:
                return joint
            log("stage5b-joint", status="fallback-to-sequential")
    return cur_oof, cur_test

XFAM_COLS = [0, 3, 9, 10]  # claude-fable-5, claude-opus-5, glm-5.3, glm-5.3-flash
XFAM_BRANCH_A = [0]        # claude-fable-5
XFAM_BRANCH_B = [9, 10]    # glm-5.3, glm-5.3-flash (internal ratio preserved exactly)


def stage6x_xfam(F, test_csv, train_ids, test_ids, y, prompts, cur_oof, cur_test):
    """Optional 1-DOF Codex B* cross-family Fable-5 vs GLM offset (after Stage-6s, before Stage-7).

    Trains/scores a 4-class CLM on [claude-fable-5, claude-opus-5, glm-5.3, glm-5.3-flash]
    with zero-exposure tagdiff_head v2, then updates ONLY the 1-DOF binary log-odds between
    Fable-5 and {GLM-5.3, GLM-5.3-Flash} on frozen narrow-routed rows, preserving total
    3-class mass, internal GLM/Flash odds, Opus-5, and all other 14 classes strictly.
    """
    tag = "stage6x"
    if cur_oof is None or cur_test is None:
        log(tag, status="skipped-no-base"); return cur_oof, cur_test
    if not has_time(300):
        log(tag, status="skipped-low-time", remaining_s=round(remaining_s())); return cur_oof, cur_test
    req = ("crossfit_binary_branch_offset", "apply_binary_branch_offset",
           "binary_branch_route_mask", "predict_clm_tagdiff_head")
    if not all(callable(F.get(k)) for k in req):
        log(tag, status="skipped-missing-fitters"); return cur_oof, cur_test
    pat = re.compile(r"ntl-clm-xfam(?:-[a-z0-9]+)*-dec2026")
    adapters = sorted(
        (p for p in index_files()
         if p.name == "clm_adapter.safetensors" and pat.search(str(p).lower())),
        key=lambda p: (
            -int((re.search(r"-v([0-9]+)-", str(p).lower()) or [None, "0"])[1]),
            str(p),
        ),
    )
    if not adapters:
        log(tag, status="not-attached"); return cur_oof, cur_test
    adapter_dir = adapters[0].parent
    matched_slug = pat.search(str(adapter_dir).lower()).group(0)
    pkg = {"matched_slug": matched_slug, "adapter_dir": adapter_dir,
           "traj_dir": adapter_dir.parent / "traj_cnn"}
    td_head, td_eval = _tagdiff_assets_for_pkg(pkg)
    if td_head is None or td_eval is None:
        log(tag, status="skipped-no-tagdiff-assets", slug=matched_slug); return cur_oof, cur_test
    backbone_name = ""
    cfg_p = adapter_dir / "clm_config.json"
    if cfg_p.is_file():
        try:
            backbone_name = str(json.loads(cfg_p.read_text()).get("config", {}).get("backbone_name", ""))
        except Exception:
            backbone_name = ""
    base_dir, clm_quant = _resolve_clm_base_and_quant(backbone_name, matched_slug)
    if base_dir is None:
        log(tag, status="skipped-no-base-dir", backbone=backbone_name); return cur_oof, cur_test
    try:
        route_mode = os.environ.get("NTLLM_XFAM_ROUTE", "narrow")
        mask_test = np.asarray(F["binary_branch_route_mask"](
            cur_test, XFAM_BRANCH_A, XFAM_BRANCH_B, mode=route_mode, topk=2), dtype=bool)
        routed_test = np.flatnonzero(mask_test).astype(np.int64)
        if routed_test.size == 0:
            log(tag, status="skipped-no-routed-rows", route=route_mode); return cur_oof, cur_test
        train_exp = _tagdiff_train_delta18(td_eval, train_ids, XFAM_COLS, tag)
        if train_exp is None:
            log(tag, status="skipped-bad-train-eval"); return cur_oof, cur_test
        frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        text_by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
        texts_rows = [text_by_id.get(i, "") for i in test_ids]
        order = routed_test[np.argsort(-cur_test[np.ix_(routed_test, XFAM_BRANCH_A + XFAM_BRANCH_B)].max(axis=1))]
        ll_test, chunk_dicts, scored = _score_clm_rows(
            adapter_dir, base_dir, XFAM_COLS, texts_rows, order.tolist(), quant=clm_quant)
        if ll_test is None or len(scored) == 0:
            log(tag, status="skipped-no-test-scores"); return cur_oof, cur_test
        test_exp, n_ok = _tagdiff_test_delta18(
            F, chunk_dicts, scored, td_head, XFAM_COLS, len(test_ids), tag)
        if test_exp is None or n_ok == 0:
            log(tag, status="skipped-bad-test-tagdiff"); return cur_oof, cur_test
        fit = F["crossfit_binary_branch_offset"](
            cur_oof, train_exp, y, prompts, XFAM_BRANCH_A, XFAM_BRANCH_B,
            route_mode=route_mode, topk=2, l2=5.0)
        beta = float(fit.get("beta", 0.0))
        oof_after = np.asarray(fit.get("oof_lp", cur_oof), dtype=np.float64)
        before = float(fit.get("base_nll", _balanced_nll(cur_oof, y)))
        after = float(fit.get("oof_nll", _balanced_nll(oof_after, y)))
        if not (np.isfinite(after) and np.isfinite(before) and after < before - 1e-12 and beta > 1e-4):
            log(tag, status="skipped-no-cv-gain", route=route_mode, beta=round(beta, 4),
                nll_before=round(before, 6), nll_after=round(after, 6),
                routed=int(routed_test.size), ok=int(n_ok))
            return cur_oof, cur_test
        cand = to_logprobs(F["apply_binary_branch_offset"](cur_test, test_exp, fit["fit"]))
        write_submission(test_ids, cand, "stage6x-xfam")
        log(tag, status="ok", route=route_mode, beta=round(beta, 4),
            nll_before=round(before, 6), nll_after=round(after, 6),
            routed=int(routed_test.size), ok=int(n_ok))
        return oof_after, cand
    except Exception as exc:
        log(tag, status="failed", err=repr(exc)[:160])
        return cur_oof, cur_test


def _apply_post_f2_len_temp(oof_lp, test_lp, train_texts, test_texts, y, prompts,
                            test_ids=None):
    """Codex Gem C: 1-DOF post-F2 length-temperature calibration (strict CV gate).

    Fits ``gamma in [-0.25, 0.25]`` via 5-fold prompt-grouped CV minimizing
    balanced NLL of ``log_softmax((1 + gamma * x_len[:, None]) * oof_lp) + 0.05 * gamma**2``
    where ``x_len = clip(log(max(char_len, 1) / 670), -1, 1)``. Applies deploy
    ``gamma_full`` to ``test_lp`` ONLY if 5-fold OOF balanced NLL improves by ``>= 1e-4``.
    """
    tag = "stage6t"
    if os.environ.get("NTLLM_POST_F2_LEN_TEMP", "1") != "1":
        log(tag, status="skipped-disabled"); return oof_lp, test_lp
    if oof_lp is None or test_lp is None:
        log(tag, status="skipped-no-base"); return oof_lp, test_lp
    try:
        from scipy.optimize import minimize_scalar
        from sklearn.model_selection import GroupKFold

        oof_arr = to_logprobs(np.asarray(oof_lp, dtype=np.float64))
        test_arr = to_logprobs(np.asarray(test_lp, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        p_arr = np.asarray(prompts).ravel()
        tr_lens = np.array([len("" if t is None else str(t)) for t in train_texts], dtype=np.float64)
        te_lens = np.array([len("" if t is None else str(t)) for t in test_texts], dtype=np.float64)
        if oof_arr.shape[0] != y_arr.size or tr_lens.size != y_arr.size or te_lens.size != test_arr.shape[0]:
            log(tag, status="skipped-shape-mismatch"); return oof_lp, test_lp
        n_uniq = int(np.unique(p_arr).size)
        if n_uniq < 2:
            log(tag, status="skipped-too-few-prompts", prompts=n_uniq); return oof_lp, test_lp
        x_tr = np.clip(np.log(np.maximum(tr_lens, 1.0) / 670.0), -1.0, 1.0)
        x_te = np.clip(np.log(np.maximum(te_lens, 1.0) / 670.0), -1.0, 1.0)

        def _scale(lp_in: np.ndarray, x_in: np.ndarray, g: float) -> np.ndarray:
            z = (1.0 + float(g) * x_in[:, None]) * lp_in
            z = z - z.max(axis=1, keepdims=True)
            return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        def _fit_gamma(idx: np.ndarray) -> float:
            lp_s, x_s, y_s = oof_arr[idx], x_tr[idx], y_arr[idx]
            res = minimize_scalar(
                lambda g: _balanced_nll(_scale(lp_s, x_s, float(g)), y_s) + 0.05 * (float(g) ** 2),
                bounds=(-0.25, 0.25), method="bounded", options={"xatol": 1e-5})
            return float(np.clip(res.x, -0.25, 0.25)) if np.isfinite(res.fun) else 0.0

        oof_cal = oof_arr.copy()
        gamma_folds: list[float] = []
        for tr_i, va_i in GroupKFold(n_splits=int(min(5, n_uniq))).split(np.zeros(y_arr.size), y_arr, p_arr):
            g_k = _fit_gamma(tr_i)
            gamma_folds.append(round(g_k, 5))
            oof_cal[va_i] = _scale(oof_arr[va_i], x_tr[va_i], g_k)
        gamma_full = _fit_gamma(np.arange(y_arr.size, dtype=np.int64))
        nll_before, nll_after = _balanced_nll(oof_arr, y_arr), _balanced_nll(oof_cal, y_arr)
        if not (np.isfinite(nll_after) and np.isfinite(nll_before) and (nll_before - nll_after) >= 1e-4):
            log(tag, status="skipped-no-cv-gain", gamma_folds=gamma_folds,
                gamma_full=round(gamma_full, 5), nll_before=round(nll_before, 6),
                nll_after=round(nll_after, 6))
            return oof_lp, test_lp
        test_cal = _scale(test_arr, x_te, gamma_full)
        if test_ids is not None:
            write_submission(test_ids, test_cal, "stage6t-lentemp")
        log(tag, status="ok", gamma_folds=gamma_folds, gamma_full=round(gamma_full, 5),
            nll_before=round(nll_before, 6), nll_after=round(nll_after, 6))
        return oof_cal, test_cal
    except Exception as exc:
        log(tag, status="failed", err=repr(exc)[:160])
        return oof_lp, test_lp


def _load_atl8_18col_train(train_ids) -> np.ndarray | None:
    """Load zero-exposure 18-col atl8_stage1 scores [N, 18] aligned to train_ids."""
    path = find_file("train_atl8_18col_oof.npz")
    if path is None:
        return None
    try:
        with _load_npz(path) as z:
            if "scores" not in z.files:
                return None
            scores = np.asarray(z["scores"], dtype=np.float64)
            if scores.ndim != 2 or scores.shape[1] != C:
                return None
            if "ids" in z.files:
                ids = [str(x) for x in z["ids"].tolist()]
                pos = {v: i for i, v in enumerate(ids)}
                if any(t not in pos for t in train_ids):
                    return None
                scores = scores[[pos[t] for t in train_ids]]
            elif scores.shape[0] != len(train_ids):
                return None
            if not np.isfinite(scores).all():
                return None
            return scores
    except Exception as exc:
        log("stage6xf", status="train-oof-load-failed", err=repr(exc)[:140])
        return None


def _seed_atl8_test_cache(n_test: int) -> tuple[np.ndarray, int]:
    """Seed [n_test, 18] NaN matrix with already-scored Stage-6 ATLAS-8B GPT/Claude cells."""
    scores_test = np.full((n_test, C), np.nan, dtype=np.float64)
    cache_specs = (
        (SCRATCH / "atlas_rows_g.npy", SCRATCH / "atlas8_out_g.npy", FAM_ATLAS["GPT"]),
        (SCRATCH / "atlas_rows_c.npy", SCRATCH / "atlas8_out_c.npy", FAM_ATLAS["Claude"]),
    )
    for r_path, out_path, cols in cache_specs:
        if not (r_path.exists() and out_path.exists()):
            continue
        try:
            rows = np.load(r_path).astype(np.int64).ravel()
            arr = np.load(out_path).astype(np.float64)
            if len(rows) == 0:
                continue
            if arr.shape == (len(rows), C):
                block = arr[:, cols]
            elif arr.shape == (len(rows), len(cols)):
                block = arr
            elif arr.shape == (len(cols), len(rows)):
                block = arr.T
            else:
                continue
            valid_r = (rows >= 0) & (rows < n_test)
            for local_i, r_idx in enumerate(rows.tolist()):
                if not valid_r[local_i]:
                    continue
                for j, col_c in enumerate(cols):
                    v = float(block[local_i, j])
                    if np.isfinite(v):
                        scores_test[r_idx, int(col_c)] = v
        except Exception as exc:
            log("stage6xf", status="cache-seed-warn", file=out_path.name, err=repr(exc)[:100])
    for col_c in range(C):
        rp = SCRATCH / f"atlas8_xf_rows_c{col_c}.npy"
        op = SCRATCH / f"atlas8_xf_out_c{col_c}.npy"
        if not (rp.exists() and op.exists()):
            continue
        try:
            rows = np.load(rp).astype(np.int64).ravel()
            arr = np.load(op).astype(np.float64).reshape(-1)
            if rows.size == arr.size and rows.size > 0:
                ok = (rows >= 0) & (rows < n_test) & np.isfinite(arr)
                if ok.any():
                    scores_test[rows[ok], col_c] = arr[ok]
        except Exception:
            pass
    return scores_test, int(np.isfinite(scores_test).sum())


def stage6xf_atlas18_prekimi(F, test_csv, train_ids, test_ids, y, prompts,
                             cur_oof, cur_test):
    """v58: 1-DOF Uncentered Pre-Kimi Cross-Family ATLAS-18 Fusion (Post-6t, Pre-6k).

    Uses zero-exposure 18-col ``atl8_stage1`` (reusing cached Stage-6 GPT/Claude
    passes so ~50% of gross passes are free). Default mode ``top3_purexf``
    (``tau=2.5, l2=5.0``) updates only cross-family odds inside eligible top-3
    while strictly preserving intra-family odds and top-3 mass. Under tight
    remaining GPU budget, cleanly degrades to ``top2`` (``XF_ALL18_T25_UNC_PREKIMI``)
    before fitting so train OOF and test deploy match identically.
    """
    tag = "stage6xf"
    if os.environ.get("NTLLM_STAGE6XF_ATLAS18", "0").strip() != "1":
        log(tag, status="skipped-disabled"); return cur_oof, cur_test
    if cur_oof is None or cur_test is None:
        log(tag, status="skipped-no-base"); return cur_oof, cur_test
    if not (callable(F.get("crossfit_xfam_atlas18")) and callable(F.get("apply_xfam_atlas18"))):
        log(tag, status="skipped-missing-fitters"); return cur_oof, cur_test
    if os.environ.get("NTLLM_SKIP_ATLAS8", "0") == "1":
        log(tag, status="skipped-atlas8-disabled"); return cur_oof, cur_test
    scores_tr = _load_atl8_18col_train(train_ids)
    if scores_tr is None:
        log(tag, status="skipped-no-18col-oof"); return cur_oof, cur_test
    script = find_file("atlas_member2.py")
    w8 = find_file("atl8_stage1.safetensors")
    base8 = base_for(["8b-base"], ["qwen-3", "8b"], ["8b"])
    if script is None or w8 is None or base8 is None:
        log(tag, status="skipped-missing-assets", script=bool(script), w8=bool(w8), base8=bool(base8))
        return cur_oof, cur_test
    try:
        req_mode = os.environ.get("NTLLM_STAGE6XF_MODE", "top3_purexf").strip().lower()
        if req_mode not in ("top3_purexf", "top2"):
            req_mode = "top3_purexf"
        tau = float(os.environ.get("NTLLM_STAGE6XF_TAU", "2.5"))
        l2 = float(os.environ.get("NTLLM_STAGE6XF_L2", "5.0"))
        n_test = len(test_ids)
        cur_test_lp = to_logprobs(np.asarray(cur_test, dtype=np.float64))
        cur_oof_lp = to_logprobs(np.asarray(cur_oof, dtype=np.float64))

        fam_of_col = np.arange(C, dtype=np.int64)
        for fi, cols in enumerate(FAM_ALL.values()):
            for c in cols:
                fam_of_col[int(c)] = fi

        scores_test, n_seed = _seed_atl8_test_cache(n_test)

        def _needed_by_col(mode_name: str):
            order = np.argsort(-cur_test_lp, axis=1)
            rows_all = np.arange(n_test, dtype=np.int64)
            margin = cur_test_lp[rows_all, order[:, 0]] - cur_test_lp[rows_all, order[:, 1]]
            if mode_name == "top2":
                c1, c2 = order[:, 0], order[:, 1]
                elig = (fam_of_col[c1] != fam_of_col[c2]) & (margin < tau)
                req_cols = order[:, :2]
            else:
                f0, f1, f2 = fam_of_col[order[:, 0]], fam_of_col[order[:, 1]], fam_of_col[order[:, 2]]
                elig = (~((f0 == f1) & (f1 == f2))) & (margin < tau)
                req_cols = order[:, :3]
            by_col: dict[int, list[tuple[float, int]]] = {c: [] for c in range(C)}
            n_gross = n_cached = 0
            for r in np.flatnonzero(elig).tolist():
                mr = float(margin[r])
                for col_c in req_cols[r].tolist():
                    n_gross += 1
                    if np.isfinite(scores_test[r, col_c]):
                        n_cached += 1
                    else:
                        by_col[int(col_c)].append((mr, int(r)))
            col_rows = {c: np.array([r for _, r in sorted(lst)], dtype=np.int64)
                        for c, lst in by_col.items() if lst}
            n_net = sum(int(v.size) for v in col_rows.values())
            return elig, col_rows, n_gross, n_cached, n_net

        mode = req_mode
        elig_test, col_rows, n_gross, n_cached, n_net = _needed_by_col(mode)
        if not elig_test.any():
            log(tag, status="skipped-no-eligible-rows", mode=mode, tau=tau)
            return cur_oof, cur_test

        xf_res = _stage_reserve_s("NTLLM_XF_ATLAS18_RESERVE_S", 3600.0, 1200.0)
        cap_s = remaining_s() - RESERVE_S - xf_res
        est_s = n_net * 0.16 + 45.0
        if mode == "top3_purexf" and n_net > 0 and cap_s < est_s and cap_s >= 180.0:
            elig2, col_rows2, n_gross2, n_cached2, n_net2 = _needed_by_col("top2")
            log(tag, status="downgraded-to-top2-budget", cap_s=round(cap_s),
                est_top3_s=round(est_s), net_top3=n_net, net_top2=n_net2)
            mode = "top2"
            elig_test, col_rows, n_gross, n_cached, n_net = (
                elig2, col_rows2, n_gross2, n_cached2, n_net2)

        if n_net > 0:
            if cap_s < 180.0:
                log(tag, status="budget-skip-preserve-kimi", mode=mode,
                    remaining_s=round(remaining_s()), reserve_s=round(xf_res),
                    net_passes=n_net)
                return cur_oof, cur_test
            SCRATCH.mkdir(parents=True, exist_ok=True)
            bud = int(max(60.0, cap_s - 60.0))
            cmd = [sys.executable, "-u", str(script), str(test_csv), str(base8), str(w8),
                   "--budget", str(bud), "--bs", "16", "--lchunk", "32"]
            job_cols = sorted(col_rows.keys(), key=lambda c: (-int(col_rows[c].size), c))
            job_outs = []
            for c in job_cols:
                rp = SCRATCH / f"atlas8_xf_rows_c{c}.npy"
                op = SCRATCH / f"atlas8_xf_out_c{c}.npy"
                np.save(rp, col_rows[c])
                if op.exists():
                    op.unlink()
                cmd += ["--job", f"{rp}:{c}:{op}"]
                job_outs.append((c, col_rows[c], op))
            run_cmd(cmd, [op for _, _, op in job_outs], cap_s=cap_s)
            for c, rows_c, op in job_outs:
                if not op.exists():
                    continue
                try:
                    arr = np.load(op).astype(np.float64).reshape(-1)
                    if arr.size == rows_c.size:
                        ok = np.isfinite(arr)
                        if ok.any():
                            scores_test[rows_c[ok], c] = arr[ok]
                except Exception as exc:
                    log(tag, status="collect-warn", col=c, err=repr(exc)[:100])

        fit = F["crossfit_xfam_atlas18"](
            cur_oof_lp, scores_tr, y, prompts, FAM_ALL,
            mode=mode, tau=tau, l2=l2, n_splits=5, class_balanced=True)
        beta = float(fit.get("beta", 0.0))
        eff_b = float(fit.get("eff_b", 0.0))
        oof_after = to_logprobs(np.asarray(fit["oof_lp"], dtype=np.float64))
        before = float(fit.get("base_nll", _balanced_nll(cur_oof_lp, y)))
        after = float(fit.get("oof_nll", _balanced_nll(oof_after, y)))
        if not (np.isfinite(after) and np.isfinite(before) and after < before - 1e-12 and beta > 1e-4):
            log(tag, status="skipped-no-cv-gain", mode=mode, tau=tau,
                beta=round(beta, 5), eff_b=round(eff_b, 4),
                nll_before=round(before, 6), nll_after=round(after, 6))
            return cur_oof, cur_test

        new_test = to_logprobs(F["apply_xfam_atlas18"](
            cur_test_lp, scores_test, fit["fit"], FAM_ALL))
        n_changed = int((np.max(np.abs(new_test - cur_test_lp), axis=1) > 1e-12).sum())
        if n_changed == 0:
            log(tag, status="skipped-no-test-updates", mode=mode, tau=tau,
                elig_test=int(elig_test.sum()), net=n_net, cached=n_cached)
            return cur_oof, cur_test
        write_submission(test_ids, new_test, "stage6xf-atlas18-prekimi")
        log(tag, status="ok", mode=mode, tau=tau, l2=l2,
            beta=round(beta, 5), eff_b=round(eff_b, 4),
            fold_eff_b=[round(x, 3) for x in fit.get("fold_eff_b", [])],
            nll_before=round(before, 6), nll_after=round(after, 6),
            dnll=round(after - before, 6),
            elig_test=int(elig_test.sum()), applied_test=n_changed,
            gross=n_gross, cached=n_cached, net=n_net, seed_cells=n_seed)
        return oof_after, new_test
    except Exception as exc:
        log(tag, status="failed", err=repr(exc)[:180])
        return cur_oof, cur_test


def _kimi_binary_offset(lp: np.ndarray, kcol: int = KIMI_COL) -> np.ndarray:
    """Binary Kimi-vs-rest log-odds offset ``B_{i,k} - LSE_{c!=k} B_{ic}``."""
    lp = np.asarray(lp, dtype=np.float64)
    other = [c for c in range(lp.shape[1]) if c != int(kcol)]
    return lp[:, int(kcol)] - _lse(lp[:, other], axis=1)


def _fit_kimi_binary_offset_ridge(X: np.ndarray, y_bin: np.ndarray,
                                  offset: np.ndarray,
                                  pen_diag: np.ndarray) -> np.ndarray:
    """Minimize ``sum_i [softplus(o_i + X_i b) - y_i(o_i + X_i b)] + sum_j pen_j b_j^2``."""
    from scipy.optimize import minimize
    from scipy.special import expit

    X = np.asarray(X, dtype=np.float64)
    y_bin = np.asarray(y_bin, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    pen = np.asarray(pen_diag, dtype=np.float64)

    def fun_grad(beta: np.ndarray):
        eta = offset + X @ beta
        val = float(np.sum(np.logaddexp(0.0, eta) - y_bin * eta)
                    + np.dot(pen, beta * beta))
        grad = X.T @ (expit(eta) - y_bin) + 2.0 * pen * beta
        return val, grad

    res = minimize(fun_grad, np.zeros(X.shape[1], dtype=np.float64),
                   jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
    return np.asarray(res.x, dtype=np.float64)


def _fit_kimi_k1_oof_and_deploy(base_oof: np.ndarray, X4_train: np.ndarray,
                                k_rows: np.ndarray, y, prompts,
                                X4_test: np.ndarray | None,
                                lam_theta: float = 0.50,
                                lam_b: float = 80.0):
    """Strict 5-fold prompt-grouped OOF + full-train deploy fit for K1 (col 16 only)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    base_oof = to_logprobs(np.asarray(base_oof, dtype=np.float64))
    N = base_oof.shape[0]
    k_rows = np.asarray(k_rows, dtype=np.int64).ravel()
    X4_train = np.asarray(X4_train, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    p_arr = np.asarray(prompts).ravel()
    off_all = _kimi_binary_offset(base_oof, KIMI_COL)
    y_bin_all = (y_arr == KIMI_COL).astype(np.float64)
    pen = np.array([float(lam_b)] + [float(lam_theta)] * X4_train.shape[1], dtype=np.float64)

    is_krow = np.zeros(N, dtype=bool)
    is_krow[k_rows] = True
    row_to_kpos = np.full(N, -1, dtype=np.int64)
    row_to_kpos[k_rows] = np.arange(k_rows.size, dtype=np.int64)

    oof_k1 = base_oof.copy()
    n_splits = int(min(5, np.unique(p_arr).size))
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for ti, vi in gkf.split(np.zeros(N), y_arr, p_arr):
            tr_sel = ti[is_krow[ti]]
            va_sel = vi[is_krow[vi]]
            if tr_sel.size < 5 or va_sel.size == 0:
                continue
            sc = StandardScaler().fit(X4_train[row_to_kpos[tr_sel]])
            Atr = np.column_stack([np.ones(tr_sel.size), sc.transform(X4_train[row_to_kpos[tr_sel]])])
            Ava = np.column_stack([np.ones(va_sel.size), sc.transform(X4_train[row_to_kpos[va_sel]])])
            beta_f = _fit_kimi_binary_offset_ridge(Atr, y_bin_all[tr_sel], off_all[tr_sel], pen)
            oof_k1[va_sel, KIMI_COL] += Ava @ beta_f
            oof_k1[va_sel] = to_logprobs(oof_k1[va_sel])

    sc_full = StandardScaler().fit(X4_train)
    A_full = np.column_stack([np.ones(k_rows.size), sc_full.transform(X4_train)])
    beta_full = _fit_kimi_binary_offset_ridge(A_full, y_bin_all[k_rows], off_all[k_rows], pen)
    if X4_test is not None and len(X4_test) > 0:
        A_te = np.column_stack([np.ones(len(X4_test)),
                                sc_full.transform(np.asarray(X4_test, dtype=np.float64))])
        test_shift = A_te @ beta_full
    else:
        test_shift = np.empty(0, dtype=np.float64)
    return oof_k1, test_shift, beta_full


def _fit_svd_lr_probe(P_tr: np.ndarray, y_tr: np.ndarray, P_eval: np.ndarray,
                      n_classes: int = C, C_val: float = 0.01,
                      zero_icpt: bool = True, tol: float = 1e-6) -> np.ndarray:
    """Exact full-rank L2 LogisticRegression on ``StandardScaler(pool_69)``.

    When ``N_tr < D`` (e.g. ``1305 x 7168``), factors the symmetric Gram matrix
    ``G = Z_tr @ Z_tr.T + eps I = L L^T`` via ``dsyrk + cholesky`` (falling back
    to compact SVD on ``LinAlgError``), avoiding ``O(N^2 D)`` LAPACK ``dgesdd``
    while preserving exact L2 invariance. When ``N_tr >= D``, fits directly on
    ``Z_tr``. Returns row-centered logits of shape ``(len(P_eval), n_classes)``.
    """
    from scipy.linalg import LinAlgError, blas, cholesky, solve_triangular
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    P_tr = np.asarray(P_tr, dtype=np.float64)
    P_eval = np.asarray(P_eval, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.int64).ravel()
    if P_tr.shape[0] < 3 or P_eval.shape[0] == 0 or np.unique(y_tr).size < 2:
        return np.zeros((P_eval.shape[0], int(n_classes)), dtype=np.float64)
    sc = StandardScaler().fit(P_tr)
    Z_tr = np.ascontiguousarray(sc.transform(P_tr), dtype=np.float64)
    Z_ev = np.ascontiguousarray(sc.transform(P_eval), dtype=np.float64)
    n_tr, dim = Z_tr.shape
    if n_tr < dim:
        try:
            G = blas.dsyrk(1.0, Z_tr, lower=1)
            diag_mean = float(np.mean(np.diag(G)))
            jitter = 1e-10 * max(diag_mean, 1.0)
            G[np.diag_indices_from(G)] += jitter
            X_tr = cholesky(G, lower=True, check_finite=False, overwrite_a=True)
            K_ev = Z_ev @ Z_tr.T
            X_ev = solve_triangular(X_tr, K_ev.T, lower=True, check_finite=False).T
        except LinAlgError:
            U, S, Vt = np.linalg.svd(Z_tr, full_matrices=False)
            X_tr = U * S[None, :]
            X_ev = Z_ev @ Vt.T
    else:
        X_tr = Z_tr
        X_ev = Z_ev
    clf = LogisticRegression(C=float(C_val), solver="lbfgs", max_iter=500, tol=float(tol)).fit(X_tr, y_tr)
    coef_full = np.zeros((int(n_classes), X_tr.shape[1]), dtype=np.float64)
    icpt_full = np.zeros(int(n_classes), dtype=np.float64)
    classes = [int(c) for c in clf.classes_]
    if len(classes) == 2 and clf.coef_.shape[0] == 1:
        coef_full[classes[1]] = 0.5 * clf.coef_[0]
        coef_full[classes[0]] = -0.5 * clf.coef_[0]
        icpt_full[classes[1]] = 0.5 * float(clf.intercept_[0])
        icpt_full[classes[0]] = -0.5 * float(clf.intercept_[0])
    else:
        for idx_c, cls_id in enumerate(classes):
            coef_full[cls_id] = clf.coef_[idx_c]
            icpt_full[cls_id] = float(clf.intercept_[idx_c])
    pl = X_ev @ coef_full.T
    if not zero_icpt:
        pl = pl + icpt_full
    return pl - pl.mean(axis=1, keepdims=True)


def _load_kimi_token_counter(kimi_stage_path: Path | None):
    """Return ``(count_fn, source_tag)`` for Kimi-K3 INT3 single-pass budgeting.

    Prefers Kimi's actual tokenizer under ``kimi-k3-int3-t4``
    (``tokenizer.json`` via ``tokenizers``, else ``tiktoken.model`` via
    ``kimi_reader.Tok``), falling back to GLM INT4's ``tokenizer.json`` and
    finally ``max(1, len(text) // 4)``.
    """
    files = index_files()
    kimi_tok_json = next(
        (p for p in files if p.name == "tokenizer.json" and "kimi-k3-int3-t4" in str(p).lower()),
        None,
    )
    if kimi_tok_json is not None:
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(kimi_tok_json))
            return (lambda s, _tk=tk: len(_tk.encode(s, add_special_tokens=False).ids)), "kimi-tokenizer.json"
        except Exception as exc:
            log("stage6k", status="kimi-tokenizer-json-load-failed", err=repr(exc)[:120])
    kimi_tiktoken = next(
        (p for p in files if p.name == "tiktoken.model" and "kimi-k3-int3-t4" in str(p).lower()),
        None,
    )
    if kimi_tiktoken is not None and kimi_stage_path is not None:
        kr_path = kimi_stage_path.parent / "kimi_reader.py"
        if kr_path.is_file():
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("_kimi_reader_tok", kr_path)
                kr_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(kr_mod)
                ktok = kr_mod.Tok(str(kimi_tiktoken))
                return (lambda s, _kt=ktok: len(_kt.encode(s))), "kimi-tiktoken.model"
            except Exception as exc:
                log("stage6k", status="kimi-tiktoken-load-failed", err=repr(exc)[:120])
    int4_roots = sorted({p.parent for p in files
                         if p.name in ("layer_000.safetensors", "layer_00.safetensors", "top.safetensors")
                         and "int4" in str(p).lower()
                         and (p.parent / "tokenizer.json").exists()}, key=str)
    tok_json = next((r / "tokenizer.json" for r in int4_roots if "int4-g64-p1" in str(r).lower()),
                    (int4_roots[0] / "tokenizer.json") if int4_roots else None)
    if tok_json is not None:
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(tok_json))
            return (lambda s, _tk=tk: len(_tk.encode(s, add_special_tokens=False).ids)), "glm-int4-fallback"
        except Exception:
            pass
    return (lambda s: max(1, len(s) // 4)), "char-div-4"


def _load_kimi_live_train_data(train_kimi_path: Path, pb_train_path: Path,
                               train_ids: list[str]) -> dict | None:
    """Align ``train_kimi_int3_oof.npz`` + ``pb_train_int4_d9.parquet`` strictly by ``train_ids``."""
    try:
        with _load_npz(train_kimi_path) as zk:
            files = set(zk.files)
            if not ({"ids", "kimi_mean", "kimi_tail16"} <= files):
                return None
            k_ids = [x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else str(x)
                     for x in np.asarray(zk["ids"]).tolist()]
            k_mean = np.asarray(zk["kimi_mean"], dtype=np.float64).ravel()
            k_tail = np.asarray(zk["kimi_tail16"], dtype=np.float64).ravel()
            pool_raw = np.asarray(zk["pool_69"], dtype=np.float64) if "pool_69" in files else None
        if not (len(k_ids) == k_mean.size == k_tail.size and len(k_ids) > 0):
            return None
        try:
            pb_df = pd.read_parquet(pb_train_path, columns=["id", "glm53:lp_mean", "glm53:lp_tail32"])
        except Exception:
            pb_df = pd.read_parquet(pb_train_path)
        if not ({"id", "glm53:lp_mean", "glm53:lp_tail32"} <= set(pb_df.columns)):
            return None
        pb_ids = pb_df["id"].astype(str).tolist()
        pb_m = pd.to_numeric(pb_df["glm53:lp_mean"], errors="coerce").to_numpy(dtype=np.float64)
        pb_t32 = pd.to_numeric(pb_df["glm53:lp_tail32"], errors="coerce").to_numpy(dtype=np.float64)
        pb_map = {pid: (float(m), float(t32))
                  for pid, m, t32 in zip(pb_ids, pb_m, pb_t32)
                  if np.isfinite(m) and np.isfinite(t32)}
        id_to_row = {str(tid): i for i, tid in enumerate(train_ids)}
        recs: list[tuple[int, int, float, float, float, float]] = []
        seen_r: set[int] = set()
        for src_i, tid in enumerate(k_ids):
            r = id_to_row.get(tid)
            g = pb_map.get(tid)
            if r is None or g is None or r in seen_r:
                continue
            km_v, kt_v = float(k_mean[src_i]), float(k_tail[src_i])
            if not (np.isfinite(km_v) and np.isfinite(kt_v)):
                continue
            seen_r.add(r)
            recs.append((r, src_i, km_v, kt_v, g[0], g[1]))
        if len(recs) < 20:
            return None
        recs.sort(key=lambda t: t[0])
        k_rows = np.array([t[0] for t in recs], dtype=np.int64)
        src_idx = np.array([t[1] for t in recs], dtype=np.int64)
        X4 = np.array([[t[2], t[3], t[4], t[5]] for t in recs], dtype=np.float64)
        pool_tr, pool_rows = None, None
        if pool_raw is not None and pool_raw.ndim == 2 and pool_raw.shape[0] == len(k_ids) and pool_raw.shape[1] > 0:
            p_al = pool_raw[src_idx]
            p_ok = np.isfinite(p_al).all(axis=1)
            if int(p_ok.sum()) >= 20:
                pool_tr = p_al[p_ok]
                pool_rows = k_rows[p_ok]
        return {"k_rows": k_rows, "X4": X4, "pool_69": pool_tr, "pool_rows": pool_rows}
    except Exception as exc:
        log("stage6k", status="live-train-load-failed", err=repr(exc)[:140])
        return None


def _select_kimi_stage6k_rows(
    cur_test: np.ndarray,
    cand_k: Sequence[int],
    cost_k: dict[int, int],
    kimi_tok_cap: int,
    *,
    kimi_pure_prio: bool = True,
    sg_stats_keys: set[int] | None = None,
    voi_routing: str = "raw",
) -> tuple[list[int], int]:
    """Select Stage-6k Kimi INT3 rows under token cap ``kimi_tok_cap``.

    Under ``voi_routing="raw"`` (v56 default), ranks by descending Kimi log-prob.
    Under ``voi_routing="hybrid_sqrt"`` (v57 ``P2_HYBRID_SQRT``), ranks by
    ``sqrt(max(p_k * min(p_k, p_rival), 0)) / sqrt(max(1, cost_i))`` with exact
    tie-break ``(-prio_k[i], i)``.
    """
    cand_list = list(cand_k)
    if not cand_list:
        return [], 0
    prio_k = {i: float(cur_test[i, KIMI_COL]) for i in cand_list}
    routing = str(voi_routing or "raw").strip().lower()
    if routing == "hybrid_sqrt":
        probs = np.exp(to_logprobs(cur_test))
        pK = probs[:, KIMI_COL]
        other_k = [c for c in range(probs.shape[1]) if c != KIMI_COL]
        m_notK = probs[:, other_k].max(axis=1)
        V_K = np.maximum(0.0, np.minimum(pK, m_notK))
        score_k = {
            i: math.sqrt(max(float(pK[i]) * float(V_K[i]), 0.0))
               / math.sqrt(float(max(1, int(cost_k[i]))))
            for i in cand_list
        }
        key_fn = lambda i: (-score_k[i], -prio_k[i], i)
    else:
        key_fn = lambda i: (-prio_k[i], i)
    if kimi_pure_prio or sg_stats_keys is None:
        ordered = sorted(cand_list, key=key_fn)
    else:
        ordered = (
            sorted((i for i in cand_list if i in sg_stats_keys), key=key_fn)
            + sorted((i for i in cand_list if i not in sg_stats_keys), key=key_fn)
        )
    total_k, sel_k = 0, []
    for i in ordered:
        e = int(cost_k[i])
        if total_k + e > kimi_tok_cap:
            continue
        sel_k.append(i)
        total_k += e
    return sel_k, int(total_k)


def stage6k_kimi(F, test_csv, train_ids, test_ids, y, prompts, cur_oof, cur_test):
    """Standalone Kimi-K3 INT3 + layer-69 probe stage (after Stage-6s/6x/6t, before Stage-7 DP).

    Loads persisted GLM-5.3 INT4 ``[mean_lp, tail16_lp, tail32_lp]`` stats from
    ``SCRATCH/stage4_glm/glm_int4_stats.npz`` (independent of Flash IQ3).
    When ``NTLLM_KIMI_LIVE_FIT`` (default ``"1"``) is enabled and
    ``train_kimi_int3_oof.npz`` + ``pb_train_int4_d9.parquet`` are attached, fits
    strict 5-fold ``prompt_id``-grouped ``K1`` (4-feat binary offset, col 16 only)
    and full-rank SVD 18-class ``pool_69`` probe live on ``cur_oof`` (updating
    both ``cur_oof`` OOF and ``cur_test``). Falls back seamlessly to the legacy
    Siddhant JSON + ``kprobe_d9_69_c01.npz`` path otherwise.
    """
    tag = "stage6k"
    if cur_test is None or cur_oof is None:
        log(tag, status="skipped-no-base"); return cur_oof, cur_test
    if os.environ.get("NTLLM_SKIP_KIMI", "0") == "1":
        log(tag, status="skipped-kimi-disabled"); return cur_oof, cur_test
    kimi_stage = find_file("kimi_stage.py")
    kimi_attached = (kimi_stage is not None
                     and any("kimi-k3-int3-t4" in str(p) for p in index_files()))
    if not kimi_attached:
        log(tag, status="not-attached"); return cur_oof, cur_test
    kimi_res = _stage_reserve_s("NTLLM_KIMI_RESERVE_S", 900.0, 900.0)
    kimi_avail = remaining_s() - RESERVE_S - kimi_res
    min_kimi_s = min(
        float(os.environ.get("NTLLM_KIMI_MIN_LAUNCH_S", "2100")),
        0.25 * HARD_BUDGET_S,
    )
    if kimi_avail < max(600.0, min_kimi_s):
        log(tag, status="skipped-low-time", remaining_s=round(remaining_s()),
            reserve_s=round(kimi_res), min_launch_s=round(max(600.0, min_kimi_s)))
        return cur_oof, cur_test
    try:
        kimi_prefix = find_file("kimi_prefix.txt")
        kprobe_path = find_file("kprobe_d9_69_c01.npz")
        fusion_path = find_file("kint3_fusion_d9i_top3_kp69.json")
        live_fit_env = os.environ.get("NTLLM_KIMI_LIVE_FIT", "1").strip().lower() not in (
            "0", "false", "no", "off")
        train_kimi_path = find_file("train_kimi_int3_oof.npz") if live_fit_env else None
        pb_train_path = find_file("pb_train_int4_d9.parquet") if live_fit_env else None
        live_data = (
            _load_kimi_live_train_data(train_kimi_path, pb_train_path, train_ids)
            if (train_kimi_path is not None and pb_train_path is not None) else None
        )
        use_live = (live_data is not None)
        if kimi_prefix is None or (not use_live and fusion_path is None):
            log(tag, status="kimi-skipped-missing-assets",
                prefix=bool(kimi_prefix), fusion=bool(fusion_path),
                live_oof=bool(train_kimi_path), pb_train=bool(pb_train_path))
            return cur_oof, cur_test
        frame = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        text_by_id = dict(zip(frame["id"].astype(str), frame["text"].astype(str)))
        texts = [text_by_id.get(i, "") for i in test_ids]
        cfg = json.loads(fusion_path.read_text()) if (not use_live and fusion_path is not None) else {}
        tail_from = 16 if use_live else int(cfg.get("tail_from", 16))
        work4 = SCRATCH / "stage4_glm"; work4.mkdir(parents=True, exist_ok=True)
        # Load persisted GLM-5.3 INT4 [mean_lp, tail16_lp, tail32_lp] stats
        # (backward-compatible with 2-col files; fallback to glm_out.tsv).
        sg_stats: dict[int, tuple[float, float, float]] = {}
        stats_p = work4 / "glm_int4_stats.npz"
        if stats_p.is_file():
            try:
                with np.load(stats_p, allow_pickle=False) as zs:
                    saved_tf = int(zs["tail_from"]) if "tail_from" in zs.files else 16
                    if "rows" in zs.files and "stats" in zs.files:
                        r_arr = np.asarray(zs["rows"], dtype=np.int64).ravel()
                        s_arr = np.asarray(zs["stats"], dtype=np.float64)
                        if s_arr.ndim == 2 and s_arr.shape[0] == r_arr.size:
                            if s_arr.shape[1] >= 3 and (use_live or saved_tf == tail_from):
                                for r_i, v_i in zip(r_arr.tolist(), s_arr):
                                    if np.isfinite(v_i[:3]).all():
                                        sg_stats[int(r_i)] = (float(v_i[0]), float(v_i[1]), float(v_i[2]))
                            elif s_arr.shape[1] == 2 and saved_tf == tail_from \
                                    and (not use_live or not (work4 / "glm_out.tsv").is_file()):
                                for r_i, v_i in zip(r_arr.tolist(), s_arr):
                                    if np.isfinite(v_i[:2]).all():
                                        sg_stats[int(r_i)] = (float(v_i[0]), float(v_i[1]), float(v_i[1]))
            except Exception as exc:
                log(tag, status="glm-stats-load-failed", err=repr(exc)[:120])
        if not sg_stats and (work4 / "glm_out.tsv").is_file():
            pbfeat_p = find_file("pbfeat.py")
            if pbfeat_p is not None:
                try:
                    pbfeat = _load_pbfeat(pbfeat_p)
                    for line in (work4 / "glm_out.tsv").read_text().splitlines():
                        if not line.strip():
                            continue
                        try:
                            r = pbfeat.parse_m2(line)
                            items = (
                                list(r.items()) if isinstance(r, dict)
                                else [(r[0], r[1])] if isinstance(r, (tuple, list)) and len(r) == 2
                                else [(int(line.split("\t", 1)[0].split()[0]), r)]
                            )
                            for k2, v2 in items:
                                arr = np.asarray(v2, dtype=np.float64)
                                col0 = arr[:, 0] if arr.ndim == 2 else arr.ravel()
                                if col0.size > 0 and np.isfinite(col0).all():
                                    m_v = float(col0.mean())
                                    t_v = float(col0[tail_from:].mean()) if col0.size > tail_from else m_v
                                    t32_v = float(col0[-min(32, col0.size):].mean())
                                    sg_stats[int(k2)] = (m_v, t_v, t32_v)
                        except Exception:
                            continue
                except Exception as exc:
                    log(tag, status="glm-out-fallback-failed", err=repr(exc)[:120])
        kimi_tok_count, kimi_tok_src = _load_kimi_token_counter(kimi_stage)
        kimi_topk_use = max(3, int(os.environ.get("NTLLM_KIMI_TOPK", "5")))
        kimi_tok_cap = int(os.environ.get("NTLLM_KIMI_TOK_CAP", "140000"))
        kimi_pure_prio = os.environ.get("NTLLM_KIMI_PURE_PRIO", "1") == "1"
        voi_routing = _voi_routing_mode()
        cur_test = np.asarray(cur_test, dtype=np.float64).copy()
        cand_k = _topk_rows(cur_test, [KIMI_COL], k=kimi_topk_use).tolist()
        # kimi_stage.py prepends [pre[-1]] before <=512 passage tokens -> 1 + min(512, n_tok).
        cost_k = {i: 1 + min(512, int(kimi_tok_count(texts[i]))) for i in cand_k}
        sel_k, total_k = _select_kimi_stage6k_rows(
            cur_test, cand_k, cost_k, kimi_tok_cap,
            kimi_pure_prio=kimi_pure_prio, sg_stats_keys=set(sg_stats),
            voi_routing=voi_routing)
        if not sel_k:
            log(tag, status="skipped-no-candidates", cand=len(cand_k), routing=voi_routing)
            return cur_oof, cur_test
        import hashlib as _hl
        k_sig = _hl.sha256(",".join(str(i) for i in sel_k).encode()).hexdigest()[:16]
        ktexts = work4 / "kimi_texts.tsv"
        ktexts.write_text("".join(f"{i}\t{_escape_tsv(texts[i])}\n" for i in sel_k))
        kout = work4 / "kimi_out.tsv"
        kmeta = work4 / "kimi_sel.meta.json"
        k_cache_ok = False
        if kout.exists() and kmeta.exists():
            try:
                k_cache_ok = (json.loads(kmeta.read_text()).get("sig") == k_sig)
            except Exception:
                k_cache_ok = False
        if not k_cache_ok:
            for _kf in (kout, work4 / "pooled.npz", kmeta):
                try:
                    if _kf.exists(): _kf.unlink()
                except OSError:
                    pass
            kimi_max_b = float(os.environ.get("NTLLM_KIMI_MAX_BUDGET_S", "11400"))
            cap_k = min(kimi_max_b + 600.0, max(60.0, remaining_s() - RESERVE_S - kimi_res))
            kimi_bud = int(max(600.0, min(kimi_max_b, cap_k - 120.0)))
            cmd = [sys.executable, "-u", str(kimi_stage), str(ktexts), str(kout),
                   "--prefix", str(kimi_prefix), "--pool_layers", "69",
                   "--max_tokens", "512", "--budget", str(kimi_bud)]
            log(tag, status="launch-kimi", sel=len(sel_k), est_tok=total_k,
                tok_src=kimi_tok_src, pure_prio=kimi_pure_prio,
                routing=voi_routing,
                budget_s=kimi_bud, cap_s=round(cap_k), reserve_s=round(kimi_res),
                use_live=use_live)
            if run_cmd(cmd, [kout], cap_s=cap_k):
                try:
                    kmeta.write_text(json.dumps({"sig": k_sig, "n": len(sel_k)}))
                except Exception:
                    pass
        kimi_lp: dict[int, np.ndarray] = {}
        if kout.exists():
            # kimi_stage writes: <row>\t<lp space-sep>\t<-ent space-sep>\t<var space-sep>
            for line in kout.read_text().splitlines():
                if not line.strip() or "\t" not in line:
                    continue
                parts = line.split("\t")
                try:
                    ridx = int(parts[0].strip())
                    vals = np.fromstring(parts[1], sep=" ", dtype=np.float64)
                    if vals.size > 0 and np.isfinite(vals).all():
                        kimi_lp[ridx] = vals
                except Exception:
                    continue
        k1_rows = [i for i in sel_k if i in kimi_lp and i in sg_stats]
        k2_rows = [i for i in sel_k if i in kimi_lp and i not in sg_stats]
        assert set(k1_rows).isdisjoint(k2_rows), "K1 and K2 rows must be mutually exclusive!"
        both = k1_rows
        use_k2_fallback = os.environ.get("NTLLM_KIMI_K2_FALLBACK", "0").strip() == "1"
        kprobe_mode = os.environ.get("NTLLM_KPROBE_MODE", "zero_icpt").strip().lower()
        if kprobe_mode not in ("zero_icpt", "off", "raw"):
            log(tag, status="unknown-kprobe-mode-default-zero-icpt", got=kprobe_mode)
            kprobe_mode = "zero_icpt"

        def _tail_mean(v: np.ndarray, k0: int) -> float:
            return float(v[k0:].mean()) if len(v) > k0 else float(v.mean())

        pooled_path = work4 / "pooled.npz"

        if use_live:
            base_oof = to_logprobs(np.asarray(cur_oof, dtype=np.float64))
            new_oof = base_oof.copy()
            new_test = cur_test.copy()
            oof_nll_before = float(_balanced_nll(base_oof, y))
            cur_nll = oof_nll_before
            rows_aff_test: list[int] = []
            rows_aff_oof: set[int] = set()
            lam_theta = float(os.environ.get("NTLLM_KIMI_K1_LAM_THETA", "0.50"))
            lam_b = float(os.environ.get("NTLLM_KIMI_K1_LAM_B", "80.0"))
            k1_beta_list: list[float] = []
            k2_beta_list: list[float] = []
            k1_applied = False
            k2_applied = False
            probe_applied = False

            if k1_rows:
                Xk_te = np.array([[float(kimi_lp[i].mean()),
                                   _tail_mean(kimi_lp[i], 16),
                                   sg_stats[i][0],
                                   sg_stats[i][2]] for i in k1_rows], dtype=np.float64)
                oof_k1, shift_te, beta_full = _fit_kimi_k1_oof_and_deploy(
                    base_oof, live_data["X4"], live_data["k_rows"], y, prompts, Xk_te,
                    lam_theta=lam_theta, lam_b=lam_b)
                k1_beta_list = [round(float(v), 4) for v in beta_full.tolist()]
                nll_k1 = float(_balanced_nll(oof_k1, y)) if np.isfinite(oof_k1).all() else float("inf")
                if np.isfinite(nll_k1) and nll_k1 < cur_nll and np.isfinite(shift_te).all():
                    new_oof = oof_k1
                    new_test[np.array(k1_rows, dtype=np.int64), KIMI_COL] += shift_te
                    rows_aff_test.extend(k1_rows)
                    rows_aff_oof.update(int(r) for r in live_data["k_rows"].tolist())
                    cur_nll = nll_k1
                    k1_applied = True

            # Mutually exclusive K2 fallback on K \ G (fitted on pre-K1 base_oof using X4[:, :2]).
            if use_k2_fallback and k2_rows:
                assert set(k1_rows).isdisjoint(k2_rows), "K1 and K2 rows must be mutually exclusive!"
                Xk2_te = np.array([[float(kimi_lp[i].mean()),
                                    _tail_mean(kimi_lp[i], 16)] for i in k2_rows], dtype=np.float64)
                oof_k2, shift_k2, beta_k2 = _fit_kimi_k1_oof_and_deploy(
                    base_oof, live_data["X4"][:, :2], live_data["k_rows"], y, prompts, Xk2_te,
                    lam_theta=lam_theta, lam_b=lam_b)
                k2_beta_list = [round(float(v), 4) for v in beta_k2.tolist()]
                nll_k2 = float(_balanced_nll(oof_k2, y)) if np.isfinite(oof_k2).all() else float("inf")
                if np.isfinite(nll_k2) and nll_k2 < oof_nll_before and np.isfinite(shift_k2).all():
                    new_test[np.array(k2_rows, dtype=np.int64), KIMI_COL] += shift_k2
                    rows_aff_test.extend(k2_rows)
                    k2_applied = True
                    if not k1_applied:
                        new_oof = oof_k2
                        rows_aff_oof.update(int(r) for r in live_data["k_rows"].tolist())
                        cur_nll = nll_k2

            if kprobe_mode != "off" and pooled_path.exists() \
                    and live_data["pool_69"] is not None and live_data["pool_rows"] is not None:
                with np.load(pooled_path, allow_pickle=False) as zp:
                    pool_te = np.asarray(zp["pool_69"], dtype=np.float64) \
                        if "pool_69" in zp.files else None
                    prows = np.asarray(zp["rows"], dtype=np.int64).ravel() \
                        if "rows" in zp.files else np.array(sel_k, dtype=np.int64)
                P_tr = live_data["pool_69"]
                p_rows_tr = live_data["pool_rows"]
                if pool_te is not None and pool_te.ndim == 2 \
                        and pool_te.shape[0] == prows.size \
                        and pool_te.shape[1] == P_tr.shape[1]:
                    te_ok = np.isfinite(pool_te).all(axis=1)
                    if te_ok.any():
                        from sklearn.model_selection import GroupKFold
                        zero_icpt = (kprobe_mode == "zero_icpt")
                        probe_c = float(os.environ.get("NTLLM_KIMI_PROBE_C", "0.01"))
                        probe_alpha = float(os.environ.get("NTLLM_KIMI_PROBE_ALPHA", "0.10"))
                        y_arr = np.asarray(y, dtype=np.int64).ravel()
                        p_arr = np.asarray(prompts).ravel()
                        N_tr = new_oof.shape[0]
                        is_prow = np.zeros(N_tr, dtype=bool)
                        is_prow[p_rows_tr] = True
                        row_to_ppos = np.full(N_tr, -1, dtype=np.int64)
                        row_to_ppos[p_rows_tr] = np.arange(p_rows_tr.size, dtype=np.int64)
                        oof_probe = new_oof.copy()
                        n_splits = int(min(5, np.unique(p_arr).size))
                        if n_splits >= 2:
                            gkf = GroupKFold(n_splits=n_splits)
                            for ti, vi in gkf.split(np.zeros(N_tr), y_arr, p_arr):
                                tr_sel = ti[is_prow[ti]]
                                va_sel = vi[is_prow[vi]]
                                if tr_sel.size < 5 or va_sel.size == 0:
                                    continue
                                pl_va = _fit_svd_lr_probe(
                                    P_tr[row_to_ppos[tr_sel]], y_arr[tr_sel],
                                    P_tr[row_to_ppos[va_sel]], n_classes=C,
                                    C_val=probe_c, zero_icpt=zero_icpt)
                                oof_probe[va_sel] = to_logprobs(oof_probe[va_sel] + probe_alpha * pl_va)
                        pl_te = _fit_svd_lr_probe(
                            P_tr, y_arr[p_rows_tr], pool_te[te_ok],
                            n_classes=C, C_val=probe_c, zero_icpt=zero_icpt)
                        nll_probe = float(_balanced_nll(oof_probe, y)) if np.isfinite(oof_probe).all() else float("inf")
                        if np.isfinite(nll_probe) and nll_probe < cur_nll \
                                and pl_te.shape == (int(te_ok.sum()), C) and np.isfinite(pl_te).all():
                            pr_valid = prows[te_ok]
                            new_oof = oof_probe
                            new_test[pr_valid] += probe_alpha * pl_te
                            rows_aff_test.extend(pr_valid.tolist())
                            rows_aff_oof.update(int(r) for r in p_rows_tr.tolist())
                            cur_nll = nll_probe
                            probe_applied = True

            if rows_aff_test:
                uniq = np.array(sorted(set(rows_aff_test)), dtype=np.int64)
                new_test[uniq] = to_logprobs(new_test[uniq])
                write_submission(test_ids, new_test, "stage6k-kimi")
                log(tag, status="kimi-ok", mode="live-k1-svd",
                    routing=voi_routing,
                    oof_nll_before=round(oof_nll_before, 6),
                    oof_nll_after=round(cur_nll, 6),
                    k1_applied=k1_applied, k2_applied=k2_applied, probe_applied=probe_applied,
                    k1_rows=len(k1_rows), k2_rows=len(k2_rows),
                    k1_beta=k1_beta_list, k2_weights=k2_beta_list,
                    rows_oof=len(rows_aff_oof),
                    rows_test=int(uniq.size), both=len(both),
                    sg_stats=len(sg_stats), kprobe_mode=kprobe_mode)
                return new_oof, new_test
            log(tag, status="kimi-no-rows-updated", mode="live-k1-svd",
                routing=voi_routing,
                oof_nll_before=round(oof_nll_before, 6),
                oof_nll_after=round(cur_nll, 6),
                k1_rows=len(k1_rows), k2_rows=len(k2_rows),
                k1_beta=k1_beta_list, k2_weights=k2_beta_list,
                sel=len(sel_k), kimi_lp=len(kimi_lp), both=len(both),
                sg_stats=len(sg_stats), kprobe_mode=kprobe_mode)
            return cur_oof, cur_test

        # Legacy Siddhant JSON + kprobe_d9_69_c01.npz fallback (when train_kimi_int3_oof.npz is absent).
        mean4 = np.asarray(cfg.get("mean", np.zeros(4)), dtype=np.float64)
        scale4 = np.asarray(cfg.get("scale", np.ones(4)), dtype=np.float64)
        W_mat = np.asarray(cfg.get("W"), dtype=np.float64) if "W" in cfg else None
        rows_aff: list[int] = []
        if both and W_mat is not None and W_mat.shape == (4, C):
            Xk = np.array([[float(kimi_lp[i].mean()),
                            _tail_mean(kimi_lp[i], tail_from),
                            sg_stats[i][0],
                            sg_stats[i][1]] for i in both], dtype=np.float64)
            Zk = (Xk - mean4) / np.where(scale4 == 0, 1.0, scale4)
            shift = (Zk @ W_mat)[:, KIMI_COL]
            cur_test = cur_test.copy()
            cur_test[np.array(both, dtype=np.int64), KIMI_COL] += shift
            rows_aff.extend(both)
        if kprobe_mode != "off" and pooled_path.exists() and kprobe_path is not None:
            with np.load(pooled_path, allow_pickle=False) as zp:
                pool = np.asarray(zp["pool_69"], dtype=np.float64) \
                    if "pool_69" in zp.files else None
                prows = np.asarray(zp["rows"], dtype=np.int64) \
                    if "rows" in zp.files else np.array(sel_k, dtype=np.int64)
            if pool is not None and len(prows) == pool.shape[0] and pool.shape[0] > 0:
                with np.load(kprobe_path, allow_pickle=False) as zk:
                    plogits = None
                    # PCA format (mu, sd, pmean, comps, coef, icpt).
                    if {"mu", "sd", "pmean", "comps", "coef", "icpt"} <= set(zk.files):
                        icpt = np.asarray(zk["icpt"], dtype=np.float64)
                        if kprobe_mode == "zero_icpt":
                            icpt = np.zeros_like(icpt)
                        std_z = (pool - zk["mu"]) / zk["sd"]
                        low = (std_z - zk["pmean"]) @ zk["comps"].T
                        plogits = low @ zk["coef"].T + icpt
                    # No-PCA format (mu, sd, coef, icpt).
                    elif {"mu", "sd", "coef", "icpt"} <= set(zk.files):
                        icpt = np.asarray(zk["icpt"], dtype=np.float64)
                        if kprobe_mode == "zero_icpt":
                            icpt = np.zeros_like(icpt)
                        std_z = (pool - zk["mu"]) / zk["sd"]
                        plogits = std_z @ zk["coef"].T + icpt
                    if plogits is not None:
                        plogits = plogits - plogits.mean(axis=1, keepdims=True)
                        if plogits.shape == (len(prows), C) and np.isfinite(plogits).all():
                            cur_test = cur_test.copy()
                            cur_test[prows] += 0.10 * plogits
                            rows_aff.extend(prows.tolist())
        if rows_aff:
            uniq = np.array(sorted(set(rows_aff)), dtype=np.int64)
            cur_test[uniq] = to_logprobs(cur_test[uniq])
            write_submission(test_ids, cur_test, "stage6k-kimi")
            log(tag, status="kimi-ok", mode="legacy-siddhant", rows=int(uniq.size),
                both=len(both), sg_stats=len(sg_stats), kprobe_mode=kprobe_mode)
        else:
            log(tag, status="kimi-no-rows-updated", mode="legacy-siddhant", sel=len(sel_k),
                kimi_lp=len(kimi_lp), sg_stats=len(sg_stats), kprobe_mode=kprobe_mode)
    except Exception as exc:
        log(tag, status="kimi-failed", err=repr(exc)[:160])
    return cur_oof, cur_test


def _dp_joint_ba_probs(F, unary_groups, rho, kappa, min_group_size=None):
    """One joint soft-DP decode over all groups; returns per-group BA probs.

    Returns None when the soft decoder is missing or raises: callers
    then keep the untouched unary log-probs.  NEVER falls back to the
    hard injective DP (``em_injective_ba_decode``), whose hard
    assignment hurts on duplicate / small panels.
    """
    if not (hasattr(F, "get") and callable(F.get("soft_em_injective_ba_decode"))):
        log("stage7", status="soft-dp-failed-keep-unary",
            err="soft_em_injective_ba_decode missing")
        return None
    try:
        soft_kwargs = dict(rho=rho, kappa=kappa)
        try:
            # Pass min_group_size only when the loaded injective_dp
            # supports it (older versions would reject the kwarg).
            if "min_group_size" in inspect.signature(
                    F["soft_em_injective_ba_decode"]).parameters:
                soft_kwargs["min_group_size"] = min_group_size \
                    if min_group_size is not None else \
                    int(os.environ.get("NTLLM_SOFT_DP_MIN_GROUP", "3"))
        except Exception:
            pass
        res = F["soft_em_injective_ba_decode"](unary_groups, **soft_kwargs)
        if isinstance(res, dict) and res.get("ba_logprobs") is not None:
            return [np.exp(np.asarray(lp, dtype=np.float64))
                    for lp in res["ba_logprobs"]]
        ba = res["ba_probs"]
        return list(ba) if isinstance(ba, list) else [ba]
    except Exception as exc:
        log("stage7", status="soft-dp-failed-keep-unary", err=repr(exc)[:120])
        return None


def _dp_lexical_L(texts: list[str]) -> np.ndarray | None:
    """Compute geometric content-TFIDF similarity L = sqrt(S0 * Sc) (float32)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        v0 = TfidfVectorizer(sublinear_tf=True)
        X0 = v0.fit_transform(texts)
        S0 = (X0 @ X0.T).toarray().astype(np.float32)
        del X0, v0
        np.fill_diagonal(S0, 0.0)
        np.maximum(S0, 0.0, out=S0)
        token_re = r"(?u)\b[a-zA-Z0-9_][a-zA-Z0-9_\-\.]{1,}\b"
        vc = TfidfVectorizer(token_pattern=token_re, lowercase=True, ngram_range=(1, 2),
                             sublinear_tf=True, min_df=2, max_df=0.10)
        Xc = vc.fit_transform(texts)
        Sc = (Xc @ Xc.T).toarray().astype(np.float32)
        del Xc, vc
    except ValueError:
        return None
    np.fill_diagonal(Sc, 0.0)
    np.maximum(Sc, 0.0, out=Sc)
    S0 *= Sc
    del Sc
    np.sqrt(S0, out=S0)
    return S0


def _dp_geom_content_clusters(texts: list[str], cap: int = 18,
                              thr: float = 0.19, floor: float = 0.11) -> list[list[int]]:
    """Zero-feedback geometric content-TFIDF blind clustering with min-edge floor.

    Computes ``Sg = sqrt(S0 * Sc)`` where ``S0`` is standard sublinear TF-IDF
    cosine and ``Sc`` is content-filtered (``max_df=0.10``, ``word 1-2``) cosine,
    then runs sparse-heap capped average linkage requiring EVERY cross-edge
    between merged clusters to satisfy ``Sg >= floor`` (Codex §1.6 & §5).
    Completely independent of author predictions and GPU group readers.
    """
    import heapq
    n = len(texts)
    if n < 20 or not (0.0 < floor <= thr <= 1.0) or cap < 2:
        return [[i] for i in range(n)]
    S = _dp_lexical_L(texts)
    if S is None:
        return [[i] for i in range(n)]
    rows_e, cols_e = np.where(np.triu(S, 1) >= thr)
    members = {i: [i] for i in range(n)}
    alive = [True] * n
    ver = [1] * n
    nbrs = [set() for _ in range(n)]
    heap: list[tuple[float, int, int, int, int]] = []
    for a, b in zip(rows_e.tolist(), cols_e.tolist()):
        if S[a, b] >= floor:
            nbrs[a].add(b); nbrs[b].add(a)
            heapq.heappush(heap, (-float(S[a, b]), a, b, 1, 1))
    while heap:
        neg_s, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or ver[a] != va or ver[b] != vb:
            continue
        if -neg_s < thr:
            break
        ma, mb = members[a], members[b]
        if len(ma) + len(mb) > cap:
            continue
        sub = S[np.ix_(ma, mb)]
        if floor > 0.0 and float(sub.min()) < floor:
            continue
        if float(sub.mean()) < thr:
            continue
        ma.extend(mb)
        del members[b]
        alive[b] = False
        ver[a] += 1
        cand = (nbrs[a] | nbrs[b]) - {a, b}
        for c in list(nbrs[b] - {a}):
            nbrs[c].discard(b)
        nbrs[b].clear()
        nbrs[a] = set()
        for c in cand:
            if not alive[c]:
                continue
            mc = members[c]
            sub2 = S[np.ix_(ma, mc)]
            if floor > 0.0 and float(sub2.min()) < floor:
                nbrs[c].discard(a)
                continue
            mean_s = float(sub2.mean())
            if mean_s >= thr:
                nbrs[a].add(c); nbrs[c].add(a)
                if len(ma) + len(mc) <= cap:
                    u, v = (a, c) if a < c else (c, a)
                    heapq.heappush(heap, (-mean_s, u, v, ver[u], ver[v]))
            else:
                nbrs[c].discard(a)
    return sorted(members.values(), key=lambda cl: cl[0])


def _find_hybrid_v2_npz() -> Path | None:
    """Locate frozen ``hybrid_cluster_v2.npz`` in env override, package dir, or input datasets."""
    env_p = os.environ.get("NTLLM_HYBRID_NPZ", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    for cand in (
        Path(__file__).resolve().parent / "hybrid_cluster_v2.npz",
        Path(__file__).resolve().parent.parent / "hybrid_cluster_v2.npz",
    ):
        if cand.is_file():
            return cand
    src = find_ntllm_src()
    if src is not None:
        for cand in (src / "ntllm" / "hybrid_cluster_v2.npz", src / "hybrid_cluster_v2.npz"):
            if cand.is_file():
                return cand
    return find_file("hybrid_cluster_v2.npz")


def _chunked_rank_background(M: np.ndarray, lo_1based: int, hi_1based: int,
                             chunk: int = 256) -> np.ndarray:
    """Mean of ranks ``lo_1based..hi_1based`` (1-based, self-excluded) in row chunks."""
    n = M.shape[0]
    if n <= 2:
        return np.zeros(n, dtype=np.float64)
    hi = min(int(hi_1based), n - 1)
    lo = min(int(lo_1based) - 1, max(0, hi - 1))
    kth = hi - 1
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = M[s:e].astype(np.float32, copy=True)
        blk[np.arange(e - s), np.arange(s, e)] = -np.inf
        top_hi = -np.partition(-blk, kth=kth, axis=1)[:, :hi]
        top_hi_desc = np.sort(top_hi, axis=1)[:, ::-1]
        out[s:e] = top_hi_desc[:, lo:hi].mean(axis=1, dtype=np.float64)
    return out


def _hybrid_passes_direct_support(ma: list[int], mb: list[int],
                                  a_adj: list[set[int]]) -> bool:
    """Direct-edge support check for merging clusters ``ma`` and ``mb``."""
    la, lb = len(ma), len(mb)
    if la == 1 and lb == 1:
        return mb[0] in a_adj[ma[0]]
    if la == 1:
        u = ma[0]; au = a_adj[u]; cnt = 0
        for v in mb:
            if v in au:
                cnt += 1
                if cnt >= 2:
                    return True
        return False
    if lb == 1:
        u = mb[0]; au = a_adj[u]; cnt = 0
        for v in ma:
            if v in au:
                cnt += 1
                if cnt >= 2:
                    return True
        return False
    left_hit = 0
    right_hit: set[int] = set()
    mb_set = set(mb)
    for u in ma:
        hits = a_adj[u] & mb_set
        if hits:
            left_hit += 1
            right_hit.update(hits)
            if left_hit >= 2 and len(right_hit) >= 2:
                return True
    return False


def _hybrid_prune_triangle_support(cluster: list[int],
                                   a_adj: list[set[int]]) -> tuple[list[int], list[list[int]]]:
    """Iterative fixed-point internal ``A_direct`` triangle pruning on ``k >= 3``."""
    cur = list(cluster)
    ejected: list[list[int]] = []
    while len(cur) >= 3:
        cur_set = set(cur)
        supported: list[int] = []
        dropped: list[int] = []
        for u in cur:
            nbr_u = list(a_adj[u] & cur_set)
            m = len(nbr_u)
            has_tri = False
            for i1 in range(m):
                a1 = a_adj[nbr_u[i1]]
                for i2 in range(i1 + 1, m):
                    if nbr_u[i2] in a1:
                        has_tri = True
                        break
                if has_tri:
                    break
            if has_tri:
                supported.append(u)
            else:
                dropped.append(u)
        if not dropped:
            break
        for u in dropped:
            ejected.append([u])
        cur = supported
    if len(cur) >= 3:
        return sorted(cur), ejected
    for u in cur:
        ejected.append([u])
    return [], ejected


def _hybrid_pass2_mutual_active_merge(
    clusters_p1: list[list[int]],
    n: int,
    ci: np.ndarray,
    cj: np.ndarray,
    h_vals: np.ndarray,
    is_direct: np.ndarray,
    tau_avg: float,
    tau_min: float,
    cap: int,
    min_group_size: int = 3,
) -> tuple[list[list[int]], int]:
    """Pass-2 single-round mutual active-cluster merge (0 singletons/pairs touched).

    Only active clusters (``|C| >= max(3, min_group_size)``) participate; all
    smaller clusters remain strictly untouched. Pair ``(A, B)`` is eligible iff
    ``|A| + |B| <= cap``, cross-cluster mean score ``s(A, B) >= tau_avg``
    (pairs outside candidate graph ``C`` treated as ``0.0``), and every node in
    ``A`` has ``>= 2`` direct edges (``is_direct`` & ``h >= tau_min``) into
    ``B`` and vice versa. Merges ``(A, B)`` in one simultaneous round iff they
    are strict mutual argmax partners (tie-broken deterministically by cluster
    order).
    """
    active_min = max(3, int(min_group_size))
    inactive = [list(cl) for cl in clusters_p1 if len(cl) < active_min]
    active = [list(cl) for cl in clusters_p1 if len(cl) >= active_min]
    if len(active) < 2 or len(ci) == 0:
        return [list(cl) for cl in clusters_p1], 0

    cid_of = np.full(n, -1, dtype=np.int32)
    for cid, cl in enumerate(active):
        for u in cl:
            cid_of[u] = cid

    ca_arr = cid_of[ci]
    cb_arr = cid_of[cj]
    cross_mask = (ca_arr >= 0) & (cb_arr >= 0) & (ca_arr != cb_arr)

    cross_h_sum: dict[tuple[int, int], float] = {}
    dir_deg: dict[tuple[int, int], int] = {}

    if cross_mask.any():
        c_u = ci[cross_mask].tolist()
        c_v = cj[cross_mask].tolist()
        c_ca = ca_arr[cross_mask].tolist()
        c_cb = cb_arr[cross_mask].tolist()
        c_h = h_vals[cross_mask].tolist()
        c_d = is_direct[cross_mask].tolist()

        for u, v, ca, cb, hv, is_d in zip(c_u, c_v, c_ca, c_cb, c_h, c_d):
            key = (ca, cb) if ca < cb else (cb, ca)
            cross_h_sum[key] = cross_h_sum.get(key, 0.0) + hv
            if is_d and hv >= tau_min:
                k_ub = (u, cb)
                dir_deg[k_ub] = dir_deg.get(k_ub, 0) + 1
                k_va = (v, ca)
                dir_deg[k_va] = dir_deg.get(k_va, 0) + 1

    eligible_adj: dict[int, list[tuple[int, float]]] = {}
    eligible_pairs: list[tuple[int, int, float]] = []

    for (a, b), h_sum in cross_h_sum.items():
        ma, mb = active[a], active[b]
        la, lb = len(ma), len(mb)
        if la + lb > cap:
            continue
        s_ab = h_sum / float(la * lb)
        if s_ab < tau_avg:
            continue
        if not all(dir_deg.get((u, b), 0) >= 2 for u in ma):
            continue
        if not all(dir_deg.get((v, a), 0) >= 2 for v in mb):
            continue
        eligible_pairs.append((a, b, s_ab))
        eligible_adj.setdefault(a, []).append((b, s_ab))
        eligible_adj.setdefault(b, []).append((a, s_ab))

    best_partner: dict[int, int] = {}
    for a, partners in eligible_adj.items():
        partners_sorted = sorted(partners, key=lambda kv: (-kv[1], kv[0]))
        best_partner[a] = partners_sorted[0][0]

    merged_set: set[int] = set()
    n_merges = 0
    clusters_out: list[list[int]] = list(inactive)

    for a, b, _s_ab in sorted(eligible_pairs, key=lambda t: (-t[2], t[0], t[1])):
        if best_partner.get(a) == b and best_partner.get(b) == a:
            merged_set.add(a)
            merged_set.add(b)
            clusters_out.append(sorted(active[a] + active[b]))
            n_merges += 1

    for cid, cl in enumerate(active):
        if cid not in merged_set:
            clusters_out.append(cl)
    clusters_out.sort(key=lambda g: g[0])
    return clusters_out, n_merges


def _hybrid_compute_cluster_stability(
    clusters: list[list[int]],
    c_high: list[list[int]],
    n_rows: int,
    min_group_size: int = 3,
) -> list[float]:
    """Compute stability fraction ``s_G`` in ``[0, 1]`` against ``C_0.65``.

    For ``|G| >= max(3, min_group_size)``:
        ``s_G = sum_{H in C_0.65} C(|G intersect H|, 2) / C(|G|, 2)``
    For inactive clusters (``|G| < max(3, min_group_size)``): ``0.0``.
    """
    active_min = max(3, int(min_group_size))
    node_to_hid = np.full(n_rows, -1, dtype=np.int32)
    for hid, h_members in enumerate(c_high):
        for u in h_members:
            node_to_hid[u] = hid

    s_list: list[float] = []
    for g in clusters:
        k = len(g)
        if k < active_min:
            s_list.append(0.0)
            continue
        counts: dict[int, int] = {}
        for u in g:
            hid = int(node_to_hid[u])
            if hid >= 0:
                counts[hid] = counts.get(hid, 0) + 1
        num = sum(c * (c - 1) // 2 for c in counts.values())
        den = k * (k - 1) // 2
        sg = float(num) / float(den)
        s_list.append(min(1.0, max(0.0, sg)))
    return s_list


def _dp_hybrid_v2_clusters(
    texts: list[str],
    test_ids: list[str],
    emb_path: Path | str | None,
    npz_path: Path | str | None,
    tau_avg: float = 0.55,
    tau_min: float = 0.15,
    cap: int = 18,
    *,
    pass2: bool = False,
    tau_high: float = 0.65,
    min_group_size: int = 3,
    fallback_thr: float = 0.19,
    fallback_floor: float = 0.11,
    info: dict | None = None,
) -> list[list[int]]:
    """Frozen external Hybrid-v2 (V2) blind clustering with strict invariant fallback.

    Loads ONLY ``(b, theta, Q, scaler_mu, scaler_sd, bl_floor, l_cand_thr,
    nn_k, bg_lo, bg_hi)`` from ``hybrid_cluster_v2.npz`` (ignoring stored
    ``tau_avg``/``tau_min``/``T_0_screen``/``use_dG``), computes ``P_perp``
    de-authored embedding cosines + geometric lexical TF-IDF ``L``, builds the
    2-hop candidate graph in ``int32`` via 256-row chunked rank/top-k ops, and
    runs exact dual-threshold average-linkage merge with deferred direct-edge
    support and iterative ``A_direct`` triangle pruning, recording the
    ``tau_high`` (0.65) stability snapshot along the same Pass-1 trajectory
    and optionally running Pass-2 single-round mutual active-cluster merge
    when ``pass2=True``.

    Any invariant or artifact violation logs clearly and falls back cleanly to
    ``_dp_geom_content_clusters(texts, cap=cap, thr=fallback_thr, floor=fallback_floor)``
    with ``info["stab_s_g"] = None``.
    """
    import heapq
    from scipy import sparse
    from scipy.special import expit

    t0 = time.time()
    n = len(texts)

    def _fallback(reason: str, **extra) -> list[list[int]]:
        log("stage7_hybrid_v2", status="fallback-geom-tfidf", reason=reason,
            n=n, thr=fallback_thr, floor=fallback_floor, **extra)
        if info is not None:
            info["effective_mode"] = "geom_tfidf_fallback"
            info["fallback_reason"] = reason
            info["pass2_merges"] = 0
            info["stab_s_g"] = None
        return _dp_geom_content_clusters(
            texts, cap=cap, thr=fallback_thr, floor=fallback_floor)

    if len(test_ids) != n or len(set(test_ids)) != n:
        return _fallback("invalid-test-ids", n_ids=len(test_ids))
    if n < 50:
        return _fallback("n-lt-50")
    if (cap < 2 or not (np.isfinite(tau_avg) and np.isfinite(tau_min))
            or not (0.0 < float(tau_min) <= float(tau_avg) <= 1.0)):
        return _fallback("invalid-thresholds", tau_avg=tau_avg, tau_min=tau_min, cap=cap)
    if npz_path is None or not Path(npz_path).is_file():
        return _fallback("missing-npz")
    if emb_path is None or not Path(emb_path).is_file():
        return _fallback("missing-emb")

    req_keys = ("b", "theta", "Q", "scaler_mu", "scaler_sd",
                "bl_floor", "l_cand_thr", "nn_k", "bg_lo", "bg_hi")
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            missing = [k for k in req_keys if k not in z.files]
            if missing:
                return _fallback("npz-missing-keys", missing=",".join(missing))
            b = float(z["b"].item())
            theta = np.asarray(z["theta"], dtype=np.float64).ravel()
            Q = np.asarray(z["Q"], dtype=np.float32)
            scaler_mu = np.asarray(z["scaler_mu"], dtype=np.float64).ravel()
            scaler_sd = np.asarray(z["scaler_sd"], dtype=np.float64).ravel()
            bl_floor = float(z["bl_floor"].item())
            l_cand_thr = float(z["l_cand_thr"].item())
            nn_k = int(z["nn_k"].item())
            bg_lo = int(z["bg_lo"].item())
            bg_hi = int(z["bg_hi"].item())
    except Exception as exc:
        return _fallback("npz-load-failed", err=repr(exc)[:120])

    if (theta.shape != (4,) or scaler_mu.shape != (4,) or scaler_sd.shape != (4,)
            or not np.isfinite(b) or not np.isfinite(theta).all()
            or not np.isfinite(scaler_mu).all() or not np.isfinite(scaler_sd).all()
            or not (scaler_sd > 0.0).all()
            or not (np.isfinite(bl_floor) and bl_floor > 0.0)
            or not (np.isfinite(l_cand_thr) and 0.0 < l_cand_thr <= 1.0)
            or nn_k < 1 or bg_lo < 1 or bg_hi < bg_lo or n <= bg_hi):
        return _fallback("npz-invalid-params", bg_lo=bg_lo, bg_hi=bg_hi, nn_k=nn_k)

    if (Q.ndim != 2 or Q.shape[0] <= 0 or Q.shape[1] <= 0
            or Q.shape[1] >= Q.shape[0] or not np.isfinite(Q).all()
            or (Q.shape[0] == 4096 and Q.shape[1] != 17)):
        return _fallback("bad-Q-shape", q_shape=tuple(Q.shape))
    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1], dtype=np.float32))))
    if not np.isfinite(ortho_err) or ortho_err >= 1e-3:
        return _fallback("Q-not-orthonormal", ortho_err=round(ortho_err, 6))

    emb_p = Path(emb_path)
    emb_meta_p = emb_p.with_suffix(".meta.json")
    if emb_meta_p.is_file():
        try:
            em = json.loads(emb_meta_p.read_text())
            if (int(em.get("n", -1)) != n
                    or int(em.get("dim", -1)) != int(Q.shape[0])
                    or ("ids_sha256" in em and em["ids_sha256"] != _ids_sha256(test_ids))):
                return _fallback("emb-meta-mismatch", meta_n=em.get("n"), meta_dim=em.get("dim"))
        except Exception as exc:
            return _fallback("emb-meta-unreadable", err=repr(exc)[:100])

    try:
        E_raw = np.load(emb_p, allow_pickle=False)
    except Exception as exc:
        return _fallback("emb-load-failed", err=repr(exc)[:120])
    if getattr(E_raw, "ndim", 0) != 2 or tuple(E_raw.shape) != (n, int(Q.shape[0])):
        return _fallback("bad-emb-shape", shape=getattr(E_raw, "shape", None), expected=(n, int(Q.shape[0])))

    V = np.asarray(E_raw, dtype=np.float32)
    del E_raw
    if not np.isfinite(V).all():
        return _fallback("emb-non-finite")
    if not (np.linalg.norm(V, axis=1) > 1e-6).all():
        return _fallback("emb-zero-norm")

    L = _dp_lexical_L(texts)
    if L is None:
        return _fallback("lexical-tfidf-empty")

    # P_perp de-authored cosine similarity S (float32)
    V = V - (V @ Q) @ Q.T
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
    S = np.clip(V @ V.T, -1.0, 1.0).astype(np.float32)
    del V
    np.fill_diagonal(S, 0.0)

    # Chunked rank-(bg_lo..bg_hi) background bL (and optional bS only if theta[3] != 0)
    b_L = _chunked_rank_background(L, bg_lo, bg_hi, chunk=256)
    use_rs = abs(float(theta[3])) >= 1e-12
    b_S = _chunked_rank_background(S, bg_lo, bg_hi, chunk=256) if use_rs else None

    # Chunked mutual-nn_k top-k on S (256 rows at a time; avoids N x N int64 argpartition)
    k_eff = min(nn_k, max(1, n - 1))
    top_idx = np.empty((n, k_eff), dtype=np.int32)
    for s in range(0, n, 256):
        e = min(n, s + 256)
        blk = S[s:e].astype(np.float32, copy=True)
        blk[np.arange(e - s), np.arange(s, e)] = -np.inf
        top_idx[s:e] = np.argpartition(-blk, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows_nn = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols_nn = top_idx.ravel()
    nn_dir = sparse.csr_matrix(
        (np.ones(len(rows_nn), dtype=np.int8), (rows_nn, cols_nn)), shape=(n, n))
    mutual_s = nn_dir.multiply(nn_dir.T)
    mutual_s.eliminate_zeros()
    del nn_dir, top_idx, rows_nn, cols_nn

    # Direct graph A = [L >= l_cand_thr] | mutual_nn_k(S) (chunked upper-tri scan on L)
    li_chunks: list[np.ndarray] = []
    lj_chunks: list[np.ndarray] = []
    for s in range(0, n, 256):
        e = min(n, s + 256)
        ri, rj = np.where(L[s:e] >= l_cand_thr)
        if ri.size > 0:
            gi = ri.astype(np.int32) + s
            gj = rj.astype(np.int32)
            keep = gj > gi
            if keep.any():
                li_chunks.append(gi[keep])
                lj_chunks.append(gj[keep])
    if li_chunks:
        li = np.concatenate(li_chunks)
        lj = np.concatenate(lj_chunks)
        l_rows = np.concatenate([li, lj])
        l_cols = np.concatenate([lj, li])
        l_csr = sparse.csr_matrix(
            (np.ones(len(l_rows), dtype=np.int8), (l_rows, l_cols)), shape=(n, n))
        A_csr = ((mutual_s + l_csr) > 0).astype(np.int8).tocsr()
        del li, lj, l_rows, l_cols, l_csr
    else:
        A_csr = (mutual_s > 0).astype(np.int8).tocsr()
    del mutual_s, li_chunks, lj_chunks
    A_csr.setdiag(0)
    A_csr.eliminate_zeros()
    n_A_edges = int(A_csr.nnz // 2)

    # 2-hop candidate graph C = A | (A^2 > 0) computed in np.int32 (no int8 overflow)
    A32 = A_csr.astype(np.int32)
    A2 = A32 @ A32
    C_csr = ((A32 + (A2 > 0).astype(np.int32)) > 0).astype(np.int8).tocsr()
    del A32, A2
    C_csr.setdiag(0)
    C_csr.eliminate_zeros()
    C_triu = sparse.triu(C_csr, k=1).tocoo()
    ci = C_triu.row.astype(np.int32)
    cj = C_triu.col.astype(np.int32)
    del C_csr, C_triu
    n_C_pairs = int(len(ci))

    if n_C_pairs == 0:
        del L, S
        clusters_out = [[i] for i in range(n)]
        if info is not None:
            info["effective_mode"] = "hybrid_v2"
            info["n_A_edges"] = n_A_edges
            info["n_C_pairs"] = 0
            info["pass2_merges"] = 0
            info["stab_s_g"] = [0.0] * n
        log("stage7_hybrid_v2", status="ok", n=n, tau_avg=tau_avg, tau_min=tau_min,
            cap=cap, pass2=bool(pass2), pass2_merges=0, mean_s_g=None,
            n_A_edges=n_A_edges, n_C_pairs=0, clusters=n,
            clusters_ge3=0, rows_ge3=0, max_cluster_size=1,
            elapsed_s=round(time.time() - t0, 2))
        return clusters_out

    is_direct = np.asarray(A_csr[ci, cj]).ravel() > 0
    l_val = np.maximum(L[ci, cj].astype(np.float64), 0.0)
    s_val = np.clip(S[ci, cj].astype(np.float64), -1.0, 1.0)
    del L, S
    BL = np.maximum(np.maximum(b_L[ci], b_L[cj]), bl_floor)
    rL = np.log1p(l_val / BL) - np.log(2.0)
    if use_rs and b_S is not None:
        BS = np.maximum(b_S[ci], b_S[cj])
        rS = np.clip((s_val - BS) / np.maximum(1.0 - BS, 0.05), -1.0, 1.0)
    else:
        rS = np.zeros_like(rL)
    X_v2 = np.column_stack([l_val, s_val, rL, rS])
    X_std = (X_v2 - scaler_mu) / scaler_sd
    h_vals = expit(b + X_std @ theta).astype(np.float64)
    del l_val, s_val, BL, rL, rS, X_v2, X_std

    # Dual-threshold average-linkage greedy merge (H_avg >= tau_avg, H_min >= tau_min)
    pass_mask = h_vals >= float(tau_min)
    if not pass_mask.any():
        clusters_out = [[i] for i in range(n)]
        if info is not None:
            info["effective_mode"] = "hybrid_v2"
            info["n_A_edges"] = n_A_edges
            info["n_C_pairs"] = n_C_pairs
            info["pass2_merges"] = 0
            info["stab_s_g"] = [0.0] * n
        log("stage7_hybrid_v2", status="ok", n=n, tau_avg=tau_avg, tau_min=tau_min,
            cap=cap, pass2=bool(pass2), pass2_merges=0, mean_s_g=None,
            n_A_edges=n_A_edges, n_C_pairs=n_C_pairs, clusters=n,
            clusters_ge3=0, rows_ge3=0, max_cluster_size=1,
            elapsed_s=round(time.time() - t0, 2))
        return clusters_out

    pi = ci[pass_mask]
    pj = cj[pass_mask]
    ph = h_vals[pass_mask]
    pd_arr = is_direct[pass_mask]
    del pass_mask
    if not pass2:
        del ci, cj, h_vals, is_direct

    nbrs: list[set[int]] = [set() for _ in range(n)]
    pair_sum: list[dict[int, float]] = [{} for _ in range(n)]
    heap: list[tuple[float, int, int, int, int]] = []
    active_nodes: set[int] = set()

    for u, v, hv, is_d in zip(pi.tolist(), pj.tolist(), ph.tolist(), pd_arr.tolist()):
        nbrs[u].add(v)
        nbrs[v].add(u)
        pair_sum[u][v] = hv
        pair_sum[v][u] = hv
        active_nodes.add(u)
        active_nodes.add(v)
        if is_d and hv >= float(tau_avg):
            heapq.heappush(heap, (-hv, u, v, 1, 1))
    del pi, pj, ph, pd_arr

    a_adj: list[set[int]] = [set() for _ in range(n)]
    indptr, indices = A_csr.indptr, A_csr.indices
    for u in active_nodes:
        s_idx, e_idx = indptr[u], indptr[u + 1]
        if e_idx > s_idx:
            a_adj[u] = set(indices[s_idx:e_idx].tolist())

    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    alive = [True] * n
    ver = [1] * n
    tau_high_eff = max(float(tau_high), float(tau_avg))
    raw_c_high: list[list[int]] | None = None

    while heap:
        neg_h, a, b_id, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b_id]) or ver[a] != va or ver[b_id] != vb:
            continue
        ma, mb = members[a], members[b_id]
        if len(ma) + len(mb) > cap:
            continue
        if not _hybrid_passes_direct_support(ma, mb, a_adj):
            continue
        mean_h = -neg_h
        if raw_c_high is None and mean_h < tau_high_eff:
            raw_c_high = [sorted(cl) for cl in members.values()]
        if mean_h < float(tau_avg):
            break

        ma.extend(mb)
        del members[b_id]
        alive[b_id] = False
        ver[a] += 1

        common = (nbrs[a] & nbrs[b_id]) - {a, b_id}
        for c in (nbrs[a] - common - {b_id}):
            nbrs[c].discard(a)
            pair_sum[c].pop(a, None)
            pair_sum[a].pop(c, None)
        for c in (nbrs[b_id] - common - {a}):
            nbrs[c].discard(b_id)
            pair_sum[c].pop(b_id, None)
        pair_sum[a].pop(b_id, None)

        new_nbrs_a: set[int] = set()
        la = len(ma)
        for c in common:
            nbrs[c].discard(b_id)
            s_ac = pair_sum[a][c] + pair_sum[b_id][c]
            pair_sum[c].pop(b_id, None)
            if not alive[c]:
                pair_sum[a].pop(c, None)
                continue
            mc = members[c]
            if la + len(mc) > cap:
                nbrs[c].discard(a)
                pair_sum[c].pop(a, None)
                pair_sum[a].pop(c, None)
                continue
            pair_sum[a][c] = s_ac
            pair_sum[c][a] = s_ac
            new_nbrs_a.add(c)
            nbrs[c].add(a)
            if _hybrid_passes_direct_support(ma, mc, a_adj):
                cand_mean = s_ac / float(la * len(mc))
                if cand_mean >= float(tau_avg):
                    u_id, v_id = (a, c) if a < c else (c, a)
                    heapq.heappush(heap, (-cand_mean, u_id, v_id, ver[u_id], ver[v_id]))
        pair_sum[b_id].clear()
        nbrs[b_id].clear()
        nbrs[a] = new_nbrs_a

    if raw_c_high is None:
        raw_c_high = [sorted(cl) for cl in members.values()]

    # Iterative fixed-point internal A_direct triangle pruning on k >= 3
    def _prune_raw_clusters(raw_cls: list[list[int]]) -> list[list[int]]:
        pruned: list[list[int]] = []
        for cl in raw_cls:
            cl_s = sorted(cl)
            if len(cl_s) < 3:
                pruned.append(cl_s)
            else:
                core, ejected = _hybrid_prune_triangle_support(cl_s, a_adj)
                if len(core) >= 3:
                    pruned.append(core)
                pruned.extend(ejected)
        pruned.sort(key=lambda g: g[0])
        return pruned

    c_high = _prune_raw_clusters(raw_c_high)
    clusters_p1 = _prune_raw_clusters(list(members.values()))
    active_min = max(3, int(min_group_size))

    if pass2:
        clusters_out, pass2_merges = _hybrid_pass2_mutual_active_merge(
            clusters_p1, n, ci, cj, h_vals, is_direct,
            tau_avg=float(tau_avg), tau_min=float(tau_min),
            cap=cap, min_group_size=active_min,
        )
        del ci, cj, h_vals, is_direct
    else:
        clusters_out = clusters_p1
        pass2_merges = 0

    stab_s_g = _hybrid_compute_cluster_stability(
        clusters_out, c_high, n, min_group_size=active_min)
    active_s_g = [sg for g, sg in zip(clusters_out, stab_s_g) if len(g) >= active_min]
    mean_s_g = round(float(np.mean(active_s_g)), 4) if active_s_g else None

    clusters_ge3 = sum(1 for g in clusters_out if len(g) >= 3)
    rows_ge3 = sum(len(g) for g in clusters_out if len(g) >= 3)
    max_cl = max((len(g) for g in clusters_out), default=0)
    elapsed_s = round(time.time() - t0, 2)
    if info is not None:
        info["effective_mode"] = "hybrid_v2"
        info["n_A_edges"] = n_A_edges
        info["n_C_pairs"] = n_C_pairs
        info["pass2_merges"] = pass2_merges
        info["stab_s_g"] = stab_s_g
    log("stage7_hybrid_v2", status="ok", n=n, tau_avg=tau_avg, tau_min=tau_min,
        cap=cap, pass2=bool(pass2), pass2_merges=pass2_merges,
        mean_s_g=mean_s_g, n_A_edges=n_A_edges, n_C_pairs=n_C_pairs,
        clusters=len(clusters_out), clusters_ge3=clusters_ge3,
        rows_ge3=rows_ge3, max_cluster_size=max_cl, elapsed_s=elapsed_s)
    return clusters_out


def _cluster_pigeonhole_risk(logp_group: np.ndarray) -> float:
    """Zero-parameter pigeonhole excess r_G in [0, 1] for a candidate cluster.

    In a true same-prompt cluster (<=1 passage per author), a closed family F
    cannot legitimately produce >= |F| + 2 high-confidence passages. When it
    does (e.g. a false topic-merged cluster of same-family singletons),
    r_G -> 1, automatically excluding the cluster from Soft-DP EM and damping.
    """
    k = int(logp_group.shape[0])
    if k < 6:
        return 0.0
    probs = np.exp(to_logprobs(logp_group))
    r_max = 0.0
    for cols in FAM_ATLAS.values():
        need = len(cols) + 2
        if k < need:
            continue
        p_fam = probs[:, list(cols)].sum(axis=1)
        top_p = np.sort(p_fam)[::-1][:need]
        excess = 1.0 - float(np.sum(1.0 - top_p))
        if excess > r_max:
            r_max = excess
    return float(np.clip(r_max, 0.0, 1.0))


def _apply_soft_dp_decode(F, base_lp, rows_list, rho, kappa, rho_d,
                          min_group_size=3, dp_temp=1.0, dp_lam=1.0,
                          dp_lam_max=None,
                          group_stab: Sequence[float] | None = None):
    """Unified Soft-DP decode: pigeonhole guard -> EM -> log-delta damping -> rho_d blend.

    When ``dp_lam_max`` is given and exceeds ``dp_lam``, applies size-adaptive
    log-delta damping: ``dp_lam`` for ``k <= 4``, ramping linearly by
    ``+0.05 * (k - 4)`` up to ``dp_lam_max`` for larger high-cohesion panels.
    When ``group_stab`` (aligned with ``rows_list``, ``s_G in [0, 1]``) is
    also provided and ``dp_lam_max > dp_lam``, elevates ``lam_k`` smoothly via
    ``lam_k_eff = lam_k + (dp_lam_max - lam_k) * s_G`` before multiplying by
    ``cov_scale * (1.0 - r_G)``.
    """
    out_lp = np.asarray(base_lp, dtype=np.float64).copy()
    lam_lo = float(dp_lam)
    lam_hi = float(dp_lam_max) if dp_lam_max is not None else lam_lo
    if max(lam_lo, lam_hi) <= 0.0 or float(rho_d) <= 0.0:
        return out_lp
    use_stab = (
        group_stab is not None
        and len(group_stab) == len(rows_list)
        and dp_lam_max is not None
        and lam_hi > lam_lo
    )
    if group_stab is not None and len(group_stab) != len(rows_list):
        log("stage7_pg", status="stab-len-mismatch-ignore",
            n_stab=len(group_stab), n_groups=len(rows_list))
    # Zero-parameter pigeonhole protection (Codex §3): detect false multi-duplicate
    # clusters BEFORE coverage scaling and EM so they never pollute pi_hat or flip rows.
    r_list = [
        _cluster_pigeonhole_risk(out_lp[rows]) if len(rows) >= min_group_size else 0.0
        for rows in rows_list
    ]
    total_rows = max(len(out_lp), 1)
    clean_active_rows = sum(
        len(r) for r, rg in zip(rows_list, r_list)
        if len(r) >= min_group_size and rg <= 0.5
    )
    cov_frac = clean_active_rows / float(total_rows)
    cov_scale = min(1.0, (cov_frac / 0.45) ** 2) if min_group_size >= 3 else 1.0
    pg_blocked_cnt = sum(1 for r, rg in zip(rows_list, r_list) if len(r) >= min_group_size and rg > 0.5)
    pg_blocked_rows = sum(len(r) for r, rg in zip(rows_list, r_list) if len(r) >= min_group_size and rg > 0.5)
    log("stage7_pg", clean_active_rows=int(clean_active_rows), total_rows=int(total_rows),
        cov_frac=round(float(cov_frac), 4), cov_scale=round(float(cov_scale), 4),
        pg_blocked_clusters=int(pg_blocked_cnt), pg_blocked_rows=int(pg_blocked_rows),
        stab_damp=bool(use_stab))
    if cov_scale <= 1e-4 or clean_active_rows == 0:
        return out_lp
    em_rows: list[list[int]] = []
    clean_pos: dict[int, int] = {}
    for gi, (rows, rg) in enumerate(zip(rows_list, r_list)):
        if len(rows) >= min_group_size and rg > 0.5:
            for idx_r in rows:
                em_rows.append([int(idx_r)])
        else:
            clean_pos[gi] = len(em_rows)
            em_rows.append(rows)
    unary_groups = [to_logprobs(out_lp[rows] / float(dp_temp)) for rows in em_rows]
    ba_probs = _dp_joint_ba_probs(F, unary_groups, rho, kappa,
                                  min_group_size=min_group_size)
    if ba_probs is None or len(ba_probs) != len(em_rows):
        return None
    for gi, (rows, rg) in enumerate(zip(rows_list, r_list)):
        k = len(rows)
        if k < min_group_size or rg > 0.5 or gi not in clean_pos:
            continue
        epos = clean_pos[gi]
        u_in = unary_groups[epos]
        ba_arr = np.asarray(ba_probs[epos], dtype=np.float64)
        if ba_arr.shape != (k, C):
            continue
        lam_k = lam_lo if (lam_hi <= lam_lo or k <= 4) else min(lam_hi, lam_lo + 0.05 * (k - 4))
        if use_stab:
            sg = float(group_stab[gi])
            if np.isfinite(sg):
                sg = min(1.0, max(0.0, sg))
                lam_raw = lam_k + (lam_hi - lam_k) * sg
            else:
                lam_raw = lam_k
        else:
            lam_raw = lam_k
        lam_eff = lam_raw * cov_scale * (1.0 - rg)
        if lam_eff <= 1e-6:
            continue
        if float(dp_temp) != 1.0 or lam_eff != 1.0:
            delta = to_logprobs(np.log(np.clip(ba_arr, 1e-300, None))) - u_in
            cand_lp = to_logprobs(out_lp[rows] + lam_eff * delta)
            cand_p = np.exp(cand_lp)
        else:
            cand_p = ba_arr
        if float(rho_d) < 1.0:
            base_p = np.exp(out_lp[rows])
            blended_p = F["combine_three_branches"](base_p, base_p, cand_p, 0.0, float(rho_d))
            out_lp[rows] = to_logprobs(np.log(np.clip(blended_p, 1e-300, None)))
        else:
            out_lp[rows] = to_logprobs(np.log(np.clip(cand_p, 1e-300, None)))
    return out_lp


def _soft_dp_oof_gate(F, oof_lp, y, prompts, rho, kappa, rho_d,
                      min_group_size=3, dp_temp=1.0, dp_lam=1.0,
                      dp_lam_max=None) -> bool:
    """Strict prompt-grouped OOF gate on <=4-row chunks (max 32 chunks)."""
    try:
        oof_arr = np.asarray(oof_lp, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        prompts_arr = np.asarray(prompts).ravel()
        if oof_arr.ndim != 2 or y_arr.size != oof_arr.shape[0] \
                or prompts_arr.size != oof_arr.shape[0]:
            return False
        order: dict[str, list[int]] = {}
        for i, pid in enumerate(prompts_arr.tolist()):
            order.setdefault(str(pid), []).append(i)
        chunks: list[np.ndarray] = []
        for idxs in order.values():
            for s in range(0, len(idxs), 4):
                chunks.append(np.asarray(idxs[s:s + 4], dtype=np.int64))
        if not chunks:
            return False
        if len(chunks) > 32:
            pick = np.unique(np.round(
                np.linspace(0, len(chunks) - 1, 32)).astype(int))
            chunks = [chunks[int(i)] for i in pick]
        rows_all = np.concatenate(chunks)
        sub_lp = oof_arr[rows_all]
        local_groups: list[list[int]] = []
        pos = 0
        for ch in chunks:
            local_groups.append(list(range(pos, pos + len(ch))))
            pos += len(ch)
        decoded = _apply_soft_dp_decode(
            F, sub_lp, local_groups, rho, kappa, rho_d,
            min_group_size=min_group_size, dp_temp=dp_temp, dp_lam=dp_lam,
            dp_lam_max=dp_lam_max)
        if decoded is None:
            return False
        before = _balanced_nll(sub_lp, y_arr[rows_all])
        after = _balanced_nll(decoded, y_arr[rows_all])
        log("stage7-gate", status="checked", chunks=len(chunks),
            nll_before=round(float(before), 6), nll_after=round(float(after), 6),
            dp_temp=dp_temp, dp_lam=dp_lam, dp_lam_max=dp_lam_max)
        return bool(np.isfinite(after) and np.isfinite(before)
                    and after < before - 1e-12)
    except Exception as exc:
        log("stage7-gate", status="failed", err=repr(exc)[:140])
        return False


def _v60_load_groups_and_sizes(groups_df, test_ids: list[str], prefer: str = "hyb75_me",
                               test_csv: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(groups_arr [N], cluster_sizes [N])` with ID-hash guard and decoupled mode support.

    Modes:
      - `hyb75_me`: zero-feedback min-edge guarded hyb75 (`thr=0.78, min_edge=0.62`, <=2.7% impurity at k=1..18!)
      - `hyb75_inter_hv2`: intersection refinement `factorize(hyb75_me, Hybrid-V2)`
      - `hyb75`: raw hyb75 (`thr=0.625`)
      - `hybrid_v2`: pure Hybrid-V2 (`tau_avg=0.50, tau_min=0.15, pass2=True`)
    """
    n = len(test_ids)
    ids_sig = _ids_sha256(test_ids)
    meta_ok = True
    mp = SCRATCH / "hyb75_groups.meta.json"
    if mp.is_file():
        try:
            mj = json.loads(mp.read_text())
            meta_ok = (int(mj.get("n", -1)) == n and mj.get("ids_sha256") == ids_sig)
        except Exception:
            meta_ok = False

    def _load_npy_g(fname: str) -> np.ndarray | None:
        if not meta_ok:
            return None
        gp = SCRATCH / fname
        if gp.is_file():
            try:
                g = np.load(gp).astype(np.int64).ravel()
                if g.size == n:
                    return g
            except Exception:
                pass
        return None

    def _compute_hv2_g() -> np.ndarray | None:
        if test_csv is None:
            return None
        try:
            t_df = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
            t_by_id = dict(zip(t_df["id"].astype(str), t_df["text"].fillna("").astype(str)))
            ordered_texts = [t_by_id.get(tid, "") for tid in test_ids]
            emb_p = SCRATCH / "qwen3_emb_test.npy"
            v2_npz = _find_hybrid_v2_npz()
            if not emb_p.is_file() or v2_npz is None:
                return None
            hyb_info: dict = {}
            cl = _dp_hybrid_v2_clusters(
                ordered_texts, test_ids, emb_p, v2_npz,
                tau_avg=float(os.environ.get("NTLLM_HYBRID_TAU_AVG", "0.50")),
                tau_min=float(os.environ.get("NTLLM_HYBRID_TAU_MIN", "0.15")),
                cap=18, pass2=(os.environ.get("NTLLM_HYBRID_PASS2", "1") == "1"),
                min_group_size=int(os.environ.get("NTLLM_SOFT_DP_MIN_GROUP", "3")),
                info=hyb_info,
            )
            if hyb_info.get("effective_mode") != "hybrid_v2":
                return None
            g = np.empty(n, dtype=np.int64)
            for gi, rr in enumerate(cl):
                for r_i in rr:
                    g[r_i] = gi
            return g
        except Exception as exc:
            log("v60_groups", status="hv2-helper-failed", err=repr(exc)[:120])
            return None

    mode = str(prefer or "hyb75_me").strip().lower()
    g_sel: np.ndarray | None = None
    if mode == "hyb75_inter_hv2":
        g_me = _load_npy_g("hyb75_me_groups.npy")
        if g_me is None:
            g_me = _load_npy_g("hyb75_groups.npy")
        g_hv2 = _compute_hv2_g()
        if g_me is not None and g_hv2 is not None:
            from ntllm import bicl_stage as _BS
            g_sel = _BS.refine_intersection_groups(g_me, g_hv2)
        else:
            g_sel = g_me if g_me is not None else g_hv2
    elif mode == "hybrid_v2":
        g_sel = _compute_hv2_g()
    elif mode == "hyb75_me":
        g_sel = _load_npy_g("hyb75_me_groups.npy")
        if g_sel is None:
            g_sel = _load_npy_g("hyb75_groups.npy")
    else:
        for fname in (("hyb75_groups.npy", "hyb75_me_groups.npy", "soup50_groups.npy")
                      if mode == "hyb75" else ("soup50_groups.npy", "hyb75_me_groups.npy", "hyb75_groups.npy")):
            g_sel = _load_npy_g(fname)
            if g_sel is not None:
                break

    if g_sel is not None:
        _, inv, cnts = np.unique(g_sel, return_inverse=True, return_counts=True)
        return inv.astype(np.int64), cnts[inv].astype(np.int64)
    if groups_df is not None:
        gcol = "cluster_id" if "cluster_id" in groups_df else ("group_id" if "group_id" in groups_df else None)
        if gcol is not None:
            gmap = dict(zip(groups_df["id"].astype(str), groups_df[gcol].astype(str)))
            if all(tid in gmap for tid in test_ids):
                raw = [gmap[tid] for tid in test_ids]
                _, inv, cnts = np.unique(raw, return_inverse=True, return_counts=True)
                return inv.astype(np.int64), cnts[inv].astype(np.int64)
    return np.arange(n, dtype=np.int64), np.ones(n, dtype=np.int64)


def stage6b_run_bicl_early(test_csv: Path, test_ids: list[str], groups_df=None,
                           base_lp: np.ndarray | None = None) -> dict | None:
    """Run all mounted Bi-Cluster bidirectional panel readers with decoupled clustering & reliability metadata."""
    if os.environ.get("NTLLM_USE_BICL", "0") != "1":
        return None
    if not has_time(1800):
        log("stage6b_bicl", status="skipped-low-time", remaining_s=round(remaining_s()))
        return None
    try:
        from ntllm import bicl_stage as BS
        max_k = int(os.environ.get("NTLLM_BICL_MAX_K", "8"))
        twin_w = float(os.environ.get("NTLLM_BICL_TWIN_W", "0.15"))
        cvx_raw = os.environ.get("NTLLM_BICL_CONVEX_ALPHA", "").strip()
        cvx_alpha = float(cvx_raw) if cvx_raw != "" else None
        w_scheme = os.environ.get("NTLLM_BICL_WEIGHTS", "e11b").strip().lower()
        cl_mode = os.environ.get("NTLLM_BICL_CLUSTER_MODE", "hyb75_me").strip().lower()
        bicl_mode = os.environ.get("NTLLM_BICL_MODE", "public").strip().lower()
        planned_names = (
            list(BS.OWN_READER_SPECS.keys()) if bicl_mode == "own" else
            list(BS.ALL_READER_SPECS.keys()) if bicl_mode == "all" else
            list(BS.DEFAULT_READER_SPECS.keys())
        )
        order_ov = [x.strip() for x in os.environ.get("NTLLM_BICL_READER_ORDER", "").split(",") if x.strip()]
        if order_ov:
            planned_names = [n for n in order_ov if n in planned_names] + [n for n in planned_names if n not in order_ov]
        specs = BS.discover_bicl_reader_specs(reader_names=planned_names, max_k=max_k)
        if not specs:
            log("stage6b_bicl", status="skipped-no-readers", mode=bicl_mode)
            return None
        groups, cluster_sz = _v60_load_groups_and_sizes(groups_df, test_ids, prefer=cl_mode, test_csv=test_csv)
        orth_parts = os.environ.get("NTLLM_BICL_ORTH_PARTS", "1") == "1"
        n_orth_passes = max(1, int(os.environ.get("NTLLM_BICL_ORTH_PASSES", "1")))
        # Reserve full downstream budget (ATLAS-8B + 5xCLM + Kimi-K3 + 5-LM + Soft-DP) so Stage-6b never starves them!
        def_down_res = "8200" if bicl_mode == "all" else ("6500" if bicl_mode == "own" else "7600")
        downstream_res_s = float(os.environ.get("NTLLM_BICL_DOWNSTREAM_RESERVE_S", def_down_res))
        min_reader_res_s = float(os.environ.get("NTLLM_BICL_MIN_READER_RESERVE_S", str(900 * n_orth_passes)))
        deadline_ep = time.time() + max(0.0, remaining_s() - downstream_res_s)
        work_bi = SCRATCH / "stage6b_bicl"
        res = BS.run_bicl_readers(
            test_csv, groups, work_bi, reader_specs=specs, max_k=max_k,
            deadline_epoch=deadline_ep, min_reader_reserve_s=min_reader_res_s,
            orthogonal_partitions=orth_parts, n_orth_passes=n_orth_passes,
        )
        if not res:
            log("stage6b_bicl", status="skipped-all-failed")
            return None
        pub_w = {"bicl_phi4": 0.2191, "bicl_q14": 0.2367, "bicl_mistral": 0.2830, "bicl_gemma": 0.2612}
        own_w_raw = {"own_phi4_v1": 0.34, "own_g4_12b_v1": 0.36, "own_q14_v1": 0.30}
        own_cvx_raw = os.environ.get("NTLLM_BICL_OWN_CONVEX_ALPHA", "1.0").strip()
        own_cvx_alpha = float(own_cvx_raw) if own_cvx_raw != "" else cvx_alpha
        pub_res = {n: r for n, r in res.items() if n in pub_w}
        own_res = {n: r for n, r in res.items() if n in own_w_raw}
        mounted_names = [s["name"] for s in specs]
        mounted_pub = [n for n in BS.DEFAULT_READER_SPECS.keys() if n in mounted_names]
        mounted_own = [n for n in BS.OWN_READER_SPECS.keys() if n in mounted_names]

        pub_w_use = ({n: 1.0 for n in pub_w} if w_scheme == "equal" else pub_w) if w_scheme in ("e11b", "equal") else None
        own_w_use = ({n: 1.0 for n in own_w_raw} if w_scheme == "equal" else own_w_raw) if w_scheme in ("e11b", "equal") else None

        own_lp = own_multi_frac = None
        own_cov_q = 0.0
        if own_res:
            own_lp, own_multi_frac, own_cov_q = BS.combine_bicl_reader_lps_with_meta(
                own_res, weights=own_w_use, twin_w=twin_w,
                convex_head_alpha=own_cvx_alpha, planned_readers=(mounted_own or sorted(own_res.keys())),
            )

        is_own_only = (not pub_res) and (own_lp is not None)
        if is_own_only:
            bicl_lp, multi_frac, cov_q = own_lp, own_multi_frac, own_cov_q
        else:
            bicl_lp, multi_frac, cov_q = BS.combine_bicl_reader_lps_with_meta(
                pub_res, weights=pub_w_use, twin_w=twin_w,
                convex_head_alpha=cvx_alpha, planned_readers=(mounted_pub or sorted(pub_res.keys())),
            )

        save_kw = dict(
            lp=bicl_lp.astype(np.float32),
            cluster_sz=cluster_sz.astype(np.int32),
            multi_frac=multi_frac.astype(np.float32),
            cov_q=np.float32(cov_q),
            is_own_only=np.bool_(is_own_only),
            readers=np.asarray(sorted(res.keys()), dtype="U"),
        )
        if own_lp is not None:
            save_kw.update(
                own_lp=own_lp.astype(np.float32),
                own_multi_frac=own_multi_frac.astype(np.float32),
                own_cov_q=np.float32(own_cov_q),
                own_readers=np.asarray(sorted(own_res.keys()), dtype="U"),
            )
        np.savez_compressed(SCRATCH / "bicl_k8_out.npz", **save_kw)
        log("stage6b_bicl", status="ok", mode=bicl_mode, is_own_only=is_own_only,
            readers=sorted(res.keys()), pub_readers=sorted(pub_res.keys()), own_readers=sorted(own_res.keys()),
            max_k=max_k, cl_mode=cl_mode, twin_w=twin_w, convex_alpha=cvx_alpha, own_convex_alpha=own_cvx_alpha,
            scheme=w_scheme, cov_q=round(cov_q, 4), own_cov_q=round(own_cov_q, 4),
            multi_rows=int((multi_frac >= 0.5).sum()), cl_ge2=int((cluster_sz >= 2).sum()),
            remaining_s=round(remaining_s()))
        # Safety checkpoint right after Bi-Cluster using reliability-scaled fusion!
        if base_lp is not None:
            vc = to_logprobs(base_lp); vc = vc - vc.mean(axis=1, keepdims=True)
            bc = bicl_lp - bicl_lp.mean(axis=1, keepdims=True)
            cov_m = cov_q ** 0.35 if cov_q > 0.0 else 0.0
            if is_own_only:
                w_b0 = float(os.environ.get("NTLLM_OWN_ONLY_BASE_W", "0.853"))
                w_o0 = float(os.environ.get("NTLLM_OWN_ONLY_CENT_W", "0.436"))
                w_b_row = 1.0 - (1.0 - w_b0) * multi_frac
                w_o_row = (w_o0 * cov_m) * multi_frac
                ck = to_logprobs(w_b_row[:, None] * vc + w_o_row[:, None] * bc)
            else:
                w_bi = (1.0 - multi_frac) * (0.21 * cov_q) + multi_frac * (0.56 * cov_m)
                w_v59 = (0.96 + 0.01 * multi_frac) - w_bi
                ck = to_logprobs(w_v59[:, None] * vc + w_bi[:, None] * bc)
                if own_lp is not None:
                    w_own_f = float(np.clip(float(os.environ.get("NTLLM_BICL_OWN_FINAL_W", "0.15")), 0.0, 0.5))
                    oc = own_lp - own_lp.mean(axis=1, keepdims=True)
                    w_oe = w_own_f * own_multi_frac * (own_cov_q ** 0.35 if own_cov_q > 0.0 else 0.0)
                    ck_c = ck - ck.mean(axis=1, keepdims=True)
                    ck = to_logprobs((1.0 - w_oe)[:, None] * ck_c + w_oe[:, None] * oc)
            write_submission(test_ids, ck, "stage6b-bicl-early")
        return {
            "lp": bicl_lp,
            "cluster_sz": cluster_sz,
            "multi_frac": multi_frac,
            "cov_q": cov_q,
            "is_own_only": is_own_only,
            "own_lp": own_lp,
            "own_multi_frac": own_multi_frac,
            "own_cov_q": own_cov_q,
            "readers": sorted(res.keys()),
            "own_readers": sorted(own_res.keys()),
        }
    except Exception as exc:
        log("stage6b_bicl", status="failed-keep-v59", err=repr(exc)[:180])
        return None


def stage6r_ref_lm_waterfall(test_csv: Path, train_ids: list[str], test_ids: list[str],
                             y: np.ndarray, prompts: np.ndarray,
                             groups_df=None, oof_lp: np.ndarray | None = None) -> dict | None:
    """5-LM Cross-Lab Reference Causal Likelihood Waterfall (Phi-4 + Q14 + GLM + Flash + Kimi INT3).

    Supports zero-DOF Bayesian-shrunk LOO panel contrast (`w_m = (m-1)/(m+1)`) strictly gated to
    blind clusters with `cluster_sz >= NTLLM_REFLM_LOO_MIN_CL` (default `5`), falling back to raw
    single-passage models on singletons & sparse clusters (`k <= 4`) for zero sparse regression.
    """
    if os.environ.get("NTLLM_USE_REF_LM_WATERFALL", "0") != "1":
        return None
    min_rem = float(os.environ.get("NTLLM_REFLM_MIN_REM_S", "1500"))
    if remaining_s() < min_rem:
        log("stage6r_reflm", status="skipped-low-time", remaining_s=round(remaining_s()), min_rem=min_rem)
        return None
    try:
        from ntllm import bicl_stage as BS
        from ntllm import ref_lm_waterfall as RWF

        ref_tr_p4_p = find_file("ref_train_phi4_192.csv")
        ref_tr_q14_p = find_file("ref_train_q14base_192.csv")
        pb_tr_p = find_file("pb_train_int4_d9.parquet")
        kimi_tr_p = find_file("train_kimi_int3_oof.npz")
        pbfeat_p = find_file("pbfeat.py")
        phi4_base = BS.find_model_dir(("phi-4",))
        q14_base = BS.find_model_dir(("qwen", "14b-base"))
        if not all((ref_tr_p4_p, ref_tr_q14_p, pb_tr_p, pbfeat_p, phi4_base, q14_base)):
            log("stage6r_reflm", status="skipped-missing-assets",
                p4_csv=bool(ref_tr_p4_p), q14_csv=bool(ref_tr_q14_p), pb=bool(pb_tr_p),
                kimi=bool(kimi_tr_p), p4_m=bool(phi4_base), q14_m=bool(q14_base))
            return None

        work_r = SCRATCH / "stage6r_reflm"
        work_r.mkdir(parents=True, exist_ok=True)
        bs_ref = int(os.environ.get("NTLLM_REFLM_BS", "16"))

        pbfeat = _load_pbfeat(pbfeat_p)
        pb_df = pd.read_parquet(pb_tr_p)
        pb_df["id"] = pb_df["id"].astype(str)
        pb_df = pb_df.set_index("id").loc[train_ids]
        pb_names = list(pbfeat.NAMES)
        g37_names = [f"glm53:{k}" for k in pbfeat.F54] + [f"glm53:{k}" for k in pbfeat.X13]
        X_pb115_tr = _clip_feats(pb_df[pb_names].to_numpy(dtype=np.float64))
        X_g37_tr = _clip_feats(pb_df[g37_names].to_numpy(dtype=np.float64))

        Nt = len(test_ids)
        X_pb115_te = np.zeros((Nt, len(pb_names)), dtype=np.float64)
        X_g37_te = np.zeros((Nt, len(g37_names)), dtype=np.float64)
        m_pb115_te = np.zeros(Nt, dtype=bool)
        m_glm_te = np.zeros(Nt, dtype=bool)
        work4 = SCRATCH / "stage4_glm"
        if (work4 / "pb115_live_test.npz").is_file():
            with np.load(work4 / "pb115_live_test.npz", allow_pickle=False) as zp:
                r_pb = np.asarray(zp["rows"], dtype=np.int64).ravel()
                X_pb_raw = np.asarray(zp["X"], dtype=np.float64)
                if (
                    r_pb.size > 0
                    and X_pb_raw.ndim == 2
                    and X_pb_raw.shape == (r_pb.size, len(pb_names))
                    and r_pb.min() >= 0
                    and r_pb.max() < Nt
                    and np.unique(r_pb).size == r_pb.size
                ):
                    ok_pb = np.isfinite(X_pb_raw).all(axis=1)
                    if ok_pb.any():
                        X_pb115_te[r_pb[ok_pb]] = X_pb_raw[ok_pb]
                        m_pb115_te[r_pb[ok_pb]] = True
                else:
                    log("stage6r_reflm", status="warn-pb115-cache-invalid", n_rows=int(r_pb.size), shape=list(X_pb_raw.shape))
        if (work4 / "g37_live_test.npz").is_file():
            with np.load(work4 / "g37_live_test.npz", allow_pickle=False) as zg:
                r_g = np.asarray(zg["rows"], dtype=np.int64).ravel()
                X_g_raw = np.asarray(zg["X"], dtype=np.float64)
                if (
                    r_g.size > 0
                    and X_g_raw.ndim == 2
                    and X_g_raw.shape == (r_g.size, len(g37_names))
                    and r_g.min() >= 0
                    and r_g.max() < Nt
                    and np.unique(r_g).size == r_g.size
                ):
                    ok_g = np.isfinite(X_g_raw).all(axis=1)
                    if ok_g.any():
                        X_g37_te[r_g[ok_g]] = X_g_raw[ok_g]
                        m_glm_te[r_g[ok_g]] = True
                else:
                    log("stage6r_reflm", status="warn-g37-cache-invalid", n_rows=int(r_g.size), shape=list(X_g_raw.shape))

        live_k = _load_kimi_live_train_data(kimi_tr_p, pb_tr_p, train_ids) if kimi_tr_p is not None else None
        N_tr = len(train_ids)
        m_kimi_tr = np.zeros(N_tr, dtype=bool)
        X_k_tr = np.zeros((N_tr, 2), dtype=np.float64)
        if live_k is not None:
            m_kimi_tr[live_k["k_rows"]] = True
            X_k_tr[live_k["k_rows"]] = live_k["X4"][:, :2]
        else:
            log("stage6r_reflm", status="warn-no-kimi-live-train-continue-glm")

        m_kimi_te = np.zeros(Nt, dtype=bool)
        X_k_te = np.zeros((Nt, 2), dtype=np.float64)
        kout_p = work4 / "kimi_out.tsv"
        if live_k is not None and kout_p.is_file():
            for line in kout_p.read_text().splitlines():
                if not line.strip() or "\t" not in line:
                    continue
                parts = line.split("\t")
                try:
                    ridx = int(parts[0].strip())
                    vals = np.fromstring(parts[1], sep=" ", dtype=np.float64)
                    if 0 <= ridx < Nt and vals.size > 0 and np.isfinite(vals).all():
                        km = float(vals.mean())
                        kt = float(vals[16:].mean()) if vals.size > 16 else km
                        X_k_te[ridx] = [km, kt]
                        m_kimi_te[ridx] = True
                except Exception:
                    continue

        # Only score Phi-4 & Q14 on ROUTED rows (m_glm_te | m_pb115_te | m_kimi_te) -> ~2x faster with 0.000 loss!
        m_need_ref = m_glm_te | m_pb115_te | m_kimi_te
        if not m_need_ref.any():
            log("stage6r_reflm", status="skipped-no-routed-glm-or-kimi")
            return None
        routed_ids = {test_ids[i] for i in np.flatnonzero(m_need_ref).tolist()}
        te_full_df = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
        routed_csv = work_r / "routed_test_subset.csv"
        te_full_df.loc[te_full_df["id"].astype(str).isin(routed_ids)].to_csv(routed_csv, index=False)
        pkg_src_root = find_ntllm_src()
        dp_reserve_s = 1200.0  # strictly protect Stage-7 Soft-DP budget (+6 pp)!

        # Parity-verified BOS flags: Phi-4 MUST use add_bos=True (corr=0.999962),
        # Qwen3-14B-Base MUST use add_bos=False (corr=1.000000)!
        t_cap1 = remaining_s() - dp_reserve_s
        if t_cap1 < 300.0:
            log("stage6r_reflm", status="skipped-protect-dp", remaining_s=round(remaining_s()))
            return None
        df_p4_te = RWF.run_ref_lm_192_subprocess(
            phi4_base, routed_csv, work_r / "ref_test_phi4_192.csv", work_r,
            max_tok=192, add_bos=True, bs=bs_ref, src_root=pkg_src_root, timeout_s=t_cap1,
        )
        t_cap2 = remaining_s() - dp_reserve_s
        if t_cap2 < 300.0:
            log("stage6r_reflm", status="skipped-after-phi4-protect-dp", remaining_s=round(remaining_s()))
            return None
        df_q14_te = RWF.run_ref_lm_192_subprocess(
            q14_base, routed_csv, work_r / "ref_test_q14base_192.csv", work_r,
            max_tok=192, add_bos=False, bs=bs_ref, src_root=pkg_src_root, timeout_s=t_cap2,
        )

        X_p4_tr, p4_tr_ok = RWF.align_stat24(pd.read_csv(ref_tr_p4_p, dtype={"id": str}), train_ids)
        X_q14_tr, q14_tr_ok = RWF.align_stat24(pd.read_csv(ref_tr_q14_p, dtype={"id": str}), train_ids)
        ref_tr_ok = p4_tr_ok & q14_tr_ok
        if int(ref_tr_ok.sum()) < 100:
            log("stage6r_reflm", status="skipped-bad-train-reflm", ref_tr_ok=int(ref_tr_ok.sum()))
            return None
        X_p4_te, p4_ok = RWF.align_stat24(df_p4_te, test_ids)
        X_q14_te, q14_ok = RWF.align_stat24(df_q14_te, test_ids)
        ref_ok = p4_ok & q14_ok
        m_glm_te &= ref_ok
        m_pb115_te &= ref_ok
        m_kimi_te &= ref_ok
        if not (m_glm_te.any() or m_pb115_te.any() or m_kimi_te.any()):
            log("stage6r_reflm", status="skipped-no-aligned-reflm")
            return None

        blk_tr = RWF.build_live_pb115_blocks(X_p4_tr, X_q14_tr, X_pb115_tr, X_g37_tr, X_k_tr, pb_names, g37_names)
        blk_te = RWF.build_live_pb115_blocks(X_p4_te, X_q14_te, X_pb115_te, X_g37_te, X_k_te, pb_names, g37_names)
        folds_tr: tuple = ()
        m_kimi_tr_ok = m_kimi_tr & ref_tr_ok
        has_kimi_live = bool(m_kimi_tr_ok.sum() >= 30 and m_kimi_te.any())

        def _fit_eval_tiers(b_tr: dict[str, np.ndarray], b_te: dict[str, np.ndarray],
                            te_gate: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
            g_ok = np.ones(Nt, dtype=bool) if te_gate is None else np.asarray(te_gate, dtype=bool)
            m_pb_g = m_pb115_te & g_ok
            m_glm_g = m_glm_te & g_ok
            m_k_g = m_kimi_te & g_ok
            _, te_t2pb = RWF.fit_predict_18way_oof_and_test(b_tr["t2_pb115"], y, folds_tr, C, tr_mask=ref_tr_ok, X_te=b_te["t2_pb115"], te_mask=m_pb_g)
            _, te_t2g = RWF.fit_predict_18way_oof_and_test(b_tr["t2_g37"], y, folds_tr, C, tr_mask=ref_tr_ok, X_te=b_te["t2_g37"], te_mask=m_glm_g)
            te_t3k = te_t4kg = te_t4kpb = None
            te_k2 = te_k3 = te_k4 = np.zeros(Nt, dtype=np.float64)
            if has_kimi_live and m_k_g.any():
                _, te_t3k = RWF.fit_predict_18way_oof_and_test(b_tr["t3_k_ref2"], y, folds_tr, C, tr_mask=m_kimi_tr_ok, X_te=b_te["t3_k_ref2"], te_mask=m_k_g)
                _, te_t4kg = RWF.fit_predict_18way_oof_and_test(b_tr["t4_k_g37"], y, folds_tr, C, tr_mask=m_kimi_tr_ok, X_te=b_te["t4_k_g37"], te_mask=(m_k_g & m_glm_g))
                _, te_t4kpb = RWF.fit_predict_18way_oof_and_test(b_tr["t4_k_pb115"], y, folds_tr, C, tr_mask=m_kimi_tr_ok, X_te=b_te["t4_k_pb115"], te_mask=(m_k_g & m_pb_g))
                _, te_k2 = RWF.fit_predict_kimi_bin_llr(b_tr["t3_k_ref2"], y, folds_tr, tr_mask=m_kimi_tr_ok, X_te=b_te["t3_k_ref2"], te_mask=m_k_g, kimi_col=KIMI_COL)
                _, te_k3 = RWF.fit_predict_kimi_bin_llr(b_tr["t4_k_g37"], y, folds_tr, tr_mask=m_kimi_tr_ok, X_te=b_te["t4_k_g37"], te_mask=(m_k_g & m_glm_g), kimi_col=KIMI_COL)
                _, te_k4 = RWF.fit_predict_kimi_bin_llr(b_tr["t4_k_pb115"], y, folds_tr, tr_mask=m_kimi_tr_ok, X_te=b_te["t4_k_pb115"], te_mask=(m_k_g & m_pb_g), kimi_col=KIMI_COL)
            t_map = {1: te_t3k, 2: te_t2pb, 3: te_t4kg, 4: te_t4kpb, 5: te_t2g}
            d5 = np.zeros((Nt, C), dtype=np.float64)
            for tid, arr in t_map.items():
                if arr is None:
                    continue
                m = (tier_ids == tid) & g_ok
                if m.any():
                    d5[m] = (arr - arr.mean(axis=1, keepdims=True))[m]
            k_llr = (
                np.where(
                    m_k_g & m_pb_g, te_k4,
                    np.where(m_k_g & m_glm_g, te_k3, np.where(m_k_g, te_k2, 0.0)),
                )
                if (has_kimi_live and m_k_g.any()) else np.zeros(Nt, dtype=np.float64)
            )
            return d5, k_llr

        tier_ids = np.zeros(Nt, dtype=np.int64)
        tier_ids[m_glm_te] = 5
        if has_kimi_live:
            tier_ids[m_kimi_te] = 1
        tier_ids[m_pb115_te] = 2
        if has_kimi_live:
            tier_ids[m_kimi_te & m_glm_te] = 3
            tier_ids[m_kimi_te & m_pb115_te] = 4

        loo_min_cl = int(os.environ.get("NTLLM_REFLM_LOO_MIN_CL", "5"))
        use_loo_mask = np.zeros(Nt, dtype=bool)
        if loo_min_cl > 0:
            try:
                cl_mode_r = os.environ.get("NTLLM_BICL_CLUSTER_MODE", "hyb75_me").strip().lower()
                te_groups, te_csz = _v60_load_groups_and_sizes(groups_df, test_ids, prefer=cl_mode_r, test_csv=test_csv)
                use_loo_mask = (te_csz >= loo_min_cl) & ((tier_ids > 0) | (m_kimi_te if has_kimi_live else False))
            except Exception as exc_g:
                log("stage6r_reflm", status="warn-loo-group-load-failed-use-raw", err=repr(exc_g)[:120])
                te_groups = None
                use_loo_mask = np.zeros(Nt, dtype=bool)
        else:
            te_groups = None

        raw_gate = (~use_loo_mask) if use_loo_mask.any() else np.ones(Nt, dtype=bool)
        delta_5lm, kimi_llr = (
            _fit_eval_tiers(blk_tr, blk_te, te_gate=raw_gate)
            if raw_gate.any()
            else (np.zeros((Nt, C), dtype=np.float64), np.zeros(Nt, dtype=np.float64))
        )
        n_loo_applied = 0
        if use_loo_mask.any() and te_groups is not None:
            # Match train LOO peer density to VOI top-45% routing when oof_lp is available (exact v60.11 parity!)
            tr_pb_valid = ref_tr_ok.copy()
            if oof_lp is not None and len(oof_lp) == N_tr:
                p_oof_r = np.exp(to_logprobs(np.asarray(oof_lp, dtype=np.float64)))
                voi_sc = p_oof_r[:, 9] + p_oof_r[:, 10] + 0.25 * p_oof_r[:, 0]
                glm_tr_m = np.zeros(N_tr, dtype=bool)
                glm_tr_m[np.argsort(-voi_sc)[:int(round(0.45 * N_tr))]] = True
                tr_pb_valid = ref_tr_ok & glm_tr_m
            blk_tr_loo = RWF.build_live_pb115_loo_blocks(
                X_p4_tr, X_q14_tr, X_pb115_tr, X_g37_tr, X_k_tr, pb_names, g37_names, prompts,
                valid_pb=tr_pb_valid, valid_g37=tr_pb_valid, valid_kimi=m_kimi_tr_ok, base_blocks=blk_tr,
            )
            blk_te_loo = RWF.build_live_pb115_loo_blocks(
                X_p4_te, X_q14_te, X_pb115_te, X_g37_te, X_k_te, pb_names, g37_names, te_groups,
                valid_pb=m_pb115_te, valid_g37=m_glm_te, valid_kimi=m_kimi_te, base_blocks=blk_te,
            )
            d5_loo, kl_loo = _fit_eval_tiers(blk_tr_loo, blk_te_loo, te_gate=use_loo_mask)
            delta_5lm = np.where(use_loo_mask[:, None], d5_loo, delta_5lm)
            kimi_llr = np.where(use_loo_mask, kl_loo, kimi_llr)
            n_loo_applied = int(use_loo_mask.sum())

        valid_ref = (tier_ids > 0) | (m_kimi_te if has_kimi_live else False)
        log("stage6r_reflm", status="ok", m_glm=int(m_glm_te.sum()), m_pb115=int(m_pb115_te.sum()),
            m_kimi=int(m_kimi_te.sum() if has_kimi_live else 0),
            m_5lm=int((m_kimi_te & m_pb115_te).sum() if has_kimi_live else 0),
            valid_ref=int(valid_ref.sum()), loo_min_cl=loo_min_cl, n_loo_applied=n_loo_applied,
            remaining_s=round(remaining_s()))
        return {"delta_5lm": delta_5lm, "kimi_llr": kimi_llr, "valid_ref": valid_ref}
    except Exception as exc:
        log("stage6r_reflm", status="failed-skip", err=repr(exc)[:180])
        return None


def stage6v60_fuse(test_ids: list[str], v59_lp: np.ndarray, bicl_out: dict | None,
                   reflm_out: dict | None) -> np.ndarray:
    """Zero-class-bias reliability-gated residual fusion of v59 + Bi-Cluster + 5-LM Reference Waterfall.

    Uses actual reader-returned co-read fraction `multi_frac` (in [0, 1]) and completed-reader
    weight coverage `cov_q` (in (0, 1]) so partial reader failures or singleton/un-co-read texts
    smoothly fall back toward v59 rather than over-weighting degraded Bi-Cluster predictions.
    """
    if bicl_out is None and reflm_out is None:
        return v59_lp
    v59_c = to_logprobs(np.asarray(v59_lp, dtype=np.float64))
    v59_c = v59_c - v59_c.mean(axis=1, keepdims=True)
    if bicl_out is not None and bicl_out.get("is_own_only"):
        # Candidate B (100% Prize-Compliant Self-Trained): build v59 + 5-LM base, then stack
        # pure-cent Own Bi-Cluster with official 5-fold CV weights (0.853 base + 0.436 own_cent;
        # singletons fall back cleanly to 1.0 * base with zero singleton degradation).
        Z_base = v59_c.copy()
        mode = "v59+own_bicl"
        if reflm_out is not None:
            d5 = np.asarray(reflm_out["delta_5lm"], dtype=np.float64)
            kl = np.asarray(reflm_out["kimi_llr"], dtype=np.float64)
            Z_base = Z_base + 0.50 * d5
            Z_base[:, KIMI_COL] += 0.35 * kl
            mode = "v59+5lm+own_bicl_cent"
        ub = to_logprobs(Z_base)
        ub = ub - ub.mean(axis=1, keepdims=True)
        own_c = to_logprobs(np.asarray(bicl_out["lp"], dtype=np.float64))
        own_c = own_c - own_c.mean(axis=1, keepdims=True)
        sz = np.asarray(bicl_out["cluster_sz"], dtype=np.int64)
        a_multi = np.clip(
            np.asarray(bicl_out["multi_frac"] if "multi_frac" in bicl_out else (sz >= 2).astype(np.float64), dtype=np.float64),
            0.0, 1.0,
        )
        # 0-DOF Bessel small-cluster precision ramp capped at native k>=6 calibration point:
        # k=1->0, k=2->0.60, k=3->0.80, k=4->0.90, k=5->0.96, k>=6->1.000 (exact identity on full panels).
        if os.environ.get("NTLLM_OWN_SMALL_CL_RAMP", "1") == "1":
            g6 = np.minimum(1.0, 1.2 * np.maximum(sz - 1, 0).astype(np.float64) / np.maximum(sz, 1).astype(np.float64))
            a_multi = a_multi * g6
        cov_q = float(np.clip(bicl_out.get("cov_q", 1.0), 0.0, 1.0))
        cov_m = cov_q ** 0.35 if cov_q > 0.0 else 0.0
        w_base_own = float(os.environ.get("NTLLM_OWN_ONLY_BASE_W", "0.853"))
        w_own_cent = float(os.environ.get("NTLLM_OWN_ONLY_CENT_W", "0.436"))
        w_b_row = 1.0 - (1.0 - w_base_own) * a_multi
        w_o_row = (w_own_cent * cov_m) * a_multi
        out = to_logprobs(w_b_row[:, None] * ub + w_o_row[:, None] * own_c)
    elif bicl_out is not None:
        bi_c = to_logprobs(np.asarray(bicl_out["lp"], dtype=np.float64))
        bi_c = bi_c - bi_c.mean(axis=1, keepdims=True)
        sz = np.asarray(bicl_out["cluster_sz"], dtype=np.int64)
        a_multi = np.asarray(
            bicl_out["multi_frac"] if "multi_frac" in bicl_out else (sz >= 2).astype(np.float64),
            dtype=np.float64,
        )
        a_multi = np.clip(a_multi, 0.0, 1.0)
        cov_q = float(np.clip(bicl_out.get("cov_q", 1.0), 0.0, 1.0))
        cov_m = cov_q ** 0.35 if cov_q > 0.0 else 0.0
        w_bi = (1.0 - a_multi) * (0.21 * cov_q) + a_multi * (0.56 * cov_m)
        w_v59 = (0.96 + 0.01 * a_multi) - w_bi
        Z = w_v59[:, None] * v59_c + w_bi[:, None] * bi_c
        mode = "v59+bicl"
        if reflm_out is not None:
            d5 = np.asarray(reflm_out["delta_5lm"], dtype=np.float64)
            kl = np.asarray(reflm_out["kimi_llr"], dtype=np.float64)
            if "valid_ref" in reflm_out:
                has_ref = np.asarray(reflm_out["valid_ref"], dtype=bool)
            else:
                has_ref = (np.abs(d5).sum(axis=1) > 1e-9) | (np.abs(kl) > 1e-9)
            if has_ref.any():
                w_bi_r = (1.0 - a_multi) * (0.26 * cov_q) + a_multi * (0.62 * cov_m)
                w_v59_r = (0.94 - 0.02 * a_multi) - w_bi_r
                w_d5 = 0.14 + 0.11 * a_multi
                w_kl = 0.59 - 0.14 * a_multi
                Z_ref = w_v59_r[:, None] * v59_c + w_bi_r[:, None] * bi_c + w_d5[:, None] * d5
                Z_ref[:, KIMI_COL] += w_kl * kl
                Z = np.where(has_ref[:, None], Z_ref, Z)
                mode = "v59+bicl+5lm_resid"
        out = to_logprobs(Z)
        # Candidate A (v67): decoupled outer blend of self-trained Own Bi-Cluster onto v60
        # (exact match to audited 0.85 * v60 + 0.15 * own_cent, zero singleton degradation).
        if bicl_out.get("own_lp") is not None:
            w_own_final = float(np.clip(float(os.environ.get("NTLLM_BICL_OWN_FINAL_W", "0.15")), 0.0, 0.5))
            if w_own_final > 1e-6:
                v60_c = out - out.mean(axis=1, keepdims=True)
                own_c = to_logprobs(np.asarray(bicl_out["own_lp"], dtype=np.float64))
                own_c = own_c - own_c.mean(axis=1, keepdims=True)
                own_a_m = np.clip(
                    np.asarray(bicl_out.get("own_multi_frac", a_multi), dtype=np.float64), 0.0, 1.0,
                )
                if os.environ.get("NTLLM_OWN_SMALL_CL_RAMP", "1") == "1":
                    g6_own = np.minimum(
                        1.0,
                        1.2 * np.maximum(sz - 1, 0).astype(np.float64) / np.maximum(sz, 1).astype(np.float64),
                    )
                    own_a_m = own_a_m * g6_own
                own_cq = float(np.clip(bicl_out.get("own_cov_q", 1.0), 0.0, 1.0))
                w_own_eff = w_own_final * own_a_m * (own_cq ** 0.35 if own_cq > 0.0 else 0.0)
                out = to_logprobs((1.0 - w_own_eff)[:, None] * v60_c + w_own_eff[:, None] * own_c)
                mode = f"{mode}+own{int(round(w_own_final * 100))}"
    else:
        d5 = np.asarray(reflm_out["delta_5lm"], dtype=np.float64)
        kl = np.asarray(reflm_out["kimi_llr"], dtype=np.float64)
        Z = v59_c + 0.50 * d5
        Z[:, KIMI_COL] += 0.35 * kl
        out = to_logprobs(Z)
        mode = "v59+5lm"
    write_submission(test_ids, out, "stage6v60-fused")
    log("stage6v60", status="ok", mode=mode,
        cov_q=(round(float(bicl_out.get("cov_q", 1.0)), 4) if bicl_out else 0.0),
        remaining_s=round(remaining_s()))
    return out


def stage7_dp(F, groups_df, test_ids, test_lp, oof_lp=None, y=None,
              prompts=None, test_csv=None) -> np.ndarray:
    """Optional joint soft-collision EM DP decode (plain argmax by default).

    Opt-in only: the stage is skipped (``rho_d = 0``, plain argmax
    preserved) unless ``NTLLM_USE_SOFT_DP == "1"`` and the CV gate is
    enabled.  Cluster source is controlled by ``NTLLM_DP_CLUSTER_MODE``:
    ``hybrid_v2`` (frozen external V2 + P_perp + lexical blind clustering,
    with strict automatic fallback ``hybrid_v2 -> geom_tfidf -> unchanged unary``),
    ``geom_tfidf`` (zero-feedback geometric content TF-IDF with min-edge floor,
    decoupled from GPU group readers), or ``qwen`` (legacy ``groups_df['cluster_id']``).
    """
    use_soft = os.environ.get("NTLLM_USE_SOFT_DP", "0") == "1"
    cv_gate_env = os.environ.get("NTLLM_SOFT_DP_CV_GATE", "0") == "1"
    has_oof_gate = oof_lp is not None and y is not None and prompts is not None
    cv_gate = cv_gate_env or has_oof_gate
    if not use_soft or not cv_gate:
        log("stage7", status="skipped-soft-dp-disabled", use_soft=use_soft,
            cv_gate=cv_gate, rho_d=0.0)
        return test_lp
    try:
        rho_d_raw = os.environ.get("DP_RHO_D")
        rho_d = float(rho_d_raw) if rho_d_raw not in (None, "") else 1.0
        rho = float(os.environ.get("NTLLM_SOFT_DP_RHO")
                    or os.environ.get("DP_RHO") or "0.05")
        kappa = float(os.environ.get("NTLLM_SOFT_DP_KAPPA") or "400.0")
        min_group_size = int(os.environ.get("NTLLM_SOFT_DP_MIN_GROUP", "3"))
        dp_temp = float(os.environ.get("NTLLM_SOFT_DP_T", "1.0"))
        dp_lam = float(os.environ.get("NTLLM_SOFT_DP_LAM", "0.5"))
        lam_max_raw = os.environ.get("NTLLM_SOFT_DP_LAM_MAX", "")
        dp_lam_max = float(lam_max_raw) if lam_max_raw not in (None, "") else None
        cl_mode = os.environ.get("NTLLM_DP_CLUSTER_MODE", "geom_tfidf").strip().lower()
        cl_thr = float(os.environ.get("NTLLM_DP_CLUSTER_THR", "0.19"))
        cl_floor = float(os.environ.get("NTLLM_DP_CLUSTER_FLOOR", "0.11"))
        hyb_tau_avg = float(os.environ.get("NTLLM_HYBRID_TAU_AVG", "0.55"))
        hyb_tau_min = float(os.environ.get("NTLLM_HYBRID_TAU_MIN", "0.15"))
        hyb_pass2 = os.environ.get("NTLLM_HYBRID_PASS2", "0") == "1"
        stab_damp = os.environ.get("NTLLM_SOFT_DP_STAB_DAMP", "0") == "1"
    except Exception as exc:
        log("stage7", status="skipped-invalid-env", err=repr(exc)[:120])
        return test_lp
    if not (0.0 < rho_d <= 1.0) or not (0.0 <= rho <= 1.0) \
            or not np.isfinite(kappa) or kappa < 0 or min_group_size < 0 \
            or not (np.isfinite(dp_temp) and dp_temp > 0.0) \
            or not (np.isfinite(dp_lam) and 0.0 <= dp_lam <= 1.0) \
            or (dp_lam_max is not None and not (np.isfinite(dp_lam_max) and 0.0 <= dp_lam_max <= 1.0)):
        log("stage7", status="skipped-invalid-params", rho_d=rho_d,
            rho=rho, kappa=kappa, min_group_size=min_group_size,
            dp_temp=dp_temp, dp_lam=dp_lam, dp_lam_max=dp_lam_max)
        return test_lp
    if dp_lam == 0.0 and (dp_lam_max is None or dp_lam_max == 0.0):
        log("stage7", status="skipped-lam-zero")
        return test_lp
    if not has_time(120):
        log("stage7", status="skipped-low-time", remaining_s=round(remaining_s()))
        return test_lp

    rows_list: list[list[int]] | None = None
    group_col = cl_mode
    hyb_pass2_merges = 0
    group_stab: list[float] | None = None
    if cl_mode in ("hyb75_me", "hyb75", "soup50"):
        cand_order = (
            ("hyb75_me_groups.npy", "hyb75_groups.npy")
            if cl_mode == "hyb75_me" else
            ("hyb75_groups.npy", "hyb75_me_groups.npy", "soup50_groups.npy")
            if cl_mode == "hyb75" else
            ("soup50_groups.npy", "hyb75_me_groups.npy", "hyb75_groups.npy")
        )
        ids_sig_dp = _ids_sha256(test_ids)
        mp_dp = SCRATCH / "hyb75_groups.meta.json"
        meta_ok_dp = True
        if mp_dp.is_file():
            try:
                mj_dp = json.loads(mp_dp.read_text())
                meta_ok_dp = (int(mj_dp.get("n", -1)) == len(test_ids) and mj_dp.get("ids_sha256") == ids_sig_dp)
            except Exception:
                meta_ok_dp = False
        gp = next((SCRATCH / fn for fn in cand_order if (SCRATCH / fn).is_file()), None) if meta_ok_dp else None
        if gp is not None:
            try:
                g_arr = np.load(gp).astype(np.int64).ravel()
                if g_arr.size == len(test_ids):
                    buckets: dict[int, list[int]] = {}
                    for i_r, cid in enumerate(g_arr.tolist()):
                        buckets.setdefault(int(cid), []).append(i_r)
                    rows_list = list(buckets.values())
                    group_col = f"{gp.stem}"
            except Exception as exc:
                log("stage7", status="soup50-group-load-failed-fallback-hv2", err=repr(exc)[:120])
        if rows_list is None:
            cl_mode = "hybrid_v2"
    if cl_mode == "hybrid_v2":
        if test_csv is None:
            log("stage7", status="hybrid-v2-skipped-no-test-csv")
            return test_lp
        ordered_texts: list[str] | None = None
        try:
            t_df = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
            csv_ids = t_df["id"].astype(str).tolist()
            t_by_id = dict(zip(csv_ids, t_df["text"].fillna("").astype(str)))
            ordered_texts = [t_by_id.get(tid, "") for tid in test_ids]
            ids_aligned = (csv_ids == test_ids and len(set(test_ids)) == len(test_ids))
            emb_path = (SCRATCH / "qwen3_emb_test.npy") if ids_aligned else None
            if not ids_aligned:
                log("stage7_hybrid_v2", status="id-order-mismatch-fallback-geom-tfidf",
                    n_csv=len(csv_ids), n_test=len(test_ids))
            npz_path = _find_hybrid_v2_npz()
            hyb_info: dict = {}
            rows_list = _dp_hybrid_v2_clusters(
                ordered_texts, test_ids, emb_path, npz_path,
                tau_avg=hyb_tau_avg, tau_min=hyb_tau_min, cap=18,
                pass2=hyb_pass2, min_group_size=min_group_size,
                fallback_thr=cl_thr, fallback_floor=cl_floor,
                info=hyb_info,
            )
            if hyb_info.get("effective_mode") == "hybrid_v2":
                hyb_pass2_merges = int(hyb_info.get("pass2_merges", 0))
                if stab_damp:
                    raw_stab = hyb_info.get("stab_s_g")
                    if raw_stab is not None and len(raw_stab) == len(rows_list):
                        group_stab = raw_stab
                p2_tag = "+p2" if hyb_pass2 else ""
                group_col = f"hybrid_v2({hyb_tau_avg:.2f},{hyb_tau_min:.2f}{p2_tag})"
            else:
                group_col = f"hybrid_v2->geom_tfidf({cl_thr:.2f},{cl_floor:.2f})"
        except Exception as exc:
            log("stage7", status="hybrid-v2-failed-try-geom-tfidf", err=repr(exc)[:140])
            hyb_pass2_merges = 0
            group_stab = None
            try:
                if ordered_texts is None:
                    t_df = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
                    t_by_id = dict(zip(t_df["id"].astype(str), t_df["text"].fillna("").astype(str)))
                    ordered_texts = [t_by_id.get(tid, "") for tid in test_ids]
                rows_list = _dp_geom_content_clusters(
                    ordered_texts, cap=18, thr=cl_thr, floor=cl_floor)
                group_col = f"hybrid_v2->geom_tfidf({cl_thr:.2f},{cl_floor:.2f})"
            except Exception as exc2:
                log("stage7", status="geom-tfidf-fallback-failed-keep-unary",
                    err=repr(exc2)[:140])
                return test_lp
    elif cl_mode == "geom_tfidf" and test_csv is not None:
        try:
            t_df = pd.read_csv(test_csv, dtype={"id": str}, keep_default_na=False)
            t_by_id = dict(zip(t_df["id"].astype(str), t_df["text"].fillna("").astype(str)))
            ordered_texts = [t_by_id.get(tid, "") for tid in test_ids]
            rows_list = _dp_geom_content_clusters(
                ordered_texts, cap=18, thr=cl_thr, floor=cl_floor)
            group_col = f"geom_tfidf({cl_thr:.2f},{cl_floor:.2f})"
        except Exception as exc:
            log("stage7", status="geom-tfidf-failed-try-qwen", err=repr(exc)[:120])
            rows_list = None
    if rows_list is None:
        gcol = None
        if groups_df is not None:
            gcol = "cluster_id" if "cluster_id" in groups_df else \
                "group_id" if "group_id" in groups_df else None
        if groups_df is None or gcol is None:
            log("stage7", status="skipped", rho_d=rho_d,
                has_groups=groups_df is not None, remaining_s=round(remaining_s()))
            return test_lp
        gmap = dict(zip(groups_df["id"].astype(str), groups_df[gcol].astype(str)))
        if any(i not in gmap for i in test_ids):
            log("stage7", status="skipped-incomplete-groups"); return test_lp
        order: dict[str, list[int]] = {}
        for i, tid in enumerate(test_ids):
            order.setdefault(gmap[tid], []).append(i)
        rows_list = list(order.values())
        group_col = gcol
    dp_work_w = sum(1 << len(g) for g in rows_list if len(g) >= 3)
    est_dp_s = 60.0 + 35e-6 * dp_work_w
    log("stage7_budget", group_col=group_col, W=int(dp_work_w),
        estimated_dp_s=round(est_dp_s, 1), remaining_s=round(remaining_s()))
    # Respect explicit external CV validation (NTLLM_SOFT_DP_CV_GATE=1); run
    # the inline 32-chunk fallback gate ONLY when cv_gate_env was not set.
    if has_oof_gate and not cv_gate_env:
        if not _soft_dp_oof_gate(F, oof_lp, y, prompts, rho, kappa, rho_d,
                                 min_group_size=min_group_size,
                                 dp_temp=dp_temp, dp_lam=dp_lam,
                                 dp_lam_max=dp_lam_max):
            log("stage7", status="skipped-oof-gate-failed", rho_d=rho_d,
                rho=rho, kappa=kappa, dp_temp=dp_temp, dp_lam=dp_lam,
                dp_lam_max=dp_lam_max)
            return test_lp
    try:
        out = _apply_soft_dp_decode(
            F, test_lp, rows_list, rho, kappa, rho_d,
            min_group_size=min_group_size, dp_temp=dp_temp, dp_lam=dp_lam,
            dp_lam_max=dp_lam_max, group_stab=group_stab)
    except Exception as exc:
        log("stage7", status="skipped-decode-failed", err=repr(exc)[:140])
        return test_lp
    if out is None:
        log("stage7", status="skipped-soft-dp-failed-keep-unary",
            rho_d=rho_d, rho=rho, kappa=kappa)
        return test_lp
    write_submission(test_ids, out, "stage7-dp")
    ge3_rows = sum(len(r) for r in rows_list if len(r) >= min_group_size)
    ge3_cnt = sum(1 for r in rows_list if len(r) >= min_group_size)
    stab_active = bool(
        group_stab is not None
        and dp_lam_max is not None
        and float(dp_lam_max) > float(dp_lam)
    )
    mean_s_g = None
    if group_stab is not None:
        active_sg = [
            float(sg) for r, sg in zip(rows_list, group_stab)
            if len(r) >= min_group_size and np.isfinite(sg)
        ]
        if active_sg:
            mean_s_g = round(float(np.mean(active_sg)), 4)
    log("stage7", status="ok", rho_d=rho_d, rho=rho, kappa=kappa,
        min_group_size=min_group_size, dp_temp=dp_temp, dp_lam=dp_lam,
        dp_lam_max=dp_lam_max, group_col=group_col,
        pass2_merges=hyb_pass2_merges, stab_damp=stab_active,
        mean_s_g=mean_s_g, groups=len(rows_list),
        groups_ge3=ge3_cnt, rows_ge3=ge3_rows,
        max_group_size=max((len(r) for r in rows_list), default=0),
        W=int(dp_work_w), estimated_dp_s=round(est_dp_s, 1))
    return out

def _fast_commit_smoke(test_path, test_ids) -> None:
    """<30s preview smoke: log assets, verify imports, CNN loads, 3-row check."""
    assets = index_files()
    log("fast_commit", assets=len(assets), sample=[p.name for p in assets[:20]])
    try:
        hyb_p = _find_hybrid_v2_npz()
        ng_s1 = [str(p.parent.parent.name) for p in assets
                 if p.name == "adapter_and_head.safetensors" and p.parent.name == "stage1_best"]
        g4_12b = base_for(["gemma-4", "12b"], ["gemma4", "12b"], ["gemma", "12b"])
        emb8 = find_model_dir(["embedding", "8b"]) or find_model_dir(["embedding"])
        bnb_whls = [p.name for p in assets if p.name.startswith("bitsandbytes-") and p.name.endswith(".whl")]
        clms = [pk["tag"] for pk in _discover_clm_packages()]
        log("fast_commit", hybrid_v2_npz=bool(hyb_p), nextgen_s1=ng_s1,
            gemma4_12b_base=bool(g4_12b), emb8_base=bool(emb8),
            bnb_wheels=len(bnb_whls), clm_pkgs=clms,
            budget_h=round(HARD_BUDGET_S / 3600, 2),
            use_soup50=os.environ.get("NTLLM_USE_SOUP50_GROUPS", "0"),
            use_bicl=os.environ.get("NTLLM_USE_BICL", "0"),
            use_reflm=os.environ.get("NTLLM_USE_REF_LM_WATERFALL", "0"),
            dp_cluster_mode=os.environ.get("NTLLM_DP_CLUSTER_MODE", "geom_tfidf"),
            skip_q8=os.environ.get("NTLLM_SKIP_Q8_MIX", "0"),
            skip_pub_mb=os.environ.get("NTLLM_SKIP_PUB_MB", "0"),
            skip_atlas14=os.environ.get("NTLLM_SKIP_ATLAS14", "0"),
            force_direct_emb=os.environ.get("NTLLM_FORCE_DIRECT_EMB", "1"),
            glm_1pass=os.environ.get("NTLLM_GLM_JOINT_1PASS", "1"),
            kimi_pure_prio=os.environ.get("NTLLM_KIMI_PURE_PRIO", "1"),
            q38r_s2_max_rows=os.environ.get("NTLLM_Q38R_S2_MAX_ROWS", "0"),
            s3c_embed=os.environ.get("NTLLM_STAGE3C_EMBED_RESID", "0"),
            s3c_embed_src=os.environ.get("NTLLM_STAGE3C_EMBED_SOURCES", "gemma4"),
            s3c_lda_src=os.environ.get("NTLLM_STAGE3C_LDA_SOURCES", ""),
            s3c_lda_alpha=os.environ.get("NTLLM_STAGE3C_LDA_ALPHA", "0.50"),
            s3c_lda_fixk=os.environ.get("NTLLM_STAGE3C_LDA_FIXK", "1"),
            voi_routing=os.environ.get("NTLLM_VOI_ROUTING", "raw"),
            kimi_k2_fb=os.environ.get("NTLLM_KIMI_K2_FALLBACK", "0"),
            glm_pb37_fb=os.environ.get("NTLLM_GLM_PB37_FALLBACK", "0"))
        if os.environ.get("NTLLM_USE_BICL", "0") == "1" or os.environ.get("NTLLM_USE_SOUP50_GROUPS", "0") == "1":
            from ntllm import bicl_stage as _BS
            _bicl_mode = os.environ.get("NTLLM_BICL_MODE", "public").strip().lower()
            if _bicl_mode == "own":
                _want_r = list(_BS.OWN_READER_SPECS.keys())
            elif _bicl_mode == "all":
                _want_r = list(_BS.DEFAULT_READER_SPECS.keys()) + list(_BS.OWN_READER_SPECS.keys())
            else:
                _want_r = None
            _sp = _BS.discover_bicl_reader_specs(reader_names=_want_r, max_k=int(os.environ.get("NTLLM_BICL_MAX_K", "8")))
            _sa = _BS.find_input_file("adapter_model.safetensors", must_have=("prompt_emb_q8_soup50",))
            _sa_own = _BS.find_input_file("adapter_model.safetensors", must_have=("ntl-own-prompt-emb-q8",))
            _sib_sp = []
            try:
                from ntllm import sib_stage as _SS
                _sib_sp = [s["name"] for s in _SS.discover_sib_specs()]
            except Exception:
                pass
            log("fast_commit_v60", bicl_mode=_bicl_mode,
                own_emb_only=os.environ.get("NTLLM_OWN_EMB_ONLY", "0"),
                soup50_adapter=bool(_sa), own_emb_adapter=bool(_sa_own),
                bicl_readers=[s["name"] for s in _sp],
                use_sib=os.environ.get("NTLLM_USE_SIBLING_SPEC", "0"),
                sib_specialists=_sib_sp,
                ref_phi4_csv=bool(find_file("ref_train_phi4_192.csv")),
                ref_q14_csv=bool(find_file("ref_train_q14base_192.csv")),
                pb_train=bool(find_file("pb_train_int4_d9.parquet")),
                kimi_oof=bool(find_file("train_kimi_int3_oof.npz")))
    except Exception as exc:
        log("fast_commit", asset_probe_err=repr(exc)[:140])
    try:
        F = ntllm_imports(); log("fast_commit", imports="ok")
    except Exception as exc:
        log("fast_commit", imports="failed", err=repr(exc)[:160]); return
    for kind in ("cnn3", "cnn18"):
        fin = cnn_final(kind)
        if fin is None:
            log("fast_commit", cnn=kind, status="not-attached"); continue
        try:
            F["load_reader"](fin, device="cpu"); log("fast_commit", cnn=kind, status="loads-ok")
        except Exception as exc:
            log("fast_commit", cnn=kind, status="load-failed", err=repr(exc)[:120])
    mb = [p for p in assets if p.name == "oof_logits.npz" and "modernbert" in str(p).lower()]
    if not mb:
        log("fast_commit", smoke="uniform-no-modernbert"); return
    hf_base = mb[0].parent / "hf_base"
    if not ((hf_base / "config.json").exists() and (hf_base / "tokenizer.json").exists()):
        hf_base = find_model_dir(["modernbert"])
    ckpt = mb[0].parent / "full_best"; ckpt = ckpt if ckpt.exists() else mb[0].parent
    try:
        preview = pd.read_csv(test_path, dtype={"id": str}, keep_default_na=False).head(3)
        ppath = SCRATCH / "fast_preview.csv"; SCRATCH.mkdir(parents=True, exist_ok=True)
        preview.to_csv(ppath, index=False)
        cmd = [sys.executable, "-m", "ntllm.train_encoder_reader", "--infer-csv", str(ppath),
               "--ckpt", str(ckpt), "--infer-out", str(SCRATCH / "fast_mb_out"),
               "--dtype", "fp16", "--device", "cuda:0"]
        if hf_base: cmd += ["--base", str(hf_base)]
        src = find_ntllm_src()
        env = dict(os.environ)
        if src is not None:
            env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run(cmd, timeout=25, capture_output=True, text=True, env=env)
        log("fast_commit", smoke="modernbert-3rows", rc=r.returncode)
    except subprocess.TimeoutExpired:
        log("fast_commit", smoke="modernbert-timeout-25s")
    except Exception as exc:
        log("fast_commit", smoke="error", err=repr(exc)[:140])

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-csv", default=None)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--clm-worker-spec", default=None)
    ap.add_argument("--clm-worker-out", default=None)
    args = ap.parse_args(argv)
    if args.clm_worker_spec:
        if not args.clm_worker_out:
            raise ValueError("--clm-worker-spec requires --clm-worker-out")
        _run_clm_worker_from_spec(Path(args.clm_worker_spec), Path(args.clm_worker_out))
        return
    global WORK, SCRATCH, OUT_PATH
    if args.out_dir:
        WORK = Path(args.out_dir); SCRATCH = WORK / "_ntllm_scratch"
        OUT_PATH = WORK / "submission.parquet"
    train_path = Path(args.train_csv) if args.train_csv else \
        (find_file("train.csv") or Path("data/train.csv"))
    test_path = Path(args.test_csv) if args.test_csv else \
        (find_file("test.csv") or Path("data/test.csv"))
    train = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str, "model": str})
    test = pd.read_csv(test_path, dtype={"id": str})
    if not {"model", "prompt_id"} <= set(train.columns):
        raise ValueError("train.csv needs id,prompt_id,text,model")
    train_ids = train["id"].astype(str).tolist()
    test_ids = test["id"].astype(str).tolist()
    train_texts = train["text"].fillna("").astype(str).tolist()
    test_texts = test["text"].fillna("").astype(str).tolist()
    y = np.array([IDX[m] for m in train["model"].astype(str)], dtype=np.int64)
    prompts = train["prompt_id"].astype(str).to_numpy()
    log("start", train=len(train_ids), test=len(test_ids), budget_h=round(HARD_BUDGET_S / 3600, 2))
    write_submission(test_ids, np.zeros((len(test_ids), C)), "init-uniform")
    fast_commit = (len(test_ids) < 50 and os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is None and not os.environ.get("NTLLM_FORCE_FULL"))
    if fast_commit:
        _fast_commit_smoke(test_path, test_ids)
        write_submission(test_ids, np.zeros((len(test_ids), C)), "fast-commit")
        log("done", mode="fast-commit", remaining_s=round(remaining_s()))
        return
    try:
        F = ntllm_imports()
    except Exception as exc:
        log("imports", status="failed-keep-emergency", err=repr(exc)[:160])
        return
    groups_df = stage1_groups(test_path, test_ids) if has_time(120) else None
    resid_pairs: list[dict] = []
    embed_entries: list[dict] = []
    embed_resid_on = os.environ.get("NTLLM_STAGE3C_EMBED_RESID", "0").strip() == "1"
    lda_resid_on = bool(_lda_source_tokens())
    oof_d, test_d, run6a_lp, dual_d = stage2_readers(
        test_path, train_ids, test_ids, resid_sink=resid_pairs,
        embed_sink=(embed_entries if (embed_resid_on or lda_resid_on) else None))
    oof_lp, test_lp = stage3_simplex(F, oof_d, test_d, run6a_lp, y, prompts, test_ids)
    bicl_out = None
    reflm_out = None
    try:
        oof_lp, test_lp = stage3c_q38r4_residual(
            F, oof_d, test_d, oof_lp, test_lp, y, prompts, train_ids, test_ids,
            extra_pairs=resid_pairs, embed_entries=embed_entries)
        bicl_after_s4 = os.environ.get("NTLLM_BICL_AFTER_STAGE4", "1") == "1"
        if not bicl_after_s4:
            bicl_out = stage6b_run_bicl_early(test_path, test_ids, groups_df=groups_df, base_lp=test_lp)
        oof_lp, test_lp = stage3b_group_gate(F, dual_d, y, prompts, test_ids, oof_lp, test_lp)
        oof_lp, test_lp = stage_glm_and_kimi(F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        if bicl_after_s4:
            # v60.1 P0 fix: protect Stage-4 (+3.57 pp GLM/Flash/PB115/CNN18) FIRST, then run all 4 BiCL readers!
            bicl_out = stage6b_run_bicl_early(test_path, test_ids, groups_df=groups_df, base_lp=test_lp)
        # Clean pre-ATLAS base for the joint Stage-6/5b fusion; Stage 6
        # checkpoints its ATLAS-only submission first (budget-safe).
        joint_base_oof = None if oof_lp is None else np.asarray(oof_lp, dtype=np.float64).copy()
        joint_base_test = None if test_lp is None else np.asarray(test_lp, dtype=np.float64).copy()
        atlas_channels: dict = {}
        oof_lp, test_lp = stage6_atlas(
            F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp,
            channels_sink=atlas_channels)
        oof_lp, test_lp = stage5b_clm_traj(
            F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp,
            atlas_channels=atlas_channels,
            base_oof=joint_base_oof, base_test=joint_base_test)
        # Sanpier GPT4 1-DOF offset on the post-ATLAS/CLM base, immediately
        # before Stage-7 (after stage6_atlas; Stage-5b joint fusion above
        # must not overwrite it). Checkpointed inside the stage.
        oof_lp, test_lp = stage6s_sanpier_gpt4(
            F, train_path, test_path, train_ids, test_ids, y, prompts,
            oof_lp, test_lp)
        oof_lp, test_lp = stage6x_xfam(
            F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        oof_lp, test_lp = _apply_post_f2_len_temp(
            oof_lp, test_lp, train_texts, test_texts, y, prompts, test_ids=test_ids)
        oof_lp, test_lp = stage6xf_atlas18_prekimi(
            F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        oof_lp, test_lp = stage6k_kimi(
            F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        reflm_out = stage6r_ref_lm_waterfall(test_path, train_ids, test_ids, y, prompts, groups_df=groups_df, oof_lp=oof_lp)
    except Exception as exc:
        log("stages3c-6k", status="failed-keep-checkpoint", err=repr(exc)[:160])
    # v60 zero-bias cluster-size-aware fusion (runs even if an optional late stage errored!)
    if test_lp is not None and (bicl_out is not None or reflm_out is not None):
        try:
            test_lp = stage6v60_fuse(test_ids, test_lp, bicl_out, reflm_out)
        except Exception as exc:
            log("stage6v60", status="failed-keep-checkpoint", err=repr(exc)[:160])
    # Wave-4 opt-in target-grouped sibling specialists (Flash3 / GPT56, isolated per-specialist + strict Stage-7 DP budget guard!)
    dp_res_s = float(os.environ.get("NTLLM_DP_RESERVE_S", "1200"))
    if test_lp is not None and os.environ.get("NTLLM_USE_SIBLING_SPEC", "0") == "1" and has_time(dp_res_s + 300):
        try:
            from ntllm import sib_stage as SS
            sib_cl_mode = os.environ.get("NTLLM_SIB_CLUSTER_MODE", os.environ.get("NTLLM_BICL_CLUSTER_MODE", "hyb75_me")).strip().lower()
            sib_groups, _ = _v60_load_groups_and_sizes(groups_df, test_ids, prefer=sib_cl_mode, test_csv=test_path)
            sib_work = SCRATCH / "stage6s_sib"
            base_pre_sib = to_logprobs(test_lp)
            sib_cvx_raw = os.environ.get("NTLLM_SIB_CONVEX_ALPHA", "").strip()
            sib_cvx_def = float(sib_cvx_raw) if sib_cvx_raw != "" else None
            def _opt_float(key: str, default: float | None) -> float | None:
                v = os.environ.get(key, "").strip()
                return float(v) if v != "" else default
            # Flash3 family: run own Gemma-4-12B (`sib_flash3`) and opt-in public Phi-4 GemFlash (`sib_gemflash_pub`)
            # on the SAME frozen `base_pre_sib` routing, then write back jointly (preserving exact family mass!).
            flash_items = []
            flash_names = []
            for sname, env_g, env_a, env_m in (
                ("sib_flash3", "NTLLM_SIB_FLASH3_GAMMA", "NTLLM_SIB_FLASH3_ALPHA", "NTLLM_SIB_FLASH3_USE_MEM"),
                ("sib_gemflash_pub", "NTLLM_SIB_GEMFLASH_GAMMA", "NTLLM_SIB_GEMFLASH_ALPHA", "NTLLM_SIB_GEMFLASH_USE_MEM"),
            ):
                gamma_val = float(os.environ.get(env_g, "0.0"))
                if gamma_val <= 0.0 or not has_time(dp_res_s + 240):
                    continue
                cvx_s = _opt_float(env_a, sib_cvx_def)
                use_mem_s = os.environ.get(env_m, "0") == "1"
                try:
                    sout = SS.run_sibling_specialist(
                        sname, test_path, base_pre_sib, sib_groups, sib_work,
                        timeout_s=max(180.0, remaining_s() - dp_res_s),
                    )
                    if sout is not None:
                        sp_cfg = SS.SIBLING_SPECS[sname]
                        flash_items.append((sout, gamma_val, float(sp_cfg.get("twin_w", 0.15)), cvx_s, use_mem_s))
                        flash_names.append(f"{sname}:{gamma_val:.3f}")
                        log("stage6s_sib", specialist=sname, gamma=gamma_val, scored=int(sout["scored"].sum()),
                            convex_alpha=cvx_s, use_mem=use_mem_s, remaining_s=round(remaining_s()))
                except Exception as exc_s:
                    log("stage6s_sib", specialist=sname, status="failed-keep-prev", err=repr(exc_s)[:160])
            if flash_items:
                try:
                    f3_mass_thr = _opt_float("NTLLM_SIB_FLASH3_MASS_THR", None)
                    next_lp, n_wr = SS.apply_multi_sibling_writeback(
                        test_lp, flash_items, SS.SIBLING_SPECS["sib_flash3"]["full_cols"],
                        expected_ids=test_ids, write_mass_thr=f3_mass_thr, gate_lp=base_pre_sib,
                    )
                    if n_wr > 0:
                        test_lp = next_lp
                        write_submission(test_ids, test_lp, "stage6s-flash3")
                    log("stage6s_sib", family="flash3", specs=flash_names, written=n_wr,
                        mass_thr=f3_mass_thr, remaining_s=round(remaining_s()))
                except Exception as exc_f:
                    log("stage6s_sib", family="flash3", status="writeback-failed-keep-prev", err=repr(exc_f)[:160])

            # GPT56 family: own Phi-4 specialist (`sib_gpt56`)
            gpt_gamma = float(os.environ.get("NTLLM_SIB_GPT56_GAMMA", "0.0"))
            if gpt_gamma > 0.0 and has_time(dp_res_s + 240):
                gpt_cvx = _opt_float("NTLLM_SIB_GPT56_ALPHA", sib_cvx_def)
                gpt_mem = os.environ.get("NTLLM_SIB_GPT56_USE_MEM", "0") == "1"
                gpt_mass_thr = _opt_float("NTLLM_SIB_GPT56_MASS_THR", None)
                try:
                    sout = SS.run_sibling_specialist(
                        "sib_gpt56", test_path, base_pre_sib, sib_groups, sib_work,
                        timeout_s=max(180.0, remaining_s() - dp_res_s),
                    )
                    if sout is not None:
                        sp_cfg = SS.SIBLING_SPECS["sib_gpt56"]
                        next_lp, n_wr = SS.apply_sibling_writeback(
                            test_lp, sout, sp_cfg["full_cols"], gamma=gpt_gamma,
                            expected_ids=test_ids, twin_w=float(sp_cfg.get("twin_w", 0.15)),
                            convex_head_alpha=gpt_cvx, use_member_gate=gpt_mem,
                            write_mass_thr=gpt_mass_thr, gate_lp=base_pre_sib,
                        )
                        if n_wr > 0:
                            test_lp = next_lp
                            write_submission(test_ids, test_lp, "stage6s-sib_gpt56")
                        log("stage6s_sib", specialist="sib_gpt56", gamma=gpt_gamma, written=n_wr,
                            convex_alpha=gpt_cvx, use_mem=gpt_mem, mass_thr=gpt_mass_thr,
                            remaining_s=round(remaining_s()))
                except Exception as exc_s:
                    log("stage6s_sib", specialist="sib_gpt56", status="failed-keep-prev", err=repr(exc_s)[:160])
        except Exception as exc:
            log("stage6s_sib", status="failed-setup", err=repr(exc)[:160])
    # Isolated Stage-7 Soft-DP block: an unexpected error in any earlier stage
    # (3c..6k) can never prevent Stage-7 from decoding the last valid test_lp.
    if test_lp is not None:
        try:
            # Stage-7 Soft-DP uses its own decoupled zero-feedback clustering
            # (geom_tfidf by default) and never mutates GPU reader groups.
            test_lp = stage7_dp(F, groups_df, test_ids, test_lp,
                                oof_lp=oof_lp, y=y, prompts=prompts,
                                test_csv=test_path)
        except Exception as exc:
            log("stage7", status="failed-keep-checkpoint", err=repr(exc)[:160])
    df = pd.read_parquet(OUT_PATH)
    assert list(df.columns) == ["id", "model"]
    assert df["id"].astype(str).tolist() == test_ids
    assert df["model"].isin(LABELS).all() and not df.isna().any().any()
    log("done", remaining_s=round(remaining_s()))
if __name__ == "__main__":
    main()
