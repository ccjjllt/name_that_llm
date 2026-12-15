"""Anti-overfit Kaggle 2xT4 submission for Name That LLM (offline).

Every fit uses prompt-grouped OOF on train.csv only. Valid
submission.parquet is atomically checkpointed after every stage under a
7.8h hard budget, so timeouts never lose the submission.

Stage 1 inlines the exact capped agglomerative clustering and reads the
manifest from the ntl-native-q8-multidepth-fivefold dataset only.
Stage 2 runs the public LoRA readers, offline ModernBERT-large and any
attached Dec-2026 nextgen readers. Stage 4 uses only real public assets:
glm_stage.py/pbfeat.py with GLM-5.3 INT4, the ntl-segrun binary over the
Flash IQ3 segments, our cols4 cnn3/cnn18 trajectory readers, and the
optional Kimi INT3 stage with its layer-69 probe. Stage 6 is gated by
exact top-k=2 routing. Missing assets skip a stage (loud log).
"""
from __future__ import annotations

import argparse, json, os, re, shutil, struct, subprocess, sys, time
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

def log(tag: str, **kw) -> None:
    print(f"[{tag}] t={time.time()-T0:.0f}s "
          + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

def remaining_s() -> float:
    return HARD_BUDGET_S - (time.time() - T0)

def has_time(min_s: float) -> bool:
    return remaining_s() > min_s + RESERVE_S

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
    """config.json dir whose path contains every token (best match)."""
    best, best_n = None, -1
    for p in index_files():
        if p.name == "config.json":
            s = str(p.parent).lower()
            if all(t.lower() in s for t in tokens):
                n = sum(t.lower() in s for t in tokens)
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
        cands = [Path("src").resolve(), Path(__file__).resolve().parent.parent]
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
        apply_family_mass_preserving_offset, apply_hierarchical_cnn_gbw,
        apply_offset_stage, apply_simplex_global_temp, combine_three_branches,
        family_topk_mask, fit_family_mass_preserving_offset,
        fit_hierarchical_cnn_gbw, fit_offset_stage, fit_simplex_global_temp)
    from ntllm.trajectory_reader import (  # noqa: E402
        build_pair_channels, load_glm_cols4_tsv_pair, load_reader, predict_logprobs)
    from ntllm.injective_dp import em_injective_ba_decode  # noqa: E402
    return locals()

def prep_bnb() -> Path | None:
    """Install the offline bitsandbytes wheel; prepend to sys.path/PYTHONPATH."""
    global _BNB_DIR
    if _BNB_DIR is not None:
        return _BNB_DIR
    wheel = next((p for p in find_named("bitsandbytes", (".whl",))), None)
    if wheel is None:
        log("bnb", status="wheel-not-found"); return None
    target = kaggle_temp("py_bnb")
    if not (target / "bitsandbytes").exists():
        target.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                                "--target", str(target), str(wheel)],
                               capture_output=True, text=True, timeout=900)
            log("bnb", wheel=wheel.name, rc=r.returncode,
                tail=((r.stdout or "") + (r.stderr or "")).replace("\n", " ")[-160:])
        except Exception as exc:
            log("bnb", status="install-failed", err=repr(exc)[:140])
    if (target / "bitsandbytes").exists():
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
    with np.load(path, allow_pickle=False) as z:
        key = next((k for k in ("lp", "logprobs", "oof_logprobs", "logits",
                                "probs", "p", "scores") if k in z.files), None)
        if key is None:
            return None, None, None
        arr = np.asarray(z[key], dtype=np.float64)
        ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
        cols = None
        for k in ("labels", "classes", "label_names"):
            if k in z.files:
                cols = [str(x) for x in z[k].tolist()]; break
    return arr, ids, cols

def align_scores(path: Path | None, target_ids: list[str]) -> np.ndarray | None:
    """18-way log-probs permuted to LABELS and reordered to target_ids."""
    if path is None or not Path(path).exists():
        return None
    try:
        arr, ids, cols = load_raw(Path(path))
    except Exception as exc:
        log("align", file=Path(path).name, err=repr(exc)[:100]); return None
    if arr is None or arr.ndim != 2 or arr.shape[1] != C or \
            not np.isfinite(arr).all():
        return None
    if cols is not None and set(cols) == set(LABELS) and list(cols) != list(LABELS):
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

def stage1_groups(test_csv: Path, test_ids: list[str]) -> pd.DataFrame | None:
    """Exact qwen_groups.py run; inlined agglo; writes groups.json + mates.json."""
    cached = SCRATCH / "test_groups.csv"
    if cached.exists() and (WORK / "groups.json").exists() and (WORK / "mates.json").exists():
        try:
            g = pd.read_csv(cached, dtype={"id": str})
            if set(g["id"]) == set(test_ids): return g
        except Exception:
            pass
    script = find_file("qwen_groups.py")
    emb = find_model_dir(["embedding", "8b"]) or find_model_dir(["embedding"])
    manifest = find_manifest()  # ntl-native-q8-multidepth-fivefold only, never kimi-k3-int3-t4
    if script is None or emb is None or manifest is None:
        log("stage1", status="skipped-no-assets", script=bool(script), emb=bool(emb), manifest=bool(manifest)); return None
    SCRATCH.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    workdir = kaggle_temp("qgroups"); workdir.mkdir(parents=True, exist_ok=True)
    emb_out = workdir / "group_emb.npy"
    cmd = [sys.executable, "-u", str(script), "--base", str(emb),
           "--assets", str(manifest.parent), "--query", str(test_csv),
           "--out", str(emb_out), "--work", str(workdir)]
    if not run_cmd(cmd, [emb_out], cap_s=3600):
        log("stage1", status="skipped-run-failed"); return None
    E = np.load(emb_out).astype(np.float64)
    if E.ndim != 2 or E.shape[0] != len(test_ids):
        log("stage1", status="bad-emb-shape", shape=E.shape); return None
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    En = E / np.where(norms > 0, norms, 1.0)
    S = En @ En.T
    lab = _capped_agglo(S, cap=18, thr=0.7)
    clusters: dict[int, list[int]] = {}
    for i, v in enumerate(np.asarray(lab).tolist()):
        clusters.setdefault(int(v), []).append(i)
    cluster_list = sorted(clusters.values(), key=lambda g: g[0])
    # groups.json: similarity-sorted balanced <=4 chunks (clusters 2..18), singletons otherwise.
    chunks: list[list[int]] = []
    for cl in cluster_list:
        if 2 <= len(cl) <= 18:
            sub = S[np.ix_(cl, cl)]
            seed_pos = int(np.argmax(sub.mean(axis=1)))
            seed = cl[seed_pos]
            ordered = [seed] + sorted((j for j in cl if j != seed),
                                       key=lambda j: -float(S[seed, j]))
            chunks.extend(_balanced_chunks(ordered))
        else:
            chunks.extend([[i] for i in cl])
    (WORK / "groups.json").write_text(json.dumps(
        [[int(i) for i in ch] for ch in chunks]))
    # mates.json: per row, top-3 same-group integer row indices by descending cosine sim, reversed.
    mates: list[list[int]] = []
    for i in range(len(test_ids)):
        o = sorted((j for j in clusters[int(np.asarray(lab)[i])] if j != i),
                   key=lambda j: -float(S[i, j]))
        if 1 <= len(o) <= 17:
            mates.append([int(j) for j in o[:3]][::-1])
        else:
            mates.append([])
    (WORK / "mates.json").write_text(json.dumps(mates))
    rows = [{"id": test_ids[i], "group_id": f"g{ci}"} for ci, ch in enumerate(chunks) for i in ch]
    g = pd.DataFrame(rows, columns=["id", "group_id"])
    g.to_csv(cached, index=False)
    log("stage1", status="ok", clusters=len(cluster_list), chunks=len(chunks),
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

def infer_lora_one(name, script_name, state_name, base, test_csv, test_ids):
    """Exact: python -u <script> --one '<json>' <test_csv> 0 -> lp_{name}.npy."""
    script, state, args = find_file(script_name), find_file(state_name), reader_args_json(name)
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

def assemble_q27() -> Path | None:
    """Assemble 27B NF4 shards into /kaggle/temp/q27_nf4 (cached)."""
    dest = kaggle_temp("q27_nf4")
    if list(dest.glob("model-*.safetensors")) and (dest / "config.json").exists():
        return dest
    shard_dirs = sorted({p.parent for p in index_files() if p.name.startswith("model-") and p.suffix == ".safetensors"
                         and ("27b" in str(p).lower() or "nf4" in str(p).lower())}, key=str)
    config_dir = (find_model_dir(["qwen38", "27b", "nf4"])
                  or find_model_dir(["27b", "nf4"])
                  or next((d for d in shard_dirs if (d / "config.json").exists()),
                          shard_dirs[0] if shard_dirs else None))
    if not shard_dirs or config_dir is None:
        log("stage2", reader="q38r", status="no-nf4-shards"); return None
    try:
        from ntllm.infer_nextgen_reader import assemble_nf4_shard_dir
        dest.mkdir(parents=True, exist_ok=True)
        out = assemble_nf4_shard_dir(shard_dirs, config_dir, dest)
    except Exception as exc:
        log("stage2", reader="q38r", status="assemble-failed", err=repr(exc)[:160]); return None
    log("stage2", reader="q38r", assembled=str(out), shards=len(shard_dirs))
    return Path(out)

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
    cands = sorted([p for p in find_named(token) if "oof" in p.name.lower()],
                   key=lambda p: ("stage1" in p.name.lower(), p.name))
    for p in cands:
        lp = align_scores(p, train_ids)
        if lp is not None: return lp
    return None

def stage2_readers(test_csv, train_ids, test_ids):
    """Exact infer_lora{,5}/t6a readers + optional ModernBERT/Gemma-4."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    prep_bnb()  # before infer_lora5 / ModernBERT / Gemma (PYTHONPATH in run_cmd)
    oof_d, test_d = {}, {}
    for name, wfile, tokens, script, otok in READERS:
        if not has_time(120):
            log("stage2", status="budget-skip", reader=name); break
        oof = reader_oof(otok, train_ids)
        if oof is None:
            log("stage2", reader=name, status="no-full-oof"); continue
        lp = infer_lora_one(name, script, wfile, base_for(*tokens), test_csv, test_ids)
        if lp is not None:
            oof_d[name], test_d[name] = oof, lp
    if has_time(120):
        oof = reader_oof("q38r", train_ids)
        if oof is None:
            log("stage2", reader="q38r", status="no-full-oof")
        else:
            base = assemble_q27()
            lp = infer_lora_one("q38r", "infer_lora5.py", "q38r__full.pt",
                                base, test_csv, test_ids) if base else None
            if lp is not None:
                oof_d["q38r"], test_d["q38r"] = oof, lp
    mb = [p for p in index_files() if p.name == "oof_logits.npz"
          and "modernbert" in str(p).lower()]
    if mb and has_time(120):
        oof = align_scores(mb[0], train_ids)
        ckpt = mb[0].parent / "full_best"; ckpt = ckpt if ckpt.exists() else mb[0].parent
        hf_base = mb[0].parent / "hf_base"
        if not ((hf_base / "config.json").exists() and (hf_base / "tokenizer.json").exists()):
            hf_base = find_model_dir(["modernbert"])
        outd = SCRATCH / "modernbert_out"
        if oof is not None and not (outd / "logits.npz").exists():
            cmd = [sys.executable, "-m", "ntllm.train_encoder_reader", "--infer-csv", str(test_csv),
                   "--ckpt", str(ckpt), "--infer-out", str(outd), "--dtype", "fp16", "--device", "cuda:0"]
            if hf_base: cmd += ["--base", str(hf_base)]
            run_cmd(cmd, [outd / "logits.npz"], cap_s=3600)
        lp = align_scores(outd / "logits.npz", test_ids)
        if oof is not None and lp is not None:
            oof_d["modernbert"], test_d["modernbert"] = oof, lp
    # Any attached Dec-2026 nextgen readers: adapter paired with oof_logits.npz.
    nextgen: dict[str, tuple[Path, Path]] = {}
    for p in sorted((q for q in index_files() if q.name == "adapter_and_head.safetensors"), key=str):
        root = p.parent if (p.parent / "oof_logits.npz").exists() else \
            (p.parent.parent if (p.parent.parent / "oof_logits.npz").exists() else None)
        if root is None:
            continue
        key = re.sub(r"[^0-9A-Za-z]+", "_", root.name).strip("_") or "nextgen"
        nextgen.setdefault(key, (p.parent, root / "oof_logits.npz"))
    for key in sorted(nextgen):
        if not has_time(120):
            log("stage2", status="budget-skip", reader=key); break
        ckpt_dir, oof_path = nextgen[key]
        oof = align_scores(oof_path, train_ids)
        if oof is None:
            log("stage2", reader=key, status="no-full-oof"); continue
        name = f"nextgen_{key}"
        outd = SCRATCH / f"{name}_out"
        if not list(outd.glob("*.npz")):
            cmd = [sys.executable, "-m", "ntllm.infer_nextgen_reader", "--input", str(test_csv),
                   "--checkpoints", str(ckpt_dir), "--out-dir", str(outd), "--local-files-only",
                   "--deadline-s", str(max(60.0, remaining_s() - RESERVE_S))]
            run_cmd(cmd, [outd / "adapter_and_head.npz"], cap_s=5400)
        got = sorted(outd.glob("*.npz"))
        lp = align_scores(got[0], test_ids) if got else None
        if lp is not None:
            oof_d[name], test_d[name] = oof, lp
    run6a_lp = run_t6a(test_csv, test_ids) if has_time(120) else None
    log("stage2", readers=sorted(test_d), t6a=run6a_lp is not None)
    return oof_d, test_d, run6a_lp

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
    with np.load(fin.parent / "oof.npz", allow_pickle=False) as z:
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
    return np.flatnonzero(np.isin(np.argsort(-lp, 1)[:, :k], list(cols)).any(1))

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

def stage_glm_and_kimi(F, test_csv, train_ids, test_ids, y, prompts, oof_lp, test_lp):
    """Real public GLM INT4 + Flash IQ3 (pbfeat/CNN) and optional Kimi INT3."""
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
    segrun_src = find_file("ntl-segrun")
    int4_roots = sorted({p.parent for p in index_files()
                         if p.name == "layer_00.safetensors" and "int4" in str(p).lower()
                         and (p.parent / "tokenizer.json").exists()}, key=str)
    tokenizer_json = None
    for r in int4_roots:
        if "int4-g64-p1" in r.name:
            tokenizer_json = r / "tokenizer.json"; break
    if tokenizer_json is None and int4_roots:
        tokenizer_json = int4_roots[0] / "tokenizer.json"
    flash_segs = sorted([p for p in index_files()
                         if p.name.startswith("flash_iq3xxs-seg") and p.suffix == ".gguf"],
                        key=lambda p: (_seg_num(p), p.name))  # ASCENDING seg00..seg05
    kimi_attached = (find_file("kimi_stage.py") is not None
                     and any("kimi-k3-int3-t4" in str(p) for p in index_files()))
    missing = dict(glm_stage=bool(glm_stage), pbfeat=bool(pbfeat_path),
                   prefix=bool(glm_prefix), pb_train=bool(pb_train_path),
                   segrun=bool(segrun_src), int4_roots=len(int4_roots),
                   flash_segs=len(flash_segs), kimi=kimi_attached)
    if glm_stage is None or pbfeat_path is None or glm_prefix is None \
            or pb_train_path is None or segrun_src is None or not flash_segs \
            or tokenizer_json is None or not has_time(900):
        log("stage4", status="skipped-missing-assets", **missing); return cur_oof, cur_test
    # Candidate rows: topk=3 covering GLM cols + Fable; Kimi col too if attached.
    cand_cols = [IDX["glm-5.3"], IDX["glm-5.3-flash"], IDX["claude-fable-5"]]
    if kimi_attached:
        cand_cols.append(KIMI_COL)
    cand = _topk_rows(cur_test, cand_cols, k=3)
    priority = cur_test[:, cand_cols].max(axis=1)
    tok, est = None, {}
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_json))
    except Exception as exc:
        log("stage4", tokenizer=repr(exc)[:120])
    for i in cand.tolist():
        if tok is not None:
            est[i] = min(512, len(tok.encode(texts[i], add_special_tokens=False).ids))
        else:
            est[i] = max(1, min(512, len(texts[i]) // 4))
    order = sorted(cand.tolist(), key=lambda i: -float(priority[i]))
    selected, total = [], 0
    for i in order:
        if total + est[i] > 184_000:
            continue
        selected.append(i); total += est[i]
    selected.sort()
    if not selected:
        log("stage4", status="skipped-no-candidates", cand=len(cand)); return cur_oof, cur_test
    work4 = SCRATCH / "stage4_glm"; work4.mkdir(parents=True, exist_ok=True)
    try:
        pbfeat = _load_pbfeat(pbfeat_path)
    except Exception as exc:
        log("stage4", status="skipped-pbfeat-import", err=repr(exc)[:140]); return cur_oof, cur_test
    # a) GLM-5.3 INT4 via glm_stage.py --cols4
    texts_tsv = work4 / "texts.tsv"
    texts_tsv.write_text("".join(f"{i}\t{_escape_tsv(texts[i])}\n" for i in selected))
    glm_out = work4 / "glm_out.tsv"
    if not glm_out.exists():
        glm_bud = int(max(600.0, min(3600.0, remaining_s() - RESERVE_S - 1800.0)))
        cmd = [sys.executable, "-u", str(glm_stage), str(texts_tsv), str(glm_out),
               "--prefix", str(glm_prefix), "--cols4", "--max_tokens", "512",
               "--budget", str(glm_bud)]
        if not run_cmd(cmd, [glm_out], cap_s=glm_bud + 600):
            log("stage4", status="glm-stage-failed", rows=len(selected)); return cur_oof, cur_test
    sg: dict[int, np.ndarray] = {}
    for line in glm_out.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = pbfeat.parse_m2(line)
        except Exception:
            continue
        if isinstance(r, dict):
            for k2, v2 in r.items():
                sg[int(k2)] = np.asarray(v2, dtype=np.float64)
        elif isinstance(r, (tuple, list)) and len(r) == 2:
            sg[int(r[0])] = np.asarray(r[1], dtype=np.float64)
        else:
            try:
                sg[int(line.split("\t", 1)[0].split()[0])] = np.asarray(r, dtype=np.float64)
            except Exception:
                continue
    # Flash IQ3 via ntl-segrun over NTLK tokens, segments ASCENDING.
    prefix = list(map(int, glm_prefix.read_text().split()))
    seqs_ids = []
    for i in selected:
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
            cmd = [str(segrun), "run", "--model", str(seg), "--tokens", str(ctk),
                   "--threads", "4", "--seq-batch", str(seq_batch),
                   "--state-dtype", "bf16", "--pack", "--ubatch-div", "2",
                   *(["--split-mid"] if n_gpu >= 2 else []),
                   *(["--state-in", str(st_in)] if k > 0 else []),
                   "--out", str(out_path)]
            if run_cmd(cmd, [out_path], cap_s=3600, env_extra={"LD_LIBRARY_PATH": ld}):
                if k > 0 and st_in.exists():
                    st_in.unlink(missing_ok=True)
                break
            if seq_batch > 1:
                seq_batch //= 2; continue  # retry halved: 8 -> 4 -> 2 -> 1
            flash_ok = False; break
        if not flash_ok:
            break
    for _sp in st_paths:
        _sp.unlink(missing_ok=True)
    if not flash_ok or not sc_path.exists():
        log("stage4", status="flash-failed", segs=len(flash_segs)); return cur_oof, cur_test
    try:
        raw_sf = _read_ntlp(sc_path)
    except Exception as exc:
        log("stage4", status="bad-ntlp", err=repr(exc)[:120]); return cur_oof, cur_test
    sf = {selected[pos]: arr for pos, arr in raw_sf.items() if 0 <= pos < len(selected)}
    matched = [i for i in selected if i in sg and i in sf and len(sg[i]) == len(sf[i]) > 0]
    if not matched:
        log("stage4", status="skipped-no-matched", glm=len(sg), flash=len(sf)); return cur_oof, cur_test
    matched = sorted(matched)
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
        W_pb, pb_oof = F["fit_offset_stage"](cur_oof, Xtr, y, prompts,
                                             allowed_cols=GLM_COLS, lam=0.01)
        m = np.array(matched, dtype=np.int64)
        cur_test = cur_test.copy()
        cur_test[m] = F["apply_offset_stage"](cur_test[m], Xpb, W_pb)
        cur_oof = pb_oof
        write_submission(test_ids, cur_test, "stage4-pb115")
        log("stage4", status="pb115-ok", matched=len(matched))
    except Exception as exc:
        log("stage4", status="pb115-failed", err=repr(exc)[:160]); return cur_oof, cur_test
    # Bit-identical cols4 12-channel CNNs, trained layout (INT4=a, Flash=b).
    try:
        seqs_a = [_bin_top1(sg[i]) for i in matched]
        seqs_b = [_bin_top1(sf[i]) for i in matched]
        seqs, _names, _swap, _flip = F["build_pair_channels"](
            seqs_a, seqs_b, columns_a=("lp", "ent", "m2", "top1"),
            columns_b=("lp", "ent", "m2", "top1"))
        import torch
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        for kind, lams, pos in (("cnn3", (1e-3, float("inf"), float("inf")), 0),
                                ("cnn18", (1e-2, 1e-2, float("inf")), 1)):
            if not has_time(120):
                break
            fin = cnn_final(kind)
            coof = cnn_oof(kind, train_ids)
            if fin is None or coof is None:
                log("stage4", cnn=kind, status="skipped-no-assets"); continue
            model, _meta = F["load_reader"](fin, device=dev)
            lp_cnn = F["predict_logprobs"](model, seqs, mode="multiclass")
            ctest = expand_cnn3(lp_cnn) if kind == "cnn3" else to_logprobs(lp_cnn)
            beta, _boof = F["fit_hierarchical_cnn_gbw"](
                cur_oof if kind == "cnn3" else pb_oof, coof, y, prompts,
                family_cols=FAM_ALL, glm_cols=([9], [10]), lambdas=lams)
            assert float(beta[2]) == 0.0  # beta_W = 0 strictly
            bt = [0.0, 0.0, 0.0]; bt[pos] = float(beta[pos])
            bt_t = tuple(bt)
            cur_test = cur_test.copy()
            cur_test[m] = F["apply_hierarchical_cnn_gbw"](
                cur_test[m], ctest, bt_t, family_cols=FAM_ALL, glm_cols=([9], [10]))
            cur_oof = F["apply_hierarchical_cnn_gbw"](
                cur_oof, coof, bt_t, family_cols=FAM_ALL, glm_cols=([9], [10]))
            write_submission(test_ids, cur_test, f"stage4-cnn-{kind}")
            log("stage4", cnn=kind, beta=round(float(beta[pos]), 4), matched=len(matched))
    except Exception as exc:
        log("stage4", status="cnn-failed", err=repr(exc)[:160])

    # b) Kimi-K3 INT3 + layer-69 probe (optional, real public assets only).
    if kimi_attached and has_time(1200):
        try:
            kimi_stage = find_file("kimi_stage.py")
            kimi_prefix = find_file("kimi_prefix.txt")
            kprobe_path = find_file("kprobe_d9_69_c01.npz")
            fusion_path = find_file("kint3_fusion_d9i_top3_kp69.json")
            if kimi_stage is None or kimi_prefix is None or fusion_path is None:
                log("stage4", status="kimi-skipped-missing-assets")
            else:
                cand_k = _topk_rows(cur_test, [KIMI_COL], k=3).tolist()
                prio_k = {i: float(cur_test[i, KIMI_COL]) for i in cand_k}
                total_k, sel_k = 0, []
                for i in sorted(cand_k, key=lambda i: -prio_k[i]):
                    e = est.get(i, max(1, min(512, len(texts[i]) // 4)))
                    if total_k + e > 184_000:
                        continue
                    sel_k.append(i); total_k += e
                sel_k.sort()
                if sel_k:
                    ktexts = work4 / "kimi_texts.tsv"
                    ktexts.write_text("".join(f"{i}\t{_escape_tsv(texts[i])}\n" for i in sel_k))
                    kout = work4 / "kimi_out.tsv"
                    if not kout.exists():
                        kimi_bud = int(max(600.0, min(3600.0, remaining_s() - RESERVE_S - 1200.0)))
                        cmd = [sys.executable, "-u", str(kimi_stage), str(ktexts), str(kout),
                               "--prefix", str(kimi_prefix), "--pool_layers", "69",
                               "--max_tokens", "512", "--budget", str(kimi_bud)]
                        run_cmd(cmd, [kout], cap_s=kimi_bud + 600)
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
                    both = [i for i in sel_k if i in kimi_lp and i in sg]
                    cfg = json.loads(fusion_path.read_text())
                    tail_from = int(cfg.get("tail_from", 16))
                    mean4 = np.asarray(cfg.get("mean", np.zeros(4)), dtype=np.float64)
                    scale4 = np.asarray(cfg.get("scale", np.ones(4)), dtype=np.float64)
                    W_mat = np.asarray(cfg.get("W"), dtype=np.float64) if "W" in cfg else None
                    rows_aff = []
                    def _tail_mean(v: np.ndarray, k0: int) -> float:
                        return float(v[k0:].mean()) if len(v) > k0 else float(v.mean())
                    if both and W_mat is not None and W_mat.shape == (4, C):
                        Xk = np.array([[float(kimi_lp[i].mean()),
                                        _tail_mean(kimi_lp[i], tail_from),
                                        float(sg[i][:, 0].mean()),
                                        _tail_mean(sg[i][:, 0], tail_from)] for i in both])
                        Zk = (Xk - mean4) / np.where(scale4 == 0, 1.0, scale4)
                        shift = (Zk @ W_mat)[:, KIMI_COL]
                        cur_test = cur_test.copy()
                        cur_test[np.array(both, dtype=np.int64), KIMI_COL] += shift
                        rows_aff.extend(both)
                    pooled_path = work4 / "pooled.npz"
                    if pooled_path.exists() and kprobe_path is not None:
                        with np.load(pooled_path, allow_pickle=False) as zp:
                            pool = np.asarray(zp["pool_69"], dtype=np.float64) \
                                if "pool_69" in zp.files else None
                            prows = np.asarray(zp["rows"], dtype=np.int64) \
                                if "rows" in zp.files else np.array(sel_k, dtype=np.int64)
                        if pool is not None and len(prows) == pool.shape[0] and pool.shape[0] > 0:
                            with np.load(kprobe_path, allow_pickle=False) as zk:
                                if {"mu", "sd", "pmean", "comps", "coef", "icpt"} <= set(zk.files):
                                    std_z = (pool - zk["mu"]) / zk["sd"]
                                    low = (std_z - zk["pmean"]) @ zk["comps"].T
                                    plogits = low @ zk["coef"].T + zk["icpt"]
                                    plogits = plogits - plogits.mean(axis=1, keepdims=True)
                                    if plogits.shape == (len(prows), C) and np.isfinite(plogits).all():
                                        cur_test = cur_test.copy()
                                        cur_test[prows] += 0.10 * plogits
                                        rows_aff.extend(prows.tolist())
                    if rows_aff:
                        uniq = np.array(sorted(set(rows_aff)), dtype=np.int64)
                        cur_test[uniq] = to_logprobs(cur_test[uniq])
                        write_submission(test_ids, cur_test, "stage4-kimi")
                        log("stage4", status="kimi-ok", rows=int(uniq.size))
        except Exception as exc:
            log("stage4", status="kimi-failed", err=repr(exc)[:160])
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

def _atlas_train_delta(train_ids) -> np.ndarray | None:
    """Centered (N,18) train delta from attached train_atl*_oof.npz experts."""
    deltas = []
    for fname in ("train_atl8_oof.npz", "train_atl14_oof.npz"):
        path = find_file(fname)
        if path is None:
            continue
        try:
            with np.load(path, allow_pickle=False) as z:
                ids = [str(x) for x in z["ids"].tolist()] if "ids" in z.files else None
                pos = {v: i for i, v in enumerate(ids)} if ids else None
                if pos is not None and any(t not in pos for t in train_ids):
                    continue
                delta = np.zeros((len(train_ids), C))
                for fam, key in (("Claude", "claude"), ("Gemini", "gemini"), ("GPT", "gpt")):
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
                    delta[:, cols] = arr - arr.mean(axis=1, keepdims=True)
                deltas.append(delta)
        except Exception as exc:
            log("stage6", file=fname, err=repr(exc)[:120])
    if not deltas:
        return None
    return np.mean(deltas, axis=0) if len(deltas) > 1 else deltas[0]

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

def stage6_atlas(F, test_csv, train_ids, test_ids, y, prompts, oof_lp, test_lp):
    """ATLAS experts routed by exact topk=2; OOF family-mass fit or JSON fallback."""
    if not has_time(240) or test_lp is None:
        log("stage6", status="skipped"); return oof_lp, test_lp
    script = find_file("atlas_member2.py")
    w8, w14 = find_file("atl8_stage1.safetensors"), find_file("atl14_stage1.safetensors")
    base8 = base_for(["8b-base"], ["qwen-3", "8b"], ["8b"])
    base14 = base_for(["14b-base"], ["qwen-3", "14b"], ["14b"])
    if script is None or w8 is None or w14 is None or base8 is None or base14 is None:
        log("stage6", status="skipped-missing-assets", script=bool(script), w8=bool(w8), w14=bool(w14), base8=bool(base8), base14=bool(base14))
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
    if not (og.exists() and oc.exists()) and has_time(120):
        bud = int(max(120.0, remaining_s() - RESERVE_S - 600))
        cmd = [py, "-u", str(script), str(test_csv), str(base8), str(w8),
               "--budget", str(bud), "--bs", "16", "--lchunk", "32",
               "--job", f"{rg}:11,12,13,14,15:{og}",
               "--job", f"{rc}:0,1,2,3,4:{oc}"]
        run_cmd(cmd, [og, oc], cap_s=bud + 300)
    if not (om.exists() and og2.exists() and oc2.exists()) and has_time(120):
        bud = int(max(120.0, remaining_s() - RESERVE_S - 300))
        cmd = [py, "-u", str(script), str(test_csv), str(base14), str(w14),
               "--budget", str(bud), "--emb_cpu", "--bs", "8", "--lchunk", "16",
               "--job", f"{rm}:5,6,7,8:{om}",
               "--job", f"{rg}:11,12,13,14,15:{og2}",
               "--job", f"{rc}:0,1,2,3,4:{oc2}"]
        run_cmd(cmd, [om, og2, oc2], cap_s=bud + 300)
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
            delta[np.ix_(rows, cols)] += block
            counts[np.ix_(rows, cols)] += 1.0
        delta = np.where(counts > 0, delta / np.maximum(counts, 1.0), 0.0)
        return _center_family_delta(delta, counts), counts
    delta8, counts8 = _collect([(rows_g, og, FAM_ATLAS["GPT"]), (rows_c, oc, FAM_ATLAS["Claude"])])
    delta14, counts14 = _collect([(rows_m, om, FAM_ATLAS["Gemini"]),
                                  (rows_g, og2, FAM_ATLAS["GPT"]), (rows_c, oc2, FAM_ATLAS["Claude"])])
    if not ((counts8 > 0).any() or (counts14 > 0).any()):
        log("stage6", status="skipped-no-outputs"); return oof_lp, test_lp
    # Averaged centered test delta (8B+14B where available), like train averaging.
    both = (counts8 > 0) & (counts14 > 0)
    delta_test = np.where(both, 0.5 * (delta8 + delta14), np.where(counts8 > 0, delta8, delta14))
    gate = np.isin(np.argsort(-test_lp, 1)[:, :2],
                   [c for cols in FAM_ATLAS.values() for c in cols]).any(1)
    delta_train = _atlas_train_delta(train_ids)
    if delta_train is not None and oof_lp is not None:
        # Exact topk=2 family mask applied to train and test deltas.
        fam_mask_train = F["family_topk_mask"](oof_lp, FAM_ATLAS, k=2)
        fam_mask_test = F["family_topk_mask"](test_lp, FAM_ATLAS, k=2)
        dtr = delta_train.copy(); dte = delta_test.copy()
        for fi, cols in enumerate(FAM_ATLAS.values()):
            dtr[np.ix_(~fam_mask_train[:, fi], cols)] = 0.0
            dte[np.ix_(~fam_mask_test[:, fi], cols)] = 0.0
        betas, _oof6 = F["fit_family_mass_preserving_offset"](
            oof_lp, dtr, y, prompts, family_cols=FAM_ATLAS, l2=10.0)
        cand = F["apply_family_mass_preserving_offset"](test_lp, dte, betas, FAM_ATLAS)
        out = to_logprobs(np.where(gate[:, None], cand, test_lp))
        write_submission(test_ids, out, "stage6-atlas")
        log("stage6", status="ok-oof", gated=int(gate.sum()),
            rows_g=len(rows_g), rows_c=len(rows_c), rows_m=len(rows_m))
        return oof_lp, out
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

def stage7_dp(F, groups_df, test_ids, test_lp) -> np.ndarray:
    """Optional EM injective DP q/pi decode (kappa=1000; rho_d=0 default)."""
    rho_d = float(os.environ.get("DP_RHO_D", "0.0") or 0.0)
    if rho_d <= 0 or groups_df is None or "group_id" not in groups_df \
            or not has_time(600):
        log("stage7", status="skipped", rho_d=rho_d); return test_lp
    gmap = dict(zip(groups_df["id"].astype(str), groups_df["group_id"].astype(str)))
    if any(i not in gmap for i in test_ids):
        log("stage7", status="skipped-incomplete-groups"); return test_lp
    order: dict[str, list[int]] = {}
    for i, tid in enumerate(test_ids):
        order.setdefault(gmap[tid], []).append(i)
    probs = np.exp(test_lp)
    for gid, rows in order.items():
        if len(rows) > C or not has_time(120):
            continue
        try:
            res = F["em_injective_ba_decode"]([test_lp[rows]], kappa=1000.0)
            ba = res["ba_probs"][0] if isinstance(res["ba_probs"], list) else res["ba_probs"]
            probs[rows] = F["combine_three_branches"](probs[rows], probs[rows], np.asarray(ba, np.float64), 0.0, rho_d)
        except Exception as exc:
            log("stage7", group=gid, err=repr(exc)[:100])
    out = to_logprobs(np.log(np.clip(probs, 1e-300, None)))
    write_submission(test_ids, out, "stage7-dp")
    log("stage7", status="ok", rho_d=rho_d)
    return out

def _fast_commit_smoke(test_path, test_ids) -> None:
    """<30s preview smoke: log assets, verify imports, CNN loads, 3-row check."""
    assets = index_files()
    log("fast_commit", assets=len(assets), sample=[p.name for p in assets[:20]])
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
    args = ap.parse_args(argv)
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
    oof_d, test_d, run6a_lp = stage2_readers(test_path, train_ids, test_ids)
    oof_lp, test_lp = stage3_simplex(F, oof_d, test_d, run6a_lp, y, prompts, test_ids)
    try:
        oof_lp, test_lp = stage_glm_and_kimi(F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        oof_lp, test_lp = stage6_atlas(F, test_path, train_ids, test_ids, y, prompts, oof_lp, test_lp)
        if test_lp is not None:
            test_lp = stage7_dp(F, groups_df, test_ids, test_lp)
    except Exception as exc:
        log("stages4-7", status="failed-keep-checkpoint", err=repr(exc)[:160])
    df = pd.read_parquet(OUT_PATH)
    assert list(df.columns) == ["id", "model"]
    assert df["id"].astype(str).tolist() == test_ids
    assert df["model"].isin(LABELS).all() and not df.isna().any().any()
    log("done", remaining_s=round(remaining_s()))
if __name__ == "__main__":
    main()
