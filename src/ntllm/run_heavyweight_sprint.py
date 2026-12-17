"""Dec-2026 heavyweight championship sprint orchestrator (Colab GPU).

Runs the seven heavyweight stages sequentially (or one at a time) with
GPU-adaptive sizing and continuous private-Kaggle checkpoint backup:

    python -m ntllm.run_heavyweight_sprint --stage gemma4
    python -m ntllm.run_heavyweight_sprint --stage all --resume

Stages: ``atlas``, ``gemma4``, ``qwen27b``, ``q14group``, ``clm_gemini``,
``clm_claude``, ``clm_gpt`` (``all`` = atlas + the other six, in this order).

GPU sizing comes from ``torch.cuda.get_device_properties(0).total_memory``:
>= 70 GiB (A100-80GB / H100 / G4) uses full BF16 weights for 12B/14B/8B-CLM
(27B stays NF4) with large token budgets; smaller cards (L4-24GB / A100-40GB)
switch the 8B-14B backbones to NF4 with conservative budgets.

Checkpoint sync: while a stage runs, a daemon thread copies the newest
``latest/`` checkpoint (``adapter_and_head.safetensors`` for NextGen readers,
``clm_adapter.safetensors`` for Family CLMs) into ``<pkg>/latest_backup/``
whenever its mtime advances, then versions the private Kaggle dataset
``<owner>/<slug>`` (``kaggle datasets version ... || create ...``, zip mode).

Resume semantics (never re-do finished work):
  * Finished sub-stages are detected from best-checkpoint markers / OOF
    artifacts, locally first, then by downloading the existing Kaggle
    dataset at stage start; those sub-stages are skipped.
  * ``--resume`` additionally continues an interrupted sub-stage from
    ``latest_backup`` (``resume.pt`` for NextGen, latest CLM adapter via
    ``--init-from``) instead of restarting it.
  * ``--fresh`` ignores Kaggle state entirely (escape hatch).

Credentials: ``KAGGLE_API_TOKEN`` is read from the environment (or an
existing ``access_token`` file) and never printed or placed on a command
line. All training commands use absolute paths; child processes inherit a
``PYTHONPATH`` that includes this package's ``src/`` tree, so the module
also runs in a bare Colab checkout without installation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

STAGES = ("atlas", "gemma4", "qwen27b", "q14group",
          "clm_gemini", "clm_gpt", "clm_claude")
EXTRA_STAGES = ("harrier27b", "qwen3emb8b", "gemma4e4b")
ALL_STAGE_CHOICES = (*STAGES, *EXTRA_STAGES)
LARGE_VRAM_BYTES = 70 * 1024**3
UPLOAD_TIMEOUT_S = 1800
# NextGen v27 / Family-CLM defaults (CLI > env > these profile defaults).
DEFAULT_CLM_BASE = "Qwen/Qwen3-8B-Base"
CLM_EXT_TRAJ_ROWS_SMALL = 4000   # <70 GiB GPUs still pretrain the traj CNN
CLM_EXT_TRAJ_ROWS_LARGE = 12000  # >=70 GiB GPUs
S1_EPOCHS_LARGE = 2
S1_EPOCHS_SMALL = 1
S1_LR_DEFAULT = 1e-4
HEAD_TYPE_DEFAULT = "per_layer_v2"
EFFECTIVE_BS_DEFAULT = 16
BOUNDARY_TOKENS_DEFAULT = 1
FREEZE_S15_DEFAULT = True
SRC_DIR = Path(__file__).resolve().parents[1]  # .../src
REPO_ROOT = SRC_DIR.parent

# ATLAS family columns in alphabetical 18-label order (train_nextgen LABELS):
# Claude 0-4, Gemini 5-8, GLM 9-10, GPT 11-15, Kimi 16, Qwen 17.
ATLAS_FAMILIES = (("gpt", "11,12,13,14,15"),
                  ("claude", "0,1,2,3,4"),
                  ("gemini", "5,6,7,8"))
ATLAS_PIPELINE_CODE = "siddhantrajhans/name-that-llm-pipeline-code"
ATLAS_PIPELINE_WEIGHTS = "siddhantrajhans/name-that-llm-pipeline-weights"
ATLAS_BASES = (("atl8", "Qwen/Qwen3-8B-Base", "atl8_stage1.safetensors",
                ("--bs", "16", "--lchunk", "32")),
               ("atl14", "Qwen/Qwen3-14B-Base", "atl14_stage1.safetensors",
                ("--emb_cpu", "--bs", "8", "--lchunk", "16")))
D1_BALANCED_CANDIDATES = ("d1_v3_balanced_180k.parquet", "d1_v2_balanced_144k.parquet")
PANELS_CANDIDATES = ("panels_v3_ge4.parquet", "panels_v2_ge4.parquet")
FAMILY_BY_STAGE = {
    "clm_gemini": ("gemini", ("family_gemini4_v3.parquet", "family_gemini4_v2.parquet")),
    "clm_claude": ("claude", ("family_claude5_v3.parquet", "family_claude5_v2.parquet")),
    "clm_gpt": ("gpt", ("family_gpt5_v3.parquet", "family_gpt5_v2.parquet")),
}
FAMILY_HARD_PAIRS = {
    "gemini": "gemini-3.7-flash:gemini-3.8-flash:1.0,gemini-3.6-flash:gemini-3.7-flash:0.7,gemini-3.6-flash:gemini-3.8-flash:0.6",
    "gpt": "gpt-5.6-sol:gpt-5.6-terra:1.0,gpt-5.6-luna:gpt-5.6-sol:0.9,gpt-5.6-luna:gpt-5.6-terra:0.7,gpt-5.5:gpt-5.6-terra:0.7,gpt-5.5:gpt-5.6-luna:0.6",
    "claude": "claude-fable-5:claude-opus-4-8:1.0,claude-opus-4-8:claude-sonnet-5:0.8,claude-opus-4-6:claude-opus-5:0.7,claude-fable-5:claude-sonnet-5:0.7",
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [sprint] {message}", flush=True)


# ---------------------------------------------------------------------------
# Env/CLI override resolution (explicit CLI > env var > profile/spec default;
# an env var explicitly set to "0" is honoured, never treated as unset)
# ---------------------------------------------------------------------------

_FALSE_TOKENS = ("0", "false", "no", "off")
_TRUE_TOKENS = ("1", "true", "yes", "on")


def _env_present(name: str) -> bool:
    return os.environ.get(name) is not None and os.environ.get(name) != ""


def _env_int(name: str) -> int | None:
    if not _env_present(name):
        return None
    return int(str(os.environ[name]).strip())


def _env_float(name: str) -> float | None:
    if not _env_present(name):
        return None
    return float(str(os.environ[name]).strip())


def _env_str(name: str) -> str | None:
    if not _env_present(name):
        return None
    return str(os.environ[name]).strip() or None


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name)
    if raw is None:
        return bool(default)
    token = raw.strip().lower()
    if token in _FALSE_TOKENS:
        return False
    if token in _TRUE_TOKENS:
        return True
    return bool(default)


def freeze_s15_enabled(ctx=None) -> bool:
    """Stage-1.5 backbone freeze: ON by default; only an explicit
    ``NTLLM_FREEZE_S15`` of 0/false/no/off (or ``--no-freeze-s15``,
    already folded into ``ctx.freeze_s15``) turns it off."""
    if _env_present("NTLLM_FREEZE_S15"):
        return _parse_env_bool("NTLLM_FREEZE_S15", FREEZE_S15_DEFAULT)
    ctx_value = getattr(ctx, "freeze_s15", None) if ctx is not None else None
    if ctx_value is not None:
        return bool(ctx_value)
    return FREEZE_S15_DEFAULT


def _profile_s1_epochs(profile) -> int:
    value = getattr(profile, "s1_epochs", None)
    if value is not None:
        return int(value)
    return S1_EPOCHS_LARGE if getattr(profile, "large", False) else S1_EPOCHS_SMALL


def _clm_base_for(ctx=None) -> str:
    """Family-CLM backbone: ``NTLLM_CLM_BASE`` env at run time wins, else
    the context value (CLI/env resolved at construction), else default."""
    env_val = _env_str("NTLLM_CLM_BASE")
    if env_val:
        return env_val
    ctx_value = getattr(ctx, "clm_base", None) if ctx is not None else None
    return str(ctx_value) if ctx_value else DEFAULT_CLM_BASE


def _parse_pool_fractions(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        if not parts:
            return None
        return tuple(float(p) for p in parts)
    fracs = tuple(float(f) for f in value)
    return fracs or None


def _format_pool_fractions(fracs) -> str:
    parsed = _parse_pool_fractions(fracs)
    if not parsed:
        return ""
    return ",".join(str(float(f)) for f in parsed)


def resolve_clm_ext_traj_rows(profile, cli_value=-1) -> int:
    """External traj rows for the Trajectory CNN.

    Precedence: explicit CLI value (including ``0``) > ``NTLLM_CLM_EXT_TRAJ_ROWS``
    (including ``"0"``) > GPU profile default (4000 on <70 GiB, 12000 on
    >=70 GiB). The historical ``-1`` CLI sentinel means "unset"."""
    if cli_value is not None and int(cli_value) >= 0:
        return int(cli_value)
    env_val = _env_int("NTLLM_CLM_EXT_TRAJ_ROWS")
    if env_val is not None:
        return int(env_val)
    profile_val = getattr(profile, "clm_ext_traj_rows", None)
    if profile_val is not None:
        return int(profile_val)
    return CLM_EXT_TRAJ_ROWS_LARGE if getattr(profile, "large", False) \
        else CLM_EXT_TRAJ_ROWS_SMALL


def _ctx_or_env_int(ctx, attr: str, env_name: str, default: int) -> int:
    value = getattr(ctx, attr, None) if ctx is not None else None
    if value is not None:
        return int(value)
    env_val = _env_int(env_name)
    if env_val is not None:
        return int(env_val)
    return int(default)


def _env_first_int(ctx, attr: str, env_name: str, default: int) -> int:
    """Env var (read at command-build time) > ctx value > default."""
    env_val = _env_int(env_name)
    if env_val is not None:
        return int(env_val)
    value = getattr(ctx, attr, None) if ctx is not None else None
    return int(value) if value is not None else int(default)


# ---------------------------------------------------------------------------
# GPU-adaptive profile
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GpuProfile:
    name: str
    total_bytes: int
    large: bool
    source: str

    @property
    def total_gib(self) -> float:
        return self.total_bytes / 1024**3

    def quant_for(self, kind: str) -> str:
        """kind: '12b14b' (NextGen 12B/14B), '27b', or 'clm8b' (Family CLM)."""
        if kind == "27b":
            return "nf4"  # 27B is NF4 even on the largest cards
        return "none" if self.large else "nf4"

    def token_budget(self, kind: str) -> int:
        if kind == "27b":
            return 8192 if self.large else 2048
        if kind == "4b":
            return 16384 if self.large else 4096
        if self.large:
            return 16384
        return 2048 if self.total_gib < 18.0 else 4096

    @property
    def clm_batch_size(self) -> int:
        return 8 if self.large else 4

    @property
    def clm_max_rows(self) -> int:
        return 24000 if self.large else 12000

    @property
    def clm_ext_traj_rows(self) -> int:
        """Default external rows for Trajectory-CNN pretraining (nonzero
        on every GPU tier; still overridable, including explicit 0)."""
        return CLM_EXT_TRAJ_ROWS_LARGE if self.large else CLM_EXT_TRAJ_ROWS_SMALL

    @property
    def s1_epochs(self) -> int:
        """Default Stage-1 epochs: 2 on large GPUs, 1 on small ones."""
        return S1_EPOCHS_LARGE if self.large else S1_EPOCHS_SMALL

    def summary(self) -> dict:
        return {"gpu": self.name, "total_gib": round(self.total_gib, 1),
                "large_profile": self.large, "profile_source": self.source,
                "quant_12b14b": self.quant_for("12b14b"),
                "quant_27b": self.quant_for("27b"),
                "quant_clm8b": self.quant_for("clm8b"),
                "token_budget_12b14b": self.token_budget("12b14b"),
                "token_budget_27b": self.token_budget("27b"),
                "clm_batch_size": self.clm_batch_size,
                "clm_max_rows": self.clm_max_rows,
                "clm_ext_traj_rows": self.clm_ext_traj_rows,
                "s1_epochs": self.s1_epochs}


def detect_gpu_profile() -> GpuProfile:
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = int(props.total_memory)
            return GpuProfile(name=str(props.name), total_bytes=total,
                              large=total >= LARGE_VRAM_BYTES, source="cuda")
        log("WARNING: no CUDA device visible; assuming the small (NF4) profile")
    except Exception as exc:  # torch missing/broken must not break --help etc.
        log(f"WARNING: GPU probe failed ({exc!r}); assuming the small (NF4) profile")
    return GpuProfile(name="cpu/no-cuda", total_bytes=0, large=False,
                      source="fallback-small")


@dataclass
class SprintContext:
    work_dir: Path
    owner: str
    profile: GpuProfile
    sync_minutes: float
    resume: bool
    fresh: bool
    clm_epochs: int = 0
    clm_max_rows: int = 0
    clm_max_len: int = 0
    clm_attr_negatives: int = -1
    # -1 = unset (resolve from env/profile in __post_init__); explicit 0 honoured.
    clm_ext_traj_rows: int = -1
    clm_base: str | None = None
    # NextGen v27 controls; None = resolve from env/profile/spec defaults.
    s1_epochs: int | None = None
    s1_lr: float | None = None
    head_type: str | None = None
    effective_bs: int | None = None
    boundary_tokens: int | None = None
    keep_layers: int | None = None
    pool_fractions: tuple[float, ...] | str | None = None
    freeze_s15: bool | None = None

    def __post_init__(self) -> None:
        # Resolve unset (-1/None) values from env, then profile defaults.
        # Explicitly passed values — including 0 — always win.
        if self.clm_ext_traj_rows is None or int(self.clm_ext_traj_rows) < 0:
            self.clm_ext_traj_rows = resolve_clm_ext_traj_rows(
                self.profile, self.clm_ext_traj_rows)
        if self.clm_base is None:
            self.clm_base = _env_str("NTLLM_CLM_BASE") or DEFAULT_CLM_BASE
        if self.s1_epochs is None:
            env_val = _env_int("NTLLM_S1_EPOCHS")
            self.s1_epochs = int(env_val) if env_val is not None \
                else _profile_s1_epochs(self.profile)
        if self.s1_lr is None:
            env_lr = _env_float("NTLLM_S1_LR")
            self.s1_lr = float(env_lr) if env_lr is not None else S1_LR_DEFAULT
        if self.head_type is None:
            self.head_type = _env_str("NTLLM_HEAD_TYPE") or HEAD_TYPE_DEFAULT
        if self.effective_bs is None:
            env_bs = _env_int("NTLLM_EFFECTIVE_BS")
            self.effective_bs = int(env_bs) if env_bs is not None \
                else EFFECTIVE_BS_DEFAULT
        if self.boundary_tokens is None:
            env_bt = _env_int("NTLLM_BOUNDARY_TOKENS")
            self.boundary_tokens = int(env_bt) if env_bt is not None \
                else BOUNDARY_TOKENS_DEFAULT
        if self.keep_layers is None:
            env_kl = _env_int("NTLLM_KEEP_LAYERS")
            if env_kl is not None:
                self.keep_layers = int(env_kl)
            # else: left None -> per-spec default in resolve_nextgen_spec()
        if self.pool_fractions is None and _env_present("NTLLM_POOL_FRACTIONS"):
            self.pool_fractions = _parse_pool_fractions(
                os.environ.get("NTLLM_POOL_FRACTIONS"))
        elif isinstance(self.pool_fractions, str):
            self.pool_fractions = _parse_pool_fractions(self.pool_fractions)
        if self.freeze_s15 is None:
            self.freeze_s15 = _parse_env_bool(
                "NTLLM_FREEZE_S15", FREEZE_S15_DEFAULT)

    @property
    def sync_seconds(self) -> float:
        return max(0.0, float(self.sync_minutes)) * 60.0


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def child_env(extra: dict | None = None) -> dict:
    env = os.environ.copy()
    parts = [str(SRC_DIR)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env


def run_cmd(cmd: list[str], *, label: str = "", cwd: Path | None = None) -> None:
    """Run a training/download command with inherited stdout (live logs)."""
    shown = " ".join(str(c) for c in cmd)
    log(f"RUN{'[' + label + ']' if label else ''}: {shown}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=child_env())
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode} ({label or cmd[1] if len(cmd) > 1 else cmd[0]}): {shown[:300]}")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def copy_tree_clean(src: Path, dst: Path) -> bool:
    """Copy src -> dst via a temp sibling + rename swap (no half-copied dst)."""
    if not src.is_dir():
        return False
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.copytree(src, tmp)
    except Exception as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"WARNING: copy {src} -> {dst} failed ({exc!r}); will retry next tick")
        return False
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return True


def copy_file_clean(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    shutil.copy2(src, tmp)
    tmp.rename(dst)
    return True


def data_search_dirs(work_dir: Path) -> list[Path]:
    seen: list[Path] = []
    candidates: list[Path] = []
    if os.environ.get("NTLLM_DATA_DIR"):
        candidates.append(Path(os.environ["NTLLM_DATA_DIR"]).expanduser())
    candidates += [work_dir, work_dir / "data", Path.cwd(), Path.cwd() / "data",
                   REPO_ROOT / "data", Path("/content"), Path("/content/data"),
                   Path("/content/drive/MyDrive/ntl_data")]
    for cand in candidates:
        if cand not in seen:
            seen.append(cand)
    return seen


def find_data_file(name: str, work_dir: Path, extra_dirs: tuple[Path, ...] = ()) -> Path | None:
    for directory in (*extra_dirs, *data_search_dirs(work_dir)):
        direct = directory / name
        if direct.is_file():
            return direct
        hits = sorted(directory.glob(f"*/{name}"))
        if hits:
            return hits[0]
    return None


def require_data_file(name: str | tuple[str, ...], work_dir: Path) -> Path:
    names = (name,) if isinstance(name, str) else tuple(name)
    for cand in names:
        found = find_data_file(cand, work_dir)
        if found is not None:
            return found
    searched = ", ".join(str(d) for d in data_search_dirs(work_dir))
    raise FileNotFoundError(
        f"required data file {names!r} not found. Searched: {searched}. "
        f"Place it under --work-dir or set NTLLM_DATA_DIR.")


def prepare_balanced_rows(src: Path, n_rows: int, work_dir: Path, seed: int = 42) -> Path:
    """Exact-size stratified-balanced subsample of a training parquet.

    The NextGen reader's ``--max-rows`` is a plain head() cut, so when the
    sprint promises stratified rows we materialize them here (cached).
    """
    out_dir = work_dir / "prepared"
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = out_dir / f"{src.stem}_{n_rows}_balanced.parquet"
    if cached.is_file():
        return cached
    import numpy as np
    import pandas as pd
    frame = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    label_col = "model" if "model" in frame.columns else "label"
    if label_col not in frame.columns:
        raise ValueError(f"{src} has neither 'model' nor 'label' column to stratify by")
    rng = np.random.default_rng(seed)
    classes = sorted(frame[label_col].astype(str).unique())
    base, rem = divmod(int(n_rows), len(classes))
    quota = {c: base + (1 if i < rem else 0) for i, c in enumerate(classes)}
    picked: list[np.ndarray] = []
    leftovers: list[np.ndarray] = []
    for cls in classes:
        idx = np.flatnonzero(frame[label_col].astype(str).to_numpy() == cls)
        idx = idx[rng.permutation(len(idx))]
        picked.append(idx[: quota[cls]])
        leftovers.append(idx[quota[cls]:])
    total = sum(len(p) for p in picked)
    if total < n_rows:  # some class ran dry: top up from the remaining pool
        pool = np.concatenate([x for x in leftovers if len(x)]) if any(len(x) for x in leftovers) else np.empty(0, dtype=int)
        pool = pool[rng.permutation(len(pool))]
        picked.append(pool[: n_rows - total])
    chosen = np.concatenate(picked)[:n_rows]
    sub = frame.iloc[chosen].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    try:
        sub.to_parquet(cached, index=False)
        return cached
    except Exception:
        cached_csv = cached.with_suffix(".csv")
        sub.to_csv(cached_csv, index=False)
        log(f"prepared {cached_csv} (parquet unavailable)")
        return cached_csv


# ---------------------------------------------------------------------------
# Kaggle helpers (token is read from env/file, never printed, never in argv)
# ---------------------------------------------------------------------------

def kaggle_cli() -> str | None:
    return shutil.which("kaggle")


def _token_config_dir() -> Path:
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        return Path(os.environ["KAGGLE_CONFIG_DIR"]).expanduser()
    if os.geteuid() == 0 and Path("/root").is_dir():
        return Path("/root/.kaggle")
    return Path.home() / ".kaggle"


def ensure_kaggle_auth() -> bool:
    """Make sure the kaggle CLI can authenticate; return True if creds exist."""
    cfg_dir = _token_config_dir()
    token_file = cfg_dir / "access_token"
    if token_file.is_file():
        return True
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        try:
            cfg_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(cfg_dir, 0o700)
            except OSError:
                pass
            token_file.write_text(token.strip())
            os.chmod(token_file, 0o600)
        except OSError as exc:
            log(f"WARNING: could not persist Kaggle token file ({exc!r}); "
                "relying on KAGGLE_API_TOKEN env for child processes")
        return True
    return False


def write_dataset_metadata(pkg_dir: Path, owner: str, slug: str) -> None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    meta = {"title": slug.replace("-", " ").title(),
            "id": f"{owner}/{slug}",
            "licenses": [{"name": "CC0-1.0"}]}
    target = pkg_dir / "dataset-metadata.json"
    if not target.is_file() or json.loads(target.read_text(errors="ignore") or "{}") != meta:
        write_json(target, meta)


def _kaggle_run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess | None:
    cli = kaggle_cli()
    if cli is None:
        log("WARNING: kaggle CLI not found on PATH; Kaggle sync disabled for this call")
        return None
    ensure_kaggle_auth()
    try:
        return subprocess.run([cli, *cmd], env=child_env(), capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"WARNING: kaggle {' '.join(cmd[:2])} timed out after {timeout}s")
        return None
    except OSError as exc:
        log(f"WARNING: kaggle invocation failed ({exc!r})")
        return None


def kaggle_dataset_exists(owner: str, slug: str) -> bool:
    proc = _kaggle_run(["datasets", "status", f"{owner}/{slug}"], timeout=120)
    return proc is not None and proc.returncode == 0


def kaggle_download(owner: str, slug: str, dest: Path) -> bool:
    import zipfile
    dest.mkdir(parents=True, exist_ok=True)
    proc = _kaggle_run(["datasets", "download", f"{owner}/{slug}",
                        "-p", str(dest), "--unzip"], timeout=UPLOAD_TIMEOUT_S)
    if proc is None:
        return False
    if proc.returncode != 0:
        log(f"WARNING: download of {owner}/{slug} failed rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '')[-400:]}")
        return False
    # Kaggle --dir-mode zip stores each subdirectory as <subdir>.zip.
    for zpath in sorted(dest.glob("*.zip")):
        sub = dest / zpath.stem
        try:
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
                prefixed = all(n.startswith(zpath.stem + "/") for n in names if n)
                target = dest if prefixed else sub
                target.mkdir(parents=True, exist_ok=True)
                zf.extractall(target)
            zpath.unlink(missing_ok=True)
        except Exception as exc:
            log(f"WARNING: nested zip unpack failed for {zpath}: {exc!r}")
    log(f"downloaded existing dataset {owner}/{slug} -> {dest}")
    return True


def kaggle_upload(pkg_dir: Path, owner: str, slug: str, message: str) -> bool:
    """Version the dataset if it exists, otherwise create it (zip mode)."""
    if kaggle_cli() is None:
        log("WARNING: kaggle CLI unavailable; skipping upload")
        return False
    write_dataset_metadata(pkg_dir, owner, slug)
    ref = f"{owner}/{slug}"
    proc = _kaggle_run(["datasets", "version", "-p", str(pkg_dir),
                        "-m", message, "--dir-mode", "zip"], timeout=UPLOAD_TIMEOUT_S)
    if proc is not None and proc.returncode == 0:
        log(f"versioned {ref}: {message}")
        return True
    log("version failed (dataset may not exist yet); trying create ...")
    proc = _kaggle_run(["datasets", "create", "-p", str(pkg_dir),
                        "--dir-mode", "zip"], timeout=UPLOAD_TIMEOUT_S)
    if proc is not None and proc.returncode == 0:
        log(f"created private dataset {ref}: {message}")
        return True
    tail = ""
    if proc is not None:
        tail = ((proc.stderr or "") + (proc.stdout or ""))[-400:]
    log(f"WARNING: Kaggle upload to {ref} failed: {tail}")
    return False


def maybe_download_pkg(ctx: SprintContext, pkg_dir: Path, slug: str,
                       markers: tuple[str, ...]) -> bool:
    """Download the existing Kaggle dataset into pkg_dir unless already complete."""
    if ctx.fresh:
        log("--fresh set: ignoring existing Kaggle dataset state")
        return False
    if all((pkg_dir / m).exists() for m in markers):
        log(f"local package {pkg_dir} already holds all completion markers; skipping download")
        return False
    if kaggle_cli() is None:
        log("kaggle CLI unavailable; nothing to download (local resume only)")
        return False
    if not kaggle_dataset_exists(ctx.owner, slug):
        log(f"no existing dataset {ctx.owner}/{slug} on Kaggle; starting fresh locally")
        return False
    return kaggle_download(ctx.owner, slug, pkg_dir)


# ---------------------------------------------------------------------------
# Zero-loss checkpoint sync thread
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Watch:
    root: Path
    markers: tuple[str, ...]          # filename suffixes identifying checkpoints
    tag: str
    parent_name: str | None = "latest"  # required parent dir name (None = any)


class CheckpointSyncer(threading.Thread):
    """Copies the newest watched checkpoint into <pkg>/latest_backup and
    versions the Kaggle dataset whenever it advances. Upload failures are
    logged and retried next tick; training is never interrupted."""

    def __init__(self, pkg_dir: Path, owner: str, slug: str, interval_s: float):
        super().__init__(name=f"ckpt-sync-{slug}", daemon=True)
        self.pkg_dir = pkg_dir
        self.owner, self.slug = owner, slug
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._watches: list[Watch] = []
        self._last_uploaded: dict[str, float] = {}
        self._backup_mtime = -1.0
        self._backup_tag: str | None = None
        self.pkg_dir.mkdir(parents=True, exist_ok=True)
        backup = self.pkg_dir / "latest_backup"
        if backup.is_dir():
            tag_file = backup / "stage_tag.txt"
            if tag_file.is_file():
                self._backup_tag = tag_file.read_text(errors="ignore").strip() or None
            newest = self._newest_in(backup, ("adapter_and_head.safetensors",
                                              "clm_adapter.safetensors", ".npy"),
                                     parent_name=None)
            if newest is not None:
                self._backup_mtime = newest[1]

    # -- watch management (called from the main thread) ---------------------
    def set_watches(self, watches: list[Watch]) -> None:
        with self._lock:
            self._watches = list(watches)

    # -- internals ------------------------------------------------------------
    @staticmethod
    def _newest_in(root: Path, markers: tuple[str, ...],
                   parent_name: str | None) -> tuple[Path, float] | None:
        if not root.is_dir():
            return None
        best: tuple[Path, float] | None = None
        for path in root.rglob("*"):
            if not path.is_file() or not path.name.endswith(markers):
                continue
            if parent_name is not None and path.parent.name != parent_name:
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if best is None or mtime > best[1]:
                best = (path, mtime)
        return best

    def _full_tag(self, watch: Watch, marker: Path) -> str:
        if watch.tag == "s2":  # fold0..fold4/latest -> tag carries the fold
            return f"s2:{marker.parent.parent.name}"
        return watch.tag

    def tick(self) -> bool:
        """One sync pass. Returns True if a new version was uploaded."""
        with self._lock:
            return self._tick_locked()

    def _tick_locked(self) -> bool:
        candidate: tuple[Watch, Path, float, str] | None = None
        for watch in self._watches:
            found = self._newest_in(watch.root, watch.markers, watch.parent_name)
            if found is None:
                continue
            marker, mtime = found
            tag = self._full_tag(watch, marker)
            if mtime <= self._last_uploaded.get(tag, -1.0):
                continue
            if tag == self._backup_tag and mtime <= self._backup_mtime:
                self._last_uploaded[tag] = mtime  # already backed up pre-restart
                continue
            if candidate is None or mtime > candidate[2]:
                candidate = (watch, marker, mtime, tag)
        if candidate is None:
            return False
        watch, marker, mtime, tag = candidate
        src_dir = marker.parent
        dest = self.pkg_dir / "latest_backup"
        if not copy_tree_clean(src_dir, dest):
            return False
        try:  # if the trainer is mid-write, the next tick simply re-copies
            still = self._newest_in(watch.root, watch.markers, watch.parent_name)
            if still is not None and still[1] > mtime:
                log(f"checkpoint {src_dir} changed during copy; will re-sync next tick")
                return False
        except Exception:
            pass
        (dest / "stage_tag.txt").write_text(tag + "\n")
        message = f"auto-backup {tag} {time.strftime('%Y-%m-%d %H:%M:%S')}"
        log(f"syncing {src_dir} -> {self.owner}/{self.slug} ({message})")
        if kaggle_upload(self.pkg_dir, self.owner, self.slug, message):
            self._last_uploaded[tag] = mtime
            self._backup_mtime, self._backup_tag = mtime, tag
            return True
        log("WARNING: auto-backup upload failed; will retry next tick")
        return False

    def push_now(self, message: str) -> bool:
        """Version the current package contents immediately (stage boundaries)."""
        with self._lock:
            return kaggle_upload(self.pkg_dir, self.owner, self.slug, message)

    def _safe_tick(self) -> None:
        try:
            self.tick()
        except Exception as exc:
            log(f"WARNING: sync tick failed ({exc!r}); continuing")

    def run(self) -> None:
        if self.interval_s <= 0:
            self._stop.wait()  # periodic sync disabled; final flush on stop
        else:
            while not self._stop.wait(self.interval_s):
                self._safe_tick()
        self._safe_tick()  # final flush so the last checkpoint is not lost

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=UPLOAD_TIMEOUT_S + 300)
        if self.is_alive():
            log("WARNING: sync thread still finishing its final upload; "
                "the process exit will not wait for it (daemon)")


def start_syncer(ctx: SprintContext, stage_out: Path, slug: str) -> CheckpointSyncer:
    pkg_dir = stage_out / "kaggle_pkg"
    write_dataset_metadata(pkg_dir, ctx.owner, slug)
    write_json(pkg_dir / "sprint_config.json",
               {"stage_slug": slug, "profile": ctx.profile.summary(),
                "sync_minutes": ctx.sync_minutes, "resume": ctx.resume,
                "fresh": ctx.fresh, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    syncer = CheckpointSyncer(pkg_dir, ctx.owner, slug, ctx.sync_seconds)
    syncer.start()
    log(f"checkpoint sync thread started for {ctx.owner}/{slug} "
        f"(every {ctx.sync_minutes:g} min)")
    return syncer


def backup_tag(pkg_dir: Path) -> str | None:
    tag_file = pkg_dir / "latest_backup" / "stage_tag.txt"
    if tag_file.is_file():
        return tag_file.read_text(errors="ignore").strip() or None
    return None


def restore_latest(pkg_dir: Path, tag: str, dest_dir: Path) -> bool:
    """Copy latest_backup into the sub-stage's own latest/ dir for --resume."""
    backup = pkg_dir / "latest_backup"
    if backup_tag(pkg_dir) != tag:
        return False
    if not (backup / "adapter_and_head.safetensors").is_file() and \
       not (backup / "resume.pt").is_file():
        return False
    if copy_tree_clean(backup, dest_dir):
        log(f"restored latest_backup ({tag}) -> {dest_dir} for --resume")
        return True
    return False


# ---------------------------------------------------------------------------
# NextGen reader stages (gemma4 / qwen27b / q14group)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NextGenSpec:
    stage: str
    slug: str
    base: str
    kind: str           # '12b' | '27b' | '14b' (drives quant/token-budget)
    group_mode: str     # set_group | causal_group (stage-1.5 and stage-2)
    s15_steps: int
    s1_rows: int
    # v27 layer pooling: keep_layers truncates the backbone, pool_fractions
    # picks hidden states within it (reader --keep-layers/--pool-fractions).
    keep_layers: int = 0
    pool_fractions: tuple[float, ...] = (0.25, 0.40, 0.55, 0.70, 0.85, 1.0)


NEXTGEN_SPECS = {
    "gemma4": NextGenSpec("gemma4", "ntl-gemma4-12b-dec2026",
                          "google/gemma-4-12b", "12b", "set_group", 180, 96000,
                          keep_layers=36,
                          pool_fractions=(0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0)),
    "qwen27b": NextGenSpec("qwen27b", "ntl-qwen38-27b-dec2026",
                           "Qwen/Qwen3.8-27B", "27b", "set_group", 150, 72000,
                           keep_layers=32,
                           pool_fractions=(0.125, 0.25, 0.375, 0.5, 0.75, 1.0)),
    "q14group": NextGenSpec("q14group", "ntl-q14-group-dec2026",
                            "Qwen/Qwen3-14B-Base", "14b", "causal_group", 200, 72000,
                            keep_layers=36,
                            pool_fractions=(0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0)),
    "harrier27b": NextGenSpec("harrier27b", "ntl-harrier-27b-dec2026",
                              "microsoft/harrier-oss-v1-27b", "27b", "set_group", 150, 72000),
    "gemma4e4b": NextGenSpec("gemma4e4b", "ntl-gemma4-e4b-dec2026",
                             "google/gemma-4-E4B", "4b", "set_group", 120, 14400),
    "qwen3emb8b": NextGenSpec("qwen3emb8b", "ntl-qwen3-emb8b-dec2026",
                              "Qwen/Qwen3-Embedding-8B", "12b", "set_group", 180, 96000),
}


def resolve_nextgen_spec(spec: NextGenSpec, ctx=None) -> NextGenSpec:
    """Apply env/context overrides to a spec (slug, keep_layers, pool fractions).

    Slug: ``NTLLM_<STAGE>_SLUG`` (e.g. ``NTLLM_GEMMA4_SLUG``). Keep-layers:
    ``NTLLM_<STAGE>_KEEP_LAYERS`` > ``NTLLM_KEEP_LAYERS`` > ``ctx.keep_layers``
    > spec. Pool fractions: ``NTLLM_POOL_FRACTIONS`` > ``ctx.pool_fractions``
    > spec.
    """
    from dataclasses import replace
    stage_env = f"NTLLM_{spec.stage.upper()}"
    slug = _env_str(f"{stage_env}_SLUG") or spec.slug
    keep_layers = _env_int(f"{stage_env}_KEEP_LAYERS")
    if keep_layers is None:
        keep_layers = _env_int("NTLLM_KEEP_LAYERS")
    if keep_layers is None:
        ctx_keep = getattr(ctx, "keep_layers", None) if ctx is not None else None
        keep_layers = int(ctx_keep) if ctx_keep is not None else int(spec.keep_layers)
    pool = _parse_pool_fractions(os.environ.get("NTLLM_POOL_FRACTIONS")) \
        if _env_present("NTLLM_POOL_FRACTIONS") else None
    if pool is None and ctx is not None:
        pool = _parse_pool_fractions(getattr(ctx, "pool_fractions", None))
    if pool is None:
        pool = _parse_pool_fractions(spec.pool_fractions)
    return replace(spec, slug=slug, keep_layers=int(keep_layers),
                   pool_fractions=tuple(pool or ()))


def resolved_layer_indices(spec: NextGenSpec) -> list[int]:
    """Hidden-state layers implied by keep_layers + pool_fractions (1-based)."""
    resolved = resolve_nextgen_spec(spec)
    n_layers = int(resolved.keep_layers)
    if n_layers <= 0:
        return []
    out: list[int] = []
    for frac in resolved.pool_fractions:
        idx = min(n_layers, max(1, round(float(frac) * n_layers)))
        if idx not in out:
            out.append(idx)
    return out


def _best_done(best_dir: Path) -> bool:
    return (best_dir / "adapter_and_head.safetensors").is_file()


def _nextgen_cmd(ctx: SprintContext, spec: NextGenSpec, *, mode: str,
                 train_csv: Path, out_dir: Path, extra: list[str]) -> list[str]:
    quant_kind = "27b" if spec.kind == "27b" else ("4b" if spec.kind == "4b" else "12b14b")
    base = os.environ.get(f"NTLLM_{spec.stage.upper()}_BASE") or spec.base
    dtype_ng = "bf16"
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            dtype_ng = "fp16"
    except Exception:
        pass
    # NextGen v27 architecture controls (must stay identical across
    # stage-1/1.5/2/full so checkpoints remain loadable): env at build
    # time, else ctx (CLI/env at construction), else spec/defaults.
    resolved = resolve_nextgen_spec(spec, ctx)
    head_type = _env_str("NTLLM_HEAD_TYPE") \
        or getattr(ctx, "head_type", None) or HEAD_TYPE_DEFAULT
    effective_bs = _env_first_int(ctx, "effective_bs", "NTLLM_EFFECTIVE_BS",
                                  EFFECTIVE_BS_DEFAULT)
    boundary_tokens = _env_first_int(ctx, "boundary_tokens",
                                     "NTLLM_BOUNDARY_TOKENS",
                                     BOUNDARY_TOKENS_DEFAULT)
    v27_flags = ["--head-type", str(head_type),
                 "--effective-batch-size", str(int(effective_bs)),
                 "--boundary-tokens" if int(boundary_tokens) else "--no-boundary-tokens",
                 "--keep-layers", str(int(resolved.keep_layers)),
                 "--pool-fractions",
                 _format_pool_fractions(resolved.pool_fractions)]
    quant_val = _env_str("NTLLM_QUANT_OVERRIDE") or ctx.profile.quant_for(quant_kind)
    budget_val = _env_int("NTLLM_TOKEN_BUDGET_OVERRIDE")
    if budget_val is None or budget_val <= 0:
        budget_val = ctx.profile.token_budget(quant_kind)
    return [sys.executable, "-m", "ntllm.train_nextgen_reader",
            "--base", base, "--mode", mode,
            "--quant", str(quant_val),
            "--dtype", dtype_ng,
            "--batch-token-budget", str(int(budget_val)),
            *v27_flags,
            "--train-csv", str(train_csv), "--out", str(out_dir), *extra]


def run_nextgen_stage(ctx: SprintContext, spec: NextGenSpec) -> None:
    spec = resolve_nextgen_spec(spec, ctx)
    stage_out = ctx.work_dir / spec.stage
    stage_out.mkdir(parents=True, exist_ok=True)
    pkg_dir = stage_out / "kaggle_pkg"
    s1_out, s15_out, s2_out = stage_out / "s1", stage_out / "s15", stage_out / "s2"
    s1_best, s15_best = s1_out / "stage1" / "best", s15_out / "stage1" / "best"
    full_best = s2_out / "full" / "best"

    markers = ("stage1_best/adapter_and_head.safetensors",
               "stage15_best/adapter_and_head.safetensors",
               "oof_logits.npz", "full_best/adapter_and_head.safetensors")
    maybe_download_pkg(ctx, pkg_dir, spec.slug, markers)
    # Materialize downloaded bests into the local layout so runs can skip.
    for pkg_name, local_best in (("stage1_best", s1_best), ("stage15_best", s15_best),
                                 ("full_best", full_best)):
        if not _best_done(local_best) and _best_done(pkg_dir / pkg_name):
            copy_tree_clean(pkg_dir / pkg_name, local_best)
            log(f"materialized {pkg_name} from Kaggle package -> {local_best}")
    for fname in ("oof_logits.npz", "metrics.json"):
        if not (s2_out / fname).is_file() and (pkg_dir / fname).is_file():
            copy_file_clean(pkg_dir / fname, s2_out / fname)

    train_csv = require_data_file("train.csv", ctx.work_dir)
    quant_note = ctx.profile.quant_for("27b" if spec.kind == "27b" else "12b14b")

    syncer = start_syncer(ctx, stage_out, spec.slug)
    try:
        # --- Stage-1: single mode, 1 epoch on stratified balanced rows ----
        if _best_done(s1_best):
            log(f"[s1] skipping (best exists: {s1_best})")
        else:
            d1 = require_data_file(D1_BALANCED_CANDIDATES, ctx.work_dir)
            s1_rows = int(os.environ.get("NTLLM_S1_ROWS") or spec.s1_rows)
            s1_csv = prepare_balanced_rows(d1, s1_rows, ctx.work_dir)
            s1_epochs = _ctx_or_env_int(ctx, "s1_epochs", "NTLLM_S1_EPOCHS",
                                        _profile_s1_epochs(ctx.profile))
            env_lr = _env_float("NTLLM_S1_LR")
            if env_lr is not None:
                s1_lr = float(env_lr)
            else:
                ctx_lr = getattr(ctx, "s1_lr", None)
                s1_lr = float(ctx_lr) if ctx_lr is not None else S1_LR_DEFAULT
            cmd = _nextgen_cmd(ctx, spec, mode="single", train_csv=s1_csv,
                               out_dir=s1_out,
                               extra=["--epochs", str(int(s1_epochs)),
                                      "--lr", str(float(s1_lr)),
                                      "--save-every-minutes", "8"])
            if ctx.resume and restore_latest(pkg_dir, "s1", s1_out / "stage1" / "latest"):
                cmd += ["--resume", str(s1_out / "stage1" / "latest")]
            syncer.set_watches([Watch(s1_out / "stage1",
                                      ("adapter_and_head.safetensors",), "s1")])
            run_cmd(cmd, label=f"{spec.stage}-s1-{quant_note}")
            syncer.set_watches([])
            copy_tree_clean(s1_best, pkg_dir / "stage1_best")
            syncer.push_now(f"{spec.stage} stage1_best (single, {spec.s1_rows} rows)")

        # --- Stage-1.5: group mode warm-start on panels --------------------
        if _best_done(s15_best):
            log(f"[s15] skipping (best exists: {s15_best})")
        else:
            panels = require_data_file(PANELS_CANDIDATES, ctx.work_dir)
            s15_extra = ["--epochs", "1", "--val-frac", "0.0",
                         "--steps-per-epoch", str(spec.s15_steps),
                         "--init-from", str(s1_best)]
            # Frozen backbone+single head for set_group stage-1.5 by default,
            # so group warm-starting cannot corrupt the stage-1 reader.
            if spec.group_mode == "set_group" and freeze_s15_enabled(ctx):
                s15_extra.append("--freeze-backbone-s15")
            cmd = _nextgen_cmd(ctx, spec, mode=spec.group_mode, train_csv=panels,
                               out_dir=s15_out, extra=s15_extra)
            if ctx.resume and restore_latest(pkg_dir, "s15", s15_out / "stage1" / "latest"):
                cmd += ["--resume", str(s15_out / "stage1" / "latest")]
            syncer.set_watches([Watch(s15_out / "stage1",
                                      ("adapter_and_head.safetensors",), "s15")])
            run_cmd(cmd, label=f"{spec.stage}-s15-{spec.group_mode}")
            syncer.set_watches([])
            copy_tree_clean(s15_best, pkg_dir / "stage15_best")
            syncer.push_now(f"{spec.stage} stage15_best ({spec.group_mode}, "
                            f"{spec.s15_steps} steps)")

        # --- Zero-train-exposure out-of-sample evaluation of stage15_best --
        if not (pkg_dir / "oof_s15_oos.npz").is_file() and _best_done(s15_best):
            cmd = _nextgen_cmd(ctx, spec, mode=spec.group_mode, train_csv=train_csv,
                               out_dir=s15_out,
                               extra=["--eval-only", "--init-from", str(s15_best)])
            run_cmd(cmd, label=f"{spec.stage}-s15-oos")
            for fname in ("oof_s15_oos.npz", "metrics_s15_oos.json"):
                copy_file_clean(s15_out / fname, pkg_dir / fname)
            syncer.push_now(f"{spec.stage} stage15 zero-exposure OOS eval")

        # --- Stage-2: 5-fold EMA OOF on the official train.csv -------------
        if (s2_out / "oof_logits.npz").is_file():
            log(f"[s2] skipping OOF (exists: {s2_out / 'oof_logits.npz'})")
        else:
            cmd = _nextgen_cmd(ctx, spec, mode=spec.group_mode, train_csv=train_csv,
                               out_dir=s2_out,
                               extra=["--stage2", "--init-from", str(s15_best)])
            if ctx.resume:
                tag = backup_tag(pkg_dir)
                if tag is not None and tag.startswith("s2:fold"):
                    resume_parent = stage_out / "s2_resume"
                    fold_name = tag.split(":", 1)[1]
                    if copy_tree_clean(pkg_dir / "latest_backup",
                                       resume_parent / fold_name):
                        cmd += ["--resume", str(resume_parent)]
                        log(f"restored latest_backup ({tag}) for fold resume")
            syncer.set_watches([Watch(s2_out, ("adapter_and_head.safetensors",), "s2")])
            run_cmd(cmd, label=f"{spec.stage}-s2-oof")
            syncer.set_watches([])
            for fname in ("oof_logits.npz", "metrics.json"):
                copy_file_clean(s2_out / fname, pkg_dir / fname)
            syncer.push_now(f"{spec.stage} stage2 oof_logits + metrics")

        # --- Stage-2 (full): final model on all rows ------------------------
        if _best_done(full_best):
            log(f"[full] skipping (best exists: {full_best})")
        else:
            cmd = _nextgen_cmd(ctx, spec, mode=spec.group_mode, train_csv=train_csv,
                               out_dir=s2_out,
                               extra=["--full", "--init-from", str(s15_best)])
            if ctx.resume and restore_latest(pkg_dir, "full", full_best.parent / "latest"):
                cmd += ["--resume", str(full_best.parent / "latest")]
            syncer.set_watches([Watch(s2_out / "full",
                                      ("adapter_and_head.safetensors",), "full")])
            run_cmd(cmd, label=f"{spec.stage}-full")
            syncer.set_watches([])
            copy_tree_clean(full_best, pkg_dir / "full_best")

        # --- Final package push ----------------------------------------------
        for fname in ("oof_logits.npz", "metrics.json"):
            copy_file_clean(s2_out / fname, pkg_dir / fname)
        write_json(pkg_dir / "sprint_config.json",
                   {"stage_slug": spec.slug, "base": spec.base, "kind": spec.kind,
                    "group_mode": spec.group_mode, "profile": ctx.profile.summary(),
                    "keep_layers": int(spec.keep_layers),
                    "pool_fractions": list(spec.pool_fractions),
                    "layers": resolved_layer_indices(spec),
                    "head_type": getattr(ctx, "head_type", None),
                    "effective_bs": getattr(ctx, "effective_bs", None),
                    "boundary_tokens": getattr(ctx, "boundary_tokens", None),
                    "freeze_s15": freeze_s15_enabled(ctx),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        syncer.push_now(f"{spec.stage} final (oof_logits, metrics, full_best)")
        if spec.stage in ("gemma4", "qwen27b", "harrier27b"):
            clear_hf_model_cache(spec.base)
        log(f"[{spec.stage}] DONE -> {ctx.owner}/{spec.slug}")
    finally:
        syncer.set_watches([])
        syncer.stop()


# ---------------------------------------------------------------------------
# ATLAS stage
# ---------------------------------------------------------------------------

def resolve_atlas_assets(ctx: SprintContext) -> tuple[Path, Path, Path]:
    """Locate atlas_member2.py + atl8/atl14 weights (locally or via Kaggle)."""
    assets_dir = ctx.work_dir / "atlas_assets"
    search_dirs = (assets_dir / "code", assets_dir / "weights")
    script = Path(os.environ["ATLAS_MEMBER2_PY"]).expanduser() \
        if os.environ.get("ATLAS_MEMBER2_PY") else None
    if script is not None and not script.is_file():
        script = None
    script = script or find_data_file("atlas_member2.py", ctx.work_dir, search_dirs)
    w8 = find_data_file("atl8_stage1.safetensors", ctx.work_dir, search_dirs)
    w14 = find_data_file("atl14_stage1.safetensors", ctx.work_dir, search_dirs)
    if (script is None or w8 is None or w14 is None) and kaggle_cli() is not None:
        if script is None and kaggle_download(
                ATLAS_PIPELINE_CODE.split("/")[0],
                ATLAS_PIPELINE_CODE.split("/")[1], assets_dir / "code"):
            script = find_data_file("atlas_member2.py", ctx.work_dir, search_dirs)
        if (w8 is None or w14 is None) and kaggle_download(
                ATLAS_PIPELINE_WEIGHTS.split("/")[0],
                ATLAS_PIPELINE_WEIGHTS.split("/")[1], assets_dir / "weights"):
            w8 = find_data_file("atl8_stage1.safetensors", ctx.work_dir, search_dirs)
            w14 = find_data_file("atl14_stage1.safetensors", ctx.work_dir, search_dirs)
    missing = [n for n, p in (("atlas_member2.py", script),
                              ("atl8_stage1.safetensors", w8),
                              ("atl14_stage1.safetensors", w14)) if p is None]
    if missing:
        raise FileNotFoundError(
            f"ATLAS assets not found: {missing}. Place atlas_member2.py and the "
            f"atl8/atl14_stage1.safetensors weights under --work-dir, set "
            f"ATLAS_MEMBER2_PY, or ensure the kaggle CLI can download "
            f"{ATLAS_PIPELINE_CODE} / {ATLAS_PIPELINE_WEIGHTS}.")
    assert script is not None and w8 is not None and w14 is not None
    return script, w8, w14


def hf_download(model_id: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to download {model_id} ({exc!r})") from exc
    log(f"downloading base model {model_id} ...")
    return Path(snapshot_download(model_id))


def clear_hf_model_cache(model_id: str) -> None:
    cache_root = Path(os.environ.get("HF_HUB_CACHE") or
                      Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    target = cache_root / ("models--" + model_id.replace("/", "--"))
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        log(f"cleared HF cache for {model_id} to save disk ({target})")


def read_train_ids(train_csv: Path) -> list[str]:
    import csv
    with open(train_csv, newline="", encoding="utf-8") as handle:
        return [str(row["id"]) for row in csv.DictReader(handle)]


def run_atlas_stage(ctx: SprintContext) -> None:
    import numpy as np
    stage_out = ctx.work_dir / "atlas"
    tmp_dir = stage_out / "tmp"
    stage_out.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = stage_out / "kaggle_pkg"
    slug = "ntl-atlas-oof-dec2026"
    markers = ("train_atl8_oof.npz", "train_atl14_oof.npz")
    maybe_download_pkg(ctx, pkg_dir, slug, markers)
    train_csv = require_data_file("train.csv", ctx.work_dir)
    ids = np.array(read_train_ids(train_csv), dtype=str)
    rows_npy = tmp_dir / "all_rows.npy"
    if not rows_npy.is_file():
        np.save(rows_npy, np.arange(len(ids), dtype=np.int64))
    log(f"[atlas] {len(ids)} official train rows")

    syncer = start_syncer(ctx, stage_out, slug)
    pushed_any = False
    try:
        pending = [(tag, model, weights, extra) for tag, model, weights, extra in ATLAS_BASES
                   if not (stage_out / f"train_{tag}_oof.npz").is_file()
                   and not (pkg_dir / f"train_{tag}_oof.npz").is_file()]
        assets = resolve_atlas_assets(ctx) if pending else None
        for tag, model_id, weights_name, extra in ATLAS_BASES:
            local_npz = stage_out / f"train_{tag}_oof.npz"
            pkg_npz = pkg_dir / f"train_{tag}_oof.npz"
            if pkg_npz.is_file() and not local_npz.is_file():
                copy_file_clean(pkg_npz, local_npz)
            if local_npz.is_file():
                log(f"[atlas:{tag}] skipping ({local_npz} exists)")
                continue
            assert assets is not None
            script, w8, w14 = assets
            weights = w8 if tag == "atl8" else w14
            assert weights.name == weights_name
            base_dir = hf_download(model_id)
            jobs: list[str] = []
            outputs: dict[str, Path] = {}
            for fam_key, cols in ATLAS_FAMILIES:
                out_npy = tmp_dir / f"{tag}_{fam_key}.npy"
                outputs[fam_key] = out_npy
                jobs += ["--job", f"{rows_npy}:{cols}:{out_npy}"]
            extra_run = tuple(x for x in extra if not (tag == "atl14" and ctx.profile.large and x == "--emb_cpu"))
            cmd = [sys.executable, "-u", str(script), str(train_csv), str(base_dir),
                   str(weights), "--budget", "14400", *extra_run, *jobs]
            syncer.set_watches([Watch(tmp_dir, (".npy",), f"atlas-{tag}", parent_name=None)])
            run_cmd(cmd, label=f"atlas-{tag}")
            syncer.set_watches([])
            gpt = np.load(outputs["gpt"]).astype(np.float32)
            claude = np.load(outputs["claude"]).astype(np.float32)
            gemini = np.load(outputs["gemini"]).astype(np.float32)
            expected = {"gpt": (len(ids), 5), "claude": (len(ids), 5), "gemini": (len(ids), 4)}
            for name, arr in (("gpt", gpt), ("claude", claude), ("gemini", gemini)):
                if arr.shape != expected[name] or not np.isfinite(arr).all():
                    raise RuntimeError(f"[atlas:{tag}] bad {name} output shape={arr.shape} "
                                       f"expected={expected[name]}")
            np.savez_compressed(local_npz, ids=ids, gpt=gpt, claude=claude, gemini=gemini)
            copy_file_clean(local_npz, pkg_npz)
            log(f"[atlas:{tag}] saved {local_npz}")
            # Free the base weights before downloading the next size.
            later_pending = tag == "atl8" and any(
                t == "atl14" and not (stage_out / "train_atl14_oof.npz").is_file()
                for t, *_ in ATLAS_BASES)
            if later_pending:
                clear_hf_model_cache(model_id)
            syncer.push_now(f"atlas {tag} train OOF ({model_id})")
            pushed_any = True
        if pushed_any:
            syncer.push_now("atlas final (train_atl8_oof + train_atl14_oof)")
        log(f"[atlas] DONE -> {ctx.owner}/{slug}")
    finally:
        syncer.set_watches([])
        syncer.stop()


# ---------------------------------------------------------------------------
# Family CLM stages (+ trajectory CNN)
# ---------------------------------------------------------------------------

def train_trajectory_cnn(eval_npz: Path, train_csv: Path, out_dir: Path,
                         family: str, ext_traj_npz: Path | None = None) -> Path:
    """(K+1)-way Trajectory 1D-CNN: optional external pretraining + GroupKFold OOF."""
    import numpy as np
    import pandas as pd
    from ntllm.trajectory_reader import (fit_clm_tagdiff_head, load_clm_data,
                                         multiclass_channels_from_clm,
                                         pretrain_clm_trajectory_reader,
                                         train_and_eval_oof)
    data = load_clm_data(eval_npz)
    seqs, _names, authors = multiclass_channels_from_clm(data)
    ids = [str(i) for i in data["ids"]]
    frame = pd.read_csv(train_csv, dtype={"id": str, "prompt_id": str, "model": str})
    frame = frame.set_index("id")
    missing = [i for i in ids if i not in frame.index]
    if missing:
        raise ValueError(f"{len(missing)} CLM eval ids absent from {train_csv} (first: {missing[0]})")
    labels_all = frame.loc[ids, "model"].astype(str).to_numpy()
    groups_all = frame.loc[ids, "prompt_id"].astype(str).to_numpy()
    index_of = {author: i + 1 for i, author in enumerate(authors)}  # 0 = Other
    y = np.array([index_of.get(model, 0) for model in labels_all], dtype=np.int64)
    classes = ["Other", *authors]
    log(f"[traj:{family}] (K+1)={len(classes)} classes over {len(seqs)} rows "
        f"(Other={(y == 0).sum()}, family={(y > 0).sum()})")
    try:  # explicit device: orchestrator targets CUDA (Colab), falls back to CPU
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    init_from = None
    if ext_traj_npz is not None and ext_traj_npz.is_file():
        pre_dir = out_dir / "pretrain_ext"
        log(f"[traj:{family}] zero-exposure external pretraining from {ext_traj_npz} ...")
        pre_res = pretrain_clm_trajectory_reader(
            ext_traj_npz, pre_dir, eval_npz=eval_npz, device=device)
        log(f"[traj:{family}] pretrain summary: {json.dumps(pre_res.get('summary', {}), sort_keys=True)}")
        if (pre_dir / "pretrained.pt").is_file():
            init_from = pre_dir / "pretrained.pt"
        try:
            td_head = fit_clm_tagdiff_head(
                ext_traj_npz, out_dir / "tagdiff_head.json", eval_npz=eval_npz)
            log(f"[traj:{family}] tagdiff_head zero-shot: ext_ba={td_head.get('ext_oof_ba'):.4f} "
                f"zs_ba={td_head.get('zero_shot_ba')}")
        except Exception as exc:
            log(f"[traj:{family}] tagdiff_head skipped ({exc!r})")
    result = train_and_eval_oof(seqs, y, groups_all, mode="multiclass",
                                classes=classes, device=device, output_dir=out_dir,
                                init_from=init_from)
    log(f"[traj:{family}] metrics: {json.dumps(result['metrics'], sort_keys=True)}")
    return out_dir


def run_clm_stage(ctx: SprintContext, stage: str) -> None:
    family, parquet_name = FAMILY_BY_STAGE[stage]
    slug = f"ntl-clm-{family}-dec2026"
    stage_out = ctx.work_dir / stage
    stage_out.mkdir(parents=True, exist_ok=True)
    pkg_dir = stage_out / "kaggle_pkg"
    clm_out = stage_out / "clm"
    traj_out = stage_out / "traj_cnn"
    final_dir = clm_out / "final"

    markers = ("adapter/clm_adapter.safetensors", "eval_scores.npz", "traj_cnn/oof.npz")
    maybe_download_pkg(ctx, pkg_dir, slug, markers)
    if not (final_dir / "clm_adapter.safetensors").is_file() and \
       (pkg_dir / "adapter" / "clm_adapter.safetensors").is_file():
        copy_tree_clean(pkg_dir / "adapter", final_dir)
        log("materialized CLM adapter from Kaggle package")
    if not (final_dir / "eval_scores.npz").is_file() and (pkg_dir / "eval_scores.npz").is_file():
        copy_file_clean(pkg_dir / "eval_scores.npz", final_dir / "eval_scores.npz")
    if not (traj_out / "oof.npz").is_file() and (pkg_dir / "traj_cnn" / "oof.npz").is_file():
        copy_tree_clean(pkg_dir / "traj_cnn", traj_out)

    train_csv = require_data_file("train.csv", ctx.work_dir)
    syncer = start_syncer(ctx, stage_out, slug)
    ran_anything = False
    try:
        adapter_done = (final_dir / "clm_adapter.safetensors").is_file()
        eval_done = (final_dir / "eval_scores.npz").is_file()
        if adapter_done and eval_done:
            log(f"[clm:{family}] skipping training (adapter + eval_scores exist)")
        else:
            parquet = require_data_file(parquet_name, ctx.work_dir)
            clm_max_rows = int(getattr(ctx, "clm_max_rows", 0) or ctx.profile.clm_max_rows)
            dtype_clm = "bfloat16"
            try:
                import torch
                if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
                    dtype_clm = "float16"
            except Exception:
                pass
            clm_max_len = int(getattr(ctx, "clm_max_len", 0) or 384)
            # Nonzero by default on every GPU tier (4000 <70 GiB / 12000
            # >=70 GiB); explicit CLI/env 0 disables external traj rows.
            ext_traj_rows = resolve_clm_ext_traj_rows(
                ctx.profile, int(getattr(ctx, "clm_ext_traj_rows", -1)))
            clm_base = _clm_base_for(ctx)
            ext_traj_npz = final_dir / "ext_traj_scores.npz"
            cmd = [sys.executable, "-m", "ntllm.train_family_clm",
                   "--train", str(parquet), "--family", family,
                   "--backbone", str(clm_base),
                   "--output", str(clm_out),
                   "--fold", "final", "--skip-final-score",
                   "--eval-csv", str(train_csv),
                   "--max-rows", str(clm_max_rows),
                   "--max-len", str(clm_max_len),
                   "--batch-size", str(ctx.profile.clm_batch_size),
                   "--quant", ctx.profile.quant_for("clm8b"),
                   "--dtype", dtype_clm, "--save-every-steps", "200",
                   "--grad-checkpoint"]
            if family in FAMILY_HARD_PAIRS:
                cmd += ["--hard-pairs", FAMILY_HARD_PAIRS[family]]
            if ext_traj_rows > 0:
                cmd += ["--eval-external-parquet", str(parquet),
                        "--eval-external-out", str(ext_traj_npz),
                        "--eval-external-max-rows", str(ext_traj_rows)]
            if int(getattr(ctx, "clm_epochs", 0) or 0) > 0:
                cmd += ["--epochs", str(int(ctx.clm_epochs))]
            clm_attr_negatives = int(getattr(ctx, "clm_attr_negatives", -1))
            if clm_attr_negatives != -1:
                cmd += ["--attr-negatives", str(clm_attr_negatives)]
            init_backup = pkg_dir / "latest_backup"
            if ctx.resume and backup_tag(pkg_dir) == "clm" and \
               (init_backup / "clm_adapter.safetensors").is_file():
                cmd += ["--init-from", str(init_backup)]
                log("resuming CLM training from latest_backup adapter (--init-from)")
            syncer.set_watches([Watch(final_dir, ("clm_adapter.safetensors",), "clm")])
            run_cmd(cmd, label=f"clm-{family}")
            syncer.set_watches([])
            ran_anything = True
            copy_tree_clean(final_dir, pkg_dir / "adapter")
            copy_file_clean(final_dir / "eval_scores.npz", pkg_dir / "eval_scores.npz")
            copy_file_clean(final_dir / "eval_scores.csv", pkg_dir / "eval_scores.csv")
            syncer.push_now(f"clm-{family} adapter + eval_scores "
                            f"(quant={ctx.profile.quant_for('clm8b')}, "
                            f"max_rows={clm_max_rows})")

        if (traj_out / "oof.npz").is_file():
            log(f"[traj:{family}] skipping CNN (oof.npz exists)")
        else:
            eval_npz = final_dir / "eval_scores.npz"
            if not eval_npz.is_file():
                raise FileNotFoundError(f"CLM eval scores missing: {eval_npz}")
            ext_traj_npz = final_dir / "ext_traj_scores.npz"
            train_trajectory_cnn(eval_npz, train_csv, traj_out, family,
                                 ext_traj_npz=ext_traj_npz if ext_traj_npz.is_file() else None)
            ran_anything = True
            copy_tree_clean(traj_out, pkg_dir / "traj_cnn")
            syncer.push_now(f"clm-{family} trajectory CNN OOF")

        if ran_anything:
            write_json(pkg_dir / "sprint_config.json",
                       {"stage_slug": slug, "family": family,
                        "clm_base": _clm_base_for(ctx),
                        "clm_ext_traj_rows": int(
                            getattr(ctx, "clm_ext_traj_rows", -1)),
                        "profile": ctx.profile.summary(),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
            syncer.push_now(f"clm-{family} final (adapter, eval_scores, traj_cnn)")
        log(f"[clm:{family}] DONE -> {ctx.owner}/{slug}")
    finally:
        syncer.set_watches([])
        syncer.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ntllm.run_heavyweight_sprint",
        description="GPU-adaptive heavyweight sprint orchestrator with "
                    "automatic Kaggle checkpoint backup and auto-resume.")
    parser.add_argument("--stage", required=True,
                        choices=(*ALL_STAGE_CHOICES, "all"),
                        help="sprint stage to run ('all' = atlas, gemma4, qwen27b, "
                             "q14group, clm_gemini, clm_claude, clm_gpt; bonus: harrier27b, qwen3emb8b)")
    parser.add_argument("--work-dir", default="/content",
                        help="scratch/work root (default: /content on Colab)")
    parser.add_argument("--kaggle-owner", default="zhuating",
                        help="Kaggle account owning the backup datasets")
    parser.add_argument("--sync-minutes", type=float, default=15.0,
                        help="checkpoint sync interval in minutes (0 = final flush only)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted sub-stage from latest_backup "
                             "(resume.pt / latest CLM adapter) instead of restarting it; "
                             "finished sub-stages are always skipped")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore existing Kaggle dataset state and redo sub-stages "
                             "whose outputs are not already on local disk")
    parser.add_argument("--clm-epochs", type=int, default=0,
                        help="CLM epochs override (0 = train_family_clm default)")
    parser.add_argument("--clm-max-rows", type=int, default=0,
                        help="CLM max-rows override (0 = GPU profile clm_max_rows)")
    parser.add_argument("--clm-max-len", type=int, default=0,
                        help="CLM max-len override (0 = train_family_clm default)")
    parser.add_argument("--clm-attr-negatives", type=int, default=-1,
                        help="CLM attr-negatives override (-1 = all candidates)")
    parser.add_argument("--clm-ext-traj-rows", type=int, default=None,
                        help="Prompt-disjoint external rows for Trajectory CNN pretraining "
                             "(unset = NTLLM_CLM_EXT_TRAJ_ROWS, else 4000 on <70 GiB GPU / "
                             "12000 on >=70 GiB; explicit 0 disables)")
    parser.add_argument("--clm-base", default=None,
                        help="Family CLM backbone (unset = NTLLM_CLM_BASE, else "
                             "Qwen/Qwen3-8B-Base; e.g. Qwen/Qwen3-4B-Base)")
    parser.add_argument("--s1-epochs", type=int, default=None,
                        help="NextGen Stage-1 epochs (unset = NTLLM_S1_EPOCHS, else "
                             "2 on large GPU / 1 on small)")
    parser.add_argument("--s1-lr", type=float, default=None,
                        help="NextGen Stage-1 lr (unset = NTLLM_S1_LR, else 1e-4)")
    parser.add_argument("--head-type", default=None,
                        help="NextGen head type (unset = NTLLM_HEAD_TYPE, else per_layer_v2)")
    parser.add_argument("--effective-bs", type=int, default=None,
                        help="NextGen effective batch size (unset = NTLLM_EFFECTIVE_BS, else 16)")
    parser.add_argument("--boundary-tokens", type=int, default=None,
                        help="NextGen boundary tokens (unset = NTLLM_BOUNDARY_TOKENS, else 1)")
    parser.add_argument("--keep-layers", type=int, default=None,
                        help="NextGen backbone layers to keep (unset = NTLLM_KEEP_LAYERS, "
                             "else per-stage spec; 0 = all)")
    parser.add_argument("--pool-fractions", default=None,
                        help="NextGen layer pool fractions, comma-separated "
                             "(unset = NTLLM_POOL_FRACTIONS, else per-stage spec)")
    parser.add_argument("--freeze-s15", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="freeze backbone+single head in Stage-1.5 set_group "
                             "(default on; NTLLM_FREEZE_S15=0/false/no/off disables; "
                             "--no-freeze-s15 disables)")
    args = parser.parse_args(argv)
    if args.sync_minutes < 0:
        parser.error("--sync-minutes must be >= 0")
    if args.clm_epochs < 0 or args.clm_max_rows < 0 or args.clm_max_len < 0:
        parser.error("--clm-epochs/--clm-max-rows/--clm-max-len must be >= 0")
    if args.clm_attr_negatives < -1:
        parser.error("--clm-attr-negatives must be >= -1")
    if args.clm_ext_traj_rows is not None and args.clm_ext_traj_rows < -1:
        parser.error("--clm-ext-traj-rows must be >= 0 (or -1 for GPU/env default)")
    if args.s1_epochs is not None and args.s1_epochs < 0:
        parser.error("--s1-epochs must be >= 0")
    if args.effective_bs is not None and args.effective_bs < 0:
        parser.error("--effective-bs must be >= 0")
    if args.boundary_tokens is not None and args.boundary_tokens < 0:
        parser.error("--boundary-tokens must be >= 0")
    if args.keep_layers is not None and args.keep_layers < 0:
        parser.error("--keep-layers must be >= 0")
    # Resolve unset CLI values: env (explicit "0" honoured) > GPU-profile /
    # per-spec defaults. CLI always wins over env.
    try:
        profile = detect_gpu_profile()
        cli_ext = -1 if args.clm_ext_traj_rows is None else args.clm_ext_traj_rows
        args.clm_ext_traj_rows = resolve_clm_ext_traj_rows(profile, cli_ext)
        if args.clm_base is None:
            args.clm_base = _env_str("NTLLM_CLM_BASE") or DEFAULT_CLM_BASE
        if args.s1_epochs is None:
            env_val = _env_int("NTLLM_S1_EPOCHS")
            args.s1_epochs = int(env_val) if env_val is not None \
                else int(profile.s1_epochs)
        if args.s1_lr is None:
            env_lr = _env_float("NTLLM_S1_LR")
            args.s1_lr = float(env_lr) if env_lr is not None else S1_LR_DEFAULT
        if args.head_type is None:
            args.head_type = _env_str("NTLLM_HEAD_TYPE") or HEAD_TYPE_DEFAULT
        if args.effective_bs is None:
            env_bs = _env_int("NTLLM_EFFECTIVE_BS")
            args.effective_bs = int(env_bs) if env_bs is not None \
                else EFFECTIVE_BS_DEFAULT
        if args.boundary_tokens is None:
            env_bt = _env_int("NTLLM_BOUNDARY_TOKENS")
            args.boundary_tokens = int(env_bt) if env_bt is not None \
                else BOUNDARY_TOKENS_DEFAULT
        if args.keep_layers is None:
            env_kl = _env_int("NTLLM_KEEP_LAYERS")
            if env_kl is not None:
                args.keep_layers = int(env_kl)
            elif args.stage in NEXTGEN_SPECS:
                args.keep_layers = int(
                    resolve_nextgen_spec(NEXTGEN_SPECS[args.stage]).keep_layers)
        if args.pool_fractions is None and _env_present("NTLLM_POOL_FRACTIONS"):
            args.pool_fractions = os.environ.get("NTLLM_POOL_FRACTIONS")
        if args.pool_fractions is None and args.stage in NEXTGEN_SPECS:
            args.pool_fractions = _format_pool_fractions(
                resolve_nextgen_spec(NEXTGEN_SPECS[args.stage]).pool_fractions)
        if args.freeze_s15 is None:
            args.freeze_s15 = _parse_env_bool(
                "NTLLM_FREEZE_S15", FREEZE_S15_DEFAULT)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    work_dir = work_dir.resolve()
    profile = detect_gpu_profile()
    ctx = SprintContext(work_dir=work_dir, owner=args.kaggle_owner, profile=profile,
                        sync_minutes=args.sync_minutes, resume=args.resume,
                        fresh=args.fresh, clm_epochs=args.clm_epochs,
                        clm_max_rows=args.clm_max_rows, clm_max_len=args.clm_max_len,
                        clm_attr_negatives=args.clm_attr_negatives,
                        clm_ext_traj_rows=args.clm_ext_traj_rows,
                        clm_base=args.clm_base, s1_epochs=args.s1_epochs,
                        s1_lr=args.s1_lr, head_type=args.head_type,
                        effective_bs=args.effective_bs,
                        boundary_tokens=args.boundary_tokens,
                        keep_layers=args.keep_layers,
                        pool_fractions=args.pool_fractions,
                        freeze_s15=args.freeze_s15)
    write_json(work_dir / "sprint_config.json",
               {"stage": args.stage, "work_dir": str(work_dir),
                "kaggle_owner": args.kaggle_owner,
                "sync_minutes": args.sync_minutes, "resume": args.resume,
                "fresh": args.fresh, "profile": profile.summary(),
                "clm_epochs": args.clm_epochs, "clm_max_rows": args.clm_max_rows,
                "clm_max_len": args.clm_max_len,
                "clm_attr_negatives": args.clm_attr_negatives,
                "clm_ext_traj_rows": ctx.clm_ext_traj_rows,
                "clm_base": ctx.clm_base,
                "s1_epochs": ctx.s1_epochs, "s1_lr": ctx.s1_lr,
                "head_type": ctx.head_type, "effective_bs": ctx.effective_bs,
                "boundary_tokens": ctx.boundary_tokens,
                "keep_layers": ctx.keep_layers,
                "pool_fractions": (list(ctx.pool_fractions)
                                   if isinstance(ctx.pool_fractions, tuple)
                                   else ctx.pool_fractions),
                "freeze_s15": ctx.freeze_s15,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"stage={args.stage} work_dir={work_dir} owner={args.kaggle_owner} "
        f"sync={args.sync_minutes:g}min resume={args.resume} fresh={args.fresh}")
    log(f"GPU profile: {json.dumps(profile.summary(), sort_keys=True)}")

    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        log(f"===== STAGE {stage} =====")
        if stage == "atlas":
            run_atlas_stage(ctx)
        elif stage in NEXTGEN_SPECS:
            run_nextgen_stage(ctx, NEXTGEN_SPECS[stage])
        else:
            run_clm_stage(ctx, stage)
    log(f"ALL DONE: {', '.join(stages)}")


if __name__ == "__main__":
    main()
