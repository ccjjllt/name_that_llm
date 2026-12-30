#!/usr/bin/env python3
"""Auto-grab high-tier Colab GPUs via colab-bridge without disturbing active sessions.

Intended to be executed with colab-bridge's Python environment:
  /Users/zhaohuaxiang/ccjjllt/colab-brige/.venv/bin/python scripts/auto_grab_colab_gpu.py \
      --account showcmile --interval 600 --busy-interval 300

Behavior:
- Acquires an exclusive process lock so two grabbers never collide on the same account.
- Before every round and before every GPU candidate, checks live `active_assignments`.
  If any session is already running on the account, skips probing immediately (zero interference).
- Probes only requested high-tier GPUs in priority order (default: G4, H100, A100:hm, A100, L4).
- On success, saves session info to `--result-file`, sends a keepalive ping, prints
  `GRABBED_GPU_JSON=...` to stdout, and exits with code 0 so a supervising agent wakes immediately.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from colab_bridge.colab_client import ColabManager
from colab_bridge.config import apply_proxy_env

DEFAULT_GPUS = "G4,H100,A100:hm,A100,L4"
DEFAULT_PROXY = "http://127.0.0.1:7897"
ALLOWED_HIGH_GPUS = {"G4", "H100", "A100", "L4"}
TRANSIENT_NET_MARKERS = (
    "nameresolutionerror",
    "connecttimeouterror",
    "readtimeouterror",
    "connectionerror",
    "proxyerror",
    "ssleoferror",
    "sslerror",
    "max retries exceeded",
    "connection aborted",
    "remotedisconnected",
    "temporarily unavailable",
    "timed out",
    "nodename nor servname",
)

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_gpu_specs(spec_str: str) -> list[tuple[str, bool]]:
    specs: list[tuple[str, bool]] = []
    for raw in spec_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            gpu_part, mode_part = tok.split(":", 1)
            gpu = gpu_part.strip().upper()
            high_mem = mode_part.strip().lower() in {"hm", "high", "high_mem", "true", "1"}
        else:
            gpu = tok.upper()
            high_mem = False
        if gpu not in ALLOWED_HIGH_GPUS:
            raise ValueError(
                f"Unsupported or non-high-tier GPU {gpu!r}; allowed: {sorted(ALLOWED_HIGH_GPUS)}"
            )
        specs.append((gpu, high_mem))
    if not specs:
        raise ValueError("No valid GPU targets specified.")
    return specs


def _log(msg: str, log_file: Path | None) -> None:
    line = f"[{_ts()}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _sleep_interruptible(seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while not _STOP_REQUESTED:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(2.0, rem))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _is_transient_net_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(m in msg for m in TRANSIENT_NET_MARKERS)


def _configure_proxy(proxy_url: str | None) -> str | None:
    """Apply explicit proxy if reachable (prevents oauth2 direct-connect timeouts)."""
    candidate = (proxy_url or os.environ.get("COLAB_PROXY") or "").strip()
    if candidate.lower() in {"none", "off", "direct"}:
        candidate = ""
    if candidate:
        parsed = urlparse(candidate)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 7897
        reachable = False
        try:
            with socket.create_connection((host, port), timeout=1.5):
                reachable = True
        except OSError:
            reachable = False
        if reachable:
            os.environ["COLAB_PROXY"] = candidate
            os.environ["HTTP_PROXY"] = candidate
            os.environ["HTTPS_PROXY"] = candidate
            os.environ["http_proxy"] = candidate
            os.environ["https_proxy"] = candidate
            apply_proxy_env(force_refresh=True)
            return candidate
    apply_proxy_env(force_refresh=True)
    return os.environ.get("HTTPS_PROXY") or os.environ.get("COLAB_PROXY")


def _check_idle(mgr: ColabManager, account: str) -> tuple[bool, dict[str, Any]]:
    ccu = mgr.get_ccu_info(account)
    active = int(getattr(ccu, "assignments_count", 0) or 0)
    balance = float(getattr(ccu, "current_balance", 0.0) or 0.0)
    burn_rate = float(getattr(ccu, "consumption_rate_hourly", 0.0) or 0.0)
    eligible = list(getattr(ccu, "eligible_gpus", []) or [])
    info = {
        "active_assignments": active,
        "credits_balance": balance,
        "burn_rate_per_hr": burn_rate,
        "eligible_gpus": eligible,
    }
    return active == 0, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-grab high-tier Colab GPU via colab-bridge.")
    parser.add_argument("--account", default="showcmile", help="Colab account name (default: showcmile)")
    parser.add_argument("--gpus", default=DEFAULT_GPUS, help=f"Priority GPU list (default: {DEFAULT_GPUS})")
    parser.add_argument("--session-prefix", default="ntllm-auto", help="Session name prefix")
    parser.add_argument("--interval", type=float, default=600.0, help="Seconds between rounds after all-503 (default: 600)")
    parser.add_argument("--busy-interval", type=float, default=300.0, help="Seconds between checks when account is busy (default: 300)")
    parser.add_argument("--initial-delay", type=float, default=0.0, help="Initial sleep seconds before round 1")
    parser.add_argument("--max-hours", type=float, default=72.0, help="Max runtime hours before exiting (0 = unlimited)")
    parser.add_argument("--assign-retries", type=int, default=0, help="COLAB_CLI_ASSIGN_RETRIES per GPU attempt (default: 0)")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help=f"Preferred HTTP proxy if reachable, or 'none' (default: {DEFAULT_PROXY})")
    parser.add_argument("--once", action="store_true", help="Run at most one probing round and exit (0=grabbed, 1=not grabbed)")
    parser.add_argument("--log-file", type=Path, default=None, help="Optional append log path")
    parser.add_argument("--result-file", type=Path, default=None, help="Optional JSON path written on grab success")
    parser.add_argument("--lock-file", type=Path, default=None, help="Exclusive lock path to prevent duplicate grabbers")
    parser.add_argument("--dry-run", action="store_true", help="Verify account/quota/config and exit without requesting a GPU")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, args.assign_retries))
    os.environ.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
    active_proxy = _configure_proxy(args.proxy)

    specs = _parse_gpu_specs(args.gpus)

    lock_fh = None
    if args.lock_file is not None:
        args.lock_file.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = args.lock_file.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fh.write(f"{os.getpid()}\n")
            lock_fh.flush()
        except BlockingIOError:
            _log(f"Another grabber already holds lock {args.lock_file}; exiting.", args.log_file)
            return 2

    try:
        mgr = ColabManager()
        is_idle, info = _check_idle(mgr, args.account)
        spec_desc = ", ".join(f"{g}{':hm' if hm else ''}" for g, hm in specs)
        _log(
            f"Initialized grabber account={args.account} targets=[{spec_desc}] "
            f"interval={args.interval:.0f}s busy_interval={args.busy_interval:.0f}s "
            f"assign_retries={args.assign_retries} proxy={active_proxy or 'direct'} | idle={is_idle} "
            f"active={info['active_assignments']} balance={info['credits_balance']:.2f} CU "
            f"eligible={info['eligible_gpus']}",
            args.log_file,
        )
        if args.dry_run:
            return 0

        if args.initial_delay > 0:
            _log(f"Initial delay {args.initial_delay:.0f}s before round 1.", args.log_file)
            _sleep_interruptible(args.initial_delay)

        start_mono = time.monotonic()
        max_sec = args.max_hours * 3600.0 if args.max_hours > 0 else None
        round_idx = 0
        consecutive_fatal = 0

        while not _STOP_REQUESTED:
            if max_sec is not None and (time.monotonic() - start_mono) >= max_sec:
                _log(f"Reached max_hours={args.max_hours}; stopping without GPU.", args.log_file)
                return 3

            round_idx += 1
            try:
                is_idle, info = _check_idle(mgr, args.account)
                consecutive_fatal = 0
            except Exception as exc:
                if _is_transient_net_error(exc):
                    refreshed = _configure_proxy(args.proxy)
                    _log(
                        f"Round #{round_idx} transient network error (sleep/offline safe, "
                        f"proxy={refreshed or 'direct'}): {str(exc).splitlines()[0][:180]}",
                        args.log_file,
                    )
                    if args.once:
                        return 1
                    _sleep_interruptible(args.busy_interval)
                    continue
                consecutive_fatal += 1
                _log(f"Round #{round_idx} CCU check failed ({consecutive_fatal}/20): {exc}", args.log_file)
                if args.once or consecutive_fatal >= 20:
                    return 4
                _sleep_interruptible(args.busy_interval)
                continue

            if not is_idle:
                _log(
                    f"Round #{round_idx} skipped: account={args.account} busy "
                    f"(active={info['active_assignments']}, balance={info['credits_balance']:.2f} CU). "
                    f"Next check in {args.busy_interval:.0f}s.",
                    args.log_file,
                )
                if args.once:
                    return 1
                _sleep_interruptible(args.busy_interval)
                continue

            eligible_set = {g.upper() for g in info["eligible_gpus"]}
            hit_busy = False
            round_results: list[str] = []

            for gpu, high_mem in specs:
                if _STOP_REQUESTED:
                    break
                if eligible_set and gpu not in eligible_set:
                    round_results.append(f"{gpu}:ineligible")
                    continue

                # Re-check active_assignments right before each candidate to avoid 412 collisions.
                try:
                    still_idle, cur_info = _check_idle(mgr, args.account)
                except Exception as exc:
                    _log(f"Round #{round_idx} pre-probe CCU check error before {gpu}: {exc}", args.log_file)
                    still_idle = True
                    cur_info = info

                if not still_idle:
                    _log(
                        f"Round #{round_idx} paused before {gpu}: another session became active "
                        f"(active={cur_info['active_assignments']}).",
                        args.log_file,
                    )
                    hit_busy = True
                    break

                label = f"{gpu}{'-hm' if high_mem else ''}"
                sess_name = f"{args.session_prefix}-{label.lower()}"
                t0 = time.monotonic()
                try:
                    res = mgr.start_session(
                        account=args.account,
                        session=sess_name,
                        gpu=gpu,
                        high_mem=high_mem,
                        keep_alive=False,
                    )
                    dt = time.monotonic() - t0
                    endpoint = str(res.get("endpoint", ""))
                    if endpoint:
                        try:
                            mgr.ping_keep_alive(args.account, endpoint)
                        except Exception:
                            pass
                    payload = {
                        "grabbed_at": _ts(),
                        "round": round_idx,
                        "elapsed_s": round(dt, 2),
                        "account": args.account,
                        "session": res.get("session", sess_name),
                        "endpoint": endpoint,
                        "hardware": res.get("hardware", gpu),
                        "shape": res.get("shape", ""),
                        "high_mem_requested": high_mem,
                        "credits_balance": cur_info["credits_balance"],
                        "raw": res,
                    }
                    if args.result_file is not None:
                        _atomic_write_json(args.result_file, payload)
                    _log(
                        f"SUCCESS Round #{round_idx}: grabbed {payload['hardware']} "
                        f"({payload['shape']}) session={payload['session']} "
                        f"endpoint={endpoint} in {dt:.1f}s!",
                        args.log_file,
                    )
                    print("GRABBED_GPU_JSON=" + json.dumps(payload, ensure_ascii=False), flush=True)
                    return 0
                except Exception as exc:
                    dt = time.monotonic() - t0
                    msg = str(exc)
                    if "412" in msg or "too many active sessions" in msg.lower():
                        round_results.append(f"{label}:412({dt:.0f}s)")
                        hit_busy = True
                        break
                    if "503" in msg or "unavailable" in msg.lower():
                        round_results.append(f"{label}:503({dt:.0f}s)")
                    else:
                        short_err = msg.splitlines()[0][:120]
                        round_results.append(f"{label}:err({dt:.0f}s:{short_err})")

            wait_s = args.busy_interval if hit_busy else args.interval
            _log(
                f"Round #{round_idx} done: [{', '.join(round_results)}] | "
                f"balance={info['credits_balance']:.2f} CU | next in {wait_s:.0f}s.",
                args.log_file,
            )
            if args.once:
                return 1
            _sleep_interruptible(wait_s)

        _log("Stop signal received; exiting cleanly.", args.log_file)
        return 130
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
