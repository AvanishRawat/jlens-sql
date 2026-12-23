"""Pinned settings and the run log."""

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # the repo; install with `pip install -e .`


def load_pinned() -> dict:
    return yaml.safe_load((ROOT / "configs/pinned.yaml").read_text(encoding="utf-8"))


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def new_run(name: str, config: dict) -> Path:
    """Create runs/<time>_<name>/ and log its config, seed, commit and library versions."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / f"{stamp}_{name}"
    (run_dir / "scores").mkdir(parents=True)
    info = {
        "name": name,
        "started_utc": stamp,
        "git": git_state(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "transformers", "pyarrow", "numpy")},
        "config": config,
    }
    (run_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return run_dir


def open_run(name: str, config: dict, root: Path | None = None) -> Path:
    """Open a run that may take several Colab sessions: create it, or continue it.

    Refuses to continue with a different config, so one run can't mix settings. Every session
    is logged with its own commit and library versions.
    """
    run_dir = Path(root or ROOT / "runs") / name
    path = run_dir / "run.json"
    (run_dir / "scores").mkdir(parents=True, exist_ok=True)
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"name": name, "config": config, "sessions": []}
    if info["config"] != json.loads(json.dumps(config)):
        raise ValueError(f"{run_dir} was started with a different config; use a new run name")
    info["sessions"].append({
        "started_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "git": git_state(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "transformers", "pyarrow", "numpy")},
    })
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return run_dir


def log_result(run_dir: Path, results: dict) -> None:
    path = run_dir / "run.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["results"] = results
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
