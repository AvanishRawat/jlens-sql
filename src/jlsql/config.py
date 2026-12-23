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


def log_result(run_dir: Path, results: dict) -> None:
    path = run_dir / "run.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["results"] = results
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
