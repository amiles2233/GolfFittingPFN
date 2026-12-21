"""Run directories: every run keeps the configs it read, its seed and the code version."""

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from golfpfn.config import CONFIG_DIR

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()

    return {"sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def start_run(name: str, info: dict[str, Any], overwrite: bool = False) -> Path:
    """Create runs/<name>/ with a copy of configs/ and manifest.json; return the directory."""
    run = RUNS / name
    if run.exists():
        if not overwrite:
            raise FileExistsError(f"{run} exists; pass overwrite to replace it")
        shutil.rmtree(run)
    run.mkdir(parents=True)
    shutil.copytree(CONFIG_DIR, run / "configs")
    manifest = {"created": datetime.now(UTC).isoformat(timespec="seconds"), **git_state(), **info}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run
