"""The pinned, patched Cekura harness: clone, check out the pinned commit, apply the adapter patch, sync its
environment with uv (the harness needs Python 3.12-3.13 and its own locked dependencies)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from fish_realtime_interaction_eval.cekura import COMMIT, PATCH, REPO_URL

log = logging.getLogger(__name__)


def uv_binary() -> str:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise SystemExit("Cekura needs uv (https://docs.astral.sh/uv/; e.g. `pip install uv`), or set UV=/path/to/uv")
    return uv


def harness_dir(data_root: Path) -> Path:
    """$CEKURA_BENCH_DIR, else cekura-bench-<commit> next to the Cekura data directory."""
    env = os.environ.get("CEKURA_BENCH_DIR")
    if env:
        return Path(env)
    return Path(data_root).resolve().parent / f"cekura-bench-{COMMIT[:7]}"


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True, text=True)


def apply_patch(repo: Path) -> str:
    """Apply the adapter patch once. Returns "applied" or "already applied"."""
    if _git(repo, "apply", "--reverse", "--check", str(PATCH), check=False).returncode == 0:
        return "already applied"
    res = _git(repo, "apply", "--check", str(PATCH), check=False)
    if res.returncode != 0:
        raise SystemExit(f"{PATCH.name} does not apply to {repo} (local changes?): {res.stderr.strip()[:500]}")
    _git(repo, "apply", str(PATCH))
    return "applied"


def ensure_harness(repo: Optional[Path] = None, data_root: Optional[Path] = None) -> Path:
    """Clone (if needed), pin, patch and sync the harness. Returns its turn-taking-bench directory."""
    repo = Path(repo) if repo else harness_dir(data_root)
    if not (repo / ".git").exists():
        log.warning("cloning %s into %s", REPO_URL, repo)
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", REPO_URL, str(repo)], check=True)
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if head != COMMIT:
        if _git(repo, "cat-file", "-e", f"{COMMIT}^{{commit}}", check=False).returncode != 0:
            _git(repo, "fetch", "--quiet", "origin")
        res = _git(repo, "checkout", "--quiet", COMMIT, check=False)
        if res.returncode != 0:
            raise SystemExit(f"cannot check out {COMMIT[:7]} in {repo}: {res.stderr.strip()[:500]}")
    state = apply_patch(repo)
    log.info("cekura harness %s at %s, patch %s", repo, COMMIT[:7], state)
    tb = repo / "turn-taking-bench"
    subprocess.run([uv_binary(), "sync", "--locked", "--extra", "s2s"], cwd=tb, check=True,
                   stdout=subprocess.DEVNULL if not log.isEnabledFor(logging.INFO) else None)
    return tb
