"""Download, hashing and unpacking helpers shared by the builders."""

from __future__ import annotations

import hashlib
import html
import http.cookiejar
import logging
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional

from .sources import IGNORED_DIRS, IGNORED_NAMES, DriveZip, HFDataset

log = logging.getLogger(__name__)


class DataError(RuntimeError):
    """A download, build or verification step failed."""


def sha256_file(path: Path) -> str:
    """sha256 of a file's content (a symlink is followed: its target's content is hashed)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ignored(rel: str) -> bool:
    """True for paths that are never data (macOS metadata, Hugging Face's local cache)."""
    parts = PurePosixPath(rel).parts
    return any(p in IGNORED_DIRS for p in parts[:-1]) or parts[-1] in IGNORED_NAMES


def walk_files(root: Path) -> Iterable[str]:
    """Relative POSIX paths of every regular file under root, following directory symlinks."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_file():
                yield path.relative_to(root).as_posix()


# --- Google Drive ---------------------------------------------------------------------------------------------

_DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
_UA = "Mozilla/5.0 (X11; Linux x86_64) fish-realtime-interaction-eval"


def _drive_stdlib(file_id: str, dest: Path) -> None:
    """Download a public Drive file, following the "can't scan this file for viruses" confirmation page."""
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    url = _DRIVE_URL.format(id=file_id)
    for _ in range(3):
        request = urllib.request.Request(url, headers={"User-Agent": _UA})
        with opener.open(request, timeout=120) as response:
            if "text/html" not in response.headers.get("Content-Type", ""):
                with dest.open("wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                return
            page = response.read(4 << 20).decode("utf-8", "replace")
        form = re.search(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"', page)
        if not form:
            title = re.search(r"<title>(.*?)</title>", page, re.S)
            raise DataError(f"Google Drive refused file {file_id}: {html.unescape(title.group(1)) if title else 'no download link'}"
                            " (if it is a download quota, try again later or download the zip by hand; see data/README.md)")
        fields = {html.unescape(n): html.unescape(v)
                  for n, v in re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', page)}
        url = html.unescape(form.group(1)) + "?" + urllib.parse.urlencode(fields)
    raise DataError(f"Google Drive kept returning a confirmation page for file {file_id}")


def _drive_gdown(file_id: str, dest: Path) -> None:
    import gdown

    out = gdown.download(id=file_id, output=str(dest), quiet=False)
    if not out or not dest.is_file():
        raise DataError(f"gdown could not download Google Drive file {file_id}")


def fetch_drive(spec: DriveZip, dest: Path) -> Path:
    """Download one release zip from Google Drive unless ``dest`` already holds it.

    Uses gdown when it is installed, otherwise the standard library. A zip whose sha256 differs from the pin
    (the authors re-uploaded it) is used with a warning: every extracted file is still checked against the
    reference checksums.
    """
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.unlink(missing_ok=True)
        started = time.time()
        try:
            import gdown  # noqa: F401
            use_gdown = os.environ.get("FDB_DRIVE_NO_GDOWN", "") in ("", "0")
        except ImportError:
            use_gdown = False
        log.info("downloading %s.zip (%.0f MB) from Google Drive%s", spec.subset, spec.size / 1e6,
                 " with gdown" if use_gdown else "")
        (_drive_gdown if use_gdown else _drive_stdlib)(spec.file_id, tmp)
        tmp.replace(dest)
        log.info("downloaded %s.zip in %.0f s", spec.subset, time.time() - started)
    actual = sha256_file(dest)
    if actual != spec.sha256:
        log.warning("%s: sha256 %s differs from the pinned zip %s (re-uploaded?); its files are checked one by one",
                    dest.name, actual[:12], spec.sha256[:12])
    return dest


def extract_subset(archive: Path, subset: str, out: Path) -> int:
    """Unpack ``<subset>/...`` from a release zip into ``out/<subset>/``, skipping macOS metadata.

    Returns the number of files written. Members outside ``<subset>/`` or with unsafe paths are an error.
    """
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() or ignored(info.filename):
                continue
            if name.is_absolute() or ".." in name.parts or name.parts[0] != subset:
                raise DataError(f"{archive.name}: unexpected member {info.filename!r}")
            dest = out.joinpath(*name.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:  # zipfile checks each member's CRC-32
                shutil.copyfileobj(src, dst, 1 << 20)
            count += 1
    return count


# --- Hugging Face ---------------------------------------------------------------------------------------------

def _gated_message(spec: HFDataset, exc: Exception) -> str:
    return (f"cannot download {spec.repo} ({type(exc).__name__}). The CANDOR subsets of Full-Duplex-Bench v1.0 are "
            f"gated by BetterUp under the CANDOR Corpus License:\n"
            f"  1. sign in to Hugging Face, open {spec.url}, fill in the access form and accept the license;\n"
            f"  2. once approved, set HF_TOKEN to a token of that account (or run `hf auth login`);\n"
            f"  3. run again.\n"
            f"To prepare v1.0 without the two CANDOR subsets for now, set FDB_SKIP_CANDOR=1 "
            f"(those subsets are then left out of every v1.0 result).")


def fetch_hf_snapshot(spec: HFDataset, local_dir: Path, patterns: Optional[Iterable[str]] = None,
                      gated: bool = False) -> Path:
    """Download the pinned commit of a Hugging Face dataset (optionally only matching files) into local_dir."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise DataError("huggingface_hub is required to download the Hugging Face datasets "
                        "(pip install huggingface_hub)") from exc
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
    except ImportError:  # older huggingface_hub
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
    started = time.time()
    try:
        snapshot_download(repo_id=spec.repo, repo_type="dataset", revision=spec.revision,
                          allow_patterns=list(patterns) if patterns else None, local_dir=str(local_dir),
                          max_workers=8)
    except RevisionNotFoundError as exc:
        raise DataError(f"{spec.repo}: the pinned revision {spec.revision} is no longer available"
                        + (" (BetterUp may have removed clips; see the removals log at "
                           "https://huggingface.co/datasets/betterup/candor-tabular)" if gated else "")) from exc
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        if gated:
            raise DataError(_gated_message(spec, exc)) from exc
        raise DataError(f"cannot download {spec.repo}: {exc}") from exc
    shutil.rmtree(Path(local_dir) / ".cache", ignore_errors=True)
    log.info("downloaded %s@%s in %.0f s", spec.repo, spec.revision[:10], time.time() - started)
    return Path(local_dir)
