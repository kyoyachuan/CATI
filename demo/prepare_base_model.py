#!/usr/bin/env python3
"""
Stage the pinned ByteDance/Sa2VA-1B base model and overlay the MISA inference file.

Adapted from ../evaluation/prepare_base_model.py so that demo/ is self-contained
when deployed to a Hugging Face Space, while staying idempotent across restarts.

Usage:
    python prepare_base_model.py --out ./base_model
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import logging
import os
import shutil
import sys
import uuid
from pathlib import Path

BASE_REPO = "ByteDance/Sa2VA-1B"
BASE_REVISION = "1059a41774e0541f4d2a333ae8e9b97b64901f89"
MARKER_FILENAME = ".misa_staged_revision"

logger = logging.getLogger(__name__)


def _default_overlay_dir() -> Path:
    here = Path(__file__).resolve().parent
    local_overlay = here / "overlay"
    if local_overlay.is_dir():
        return local_overlay
    eval_overlay = here.parent / "evaluation" / "overlay"
    if eval_overlay.is_dir():
        return eval_overlay
    return local_overlay


def _compute_overlay_signature(overlay_dir: Path) -> str:
    """Compute a deterministic SHA-256 signature of all regular files in overlay_dir."""
    hasher = hashlib.sha256()
    resolved_root = overlay_dir.resolve()
    root_prefix = str(resolved_root) + os.sep
    for entry in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_file():
            continue
        resolved = entry.resolve()
        if not str(resolved).startswith(root_prefix):
            raise ValueError(f"Overlay file escapes overlay directory: {entry.name}")
        hasher.update(entry.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(resolved.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _expected_marker(repo_id: str, revision: str, overlay_dir: Path) -> str:
    sig = _compute_overlay_signature(overlay_dir)
    return f"{repo_id}@{revision}\noverlay_sha256={sig}\n"


def is_base_model_staged(
    out_dir: str | Path,
    overlay_dir: str | Path | None = None,
    repo_id: str = BASE_REPO,
    revision: str = BASE_REVISION,
) -> bool:
    """Return True if out_dir already contains the expected patched revision."""
    out_path = Path(out_dir).resolve()
    ov_path = Path(overlay_dir).resolve() if overlay_dir else _default_overlay_dir()
    marker_path = out_path / MARKER_FILENAME
    if not out_path.is_dir() or not marker_path.is_file() or not ov_path.is_dir():
        return False
    try:
        actual = marker_path.read_text(encoding="utf-8")
        expected = _expected_marker(repo_id, revision, ov_path)
    except OSError:
        return False
    return actual == expected and (out_path / "config.json").is_file()


def prepare_base_model(
    out_dir: str | Path = "./base_model",
    overlay_dir: str | Path | None = None,
    repo_id: str = BASE_REPO,
    revision: str = BASE_REVISION,
    force: bool = False,
) -> Path:
    """Download the pinned base repo snapshot and apply the MISA overlay files.

    Staging writes to a sibling temporary directory first and swaps it into place
    so interrupted runs never leave a half-patched model directory.
    """
    out_path = Path(out_dir).resolve()
    ov_path = Path(overlay_dir).resolve() if overlay_dir else _default_overlay_dir()

    if not ov_path.is_dir():
        raise FileNotFoundError(f"Overlay directory not found: {ov_path}")

    if not force and is_base_model_staged(out_path, ov_path, repo_id, revision):
        logger.info("Base model already staged at %s", out_path)
        return out_path

    from huggingface_hub import snapshot_download

    logger.info("Fetching %s at revision %s", repo_id, revision)
    token = os.environ.get("HF_TOKEN") or None
    snapshot = Path(
        snapshot_download(repo_id=repo_id, revision=revision, token=token)
    ).resolve()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = out_path.parent / f".{out_path.name}.staging-{uuid.uuid4().hex}"

    try:
        shutil.copytree(snapshot, staging_path, symlinks=False)
        logger.info("Copied base snapshot to temporary staging dir")

        ov_root = ov_path.resolve()
        ov_prefix = str(ov_root) + os.sep
        staging_prefix = str(staging_path.resolve()) + os.sep

        replaced = 0
        for entry in sorted(ov_root.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file():
                continue
            src = entry.resolve()
            if not str(src).startswith(ov_prefix):
                raise ValueError(f"Invalid overlay path: {entry.name}")

            safe_name = os.path.basename(entry.name)
            dst = (staging_path / safe_name).resolve()
            if not str(dst).startswith(staging_prefix):
                raise ValueError(f"Invalid destination path: {safe_name}")
            if not dst.exists():
                raise RuntimeError(
                    f"{safe_name} is not part of {repo_id} at revision {revision}; "
                    "the overlay does not match the base model."
                )
            if filecmp.cmp(src, dst, shallow=False):
                logger.warning("%s is identical to the base file", safe_name)
            shutil.copy2(src, dst)
            logger.info("Replaced %s", safe_name)
            replaced += 1

        if replaced == 0:
            raise RuntimeError(f"No overlay files found in {ov_path}")

        marker = _expected_marker(repo_id, revision, ov_path)
        (staging_path / MARKER_FILENAME).write_text(marker, encoding="utf-8")

        if out_path.exists():
            shutil.rmtree(out_path)
        staging_path.rename(out_path)
        logger.info("Staged patched base model to %s (%d file(s) replaced)", out_path, replaced)
        return out_path
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        raise


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        default="./base_model",
        help="Directory to stage the patched base model in.",
    )
    parser.add_argument(
        "--overlay",
        default=None,
        help="Directory of replacement overlay files (defaults to ./overlay).",
    )
    parser.add_argument("--repo", default=BASE_REPO, help="Base HF repository ID.")
    parser.add_argument(
        "--revision",
        default=BASE_REVISION,
        help="Pinned commit hash of the base repository.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-stage even if the target directory already matches.",
    )
    args = parser.parse_args()

    try:
        staged = prepare_base_model(
            out_dir=args.out,
            overlay_dir=args.overlay,
            repo_id=args.repo,
            revision=args.revision,
            force=args.force,
        )
    except Exception as exc:
        sys.exit(f"[fatal] {exc}")

    print(f"\n[done] Patched base model ready at {staged}")


if __name__ == "__main__":
    main()
