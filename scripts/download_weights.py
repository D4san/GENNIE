#!/usr/bin/env python3
"""Download and verify the frozen GENNIE v1.0.0 PyTorch checkpoint.

Uses only the Python standard library so it can run in any environment before
or after installing the package. The checkpoint is excluded from Git because
it exceeds GitHub's 100 MB per-file limit (108,711,734 bytes).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

WEIGHTS_FILENAME: str = "gennie_trappist1_prism_v1.pt"
WEIGHTS_SIZE_BYTES: int = 108_711_734
WEIGHTS_SHA256: str = (
    "231703a22ee4c7c550cc0098f18b84ef414f91f88fa31a5ffff87155ffb12eee"
)
DEFAULT_RELEASE_URL: str = (
    "https://github.com/D4san/GENNIE/releases/download/v1.0.0/"
    + WEIGHTS_FILENAME
)
DEFAULT_OUTPUT_PATH: Path = (
    Path(__file__).resolve().parents[1] / "model-parameters" / WEIGHTS_FILENAME
)


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_weights(path: Path) -> tuple[bool, str]:
    """Check existence, byte size, and SHA-256 checksum of the checkpoint."""
    if not path.exists():
        return False, f"File not found: {path}"
    size = path.stat().st_size
    if size != WEIGHTS_SIZE_BYTES:
        return (
            False,
            f"Size mismatch: got {size:,} bytes, "
            f"expected {WEIGHTS_SIZE_BYTES:,}.",
        )
    digest = sha256_file(path)
    if digest != WEIGHTS_SHA256:
        return (
            False,
            f"SHA-256 mismatch: got {digest}, expected {WEIGHTS_SHA256}.",
        )
    return True, f"OK ({size:,} bytes, SHA-256 {digest})"


def _print_progress(block_num: int, block_size: int, total_size: int) -> None:
    """Simple single-line progress display for urllib downloads."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, 100.0 * downloaded / total_size)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(
            f"\rDownloading: {pct:5.1f}% "
            f"({mb_done:5.1f} / {mb_total:5.1f} MB)",
            end="",
        )
    else:
        mb_done = downloaded / (1024 * 1024)
        print(f"\rDownloading: {mb_done:5.1f} MB", end="")


def main(argv: list[str] | None = None) -> int:
    """Download, stage locally, or verify ``gennie_trappist1_prism_v1.pt``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the checkpoint file.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_RELEASE_URL,
        help="Download URL (defaults to the GitHub Release v1.0.0 asset).",
    )
    parser.add_argument(
        "--from-local",
        type=Path,
        default=None,
        help="Copy the checkpoint from a local file instead of downloading.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing checkpoint without downloading or copying.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing file even if it already passes verification.",
    )
    args = parser.parse_args(argv)
    target = args.output.resolve()

    if args.verify_only:
        ok, msg = verify_weights(target)
        print(f"{WEIGHTS_FILENAME}: {msg}")
        return 0 if ok else 1

    if target.exists() and not args.force:
        ok, msg = verify_weights(target)
        if ok:
            print(f"Already staged and verified: {target}\n  {msg}")
            return 0
        print(f"Existing file failed verification ({msg}); replacing...")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    try:
        if args.from_local is not None:
            src = args.from_local.resolve()
            if not src.exists():
                print(f"Local source not found: {src}", file=sys.stderr)
                return 1
            print(f"Copying {src} -> {target} ...")
            shutil.copy2(src, tmp_path)
        else:
            print(f"Fetching {args.url} ...")
            urllib.request.urlretrieve(
                args.url, tmp_path, reporthook=_print_progress
            )
            print()

        ok, msg = verify_weights(tmp_path)
        if not ok:
            tmp_path.unlink(missing_ok=True)
            print(
                f"Verification failed after transfer: {msg}", file=sys.stderr
            )
            return 1
        tmp_path.replace(target)
        print(f"Staged successfully: {target}\n  {msg}")
        return 0
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"\nFailed to obtain weights: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
