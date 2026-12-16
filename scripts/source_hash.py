"""Compute a deterministic SHA-256 fingerprint of all native CUDA/C++ sources.

Pure Python stdlib — safe to invoke from CI and install scripts before any
third-party packages are installed:

    python3 scripts/source_hash.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

_SOURCE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("csrc", ("CMakeLists.txt", "*.cu", "*.cuh", "*.cpp", "*.hpp", "*.h")),
    ("third_party/colabfold-cuda/grad", ("*.cuh", "*.cu", "*.h")),
    ("third_party/colabfold-cuda/af2/src", ("*.cu", "*.cuh", "*.cpp", "*.hpp", "*.h")),
)

_EXTRA_FILES: tuple[str, ...] = (
    "third_party/colabfold-cuda/build.sh",
)


def compute_source_hash(repo_root: Path = REPO_ROOT) -> str:
    """Return a 16-character hex SHA-256 digest covering all native C++/CUDA sources."""
    files: set[Path] = set()
    for rel_dir, patterns in _SOURCE_PATTERNS:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for pat in patterns:
            for p in base.rglob(pat):
                if p.is_file():
                    files.add(p)

    for rel_file in _EXTRA_FILES:
        p = repo_root / rel_file
        if p.is_file():
            files.add(p)

    if not files:
        raise FileNotFoundError(f"No native source files found under {repo_root}")

    h = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.relative_to(repo_root).as_posix()):
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def main() -> int:
    try:
        print(compute_source_hash())
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
