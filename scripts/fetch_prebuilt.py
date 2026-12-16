"""Fetch and verify prebuilt native binaries (`_core` and optional `cf-af2`) from GitHub Releases.

Pure stdlib so it works before compiling anything and without a local CUDA toolkit:

    python3 scripts/fetch_prebuilt.py [--with-cf-af2] [--cuda cuda12|cuda13] [--repo owner/name]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import shutil
import stat
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from source_hash import compute_source_hash  # noqa: E402

DEFAULT_REPO = "sanjyotshenoy/bindcraft2-cuda"


def detect_cuda_major(explicit: str | None = None) -> str:
    """Detect installed JAX CUDA major ('cuda12' or 'cuda13') from package metadata."""
    if explicit:
        val = explicit.strip().lower()
        if val in ("12", "cuda12", "cu12"):
            return "cuda12"
        if val in ("13", "cuda13", "cu13"):
            return "cuda13"
        raise ValueError(f"Unsupported --cuda value: {explicit!r} (expected cuda12 or cuda13)")

    for pkg, major in (
        ("jax-cuda13-plugin", "cuda13"),
        ("nvidia-cublas", "cuda13"),
        ("cuequivariance-ops-cu13", "cuda13"),
        ("jax-cuda12-plugin", "cuda12"),
        ("nvidia-cublas-cu12", "cuda12"),
        ("cuequivariance-ops-cu12", "cuda12"),
    ):
        try:
            importlib.metadata.version(pkg)
            return major
        except importlib.metadata.PackageNotFoundError:
            continue
    return "cuda12"


def detect_arch(explicit: str | None = None) -> str:
    arch = (explicit or platform.machine()).strip().lower()
    if arch in ("x86_64", "amd64"):
        return "x86_64"
    if arch in ("aarch64", "arm64"):
        return "aarch64"
    raise ValueError(f"Unsupported host architecture: {arch!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_text(text: str) -> str:
    first = text.strip().splitlines()[0].strip().split()[0].lower()
    if len(first) != 64 or any(c not in "0123456789abcdef" for c in first):
        raise ValueError(f"Malformed sha256 checksum line: {text!r}")
    return first


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "bc2-cuda-prebuilt-fetcher"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def fetch_verified_asset(
    *,
    repo: str,
    tag: str,
    asset_name: str,
    dest_path: Path,
    executable: bool = False,
) -> Path:
    base_url = f"https://github.com/{repo}/releases/download/{tag}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bc2_fetch_", dir=str(dest_path.parent)) as td:
        tmp_dir = Path(td)
        tmp_bin = tmp_dir / asset_name
        tmp_sha = tmp_dir / f"{asset_name}.sha256"
        _download(f"{base_url}/{asset_name}.sha256", tmp_sha)
        expected = parse_sha256_text(tmp_sha.read_text(encoding="utf-8"))
        _download(f"{base_url}/{asset_name}", tmp_bin)
        actual = sha256_file(tmp_bin)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
            )
        if executable:
            tmp_bin.chmod(tmp_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(tmp_bin, dest_path)
    return dest_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch verified prebuilt native binaries for bc2-cuda.")
    ap.add_argument("--repo", default=os.environ.get("BC2_PREBUILT_REPO", DEFAULT_REPO))
    ap.add_argument("--cuda", default=os.environ.get("BC2_PREBUILT_CUDA"))
    ap.add_argument("--arch", default=None)
    ap.add_argument("--with-cf-af2", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved tag/asset names without downloading.")
    args = ap.parse_args(argv)

    if sys.version_info[:2] != (3, 12):
        print(
            f"Prebuilt _core targets CPython 3.12 (found {sys.version_info.major}.{sys.version_info.minor}); "
            "build locally from source instead.",
            file=sys.stderr,
        )
        return 2

    cuda_major = detect_cuda_major(args.cuda)
    arch = detect_arch(args.arch)
    src_hash = compute_source_hash(REPO_ROOT)
    tag = f"native-{src_hash}"

    core_asset = f"_core-cp312-{cuda_major}-{arch}.so"
    core_dest = REPO_ROOT / "bc2_cuda" / f"_core.cpython-312-{arch}-linux-gnu.so"
    core_marker = REPO_ROOT / "bc2_cuda" / "_core.srchash"

    cf_asset = f"cf-af2-{cuda_major}-{arch}"
    cf_dest = REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2"
    cf_marker = REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2.srchash"

    if args.dry_run:
        print(f"repo={args.repo} tag={tag} core={core_asset} -> {core_dest}")
        if args.with_cf_af2:
            print(f"cf_af2={cf_asset} -> {cf_dest}")
        return 0

    try:
        if core_dest.is_file() and core_marker.is_file() and core_marker.read_text().strip() == f"{src_hash} {cuda_major} {arch}":
            print(f"Prebuilt {core_dest.name} already matches {tag} ({cuda_major}/{arch}).")
        else:
            print(f"Fetching {core_asset} from {args.repo} release {tag}...")
            fetch_verified_asset(repo=args.repo, tag=tag, asset_name=core_asset, dest_path=core_dest, executable=True)
            core_marker.write_text(f"{src_hash} {cuda_major} {arch}\n", encoding="utf-8")
            print(f"Installed verified {core_dest.name} ({core_dest.stat().st_size / (1024**2):.1f} MiB).")

        if args.with_cf_af2:
            if cf_dest.is_file() and cf_marker.is_file() and cf_marker.read_text().strip() == f"{src_hash} {cuda_major} {arch}":
                print(f"Prebuilt {cf_dest.name} already matches {tag} ({cuda_major}/{arch}).")
            else:
                print(f"Fetching {cf_asset} from {args.repo} release {tag}...")
                fetch_verified_asset(repo=args.repo, tag=tag, asset_name=cf_asset, dest_path=cf_dest, executable=True)
                cf_marker.write_text(f"{src_hash} {cuda_major} {arch}\n", encoding="utf-8")
                print(f"Installed verified {cf_dest.name} ({cf_dest.stat().st_size / (1024**2):.1f} MiB).")
    except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError) as exc:
        print(f"Prebuilt fetch unavailable for {tag} ({cuda_major}/{arch}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
