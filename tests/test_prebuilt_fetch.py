"""CPU-only tests for native source hashing and prebuilt binary SHA-256 verification."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_prebuilt  # noqa: E402
import source_hash  # noqa: E402


class PrebuiltFetchTests(unittest.TestCase):
    def test_source_hash_is_deterministic_16_hex(self) -> None:
        h1 = source_hash.compute_source_hash(REPO_ROOT)
        h2 = source_hash.compute_source_hash(REPO_ROOT)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 16)
        int(h1, 16)  # valid hex

    def test_detect_cuda_major_explicit_overrides(self) -> None:
        self.assertEqual(fetch_prebuilt.detect_cuda_major("12"), "cuda12")
        self.assertEqual(fetch_prebuilt.detect_cuda_major("cu12"), "cuda12")
        self.assertEqual(fetch_prebuilt.detect_cuda_major("cuda13"), "cuda13")
        with self.assertRaises(ValueError):
            fetch_prebuilt.detect_cuda_major("cuda11")

    def test_parse_sha256_text(self) -> None:
        digest = "a" * 64
        self.assertEqual(fetch_prebuilt.parse_sha256_text(f"{digest}  _core-cp312-cuda12-x86_64.so\n"), digest)
        with self.assertRaises(ValueError):
            fetch_prebuilt.parse_sha256_text("not-a-hash  file.so\n")

    def test_fetch_verified_asset_checks_sha256(self) -> None:
        payload = b"bc2-cuda-prebuilt-binary-payload"
        good_sha = hashlib.sha256(payload).hexdigest()

        def fake_download(url: str, dest: Path) -> None:
            if url.endswith(".sha256"):
                dest.write_text(f"{good_sha}  asset.so\n", encoding="utf-8")
            else:
                dest.write_bytes(payload)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "asset.so"
            with patch.object(fetch_prebuilt, "_download", side_effect=fake_download):
                out = fetch_prebuilt.fetch_verified_asset(
                    repo="sanjyotshenoy/bindcraft2-cuda",
                    tag="native-0123456789abcdef",
                    asset_name="asset.so",
                    dest_path=dest,
                    executable=True,
                )
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), payload)

        def bad_download(url: str, dest: Path) -> None:
            if url.endswith(".sha256"):
                dest.write_text(f"{'0' * 64}  asset.so\n", encoding="utf-8")
            else:
                dest.write_bytes(payload)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "asset.so"
            with patch.object(fetch_prebuilt, "_download", side_effect=bad_download):
                with self.assertRaises(RuntimeError):
                    fetch_prebuilt.fetch_verified_asset(
                        repo="sanjyotshenoy/bindcraft2-cuda",
                        tag="native-0123456789abcdef",
                        asset_name="asset.so",
                        dest_path=dest,
                    )
            self.assertFalse(dest.exists())

    def test_dry_run_cli_succeeds(self) -> None:
        rc = fetch_prebuilt.main(["--dry-run", "--cuda", "cuda12", "--arch", "x86_64", "--with-cf-af2"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
