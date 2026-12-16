"""CPU-only regression tests for unavailable GPU memory and paired JSON output."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import bench_campaign_paired as paired
from benchmarks.benchmark_utils import memory_mib


class BenchmarkMetadataTests(unittest.TestCase):
    def test_unavailable_memory_is_distinct_from_zero(self):
        for value in ("[N/A]", "N/A", "Not Supported", "nan", "inf", "-1"):
            with self.subTest(value=value):
                self.assertIsNone(memory_mib(value))
        self.assertEqual(memory_mib("0"), 0.0)
        self.assertEqual(memory_mib(" 8192 "), 8192.0)

    def test_poller_preserves_missing_measurement(self):
        stop = threading.Event()
        output = []

        def sample(*args, **kwargs):
            stop.set()
            return SimpleNamespace(returncode=0, stdout="[N/A]\n")

        with patch.object(paired.subprocess, "run", side_effect=sample):
            paired._poll_gpu_vram_mib(stop, output, "0")
        self.assertEqual(output, [None])

    def test_parent_writes_summary_with_null_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results" / "paired.json"

            def run(engine, *args):
                return {
                    "engine": engine,
                    "total_s": 4.0 if engine == "upstream" else 2.0,
                    "design_and_compile_s": 2.0,
                    "redesign_val_total_s": 1.0,
                    "redesign_val_s": [1.0],
                    "traj_per_hr_total": 900.0,
                    "peak_vram_gib": None,
                }

            with patch.object(paired.sys, "argv", ["bench", "--out-json", str(path)]), \
                 patch.object(paired, "_run_isolated", side_effect=run), \
                 patch.object(paired, "_environment_metadata", return_value={"machine": "aarch64"}), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(paired.main(), 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["speedups"]["total"], 2.0)
            self.assertIsNone(report["results"]["bc2_cuda"]["peak_vram_gib"])
            self.assertIsNone(report["peak_vram_delta_gib"])


if __name__ == "__main__":
    unittest.main()
