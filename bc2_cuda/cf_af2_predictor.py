"""Persistent resident `cf-af2` (`colabfold-cuda/af2/` FP8/WGMMA/CUDA-Graph) refolding backend.

Runs ONE persistent `cf-af2 --multi` subprocess with all requested validation checkpoints
resident on GPU (`model_{1,2}_{multimer_v3,ptm}`), fed via `/dev/shm` binary `model.idx`/`model.bin`
and receiving full-precision float32 `pos37`, `plddt_logits`, and `pae_logits` via `--raw-confidences`
with `.raw` output (zero PDB/JSON formatting overhead).
"""
from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bc2_cuda.cf_af2_weights import ensure_cf_af2_weights
from bc2_cuda.weights import residue_geometry_tables


_REPO_ROOT = Path(__file__).resolve().parent.parent


def find_cf_af2_binary() -> Path | None:
    """Locate the compiled `colabfold-cuda` `cf-af2` binary, or return None if absent."""
    env_bin = os.environ.get("BC2_CF_AF2_BIN")
    if env_bin:
        p = Path(env_bin)
        return p if p.is_file() and os.access(p, os.X_OK) else None
    cand = _REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2"
    return cand if cand.is_file() and os.access(cand, os.X_OK) else None


def cf_af2_enabled() -> bool:
    """Return True when `BC2_CF_AF2_REFOLD` is enabled (default on when `cf-af2` is built)."""
    raw = os.environ.get("BC2_CF_AF2_REFOLD", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return find_cf_af2_binary() is not None


def _shm_root() -> Path:
    env_dir = os.environ.get("BC2_CF_AF2_SHM_DIR")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm
    return Path(tempfile.gettempdir())


def write_cf_af2_input_dir(
    out_dir: Path,
    *,
    aatype: np.ndarray,
    residue_index: np.ndarray,
    seq_mask: np.ndarray,
    asym_id: np.ndarray,
    entity_id: np.ndarray,
    sym_id: np.ndarray,
    msa_feat: np.ndarray,
    msa_mask: np.ndarray,
    template_aatype: np.ndarray | None,
    template_pos: np.ndarray | None,
    template_mask: np.ndarray | None,
    passes: int,
    mask_template_interchain: bool = True,
) -> None:
    """Write a compact `cf-af2` input directory (`model.bin` + `model.idx`) in `/dev/shm`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    L = int(aatype.shape[0])
    N = int(msa_feat.shape[0])
    E = 1
    T = int(template_aatype.shape[0]) if template_aatype is not None else 0

    idx_lines: list[str] = []
    offset_words = 0

    with open(out_dir / "model.bin", "wb") as bf:

        def _put(kind: str, name: str, arr: np.ndarray) -> tuple[int, int]:
            nonlocal offset_words
            pad_words = (-offset_words) & 3
            if pad_words:
                bf.write(b"\x00" * (pad_words * 4))
                offset_words += pad_words
            dtype = np.int32 if kind == "i" else np.float32
            flat = np.ascontiguousarray(arr, dtype=dtype).ravel()
            bf.write(flat.tobytes())
            off = offset_words
            n = int(flat.size)
            idx_lines.append(f"{kind} {name} {off} {n}\n")
            offset_words += n
            return off, n

        _put("i", "aatype", aatype)
        _put("i", "residue_index", residue_index)
        _put("t", "seq_mask", seq_mask)
        _put("i", "asym_id", asym_id)
        _put("i", "entity_id", entity_id)
        _put("i", "sym_id", sym_id)

        # Single-sequence MSA and all-zero extra-MSA (shared across recycle passes via offset aliasing).
        msa_feat_off, msa_feat_n = _put("t", "f0/msa_feat", msa_feat)
        msa_mask_off, msa_mask_n = _put("t", "f0/msa_mask", msa_mask)
        zero_i = np.zeros((E, L), dtype=np.int32)
        zero_f = np.zeros((E, L), dtype=np.float32)
        ex_msa_off, ex_msa_n = _put("i", "f0/extra_msa", zero_i)
        ex_hd_off, ex_hd_n = _put("t", "f0/extra_has_deletion", zero_f)
        ex_dv_off, ex_dv_n = _put("t", "f0/extra_deletion_value", zero_f)
        ex_mk_off, ex_mk_n = _put("t", "f0/extra_msa_mask", zero_f)

        for p in range(1, max(int(passes), 1)):
            idx_lines.append(f"t f{p}/msa_feat {msa_feat_off} {msa_feat_n}\n")
            idx_lines.append(f"t f{p}/msa_mask {msa_mask_off} {msa_mask_n}\n")
            idx_lines.append(f"i f{p}/extra_msa {ex_msa_off} {ex_msa_n}\n")
            idx_lines.append(f"t f{p}/extra_has_deletion {ex_hd_off} {ex_hd_n}\n")
            idx_lines.append(f"t f{p}/extra_deletion_value {ex_dv_off} {ex_dv_n}\n")
            idx_lines.append(f"t f{p}/extra_msa_mask {ex_mk_off} {ex_mk_n}\n")

        if T > 0:
            assert template_aatype is not None and template_pos is not None and template_mask is not None
            _put("i", "t/aatype", template_aatype)
            _put("t", "t/positions", template_pos)
            _put("t", "t/mask", template_mask)
            idx_lines.append(f"m meta/templates {T}\n")

    idx_lines.append(f"m meta/tokens {L}\n")
    idx_lines.append(f"m meta/msa_rows {N}\n")
    idx_lines.append(f"m meta/extra_rows {E}\n")
    idx_lines.append(f"m meta/passes {max(int(passes), 1)}\n")
    if mask_template_interchain:
        idx_lines.append("m meta/mask_template_interchain 1\n")

    (out_dir / "model.idx").write_text("".join(idx_lines))


class CfAf2ServerManager:
    """Process-singleton resident `cf-af2 --multi --serve=...` manager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._registered: dict[str, Path] = {}        # model_name -> weights_dir
        self._pending_exports: dict[str, Future[Path]] = {}
        self._export_pool: ThreadPoolExecutor | None = None
        self._serving: dict[str, Path] = {}           # model_name -> serve_dir
        self._proc: subprocess.Popen[bytes] | None = None
        self._work_root: Path | None = None
        self._log_file = None
        self._job_counter = 0
        self._atom37_mask_table: np.ndarray | None = None

    def register_models(self, params_dir: str, model_names: tuple[str, ...]) -> None:
        """Schedule parallel background CPU export/cache of DeepMind `.npz` weights for `cf-af2`.

        Non-blocking by default so empty-cache weight export overlaps completely with Trajectory 1
        design steps; `_await_exports_locked()` joins all futures before launching `cf-af2`.
        """
        async_export = os.environ.get("BC2_CF_AF2_ASYNC_EXPORT", "1") != "0"
        with self._lock:
            to_export = list(
                dict.fromkeys(
                    n for n in model_names if n not in self._registered and n not in self._pending_exports
                )
            )
            if not to_export:
                return
            if not async_export:
                for name in to_export:
                    self._registered[name] = ensure_cf_af2_weights(params_dir, name)
                return
            if self._export_pool is None:
                self._export_pool = ThreadPoolExecutor(max_workers=min(4, max(1, len(to_export))), thread_name_prefix="cf_af2_exp")
            for name in to_export:
                self._pending_exports[name] = self._export_pool.submit(ensure_cf_af2_weights, params_dir, name)

    def _await_exports_locked(self) -> None:
        if not self._pending_exports:
            return
        for name in list(self._pending_exports):
            fut = self._pending_exports[name]
            path = fut.result()
            self._registered[name] = path
            del self._pending_exports[name]

    def _start_locked(self) -> None:
        self._await_exports_locked()
        cf_bin = find_cf_af2_binary()
        if cf_bin is None:
            raise FileNotFoundError("cf-af2 binary not found; build third_party/colabfold-cuda/cf-af2 first")
        if not self._registered:
            raise RuntimeError("No models registered in CfAf2ServerManager")

        # Shut down any existing server if the registered model set expanded.
        if self._proc is not None:
            self._shutdown_locked()

        root = Path(tempfile.mkdtemp(prefix=f"bc2_cf_af2_{os.getpid()}_", dir=str(_shm_root())))
        self._work_root = root
        self._serving = {}

        cmd: list[str] = [str(cf_bin)]
        precision = os.environ.get("BC2_CF_AF2_PRECISION", "fp16").strip().lower()
        if precision in ("fp16", "bf16", "no_fp8", "nofp8"):
            cmd.append("--no-fp8")
        models = sorted(self._registered)
        if len(models) > 1:
            cmd.append("--multi")
        for idx, name in enumerate(models):
            if idx > 0:
                cmd.append("::")
            sdir = root / f"serve_{name}"
            sdir.mkdir(parents=True, exist_ok=True)
            self._serving[name] = sdir
            cmd.extend(["-", f"--weights={self._registered[name]}", f"--serve={sdir}"])
            if precision in ("fp32", "exact"):
                cmd.append("--exact")

        log_path = root / "server.log"
        self._log_file = open(log_path, "wb")
        env = os.environ.copy()
        nvidia_libs = sorted(
            glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "nvidia", "*", "lib"))
        )
        if nvidia_libs:
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(nvidia_libs + ([existing_ld] if existing_ld else []))
        # Keep cf-af2 on the same visible GPU as JAX.
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )

    def _ensure_running_locked(self, model_name: str) -> Path:
        self._await_exports_locked()
        need_start = (
            self._proc is None
            or self._proc.poll() is not None
            or model_name not in self._serving
        )
        if need_start:
            self._start_locked()
        return self._serving[model_name]

    def fold_raw(
        self,
        model_name: str,
        *,
        aatype: np.ndarray,
        residue_index: np.ndarray,
        seq_mask: np.ndarray,
        asym_id: np.ndarray,
        entity_id: np.ndarray,
        sym_id: np.ndarray,
        msa_feat: np.ndarray,
        msa_mask: np.ndarray,
        template_aatype: np.ndarray | None,
        template_pos: np.ndarray | None,
        template_mask: np.ndarray | None,
        num_recycle: int,
        mask_template_interchain: bool = True,
        timeout_s: float = 300.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run one served fold and return `(pos37, atom37_mask, plddt_logits, pae_logits)`."""
        with self._lock:
            serve_dir = self._ensure_running_locked(model_name)
            assert self._work_root is not None
            self._job_counter += 1
            job_id = f"j{self._job_counter:06d}_{uuid.uuid4().hex[:6]}"
            job_dir = self._work_root / f"io_{job_id}"
            in_dir = job_dir / "in"
            out_stem = job_dir / "fold"
            out_flag = f"--out={out_stem}.raw"
            passes = max(int(num_recycle) + 1, 1)

            try:
                write_cf_af2_input_dir(
                    in_dir,
                    aatype=aatype,
                    residue_index=residue_index,
                    seq_mask=seq_mask,
                    asym_id=asym_id,
                    entity_id=entity_id,
                    sym_id=sym_id,
                    msa_feat=msa_feat,
                    msa_mask=msa_mask,
                    template_aatype=template_aatype,
                    template_pos=template_pos,
                    template_mask=template_mask,
                    passes=passes,
                    mask_template_interchain=mask_template_interchain,
                )

                job_tmp = serve_dir / f"{job_id}.job.tmp"
                job_file = serve_dir / f"{job_id}.job"
                done_file = serve_dir / f"{job_id}.done"
                log_file = serve_dir / f"{job_id}.log"

                job_tmp.write_text(
                    f"{in_dir}\n"
                    f"{out_flag}\n"
                    f"--recycles={int(num_recycle)}\n"
                    f"--raw-confidences\n"
                )
                os.replace(job_tmp, job_file)

                t0 = time.monotonic()
                while not done_file.is_file():
                    if self._proc is not None and self._proc.poll() is not None:
                        srv_log = ""
                        try:
                            srv_log = (self._work_root / "server.log").read_text(errors="replace")[-2000:]
                        except OSError:
                            pass
                        raise RuntimeError(
                            f"cf-af2 server exited unexpectedly (rc={self._proc.returncode}) while folding {model_name}:\n{srv_log}"
                        )
                    if time.monotonic() - t0 > timeout_s:
                        raise TimeoutError(f"cf-af2 timed out after {timeout_s:.1f}s on {model_name}")
                    time.sleep(0.001)

                rc = int(done_file.read_text().strip() or "1")
                if rc != 0:
                    jlog = log_file.read_text(errors="replace") if log_file.is_file() else ""
                    raise RuntimeError(f"cf-af2 job {job_id} ({model_name}) failed rc={rc}:\n{jlog}")

                L = int(aatype.shape[0])
                pos37 = np.fromfile(f"{out_stem}_pos37.f32", dtype=np.float32).reshape(L, 37, 3)
                plddt_logits = np.fromfile(f"{out_stem}_plddt_logits.f32", dtype=np.float32).reshape(L, 50)
                pae_logits = np.fromfile(f"{out_stem}_pae_logits.f32", dtype=np.float32).reshape(L, L, 64)

                if self._atom37_mask_table is None:
                    self._atom37_mask_table = residue_geometry_tables()["atom37_mask"]
                aa_clamped = np.clip(aatype.astype(np.int32), 0, 20)
                atom37_mask = (self._atom37_mask_table[aa_clamped] * seq_mask[:, None].astype(np.float32)) > 0.5
                return pos37, atom37_mask, plddt_logits, pae_logits
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
                for p in (
                    serve_dir / f"{job_id}.done",
                    serve_dir / f"{job_id}.log",
                    serve_dir / f"{job_id}.job",
                    serve_dir / f"{job_id}.job.tmp",
                ):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _shutdown_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            for sdir in self._serving.values():
                try:
                    tmp = sdir / "zzzz_quit.job.tmp"
                    dst = sdir / "zzzz_quit.job"
                    tmp.write_text("quit\n")
                    os.replace(tmp, dst)
                except OSError:
                    pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        self._serving.clear()
        if self._work_root is not None:
            shutil.rmtree(self._work_root, ignore_errors=True)
            self._work_root = None

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown_locked()


_GLOBAL_MANAGER = CfAf2ServerManager()
atexit.register(_GLOBAL_MANAGER.shutdown)


def get_cf_af2_manager() -> CfAf2ServerManager:
    return _GLOBAL_MANAGER


def shutdown_cf_af2_servers() -> None:
    """Stop the resident `cf-af2` subprocess and release its GPU memory immediately."""
    _GLOBAL_MANAGER.shutdown()
