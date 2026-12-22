"""Tests for the ONNX cache lock bounds and fast-path (issue #136).

Issue #136 traced a hung ``lodedb mcp`` to an unbounded ``fcntl.flock(..., LOCK_EX)``
in ``_OnnxCacheLock.__enter__``: when a stale sibling process still held the per-model
lock, every later launch queued on ``flock`` forever with no stdout/stderr output, so
``initialize`` never replied over the MCP stdio transport and the server looked dead.

These tests exercise the real kernel lock from a separate process (so the
contention is not mocked), and assert the lock now times out loudly with
:class:`OnnxMaterializationError`, that the file handle is released even on
timeout (no FD leak), and that a committed cache hit skips the lock entirely so
a sibling hang can no longer block warm launches.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from lodedb.local import onnx_artifacts as onnx_artifacts_mod
from lodedb.local.onnx_artifacts import (
    OnnxArtifact,
    OnnxMaterializationError,
    _cache_lock_path,
    _model_cache_dir,
    _OnnxCacheLock,
    materialize_onnx_model,
)

# fcntl is POSIX-only; the Windows ``msvcrt`` path is covered by code inspection
# rather than a cross-platform subprocess holder.
_posix_only = pytest.mark.skipif(os.name == "nt", reason="fcntl lock holder is POSIX-only")


def _spawn_lock_holder(lock_path: Path) -> subprocess.Popen[str]:
    """Spawns a child process that holds a real ``fcntl.LOCK_EX`` on ``lock_path``.

    The child prints ``LOCKED`` once the lock is acquired, then waits on stdin; closing
    stdin releases the lock and exits.
    """

    script = textwrap.dedent(
        f"""
        import fcntl, sys
        handle = open({str(lock_path)!r}, "a+b")
        handle.write(b"\\0")
        handle.flush()
        handle.seek(0)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        sys.stdout.write("LOCKED\\n")
        sys.stdout.flush()
        sys.stdin.read()
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if line.strip() != "LOCKED":
        proc.kill()
        raise RuntimeError(f"lock holder failed to acquire lock: got {line!r}")
    return proc


def _release_and_wait(holder: subprocess.Popen[str]) -> None:
    if holder.stdin is not None:
        holder.stdin.close()
    holder.wait(timeout=10)


def test_onnx_cache_lock_acquires_uncontended(tmp_path: Path) -> None:
    """A fresh lock path is acquired and released cleanly, with no file left locked."""

    lock_path = tmp_path / "model.lock"
    with _OnnxCacheLock(lock_path, timeout_seconds=1.0) as lock:
        assert lock.path == lock_path
        assert lock._handle is not None
        assert not lock._handle.closed
    # Second acquisition must also succeed immediately (no stale lock state).
    with _OnnxCacheLock(lock_path, timeout_seconds=1.0):
        pass


@_posix_only
def test_onnx_cache_lock_times_out_on_real_cross_process_contention(tmp_path: Path) -> None:
    """A sibling process holding ``fcntl.LOCK_EX`` must make us raise, not hang."""

    lock_path = tmp_path / "model.lock"
    holder = _spawn_lock_holder(lock_path)
    try:
        started = time.monotonic()
        with pytest.raises(OnnxMaterializationError) as excinfo:
            with _OnnxCacheLock(lock_path, timeout_seconds=0.5):
                pytest.fail("acquired lock while sibling holds it")
        elapsed = time.monotonic() - started
    finally:
        _release_and_wait(holder)

    # Bounded within a small multiple of the configured timeout — no "hangs forever".
    assert elapsed < 10.0, f"lock acquire took {elapsed:.3f}s, expected <10s bound"
    message = str(excinfo.value)
    assert str(lock_path) in message
    assert "LODEDB_ONNX_LOCK_TIMEOUT_SECONDS" in message


@_posix_only
def test_onnx_cache_lock_releases_file_handle_on_timeout(tmp_path: Path) -> None:
    """On timeout, the lock file handle is closed so repeated attempts don't leak FDs."""

    lock_path = tmp_path / "model.lock"
    holder = _spawn_lock_holder(lock_path)
    try:
        for _ in range(5):
            with pytest.raises(OnnxMaterializationError):
                with _OnnxCacheLock(lock_path, timeout_seconds=0.2):
                    pytest.fail("unreachable")
        # /proc/self/fd is Linux-only; on macOS this path may not exist, so skip-only when present.
        fd_dir = Path("/proc/self/fd")
        if fd_dir.is_dir():
            open_paths = {
                str(entry.resolve(strict=False)) for entry in fd_dir.iterdir() if entry.exists()
            }
            assert str(lock_path) not in open_paths, "lock file handle leaked after timeout"
    finally:
        _release_and_wait(holder)


@_posix_only
def test_onnx_cache_lock_waiting_emits_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The ``lodedb.local.onnx_artifacts`` logger must emit a heartbeat while waiting."""

    lock_path = tmp_path / "model.lock"
    holder = _spawn_lock_holder(lock_path)
    try:
        # Force the heartbeat cadence low enough that one timeout window sees it.
        caplog.set_level(logging.WARNING, logger="lodedb.local.onnx_artifacts")
        monkey_interval = 0.05
        original = onnx_artifacts_mod._LOCK_WAIT_LOG_INTERVAL_SECONDS
        onnx_artifacts_mod._LOCK_WAIT_LOG_INTERVAL_SECONDS = monkey_interval
        try:
            with pytest.raises(OnnxMaterializationError):
                with _OnnxCacheLock(lock_path, timeout_seconds=0.3):
                    pytest.fail("unreachable")
        finally:
            onnx_artifacts_mod._LOCK_WAIT_LOG_INTERVAL_SECONDS = original
    finally:
        _release_and_wait(holder)
    records = [r for r in caplog.records if r.name == "lodedb.local.onnx_artifacts"]
    assert any("Waiting on ONNX cache lock" in r.getMessage() for r in records), (
        f"no waiting heartbeat emitted; got records: {[r.getMessage() for r in records]}"
    )


@_posix_only
def test_materialize_fast_path_skips_lock_on_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A committed cache hit must return without ever contending on the per-model lock."""

    cache_root = tmp_path / "onnx-cache"
    monkeypatch.setenv("LODEDB_ONNX_CACHE", str(cache_root))
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    cache_dir = _model_cache_dir(model_name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Minimal fake artifact: the on-disk shape ``_load_cached_artifact`` accepts.
    model_path = cache_dir / "model.onnx"
    model_path.write_bytes(b"onnx-bytes")
    (cache_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    stat = model_path.stat()
    import hashlib

    manifest = {
        "schema_version": 1,
        "model_name": model_name,
        "model_file": "model.onnx",
        "model_size_bytes": stat.st_size,
        "model_mtime_ns": stat.st_mtime_ns,
        "model_sha256": hashlib.sha256(b"onnx-bytes").hexdigest(),
        "source": "cached",
    }
    (cache_dir / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")

    # A sibling process still holds the lock — but a cache hit must not wait on it.
    holder = _spawn_lock_holder(_cache_lock_path(cache_dir))
    try:
        started = time.monotonic()
        artifact = materialize_onnx_model(model_name)
        elapsed = time.monotonic() - started
    finally:
        _release_and_wait(holder)

    assert isinstance(artifact, OnnxArtifact)
    assert artifact.source == "cached"
    assert artifact.model_path == model_path
    assert elapsed < 2.0, f"cache hit waited on contended lock ({elapsed:.3f}s)"


def test_onnx_lock_timeout_env_rejects_bad_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """The env override must validate like the sibling ``_onnx_export_timeout_seconds``."""

    monkeypatch.setenv("LODEDB_ONNX_LOCK_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(ValueError, match="LODEDB_ONNX_LOCK_TIMEOUT_SECONDS"):
        onnx_artifacts_mod._onnx_lock_timeout_seconds()
    monkeypatch.setenv("LODEDB_ONNX_LOCK_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="greater than zero"):
        onnx_artifacts_mod._onnx_lock_timeout_seconds()
    monkeypatch.setenv("LODEDB_ONNX_LOCK_TIMEOUT_SECONDS", "2.5")
    assert onnx_artifacts_mod._onnx_lock_timeout_seconds() == 2.5
