"""
Filesystem layout for one decomposition session.

A session writes everything under ``<base>/<tid>/session_<session_id>/``:

```
state.json                                  full GameState snapshot
moves.jsonl                                 one record per Opus turn
eval_reports/move_NNN.json                  per-move gate evaluation report
eval_reports/commit_NNN.json                per-commit gate evaluation report
opus_attempts/sub_<id>_attempt_<k>.json     per-sub Opus K samples (gate 1)
a10_tests/sub_<id>/consensus.json           A10-validated test bank for one sub
qwen_attempts/<token>/<P>/attempt_<k>.json  per-internal compose attempts (gate 2)
qwen_leakage/<token>/<P>/attempt_<k>.json   per-internal leakage attempts (gate 3)
qwen_recursive/<token>/<N>/attempt_<k>.json per-node end-to-end attempts (gate 5)
derivability_judge/<token>/<P>.json         per-internal judge result (gate 4)
errors/infra_<ts>.json                      infra failures observed by the runner
deleted_subtrees/<archive_id>.json          archived subtrees from delete moves
```

``base`` defaults to ``~/.decomp_harness/sessions`` and is overridable per
``Workspace.for_session(base=...)``.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

log = logging.getLogger("decomp_harness.workspace")


DEFAULT_SESSION_BASE = Path(os.environ.get(
    "DECOMP_HARNESS_BASE",
    str(Path.home() / ".decomp_harness" / "sessions"),
))


@dataclass
class Workspace:
    """Resolves every path the harness needs for one session."""
    tid: str
    session_id: str
    root: Path

    @classmethod
    def for_session(cls, tid: str, session_id: str,
                    base: Optional[Path] = None) -> "Workspace":
        base = base or DEFAULT_SESSION_BASE
        return cls(tid=tid, session_id=session_id,
                   root=base / tid / f"session_{session_id}")

    # ------------------------------------------------------------------
    # Top-level files
    # ------------------------------------------------------------------
    @property
    def state_json(self) -> Path:
        return self.root / "state.json"

    @property
    def moves_jsonl(self) -> Path:
        return self.root / "moves.jsonl"

    # ------------------------------------------------------------------
    # Per-move and per-commit artifacts
    # ------------------------------------------------------------------
    def eval_report_json(self, move_idx: int) -> Path:
        return self.root / "eval_reports" / f"move_{move_idx:03d}.json"

    def commit_eval_report_json(self, commit_idx: int) -> Path:
        return self.root / "eval_reports" / f"commit_{commit_idx:03d}.json"

    # ------------------------------------------------------------------
    # Per-node artifacts
    # ------------------------------------------------------------------
    def opus_attempt_json(self, node_id: str, k: int) -> Path:
        return self.root / "opus_attempts" / f"sub_{self._safe(node_id)}_attempt_{k}.json"

    def a10_tests_dir(self, node_id: str) -> Path:
        return self.root / "a10_tests" / f"sub_{self._safe(node_id)}"

    def a10_consensus_json(self, node_id: str) -> Path:
        return self.a10_tests_dir(node_id) / "consensus.json"

    def qwen_attempt_json(self, token: str, p_id: str, k: int) -> Path:
        return self.root / "qwen_attempts" / token / self._safe(p_id) / f"attempt_{k}.json"

    def qwen_leakage_json(self, token: str, p_id: str, k: int) -> Path:
        return self.root / "qwen_leakage" / token / self._safe(p_id) / f"attempt_{k}.json"

    def qwen_recursive_json(self, commit_token: str, node_id: str, k: int) -> Path:
        return self.root / "qwen_recursive" / commit_token / self._safe(node_id) / f"attempt_{k}.json"

    def derivability_judge_json(self, token: str, p_id: str) -> Path:
        return self.root / "derivability_judge" / token / f"{self._safe(p_id)}.json"

    # ------------------------------------------------------------------
    # Errors / archive
    # ------------------------------------------------------------------
    def infra_error_json(self, timestamp: Optional[str] = None) -> Path:
        ts = timestamp or time.strftime("%Y%m%dT%H%M%S")
        return self.root / "errors" / f"infra_{ts}.json"

    def deleted_subtree_json(self, archive_id: str) -> Path:
        return self.root / "deleted_subtrees" / f"{archive_id}.json"

    # ------------------------------------------------------------------
    # IO helpers
    # ------------------------------------------------------------------
    def ensure_dirs(self) -> None:
        for sub in (
            "eval_reports", "opus_attempts", "a10_tests",
            "qwen_attempts", "qwen_leakage", "qwen_recursive",
            "derivability_judge", "errors", "deleted_subtrees",
        ):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def write_json(self, path: Path, obj: Any) -> None:
        """Atomic write: serialize -> tmp -> os.replace. Readers never see a
        torn file even under SIGKILL."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(obj, indent=2, default=str))
        os.replace(tmp, path)

    def append_jsonl(self, path: Path, obj: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    @staticmethod
    def _safe(node_id: str) -> str:
        return node_id.replace("/", "_")

    # ------------------------------------------------------------------
    # Session-level lock (prevents concurrent emit_move on the same session)
    # ------------------------------------------------------------------
    @property
    def lock_path(self) -> Path:
        return self.root / ".session.lock"

    @property
    def lock_owner_path(self) -> Path:
        return self.root / ".session.lock.owner"

    @contextlib.contextmanager
    def session_lock(self, timeout_s: float = 900.0,
                     poll_s: float = 1.0) -> Iterator[None]:
        """fcntl ``LOCK_EX`` on ``.session.lock`` with a timeout. Writes pid
        and start_ts to ``.session.lock.owner`` while held so external
        diagnostics can see who's mid-move."""
        self.root.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            t0 = time.time()
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as e:
                    if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                        raise
                    if time.time() - t0 > timeout_s:
                        try:
                            owner = self.lock_owner_path.read_text().strip()
                        except Exception:
                            owner = "unknown"
                        raise TimeoutError(
                            f"session_lock timeout after {timeout_s:.0f}s "
                            f"on {self.tid}/{self.session_id}. Holder: {owner}"
                        )
                    log.info(f"session_lock waiting on {self.tid}/{self.session_id} "
                             f"(elapsed {time.time()-t0:.0f}s)")
                    time.sleep(poll_s)
            try:
                self.lock_owner_path.write_text(json.dumps({
                    "pid": os.getpid(),
                    "start_ts": time.time(),
                    "tid": self.tid,
                    "session_id": self.session_id,
                }))
            except Exception:
                pass
            try:
                yield
            finally:
                try:
                    self.lock_owner_path.unlink()
                except FileNotFoundError:
                    pass
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
