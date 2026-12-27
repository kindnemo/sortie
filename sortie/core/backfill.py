import os
from pathlib import Path
from dataclasses import dataclass, field
import logging
from typing import Callable
import numpy as np
import threading

from sortie.core import movelog
from sortie.core.content_classifier import clip_model, text_model
from sortie.core.content_classifier.dispatch import IMAGE_EXTENSION, resolve_model_name
from sortie.core.hash_util import compute_file_hash
from sortie.core.content_classifier.document import document_features
from sortie.core.content_classifier.image import image_features
from sortie.core.content_classifier.text_extract import SUPPORTED_EXTENSIONS as DOCUMENT_EXTENSIONS

logger = logging.getLogger(__name__)

@dataclass
class BackfillProgress:
    total: int = 0
    done: int = 0
    embedded: int = 0
    skipped: int = 0
    failed: int = 0
    already_indexed: int = 0
    stopped: bool = False
    finished: bool = False
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def reset_status(self) -> None:
        with self._lock:
            self.stopped = False
            self.finished = False
            self.error = None

    def mark_finished(self, error: str | None = None, stopped: bool = False):
        with self._lock:
            self.stopped = stopped
            self.finished = True
            self.error = error

    def update(self, **deltas:int) -> None:
        with self._lock:
            for key, delta in deltas.items():
                setattr(self, key, getattr(self, key) + delta)

    def snapshot(self) -> dict[str, int | bool | str | None]:
        with self._lock:
            return {
                "total": self.total,
                "done": self.done,
                "embedded": self.embedded,
                "skipped": self.skipped,
                "failed": self.failed,
                "already_indexed": self.already_indexed,
                "stopped": self.stopped,
                "finished": self.finished,
                "error": self.error,
            }


@dataclass(frozen=True)
class _BackfillSpec:
    folder: str
    extensions: set[str] | frozenset[str]
    model_module: object
    modality: str
    encode: Callable[[Path, object], np.ndarray | None]


_SPECS = (
    _BackfillSpec("Images", IMAGE_EXTENSION, clip_model, "image", image_features),
    _BackfillSpec("Documents", DOCUMENT_EXTENSIONS, text_model, "document", document_features)
)

def _norm_path(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))

def _indexed_paths(model_name: str) -> set[str]:
    conn = movelog._connect()
    try:
        rows = conn.execute(
            "SELECT file_path FROM embeddings WHERE model_name = ?",
            (model_name,),
        )
        return {_norm_path(fp) for (fp,) in rows}
    finally:
        conn.close()


def _collect_missing(root: Path, spec: _BackfillSpec, known: set[str]) -> tuple[list[Path], int]:
    target_dir = root / spec.folder
    if not target_dir.is_dir():
        return [], 0

    missing: list[Path] = []
    already = 0
    for path in target_dir.rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        if path.suffix.lower() not in spec.extensions:
            continue
        if _norm_path(path) in known:
            already += 1
        else:
            missing.append(path)
    return missing, already


def run_backfill(
    watch_dir: Path | str,
    progress: BackfillProgress | None = None,
    stop_event: threading.Event | None = None,
) -> BackfillProgress:
    """Embed sorted Images/ and Documents/ files missing from the current model."""
    prog = progress if progress is not None else BackfillProgress()
    prog.reset_status()
    error: str | None = None
    stopped = False

    try:
        root = Path(watch_dir).resolve()

        queued: list[tuple[_BackfillSpec, str, list[Path]]] = []
        for spec in _SPECS:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            model_name = resolve_model_name(spec.model_module)
            known = _indexed_paths(model_name)
            missing, already = _collect_missing(root, spec, known)
            if already:
                prog.update(already_indexed=already)
            if missing:
                prog.update(total=len(missing))
                queued.append((spec, model_name, missing))

        for spec, model_name, paths in queued:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            backend = spec.model_module.backend
            if not backend.ensure_loaded():
                logger.warning("Skipping %s backfill: backend unavailable", spec.folder)
                prog.update(failed=len(paths), done=len(paths))
                continue

            for path in paths:
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                try:
                    if not path.is_file():
                        prog.update(skipped=1, done=1)
                        continue
                    vec = spec.encode(path, backend)
                    if vec is None:
                        prog.update(skipped=1, done=1)
                        continue
                    file_hash = compute_file_hash(path)
                    movelog.store_embedding(
                        str(path),
                        vec,
                        model_name,
                        spec.modality,
                        file_hash=file_hash,
                    )
                    prog.update(embedded=1, done=1)
                except FileNotFoundError:
                    prog.update(skipped=1, done=1)
                except Exception:
                    logger.exception("Backfill failed for %s", path)
                    prog.update(failed=1, done=1)
    except Exception as exc:
        logger.exception("Backfill aborted for %s", watch_dir)
        error = str(exc)
    finally:
        prog.mark_finished(error=error, stopped=stopped)

    return prog


_run_lock = threading.Lock()
_active_thread: threading.Thread | None = None
_active_progress: BackfillProgress | None = None


def start_backfill_thread(
    watch_dir: Path | str,
    progress: BackfillProgress | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[threading.Thread, BackfillProgress]:
    """Start backfill in a daemon thread unless one is already active.

    If a worker thread is already running, returns the existing (thread, progress)
    pair and ignores this call's ``progress`` and ``stop_event`` arguments—the
    initial caller owns shutdown.
    """
    global _active_thread, _active_progress
    with _run_lock:
        if _active_thread is not None and _active_thread.is_alive():
            return _active_thread, _active_progress

        prog = progress if progress is not None else BackfillProgress()
        thread = threading.Thread(
            target=run_backfill,
            args=(watch_dir, prog, stop_event),
            daemon=True,
            name="sortie-backfill",
        )
        _active_thread = thread
        _active_progress = prog
        thread.start()
        return thread, prog