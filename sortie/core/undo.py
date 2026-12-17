import shutil
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from sortie.core import movelog
from sortie.core.file_ops import unique_destination


class UndoError(Exception):
    """Raised when a logged move cannot be safely undone."""


class UndoResult(NamedTuple):
    move_id: int
    restored_path: Path
    original_path: Path
    renamed: bool


def undo_move(
    move_id: int,
    on_before_move: Callable[[Path], object] | None = None,
) -> UndoResult:
    """Restore a previously sorted file back to its original location."""
    move = movelog.get_move(move_id)
    if move is None:
        raise UndoError(f"Move #{move_id} was not found.")
    if move["undone"]:
        raise UndoError("This move has already been undone.")

    dest = Path(move["dest_path"])
    if not dest.is_file():
        raise UndoError(f"File is no longer at {dest} (it may have been moved or deleted).")

    original = Path(move["source_path"])
    try:
        original.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise UndoError(f"Could not recreate original folder {original.parent}: {e}") from e

    # Keep any file already occupying original_path and restore under name(1).ext.
    target = unique_destination(original)

    # Register target before moving so a watcher can ignore the restored path
    # before the OS filesystem event fires.
    if on_before_move is not None:
        on_before_move(target)

    try:
        shutil.move(str(dest), str(target))
    except OSError as e:
        raise UndoError(f"Could not move {dest.name} back: {e}") from e

    movelog.finalize_undo(move_id, move["dest_path"])

    return UndoResult(
        move_id=move_id,
        restored_path=target,
        original_path=original,
        renamed=(target != original),
    )
