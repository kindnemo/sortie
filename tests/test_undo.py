import shutil

import numpy as np
import pytest

from sortie.core import movelog
from sortie.core.undo import UndoError, undo_move


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(movelog, "data_path", lambda filename: db_file)
    return db_file


def _record_move(
    tmp_path,
    *,
    filename="photo.jpg",
    content="image data",
    chain=None,
    confidence=0.85,
    needs_review=False,
    file_hash="hash-123",
):
    source = tmp_path / "downloads" / filename
    dest = tmp_path / "downloads" / "Images" / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content)

    move_id = movelog.log_move(
        source_path=str(source),
        dest_path=str(dest),
        chain=chain or ["Images"],
        confidence=confidence,
        needs_review=needs_review,
        file_hash=file_hash,
    )
    return move_id, source, dest


@pytest.mark.parametrize(
    ("filename", "chain", "confidence"),
    [
        ("photo.jpg", ["Images", "memes"], 0.85),
        ("setup.exe", ["Apps"], None),
    ],
)
def test_undo_restores_file_and_marks_row(tmp_path, filename, chain, confidence):
    move_id, source, dest = _record_move(
        tmp_path,
        filename=filename,
        content="original bytes",
        chain=chain,
        confidence=confidence,
    )
    source.parent.mkdir(parents=True, exist_ok=True)

    result = undo_move(move_id)

    assert result.move_id == move_id
    assert result.restored_path == source
    assert result.original_path == source
    assert result.renamed is False
    assert source.read_text() == "original bytes"
    assert not dest.exists()
    assert movelog.get_move(move_id)["undone"] is True


def test_undo_missing_move_id_raises_undo_error():
    with pytest.raises(UndoError, match="not found"):
        undo_move(9999)


def test_undo_twice_fails_cleanly(tmp_path):
    move_id, source, _ = _record_move(tmp_path, content="original")
    source.parent.mkdir(parents=True, exist_ok=True)

    undo_move(move_id)

    with pytest.raises(UndoError, match="already been undone"):
        undo_move(move_id)

    assert source.read_text() == "original"
    assert movelog.get_move(move_id)["undone"] is True


def test_undo_after_dest_deleted_fails_cleanly(tmp_path):
    move_id, source, dest = _record_move(tmp_path)
    source.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink()

    with pytest.raises(UndoError, match="no longer at"):
        undo_move(move_id)

    assert not source.exists()
    assert movelog.get_move(move_id)["undone"] is False


def test_undo_when_original_path_occupied_renames_restored_file(tmp_path):
    move_id, source, dest = _record_move(tmp_path, filename="report.pdf", content="old file")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("newer download")
    (source.parent / "report(1).pdf").write_text("another download")

    result = undo_move(move_id)

    expected = source.parent / "report(2).pdf"
    assert result.restored_path == expected
    assert result.original_path == source
    assert result.renamed is True
    assert source.read_text() == "newer download"
    assert (source.parent / "report(1).pdf").read_text() == "another download"
    assert expected.read_text() == "old file"
    assert not dest.exists()
    assert movelog.get_move(move_id)["undone"] is True


def test_undo_recreates_missing_original_folder(tmp_path):
    move_id, source, dest = _record_move(tmp_path, content="restored")
    # _record_move placed dest inside downloads/Images; move dest outside downloads
    # so we can delete downloads/ entirely before undoing.
    outside_dest = tmp_path / "sorted" / "photo.jpg"
    outside_dest.parent.mkdir(parents=True, exist_ok=True)
    dest.replace(outside_dest)
    shutil.rmtree(source.parent)
    outside_id = movelog.log_move(
        source_path=str(source),
        dest_path=str(outside_dest),
        chain=["Images"],
        confidence=0.9,
        needs_review=False,
        file_hash="hash-456",
    )

    result = undo_move(outside_id)

    assert result.restored_path == source
    assert source.read_text() == "restored"
    assert not outside_dest.exists()


def test_undo_removes_only_undone_embedding_row(tmp_path):
    move_id, source, dest = _record_move(tmp_path)
    source.parent.mkdir(parents=True, exist_ok=True)
    other_path = str(tmp_path / "downloads" / "Images" / "other.jpg")
    vec = np.array([0.6, 0.8], dtype=np.float32)

    movelog.store_embedding(str(dest), vec, "ViT-B-16", "image", file_hash="hash-123")
    movelog.store_embedding(other_path, vec, "ViT-B-16", "image", file_hash="other-hash")

    undo_move(move_id)

    rows = movelog.get_all_embeddings("ViT-B-16", "image")
    assert [row["file_path"] for row in rows] == [other_path]


def test_undo_calls_on_before_move_with_final_target_before_moving(tmp_path):
    move_id, source, dest = _record_move(tmp_path, filename="clip.png", content="restored")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("existing")

    seen = []

    def before_move(target):
        seen.append((target, dest.exists(), target.exists()))

    result = undo_move(move_id, on_before_move=before_move)

    expected = source.parent / "clip(1).png"
    assert seen == [(expected, True, False)]
    assert result.restored_path == expected
    assert expected.read_text() == "restored"


def test_undo_move_oserror_leaves_row_unmarked(tmp_path, monkeypatch):
    move_id, source, dest = _record_move(tmp_path)
    source.parent.mkdir(parents=True, exist_ok=True)

    def fail_move(*args, **kwargs):
        raise PermissionError("file is locked")

    monkeypatch.setattr(shutil, "move", fail_move)

    with pytest.raises(UndoError, match="Could not move"):
        undo_move(move_id)

    assert dest.exists()
    assert not source.exists()
    assert movelog.get_move(move_id)["undone"] is False
