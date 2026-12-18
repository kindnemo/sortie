import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sortie.core.content_classifier.dispatch import ContentDecision, NEEDS_REVIEW, NO_OPINION
from sortie.core.undo import undo_move
from sortie.services import watcher


@pytest.fixture
def watch_directory(tmp_path):
    return tmp_path / "watch"


@pytest.fixture(autouse=True)
def isolated_movelog_db(tmp_path, monkeypatch):
    db_file = tmp_path / "movelog.db"
    monkeypatch.setattr(watcher.movelog, "data_path", lambda filename: db_file)
    return db_file


# ---------- FileClassifier ----------

def test_unique_destination_returns_original_when_available(tmp_path):
    destination = tmp_path / "report.txt"

    assert watcher.FileClassifier.unique_destination(destination) == destination


def test_unique_destination_adds_next_available_suffix(tmp_path):
    destination = tmp_path / "report.txt"
    destination.write_text("original")
    (tmp_path / "report(1).txt").write_text("first copy")

    assert watcher.FileClassifier.unique_destination(destination) == tmp_path / "report(2).txt"


def test_classify_file_moves_known_extension_to_category(watch_directory, tmp_path):
    source = tmp_path / "photo.JPG"
    source.write_text("image data")

    result = watcher.FileClassifier(watch_directory).classify_file(source)

    assert result == watch_directory / "Images" / "photo.JPG"
    assert result.read_text() == "image data"
    assert not source.exists()


def test_classify_file_uses_others_for_unknown_extension(watch_directory, tmp_path):
    source = tmp_path / "data.custom"
    source.write_text("content")

    result = watcher.FileClassifier(watch_directory).classify_file(source)

    assert result == watch_directory / "Others" / "data.custom"
    assert result.exists()


def test_classify_file_avoids_overwriting_existing_file(watch_directory, tmp_path):
    source = tmp_path / "report.txt"
    source.write_text("new")
    existing = watch_directory / "Documents" / "report.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("old")

    result = watcher.FileClassifier(watch_directory).classify_file(source)

    assert result == watch_directory / "Documents" / "report(1).txt"
    assert existing.read_text() == "old"
    assert result.read_text() == "new"


def test_classify_file_does_not_move_file_already_in_destination(watch_directory):
    source = watch_directory / "Documents" / "report.txt"
    source.parent.mkdir(parents=True)
    source.write_text("content")

    result = watcher.FileClassifier(watch_directory).classify_file(source)

    assert result is None
    assert source.exists()


# ---------- Handler ----------

@pytest.mark.parametrize("name", ["partial.tmp", "download.crdownload"])
def test_handler_ignores_temporary_files(watch_directory, monkeypatch, name):
    watch_directory.mkdir()
    source = watch_directory / name
    source.write_text("content")
    wait_for_completion = Mock(return_value=True)
    monkeypatch.setattr(watcher, "wait_for_file_completion", wait_for_completion)

    watcher.Handler(watch_directory).handle_files(source)

    wait_for_completion.assert_not_called()
    assert source.exists()


def test_handler_ignores_files_already_in_category(watch_directory, monkeypatch):
    source = watch_directory / "Images" / "photo.jpg"
    source.parent.mkdir(parents=True)
    source.write_text("content")
    wait_for_completion = Mock(return_value=True)
    monkeypatch.setattr(watcher, "wait_for_file_completion", wait_for_completion)

    watcher.Handler(watch_directory).handle_files(source)

    wait_for_completion.assert_not_called()


def test_handler_processes_file_in_watch_root(tmp_path, monkeypatch):
    source = tmp_path / "a.jpg"
    source.write_text("image data")
    wait_for_completion = Mock(return_value=True)
    monkeypatch.setattr(watcher, "wait_for_file_completion", wait_for_completion)
    monkeypatch.setattr(watcher, "compute_file_hash", lambda _: "file-hash")
    monkeypatch.setattr(watcher.movelog, "find_duplicate", lambda _: False)
    monkeypatch.setattr(watcher.movelog, "log_move", Mock())

    watcher.Handler(tmp_path).handle_files(source)

    wait_for_completion.assert_called_once_with(source)
    assert (tmp_path / "Images" / "a.jpg").exists()


def test_handler_rejects_file_in_nested_subfolder(tmp_path, monkeypatch):
    source = tmp_path / "Images" / "GIFs" / "a.gif"
    source.parent.mkdir(parents=True)
    source.write_text("gif data")
    wait_for_completion = Mock(return_value=True)
    monkeypatch.setattr(watcher, "wait_for_file_completion", wait_for_completion)

    watcher.Handler(tmp_path).handle_files(source)

    wait_for_completion.assert_not_called()
    assert source.exists()


def test_handler_stops_when_file_is_not_complete(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "report.txt"
    source.write_text("content")
    wait_for_completion = Mock(return_value=False)
    monkeypatch.setattr(watcher, "wait_for_file_completion", wait_for_completion)
    classify_file = Mock()
    monkeypatch.setattr(watcher.FileClassifier, "classify_file", classify_file)

    watcher.Handler(watch_directory).handle_files(source)

    wait_for_completion.assert_called_once_with(source)
    classify_file.assert_not_called()
    assert source.exists()


def test_handler_moves_file_and_logs_hash(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "report.txt"
    source.write_text("content")
    monkeypatch.setattr(watcher, "wait_for_file_completion", lambda _: True)
    monkeypatch.setattr(watcher, "compute_file_hash", lambda _: "file-hash")
    monkeypatch.setattr(watcher.movelog, "find_duplicate", lambda _: False)
    log_move = Mock()
    monkeypatch.setattr(watcher.movelog, "log_move", log_move)

    watcher.Handler(watch_directory).handle_files(source)

    destination = watch_directory / "Documents" / "report.txt"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Documents"],
        confidence=None,
        needs_review=False,
        file_hash="file-hash",
    )


def test_handler_sends_duplicate_to_duplicates_folder(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "report.txt"
    source.write_text("content")
    monkeypatch.setattr(watcher, "wait_for_file_completion", lambda _: True)
    monkeypatch.setattr(watcher, "compute_file_hash", lambda _: "known-hash")
    monkeypatch.setattr(watcher.movelog, "find_duplicate", lambda _: True)
    monkeypatch.setattr(watcher.movelog, "log_move", Mock())

    watcher.Handler(watch_directory).handle_files(source)

    assert (watch_directory / "Duplicates" / "report.txt").exists()


def _setup_handler_mocks(monkeypatch, *, is_duplicate=False, file_hash="file-hash"):
    monkeypatch.setattr(watcher, "wait_for_file_completion", lambda _: True)
    monkeypatch.setattr(watcher, "compute_file_hash", lambda _: file_hash)
    monkeypatch.setattr(watcher.movelog, "find_duplicate", lambda _: is_duplicate)
    log_move = Mock()
    monkeypatch.setattr(watcher.movelog, "log_move", log_move)
    return log_move


def test_handler_routes_classified_image_to_subfolder(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(watcher, "classify_content", lambda *_: ContentDecision("memes", 0.9))

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Images" / "memes" / "photo.jpg"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Images", "memes"],
        confidence=0.9,
        needs_review=False,
        file_hash="file-hash",
    )


def test_handler_routes_low_confidence_image_to_needs_review(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(watcher, "classify_content", lambda *_: ContentDecision(NEEDS_REVIEW, 0.1))

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Images" / "Needs Review" / "photo.jpg"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Images", "Needs Review"],
        confidence=0.1,
        needs_review=True,
        file_hash="file-hash",
    )


def test_handler_keeps_no_opinion_image_in_images_root(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(watcher, "classify_content", lambda *_: NO_OPINION)

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Images" / "photo.jpg"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Images"],
        confidence=None,
        needs_review=False,
        file_hash="file-hash",
    )


def test_handler_skips_classify_content_for_duplicate(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    log_move = _setup_handler_mocks(monkeypatch, is_duplicate=True, file_hash="known-hash")
    classify_mock = Mock()
    monkeypatch.setattr(watcher, "classify_content", classify_mock)

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Duplicates" / "photo.jpg"
    assert destination.exists()
    classify_mock.assert_not_called()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Duplicates"],
        confidence=None,
        needs_review=False,
        file_hash="known-hash",
    )


def test_handler_splits_nested_extension_category_for_gif(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "anim.gif"
    source.write_text("gif data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(watcher, "classify_content", Mock(return_value=NO_OPINION))

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Images" / "GIFs" / "anim.gif"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Images", "GIFs"],
        confidence=None,
        needs_review=False,
        file_hash="file-hash",
    )


@pytest.mark.parametrize(
    ("subfolder", "expected_folder"),
    [("memes", "memes"), (NEEDS_REVIEW, "Needs Review")],
)
def test_handler_stores_embedding_at_destination_path(watch_directory, monkeypatch, subfolder, expected_folder):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    _setup_handler_mocks(monkeypatch, file_hash="hash-123")
    vec = np.array([0.6, 0.8], dtype=np.float32)
    monkeypatch.setattr(
        watcher,
        "classify_content",
        lambda *_: ContentDecision(subfolder, 0.9, vec, "ViT-B-16-quickgelu:openai"),
    )

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Images" / expected_folder / "photo.jpg"
    rows = watcher.movelog.get_all_embeddings("ViT-B-16-quickgelu:openai", "image")
    assert len(rows) == 1
    assert rows[0]["file_path"] == str(destination)
    assert rows[0]["file_hash"] == "hash-123"
    np.testing.assert_allclose(rows[0]["embedding"], vec, rtol=1e-5)


@pytest.mark.parametrize(
    "decision",
    [
        NO_OPINION,
        ContentDecision("memes", 0.9, np.array([1.0, 0.0], dtype=np.float32), None),
    ],
)
def test_handler_skips_store_embedding_when_embedding_or_model_missing(watch_directory, monkeypatch, decision):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    _setup_handler_mocks(monkeypatch)
    store_embedding = Mock()
    monkeypatch.setattr(watcher.movelog, "store_embedding", store_embedding)
    monkeypatch.setattr(watcher, "classify_content", lambda *_: decision)

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    store_embedding.assert_not_called()


def test_handler_logs_move_when_store_embedding_fails(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "photo.jpg"
    source.write_text("image data")
    log_move = _setup_handler_mocks(monkeypatch)
    vec = np.array([0.6, 0.8], dtype=np.float32)
    monkeypatch.setattr(
        watcher,
        "classify_content",
        lambda *_: ContentDecision("memes", 0.9, vec, "ViT-B-16-quickgelu:openai"),
    )
    monkeypatch.setattr(
        watcher.movelog,
        "store_embedding",
        Mock(side_effect=RuntimeError("db write failed")),
    )

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    assert (watch_directory / "Images" / "memes" / "photo.jpg").exists()
    log_move.assert_called_once()


def test_handler_routes_classified_document_to_subfolder(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "resume.pdf"
    source.write_text("pdf data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(
        watcher,
        "classify_content",
        lambda *_: ContentDecision("resume", 0.85, modality="document"),
    )

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Documents" / "resume" / "resume.pdf"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Documents", "resume"],
        confidence=0.85,
        needs_review=False,
        file_hash="file-hash",
    )


def test_handler_routes_low_confidence_document_to_needs_review(watch_directory, monkeypatch):
    watch_directory.mkdir()
    source = watch_directory / "notes.pdf"
    source.write_text("pdf data")
    log_move = _setup_handler_mocks(monkeypatch)
    monkeypatch.setattr(
        watcher,
        "classify_content",
        lambda *_: ContentDecision(NEEDS_REVIEW, 0.1, modality="document"),
    )

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Documents" / "Needs Review" / "notes.pdf"
    assert destination.exists()
    log_move.assert_called_once_with(
        source_path=str(source),
        dest_path=str(destination),
        chain=["Documents", "Needs Review"],
        confidence=0.1,
        needs_review=True,
        file_hash="file-hash",
    )


@pytest.mark.parametrize(
    ("subfolder", "expected_folder"),
    [("resume", "resume"), (NEEDS_REVIEW, "Needs Review")],
)
def test_handler_stores_document_embedding_with_document_modality(
    watch_directory, monkeypatch, subfolder, expected_folder
):
    watch_directory.mkdir()
    source = watch_directory / "resume.pdf"
    source.write_text("pdf data")
    _setup_handler_mocks(monkeypatch, file_hash="doc-hash-123")
    vec = np.array([0.6, 0.8], dtype=np.float32)
    monkeypatch.setattr(
        watcher,
        "classify_content",
        lambda *_: ContentDecision(
            subfolder, 0.9, vec, "sentence-transformers/all-MiniLM-L12-v2", modality="document"
        ),
    )

    watcher.Handler(watch_directory, tree=object()).handle_files(source)

    destination = watch_directory / "Documents" / expected_folder / "resume.pdf"
    rows = watcher.movelog.get_all_embeddings("sentence-transformers/all-MiniLM-L12-v2", "document")
    assert len(rows) == 1
    assert rows[0]["file_path"] == str(destination)
    assert rows[0]["file_hash"] == "doc-hash-123"
    assert rows[0]["modality"] == "document"
    np.testing.assert_allclose(rows[0]["embedding"], vec, rtol=1e-5)
    assert watcher.movelog.get_all_embeddings("sentence-transformers/all-MiniLM-L12-v2", "image") == []


@pytest.mark.parametrize(
    ("method", "attribute"),
    [("on_created", "src_path"), ("on_moved", "dest_path")],
)
def test_event_methods_pass_file_path_to_handler(watch_directory, method, attribute, monkeypatch):
    handler = watcher.Handler(watch_directory)
    handle_files = Mock()
    monkeypatch.setattr(handler, "handle_files", handle_files)
    event = SimpleNamespace(is_directory=False, **{attribute: "C:/incoming/report.txt"})

    getattr(handler, method)(event)

    handle_files.assert_called_once_with(Path("C:/incoming/report.txt"))


def test_event_methods_ignore_directories(watch_directory, monkeypatch):
    handler = watcher.Handler(watch_directory)
    handle_files = Mock()
    monkeypatch.setattr(handler, "handle_files", handle_files)
    event = SimpleNamespace(is_directory=True, src_path="ignored", dest_path="ignored")

    handler.on_created(event)
    handler.on_moved(event)

    handle_files.assert_not_called()


# ---------- Configuration and entry point ----------

def test_resolve_watch_directory_prefers_command_line_value(monkeypatch):
    get_saved_directory = Mock(return_value=Path("saved"))
    monkeypatch.setattr(watcher, "settings", SimpleNamespace(get_watch_directory=get_saved_directory))

    folder, source = watcher.resolve_watch_directory("from-cli")

    assert folder == Path("from-cli")
    assert source == "command line"
    get_saved_directory.assert_not_called()


def test_resolve_watch_directory_uses_saved_setting(monkeypatch):
    saved = Path("saved-folder")
    monkeypatch.setattr(watcher, "settings", SimpleNamespace(get_watch_directory=lambda: saved))

    assert watcher.resolve_watch_directory(None) == (saved, "saved settings")


def test_resolve_watch_directory_uses_default_without_settings(monkeypatch, tmp_path):
    default = tmp_path / "default"
    monkeypatch.setattr(watcher.settings, "get_watch_directory", lambda: None)
    monkeypatch.setattr(watcher, "WATCH_DIRECTORY", default)

    assert watcher.resolve_watch_directory(None) == (default, "dev default")


def test_main_starts_watcher_for_existing_cli_directory(tmp_path, monkeypatch, capsys):
    started_with = []

    class FakeWatch:
        def __init__(self, folder, tree=None):
            started_with.append(folder)

        def run(self):
            pass

    monkeypatch.setattr(watcher, "OnMyWatch", FakeWatch)

    assert watcher.main([str(tmp_path)]) == 0
    assert started_with == [tmp_path]
    assert f"Watching {tmp_path} (from command line)" in capsys.readouterr().out


def test_main_rejects_missing_cli_directory(tmp_path, capsys):
    missing = tmp_path / "missing"

    assert watcher.main([str(missing)]) == 1
    assert "Watch folder not found" in capsys.readouterr().out


# ---------- Undo suppression ----------

def test_path_suppressor_ignores_until_ttl_expires(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(watcher.time, "monotonic", lambda: now[0])

    suppressor = watcher.PathSuppressor(default_ttl=5.0)
    target = tmp_path / "Photo.JPG"
    suppressor.ignore(target)

    assert suppressor.is_ignored(target) is True
    if os.name == "nt":
        assert suppressor.is_ignored(Path(str(target).lower())) is True

    # Repeated checks before expiry must keep ignoring (covers duplicate OS events).
    now[0] = 104.9
    assert suppressor.is_ignored(target) is True

    now[0] = 105.0
    assert suppressor.is_ignored(target) is False


def test_handler_skips_suppressed_path_and_sorts_after_ttl(watch_directory, monkeypatch):
    now = [10.0]
    monkeypatch.setattr(watcher.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(watcher, "wait_for_file_completion", lambda _: True)
    monkeypatch.setattr(watcher, "compute_file_hash", lambda _: "file-hash")

    watch_directory.mkdir()
    suppressor = watcher.PathSuppressor(default_ttl=5.0)
    handler = watcher.Handler(watch_directory, suppressor=suppressor)

    source = watch_directory / "note.txt"
    source.write_text("hello")
    handler.handle_files(source)

    moves = watcher.movelog.get_recent_moves()
    assert len(moves) == 1
    sorted_dest = watch_directory / "Documents" / "note.txt"
    assert sorted_dest.exists()

    result = undo_move(moves[0]["id"], on_before_move=suppressor.ignore)
    assert result.restored_path == source

    handler.on_created(SimpleNamespace(is_directory=False, src_path=str(source)))
    handler.on_moved(SimpleNamespace(is_directory=False, dest_path=str(source)))

    assert source.exists()
    assert not sorted_dest.exists()
    assert len(watcher.movelog.get_recent_moves()) == 1

    # Once the TTL expires, a new event for the same path is sorted normally.
    now[0] = 16.0
    handler.on_created(SimpleNamespace(is_directory=False, src_path=str(source)))

    assert not source.exists()
    assert sorted_dest.exists()
    assert len(watcher.movelog.get_recent_moves()) == 2


def test_on_my_watch_does_not_resort_undone_file(watch_directory, monkeypatch):
    monkeypatch.setattr(watcher, "wait_for_file_completion", lambda _: True)
    watch_directory.mkdir()

    watch = watcher.OnMyWatch(watch_directory)
    watch.start()
    try:
        # Allow the OS directory handle to finish opening before dropping the file.
        time.sleep(0.05)

        source = watch_directory / "note.txt"
        sorted_dest = watch_directory / "Documents" / "note.txt"
        source.write_text("hello")

        deadline = time.monotonic() + 5.0
        moves = []
        while time.monotonic() < deadline:
            moves = watcher.movelog.get_recent_moves()
            if moves and sorted_dest.exists() and not source.exists():
                break
            time.sleep(0.05)

        assert len(moves) == 1
        assert sorted_dest.exists()

        result = undo_move(moves[0]["id"], on_before_move=watch.suppressor.ignore)
        assert result.restored_path == source

        # Wait long enough for any watchdog events from the undo move to fire.
        time.sleep(0.6)

        current_moves = watcher.movelog.get_recent_moves()
        assert source.exists()
        assert source.read_text() == "hello"
        assert not sorted_dest.exists()
        assert len(current_moves) == 1
        assert current_moves[0]["undone"] is True
    finally:
        watch.stop()
