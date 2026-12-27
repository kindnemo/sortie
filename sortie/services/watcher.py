import os
import threading
import argparse
import sys
import time 
import shutil
from pathlib import Path

from sortie.core.content_classifier.document import document_candidates
from sortie.core import movelog, settings


saved = settings.get_watch_directory()

if __package__ in {None, ""}:
    # watcher.py now lives directly under sortie/services, so parents[2] is
    # the repository root needed to resolve the ``sortie`` package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from sortie.core.extension_classifier.JIT import wait_for_file_completion
from sortie.core.extension_classifier.extension_map import EXT_MAP
from sortie.core.file_ops import unique_destination
from sortie.core.hash_util import compute_file_hash
from sortie.core.config import CategoryNode
from sortie.core.content_classifier.image import image_candidates
from sortie.core.content_classifier.dispatch import classify_content, NO_OPINION, NEEDS_REVIEW


# Directory to monitor
# Changing it later to user based input
WATCH_DIRECTORY = Path("D:/sortie-test-folder")

# Classifying files based on their extensions and moving them to respective folders 
class FileClassifier: 
    def __init__(self, watch_directory: Path = WATCH_DIRECTORY):
        self.watch_directory = Path(watch_directory)

    unique_destination = staticmethod(unique_destination)
    


    def classify_file(self, file_path: Path, folder_override: str = None) -> Path | None:
        
        # Defining target folder
        folder_name = folder_override if folder_override is not None else EXT_MAP.get(file_path.suffix.lower(), "Others")
        destination_folder = self.watch_directory / folder_name

        # Creating the directory if it doesn't exist
        destination_folder.mkdir(parents=True, exist_ok=True)
        destination_file = destination_folder / file_path.name

        # Preventing moving a file into itself if its already in the right spot 
        if file_path == destination_file:
            return 
        
        destination_file = self.unique_destination(destination_file)
        # Moving the file to the destination folder
        try:
            shutil.move(str(file_path), str(destination_file))
            print(f"Moved {file_path.name} to {destination_file}")
            return destination_file
        except Exception as e:
            print(F"Error Moving file {file_path.name}: {e}")



# Adding an ignore path class for undo.py
class PathSuppressor:
    def __init__(self, default_ttl:float = 10.0):
        self.default_ttl = default_ttl
        self._entries: dict[str, float] = {}
        self._lock = threading.Lock()
    
    @staticmethod
    def _normalize(path: Path | str) -> str:
        return os.path.normcase(str(Path(path).resolve()))

    def ignore(self, path: Path | str, ttl: float | None = None) -> None:
        key = self._normalize(path)
        expires_at = time.monotonic() + (self.default_ttl if ttl is None else ttl)
        with self._lock:
            self._entries[key] = expires_at

    def is_ignored(self, path: Path | str) -> bool:
        key = self._normalize(path)
        now = time.monotonic()
        with self._lock:
            expired = [k for k, exp in self._entries.items() if exp <= now]
            for k in expired:
                del self._entries[k]
            return key in self._entries    


class OnMyWatch:

    def __init__(self, watch_directory : Path = WATCH_DIRECTORY, tree = None, suppressor: PathSuppressor | None = None):  #Defaulting to D directory for now
        self.watch_directory = Path(watch_directory )
        self.observer = Observer()
        self.tree = tree
        self.suppressor = suppressor if suppressor is not None else PathSuppressor()

    def start(self):
        """Start The Watcher service"""
        event_handler = Handler(self.watch_directory, tree = self.tree, suppressor=self.suppressor)

        self.observer.schedule(event_handler, self.watch_directory, recursive=False)
        self.observer.start()

    def stop(self):
        "Stops The Watcher service cleanly"
        self.observer.stop()
        self.observer.join()

    def run(self):
        self.start()
        try:
            while True:
                time.sleep(5) 
        except KeyboardInterrupt:
            self.stop()
            print("Observer Stopped")      


# Handler class to handle all events
class Handler(FileSystemEventHandler):
    def __init__(self, watch_directory: Path, tree=None, suppressor: PathSuppressor | None = None):
        self.watch_directory = watch_directory
        self.watch_root = Path(watch_directory).resolve()
        self.tree = tree
        self.suppressor = suppressor

    # Main File Handler Function
    def handle_files(self, file_path: Path):

        # Checking if a file is already in a subfolder to prevent infinite calling of the JIT function 
        if file_path.parent.resolve() != self.watch_root:
            return

        extension = file_path.suffix.lower()

        # Ignoring temporary placeholder files form chrome and firefox
        if extension == ".tmp" or extension == ".crdownload":
            return 
        print(f"Hey, {file_path} is ready!")
        print(f"File name: {file_path.name}, Extension: {file_path.suffix}")

        if not file_path.exists():
            return

        if self.suppressor is not None and self.suppressor.is_ignored(file_path):
            return  # Returns the watcher if the files is ignored by undoing

        if not wait_for_file_completion(file_path):
            return
        # Classifying the file based on its extension
        # classifier = FileClassifier(self.watch_directory)
        # classifier.classify_file(file_path)

        # Hash the file, decide the folder and move log
        file_hash = None

        try:
            if file_path.stat().st_size > 0:
                file_hash = compute_file_hash(file_path)
        except OSError as e:
            print(f" Could not hash {file_path.name}: {e}")

        is_duplicate = False
        if file_hash and movelog.find_duplicate(file_hash):
            is_duplicate = True
        folder_name = "Duplicates" if is_duplicate else EXT_MAP.get(extension, "Others")


        # Plugging in CLIP Classification from here
        decision = NO_OPINION
        if self.tree is not None and not is_duplicate:
            decision = classify_content(file_path, folder_name, self.tree)

        chain = list(Path(folder_name).parts)
        if decision.subfolder is not None:
            chain.append(decision.subfolder)
        target = "/".join(chain)
            
        if not file_path.exists():
            return


        classifier = FileClassifier(self.watch_directory)
        new_path = classifier.classify_file(file_path, folder_override=target)

        if new_path:
            try:
                movelog.log_move(
                    source_path = str(file_path),
                    dest_path = str(new_path),
                    chain = chain,
                    confidence = decision.confidence,
                    needs_review = (decision.subfolder == NEEDS_REVIEW),
                    file_hash = file_hash
                )
            except Exception as e:
                print(f"Error logging move for {file_path.name}: {e}")

            if decision.embedding is not None and decision.model_name is not None:
                try:
                    movelog.store_embedding(
                        file_path = str(new_path),
                        embedding = decision.embedding,
                        model_name = decision.model_name,
                        modality = decision.modality,
                        file_hash = file_hash,
                    )
                except Exception as e:
                    print(f"Error storing embedding for {file_path.name}: {e}")
        

        

    def on_created(self, event):
        if event.is_directory:
            return None

        self.handle_files(Path(event.src_path))
    
    
    def on_moved(self, event):
        if event.is_directory:
            return None
        self.handle_files(Path(event.dest_path))

def resolve_watch_directory(cli_value: str | None) -> tuple[Path, str]:
    """
    Decide which folder to watch.

    Priority: command-line argument, then saved setting, then dev default.
    Returns (folder, source) where source names where the folder came from.
    """
    if cli_value:
        return Path(cli_value), "command line"

    saved = settings.get_watch_directory() if settings is not None else None
    if saved is not None:
        return saved, "saved settings"

    return WATCH_DIRECTORY, "dev default"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch a folder and sort files by extension.")
    parser.add_argument(
        "watch_directory",
        nargs="?",
        default=None,
        help="Folder to watch. If omitted, the saved setting is used.",
    )
    args = parser.parse_args(argv)

    folder, source = resolve_watch_directory(args.watch_directory)

    # Only the dev fallback is auto-created. A CLI or saved folder that
    # doesn't exist should be reported, not silently recreated.
    if source == "dev default":
        print(f"No watch folder configured, using dev default: {folder}")
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"Could not create dev folder {folder}: {e}")
            return 1

    if not folder.is_dir():
        print(f"Watch folder not found: {folder} (from {source})")
        return 1

    tree = None
    try:
        tree = CategoryNode.load_category_tree()
        cands = image_candidates(tree)
        if not cands:
            print("Warning: no image subcategories with prompts found")
        else:
            print(f"CLIP candidates: {[name for name, _ in cands]}")
            print(f"Document candidates: {[name for name, _ in document_candidates(tree)]}")
    except Exception as e:
        print(f"Warning: could not load category tree ({e}); sorting by extension only")
    
    print(f"Watching {folder} (from {source})")
    from sortie.core.backfill import start_backfill_thread
    start_backfill_thread(folder)
    OnMyWatch(folder, tree=tree).run()
    return 0

if __name__ == "__main__":
    sys.exit(main())
