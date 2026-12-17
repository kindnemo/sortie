from pathlib import Path


def unique_destination(destination: Path) -> Path:
    """Return a path that does not exist yet, appending ``(n)`` if needed."""
    if not destination.exists():
        return destination

    counter = 1
    while True:
        candidate = destination.with_name(f"{destination.stem}({counter}){destination.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1
