"""Content digests: the one SHA-256 of a file, a dir, or either (what a `sha256` pins).

* `file_sha256(path)`: hex SHA-256 of a file's bytes.
* `content_sha256(root)`: hex SHA-256 over a dir's files (sorted POSIX relpaths and
  per-file SHA-256s; `.git`, byte-code caches and editor litter skipped), so it only changes
  with the content and is the same on every machine.
* `path_digest(path)`: `content_sha256` of a dir, else `file_sha256`. This is what a
  task's `build.inputs` / `verify.assets` / `[[assets]]` `sha256` pins.

Files are read in 1 MiB chunks, so multi-GB scene assets hash in constant memory.

Stdlib only (layer 0): world processes and engine venvs import this module.
"""

import hashlib
from pathlib import Path

CHUNK_SIZE = 1 << 20
# Never part of a dir's content hash (VCS metadata, byte-code caches, editor litter).
_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
_SKIP_SUFFIXES = (".pyc", ".pyo")
_SKIP_NAMES = frozenset({".DS_Store"})


def file_hash(path: Path) -> "hashlib._Hash":
    """The SHA-256 hash object of a file's bytes, read in `CHUNK_SIZE` chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(CHUNK_SIZE):
            h.update(block)
    return h


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file's bytes (streamed)."""
    return file_hash(path).hexdigest()


def content_sha256(root: Path) -> str:
    """Hex SHA-256 over a dir's files: sorted POSIX relpaths and per-file SHA-256s."""
    root = Path(root)
    lines: list[str] = []
    # Sorted by POSIX relpath, so the order (and digest) is the same on every OS.
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if not path.is_file() or path.name in _SKIP_NAMES or path.suffix in _SKIP_SUFFIXES:
            continue
        lines.append(f"{rel.as_posix()}\0{file_sha256(path)}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def path_digest(path: Path) -> str:
    """`content_sha256` of a dir, else `file_sha256` of a file."""
    path = Path(path)
    return content_sha256(path) if path.is_dir() else file_sha256(path)


__all__ = ["CHUNK_SIZE", "content_sha256", "file_hash", "file_sha256", "path_digest"]
