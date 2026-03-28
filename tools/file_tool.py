"""
tools/file_tool.py — File system scanning, analysis, and safe deletion.

Functions
---------
  scan_directory(path)              Summarise a directory: counts, sizes, top files
  find_large_files(path, mb)        Find files above a size threshold (recursive)
  find_temp_files(path)             Find temporary / junk files (recursive)
  delete_files(paths, confirm)      Delete a list of files after optional confirmation

All functions return structured data; the controller handles display formatting.
No file is deleted without either confirm=False being set explicitly or the user
typing 'y' at the confirmation prompt.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Files / directory names that indicate temporary or junk content
TEMP_PATTERNS: list[str] = [
    "*.tmp", "*.temp", "*.bak", "*.swp", "*.swo",
    "~$*",                    # Office lock files
    "Thumbs.db", ".DS_Store", "desktop.ini",
    "*.pyc", "*.pyo",
    "__pycache__",
]

# File extensions for temp detection (lower-case)
TEMP_EXTENSIONS: set[str] = {".tmp", ".temp", ".bak", ".swp", ".swo", ".pyc", ".pyo"}

# Names that always indicate temp/junk regardless of extension
TEMP_NAMES: set[str] = {"thumbs.db", ".ds_store", "desktop.ini"}

# Prefixes typical of Office lock files
TEMP_PREFIXES: tuple[str, ...] = ("~$",)

# Paths the agent must never scan or delete from (safety)
BLOCKED_PATHS: list[str] = [
    r"C:\Windows",
    r"C:\Program Files",
    r"C:\Program Files (x86)",
    r"C:\ProgramData",
    r"C:\System Volume Information",
    r"C:\Recovery",
    r"C:\Boot",
]

# Default large-file threshold in MB
DEFAULT_LARGE_MB: float = 50.0

# Maximum files shown in scan summary
MAX_SCAN_DISPLAY: int = 20


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FileEntry:
    """Metadata for a single file."""
    path:       Path
    size_bytes: int

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def size_human(self) -> str:
        """Return a human-readable size string."""
        b = self.size_bytes
        if b < 1024:
            return f"{b} B"
        if b < 1024 ** 2:
            return f"{b / 1024:.1f} KB"
        if b < 1024 ** 3:
            return f"{b / (1024 ** 2):.1f} MB"
        return f"{b / (1024 ** 3):.2f} GB"


@dataclass
class ScanResult:
    """Result of scan_directory()."""
    root:             Path
    file_count:       int       = 0
    dir_count:        int       = 0
    total_bytes:      int       = 0
    top_files:        list[FileEntry] = field(default_factory=list)
    error:            str       = ""

    @property
    def total_human(self) -> str:
        b = self.total_bytes
        if b < 1024:
            return f"{b} B"
        if b < 1024 ** 2:
            return f"{b / 1024:.1f} KB"
        if b < 1024 ** 3:
            return f"{b / (1024 ** 2):.1f} MB"
        return f"{b / (1024 ** 3):.2f} GB"

    @property
    def ok(self) -> bool:
        return self.error == ""


# ---------------------------------------------------------------------------
# Safety helpers
# ---------------------------------------------------------------------------

def _is_blocked(path: Path) -> bool:
    """Return True if path is inside a protected system directory."""
    normalized = str(path).lower()
    return any(normalized.startswith(b.lower()) for b in BLOCKED_PATHS)


def _safe_path(path: str | Path) -> tuple[Path | None, str]:
    """
    Resolve and validate a path.
    Returns (Path, "") on success or (None, error_message) on failure.
    """
    try:
        p = Path(path).resolve()
    except (OSError, ValueError) as e:
        return None, f"Invalid path: {e}"

    if _is_blocked(p):
        return None, f"Blocked: '{p}' is a protected system directory."

    if not p.exists():
        return None, f"Path does not exist: {p}"

    return p, ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scan_directory(path: str | Path) -> ScanResult:
    """
    Summarise the contents of a directory.

    Returns a ScanResult with:
    - file and directory counts
    - total size of all files
    - top MAX_SCAN_DISPLAY files by size
    """
    p, err = _safe_path(path)
    if p is None:
        return ScanResult(root=Path(path), error=err)

    if not p.is_dir():
        return ScanResult(root=p, error=f"Not a directory: {p}")

    logger.info("scan_directory: %s", p)

    all_files: list[FileEntry] = []
    dir_count  = 0
    total_bytes = 0

    try:
        for entry in p.rglob("*"):
            # Skip hidden system dirs
            if any(part.startswith((".", "__pycache__")) for part in entry.parts):
                continue
            if entry.is_dir():
                dir_count += 1
            elif entry.is_file():
                try:
                    size = entry.stat().st_size
                    total_bytes += size
                    all_files.append(FileEntry(path=entry, size_bytes=size))
                except (OSError, PermissionError):
                    pass
    except PermissionError as e:
        return ScanResult(root=p, error=f"Permission denied: {e}")

    all_files.sort(key=lambda f: f.size_bytes, reverse=True)
    top = all_files[:MAX_SCAN_DISPLAY]

    return ScanResult(
        root        = p,
        file_count  = len(all_files),
        dir_count   = dir_count,
        total_bytes = total_bytes,
        top_files   = top,
    )


def find_large_files(
    path: str | Path,
    threshold_mb: float = DEFAULT_LARGE_MB,
) -> list[FileEntry] | str:
    """
    Find files larger than threshold_mb (default 50 MB), sorted largest first.
    Returns a list of FileEntry objects, or an error string.
    """
    p, err = _safe_path(path)
    if p is None:
        return err

    if not p.is_dir():
        return f"Not a directory: {p}"

    threshold_bytes = int(threshold_mb * 1024 * 1024)
    results: list[FileEntry] = []

    logger.info("find_large_files: %s  threshold=%.0f MB", p, threshold_mb)

    try:
        for entry in p.rglob("*"):
            if entry.is_file():
                try:
                    size = entry.stat().st_size
                    if size >= threshold_bytes:
                        results.append(FileEntry(path=entry, size_bytes=size))
                except (OSError, PermissionError):
                    pass
    except PermissionError as e:
        return f"Permission denied: {e}"

    results.sort(key=lambda f: f.size_bytes, reverse=True)
    return results


def find_temp_files(path: str | Path) -> list[Path] | str:
    """
    Find temporary / junk files recursively under path.
    Identifies files by extension, name, or known prefix.
    Returns a list of Path objects, or an error string.
    """
    p, err = _safe_path(path)
    if p is None:
        return err

    if not p.is_dir():
        return f"Not a directory: {p}"

    logger.info("find_temp_files: %s", p)

    results: list[Path] = []

    try:
        for entry in p.rglob("*"):
            if not entry.is_file():
                continue
            name = entry.name.lower()
            ext  = entry.suffix.lower()

            is_temp = (
                ext in TEMP_EXTENSIONS
                or name in TEMP_NAMES
                or any(name.startswith(pfx.lower()) for pfx in TEMP_PREFIXES)
            )
            if is_temp:
                results.append(entry)
    except PermissionError as e:
        return f"Permission denied: {e}"

    return sorted(results)


def delete_files(
    paths: list[str | Path],
    confirm: bool = True,
) -> tuple[int, list[str]]:
    """
    Delete a list of files.

    Parameters
    ----------
    paths   : Files or directories to delete.
    confirm : If True, prompt the user before deleting anything.
              Set False only in automated/test contexts.

    Returns
    -------
    (deleted_count: int, errors: list[str])
    """
    if not paths:
        return 0, ["No files provided."]

    # Resolve and validate all paths first
    resolved: list[Path] = []
    errors:   list[str]  = []

    for raw in paths:
        p, err = _safe_path(raw)
        if p is None:
            errors.append(err)
        else:
            resolved.append(p)

    if not resolved:
        return 0, errors

    if confirm:
        print(f"\n  The following {len(resolved)} item(s) will be deleted:")
        for p in resolved:
            size_str = ""
            try:
                if p.is_file():
                    size_str = f"  ({FileEntry(p, p.stat().st_size).size_human})"
            except OSError:
                pass
            print(f"    - {p}{size_str}")

        try:
            answer = input("\n  Confirm delete? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"

        if answer != "y":
            print("  Cancelled.")
            return 0, []

    deleted = 0
    for p in resolved:
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            deleted += 1
            logger.info("deleted: %s", p)
        except (OSError, PermissionError) as e:
            msg = f"Could not delete {p}: {e}"
            errors.append(msg)
            logger.warning(msg)

    return deleted, errors
