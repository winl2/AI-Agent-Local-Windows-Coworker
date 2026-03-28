"""
file_tools.py — Safe file system operations.
"""

import os
import shutil
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent-core"))
from safety import safe_execute


class FileTools:
    def read_file(self, path: str) -> str:
        with open(path, encoding="utf-8") as f:
            return f.read()

    def create_file(self, path: str, content: str = "") -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[FileTools] Created: {path}")
        return True

    def overwrite_file(self, path: str, content: str) -> bool:
        ok, result = safe_execute(
            "overwrite_file", path,
            self._write, path, content
        )
        return ok

    def _write(self, path: str, content: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[FileTools] Overwrote: {path}")

    def delete_file(self, path: str) -> bool:
        ok, _ = safe_execute(
            "delete_file", path,
            os.remove, path
        )
        if ok:
            print(f"[FileTools] Deleted: {path}")
        return ok

    def move_file(self, src: str, dst: str) -> bool:
        ok, _ = safe_execute(
            "move_file", f"{src} → {dst}",
            shutil.move, src, dst
        )
        if ok:
            print(f"[FileTools] Moved: {src} → {dst}")
        return ok

    def list_dir(self, path: str = ".") -> list[str]:
        return os.listdir(path)

    def file_exists(self, path: str) -> bool:
        return os.path.exists(path)
