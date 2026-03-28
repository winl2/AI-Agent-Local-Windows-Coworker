"""
executor.py — Wires tools together and exposes actions the Planner can call.
Every action passes through the PolicyEngine before execution.
"""

from __future__ import annotations
import sys
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(__file__))

import fnmatch
import subprocess
import webbrowser

from file_tools import FileTools
from shell_tools import ShellTools
from git_tools import GitTools
from memory import Logger
from policy import PolicyEngine


class Executor:
    def __init__(self, logger: Logger = None, agent_mode: str = "CONFIRM"):
        self.files  = FileTools()
        self.shell  = ShellTools()
        self.git    = GitTools()
        self.logger = logger or Logger()
        self.policy = PolicyEngine(logger=self.logger)
        self.agent_mode = agent_mode  # mutable — updated by Agent when mode changes

    # ------------------------------------------------------------------
    # Internal: policy-guarded execution wrapper
    # ------------------------------------------------------------------

    def _guarded(self, action: str, params: dict, fn, *args, **kwargs):
        """
        Check policy, then execute fn(*args, **kwargs) if allowed.
        Returns (success: bool, result).
        """
        allowed, reason = self.policy.decide(action, params, self.agent_mode)
        if not allowed:
            return False, None
        try:
            result = fn(*args, **kwargs)
            self.logger.log(f"exec_{action}", {"params": params, "status": "ok"})
            return True, result
        except Exception as e:
            self.logger.log(f"exec_{action}", {"params": params, "status": "error", "error": str(e)})
            print(f"[Executor] ERROR in {action}: {e}")
            return False, None

    # ------------------------------------------------------------------
    # File actions
    # ------------------------------------------------------------------

    def create_file(self, path: str, content: str = ""):
        ok, _ = self._guarded(
            "create_file", {"path": path},
            self.files.create_file, path, content,
        )
        return ok

    def read_file(self, path: str) -> str | None:
        ok, result = self._guarded(
            "read_file", {"path": path},
            self.files.read_file, path,
        )
        return result if ok else None

    def overwrite_file(self, path: str, content: str):
        ok, _ = self._guarded(
            "overwrite_file", {"path": path},
            self.files.overwrite_file, path, content,
        )
        return ok

    def delete_file(self, path: str):
        ok, _ = self._guarded(
            "delete_file", {"path": path},
            self.files.delete_file, path,
        )
        return ok

    def move_file(self, src: str, dst: str):
        ok, _ = self._guarded(
            "move_file", {"src": src, "dst": dst},
            self.files.move_file, src, dst,
        )
        return ok

    # ------------------------------------------------------------------
    # Shell actions
    # ------------------------------------------------------------------

    def run_shell(self, command: str, cwd: str = None):
        ok, result = self._guarded(
            "run_shell", {"command": command, "cwd": cwd or ""},
            self.shell.run, command, cwd,
        )
        return result if ok else None

    # ------------------------------------------------------------------
    # Git actions
    # ------------------------------------------------------------------

    def git_status(self):
        ok, out = self._guarded(
            "git_status", {},
            self.git.status,
        )
        if ok and out:
            print(out)
        return out if ok else None

    def git_commit(self, message: str):
        ok, _ = self._guarded(
            "git_commit", {"message": message},
            lambda: (self.git.add(), self.git.commit(message)),
        )
        return ok

    # ------------------------------------------------------------------
    # Directory & search actions
    # ------------------------------------------------------------------

    def list_dir(self, path: str = ".") -> list[str] | None:
        ok, result = self._guarded(
            "list_dir", {"path": path},
            self.files.list_dir, path,
        )
        return result if ok else None

    def search_files(self, root: str = ".", pattern: str = "*") -> list[str] | None:
        """Recursively search root for files matching pattern (glob or substring)."""
        ok, result = self._guarded(
            "search_files", {"path": root, "content": pattern},
            self._do_search, root, pattern,
        )
        return result if ok else None

    def _do_search(self, root: str, pattern: str) -> list[str]:
        matches = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Skip hidden / cache dirs
            dirnames[:] = [d for d in dirnames if not d.startswith((".","__pycache__"))]
            for fname in filenames:
                if fnmatch.fnmatch(fname.lower(), pattern.lower()) or pattern.lower() in fname.lower():
                    matches.append(os.path.join(dirpath, fname))
        return matches

    # ------------------------------------------------------------------
    # Open actions (URL, folder, app)
    # ------------------------------------------------------------------

    def open_url(self, url: str) -> bool:
        ok, _ = self._guarded(
            "open_url", {"path": url},
            webbrowser.open, url,
        )
        return ok

    def open_folder(self, path: str) -> bool:
        ok, _ = self._guarded(
            "open_folder", {"path": path},
            self._do_open_folder, path,
        )
        return ok

    def _do_open_folder(self, path: str) -> None:
        path = os.path.normpath(path)
        subprocess.Popen(["explorer", path])
        self.logger.log("open_folder", path)

    def open_app_direct(self, app_name: str) -> bool:
        ok, _ = self._guarded(
            "open_app_direct", {"action": app_name},
            self._do_open_app, app_name,
        )
        return ok

    def _do_open_app(self, app_name: str) -> None:
        try:
            os.startfile(app_name)
        except (AttributeError, OSError):
            subprocess.Popen(app_name, shell=True)
        self.logger.log("open_app_direct", app_name)

    # ------------------------------------------------------------------
    # Extension points (stubs — wired to tools/browser_tools, tools/app_tools)
    # ------------------------------------------------------------------

    def browser_action(self, action_type: str, target: str, **kwargs):
        """
        Extension point for browser automation.
        action_type: e.g. 'open', 'fill_form', 'click', 'screenshot'
        target: URL or CSS selector
        """
        try:
            from browser_tools import BrowserTools
            bt = BrowserTools()
        except ImportError:
            print("[Executor] browser_tools not available — install dependencies first.")
            return None

        ok, result = self._guarded(
            "browser_action", {"action_type": action_type, "target": target, **kwargs},
            bt.execute, action_type, target, **kwargs,
        )
        return result if ok else None

    def app_action(self, app_name: str, action_type: str, **kwargs):
        """
        Extension point for desktop app automation.
        app_name: e.g. 'notepad', 'excel'
        action_type: e.g. 'open', 'type', 'click', 'screenshot'
        """
        try:
            from app_tools import AppTools
            at = AppTools()
        except ImportError:
            print("[Executor] app_tools not available — install dependencies first.")
            return None

        ok, result = self._guarded(
            "app_action", {"app_name": app_name, "action_type": action_type, **kwargs},
            at.execute, app_name, action_type, **kwargs,
        )
        return result if ok else None
