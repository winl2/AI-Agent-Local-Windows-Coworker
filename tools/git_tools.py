"""
git_tools.py — Git operations via shell.
"""

import subprocess
import os


class GitTools:
    def __init__(self, repo_path: str = "."):
        self.repo_path = repo_path

    def _git(self, *args) -> dict:
        result = subprocess.run(
            ["git", *args],
            cwd=self.repo_path,
            capture_output=True,
            text=True,
        )
        return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}

    def status(self) -> str:
        return self._git("status")["stdout"]

    def init(self) -> str:
        return self._git("init")["stdout"]

    def add(self, path: str = ".") -> str:
        return self._git("add", path)["stdout"]

    def commit(self, message: str) -> str:
        return self._git("commit", "-m", message)["stdout"]

    def log(self, n: int = 10) -> str:
        return self._git("log", f"--oneline", f"-{n}")["stdout"]

    def diff(self) -> str:
        return self._git("diff")["stdout"]

    def branch(self) -> str:
        return self._git("branch")["stdout"]

    def checkout(self, branch: str) -> str:
        return self._git("checkout", branch)["stdout"]

    def clone(self, url: str, dest: str = None) -> str:
        args = ["clone", url]
        if dest:
            args.append(dest)
        return self._git(*args)["stdout"]
