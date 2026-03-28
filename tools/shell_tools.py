"""
shell_tools.py — Terminal and PowerShell command execution.
"""

import subprocess
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent-core"))
from safety import safe_execute


class ShellTools:
    def run(self, command: str, cwd: str = None, shell: bool = True) -> dict:
        """
        Run a shell command. Requires user confirmation (safety gate).
        Returns {"returncode": int, "stdout": str, "stderr": str}
        """
        ok, result = safe_execute(
            "run_shell", command,
            self._execute, command, cwd, shell
        )
        if not ok:
            return {"returncode": -1, "stdout": "", "stderr": "Cancelled by user."}
        return result

    def _execute(self, command: str, cwd: str, shell: bool) -> dict:
        proc = subprocess.run(
            command,
            shell=shell,
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        print(f"[ShellTools] $ {command}")
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(f"[stderr] {proc.stderr}")
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    def run_powershell(self, command: str, cwd: str = None) -> dict:
        """Run a PowerShell command."""
        ps_cmd = f'powershell -NoProfile -Command "{command}"'
        return self.run(ps_cmd, cwd=cwd)
