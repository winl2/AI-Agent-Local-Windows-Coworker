"""
tools/system_tool.py — Application and process management.

Functions
---------
  open_app(name)                Launch a desktop application by name
  list_running_apps()           List running user-space processes
  kill_app(name, confirm)       Terminate a process by name, with safety checks

Requires psutil for list_running_apps() and kill_app().
Install with:  pip install psutil

open_app() works without psutil (uses subprocess / os.startfile).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional psutil import
# ---------------------------------------------------------------------------

try:
    import psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False
    logger.warning(
        "psutil not installed — list_running_apps() and kill_app() unavailable. "
        "Install with: pip install psutil"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Processes that must never be killed — they are critical Windows system services.
# Killing any of these can cause a system crash or data loss.
BLOCKED_PROCESSES: set[str] = {
    "system", "system idle process",
    "smss.exe",      # Session Manager
    "csrss.exe",     # Client/Server Runtime
    "wininit.exe",   # Windows Init
    "winlogon.exe",  # Logon screen
    "services.exe",  # Service Control Manager
    "lsass.exe",     # Local Security Authority
    "lsm.exe",       # Local Session Manager
    "svchost.exe",   # Service Host (generic)
    "dwm.exe",       # Desktop Window Manager
    "explorer.exe",  # Windows shell — killing this crashes the desktop
    "taskmgr.exe",   # Task Manager
    "python.exe",    # Protect the agent's own interpreter
    "pythonw.exe",
}

# Common application name → Windows executable mapping
APP_MAP: dict[str, str] = {
    "chrome":        "chrome.exe",
    "google chrome": "chrome.exe",
    "firefox":       "firefox.exe",
    "mozilla":       "firefox.exe",
    "edge":          "msedge.exe",
    "microsoft edge":"msedge.exe",
    "notepad":       "notepad.exe",
    "notepad++":     "notepad++.exe",
    "calculator":    "calc.exe",
    "calc":          "calc.exe",
    "paint":         "mspaint.exe",
    "mspaint":       "mspaint.exe",
    "word":          "winword.exe",
    "excel":         "excel.exe",
    "powerpoint":    "powerpnt.exe",
    "outlook":       "outlook.exe",
    "vscode":        "code.exe",
    "code":          "code.exe",
    "visual studio code": "code.exe",
    "explorer":      "explorer.exe",
    "file explorer": "explorer.exe",
    "cmd":           "cmd.exe",
    "command prompt":"cmd.exe",
    "powershell":    "powershell.exe",
    "terminal":      "wt.exe",
    "windows terminal": "wt.exe",
    "vlc":           "vlc.exe",
    "spotify":       "spotify.exe",
    "discord":       "discord.exe",
    "slack":         "slack.exe",
    "teams":         "teams.exe",
    "zoom":          "zoom.exe",
    "obs":           "obs64.exe",
    "steam":         "steam.exe",
}

# Maximum user processes to show in list_running_apps()
MAX_APPS_DISPLAY: int = 30


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AppInfo:
    """Information about a running process."""
    name:      str
    pid:       int
    memory_mb: float
    status:    str

    def __str__(self) -> str:
        return f"{self.pid:<8} {self.memory_mb:>8.1f} MB   {self.name}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_app_name(name: str) -> str:
    """
    Translate a friendly name (e.g. 'chrome') to an executable name.
    Falls back to the raw name + '.exe' if not in APP_MAP.
    """
    key = name.strip().lower()
    if key in APP_MAP:
        return APP_MAP[key]
    # If the user already provided an .exe name, use it directly
    if key.endswith(".exe"):
        return key
    return key + ".exe"


def _is_blocked_process(name: str) -> bool:
    """Return True if the process name is in the protected list."""
    return name.strip().lower() in BLOCKED_PROCESSES


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def open_app(name: str) -> tuple[bool, str]:
    """
    Launch a desktop application by name.

    Parameters
    ----------
    name : Friendly name (e.g. 'chrome', 'notepad') or full .exe name.

    Returns
    -------
    (success: bool, message: str)
    """
    if not name or not name.strip():
        return False, "No application name provided."

    exe = _resolve_app_name(name)
    logger.info("open_app: '%s' → '%s'", name, exe)

    # Windows: try os.startfile first (opens with default handler),
    # then fall back to subprocess for .exe files.
    try:
        if sys.platform == "win32":
            os.startfile(exe)
        else:
            subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, f"Launched: {exe}"
    except FileNotFoundError:
        # startfile can't find it — try subprocess with shell=True as fallback
        try:
            subprocess.Popen(exe, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, f"Launched: {exe}"
        except Exception as e:
            logger.warning("open_app fallback failed: %s", e)
            return False, f"Could not launch '{exe}': application not found."
    except OSError as e:
        logger.warning("open_app OSError: %s", e)
        return False, f"Could not launch '{exe}': {e}"


def list_running_apps() -> list[AppInfo] | str:
    """
    Return a list of running user-space processes sorted by memory usage.

    Requires psutil.  Returns an error string if psutil is not installed.
    System/kernel processes are filtered out.
    """
    if not _PSUTIL:
        return (
            "psutil is not installed.\n"
            "Install it with:  pip install psutil\n"
            "Then restart the agent."
        )

    results: list[AppInfo] = []

    for proc in psutil.process_iter(["pid", "name", "memory_info", "status", "username"]):
        try:
            info  = proc.info
            pname = (info.get("name") or "").lower()

            # Skip obvious system/kernel processes
            if not pname or pname in ("system", "system idle process", "registry"):
                continue
            # Skip processes with no memory (kernel threads)
            mem = info.get("memory_info")
            if mem is None:
                continue

            results.append(AppInfo(
                name      = info["name"] or pname,
                pid       = info["pid"],
                memory_mb = mem.rss / (1024 * 1024),
                status    = info.get("status", "?"),
            ))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    # Sort by memory descending, then limit
    results.sort(key=lambda a: a.memory_mb, reverse=True)
    return results[:MAX_APPS_DISPLAY]


def kill_app(
    name: str,
    confirm: bool = True,
) -> tuple[int, list[str]]:
    """
    Terminate all processes matching name.

    Parameters
    ----------
    name    : Process name or friendly app name (e.g. 'chrome', 'notepad').
    confirm : If True, show matching processes and ask before killing.

    Returns
    -------
    (killed_count: int, errors: list[str])
    """
    if not _PSUTIL:
        return 0, [
            "psutil is not installed — cannot kill processes.\n"
            "Install with:  pip install psutil"
        ]

    if not name or not name.strip():
        return 0, ["No process name provided."]

    exe = _resolve_app_name(name)

    # Safety check: never kill protected processes
    if _is_blocked_process(exe) or _is_blocked_process(name.strip()):
        msg = (
            f"Blocked: '{exe}' is a protected system process and cannot be killed.\n"
            "  Killing system processes can crash Windows."
        )
        logger.warning("kill_app blocked: %s", exe)
        return 0, [msg]

    # Find matching processes
    targets: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if pname == exe.lower() or pname == name.strip().lower():
                targets.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not targets:
        return 0, [f"No running process found matching '{name}' (looked for '{exe}')."]

    # Confirmation
    if confirm:
        print(f"\n  Found {len(targets)} process(es) matching '{name}':")
        for proc in targets:
            try:
                mem = proc.memory_info().rss / (1024 * 1024)
                print(f"    PID {proc.pid:<8}  {mem:>7.1f} MB   {proc.name()}")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                print(f"    PID {proc.pid:<8}  (info unavailable)")

        try:
            answer = input("\n  Kill these processes? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"

        if answer != "y":
            print("  Cancelled.")
            return 0, []

    # Terminate
    killed = 0
    errors: list[str] = []

    for proc in targets:
        try:
            proc.terminate()
            proc.wait(timeout=3)
            killed += 1
            logger.info("killed process: %s (PID %d)", proc.name(), proc.pid)
        except psutil.TimeoutExpired:
            # Graceful terminate timed out — force kill
            try:
                proc.kill()
                killed += 1
                logger.info("force-killed: %s (PID %d)", proc.name(), proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                errors.append(f"PID {proc.pid}: {e}")
        except psutil.NoSuchProcess:
            killed += 1   # Already gone — counts as success
        except psutil.AccessDenied as e:
            errors.append(f"PID {proc.pid}: Access denied — {e}")
            logger.warning("kill_app access denied: PID %d", proc.pid)

    return killed, errors
