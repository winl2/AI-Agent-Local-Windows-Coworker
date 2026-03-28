"""
policy.py — Policy engine: classifies action risk and enforces automation gates.

Risk Levels:
  AUTO    — Safe, low-risk. Executes without confirmation.
  CONFIRM — Medium/high-risk. Requires user approval.
  BLOCK   — Dangerous. Denied by default, cannot be overridden.

Agent Execution Modes (set at runtime):
  PLAN    — Show plan only, no execution.
  DRY_RUN — Simulate actions, print what would happen, no real execution.
  AUTO    — AUTO-risk actions run silently; CONFIRM-risk actions prompt; BLOCK denied.
  CONFIRM — All actions prompt for approval; BLOCK actions denied.
"""

from __future__ import annotations
from enum import Enum
import os


# ---------------------------------------------------------------------------
# Risk levels
# ---------------------------------------------------------------------------

class RiskLevel(Enum):
    AUTO    = "AUTO"
    CONFIRM = "CONFIRM"
    BLOCK   = "BLOCK"


# ---------------------------------------------------------------------------
# Approved zones — safe workspace paths where creates/reads are unrestricted
# ---------------------------------------------------------------------------

APPROVED_ZONES: list[str] = [
    r"D:\AI-Agent",
    r"C:\Users\teert\Downloads",
    r"C:\Users\teert\Documents",
]

# ---------------------------------------------------------------------------
# Blocked zones — system-critical paths, always BLOCK regardless of action
# ---------------------------------------------------------------------------

BLOCKED_ZONES: list[str] = [
    r"C:\Windows",
    r"C:\Program Files",
    r"C:\Program Files (x86)",
    r"C:\ProgramData",
    r"C:\System Volume Information",
    r"C:\Recovery",
    r"C:\Boot",
    r"C:\$Recycle.Bin",
]

# ---------------------------------------------------------------------------
# Patterns in shell commands that indicate registry / system-destructive intent
# ---------------------------------------------------------------------------

_BLOCKED_COMMAND_PATTERNS: list[str] = [
    "hkey_",
    "hklm",
    "hkcu",
    "reg add",
    "reg delete",
    "regedit",
    "reg query",
    "format ",
    "del /f /s /q c:\\",
    "rmdir /s /q c:\\",
    "rd /s /q c:\\",
    "bcdedit",
    "diskpart",
    "cipher /w",
]

# ---------------------------------------------------------------------------
# Base action risk table
# ---------------------------------------------------------------------------

ACTION_RISK_TABLE: dict[str, RiskLevel] = {
    # --- AUTO: safe, non-destructive, read-only or workspace-scoped ---
    "read_file":          RiskLevel.AUTO,
    "list_dir":           RiskLevel.AUTO,
    "search_files":       RiskLevel.AUTO,
    "scan_folder":        RiskLevel.AUTO,
    "summarize":          RiskLevel.AUTO,
    "git_status":         RiskLevel.AUTO,
    "open_url":           RiskLevel.AUTO,
    "open_folder":        RiskLevel.AUTO,
    "open_app_direct":    RiskLevel.CONFIRM,

    # --- CONFIRM: potentially destructive or side-effecting ---
    "create_file":        RiskLevel.CONFIRM,   # downgraded to AUTO if path in approved zone
    "overwrite_file":     RiskLevel.CONFIRM,
    "delete_file":        RiskLevel.CONFIRM,
    "move_file":          RiskLevel.CONFIRM,
    "run_shell":          RiskLevel.CONFIRM,   # downgraded to AUTO for known-safe commands
    "install_package":    RiskLevel.CONFIRM,
    "git_commit":         RiskLevel.CONFIRM,
    "send_email":         RiskLevel.CONFIRM,
    "submit_form":        RiskLevel.CONFIRM,
    "upload_document":    RiskLevel.CONFIRM,
    "browser_action":     RiskLevel.CONFIRM,   # extension point — default CONFIRM
    "app_action":         RiskLevel.CONFIRM,   # extension point — default CONFIRM

    # --- BLOCK: always denied ---
    "run_admin":          RiskLevel.BLOCK,
    "modify_system":      RiskLevel.BLOCK,
    "registry_change":    RiskLevel.BLOCK,
    "format_drive":       RiskLevel.BLOCK,
    "silent_delete":      RiskLevel.BLOCK,
}

# Shell command prefixes known to be safe (read-only / informational)
_SAFE_SHELL_PREFIXES: list[str] = [
    "dir", "ls", "echo", "type", "cat", "pwd", "cd",
    "python --version", "python -m pip list", "pip list", "pip show",
    "git status", "git log", "git diff", "git branch",
    "where", "whoami", "hostname",
    "ipconfig /all", "ipconfig",
    "ping", "curl --head", "curl -I",
    "python -c \"import",
]


# ---------------------------------------------------------------------------
# Path / command helpers
# ---------------------------------------------------------------------------

def _normalize(path: str) -> str:
    return os.path.normpath(path).lower()


def _in_zone(path: str, zones: list[str]) -> bool:
    p = _normalize(path)
    return any(p.startswith(_normalize(z)) for z in zones)


def _is_blocked_command(cmd: str) -> bool:
    c = cmd.strip().lower()
    return any(pat in c for pat in _BLOCKED_COMMAND_PATTERNS)


def _is_safe_command(cmd: str) -> bool:
    c = cmd.strip().lower()
    return any(c == prefix.lower() or c.startswith(prefix.lower() + " ")
               for prefix in _SAFE_SHELL_PREFIXES)


# ---------------------------------------------------------------------------
# Risk classifier
# ---------------------------------------------------------------------------

def classify(action: str, params: dict) -> RiskLevel:
    """
    Return the RiskLevel for an (action, params) pair.
    Context-aware rules are applied on top of the base ACTION_RISK_TABLE.
    """

    # 1. Any path touching a blocked zone → BLOCK immediately
    for key in ("path", "src", "dst", "cwd"):
        val = params.get(key)
        if val and _in_zone(str(val), BLOCKED_ZONES):
            return RiskLevel.BLOCK

    # 2. Shell command with blocked patterns → BLOCK
    cmd = params.get("command", "")
    if cmd and _is_blocked_command(str(cmd)):
        return RiskLevel.BLOCK

    # 3. Base risk
    base = ACTION_RISK_TABLE.get(action, RiskLevel.CONFIRM)

    # 4. Context-aware downgrades / upgrades

    # create_file in an approved zone → safe to auto-execute
    if action == "create_file":
        path = params.get("path", "")
        if path and _in_zone(str(path), APPROVED_ZONES):
            return RiskLevel.AUTO

    # run_shell with a known-safe command → auto-execute
    if action == "run_shell" and cmd:
        if _is_safe_command(str(cmd)):
            return RiskLevel.AUTO

    # move_file: if destination leaves approved zones → escalate
    if action == "move_file":
        dst = params.get("dst", "")
        if dst and not _in_zone(str(dst), APPROVED_ZONES):
            return RiskLevel.CONFIRM  # already CONFIRM by default, but be explicit

    return base


# ---------------------------------------------------------------------------
# Policy engine
# ---------------------------------------------------------------------------

class PolicyEngine:
    """
    Decides whether to allow, prompt, or block an action given the current
    agent execution mode.  Every decision is logged.
    """

    def __init__(self, logger=None):
        self.logger = logger

    def _log(self, event: str, detail: dict) -> None:
        if self.logger:
            self.logger.log(event, detail)

    def decide(
        self,
        action: str,
        params: dict,
        agent_mode: str,  # "AUTO" | "CONFIRM" | "PLAN" | "DRY_RUN"
    ) -> tuple[bool, str]:
        """
        Return (allowed: bool, reason: str).

        PLAN / DRY_RUN  → always allowed (no real side-effects happen).
        AUTO mode       → AUTO-risk auto-allowed; CONFIRM-risk prompts; BLOCK denied.
        CONFIRM mode    → prompt for everything; BLOCK denied.
        """
        risk = classify(action, params)

        base_detail = {
            "action": action,
            "params": params,
            "risk": risk.value,
            "agent_mode": agent_mode,
        }

        # --- PLAN / DRY_RUN: pass-through (planner handles display, no real work) ---
        if agent_mode in ("PLAN", "DRY_RUN"):
            self._log("policy_passthrough", {**base_detail, "decision": "passthrough"})
            return True, f"[{agent_mode}] passthrough"

        # --- BLOCK: unconditional deny ---
        if risk == RiskLevel.BLOCK:
            reason = (
                f"BLOCKED — '{action}' is classified as dangerous and denied by policy."
            )
            self._log("policy_block", {**base_detail, "decision": "blocked"})
            print(f"\n[POLICY] {reason}")
            return False, reason

        # --- AUTO mode ---
        if agent_mode == "AUTO":
            if risk == RiskLevel.AUTO:
                reason = f"AUTO — '{action}' is low-risk, executing automatically."
                self._log("policy_auto_allow", {**base_detail, "decision": "auto_allowed"})
                return True, reason
            # CONFIRM-risk in AUTO mode → ask user
            return self._prompt(action, params, risk, base_detail)

        # --- CONFIRM mode: always ask (even for AUTO-risk actions) ---
        if agent_mode == "CONFIRM":
            return self._prompt(action, params, risk, base_detail)

        # Fallback — unknown mode → deny safely
        reason = f"Unknown agent_mode '{agent_mode}' — denying by default."
        self._log("policy_unknown_mode", {**base_detail, "decision": "denied"})
        return False, reason

    def _prompt(
        self,
        action: str,
        params: dict,
        risk: RiskLevel,
        log_detail: dict,
    ) -> tuple[bool, str]:
        print(f"\n[POLICY] Approval required:")
        print(f"  Action  : {action}")
        print(f"  Risk    : {risk.value}")
        for k, v in params.items():
            print(f"  {k:<8}: {v}")
        try:
            response = input("  Approve? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            response = "n"

        allowed = response == "y"
        decision = "user_approved" if allowed else "user_denied"
        self._log(f"policy_{decision}", {**log_detail, "decision": decision})

        if not allowed:
            print("[POLICY] Action denied.")
        return allowed, decision
