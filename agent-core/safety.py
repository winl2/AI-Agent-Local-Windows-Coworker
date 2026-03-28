"""
safety.py — Confirmation gates for destructive or risky actions.
"""

DESTRUCTIVE_KEYWORDS = {"delete", "remove", "overwrite", "move", "install", "admin", "format"}

RISKY_ACTIONS = {
    "delete_file": "Delete a file",
    "overwrite_file": "Overwrite an existing file",
    "move_file": "Move/rename a file",
    "run_shell": "Execute a shell command",
    "install_package": "Install a software package",
    "run_admin": "Run an admin/system command",
}


def requires_confirmation(action: str) -> bool:
    """Return True if the action needs user approval."""
    return action in RISKY_ACTIONS or any(kw in action.lower() for kw in DESTRUCTIVE_KEYWORDS)


def confirm(action: str, detail: str = "") -> bool:
    """
    Prompt the user for confirmation.
    Returns True if approved, False otherwise.
    """
    label = RISKY_ACTIONS.get(action, action)
    print(f"\n[SAFETY] Action requires confirmation: {label}")
    if detail:
        print(f"         Detail: {detail}")
    response = input("         Approve? [y/N]: ").strip().lower()
    return response == "y"


def safe_execute(action: str, detail: str, fn, *args, **kwargs):
    """
    Execute fn(*args, **kwargs) only after safety confirmation when needed.
    Returns (success: bool, result).
    """
    if requires_confirmation(action):
        if not confirm(action, detail):
            print("[SAFETY] Action cancelled by user.")
            return False, None
    result = fn(*args, **kwargs)
    return True, result
