"""
config/__init__.py — Load and save agent settings from config/settings.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Project root is one level above this file (D:/AI-Agent)
_ROOT = Path(__file__).parent.parent
_DEFAULT_PATH = _ROOT / "config" / "settings.json"

# Defaults used when settings.json is missing or a key is absent
_DEFAULTS: dict = {
    "active_model": None,
    "ollama_host":  "http://localhost:11434",
    "ollama_timeout": 30,
    "agent_mode":   "auto",
    "log_level":    "INFO",
    "system_prompt": (
        "You are a helpful local AI assistant running on a Windows machine. "
        "Be concise, clear, and accurate."
    ),
}


def load_settings(path: str | Path | None = None) -> dict:
    """
    Load settings from a JSON file.  Missing keys fall back to _DEFAULTS.
    Safe to call even if the file does not exist yet.
    """
    p = Path(path) if path else _DEFAULT_PATH

    if not p.exists():
        return dict(_DEFAULTS)

    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # Apply defaults for any missing keys
        return {**_DEFAULTS, **{k: v for k, v in data.items() if not k.startswith("_")}}
    except (json.JSONDecodeError, OSError) as e:
        print(f"[config] Warning: could not read {p}: {e}  (using defaults)")
        return dict(_DEFAULTS)


def save_settings(settings: dict, path: str | Path | None = None) -> bool:
    """Persist settings back to the JSON file.  Returns True on success."""
    p = Path(path) if path else _DEFAULT_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
        return True
    except OSError as e:
        print(f"[config] Warning: could not save settings: {e}")
        return False
