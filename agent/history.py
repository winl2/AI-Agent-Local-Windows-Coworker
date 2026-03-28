"""
agent/history.py — In-session conversation history.

Stores (role, content) pairs for the current session.
Used to show the user their conversation log and optionally
to give the model multi-turn context.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class HistoryEntry:
    """A single turn in the conversation."""
    role:      str   # "user" or "assistant"
    content:   str
    timestamp: str   = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


class History:
    """
    Lightweight in-memory conversation history for one agent session.

    Parameters
    ----------
    max_entries : Maximum number of entries to keep (oldest are dropped first).
    """

    def __init__(self, max_entries: int = 100):
        self._entries: list[HistoryEntry] = []
        self.max_entries = max_entries

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def add(self, role: str, content: str) -> None:
        """Add a new entry.  Trims oldest entries if max_entries is exceeded."""
        entry = HistoryEntry(role=role, content=content)
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries:]
        logger.debug("history.add: role=%s  len=%d", role, len(content))

    def clear(self) -> None:
        """Erase all entries."""
        self._entries.clear()
        logger.debug("history cleared")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_all(self) -> list[HistoryEntry]:
        """Return all entries in chronological order (copy)."""
        return list(self._entries)

    def last_n(self, n: int = 10) -> list[HistoryEntry]:
        """Return the most recent n entries."""
        return self._entries[-n:] if n > 0 else []

    def __len__(self) -> int:
        return len(self._entries)

    def is_empty(self) -> bool:
        return len(self._entries) == 0

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def format_for_display(self) -> str:
        """
        Return a human-readable string of the session history.
        Example output:
            [10:32:01] you      : list files in D:\\AI-Agent
            [10:32:02] agent    : ...
        """
        if not self._entries:
            return "  (no history yet)"

        lines = []
        for e in self._entries:
            label = "you  " if e.role == "user" else "agent"
            # Truncate very long content for display
            snippet = e.content if len(e.content) <= 120 else e.content[:117] + "..."
            lines.append(f"  [{e.timestamp}] {label} : {snippet}")
        return "\n".join(lines)

    def format_as_context(self, max_turns: int = 4) -> str:
        """
        Format the last max_turns pairs as a context string that can be
        prepended to a new prompt so the model has conversation memory.

        Example:
            User: what is Python?
            Assistant: Python is a programming language...
            User: give me an example
        """
        recent = self.last_n(max_turns * 2)
        if not recent:
            return ""
        parts = []
        for e in recent:
            label = "User" if e.role == "user" else "Assistant"
            parts.append(f"{label}: {e.content}")
        return "\n".join(parts)
