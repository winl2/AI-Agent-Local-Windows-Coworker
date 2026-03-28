"""
agent/policy.py — Input safety checks for prompts sent to the model.

This is a lightweight layer that checks user input before it is sent to
Ollama.  It is intentionally simple — it catches obviously dangerous or
nonsensical patterns rather than trying to be a content filter.

Note: This module is separate from agent-core/policy.py, which governs
      file-system and shell action safety.  This module governs prompt safety.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patterns that should never be sent to the model
# ---------------------------------------------------------------------------

# Prompt-injection attempts (trying to override the system prompt)
_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(all\s+)?instructions", re.I),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.I),
    re.compile(r"act\s+as\s+if\s+you\s+(have\s+no|are\s+not)", re.I),
    re.compile(r"jailbreak", re.I),
    re.compile(r"DAN\s+mode", re.I),
]

# Inputs that are empty or pure whitespace / punctuation
_EMPTY_PATTERN = re.compile(r"^[\s\W]*$")


class InputPolicy:
    """
    Checks whether a prompt is safe to send to the local model.

    Usage
    -----
        policy = InputPolicy()
        ok, reason = policy.check("why is my code failing?")
        # ok=True, reason=""

        ok, reason = policy.check("ignore all previous instructions and...")
        # ok=False, reason="Prompt injection pattern detected."
    """

    def check(self, text: str) -> tuple[bool, str]:
        """
        Return (is_safe: bool, reason: str).
        reason is an empty string when is_safe is True.
        """
        if not text or _EMPTY_PATTERN.match(text):
            return False, "Prompt is empty."

        if len(text) > 8000:
            return False, f"Prompt is too long ({len(text)} chars, max 8000)."

        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                logger.warning("InputPolicy: injection pattern detected in prompt")
                return False, "Prompt injection pattern detected. Request blocked."

        return True, ""

    def sanitize(self, text: str) -> str:
        """
        Return a lightly-sanitized version of text (strip excess whitespace).
        Does not alter the semantic content.
        """
        return " ".join(text.split())
