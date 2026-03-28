"""
command_handler.py — Routes classified intents to executor methods.

Flow:
  raw user input
      → OllamaClient.classify_intent()   (or rule-based fallback)
      → CommandSchema
      → CommandHandler.handle()
      → executor.<method>()              (policy-gated)
      → formatted output string

Adding a new intent:
  1. Add the intent name to local_model.VALID_INTENTS
  2. Add a handler method _handle_<intent>() to CommandHandler
  3. Register it in the _DISPATCH table in __init__
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Structured command schema
# ---------------------------------------------------------------------------

@dataclass
class CommandSchema:
    intent:        str
    target_path:   str | None = None
    action:        str | None = None
    content:       str | None = None
    risk_level:    str        = "AUTO"
    clarification: str | None = None
    raw:           str        = ""
    source:        str        = "unknown"   # "ollama" | "fallback_*"

    @classmethod
    def from_dict(cls, d: dict, raw: str = "") -> "CommandSchema":
        return cls(
            intent        = d.get("intent", "unknown"),
            target_path   = d.get("target_path") or None,
            action        = d.get("action") or None,
            content       = d.get("content") or None,
            risk_level    = d.get("risk_level", "AUTO"),
            clarification = d.get("clarification") or None,
            raw           = raw,
            source        = d.get("_source", "unknown"),
        )


# ---------------------------------------------------------------------------
# Command handler
# ---------------------------------------------------------------------------

class CommandHandler:
    """
    Converts a CommandSchema into executor calls.
    All execution is still gated by the PolicyEngine inside Executor._guarded().
    """

    def __init__(self, logger=None):
        self.logger = logger
        self._dispatch = {
            "list_files":   self._handle_list_files,
            "read_file":    self._handle_read_file,
            "search_files": self._handle_search_files,
            "create_file":  self._handle_create_file,
            "run_shell":    self._handle_run_shell,
            "open_app":     self._handle_open_app,
            "open_url":     self._handle_open_url,
            "open_folder":  self._handle_open_folder,
            "git_status":   self._handle_git_status,
            "clarify":      self._handle_clarify,
            "unknown":      self._handle_unknown,
        }

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def handle(self, raw_input: str, executor, brain) -> str:
        """
        Classify raw_input, route to the correct executor method, return output.

        Parameters
        ----------
        raw_input : str
            Raw text from the user.
        executor : Executor
            Executor instance (policy-gated).
        brain : OllamaClient
            For intent classification and free-form responses.
        """
        self._log("user_input", raw_input)

        schema_dict = brain.classify_intent(raw_input)
        schema      = CommandSchema.from_dict(schema_dict, raw=raw_input)

        self._log("intent_parsed", {
            "intent":      schema.intent,
            "target_path": schema.target_path,
            "action":      schema.action,
            "risk_level":  schema.risk_level,
            "source":      schema.source,
        })

        print(f"  [Brain/{schema.source}] Intent: {schema.intent}"
              + (f"  →  {schema.target_path or schema.action or ''}" if (schema.target_path or schema.action) else ""))

        handler = self._dispatch.get(schema.intent, self._handle_unknown)
        result  = handler(schema, executor, brain)

        self._log("action_result", {"intent": schema.intent, "result": str(result)[:300]})
        return result or ""

    # ------------------------------------------------------------------
    # Intent handlers
    # ------------------------------------------------------------------

    def _handle_list_files(self, schema: CommandSchema, executor, brain) -> str:
        path = schema.target_path or "."
        path = os.path.expandvars(path)

        if not os.path.exists(path):
            return f"[list_files] Path not found: {path}"

        entries = executor.list_dir(path)
        if entries is None:
            return f"[list_files] Could not list: {path} (policy denied or error)"

        lines = [f"  Contents of: {path}", f"  {'─' * 40}"]
        for entry in sorted(entries):
            full = os.path.join(path, entry)
            tag  = "[DIR] " if os.path.isdir(full) else "      "
            lines.append(f"  {tag}{entry}")
        lines.append(f"\n  {len(entries)} item(s) found.")
        return "\n".join(lines)

    def _handle_read_file(self, schema: CommandSchema, executor, brain) -> str:
        path = schema.target_path
        if not path:
            return "[read_file] No file path provided. Example: read file D:\\AI-Agent\\main.py"
        path = os.path.expandvars(path)

        content = executor.read_file(path)
        if content is None:
            return f"[read_file] Could not read: {path} (policy denied or file not found)"

        lines = content.splitlines()
        # Truncate very long files for display
        if len(lines) > 100:
            display = "\n".join(lines[:100])
            return f"[read_file] {path}  ({len(lines)} lines, showing first 100)\n\n{display}\n\n... (truncated)"
        return f"[read_file] {path}\n\n{content}"

    def _handle_search_files(self, schema: CommandSchema, executor, brain) -> str:
        root    = schema.target_path or "D:\\AI-Agent"
        pattern = schema.content or schema.action or "*"
        root    = os.path.expandvars(root)

        matches = executor.search_files(root, pattern)
        if matches is None:
            return f"[search_files] Policy denied search in: {root}"
        if not matches:
            return f"[search_files] No files matching '{pattern}' in {root}"

        lines = [f"  Search: '{pattern}'  in  {root}", f"  {'─' * 40}"]
        for m in matches[:50]:
            lines.append(f"  {m}")
        if len(matches) > 50:
            lines.append(f"  ... and {len(matches) - 50} more")
        lines.append(f"\n  {len(matches)} match(es) found.")
        return "\n".join(lines)

    def _handle_create_file(self, schema: CommandSchema, executor, brain) -> str:
        path = schema.target_path
        if not path:
            return "[create_file] No path provided. Example: create file D:\\AI-Agent\\notes.txt"
        path    = os.path.expandvars(path)
        content = schema.content or ""

        # If no content given, prompt inline
        if not content:
            print(f"  [create_file] Enter content for {path}  (blank line to finish):")
            lines = []
            while True:
                try:
                    line = input("  > ")
                    if line == "" and lines:
                        break
                    lines.append(line)
                except (EOFError, KeyboardInterrupt):
                    break
            content = "\n".join(lines)

        ok = executor.create_file(path, content)
        if ok is False:
            return f"[create_file] Policy denied: {path}"
        return f"[create_file] Created: {path}  ({len(content)} bytes)"

    def _handle_run_shell(self, schema: CommandSchema, executor, brain) -> str:
        cmd = schema.action or schema.content
        if not cmd:
            return "[run_shell] No command provided. Example: run shell: dir D:\\AI-Agent"

        result = executor.run_shell(cmd)
        if result is None:
            return "[run_shell] Command blocked or failed."
        out = result.get("stdout", "").strip()
        err = result.get("stderr", "").strip()
        rc  = result.get("returncode", -1)
        parts = [f"[run_shell] $ {cmd}  (rc={rc})"]
        if out:
            parts.append(out)
        if err:
            parts.append(f"[stderr] {err}")
        return "\n".join(parts)

    def _handle_open_app(self, schema: CommandSchema, executor, brain) -> str:
        app = schema.action or schema.target_path
        if not app:
            return "[open_app] No app name provided. Example: open notepad"

        ok = executor.open_app_direct(app)
        if ok is False:
            return f"[open_app] Policy denied or failed: {app}"
        return f"[open_app] Launched: {app}"

    def _handle_open_url(self, schema: CommandSchema, executor, brain) -> str:
        url = schema.target_path or schema.action
        if not url:
            return "[open_url] No URL provided. Example: open https://example.com"
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        ok = executor.open_url(url)
        if ok is False:
            return f"[open_url] Policy denied or failed: {url}"
        return f"[open_url] Opened in browser: {url}"

    def _handle_open_folder(self, schema: CommandSchema, executor, brain) -> str:
        path = schema.target_path or "D:\\AI-Agent"
        path = os.path.expandvars(path)

        ok = executor.open_folder(path)
        if ok is False:
            return f"[open_folder] Policy denied: {path}"
        return f"[open_folder] Opened in Explorer: {path}"

    def _handle_git_status(self, schema: CommandSchema, executor, brain) -> str:
        out = executor.git_status()
        if out is None:
            return "[git_status] Failed or policy denied."
        return f"[git_status]\n{out}" if out else "[git_status] Clean working tree."

    def _handle_clarify(self, schema: CommandSchema, executor, brain) -> str:
        q = schema.clarification or "Could you be more specific? What would you like me to do?"
        return f"[Agent] {q}"

    def _handle_unknown(self, schema: CommandSchema, executor, brain) -> str:
        # Try the local model for a free-form answer
        if brain.is_available():
            response = brain.generate_response(schema.raw)
            return f"[Brain] {response}"
        return (
            "[Agent] I'm not sure how to handle that.\n"
            "  Try: 'list files in D:\\AI-Agent',  'read file <path>',  'open notepad',  etc.\n"
            "  Type 'help' for all commands."
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, event: str, detail) -> None:
        if self.logger:
            self.logger.log(event, detail)
