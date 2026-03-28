"""
agent/controller.py — Main agent REPL and command router.

Commands
--------
  help              Show this help
  status            Show mode, active model, Ollama reachability
  brain status      Full Ollama info (models, GPU note, host)
  brain test        Send a test ping to the active model
  ask <prompt>      Send a prompt to the model and print the response
  history           Show conversation history for this session
  history clear     Clear conversation history
  exit / quit       Exit the agent

GPU note
--------
Ollama automatically uses your NVIDIA or AMD GPU if available.
No Python-side configuration is required.  Run `ollama ps` while a prompt
is being processed to see GPU layer utilisation.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# Allow running this file standalone (finds sibling packages)
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brain.ollama_client import OllamaClient
from agent.history import History
from agent.policy import InputPolicy
from config import load_settings
from tools.file_tool import scan_directory, find_large_files, find_temp_files, delete_files
from tools.system_tool import open_app, list_running_apps, kill_app
from tools.browser_tools import BrowserTools

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Text constants
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════════╗
║   Local AI Agent  v1.1  —  Ollama backend (local only)  ║
║   Type  help  to see available commands.                 ║
╚══════════════════════════════════════════════════════════╝"""

HELP_TEXT = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 AI
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ask <question>        Send a question to the AI model
  history               Show conversation history
  history clear         Clear conversation history

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 FILE TOOLS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  scan <path>           Scan a directory (counts, sizes, top files)
  large <path>          Find files larger than 50 MB
  temp <path>           Find temporary / junk files
  delete <path> ...     Delete files after confirmation

  Shortcuts:  scan downloads  |  scan documents  |  scan desktop

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SYSTEM TOOLS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  open <app>            Launch an application  (e.g. open chrome)
  apps                  List running applications
  kill <app>            Terminate an application after confirmation
  close <app>           Same as kill

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 BROWSER TOOLS  (requires: pip install playwright && playwright install chromium)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  browser open <url>              Open a page in a visible browser window
  browser get <url>               Extract visible text from a page
  browser screenshot <url>        Screenshot a page → saved to logs/screenshots/
  browser click <selector>        Click a CSS selector        [asks confirmation]
  browser type <selector> <text>  Type text into a field      [asks confirmation]
  browser close                   Close the browser window

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 AGENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  status                Show mode, model, Ollama status
  brain status          Detailed Ollama info and GPU note
  brain test            Ping the active model
  help                  Show this help
  exit / quit           Exit

Natural language also works:
  "open chrome"  |  "scan downloads"  |  "show running apps"  |  "kill notepad"
  "go to https://example.com"  |  "screenshot https://example.com"
"""

# Common folder name → Path shortcuts (resolved at runtime)
_FOLDER_SHORTCUTS: dict[str, str] = {
    "downloads":  str(Path.home() / "Downloads"),
    "documents":  str(Path.home() / "Documents"),
    "desktop":    str(Path.home() / "Desktop"),
    "home":       str(Path.home()),
    "workspace":  str(_ROOT),
    "agent":      str(_ROOT),
    "temp":       str(Path(os.environ.get("TEMP", Path.home() / "AppData/Local/Temp"))),
    "tmp":        str(Path(os.environ.get("TEMP", Path.home() / "AppData/Local/Temp"))),
}

_GPU_NOTE = """
  GPU usage: Ollama handles GPU acceleration automatically.
  If an NVIDIA GPU (CUDA) or AMD GPU (ROCm) is present and Ollama
  was installed with GPU support, inference will use GPU layers.
  To verify: run  ollama ps  in a terminal while a prompt is running."""


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(level_name: str = "INFO") -> None:
    """Configure console + file logging."""
    level = getattr(logging, level_name.upper(), logging.INFO)

    log_dir = _ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — debug level always
    fh = logging.FileHandler(log_dir / "agent.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — configurable level
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)   # only warnings+ on console (keeps REPL clean)
    ch.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if not root.handlers:
        root.addHandler(fh)
        root.addHandler(ch)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class AgentController:
    """
    Manages the REPL loop and routes commands to the appropriate handler.

    Parameters
    ----------
    settings_path : Path to config/settings.json (uses default if None).
    """

    def __init__(self, settings_path: str | Path | None = None):
        self.settings = load_settings(settings_path)
        _setup_logging(self.settings.get("log_level", "INFO"))

        self.brain   = OllamaClient(
            host    = self.settings["ollama_host"],
            timeout = int(self.settings["ollama_timeout"]),
        )
        self.history = History()
        self.policy  = InputPolicy()
        self._active_model: str | None = None  # resolved on first use
        self._browser: BrowserTools | None = None  # lazy-initialized on first browser command

        logger.info("AgentController initialised  mode=%s", self.settings["agent_mode"])

    # ------------------------------------------------------------------
    # Active model (lazy resolution)
    # ------------------------------------------------------------------

    @property
    def active_model(self) -> str | None:
        """
        Returns the active model name.
        Resolves once: checks settings first, then auto-selects from installed models.
        """
        if self._active_model is None:
            preferred = self.settings.get("active_model")
            self._active_model = self.brain.select_model(preferred)
        return self._active_model

    def set_active_model(self, model: str) -> None:
        """Override the active model for this session."""
        self._active_model = model
        logger.info("Active model overridden to: %s", model)

    # ------------------------------------------------------------------
    # REPL
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the interactive REPL loop."""
        # Ensure UTF-8 on Windows
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

        print(BANNER)
        self._print_startup_status()
        print()

        while True:
            try:
                line = input("agent> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not line:
                continue

            keep_running, output = self.handle(line)
            if output:
                print(output)
            if not keep_running:
                break

    def _print_startup_status(self) -> None:
        """Print a one-line status on startup."""
        if self.brain.is_available():
            model = self.active_model
            if model:
                print(f"  Ollama: online   Model: {model}")
            else:
                print("  Ollama: online   Model: NONE INSTALLED")
                print("  Run: ollama pull llama3.2")
        else:
            print("  Ollama: OFFLINE  —  start with: ollama serve")

    # ------------------------------------------------------------------
    # Command dispatch
    # ------------------------------------------------------------------

    def handle(self, line: str) -> tuple[bool, str]:
        """
        Parse and execute one line of input.

        Returns
        -------
        (keep_running: bool, output: str)
        keep_running is False only on exit/quit.
        """
        cmd   = line.strip()
        lower = cmd.lower()

        # --- exit ---
        if lower in ("exit", "quit", "q"):
            return False, "Goodbye."

        # --- help ---
        if lower in ("help", "?", "h"):
            return True, HELP_TEXT

        # --- status ---
        if lower == "status":
            return True, self._cmd_status()

        # --- brain commands ---
        if lower == "brain status":
            return True, self._cmd_brain_status()
        if lower == "brain test":
            return True, self._cmd_brain_test()

        # --- history ---
        if lower == "history clear":
            self.history.clear()
            return True, "  History cleared."
        if lower == "history":
            return True, self._cmd_history()

        # --- ask ---
        if lower.startswith("ask "):
            return True, self._cmd_ask(cmd[4:].strip())
        if lower == "ask":
            return True, "  Usage: ask <your question>\n  Example: ask why is my code failing?"

        # --- file tools ---
        if lower.startswith("scan "):
            return True, self._cmd_scan(cmd[5:].strip())
        if lower == "scan":
            return True, "  Usage: scan <path>  — e.g.  scan downloads  or  scan D:\\AI-Agent"

        if lower.startswith("large "):
            return True, self._cmd_large(cmd[6:].strip())
        if lower == "large":
            return True, "  Usage: large <path>  — find files larger than 50 MB"

        if lower.startswith("temp "):
            return True, self._cmd_temp(cmd[5:].strip())
        if lower == "temp":
            return True, "  Usage: temp <path>  — find temporary/junk files"

        if lower.startswith("delete "):
            return True, self._cmd_delete(cmd[7:].strip())

        # --- system tools ---
        if lower.startswith("open "):
            return True, self._cmd_open(cmd[5:].strip())

        if lower in ("apps", "list apps", "show apps",
                     "running apps", "list running apps", "show running apps",
                     "processes", "list processes"):
            return True, self._cmd_apps()

        if lower.startswith("kill "):
            return True, self._cmd_kill(cmd[5:].strip())
        if lower.startswith("close "):
            return True, self._cmd_kill(cmd[6:].strip())

        # --- browser commands ---
        if lower.startswith("browser ") or lower == "browser":
            return True, self._cmd_browser(cmd[8:].strip() if lower.startswith("browser ") else "")

        # --- natural language routing ---
        nl = self._try_nl_route(lower, cmd)
        if nl is not None:
            return True, nl

        # --- unknown command ---
        return True, (
            f"  Unknown command: '{cmd}'\n"
            "  Type  help  for available commands.\n"
            "  Tip: prefix your question with  ask  to talk to the model."
        )

    # ------------------------------------------------------------------
    # Individual command handlers
    # ------------------------------------------------------------------

    def _cmd_status(self) -> str:
        online = self.brain.is_available()
        model  = self.active_model if online else "n/a"
        mode   = self.settings.get("agent_mode", "auto")

        lines = [
            "",
            f"  Mode         : {mode.upper()}",
            f"  Active model : {model or 'none installed'}",
            f"  Ollama host  : {self.brain.host}",
            f"  Ollama status: {'ONLINE' if online else 'OFFLINE'}",
            f"  History      : {len(self.history)} turn(s) this session",
        ]
        if not online:
            lines.append("  Fix: run  ollama serve  in a terminal")
        return "\n".join(lines) + "\n"

    def _cmd_brain_status(self) -> str:
        lines = ["", "  [Brain] Ollama status"]
        lines.append(f"  Host   : {self.brain.host}")

        if not self.brain.is_available():
            lines.append("  Status : OFFLINE")
            lines.append("  Fix    : run  ollama serve  in a separate terminal")
            lines.append(_GPU_NOTE)
            return "\n".join(lines) + "\n"

        lines.append("  Status : ONLINE")

        models = self.brain.list_models()
        if not models:
            lines.append("  Models : none installed")
            lines.append("  Fix    : ollama pull llama3.2")
        else:
            active = self.active_model
            lines.append(f"  Models ({len(models)}):")
            for m in models:
                marker = "  <-- active" if m == active else ""
                lines.append(f"    - {m}{marker}")

        lines.append(_GPU_NOTE)
        return "\n".join(lines) + "\n"

    def _cmd_brain_test(self) -> str:
        lines = ["", "  [Brain] Testing Ollama connectivity..."]

        if not self.brain.is_available():
            lines.append("  Result : FAIL — Ollama is offline")
            lines.append("  Fix    : run  ollama serve  in a terminal")
            return "\n".join(lines) + "\n"

        model = self.active_model
        if not model:
            lines.append("  Result : FAIL — no model installed")
            lines.append("  Fix    : ollama pull llama3.2")
            return "\n".join(lines) + "\n"

        lines.append(f"  Model  : {model}")
        lines.append("  Prompt : 'Reply with exactly the word: PONG'")

        result = self.brain.ping(model=model)

        if result.ok:
            lines.append(f"  Reply  : {result.response!r}")
            lines.append("  Result : PASS")
        else:
            lines.append(f"  Error  : {result.error}")
            lines.append("  Result : FAIL")

        return "\n".join(lines) + "\n"

    def _cmd_ask(self, prompt: str) -> str:
        if not prompt:
            return "  Usage: ask <your question>"

        # 1. Policy check
        safe, reason = self.policy.check(prompt)
        if not safe:
            logger.warning("Policy blocked prompt: %s", reason)
            return f"  [Policy] {reason}"

        # 2. Sanitize
        clean_prompt = self.policy.sanitize(prompt)

        # 3. Guard: Ollama must be running
        if not self.brain.is_available():
            return (
                "  Ollama is not running.\n"
                "  Start it with: ollama serve\n"
                "  Then try your question again."
            )

        # 4. Guard: a model must be selected
        model = self.active_model
        if not model:
            return (
                "  No AI model is installed.\n"
                "  Install one with: ollama pull llama3.2\n"
                "  Then restart the agent."
            )

        # 5. Log the user turn
        self.history.add("user", clean_prompt)
        logger.info("ask: model=%s  prompt=%r", model, clean_prompt[:80])

        # 6. Build optional multi-turn context
        context = self.history.format_as_context(max_turns=3)
        full_prompt = (
            f"{context}\nUser: {clean_prompt}" if context else clean_prompt
        )

        # 7. Generate
        print(f"\n  Asking {model}...\n")
        result = self.brain.generate(
            prompt        = full_prompt,
            model         = model,
            system_prompt = self.settings.get("system_prompt"),
        )

        # 8. Handle result
        if not result.ok:
            logger.error("generate failed: %s", result.error)
            return f"  [Error] {result.error}"

        # 9. Log assistant turn
        self.history.add("assistant", result.response)
        logger.info("ask: response_len=%d", len(result.response))

        return result.response

    def _cmd_history(self) -> str:
        if self.history.is_empty():
            return "  No conversation history yet. Use  ask <question>  to start."
        return "\n" + self.history.format_for_display() + "\n"

    # ------------------------------------------------------------------
    # File tool handlers
    # ------------------------------------------------------------------

    def _resolve_path(self, raw: str) -> str:
        """Expand shortcut names (downloads, documents, ...) to full paths."""
        key = raw.strip().lower()
        return _FOLDER_SHORTCUTS.get(key, raw)

    def _cmd_scan(self, raw_path: str) -> str:
        path = self._resolve_path(raw_path)
        logger.info("cmd_scan: %s", path)
        result = scan_directory(path)

        if not result.ok:
            return f"  [scan] {result.error}"

        sep = "  " + "─" * 50
        lines = [
            "",
            f"  Scan: {result.root}",
            sep,
            f"  Files       : {result.file_count:,}",
            f"  Directories : {result.dir_count:,}",
            f"  Total size  : {result.total_human}",
        ]

        if result.top_files:
            lines.append(f"\n  Top {len(result.top_files)} files by size:")
            for f in result.top_files:
                rel = f.path.relative_to(result.root) if f.path.is_relative_to(result.root) else f.path
                lines.append(f"    {f.size_human:>10}   {rel}")

        lines.append("")
        return "\n".join(lines)

    def _cmd_large(self, raw_path: str) -> str:
        path = self._resolve_path(raw_path)
        logger.info("cmd_large: %s", path)
        result = find_large_files(path)

        if isinstance(result, str):
            return f"  [large] {result}"
        if not result:
            return f"  No files larger than 50 MB found in: {path}"

        sep = "  " + "─" * 50
        lines = ["", f"  Large files in: {path}", sep]
        for f in result:
            lines.append(f"    {f.size_human:>10}   {f.path}")
        lines.append(f"\n  {len(result)} file(s) found.\n")
        return "\n".join(lines)

    def _cmd_temp(self, raw_path: str) -> str:
        path = self._resolve_path(raw_path)
        logger.info("cmd_temp: %s", path)
        result = find_temp_files(path)

        if isinstance(result, str):
            return f"  [temp] {result}"
        if not result:
            return f"  No temporary files found in: {path}"

        sep = "  " + "─" * 50
        lines = ["", f"  Temp files in: {path}", sep]
        for p in result:
            lines.append(f"    {p}")
        lines.append(
            f"\n  {len(result)} file(s) found.\n"
            "  Use  delete <path>  to remove them."
        )
        return "\n".join(lines)

    def _cmd_delete(self, raw: str) -> str:
        """Delete one or more space-separated file paths."""
        if not raw:
            return "  Usage: delete <path1> [path2 ...]"
        paths = raw.split()
        deleted, errors = delete_files(paths, confirm=True)
        lines = []
        if deleted:
            lines.append(f"  Deleted {deleted} item(s).")
        for e in errors:
            lines.append(f"  [error] {e}")
        return "\n".join(lines) if lines else "  Nothing was deleted."

    # ------------------------------------------------------------------
    # System tool handlers
    # ------------------------------------------------------------------

    def _cmd_open(self, name: str) -> str:
        if not name:
            return "  Usage: open <app>  — e.g.  open notepad  or  open chrome"
        logger.info("cmd_open: %s", name)
        success, msg = open_app(name)
        return f"  {msg}"

    def _cmd_apps(self) -> str:
        logger.info("cmd_apps")
        result = list_running_apps()

        if isinstance(result, str):
            return f"  [apps] {result}"
        if not result:
            return "  No user processes found."

        sep = "  " + "─" * 52
        lines = [
            "",
            "  Running applications (top by memory):",
            sep,
            f"  {'PID':<8} {'Memory':>10}   Name",
            sep,
        ]
        for app in result:
            lines.append(f"  {app.pid:<8} {app.memory_mb:>8.1f} MB   {app.name}")
        lines.append(f"\n  {len(result)} process(es) shown.\n")
        return "\n".join(lines)

    def _cmd_kill(self, name: str) -> str:
        if not name:
            return "  Usage: kill <app>  — e.g.  kill notepad"
        logger.info("cmd_kill: %s", name)
        killed, errors = kill_app(name, confirm=True)
        lines = []
        if killed:
            lines.append(f"  Terminated {killed} process(es).")
        for e in errors:
            lines.append(f"  [error] {e}")
        return "\n".join(lines) if lines else ""

    # ------------------------------------------------------------------
    # Browser tool handler
    # ------------------------------------------------------------------

    def _get_browser(self) -> BrowserTools:
        """Return (and lazily create) the shared BrowserTools instance."""
        if self._browser is None:
            self._browser = BrowserTools(headless=False)
        return self._browser

    def _browser_confirm(self, action: str, detail: str) -> bool:
        """Ask the user to approve a risky browser action. Returns True if approved."""
        print(f"\n[Browser] Approval required:")
        print(f"  Action : {action}")
        print(f"  Detail : {detail}")
        try:
            resp = input("  Approve? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            resp = "n"
        if resp != "y":
            print("[Browser] Action cancelled.")
            return False
        return True

    def _cmd_browser(self, args: str) -> str:
        """
        Dispatch browser sub-commands.

        Syntax
        ------
          browser open <url>
          browser get <url>
          browser screenshot <url>
          browser click <css-selector>        [asks confirmation]
          browser type <css-selector> <text>  [asks confirmation]
          browser close
        """
        if not args:
            return (
                "  Usage: browser <subcommand> [args]\n"
                "  Subcommands: open, get, screenshot, click, type, close\n"
                "  Example: browser open https://example.com\n"
                "  Type  help  for the full browser command reference."
            )

        parts = args.split(None, 1)  # at most 2 tokens: subcommand + rest
        subcmd = parts[0].lower()
        rest   = parts[1].strip() if len(parts) > 1 else ""

        bt = self._get_browser()
        logger.info("browser cmd=%s  args=%r", subcmd, rest)

        # ---- open <url> ----
        if subcmd == "open":
            if not rest:
                return "  Usage: browser open <url>"
            r = bt.execute("open", rest)
            if r["success"]:
                return f"  Opened: {r.get('url', rest)}\n  Title : {r.get('result', '')}"
            return f"  [Browser] Failed: {r.get('reason', 'unknown error')}"

        # ---- get <url> ---- (extract visible text)
        if subcmd == "get":
            if not rest:
                return "  Usage: browser get <url>"
            r = bt.execute("get_text", rest)
            if r["success"]:
                text = r.get("result", "")
                preview = text[:2000] + ("\n  [... truncated]" if len(text) > 2000 else "")
                return f"\n  --- Page text ---\n{preview}\n  -----------------"
            return f"  [Browser] Failed: {r.get('reason', 'unknown error')}"

        # ---- screenshot <url> ----
        if subcmd == "screenshot":
            if not rest:
                return "  Usage: browser screenshot <url>"
            r = bt.execute("screenshot", rest)
            if r["success"]:
                return f"  Screenshot saved: {r.get('result', '')}"
            return f"  [Browser] Failed: {r.get('reason', 'unknown error')}"

        # ---- click <selector>  [CONFIRM] ----
        if subcmd == "click":
            if not rest:
                return "  Usage: browser click <css-selector>"
            if not self._browser_confirm("click", rest):
                return ""
            r = bt.execute("click", rest)
            if r["success"]:
                return f"  Clicked: {rest}"
            return f"  [Browser] Failed: {r.get('reason', 'unknown error')}"

        # ---- type <selector> <text>  [CONFIRM] ----
        if subcmd == "type":
            type_parts = rest.split(None, 1)
            if len(type_parts) < 2:
                return "  Usage: browser type <css-selector> <text>"
            selector, text = type_parts[0], type_parts[1]
            if not self._browser_confirm("fill_form", f"{selector!r} ← {text!r}"):
                return ""
            r = bt.execute("fill_form", selector, value=text)
            if r["success"]:
                return f"  Typed into {selector!r}: {text!r}"
            return f"  [Browser] Failed: {r.get('reason', 'unknown error')}"

        # ---- close ----
        if subcmd == "close":
            if self._browser is not None:
                self._browser.close()
                self._browser = None
            return "  Browser closed."

        return (
            f"  Unknown browser subcommand: '{subcmd}'\n"
            "  Valid subcommands: open, get, screenshot, click, type, close"
        )

    # ------------------------------------------------------------------
    # Natural language router
    # ------------------------------------------------------------------

    def _try_nl_route(self, lower: str, original: str) -> str | None:
        """
        Catch common natural-language phrasings and route them to the right command.
        Returns a result string if matched, or None to fall through to 'unknown'.

        Examples
        --------
          "open chrome"           → _cmd_open("chrome")
          "scan my downloads"     → _cmd_scan("downloads")
          "show running apps"     → _cmd_apps()          (already handled above)
          "kill notepad"          → _cmd_kill("notepad") (already handled above)
          "find large files in D:\\foo" → _cmd_large("D:\\foo")
          "find temp files"       → _cmd_temp(".")
        """
        # "open <app>" phrasings
        for prefix in ("launch ", "start app ", "run app "):
            if lower.startswith(prefix):
                return self._cmd_open(original[len(prefix):].strip())

        # "scan <folder>" phrasings
        for prefix in ("scan my ", "scan the ", "list files in ", "show files in ",
                       "show me ", "what's in "):
            if lower.startswith(prefix):
                return self._cmd_scan(original[len(prefix):].strip())

        # "find large files" phrasings
        for prefix in ("find large files in ", "large files in ", "find big files in "):
            if lower.startswith(prefix):
                return self._cmd_large(original[len(prefix):].strip())
        if lower in ("find large files", "large files", "find big files"):
            return self._cmd_large(".")

        # "find temp files" phrasings
        for prefix in ("find temp files in ", "find temporary files in ",
                       "temp files in ", "junk files in "):
            if lower.startswith(prefix):
                return self._cmd_temp(original[len(prefix):].strip())
        if lower in ("find temp files", "find temporary files", "temp files", "junk files"):
            return self._cmd_temp(".")

        # "kill / close <app>" phrasings
        for prefix in ("terminate ", "stop app ", "end process "):
            if lower.startswith(prefix):
                return self._cmd_kill(original[len(prefix):].strip())

        # browser natural-language phrasings
        for prefix in ("go to ", "visit ", "open website ", "browse to ", "navigate to "):
            if lower.startswith(prefix):
                url = original[len(prefix):].strip()
                return self._cmd_browser(f"open {url}")

        for prefix in ("screenshot ", "take screenshot of ", "capture "):
            if lower.startswith(prefix):
                url = original[len(prefix):].strip()
                return self._cmd_browser(f"screenshot {url}")

        for prefix in ("get text from ", "extract text from ", "read page "):
            if lower.startswith(prefix):
                url = original[len(prefix):].strip()
                return self._cmd_browser(f"get {url}")

        return None
