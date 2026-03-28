"""
local_model.py — Local AI brain via Ollama.

Connects to a locally-running Ollama instance (default: http://localhost:11434).
All inference is local — nothing leaves the machine.

Public API
----------
client = OllamaClient()
client.is_available()                        -> bool
client.list_models()                         -> list[str]
client.active_model()                        -> str | None
client.generate(prompt)                      -> str
client.classify_intent(user_input)           -> dict  (CommandSchema fields)
client.make_plan(user_input, mode, context)  -> list[dict]  (Planner steps)

If Ollama is unreachable, classify_intent falls back to a local rule-based parser.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import urllib.error
from dataclasses import dataclass, asdict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE      = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_TIMEOUT   = int(os.environ.get("OLLAMA_TIMEOUT", "30"))

# Model preference order — first match that is installed wins
PREFERRED_MODELS = [
    "llama3.2", "llama3.1", "llama3",
    "mistral", "mistral-nemo",
    "phi4", "phi3", "phi",
    "gemma2", "gemma",
    "deepseek-r1",
    "qwen2.5",
]

# ---------------------------------------------------------------------------
# Structured intent schema (mirrored in command_handler.py)
# ---------------------------------------------------------------------------

VALID_INTENTS = {
    "list_files", "read_file", "search_files", "create_file",
    "run_shell", "open_app", "open_url", "open_folder",
    "git_status", "clarify", "unknown",
}

INTENT_PROMPT_TEMPLATE = """\
You are a command classifier for a local AI agent running on Windows.
Your job: read the user's command and return a single JSON object — nothing else.

Available intents:
  list_files   — list directory contents (e.g. "show me files in D:\\AI-Agent")
  read_file    — read/display a file's contents
  search_files — find files by name or extension (glob or keyword)
  create_file  — create or write a new file
  run_shell    — execute a terminal or PowerShell command
  open_app     — launch a desktop application (e.g. notepad, chrome)
  open_url     — open a website URL in the browser
  open_folder  — open a folder in Windows Explorer
  git_status   — show git repository status
  clarify      — you need more info from the user to proceed
  unknown      — none of the above, answer conversationally

Risk classification:
  AUTO    — safe: reads, lists, open browser/app, create file in workspace
  CONFIRM — medium: delete, overwrite, move, run arbitrary shell command
  BLOCK   — dangerous: touching C:\\Windows, Program Files, registry, format

Return ONLY this JSON (fill null where not applicable):
{{
  "intent": "<intent>",
  "target_path": "<absolute path, URL, or null>",
  "action": "<shell command, app name, or null>",
  "content": "<file content, search pattern, or null>",
  "risk_level": "<AUTO|CONFIRM|BLOCK>",
  "clarification": "<question to ask if clarify, else null>"
}}

User command: {user_input}"""


PLAN_PROMPT_TEMPLATE = """\
You are a task planner for a local AI agent on Windows.
The agent mode is: {mode}
Available executor actions: list_dir, read_file, search_files, create_file, \
overwrite_file, delete_file, move_file, run_shell, open_url, open_folder, open_app_direct, git_status

Generate a JSON array of steps to fulfil this request.
Each step: {{"description": "...", "action": "<executor_action>", "params": {{...}}}}
Return ONLY the JSON array, nothing else.

User request: {user_input}"""


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only — no requests dependency)
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 5) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def _http_post(url: str, payload: dict, timeout: int = OLLAMA_TIMEOUT) -> dict | None:
    try:
        data = json.dumps(payload).encode()
        req  = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | list | None:
    """
    Try to extract the first JSON object or array from text.
    Handles model output that wraps JSON in markdown code fences.
    """
    # Strip markdown fences
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object/array within the text
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return None


# ---------------------------------------------------------------------------
# Rule-based fallback classifier
# ---------------------------------------------------------------------------

# Windows absolute path pattern: drive letter + colon + backslash
_PATH_RE = re.compile(r'[A-Za-z]:\\[^\s"\']*', re.IGNORECASE)
# URL pattern
_URL_RE  = re.compile(r'https?://\S+', re.IGNORECASE)


def _extract_path(text: str) -> str | None:
    m = _PATH_RE.search(text)
    return m.group() if m else None


def _extract_url(text: str) -> str | None:
    m = _URL_RE.search(text)
    return m.group() if m else None


def _fallback_classify(user_input: str) -> dict:
    """
    Rule-based intent classifier used when Ollama is unavailable.
    Returns the same dict shape as the AI classifier.
    """
    t     = user_input.lower().strip()
    path  = _extract_path(user_input)
    url   = _extract_url(user_input)

    result = {
        "intent": "unknown",
        "target_path": path or url,
        "action": None,
        "content": None,
        "risk_level": "AUTO",
        "clarification": None,
        "_source": "fallback",
    }

    # --- list files ---
    # Note: "ls" and "dir" only match at start to avoid catching "run shell: dir ..."
    starts_with_ls_dir = t.startswith(("ls", "dir "))
    if starts_with_ls_dir or any(kw in t for kw in ("list files", "list dir", "show files", "what's in", "what is in", "contents of")):
        result["intent"] = "list_files"
        result["target_path"] = path or "."
        return result

    # --- read file ---
    if any(kw in t for kw in ("read file", "read ", "show file", "cat ", "view file", "open file", "display file", "print file")):
        result["intent"] = "read_file"
        return result

    # --- search files ---
    if any(kw in t for kw in ("search", "find file", "find all", "look for", "locate")):
        result["intent"] = "search_files"
        # try to extract pattern (quoted or *.ext)
        pat = re.search(r'["\'](.*?)["\']|\*\.\w+', user_input)
        result["content"] = pat.group(1) if pat and pat.group(1) else (pat.group() if pat else None)
        result["target_path"] = path or "."
        return result

    # --- create file ---
    if any(kw in t for kw in ("create file", "make file", "new file", "write file", "write to")):
        result["intent"] = "create_file"
        result["risk_level"] = "AUTO" if (path and path.startswith(("D:\\AI-Agent", "C:\\Users"))) else "CONFIRM"
        return result

    # --- open URL ---
    if url or any(kw in t for kw in ("open url", "open website", "go to", "visit", "browse to", "open https", "open http")):
        result["intent"] = "open_url"
        result["target_path"] = url
        return result

    # --- open folder ---
    if any(kw in t for kw in ("open folder", "explore folder", "show folder", "open explorer", "open directory")):
        result["intent"] = "open_folder"
        result["target_path"] = path or "."
        return result

    # --- open app ---
    if any(kw in t for kw in ("open ", "launch ", "start ", "run app")):
        # common apps
        apps = ["notepad", "chrome", "firefox", "excel", "word", "calculator", "paint",
                "terminal", "powershell", "cmd", "vscode", "code", "explorer"]
        for app in apps:
            if app in t:
                result["intent"] = "open_app"
                result["action"]  = app
                result["risk_level"] = "CONFIRM"
                return result

    # --- run shell ---
    if any(kw in t for kw in ("run ", "execute ", "shell ", "cmd ", "powershell ", "command ")):
        # extract the command after the keyword
        for kw in ("run ", "execute ", "shell ", "cmd ", "powershell ", "command "):
            if kw in t:
                idx = t.index(kw) + len(kw)
                result["action"] = user_input[idx:].strip().strip('"\'')
                break
        result["intent"]     = "run_shell"
        result["risk_level"] = "CONFIRM"
        return result

    # --- git ---
    if t.startswith("git") or "git status" in t:
        result["intent"] = "git_status"
        return result

    # --- needs clarification: very short input ---
    if len(t.split()) <= 2:
        result["intent"]        = "clarify"
        result["clarification"] = "Could you give more detail? For example: 'list files in D:\\AI-Agent'"
        return result

    return result


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Thin wrapper around the Ollama REST API.
    All calls are synchronous; streaming is disabled (stream=false).
    """

    def __init__(self, base_url: str = OLLAMA_BASE):
        self.base_url    = base_url.rstrip("/")
        self._model_cache: str | None = None

    # ------------------------------------------------------------------
    # Connectivity & model discovery
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        result = _http_get(f"{self.base_url}/api/tags", timeout=3)
        return result is not None

    def list_models(self) -> list[str]:
        result = _http_get(f"{self.base_url}/api/tags", timeout=5)
        if not result:
            return []
        return [m["name"] for m in result.get("models", [])]

    def active_model(self) -> str | None:
        """Return the best available model from PREFERRED_MODELS, or first installed."""
        if self._model_cache:
            return self._model_cache

        installed = self.list_models()
        if not installed:
            return None

        # Build a name→full_name map (strip :tag for comparison)
        name_map = {m.split(":")[0].lower(): m for m in installed}

        for preferred in PREFERRED_MODELS:
            if preferred.lower() in name_map:
                self._model_cache = name_map[preferred.lower()]
                return self._model_cache

        # Fallback: use whatever is first installed
        self._model_cache = installed[0]
        return self._model_cache

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate(self, prompt: str, model: str = None) -> str:
        """
        Send a prompt to Ollama and return the text response.
        Falls back to a descriptive error string if unavailable.
        """
        m = model or self.active_model()
        if not m:
            return "[OllamaClient] No model available. Install a model with: ollama pull llama3.2"

        payload = {
            "model": m,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},  # low temp for deterministic structured output
        }
        result = _http_post(f"{self.base_url}/api/generate", payload)
        if result and "response" in result:
            return result["response"].strip()
        return "[OllamaClient] No response from model."

    # ------------------------------------------------------------------
    # Intent classification
    # ------------------------------------------------------------------

    def classify_intent(self, user_input: str) -> dict:
        """
        Ask Ollama to classify the user's intent into a CommandSchema dict.
        Falls back to rule-based classifier if Ollama is unavailable or returns
        unparseable output.
        """
        if not self.is_available():
            result = _fallback_classify(user_input)
            result["_source"] = "fallback_no_ollama"
            return result

        prompt = INTENT_PROMPT_TEMPLATE.format(user_input=user_input)
        raw    = self.generate(prompt)
        parsed = _extract_json(raw)

        if isinstance(parsed, dict) and parsed.get("intent") in VALID_INTENTS:
            parsed["_source"] = "ollama"
            return parsed

        # Model returned invalid JSON or unknown intent — use fallback
        result = _fallback_classify(user_input)
        result["_source"] = "fallback_bad_json"
        return result

    # ------------------------------------------------------------------
    # Plan generation
    # ------------------------------------------------------------------

    def make_plan(
        self,
        user_input: str,
        mode: str = "AUTO",
        policy_context: str = "",
    ) -> list[dict]:
        """
        Ask Ollama to decompose a request into a list of Planner-compatible steps.
        Each step: {"description": str, "action": str, "params": dict}
        Returns an empty list if unavailable or on parse failure.
        """
        if not self.is_available():
            return []

        prompt = PLAN_PROMPT_TEMPLATE.format(
            user_input=user_input,
            mode=mode,
        )
        if policy_context:
            prompt += f"\n\nPolicy context: {policy_context}"

        raw    = self.generate(prompt)
        parsed = _extract_json(raw)

        if isinstance(parsed, list):
            # Validate structure minimally
            valid = [
                s for s in parsed
                if isinstance(s, dict) and "action" in s and "description" in s
            ]
            return valid

        return []

    # ------------------------------------------------------------------
    # Convenience: free-form response
    # ------------------------------------------------------------------

    def generate_response(self, user_input: str) -> str:
        """
        Generate a free-form conversational response to user_input.
        Used for 'unknown' intent fallback.
        """
        prompt = (
            "You are a helpful local AI assistant. "
            "Answer the following question concisely.\n\n"
            f"User: {user_input}\nAssistant:"
        )
        return self.generate(prompt)
