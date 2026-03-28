"""
brain/ollama_client.py — Clean Ollama API client.

All model inference is LOCAL.  Nothing leaves your machine.

GPU note
--------
Ollama manages GPU usage automatically.  If an NVIDIA (CUDA) or AMD (ROCm)
GPU is detected by Ollama, it will offload model layers to the GPU without
any configuration needed here.  Run `ollama ps` in a terminal to see which
layers are on GPU vs CPU during inference.

Public API
----------
    client = OllamaClient(host="http://localhost:11434", timeout=30)

    client.is_available()              -> bool
    client.list_models()               -> list[str]
    client.select_model(preferred)     -> str | None
    client.generate(prompt, ...)       -> GenerateResult
    client.ping(model)                 -> GenerateResult
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
import urllib.error
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Preferred model order — first match that is installed wins auto-selection
# ---------------------------------------------------------------------------
PREFERRED_MODELS: list[str] = [
    "llama3.2", "llama3.1", "llama3",
    "mistral", "mistral-nemo",
    "phi4", "phi3", "phi",
    "gemma2", "gemma",
    "deepseek-r1",
    "qwen2.5",
    "codellama",
]


# ---------------------------------------------------------------------------
# Result type — every generate() call returns this instead of a raw string
# ---------------------------------------------------------------------------

@dataclass
class GenerateResult:
    """
    Structured result from an Ollama generate call.

    Attributes
    ----------
    ok       : True if the model returned a response, False on any error.
    response : The model's text output (empty string on error).
    error    : Human-readable error message (empty string on success).
    model    : Which model produced this result.
    """
    ok:       bool
    response: str = ""
    error:    str = ""
    model:    str = ""

    def __str__(self) -> str:
        return self.response if self.ok else f"[Error] {self.error}"


# ---------------------------------------------------------------------------
# Low-level HTTP helpers (stdlib only — no third-party dependencies)
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 5) -> dict | None:
    """GET a JSON endpoint.  Returns parsed dict or None on any error."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as e:
        logger.debug("GET %s failed: %s", url, e)
        return None
    except Exception as e:
        logger.debug("GET %s unexpected error: %s", url, e)
        return None


def _http_post(url: str, payload: dict, timeout: int = 30) -> dict | None:
    """POST a JSON payload.  Returns parsed dict or None on any error."""
    try:
        data = json.dumps(payload).encode()
        req  = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as e:
        logger.debug("POST %s failed: %s", url, e)
        return None
    except Exception as e:
        logger.debug("POST %s unexpected error: %s", url, e)
        return None


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Thin, testable wrapper around the Ollama REST API.

    Parameters
    ----------
    host    : Ollama server URL (default: http://localhost:11434)
    timeout : HTTP request timeout in seconds
    """

    def __init__(self, host: str = "http://localhost:11434", timeout: int = 30):
        self.host    = host.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Connectivity
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if Ollama is reachable."""
        result = _http_get(f"{self.host}/api/tags", timeout=3)
        available = result is not None
        logger.debug("Ollama availability check: %s", available)
        return available

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        """
        Return a list of installed model names (e.g. ['llama3.2:latest']).
        Returns an empty list if Ollama is offline or no models are installed.
        """
        result = _http_get(f"{self.host}/api/tags", timeout=5)
        if result is None:
            logger.warning("list_models: Ollama did not respond")
            return []
        models = [m["name"] for m in result.get("models", [])]
        logger.debug("Installed models: %s", models)
        return models

    def select_model(self, preferred: str | None = None) -> str | None:
        """
        Choose the best available model.

        Priority:
          1. ``preferred`` if it matches an installed model (exact or prefix match)
          2. First match from PREFERRED_MODELS
          3. Whatever is first in the installed list

        Returns None if no models are installed.
        """
        installed = self.list_models()
        if not installed:
            logger.warning("select_model: no models installed")
            return None

        # Build a name→full_name map (strip :tag for comparison)
        name_map: dict[str, str] = {m.split(":")[0].lower(): m for m in installed}

        # 1. Try the caller's preferred model
        if preferred:
            key = preferred.split(":")[0].lower()
            if key in name_map:
                logger.info("select_model: using preferred '%s'", name_map[key])
                return name_map[key]
            # Also accept if preferred is the full name (with tag)
            if preferred in installed:
                logger.info("select_model: using preferred (full) '%s'", preferred)
                return preferred

        # 2. Walk PREFERRED_MODELS
        for candidate in PREFERRED_MODELS:
            if candidate.lower() in name_map:
                chosen = name_map[candidate.lower()]
                logger.info("select_model: auto-selected '%s'", chosen)
                return chosen

        # 3. Fallback: first installed
        logger.info("select_model: fallback to first installed '%s'", installed[0])
        return installed[0]

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> GenerateResult:
        """
        Send a prompt to the model and return a GenerateResult.

        Parameters
        ----------
        prompt        : The user's question or instruction.
        model         : Model name.  If None, select_model() is called.
        system_prompt : Optional system/role context.
        """
        # --- guard: Ollama must be running ---
        if not self.is_available():
            return GenerateResult(
                ok=False,
                error="Ollama is not running. Start it with: ollama serve",
            )

        # --- guard: a model must be installed ---
        active = model or self.select_model()
        if not active:
            return GenerateResult(
                ok=False,
                error=(
                    "No models are installed.\n"
                    "Install one with: ollama pull llama3.2"
                ),
            )

        # --- build request payload ---
        payload: dict = {
            "model":  active,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.7},
        }
        if system_prompt:
            payload["system"] = system_prompt

        logger.info("generate: model=%s  prompt_len=%d", active, len(prompt))

        # --- call Ollama ---
        raw = _http_post(
            f"{self.host}/api/generate",
            payload,
            timeout=self.timeout,
        )

        # --- parse response ---
        if raw is None:
            return GenerateResult(
                ok=False,
                error="Ollama did not respond. Is it still running?",
                model=active,
            )

        response_text = raw.get("response", "").strip()
        if not response_text:
            return GenerateResult(
                ok=False,
                error="Ollama returned an empty response. Try a different prompt.",
                model=active,
            )

        logger.info("generate: success  response_len=%d", len(response_text))
        return GenerateResult(ok=True, response=response_text, model=active)

    # ------------------------------------------------------------------
    # Connectivity test
    # ------------------------------------------------------------------

    def ping(self, model: str | None = None) -> GenerateResult:
        """
        Send a minimal test prompt to verify the model is working.
        Returns a GenerateResult — check .ok to see if it passed.
        """
        return self.generate(
            prompt="Reply with exactly the word: PONG",
            model=model,
            system_prompt="You are a connectivity test. Reply only as instructed.",
        )
