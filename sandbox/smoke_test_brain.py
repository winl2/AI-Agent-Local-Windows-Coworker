"""
smoke_test_brain.py — Verify CommandHandler, LocalModel, and Executor integration.

Run from project root:
    python -X utf8 sandbox/smoke_test_brain.py

Tests:
  1.  OllamaClient.is_available() — connectivity check
  2.  Rule-based fallback for list_files intent
  3.  Rule-based fallback for read_file intent
  4.  Rule-based fallback for search_files intent
  5.  Rule-based fallback for create_file intent
  6.  Rule-based fallback for open_url intent
  7.  Rule-based fallback for open_app intent
  8.  Rule-based fallback for run_shell intent
  9.  Rule-based fallback for git_status intent
  10. CommandSchema.from_dict round-trip
  11. Executor.list_dir on D:\\AI-Agent (live)
  12. Executor.search_files *.py in D:\\AI-Agent (live)
  13. Executor.read_file on CLAUDE.md (live)
  14. Executor.create_file in D:\\AI-Agent\\sandbox (live — AUTO zone)
  15. CommandHandler.handle — list_files (mock brain)
  16. CommandHandler.handle — read_file (mock brain)
  17. CommandHandler.handle — search_files (mock brain)
  18. CommandHandler.handle — open_url stub (mock brain, auto mode)
  19. CommandHandler.handle — clarify intent
  20. CommandHandler.handle — unknown intent with fallback
"""

import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "agent-core"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from local_model import OllamaClient, _fallback_classify
from command_handler import CommandHandler, CommandSchema
from executor import Executor
from memory import Logger
from policy import RiskLevel

PASS = "  [PASS]"
FAIL = "  [FAIL]"
SKIP = "  [SKIP]"


def check(label: str, condition: bool):
    icon = PASS if condition else FAIL
    print(f"{icon}  {label}")
    return condition


def skip(label: str, reason: str = ""):
    print(f"{SKIP}  {label}" + (f"  ({reason})" if reason else ""))
    return True   # skips don't count as failures


# ---------------------------------------------------------------------------
# Mock brain that returns pre-canned intent dicts (no Ollama needed)
# ---------------------------------------------------------------------------

class MockBrain:
    def __init__(self, canned: dict):
        self._canned = canned
        self._counter = 0

    def is_available(self): return False

    def classify_intent(self, user_input: str) -> dict:
        return self._canned

    def generate_response(self, user_input: str) -> str:
        return "Mock response: I don't know."


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_tests():
    results = []
    print("\n" + "=" * 65)
    print("  SMOKE TEST — Brain, CommandHandler, Executor Integration")
    print("=" * 65)

    # ----------------------------------------------------------------
    # 1. Ollama connectivity
    # ----------------------------------------------------------------
    print("\n[Section 1] Ollama connectivity")
    brain = OllamaClient()
    ollama_up = brain.is_available()

    if ollama_up:
        models  = brain.list_models()
        active  = brain.active_model()
        results.append(check(f"Ollama ONLINE — {len(models)} model(s), active: {active}", True))
    else:
        results.append(skip("Ollama OFFLINE — rule-based fallback will be used for intent tests"))

    # ----------------------------------------------------------------
    # 2-9. Rule-based fallback classifier
    # ----------------------------------------------------------------
    print("\n[Section 2-9] Rule-based fallback classifier")

    cases = [
        ("list files in D:\\AI-Agent",              "list_files",   r"D:\AI-Agent"),
        ("read file D:\\AI-Agent\\main.py",          "read_file",    r"D:\AI-Agent\main.py"),
        ("search for *.py files in D:\\AI-Agent",   "search_files", None),
        ("create file D:\\AI-Agent\\demo.txt",       "create_file",  r"D:\AI-Agent\demo.txt"),
        ("open https://example.com",                 "open_url",     "https://example.com"),
        ("open notepad",                             "open_app",     None),
        ("run shell: dir D:\\AI-Agent",              "run_shell",    None),
        ("git status",                               "git_status",   None),
    ]

    for user_input, expected_intent, expected_path in cases:
        result = _fallback_classify(user_input)
        intent_ok = result["intent"] == expected_intent
        path_ok   = (expected_path is None) or (result.get("target_path") == expected_path)
        results.append(check(
            f"fallback '{user_input[:45]}' → {expected_intent}",
            intent_ok and path_ok,
        ))

    # ----------------------------------------------------------------
    # 10. CommandSchema round-trip
    # ----------------------------------------------------------------
    print("\n[Section 10] CommandSchema")

    d = {
        "intent": "list_files", "target_path": r"D:\AI-Agent",
        "action": None, "content": None, "risk_level": "AUTO",
        "clarification": None, "_source": "fallback",
    }
    schema = CommandSchema.from_dict(d, raw="list files in D:\\AI-Agent")
    results.append(check(
        "CommandSchema.from_dict preserves fields",
        schema.intent == "list_files" and schema.target_path == r"D:\AI-Agent"
        and schema.source == "fallback",
    ))

    # ----------------------------------------------------------------
    # 11-14. Live executor actions (AUTO mode — no prompt needed)
    # ----------------------------------------------------------------
    print("\n[Section 11-14] Live executor actions (AUTO mode)")

    logger   = Logger()
    executor = Executor(logger=logger, agent_mode="AUTO")

    # list_dir
    entries = executor.list_dir(r"D:\AI-Agent")
    results.append(check(
        "executor.list_dir(D:\\AI-Agent) returns list",
        isinstance(entries, list) and len(entries) > 0,
    ))

    # search_files
    py_files = executor.search_files(r"D:\AI-Agent", "*.py")
    results.append(check(
        "executor.search_files(*.py) finds Python files",
        isinstance(py_files, list) and len(py_files) > 0,
    ))

    # read_file
    content = executor.read_file(r"D:\AI-Agent\CLAUDE.md")
    results.append(check(
        "executor.read_file(CLAUDE.md) returns string content",
        isinstance(content, str) and len(content) > 10,
    ))

    # create_file (AUTO zone)
    test_path = r"D:\AI-Agent\sandbox\smoke_test_output.txt"
    ok = executor.create_file(test_path, "smoke test write\n")
    results.append(check(
        "executor.create_file in D:\\AI-Agent\\sandbox (AUTO zone)",
        ok is not False and os.path.exists(test_path),
    ))

    # ----------------------------------------------------------------
    # 15-20. CommandHandler with mock brain
    # ----------------------------------------------------------------
    print("\n[Section 15-20] CommandHandler routing (mock brain)")

    handler  = CommandHandler(logger=logger)

    # 15. list_files
    mock = MockBrain({"intent": "list_files", "target_path": r"D:\AI-Agent",
                      "action": None, "content": None, "risk_level": "AUTO",
                      "clarification": None, "_source": "mock"})
    out = handler.handle("list files in D:\\AI-Agent", executor, mock)
    results.append(check(
        "CommandHandler list_files → shows directory contents",
        "AI-Agent" in out and "item(s)" in out,
    ))

    # 16. read_file
    mock = MockBrain({"intent": "read_file", "target_path": r"D:\AI-Agent\CLAUDE.md",
                      "action": None, "content": None, "risk_level": "AUTO",
                      "clarification": None, "_source": "mock"})
    out = handler.handle("read file CLAUDE.md", executor, mock)
    results.append(check(
        "CommandHandler read_file → returns file content",
        "CLAUDE.md" in out and len(out) > 50,
    ))

    # 17. search_files
    mock = MockBrain({"intent": "search_files", "target_path": r"D:\AI-Agent",
                      "action": None, "content": "*.py", "risk_level": "AUTO",
                      "clarification": None, "_source": "mock"})
    out = handler.handle("search for python files", executor, mock)
    results.append(check(
        "CommandHandler search_files → lists .py matches",
        "match" in out.lower() and ".py" in out.lower(),
    ))

    # 18. open_url (AUTO mode — no prompt, webbrowser.open skipped in test)
    #     We just verify routing succeeds; don't actually open a browser
    import unittest.mock as mock_lib
    with mock_lib.patch("webbrowser.open", return_value=True):
        mock_b = MockBrain({"intent": "open_url", "target_path": "https://example.com",
                            "action": None, "content": None, "risk_level": "AUTO",
                            "clarification": None, "_source": "mock"})
        out = handler.handle("open https://example.com", executor, mock_b)
    results.append(check(
        "CommandHandler open_url → reports opened URL",
        "example.com" in out,
    ))

    # 19. clarify intent
    mock = MockBrain({"intent": "clarify", "target_path": None,
                      "action": None, "content": None, "risk_level": "AUTO",
                      "clarification": "Which directory should I list?",
                      "_source": "mock"})
    out = handler.handle("do the thing", executor, mock)
    results.append(check(
        "CommandHandler clarify → echoes clarification question",
        "Which directory" in out,
    ))

    # 20. unknown intent → fallback message
    mock = MockBrain({"intent": "unknown", "target_path": None,
                      "action": None, "content": None, "risk_level": "AUTO",
                      "clarification": None, "_source": "mock"})
    out = handler.handle("tell me a joke", executor, mock)
    results.append(check(
        "CommandHandler unknown → returns fallback help message",
        "[Agent]" in out or "[Brain]" in out,
    ))

    # ----------------------------------------------------------------
    # Optional: live Ollama intent test
    # ----------------------------------------------------------------
    live_brain  = OllamaClient()
    active_model = live_brain.active_model()
    if ollama_up and active_model:
        print("\n[Section 21] Live Ollama intent classification")
        test_input = "list files in D:\\AI-Agent"
        classified = live_brain.classify_intent(test_input)
        intent_ok  = classified.get("intent") == "list_files"
        source_ok  = classified.get("_source") == "ollama"
        results.append(check(
            f"Ollama classifies '{test_input}' → list_files (source=ollama)",
            intent_ok and source_ok,
        ))
        if not intent_ok:
            print(f"    Got: {classified}")
    elif ollama_up and not active_model:
        print("\n[Section 21] Live Ollama intent — SKIPPED (Ollama online but no models installed)")
        print("    Install a model with: ollama pull llama3.2")
        results.append(skip("Live Ollama intent (no model)", "run: ollama pull llama3.2"))
    else:
        print("\n[Section 21] Live Ollama intent — SKIPPED (Ollama offline)")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 65)
    passed = sum(1 for r in results if r)
    total  = len(results)
    status = "ALL PASS" if passed == total else f"{total - passed} FAILED"
    print(f"  Result: {passed}/{total} passed  —  {status}")
    print("=" * 65 + "\n")

    return passed == total


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
