"""
smoke_test.py — Verify the policy engine and executor behave correctly.

Run from project root:
    python sandbox/smoke_test.py

Tests:
  1. Risk classifier returns expected levels for known actions
  2. AUTO mode: AUTO-risk actions are allowed silently
  3. AUTO mode: BLOCK-risk actions are denied without prompting
  4. CONFIRM mode: BLOCK-risk actions are denied without prompting
  5. Approved zone: create_file inside D:\\AI-Agent → AUTO risk
  6. Blocked zone: any action targeting C:\\Windows → BLOCK risk
  7. Safe shell command: git status → AUTO risk
  8. Dangerous command: reg add → BLOCK risk
  9. Browser/app stubs are importable
"""

import sys
import os

# Ensure UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "agent-core"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from policy import classify, PolicyEngine, RiskLevel
from memory import Logger

PASS = "  [PASS]"
FAIL = "  [FAIL]"


def check(label: str, condition: bool):
    icon = PASS if condition else FAIL
    print(f"{icon}  {label}")
    return condition


def run_tests():
    results = []
    print("\n" + "=" * 60)
    print("  SMOKE TEST — Policy Engine")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Classifier: base risk levels
    # ----------------------------------------------------------------
    print("\n[Section 1] Base risk classification")

    results.append(check(
        "read_file → AUTO",
        classify("read_file", {"path": r"D:\AI-Agent\README.md"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "git_status → AUTO",
        classify("git_status", {}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "delete_file → CONFIRM",
        classify("delete_file", {"path": r"D:\AI-Agent\foo.txt"}) == RiskLevel.CONFIRM,
    ))
    results.append(check(
        "overwrite_file → CONFIRM",
        classify("overwrite_file", {"path": r"D:\AI-Agent\foo.txt"}) == RiskLevel.CONFIRM,
    ))
    results.append(check(
        "run_admin → BLOCK",
        classify("run_admin", {}) == RiskLevel.BLOCK,
    ))
    results.append(check(
        "registry_change → BLOCK",
        classify("registry_change", {}) == RiskLevel.BLOCK,
    ))

    # ----------------------------------------------------------------
    # 2. Approved zone downgrade
    # ----------------------------------------------------------------
    print("\n[Section 2] Approved zone rules")

    results.append(check(
        "create_file in D:\\AI-Agent → AUTO (downgraded)",
        classify("create_file", {"path": r"D:\AI-Agent\sandbox\test.txt"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "create_file in C:\\Users\\teert\\Downloads → AUTO (downgraded)",
        classify("create_file", {"path": r"C:\Users\teert\Downloads\test.txt"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "create_file outside approved zone → CONFIRM",
        classify("create_file", {"path": r"C:\Users\teert\Desktop\test.txt"}) == RiskLevel.CONFIRM,
    ))

    # ----------------------------------------------------------------
    # 3. Blocked zone upgrade
    # ----------------------------------------------------------------
    print("\n[Section 3] Blocked zone rules")

    results.append(check(
        "read_file in C:\\Windows → BLOCK (path override)",
        classify("read_file", {"path": r"C:\Windows\system32\hosts"}) == RiskLevel.BLOCK,
    ))
    results.append(check(
        "move_file dst=C:\\Program Files → BLOCK",
        classify("move_file", {"src": r"D:\AI-Agent\foo.py", "dst": r"C:\Program Files\foo.py"}) == RiskLevel.BLOCK,
    ))

    # ----------------------------------------------------------------
    # 4. Safe shell commands → AUTO
    # ----------------------------------------------------------------
    print("\n[Section 4] Shell command risk classification")

    results.append(check(
        "run_shell 'git status' → AUTO",
        classify("run_shell", {"command": "git status"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "run_shell 'dir D:\\AI-Agent' → AUTO",
        classify("run_shell", {"command": r"dir D:\AI-Agent"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "run_shell 'pip list' → AUTO",
        classify("run_shell", {"command": "pip list"}) == RiskLevel.AUTO,
    ))
    results.append(check(
        "run_shell 'del file.txt' → CONFIRM (not in safe list)",
        classify("run_shell", {"command": "del file.txt"}) == RiskLevel.CONFIRM,
    ))
    results.append(check(
        "run_shell 'reg add HKLM...' → BLOCK",
        classify("run_shell", {"command": "reg add HKLM\\Software\\Test"}) == RiskLevel.BLOCK,
    ))
    results.append(check(
        "run_shell 'format C:' → BLOCK",
        classify("run_shell", {"command": "format C:"}) == RiskLevel.BLOCK,
    ))

    # ----------------------------------------------------------------
    # 5. PolicyEngine — PLAN / DRY_RUN passthrough
    # ----------------------------------------------------------------
    print("\n[Section 5] PolicyEngine passthrough modes")

    logger = Logger()
    engine = PolicyEngine(logger=logger)

    allowed, reason = engine.decide("delete_file", {"path": r"D:\AI-Agent\foo.txt"}, "PLAN")
    results.append(check("PLAN mode: delete_file → passthrough (allowed)", allowed is True))

    allowed, reason = engine.decide("delete_file", {"path": r"D:\AI-Agent\foo.txt"}, "DRY_RUN")
    results.append(check("DRY_RUN mode: delete_file → passthrough (allowed)", allowed is True))

    # ----------------------------------------------------------------
    # 6. PolicyEngine — BLOCK actions always denied
    # ----------------------------------------------------------------
    print("\n[Section 6] PolicyEngine BLOCK enforcement")

    allowed, reason = engine.decide("run_admin", {}, "AUTO")
    results.append(check("AUTO mode: run_admin → BLOCKED", allowed is False))

    allowed, reason = engine.decide("registry_change", {}, "CONFIRM")
    results.append(check("CONFIRM mode: registry_change → BLOCKED", allowed is False))

    allowed, reason = engine.decide("read_file", {"path": r"C:\Windows\win.ini"}, "AUTO")
    results.append(check("AUTO mode: read_file in C:\\Windows → BLOCKED", allowed is False))

    # ----------------------------------------------------------------
    # 7. PolicyEngine — AUTO mode silent execution
    # ----------------------------------------------------------------
    print("\n[Section 7] PolicyEngine AUTO mode silent execution")

    allowed, reason = engine.decide("read_file", {"path": r"D:\AI-Agent\README.md"}, "AUTO")
    results.append(check("AUTO mode: read_file → allowed silently", allowed is True and "AUTO" in reason))

    allowed, reason = engine.decide("git_status", {}, "AUTO")
    results.append(check("AUTO mode: git_status → allowed silently", allowed is True and "AUTO" in reason))

    # ----------------------------------------------------------------
    # 8. Extension stubs importable
    # ----------------------------------------------------------------
    print("\n[Section 8] Extension stubs")

    try:
        from browser_tools import BrowserTools
        bt = BrowserTools()
        result = bt.execute("open", "http://example.com")
        results.append(check("BrowserTools stub importable and callable", result.get("success") is True))
    except Exception as e:
        results.append(check(f"BrowserTools stub importable: ERROR {e}", False))

    try:
        from app_tools import AppTools
        at = AppTools()
        result = at.execute("notepad", "screenshot")
        results.append(check("AppTools stub importable and callable", result.get("success") is True))
    except Exception as e:
        results.append(check(f"AppTools stub importable: ERROR {e}", False))

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    passed = sum(results)
    total  = len(results)
    status = "ALL PASS" if passed == total else f"{total - passed} FAILED"
    print(f"  Result: {passed}/{total} passed  —  {status}")
    print("=" * 60 + "\n")

    return passed == total


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
