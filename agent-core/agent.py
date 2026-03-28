"""
agent.py — Main agent class. Wires Planner, Executor, CommandHandler, and
           the local Ollama brain together.

Input flow:
  User types text
      → known meta-commands  (mode, status, help, …)  handled directly
      → everything else      → CommandHandler → brain.classify_intent()
                                              → executor.<action>()
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from planner import Planner, Mode
from executor import Executor
from memory import Memory, Logger
from command_handler import CommandHandler
from local_model import OllamaClient


BANNER = """
╔══════════════════════════════════════════════════════╗
║           LOCAL AI AGENT v0.3                        ║
║  Brain: Ollama (local)   Safety: Policy Engine       ║
║  Modes: PLAN | DRY_RUN | AUTO | CONFIRM              ║
╚══════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 NATURAL LANGUAGE  (just type it)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  list files in D:\\AI-Agent
  read file D:\\AI-Agent\\main.py
  search for *.py files in D:\\AI-Agent
  create a file D:\\AI-Agent\\notes.txt
  run shell: dir D:\\AI-Agent
  open notepad
  open https://example.com
  open folder D:\\AI-Agent

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 AGENT COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  mode plan        — show steps only, no execution
  mode dry         — simulate actions
  mode auto        — low-risk: silent  |  medium-risk: prompt
  mode confirm     — prompt before every action (safest)

  status           — show mode, brain, policy, log stats
  brain status     — check Ollama connectivity + installed models
  brain test       — send a test prompt to the active model
  zones            — show approved / blocked path zones
  history          — show session message history
  help             — this help screen
  exit / quit      — exit

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 POLICY LEVELS (applied to every action)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  AUTO    — executes silently (reads, list, open browser/app in workspace)
  CONFIRM — prompts for approval (delete, overwrite, move, git commit)
  BLOCK   — always denied (system dirs, registry, format)
"""


class Agent:
    def __init__(self, mode: Mode = Mode.CONFIRM):
        self.logger  = Logger()
        self.memory  = Memory()
        self.brain   = OllamaClient()
        self.executor = Executor(logger=self.logger, agent_mode=mode.value)
        self.planner  = Planner(mode=mode)
        self.handler  = CommandHandler(logger=self.logger)

    # ------------------------------------------------------------------
    # Mode sync
    # ------------------------------------------------------------------

    def _sync_mode(self):
        self.executor.agent_mode = self.planner.mode.value

    # ------------------------------------------------------------------
    # REPL
    # ------------------------------------------------------------------

    def run(self):
        print(BANNER)
        print(f"  Mode     : {self.planner.mode.value}")
        self._print_brain_oneliner()
        print(f"  Log      : {self.logger.log_path}")
        print('\n  Type "help" for commands.\n')

        while True:
            try:
                user_input = input("agent> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nInterrupted. Goodbye.")
                break

            if not user_input:
                continue

            if not self.handle_command(user_input):
                break

    # ------------------------------------------------------------------
    # Command dispatcher
    # ------------------------------------------------------------------

    def handle_command(self, user_input: str) -> bool:
        """
        Process one line of input. Returns False to exit the REPL.
        Meta-commands are handled here; everything else goes to CommandHandler.
        """
        cmd = user_input.strip().lower()

        # --- exit ---
        if cmd in ("exit", "quit"):
            print("Goodbye.")
            return False

        # --- help ---
        if cmd == "help":
            print(HELP_TEXT)
            return True

        # --- mode switches ---
        if cmd == "mode plan":
            self.planner.set_mode(Mode.PLAN);  self._sync_mode(); return True
        if cmd in ("mode dry", "mode dry_run", "mode dryrun"):
            self.planner.set_mode(Mode.DRY_RUN); self._sync_mode(); return True
        if cmd == "mode auto":
            self.planner.set_mode(Mode.AUTO);  self._sync_mode(); return True
        if cmd in ("mode confirm", "mode execute"):
            self.planner.set_mode(Mode.CONFIRM); self._sync_mode(); return True

        # --- status ---
        if cmd == "status":
            self._show_status(); return True

        # --- brain commands ---
        if cmd == "brain status":
            self._show_brain_status(); return True
        if cmd == "brain test":
            self._run_brain_test(); return True

        # --- history ---
        if cmd == "history":
            for e in self.memory.history():
                print(f"  [{e['ts']}] {e['role']}: {e['content']}")
            return True

        # --- zones ---
        if cmd == "zones":
            self._show_zones(); return True

        # --- natural language / unknown → CommandHandler ---
        self.memory.add("user", user_input)
        result = self.handler.handle(user_input, self.executor, self.brain)
        if result:
            print(result)
        self.memory.add("agent", result or "")
        return True

    # ------------------------------------------------------------------
    # Status displays
    # ------------------------------------------------------------------

    def _print_brain_oneliner(self):
        if self.brain.is_available():
            model = self.brain.active_model() or "unknown"
            print(f"  Brain    : Ollama OK  ({model})")
        else:
            print("  Brain    : Ollama OFFLINE — rule-based fallback active")

    def _show_status(self):
        mode    = self.planner.mode.value
        entries = self.logger.summary()
        decs    = [e for e in entries if e.get("event", "").startswith("policy_")]
        print(f"\n  Mode       : {mode}")
        self._print_brain_oneliner()
        print(f"  Log        : {self.logger.log_path}")
        print(f"  Log entries: {len(entries)}")
        print(f"  Decisions  : {len(decs)} policy decisions logged\n")

    def _show_brain_status(self):
        print("\n  [Brain] Checking Ollama...")
        if not self.brain.is_available():
            print("  Status : OFFLINE")
            print("  Fix    : make sure 'ollama serve' is running")
            return

        models = self.brain.list_models()
        active = self.brain.active_model()
        print(f"  Status : ONLINE  ({self.brain.base_url})")
        print(f"  Active : {active}")
        print(f"  Models ({len(models)}):")
        for m in models:
            marker = " ◀ active" if m == active else ""
            print(f"    - {m}{marker}")
        print()

    def _run_brain_test(self):
        print("\n  [Brain] Sending test prompt to Ollama...")
        if not self.brain.is_available():
            print("  Ollama is OFFLINE. Cannot test.")
            return
        response = self.brain.generate("Reply with exactly: BRAIN OK")
        print(f"  Model response: {response!r}")
        if "BRAIN OK" in response.upper() or response.strip():
            print("  Result: PASS — model responded\n")
        else:
            print("  Result: FAIL — empty or unexpected response\n")

    def _show_zones(self):
        from policy import APPROVED_ZONES, BLOCKED_ZONES
        print("\n  Approved zones (AUTO-eligible for create_file):")
        for z in APPROVED_ZONES:
            print(f"    + {z}")
        print("\n  Blocked zones (always BLOCK):")
        for z in BLOCKED_ZONES:
            print(f"    - {z}")
        print()
