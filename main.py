"""
main.py — Entry point for the Local AI Agent.

Usage
-----
    python main.py                        # interactive REPL (default: auto mode)
    python main.py --mode confirm         # prompt before every action
    python main.py --model llama3.2       # override the active model
    python main.py --config my/settings.json

    python main.py ask "why is my code failing?"   # single-shot ask, then exit

Environment variables
---------------------
    OLLAMA_HOST     Override Ollama URL    (default: http://localhost:11434)
    OLLAMA_TIMEOUT  HTTP timeout in secs  (default: 30)
"""

import sys
import os
import argparse
from pathlib import Path

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path so all packages are importable
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.controller import AgentController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Local AI Agent powered by Ollama (fully local, no cloud)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Interactive commands (inside the REPL):
  ask <question>    Send a question to the AI model
  brain status      Show Ollama info and GPU note
  brain test        Ping the active model
  status            Show current mode and model
  history           Show conversation history
  help              Show all commands
  exit              Quit

Single-shot example:
  python main.py ask "explain list comprehensions in Python"
        """,
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["auto", "confirm", "plan", "dry"],
        default="auto",
        help="Execution mode (default: auto)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the active model (e.g. llama3.2, mistral)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to settings JSON file (default: config/settings.json)",
    )
    parser.add_argument(
        "ask_args",
        nargs=argparse.REMAINDER,
        help="Optional: ask <prompt> — run a single question and exit",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    # Build controller
    ctrl = AgentController(settings_path=args.config)
    ctrl.settings["agent_mode"] = args.mode

    # Apply model override from CLI
    if args.model:
        ctrl.set_active_model(args.model)

    # Apply model override from environment
    env_model = os.environ.get("OLLAMA_MODEL")
    if env_model and not args.model:
        ctrl.set_active_model(env_model)

    # Single-shot mode: python main.py ask "..."
    if args.ask_args:
        # args.ask_args might be ["ask", "why", "is", "my", "code", "failing"]
        # or just ["why", "is", "my", "code", "failing"] if 'ask' is first word
        tokens = args.ask_args
        if tokens and tokens[0].lower() == "ask":
            tokens = tokens[1:]
        prompt = " ".join(tokens).strip()
        if prompt:
            _, output = ctrl.handle(f"ask {prompt}")
            print(output)
            return
        else:
            parser.print_help()
            return

    # Interactive REPL
    ctrl.run()


if __name__ == "__main__":
    main()
