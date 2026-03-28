"""
memory.py — In-session memory and persistent action logging.
"""

import json
import os
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")


class Memory:
    def __init__(self):
        self.session: list[dict] = []

    def add(self, role: str, content: str):
        self.session.append({"role": role, "content": content, "ts": datetime.now().isoformat()})

    def history(self) -> list[dict]:
        return self.session

    def clear(self):
        self.session = []


class Logger:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(LOG_DIR, f"session_{ts}.jsonl")

    def log(self, event: str, detail: dict | str = ""):
        entry = {
            "ts": datetime.now().isoformat(),
            "event": event,
            "detail": detail,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def summary(self) -> list[dict]:
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
