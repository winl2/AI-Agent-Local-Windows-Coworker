# agent_core — import shim pointing to agent-core/
# This allows `import agent_core.X` while the source lives in `agent-core/`
import importlib
import sys
import os

_base = os.path.join(os.path.dirname(__file__), "..", "agent-core")
sys.path.insert(0, os.path.abspath(_base))
