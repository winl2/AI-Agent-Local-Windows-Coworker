"""
conftest.py — Adds the project root to sys.path so tests can import
brain/, agent/, config/ without installing them as packages.

Works with both pytest and `python -m unittest discover`.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
