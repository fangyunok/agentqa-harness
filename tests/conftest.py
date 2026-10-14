"""Shared test fixtures."""
import sys
from pathlib import Path

# Ensure the src/ layout is importable without an editable install
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
