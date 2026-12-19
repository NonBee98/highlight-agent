"""Compatibility entry for the source installer; implementation ships in the wheel."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    from highlight_agent.ai_bundle import install, prepare
finally:
    sys.path.pop(0)

__all__ = ['install', 'prepare']
