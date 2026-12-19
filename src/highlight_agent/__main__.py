"""Start the local editor with python -m highlight_agent."""
from .entrypoints import gui

if __name__ == "__main__":
    raise SystemExit(gui())