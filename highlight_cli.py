"""Compatibility launcher for python highlight_cli.py in a source checkout."""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    try:
        from highlight_agent.entrypoints import cli
    finally:
        sys.path.pop(0)
    raise SystemExit(cli())