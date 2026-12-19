"""Optional CPython-only source bootstrap. Normal installations use pip."""
import os
import sys

if __name__ == '__main__':
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        os.execv(sys.executable, [sys.executable, '-ISB', __file__, *sys.argv[1:]])
    from pathlib import Path

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'src'))
    from highlight_agent.bootstrap import main

    raise SystemExit(main(source=root))
