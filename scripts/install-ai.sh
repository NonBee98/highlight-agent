#!/usr/bin/env bash
# Backwards-compatible entry point. Use the same locked runtime as the GUI.
set -euo pipefail
python=${PYTHON:-python3.12}
if [[ -z ${PYTHON:-} ]] && ! command -v python3.12 >/dev/null; then python=python3; fi
exec "$python" -IB - "${BASH_SOURCE[0]}" "$@" <<'PY'
from pathlib import Path
import sys

if sys.version_info[:2] < (3, 12):
    raise SystemExit('需要 Python 3.12 或更高版本，可用 PYTHON 指定解释器路径。')
sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True).parents[1] / 'src'))
from highlight_agent.bootstrap import main

raise SystemExit(main(sys.argv[2:]))
PY