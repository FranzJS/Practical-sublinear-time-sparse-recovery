#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLOT_SCRIPT = ROOT / "scripts/plot_recovery_summaries.py"


def main() -> None:
    for summary in ("full-support", "embedded"):
        subprocess.run(
            [sys.executable, str(PLOT_SCRIPT), "--summary", summary],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
