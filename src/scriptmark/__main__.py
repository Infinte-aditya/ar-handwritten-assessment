"""``python -m scriptmark`` entry point."""

from __future__ import annotations

import sys

from scriptmark.cli import main

if __name__ == "__main__":
    sys.exit(main())
