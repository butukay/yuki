"""Module entrypoint for `python -m yuki`."""

import sys

from yuki.cli import main


if __name__ == "__main__":
    sys.exit(main())
