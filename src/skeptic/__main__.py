"""Allow `python -m skeptic` as well as `python -m skeptic.cli`."""

from skeptic.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
