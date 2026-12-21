"""Allow `python -m kognos`."""

from kognos.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
