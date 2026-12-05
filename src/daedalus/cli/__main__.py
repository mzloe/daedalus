"""Allow invoking the Daedalus CLI via `python -m daedalus.cli`."""

from daedalus.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
