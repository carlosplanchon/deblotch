"""Allow ``python -m deblotch`` to behave like the console command."""

from deblotch.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
