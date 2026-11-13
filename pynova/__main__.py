"""Branded CLI entry point for PyNova; engine remains autokernel-compatible."""

from autokernel.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
