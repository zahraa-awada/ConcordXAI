#Command-line interface:

from __future__ import annotations

import argparse

from concordxai import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="concordxai",
        description="Measure agreement between SHAP, LIME and permutation importance.",
    )
    parser.add_argument("--version", action="version", version=f"concordxai {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
