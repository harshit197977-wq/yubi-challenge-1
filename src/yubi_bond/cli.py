"""Command-line interface for yubi_bond."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yubi_bond", description="High-precision bond pricing engine.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run portfolio pricing, parity, invariants, and benchmark.")
    run_parser.add_argument("--seed", type=int, default=20261205)
    run_parser.add_argument("--out", default="artifacts/report.json")
    run_parser.add_argument("--input", default=None)
    run_parser.add_argument("--batch-size", type=int, default=None)
    run_parser.add_argument("--repeats", type=int, default=None)
    run_parser.add_argument("--value-date", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    _ = parser.parse_args(argv)
    raise NotImplementedError("CLI execution is implemented in later phases.")
