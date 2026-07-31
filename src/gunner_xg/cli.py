"""Command line entry point. `uv run gunner-xg <command>`."""

from __future__ import annotations

import argparse
import logging
import sys

from gunner_xg import ingest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gunner-xg")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser(
        "data", help="scrape if needed, then build data/raw/shots.parquet"
    )
    p_data.add_argument(
        "--skip-scrape",
        action="store_true",
        help="rebuild the Parquet from the cached JSON only, no network",
    )
    p_data.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="seconds to wait between requests to Understat (default: 0.3)",
    )

    p_scrape = sub.add_parser("scrape", help="fetch raw match JSON only")
    p_scrape.add_argument("--delay", type=float, default=0.3)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "data":
        path = ingest.build(delay=args.delay, skip_scrape=args.skip_scrape)
        frame = ingest.load_raw_shots(path)
        print(f"\n{len(frame):,} shots -> {path}")
        print(f"seasons: {frame['season'].min()}/{frame['season'].max()}")
    elif args.command == "scrape":
        ingest.scrape(delay=args.delay)

    return 0


if __name__ == "__main__":
    sys.exit(main())
