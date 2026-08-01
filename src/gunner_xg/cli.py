"""Command line entry point. `uv run gunner-xg <command>`."""

from __future__ import annotations

import argparse
import logging
import sys

from gunner_xg import baseline, dataset, eda, ingest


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

    sub.add_parser("eda", help="conversion rates by situation, body part and season")
    sub.add_parser("baseline", help="fit and score the base-rate baseline")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "data":
        path = ingest.build(delay=args.delay, skip_scrape=args.skip_scrape)
        frame = ingest.load_raw_shots(path)
        print(f"\n{len(frame):,} shots -> {path}")
        print(f"seasons: {frame['season'].min()}/{frame['season'].max()}")
    elif args.command == "scrape":
        ingest.scrape(delay=args.delay)
    elif args.command == "eda":
        population = dataset.load()
        counts = eda.overview(population)
        print(
            f"{counts['shots']:,} shots, {counts['goals']:,} goals, "
            f"{counts['conversion_rate'] * 100:.3f}% conversion "
            f"({counts['first_season']}/{counts['first_season'] % 100 + 1} to "
            f"{counts['last_season']}/{counts['last_season'] % 100 + 1}, "
            "penalties and own goals excluded)"
        )

        # Relationship tables run on train + validation only. They are the evidence
        # PR 3 picks features from, and choosing features by looking at the test
        # seasons is rule 3 leaking in sideways. See `dataset.explorable`.
        frame = dataset.explorable(population)
        visible = eda.overview(frame)
        print(
            f"tables below cover the {visible['shots']:,} shots up to "
            f"{dataset.VALIDATION_SEASON}/{dataset.VALIDATION_SEASON % 100 + 1} "
            f"({visible['conversion_rate'] * 100:.3f}% conversion); "
            f"{dataset.TEST_FIRST_SEASON}/{dataset.TEST_FIRST_SEASON % 100 + 1} "
            "onward is sealed\n"
        )
        for column, sort in (
            ("situation", "shots"),
            ("body_part", "shots"),
            ("season", "key"),
        ):
            print(eda.format_table(eda.conversion_by(frame, column, sort=sort), column))
            print()
    elif args.command == "baseline":
        print(baseline.format_report(baseline.evaluate()))

    return 0


if __name__ == "__main__":
    sys.exit(main())
