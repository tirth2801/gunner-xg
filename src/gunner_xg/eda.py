"""Conversion rates, sliced.

Exploratory data analysis has a bad reputation as the bit you do before the real
work. It is actually where you find out whether the data can answer your question at
all, and - more usefully here - it tells you which features are worth engineering
before you spend a PR engineering them.

Every table in this module is the same computation: take a group of shots, count how
many went in, divide. What changes is the grouping. If a slice moves the conversion
rate a long way from the 9.93% average, the column you sliced on carries signal and
a model can use it. If a slice barely moves it, the column is decoration.

The aggregation lives here rather than in the notebook because the numbers end up in
a lesson, and SPEC rule 6 says a lesson number has to be reproducible by running code
in this repo. The notebook is free to explore on top of it.
"""

from __future__ import annotations

import pandas as pd


def overview(frame: pd.DataFrame) -> dict[str, float]:
    """The headline numbers: how many shots, how many goals, what fraction."""
    goals = int(frame["is_goal"].sum())
    return {
        "shots": len(frame),
        "goals": goals,
        "conversion_rate": goals / len(frame),
        "first_season": int(frame["season"].min()),
        "last_season": int(frame["season"].max()),
    }


def conversion_by(frame: pd.DataFrame, column: str, sort: str = "shots") -> pd.DataFrame:
    """Shots, goals and conversion rate for each value of `column`.

    `sort="shots"` puts the common cases first, which is the honest reading order:
    a 40% conversion rate off 12 shots is a rounding artifact, not a finding, and
    seeing the sample size in the same glance as the rate makes that hard to forget.
    Pass `sort="rate"` to rank instead, or `sort="key"` to keep the natural order
    of the column itself (what you want for seasons).
    """
    grouped = frame.groupby(column, observed=True)["is_goal"]
    table = pd.DataFrame(
        {
            "shots": grouped.size(),
            "goals": grouped.sum().astype(int),
        }
    )
    table["conversion_rate"] = table["goals"] / table["shots"]

    # How far this slice sits from the overall average - the column that actually
    # answers "is this worth turning into a feature?"
    table["vs_overall"] = table["conversion_rate"] - frame["is_goal"].mean()

    orderings = {
        "shots": ("shots", False),
        "rate": ("conversion_rate", False),
        "key": (None, True),
    }
    by, ascending = orderings[sort]
    return (
        table.sort_index() if by is None else table.sort_values(by, ascending=ascending)
    )


def format_table(table: pd.DataFrame, label: str) -> str:
    """One conversion table as fixed-width text, for the CLI and for a lesson."""
    lines = [
        f"{label}",
        f"{'':<18}{'shots':>9}{'goals':>8}{'conv':>9}{'vs avg':>9}",
    ]
    for key, row in table.iterrows():
        lines.append(
            f"{str(key):<18}{int(row['shots']):>9,}{int(row['goals']):>8,}"
            f"{row['conversion_rate'] * 100:>8.2f}%"
            f"{row['vs_overall'] * 100:>+8.2f}%"
        )
    return "\n".join(lines)
