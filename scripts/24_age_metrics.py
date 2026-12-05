"""Sanity metrics for the age estimate (`session_age` / the `age` column), per split.

Reproduces the before/after numbers of the Town Center fix in README "Database decisions":
  - sessions not in the Dark Age at their first decision
  - sessions whose age switches more than the research time before the age command
  - sessions that skip an age between two consecutive decisions
All sessions of decisions.parquet are counted (flagged sessions included). Read-only.

Usage: python scripts/24_age_metrics.py [--db PATH] [--decisions PATH] [--split PATH]
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
AGE_TECHS = {2: "Feudal Age", 3: "Castle Age", 4: "Imperial Age"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=PROCESSED / "aoe2.db", help="needs session_age and game_object")
    ap.add_argument("--decisions", type=Path, default=PROCESSED / "decisions.parquet")
    ap.add_argument("--split", type=Path, default=PROCESSED / "split.csv")
    args = ap.parse_args()

    dec = pd.read_parquet(args.decisions, columns=["session_id", "match_id", "seq", "age"])
    dec = dec.sort_values(["session_id", "seq"])
    match_split = pd.read_csv(args.split).set_index("match_id")["split"]
    split = dec.groupby("session_id")["match_id"].first().map(match_split)
    first_age = dec.groupby("session_id")["age"].first()
    skips = dec.groupby("session_id")["age"].diff().gt(1).groupby(dec["session_id"]).any()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    times = dict(con.execute("SELECT name, time FROM game_object WHERE type = 'TECHNOLOGY' AND name IN (?, ?, ?)",
                             tuple(AGE_TECHS.values())))
    research = {age: times[name] for age, name in AGE_TECHS.items()}
    sa = pd.read_sql("SELECT session_id, age, reached_s, command_s FROM session_age "
                     "WHERE age > 1 AND command_s IS NOT NULL", con)
    con.close()
    sa = sa[sa["session_id"].isin(split.index)]
    early = sa[sa["command_s"] - sa["reached_s"] > sa["age"].map(research)]

    out = pd.DataFrame({
        "sessions": split.value_counts(),
        "not Dark at first decision": split[first_age.index[first_age > 1]].value_counts(),
        "switch > research time before command": split[early["session_id"].unique()].value_counts(),
        "skips an age": split[skips.index[skips]].value_counts(),
    }).reindex(["train", "val", "test"]).fillna(0).astype(int)
    out.loc["all"] = out.sum()
    out.index.name = "split"
    print(out.to_string())
    print(f"\nEarly switches by age: {early.groupby('age').size().to_dict() or 'none'}; "
          f"research times used: {research}")


if __name__ == "__main__":
    main()
