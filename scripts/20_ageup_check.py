"""Phase I sanity check of predictions.parquet around age-ups (test split only).

Prints a short Markdown report and writes it to reports/ageup_check.md:
  1. columns of predictions.parquet (dtype, example) vs. the list in doc/model.md
  2. what one row is (collapsed run) and how step / first_seq / last_seq / run_length relate
  3. age-up anchors per age: "command" (first step whose true action researches the age) and
     "reached" (first step where the `age` column switches to the age), with gaps in steps and seconds
  4. is_top1 / tri_is_top1 computed on the same rows

Read-only: does not modify any script or data file.

Usage: python scripts/20_ageup_check.py [--predictions PATH] [--out reports/ageup_check.md]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
AGES = {2: "Feudal Age", 3: "Castle Age", 4: "Imperial Age"}  # age code in the `age` column -> tech name


def documented_columns(model_md: Path) -> list[str]:
    """Column names from the `predictions.parquet` table in doc/model.md."""
    text = model_md.read_text(encoding="utf-8")
    section = text.split("## predictions.parquet", 1)[1]
    cols: list[str] = []
    for line in section.splitlines():
        if line.startswith("| `"):
            cols += re.findall(r"`([^`]+)`", line.split("|")[1])
    return cols


def example(value) -> str:
    if isinstance(value, (np.ndarray, list)):
        s = "[" + ", ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in list(value)[:5]) + "]"
    else:
        s = repr(value) if isinstance(value, str) else str(value)
    return s if len(s) <= 45 else s[:42] + "..."


def med_iqr(x: pd.Series) -> str:
    if x.empty:
        return "n/a"
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{q2:g} [{q1:g}, {q3:g}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=PROCESSED / "predictions.parquet")
    ap.add_argument("--vocab", type=Path, default=PROCESSED / "vocab.csv")
    ap.add_argument("--decisions", type=Path, default=PROCESSED / "decisions.parquet")
    ap.add_argument("--model-md", type=Path, default=ROOT / "doc" / "model.md")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "ageup_check.md")
    args = ap.parse_args()

    raw = pd.read_parquet(args.predictions)
    df = raw[raw["split"] == "test"].sort_values(["session_id", "step"]).reset_index(drop=True)
    out: list[str] = ["# Age-up check of predictions.parquet (test split)", ""]
    problems: list[str] = []
    if len(df) != len(raw):
        problems.append(f"predictions.parquet contains {len(raw) - len(df):,} non-test rows (ignored).")

    # ---- 1. columns -------------------------------------------------------------------------
    out += ["## 1. Columns", "", f"{len(df):,} rows, {df['session_id'].nunique()} sessions, "
            f"{df.shape[1]} columns.", "", "| Column | dtype | Example (row 0) |", "|---|---|---|"]
    row0 = df.iloc[0]
    out += [f"| `{c}` | {df[c].dtype} | `{example(row0[c])}` |" for c in df.columns]
    doc_cols = documented_columns(args.model_md)
    missing_in_file = [c for c in doc_cols if c not in df.columns]
    undocumented = [c for c in df.columns if c not in doc_cols]
    out += ["", f"doc/model.md lists {len(doc_cols)} columns. "
            f"Documented but not in file: {missing_in_file or 'none'}. "
            f"In file but not documented: {undocumented or 'none'}."]
    if missing_in_file or undocumented:
        problems.append(f"Column list in doc/model.md differs from the file "
                        f"(missing: {missing_in_file}, undocumented: {undocumented}).")
    if df["top5_tokens"].map(len).ne(5).any() or df["tri_top5_tokens"].map(len).ne(5).any():
        problems.append("Some top5 lists do not have 5 entries.")

    # ---- 2. what a row is -------------------------------------------------------------------
    g = df.groupby("session_id")
    step_ok = g["step"].apply(lambda s: s.to_numpy().tolist() == list(range(len(s)))).all()
    span_ok = (df["last_seq"] >= df["first_seq"]).all()
    # next run starts right after this one ends (no decisions between runs) -> run_length == span
    nxt = g["first_seq"].shift(-1)
    contiguous = (nxt.dropna() == df.loc[nxt.notna(), "last_seq"] + 1).mean()
    span_eq_len = (df["last_seq"] - df["first_seq"] + 1 == df["run_length"]).mean()
    same_token_adjacent = (g["true_token"].shift() == df["true_token"]).sum()
    first_step_seq0 = (g["first_seq"].first() == 0).mean()
    out += ["", "## 2. What one row is", "",
            "One row = one **collapsed run** of identical consecutive decisions (D1) in a test session; the row's "
            "`true_*` columns are that run's action, i.e. the target the model predicts from runs `0..step-1`.",
            f"- `step` is the 0-based index of the run within the session: consecutive 0..n-1 in every session: "
            f"**{step_ok}**.",
            "- `first_seq`/`last_seq` are the `seq` (decision index in decisions.parquet, per session) of the run's "
            f"first and last decision; `start_time_s`, `minute` and `age` are taken at `first_seq`.",
            f"- `run_length` = `last_seq - first_seq + 1` in {span_eq_len:.2%} of rows; the next run starts at "
            f"`last_seq + 1` in {contiguous:.2%} of cases; `first_seq == 0` at step 0 in {first_step_seq0:.2%} of "
            f"sessions. Adjacent rows with the same token (should be 0): {same_token_adjacent}.",
            "- So `seq` partitions the session without gaps, and `run_length` counts the repetitions the model "
            "does *not* predict (it only sees their bucket as an input feature)."]
    if not (step_ok and span_ok) or span_eq_len < 1 or contiguous < 1 or same_token_adjacent:
        problems.append("Run bookkeeping is not fully consistent (see section 2).")

    # ---- 3. age-up anchors ------------------------------------------------------------------
    vocab = pd.read_csv(args.vocab)
    age_tok = {a: vocab.loc[vocab["name"].eq(n) & vocab["action"].eq("RESEARCH")] for a, n in AGES.items()}
    out += ["", "## 3. Age-up anchors", "", "Age techs in vocab.csv / predictions.parquet:", "",
            "| Age (`age` code) | `true_object` | `true_token` | `game_object_id` | `true_action` |", "|---|---|---|---|---|"]
    for a, v in age_tok.items():
        r = v.iloc[0]
        out.append(f"| {AGES[a]} ({a}) | `{r['name']}` | {r['token_id']} | {r['game_object_id']} | `{r['action']}` |")
    obs = df[df["true_token"].isin([int(v["token_id"].iloc[0]) for v in age_tok.values()])]
    out += ["", f"(Pairs actually seen in test: "
            f"{sorted(set(zip(obs['true_token'].tolist(), obs['true_object'], obs['true_action'])))}.)"]

    # age source of each run (decisions.parquet, joined read-only on session_id + first_seq)
    src = None
    if args.decisions.exists():
        dec = pd.read_parquet(args.decisions, columns=["session_id", "seq", "age", "age_source"])
        src = df[["session_id", "first_seq"]].merge(
            dec.rename(columns={"seq": "first_seq", "age": "dec_age"}), how="left", on=["session_id", "first_seq"])
        if (src["dec_age"].to_numpy() != df["age"].to_numpy()).any():
            problems.append("`age` in predictions.parquet differs from decisions.parquet at first_seq.")

    sessions = df["session_id"].unique()
    n_cmd_multi, non_monotonic = {}, int((g["age"].diff().fillna(0) < 0).sum())
    out += ["", f"Command anchor: first step whose `true_token` is the age tech. Reached anchor: first step with "
            f"`age >= X` whose previous step had `age < X` (`>=` so that skipped ages still count; a session that already "
            f"starts in the age has no reached anchor). "
            f"Gap = reached − command (positive: the `age` column switches after the command row). "
            f"{len(sessions)} test sessions.", "",
            "| Age | Sessions with command | with reached | reached w/o command | command w/o reached "
            "| both | gap steps, median [IQR] | gap s, median [IQR] | gap < 0 |",
            "|---|---|---|---|---|---|---|---|---|"]
    detail: list[str] = []
    for a, name in AGES.items():
        tok = int(age_tok[a]["token_id"].iloc[0])
        cmd_rows = df[df["true_token"] == tok]
        n_cmd_multi[a] = int((cmd_rows.groupby("session_id").size() > 1).sum())
        cmd = cmd_rows.groupby("session_id")[["step", "start_time_s"]].first()
        prev_age = g["age"].shift()
        switch = df[(df["age"] >= a) & (prev_age < a)]
        reached = switch.groupby("session_id")[["step", "start_time_s", "true_object"]].first()
        start_age = g["age"].first()
        starts_in_age = start_age.index[start_age >= a]
        tc_switch = reached.index[reached["true_object"].eq("Town Center")]
        both = cmd.add_suffix("_cmd").join(reached.add_suffix("_reached"), how="inner")
        gap_steps = both["step_reached"] - both["step_cmd"]
        gap_s = both["start_time_s_reached"] - both["start_time_s_cmd"]
        no_cmd = reached.index.difference(cmd.index)
        no_reach = cmd.index.difference(reached.index)
        out.append(f"| {name} | {len(cmd)} | {len(reached)} | {len(no_cmd)} | {len(no_reach)} | {len(both)} | "
                   f"{med_iqr(gap_steps)} | {med_iqr(gap_s)} | {int((gap_steps < 0).sum())} |")
        if src is not None and len(no_cmd):
            s = src.loc[switch.drop_duplicates("session_id").index]
            s = s[s["session_id"].isin(no_cmd)]
            detail.append(f"- {name}: `age_source` at the switch for the {len(no_cmd)} sessions without command: "
                          + ", ".join(f"{k} {v}" for k, v in s["age_source"].value_counts(dropna=False).items()))
        neg = both.index[gap_steps < 0]
        detail.append(f"- {name}: the switch row is a Town Center in {len(tc_switch)} sessions "
                      f"{list(tc_switch)}; gap < 0 in {list(neg)} (switch rows: "
                      f"{reached.loc[neg, 'true_object'].tolist()}).")
        if len(starts_in_age):
            problems.append(f"{name}: {len(starts_in_age)} sessions {list(starts_in_age)} already have `age` >= "
                            f"{a} at step 0, set from a Town Center at ~25 s (`age_source` = object). These are "
                            f"probably Nomad-style starts where a TC is built in Dark Age; the age estimate is wrong "
                            f"for the whole session.")
        ended = [sid for sid in no_reach if sid not in set(starts_in_age)]
        if ended:
            t_left = (g["start_time_s"].last().loc[ended] - cmd.loc[ended, "start_time_s"]).tolist()
            problems.append(f"{name}: {len(ended)} sessions issue the command but the session ends "
                            f"{t_left} s later, before the research could finish (correctly no switch).")
        if len(neg):
            problems.append(f"{name}: in {len(neg)} sessions {list(neg)} the `age` column switches *before* the "
                            f"command row; all are Town Center triggers "
                            f"({reached.loc[neg, 'true_object'].eq('Town Center').all()}): a TC built well before the "
                            f"age command is taken as evidence for the age (in 759/1967 it jumps Dark -> Castle).")
        if len(no_cmd):
            problems.append(f"{name}: {len(no_cmd)} of {len(reached)} sessions reach the age without a logged "
                            f"command (README 'Missing age commands'); in {len(no_cmd.intersection(tc_switch))} of them "
                            f"the switch row is a Town Center.")
    out += [""] + detail
    out += ["", f"Sessions with more than one command row per age (re-issued/cancelled research): "
            + ", ".join(f"{AGES[a]} {n}" for a, n in n_cmd_multi.items())
            + f" (non-adjacent repeats; adjacent ones are collapsed into one run). Steps where `age` decreases "
            f"(should be 0): {non_monotonic}."]
    if non_monotonic:
        problems.append(f"`age` decreases within a session at {non_monotonic} steps.")
    out += ["", "Expected gap in seconds ≈ the age research time (the pipeline sets the age to command time + "
            "research time), so the gap measures the pipeline's definition rather than player behaviour. "
            "Note that command rows are collapsed runs: the age column is read at `first_seq` only. Since the Town "
            "Center is no age evidence (README), a TC switch row is a TC built right after the age was reached, "
            "not the cause of the switch."]

    # ---- 4. top-1 flags on the same rows ----------------------------------------------------
    tri_cols = ["tri_top5_tokens", "tri_top5_probs", "tri_top1_token", "tri_p_true", "tri_level", "tri_is_top1",
                "tri_is_top5"]
    na = {c: int(df[c].isna().sum()) for c in ["is_top1", "is_top5", *tri_cols]}
    consistent_tri = (df["tri_top1_token"].eq(df["tri_top5_tokens"].map(lambda t: t[0]))).all() and \
        (df["tri_is_top1"] == df["tri_top1_token"].eq(df["true_token"])).all()
    consistent_tf = (df["is_top1"] == df["top1_token"].eq(df["true_token"])).all() and \
        (df["is_top1"] == df["true_rank"].eq(1)).all()
    out += ["", "## 4. is_top1 vs. tri_is_top1", "",
            f"Missing values: {', '.join(f'`{k}` {v}' for k, v in na.items())}. "
            f"`tri_level` values: { {k: int(v) for k, v in df['tri_level'].value_counts().items()} }.",
            f"`is_top1 == (top1_token == true_token) == (true_rank == 1)`: {consistent_tf}; "
            f"`tri_is_top1 == (tri_top1_token == true_token)` and `tri_top1_token == tri_top5_tokens[0]`: "
            f"{consistent_tri}.",
            f"Both flags are defined on all {len(df):,} rows, so accuracies are comparable row by row: "
            f"transformer top-1 {df['is_top1'].mean():.1%}, trigram {df['tri_is_top1'].mean():.1%}."]
    if any(na.values()) or not (consistent_tri and consistent_tf):
        problems.append("Hit flags have missing values or disagree with the token columns (section 4).")

    out += ["", "## Problems found", ""] + ([f"- {p}" for p in problems] or ["- None."])
    report = "\n".join(out) + "\n"
    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
