"""
Build the 80,000-loan sample from the public Lending Club file
==============================================================
Every loan in the sample is in the full public file. The sample itself is too large for GitHub, so the
repo keeps only its loan ids (data/sample/lending_club_80k_ids.csv), in their original order, and this
script picks those loans out of the full file again.

First download the full file (393 MB, no account needed, licence CC0). From the repo root:

    B=https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club
    curl -L --create-dirs -o data/full/accepted_2007_to_2018Q4.csv.gz $B/accepted_2007_to_2018Q4.csv.gz
    python src/make_sample.py                  # writes data/lending_club_80k.csv

The sample was first saved from Excel, so dates are Excel day numbers (Aug-2014 is 41852) and whole
numbers have no decimals (660, not 660.0; SQLite groups the credit scores differently otherwise).
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "full" / "accepted_2007_to_2018Q4.csv.gz"
IDS = ROOT / "data" / "sample" / "lending_club_80k_ids.csv"
SAMPLE = ROOT / "data" / "lending_club_80k.csv"

DATES = ["issue_d", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d", "last_credit_pull_d",
         "sec_app_earliest_cr_line", "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
         "debt_settlement_flag_date", "settlement_date"]
FREE_TEXT = ["emp_title", "desc", "title", "url"]


def excel_days(text: pd.Series) -> pd.Series:
    """'Aug-2014' as Excel's day number for the first of that month. Empty stays empty."""
    dates = pd.to_datetime(text.astype(object), format="%b-%Y", errors="coerce")
    return (dates - pd.Timestamp("1899-12-30")).dt.days.astype("Int64")


def pick_loans(parts, ids: pd.Series) -> pd.DataFrame:
    """The loans with these ids, in the order of `ids`. Stops if one is missing or appears twice."""
    wanted = set(ids)
    found = pd.concat([p[p["id"].isin(wanted)] for p in parts], ignore_index=True)
    if len(found) != len(ids) or found["id"].nunique() != len(ids):
        raise SystemExit(f"Expected {len(ids):,} loans, found {found['id'].nunique():,} in {len(found):,} rows. "
                         "Is the full file complete?")
    found = found.set_index("id").loc[ids].reset_index()
    for c in DATES:
        found[c] = excel_days(found[c])
    for c in found.columns.difference(DATES + FREE_TEXT):
        found[c] = found[c].str.replace(r"\.0$", "", regex=True)
    return found


def need(path, how="see Data in README.md"):
    """Stop with a clear message when a data file is missing. The data are too large for the repo."""
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing: {how}.")


def main():
    need(FULL, "the download command is at the top of src/make_sample.py")
    if SAMPLE.exists():
        raise SystemExit(f"{SAMPLE.relative_to(ROOT)} is already there. Move it away first to build it again.")
    ids = pd.read_csv(IDS, dtype=str)["id"]
    sample = pick_loans(pd.read_csv(FULL, dtype=str, chunksize=250_000), ids)
    sample.to_csv(SAMPLE, index=False)
    print(f"Wrote {len(sample):,} loans to {SAMPLE.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
