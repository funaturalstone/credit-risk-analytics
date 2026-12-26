"""
Read the full Lending Club files
================================
The 80,000-loan sample holds finished loans only. The full public files also hold loans that are
still being repaid, late loans and rejected applications, which the Basel check needs.

Download both files from Kaggle (no account needed, licence CC0) into data/full/. From the repo root:

    B=https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club
    curl -L --create-dirs -o data/full/accepted_2007_to_2018Q4.csv.gz $B/accepted_2007_to_2018Q4.csv.gz     # 393 MB
    curl -L --create-dirs -o data/full/rejected_2007_to_2018Q4.csv.gz $B/rejected_2007_to_2018Q4.csv.gz     # 255 MB

Months are whole numbers (year x 12 + month), so subtracting two gives a number of months.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import monitoring as m

FOLDER = Path(__file__).resolve().parent.parent / "data" / "full"
ACCEPTED, REJECTED = "accepted_2007_to_2018Q4.csv.gz", "rejected_2007_to_2018Q4.csv.gz"

EXTRA = ["total_rec_prncp", "recoveries", "collection_recovery_fee", "out_prncp", "hardship_start_date",
         "application_type", "annual_inc_joint", "dti_joint"]
TEXT = ["term", "grade", "emp_length", "home_ownership", "issue_d", "loan_status", "purpose",
        "last_pymnt_d", "hardship_start_date", "application_type"]
OLD_POLICY = "Does not meet the credit policy. Status:"      # early loans carry this in front of the status

MONTHS_TO_90_DAYS = 4        # last payment in month k, next one due in k+1, more than 90 days late in k+4


def month_number(text: pd.Series) -> pd.Series:
    """'Dec-2015' as year x 12 + month. Empty stays empty."""
    dates = pd.to_datetime(text.astype(object), format="%b-%Y", errors="coerce")
    return dates.dt.year * 12 + dates.dt.month


def month_name(number) -> str:
    year, month = divmod(int(number) - 1, 12)
    return f"{year}-{month + 1:02d}"


def january(year: int) -> int:
    return year * 12 + 1


def saved_copy(copy: Path, source: Path, columns):
    """The smaller copy kept next to a file, or None if it is missing, older than the file or has other columns."""
    if copy.exists() and copy.stat().st_mtime > source.stat().st_mtime:
        table = pd.read_pickle(copy)
        if set(table.columns) == set(columns):
            return table
    return None


def save_copy(table: pd.DataFrame, copy: Path):
    """Under a temporary name first, so a run that stops half way leaves no broken copy."""
    unfinished = copy.with_suffix(".tmp.pkl")
    table.to_pickle(unfinished)
    unfinished.replace(copy)


def load_accepted(path=FOLDER / ACCEPTED) -> pd.DataFrame:
    """The columns this project uses. A smaller copy is kept next to the file, so the second run is fast."""
    path, columns = Path(path), m.RAW_COLUMNS + EXTRA
    copy = path.with_name("accepted_columns.pkl")
    saved = saved_copy(copy, path, columns)
    if saved is not None:
        return saved
    parts = pd.read_csv(path, usecols=columns, chunksize=250_000, low_memory=False,
                        dtype={"id": str, **{c: str for c in TEXT}})
    raw = pd.concat([p[p["loan_amnt"].notna()] for p in parts], ignore_index=True)     # drops the total lines between years
    for c in TEXT:
        raw[c] = raw[c].astype("category")
    save_copy(raw, copy)
    return raw


def add_life(raw: pd.DataFrame) -> pd.DataFrame:
    """Add when each loan started, ended and defaulted. Default = more than 90 days late, estimated
    from the last payment, because the file has no month-by-month payment history. So a loan that
    was over 90 days late and then recovered looks like a good loan."""
    df = raw.copy()
    status = df["loan_status"].astype(str).str.replace(OLD_POLICY, "", regex=False)
    df["old_policy"] = df["loan_status"].astype(str).str.startswith(OLD_POLICY)
    df["status"] = status.astype("category")
    df["issue"] = month_number(df["issue_d"])
    last = month_number(df["last_pymnt_d"])
    df["last_paid"] = last.fillna(df["issue"]).clip(lower=df["issue"])
    end_of_file = int(last.max())
    ninety_days = df["last_paid"] + MONTHS_TO_90_DAYS
    # Charged off or in default: always counted. Still "late": only once 90 days have passed.
    bad = status.isin(["Charged Off", "Default"]) | (status.str.startswith("Late") & (ninety_days <= end_of_file))
    df["default_month"] = ninety_days.where(bad)
    df["end_month"] = df["default_month"].where(bad, df["last_paid"].where(status == "Fully Paid", np.inf))
    df["term_months"] = df["term"].astype(str).str.strip().map(m.TERMS)
    df["emp_years"] = df["emp_length"].astype(object).map(m.EMP_YEARS).astype(float)
    joint = df["application_type"].astype(str) == "Joint App"            # two borrowers: use their joint figures
    for c in ("annual_inc", "dti"):
        df[c] = df[c].where(~joint | df[f"{c}_joint"].isna(), df[f"{c}_joint"])
    df["purpose"], df["home_ownership"] = df["purpose"].astype(str), df["home_ownership"].astype(str)
    df.attrs["end_of_file"] = end_of_file
    return df


def default_by_instalments(loans: pd.DataFrame) -> pd.Series:
    """Default month counted from the number of full instalments paid, as if they were paid on time and then
    stopped. One late payment moves this date by one month, not by the whole gap before it. It still uses the
    total paid by the end of the file. Never later than `default_month`."""
    paid = np.floor((loans["total_pymnt"] - loans["recoveries"]).clip(lower=0) / loans["installment"] + 0.05)   # 0.05 for rounding
    return np.minimum(loans["default_month"], loans["issue"] + paid + MONTHS_TO_90_DAYS)


def rejected_by_score(path=FOLDER / REJECTED) -> pd.DataFrame:
    """Rejected applications counted by month and credit score."""
    path = Path(path)
    copy = path.with_name("rejected_by_score.pkl")
    saved = saved_copy(copy, path, ["month", "Risk_Score", "applications"])
    if saved is not None:
        return saved
    counts = []
    for part in pd.read_csv(path, usecols=["Application Date", "Risk_Score"], chunksize=2_000_000,
                            dtype={"Application Date": str}):
        counts.append(part.assign(month=part["Application Date"].str[:7]).groupby(["month", "Risk_Score"], dropna=False).size())
    table = pd.concat(counts).groupby(level=[0, 1], dropna=False).sum().rename("applications").reset_index()
    save_copy(table, copy)
    return table
