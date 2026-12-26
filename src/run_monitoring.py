"""
Run the whole monitoring report with one command
================================================
    python src/run_monitoring.py            (from the repo root, well under a minute)

Steps: check the data -> train on loans issued up to 2014 that ran their full term -> freeze the models ->
measure them on loans issued 2015-2018 -> save tables, dashboard and summary.

Writes
    docs/data/monitoring_*.csv              every table
    docs/monitoring_dashboard.html / .png   charts
    docs/monitoring_summary.md              one-page summary, numbers filled in by code
    docs/powerbi/monitoring_powerbi.xlsx    the same tables, ready for Power BI
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import monitoring as m
from make_sample import need
from monitoring_report import full_file_tables, save_dashboard, save_powerbi_workbook, write_summary

DEV_END = 2014                       # last issue year the models learn from
ROOT = Path(__file__).resolve().parent.parent


def build_tables(csv_path) -> dict:
    raw = m.load_raw(csv_path)
    loans = m.prepare(raw)

    # Development sample: 80% to train, 20% kept aside as the benchmark. The models learn
    # only from loans that ran their full term: younger ones are in the file because they ended early.
    development = loans[loans["year"] <= DEV_END]
    train_all, holdout = train_test_split(development, test_size=0.20, stratify=development["target"],
                                          random_state=m.RANDOM_STATE)
    train = train_all[train_all["mature"]]

    pd_columns = {}
    for name, model in m.build_models().items():
        model.fit(train[m.FEATURES], train["target"])
        pd_columns[name] = f"pd_{name}"
        loans[pd_columns[name]] = m.score(model, loans)      # the frozen model scores every loan

    benchmark, monitored = loans.loc[holdout.index], loans[loans["year"] > DEV_END]
    fair = m.fair_sample(monitored)
    split = "2015-07-01"
    first_half = fair["issue_date"] < split
    return {
        "data_quality": m.data_quality(raw),
        "missing_by_year": m.missing_by_year(loans),
        "performance_year": m.performance_table(benchmark, monitored, pd_columns, "year"),
        "performance_quarter": m.performance_table(benchmark, monitored, pd_columns, "quarter"),
        "feature_psi": m.feature_psi_table(loans[loans["year"] <= DEV_END], monitored),
        "like_for_like": m.like_for_like(benchmark, monitored, pd_columns),
        "recalibration": m.recalibration_test(fair[first_half], fair[~first_half], pd_columns),
        "recalibration_bands": m.recalibration_bands(fair[first_half], fair[~first_half], pd_columns),
        "recalibration_check": m.recalibration_sensitivity(loans.loc[train_all.index], monitored,
                                                           m.snapshot_month(loans["last_payment_date"]), split),
        "pricing_check": m.pricing_check(loans.loc[train.index], benchmark, monitored, pd_columns),
        "retraining": m.retraining_test(loans.loc[train.index], fair[first_half], fair[~first_half], pd_columns, split),
    }


def main():
    parser = argparse.ArgumentParser(description="Build the credit risk monitoring report")
    parser.add_argument("csv", nargs="?", default=ROOT / "data" / "lending_club_80k.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "docs", help="output folder")
    args = parser.parse_args()
    need(args.csv)

    start = time.time()
    tables = build_tables(args.csv)
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / "data" / f"monitoring_{name}.csv", index=False)
        print(f"[OK] monitoring_{name}.csv ({len(table)} rows)")

    save_dashboard(tables, args.out)
    save_powerbi_workbook(tables | full_file_tables(ROOT / "docs" / "data"), args.out / "powerbi")
    write_summary(tables, args.out / "monitoring_summary.md")
    print(f"Done in {time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
