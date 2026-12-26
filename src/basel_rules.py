"""
Check the project against the Basel rules
=========================================
    python src/basel_rules.py          (from the repo root; needs the full files, see src/full_data.py)

Basel's chapter CRE36 lists what a bank must do before it may use its own default estimates (the
"IRB approach"). For consumer loans it asks for a one-year probability of default (PD) per group of
similar loans ("pool"), with a safety margin, tested against what really happened. This script

    1. looks at the whole loan book every January from 2008 to 2018 and counts who defaulted in the
       next twelve months: new loans and loans already being repaid, not only finished ones
    2. sets the PD per pool on 2008 to 2015 and tests it on 2016, 2017 and 2018
    3. goes through the Basel rules one by one

The model and the PDs use loans and defaults up to December 2015, before the first test year. The date of
a default is worked out from the last payment in the file, which ends in March 2019, so a payment made after
a default moves the date. The test is repeated with dates counted from the number of instalments paid,
which such a payment moves much less.

Writes docs/basel_rules.md and docs/data/basel_*.csv.
This is a learning exercise on US loans. MET is this project's own reading, not an approval.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t as student
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import full_data as full
import monitoring as m
from make_sample import need

ROOT = Path(__file__).resolve().parent.parent
DEV_YEARS, TEST_YEARS = range(2008, 2016), range(2016, 2019)
LAST_DEV_ISSUE = 2014                       # their first twelve months had passed by December 2015
PRICE, BORROWER = "With the lender's price", "Borrower facts only"

# Set by Basel
PD_FLOOR = 0.0005                           # CRE32.58
LGD_FLOOR = 0.30                            # CRE32.58, unsecured "other retail"
MIN_YEARS = 5                               # CRE36.82

# Basel leaves these to the bank. They are this project's choice, not fixed in advance: newer loans
# had already been studied in src/monitoring.py. changed_assumptions() shows what other choices give.
N_BANDS = 5                                 # score bands; with three loan ages this gives 15 pools
CONFIDENCE = 0.95
SIGNIFICANCE = 0.05                         # per pool, not corrected for the number of pools
MAX_SHARE = 0.25                            # no pool should hold more than this share of the loans
BIAS_LIMIT = m.CAL_AMBER                    # actual / predicted further than 10% from 1 is a known bias
AGES = ["First year", "Second year", "Third year or later"]

EXPECTED_SIGN = {"int_rate": 1, "dti": 1, "revol_util": 1, "pub_rec": 1,
                 "fico_range_low": -1, "annual_inc": -1, "emp_years": -1}
SMALL_COEFFICIENT = 0.05                    # per standard deviation: close to no effect

MET, PARTLY, NOT_MET, BANK = "MET", "PARTLY", "NOT MET", "NEEDS A BANK"


# ── The book, once a year ───────────────────────────────────────────────────

def yearly_book(loans: pd.DataFrame, years) -> pd.DataFrame:
    """One row per loan and January: on the book and not in default on 1 January, and whether it
    defaulted by the end of December. `loan` is the row number in `loans`."""
    rows = []
    issue, end, default = (loans[c].to_numpy(dtype=float) for c in ("issue", "end_month", "default_month"))
    for year in years:
        start = full.january(year)
        on_book = np.flatnonzero((issue < start) & (end >= start))
        rows.append(pd.DataFrame({
            "loan": on_book, "year": year,
            "age": np.minimum((start - issue[on_book]) // 12, 2).astype(int),
            "bad": (default[on_book] < start + 12).astype(int)}))        # empty default month compares as False
    return pd.concat(rows, ignore_index=True)


# ── PD per pool ─────────────────────────────────────────────────────────────

def yearly_average(rates) -> tuple[float, float, float, float]:
    """PD, conservative PD and the expected range for one new year, from one default rate per year.
    PD is the plain average of the years, so a small bad year counts as much as a large good one.
    The conservative PD covers doubt about that average; the range also covers normal swings between years."""
    r = np.asarray(rates, dtype=float)
    n, average = len(r), float(np.mean(r))
    if n < 2:
        return average, 1.0, 0.0, 1.0
    width = student.ppf(CONFIDENCE, n - 1) * np.std(r, ddof=1)
    safe, swing = width / np.sqrt(n), width * np.sqrt(1 + 1 / n)
    return (max(average, PD_FLOOR), min(max(average + safe, PD_FLOOR), 1.0),
            max(average - swing, 0.0), min(max(average + swing, PD_FLOOR), 1.0))


def pool_pd(book: pd.DataFrame) -> pd.DataFrame:
    """PD per pool from a book with columns band, age, year and bad."""
    by_year = book.groupby(["band", "age", "year"])["bad"].agg(["size", "sum", "mean"]).reset_index()
    rows = []
    for (band, age), g in by_year.groupby(["band", "age"]):
        pd_best, pd_safe, low, high = yearly_average(g["mean"])
        rows.append({"band": band, "age": age, "years": len(g), "dev_loans": int(g["size"].sum()),
                     "dev_defaults": int(g["sum"].sum()), "pd": pd_best, "conservative_pd": pd_safe,
                     "range_low": low, "range_high": high, "loan_weighted_pd": g["sum"].sum() / g["size"].sum()})
    return pd.DataFrame(rows)


def backtest(pools: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Each pool and test year: actual default rate against the PD, the conservative PD and the range."""
    actual = book.groupby(["year", "band", "age"])["bad"].agg(loans="size", defaults="sum", actual="mean").reset_index()
    out = actual.merge(pools, on=["band", "age"], how="left")
    out["p_value"] = [binomtest(int(r.defaults), int(r.loans), r.pd).pvalue for r in out.itertuples()]
    out["different"] = out["p_value"] < SIGNIFICANCE
    out["above_conservative"] = out["actual"] > out["conservative_pd"]
    out["in_range"] = out["actual"].between(out["range_low"], out["range_high"])
    return out


def yearly_totals(book: pd.DataFrame, pools: pd.DataFrame, years, tested=None) -> pd.DataFrame:
    """Whole book per year: the frozen PDs, and PDs set again every January with the years known by then.
    `tested` (one True or False per row of the book) limits the loans tested, not the loans the PDs come from."""
    checked = book if tested is None else book[tested]
    rows = []
    for year in years:
        now = checked[checked["year"] == year]
        known = pool_pd(book[book["year"] < year])
        joined = now.merge(pools, on=["band", "age"], how="left")
        rows.append({"year": year, "loans": len(now), "defaults": int(now["bad"].sum()), "actual": now["bad"].mean(),
                     "pd": joined["pd"].mean(), "conservative_pd": joined["conservative_pd"].mean(),
                     "loan_weighted_pd": joined["loan_weighted_pd"].mean(),
                     "updated_pd": now.merge(known, on=["band", "age"], how="left")["pd"].mean()})
    return pd.DataFrame(rows)


def changed_assumptions(loans: pd.DataFrame, scores, dev_score) -> pd.DataFrame:
    """The yearly result again, with one choice changed at a time: does the conclusion hold?"""
    every, short, unseen = np.ones(len(loans), bool), loans["term_months"].eq(36).to_numpy(), loans["issue_year"].gt(LAST_DEV_ISSUE).to_numpy()
    dated, policy = loans["default_month"], ~loans["old_policy"].to_numpy()
    # name, default month, score bands, loans used, loans tested
    cases = [("As reported", dated, N_BANDS, every, every), ("Default dated one month earlier", dated - 1, N_BANDS, every, every),
             ("Default dated one month later", dated + 1, N_BANDS, every, every),
             ("Default dated by the instalments paid", full.default_by_instalments(loans), N_BANDS, every, every),
             ("4 score bands", dated, 4, every, every), ("10 score bands", dated, 10, every, every),
             ("36-month loans only", dated, N_BANDS, short, every), ("Without loans outside the credit policy", dated, N_BANDS, policy, every),
             ("Tested only on loans not used to build the model", dated, N_BANDS, every, unseen)]
    rows = []
    for name, default_month, bands, keep, tested in cases:
        part = loans.loc[keep, ["issue", "end_month"]].assign(default_month=default_month[keep]).reset_index(drop=True)
        part["end_month"] = part["end_month"].where(part["default_month"].isna(), part["default_month"])
        book = yearly_book(part, [*DEV_YEARS, *TEST_YEARS])
        book["band"] = score_band(scores[keep], dev_score, bands)[book["loan"].to_numpy()]
        pools = pool_pd(book[book["year"].isin(DEV_YEARS)])
        for t in yearly_totals(book, pools, TEST_YEARS, tested[keep][book["loan"].to_numpy()]).itertuples():
            rows.append({"case": name, "year": t.year, "actual_to_pd": t.actual / t.pd,
                         "actual_to_loan_weighted_pd": t.actual / t.loan_weighted_pd,
                         "actual_to_conservative_pd": t.actual / t.conservative_pd})
    return pd.DataFrame(rows)


# ── Loss and capital ────────────────────────────────────────────────────────

def loss_given_default(loans: pd.DataFrame, end_of_file: int, wait=24) -> pd.DataFrame:
    """Share of the unpaid principal that was lost, per year of default. Only defaults at least
    `wait` months before the end of the file, so that most recoveries had time to arrive."""
    d = loans[loans["status"].isin(["Charged Off", "Default"]) & (loans["default_month"] <= end_of_file - wait)]
    owed = d["funded_amnt"] - d["total_rec_prncp"]
    d, owed = d[owed > 0], owed[owed > 0]
    lost = (1 - (d["recoveries"] - d["collection_recovery_fee"]) / owed).clip(lower=0)
    year = ((d["default_month"] - 1) // 12).astype(int).rename("default_year")
    return lost.groupby(year).agg(defaults="size", lgd="mean").reset_index()


def capital_rate(pd_, lgd):
    """Basel's capital requirement for "other retail" loans, per unit lent (CRE31, "Other retail exposures")."""
    pd_ = np.clip(np.asarray(pd_, dtype=float), PD_FLOOR, 0.9999)
    weight = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    r = 0.03 * weight + 0.16 * (1 - weight)
    return lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r)) - pd_)


def stress(current: pd.DataFrame, lgd: float, multiplier: float) -> dict:
    """Capital and expected loss of today's book, and again with every PD multiplied."""
    owed, out = current["out_prncp"].to_numpy(dtype=float), {"book_usd": float(current["out_prncp"].sum()), "multiplier": float(multiplier)}
    for name, factor in (("now", 1.0), ("stressed", multiplier)):
        p = np.minimum(current["conservative_pd"].to_numpy() * factor, 1.0)
        out[f"capital_{name}"] = float((owed * capital_rate(p, lgd)).sum() / owed.sum())
        out[f"loss_{name}"] = float((owed * p * lgd).sum() / owed.sum())
    return out


# ── The model's inputs ──────────────────────────────────────────────────────

def feature_names(model):
    return [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]


def wrong_signs(model) -> dict:
    coef = dict(zip(feature_names(model), model.named_steps["model"].coef_[0]))
    return {k: round(float(coef[k]), 3) for k, sign in EXPECTED_SIGN.items() if k in coef and coef[k] * sign < 0}


# ── Status ──────────────────────────────────────────────────────────────────

def sign_status(wrong: dict) -> str:
    if not wrong:
        return MET
    return NOT_MET if max(abs(v) for v in wrong.values()) >= SMALL_COEFFICIENT else PARTLY


def share_status(good: int, total: int) -> str:
    return MET if good == total else NOT_MET if good == 0 else PARTLY


def longest_run(years) -> int:
    """Longest unbroken run of years."""
    best = run = 0
    previous = None
    for y in sorted(set(years)):
        run = run + 1 if previous is not None and y == previous + 1 else 1
        best, previous = max(best, run), y
    return best


def by_issue_year(dev, dev_score, new: dict, scores) -> pd.DataFrame:
    """Ranking power and score shift per issue year. Every loan is judged on its first twelve months, so the years compare."""
    groups = [(f"{LAST_DEV_ISSUE} and earlier", dev, dev_score)] + [(str(y), g, scores[g.index]) for y, g in new.items()]
    rows = []
    for name, loans, s in groups:
        low, high = m.gini_interval(loans["bad_12m"], s)
        rows.append({"loans_issued": name, "loans": len(loans), "defaults_12m": int(loans["bad_12m"].sum()),
                     "gini": m.gini(loans["bad_12m"], s), "gini_low": low, "gini_high": high,
                     "gini_rate_alone": m.gini(loans["bad_12m"], loans["int_rate"]),
                     "score_psi": m.psi(pd.Series(dev_score), pd.Series(s))})
    return pd.DataFrame(rows)


# ── Measure ─────────────────────────────────────────────────────────────────

def score_band(scores, dev_score, bands=N_BANDS) -> np.ndarray:
    """0 = lowest risk. The bands hold equal numbers of development loans."""
    return np.digitize(scores, np.quantile(dev_score, np.linspace(0, 1, bands + 1)[1:-1]))


def score_in_parts(model, loans: pd.DataFrame, size=250_000) -> np.ndarray:
    return np.concatenate([m.score(model, loans.iloc[i:i + size]) for i in range(0, len(loans), size)])


def measure() -> dict:
    raw = full.load_accepted()
    quality = m.data_quality(raw)
    quality = quality[quality["column"] != "loan_status"]            # that check is for the sample of finished loans
    loans = full.add_life(raw)
    end = loans.attrs["end_of_file"]
    usable = loans["issue"].notna() & loans["term_months"].notna()
    f = {"rows": len(raw), "dropped": int((~usable).sum()), "quality": quality, "end": end,
         "status": loans["status"].astype(str).value_counts()}
    del raw
    loans = loans[usable].reset_index(drop=True)
    loans["issue_year"] = ((loans["issue"] - 1) // 12).astype(int)
    loans["bad_12m"] = (loans["default_month"] - loans["issue"] <= 12).astype(int)
    f["hardship_repaid"] = int((loans["status"].eq("Fully Paid") & loans["hardship_start_date"].notna()).sum())

    book = yearly_book(loans, [*DEV_YEARS, *TEST_YEARS])
    f["book"] = book.groupby("year")["bad"].agg(["size", "sum", "mean"])
    f["seen"] = {y: float((loans["issue_year"].to_numpy()[g["loan"]] <= LAST_DEV_ISSUE).mean())        # already used to build the model
                 for y, g in book[book["year"].isin(TEST_YEARS)].groupby("year")}
    f["dev_loan_years"] = int(book["year"].isin(DEV_YEARS).sum())
    crisis = book[book["year"] <= 2010]
    outside = pd.Series(loans["old_policy"].to_numpy()[book["loan"]], index=book.index)       # outside the lender's credit policy
    f["crisis"] = {"loan_years": len(crisis), "loans": crisis["loan"].nunique(), "defaults": int(crisis["bad"].sum()),
                   "outside": outside[crisis.index][crisis["bad"] == 1].mean()}
    f["outside"] = outside[book["bad"] == 1].groupby(book["year"]).mean()                    # share of each year's defaults
    f["written_off_late"] = int((loans["status"].eq("Charged Off") & (loans["default_month"] > end)).sum())
    default_year = (loans["default_month"] - 1) // 12
    f["missed"] = {y: int((loans["issue_year"].eq(y) & default_year.eq(y)).sum()) for y in TEST_YEARS}
    f["age"] = book.groupby(["age", "year"])["bad"].agg(["size", "sum", "mean"]).reset_index()
    f["lgd"] = loss_given_default(loans, end)

    dev = loans[loans["issue_year"] <= LAST_DEV_ISSUE]
    new = {y: loans[loans["issue_year"] == y] for y in range(LAST_DEV_ISSUE + 1, 2018)}      # twelve months seen for all
    folds = StratifiedKFold(5, shuffle=True, random_state=m.RANDOM_STATE)
    f["dev_loans"], f["dev_bad"] = len(dev), int(dev["bad_12m"].sum())
    f["rate_alone"] = {y: m.gini(g["bad_12m"], g["int_rate"]) for y, g in new.items()}
    test_book = book[book["year"].isin(TEST_YEARS)]
    f["rate_alone_book"] = {y: m.gini(g["bad"], loans["int_rate"].to_numpy()[g["loan"]]) for y, g in test_book.groupby("year")}

    inputs = {PRICE: m.NUMERIC, BORROWER: [c for c in m.NUMERIC if c not in m.LENDER_SET + ["fico_range_high"]]}
    for name, numeric in inputs.items():
        model = m.build_models(numeric)["Logistic Regression"]
        # Five-fold cross-validation, so no development loan is scored by a model that saw it.
        dev_score = cross_val_predict(model, dev[m.FEATURES], dev["bad_12m"], cv=folds, method="predict_proba")[:, 1]
        model.fit(dev[m.FEATURES], dev["bad_12m"])
        scores = score_in_parts(model, loans)
        scores[dev.index.to_numpy()] = dev_score
        band = score_band(scores, dev_score)
        sample = book.assign(band=band[book["loan"].to_numpy()])
        pools = pool_pd(sample[sample["year"].isin(DEV_YEARS)])
        tested = sample[sample["year"].isin(TEST_YEARS)]
        results = backtest(pools, tested)
        totals = yearly_totals(sample, pools, TEST_YEARS)

        joined = sample.merge(pools[["band", "age", "pd"]], on=["band", "age"], how="left")
        past = joined[joined["year"].isin(DEV_YEARS)].groupby("year").agg(actual=("bad", "mean"), expected=("pd", "mean"), defaults=("bad", "sum"))
        joined = joined[joined["year"].isin(TEST_YEARS)]
        facts = loans.loc[joined["loan"], ["term_months", "grade", "application_type"]].reset_index(drop=True)
        groups = {"Loan term": facts["term_months"].astype(int).astype(str) + " months", "Lender's grade": facts["grade"].astype(str),
                  "Age of the loan": pd.Series(np.array(AGES)[joined["age"]]), "Applicants": facts["application_type"].astype(str)}
        joined = joined.reset_index(drop=True)
        weak = pd.concat([joined.groupby(g.to_numpy()).agg(loans=("bad", "size"), defaults=("bad", "sum"), actual=("bad", "mean"), predicted=("pd", "mean"))
                          .rename_axis("group").reset_index().assign(split=split) for split, g in groups.items()], ignore_index=True)

        open_now = loans["end_month"].eq(np.inf) & (loans["out_prncp"] > 0)
        now = loans.loc[open_now, ["issue", "out_prncp", "status", "last_paid"]].assign(band=band[open_now.to_numpy()])
        now["age"] = np.minimum((end - now["issue"]) // 12, 2).astype(int)
        now = now.merge(pools[["band", "age", "conservative_pd"]], on=["band", "age"], how="left")
        f[name] = {
            "sensitivity": changed_assumptions(loans, scores, dev_score),
            "stress": stress(now, max(f["lgd"]["lgd"].max(), LGD_FLOOR), (past["actual"] / past["expected"]).max()),
            "dev_years": sample[sample["year"].isin(DEV_YEARS)].groupby(["band", "age", "year"])["bad"].agg(["size", "sum"]),
            "pools": pools, "tests": results, "totals": totals, "past": past, "weak": weak,
            "issue_years": by_issue_year(dev, dev_score, new, scores),
            "gini_dev": m.gini(dev["bad_12m"], dev_score),
            "gini_new": {y: m.gini(g["bad_12m"], scores[g.index]) for y, g in new.items()},
            "gini_book": {y: m.gini(g["bad"], scores[g["loan"]]) for y, g in test_book.groupby("year")},
            "score_psi": {y: m.psi(pd.Series(dev_score), pd.Series(scores[g.index])) for y, g in new.items()},
            "predicted_new": {y: (scores[g.index].mean(), g["bad_12m"].mean()) for y, g in new.items()},
            "wrong_signs": wrong_signs(model)}
    f["rejected"] = full.rejected_by_score()
    f["accepted_scores"] = loans.groupby(["issue_year", "fico_range_low"]).size().rename("loans").reset_index()
    return f


def main():
    parser = argparse.ArgumentParser(description="Check the project against the Basel rules")
    parser.add_argument("--out", type=Path, default=ROOT / "docs", help="output folder")
    args = parser.parse_args()
    for name in (full.ACCEPTED, full.REJECTED):
        need(full.FOLDER / name, "the download commands are at the top of src/full_data.py")
    import basel_report
    basel_report.write(measure(), args.out)


if __name__ == "__main__":
    main()
