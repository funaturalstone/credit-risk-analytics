"""
Credit risk model monitoring: building blocks
=============================================
Small functions used by src/run_monitoring.py. Each one does a single job, so it
can be tested on its own (see tests/test_monitoring.py).

Positive class: 1 = Charged Off (default), 0 = Fully Paid.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Same features as the original model (src/credit_risk_pipeline.py)
NUMERIC = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti",
           "fico_range_low", "fico_range_high", "open_acc", "pub_rec",
           "revol_util", "mort_acc", "term_months", "emp_years"]
CATEGORICAL = ["purpose", "home_ownership"]
LENDER_SET = ["int_rate", "installment"]         # decided by the lender, not facts about the borrower
FEATURES = NUMERIC + CATEGORICAL

EMP_YEARS = {"< 1 year": 0, "1 year": 1, "10+ years": 10,
             **{f"{n} years": n for n in range(2, 10)}}
TERMS = {"36 months": 36, "60 months": 60}

RAW_COLUMNS = ["id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
               "grade", "emp_length", "home_ownership", "annual_inc", "issue_d",
               "loan_status", "purpose", "dti", "fico_range_low", "fico_range_high",
               "open_acc", "pub_rec", "revol_util", "mort_acc", "total_pymnt",
               "last_pymnt_d"]

# Traffic-light limits. PSI 0.10 / 0.25 is the usual industry rule of thumb.
# The Gini and calibration limits are this project's own choice, not a regulatory standard.
PSI_AMBER, PSI_RED = 0.10, 0.25
GINI_DROP_AMBER, GINI_DROP_RED = 0.10, 0.20      # relative drop from the benchmark
CAL_AMBER, CAL_RED = 0.10, 0.25                  # actual / predicted bad rate, distance from 1
MIN_DEFAULTS = 100                               # fewer defaults than this: too noisy for a Gini status

# Borrowers may pay late, so a loan counts as fully observed only this many months
# after its last due month. In the 2012-2014 loans, 99.4% had ended by then.
MATURITY_BUFFER = 2


# ── Load ────────────────────────────────────────────────────────────────────

def excel_date(s: pd.Series) -> pd.Series:
    """The CSV stores dates as Excel day numbers (41852 = 1 Aug 2014)."""
    return pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="D", origin="1899-12-30")


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=RAW_COLUMNS)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Add the target, dates and numeric versions of text columns. Drops loans that are
    not finished, or whose term or issue date cannot be read (data_quality counts them)."""
    usable = (raw["loan_status"].isin(["Fully Paid", "Charged Off"])
              & raw["term"].str.strip().isin(TERMS) & excel_date(raw["issue_d"]).notna())
    df = raw[usable].copy()
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    df["issue_date"] = excel_date(df["issue_d"])
    df["last_payment_date"] = excel_date(df["last_pymnt_d"])
    df["year"] = df["issue_date"].dt.year
    df["quarter"] = df["issue_date"].dt.to_period("Q").astype(str)
    df["term_months"] = df["term"].str.strip().map(TERMS)
    df["emp_years"] = df["emp_length"].str.strip().map(EMP_YEARS)

    # Mature = the full term plus the buffer had passed by the last payment month in
    # the file. Younger loans are only here because they ended early, so their
    # default rate is not comparable with older loans.
    snapshot = df["last_payment_date"].max()
    observed = df["issue_date"].dt.to_period("M") + df["term_months"] + MATURITY_BUFFER
    df["mature"] = observed.dt.to_timestamp() <= snapshot
    return df


# ── Data quality ────────────────────────────────────────────────────────────

def expected_installment(amount, annual_rate_pct, months):
    """Monthly payment of a standard amortising loan."""
    r = annual_rate_pct / 1200
    return amount * r / (1 - (1 + r) ** -months)


def data_quality(raw: pd.DataFrame) -> pd.DataFrame:
    """Run every rule on the raw file. One row per rule, with the failures counted."""
    term = raw["term"].str.strip()
    issue = excel_date(raw["issue_d"])
    calc = expected_installment(raw["loan_amnt"], raw["int_rate"], term.map(TERMS))
    gap = (raw["installment"] - calc).abs() / calc

    rules = [  # check type, column, rule, failing rows, what the pipeline does
        ("Uniqueness", "all", "No fully duplicated rows", raw.duplicated(), "Keep, review"),
        ("Uniqueness", "id", "Loan id is unique", raw["id"].duplicated(), "Keep, review"),
        ("Validity", "loan_status", "Fully Paid or Charged Off",
         ~raw["loan_status"].isin(["Fully Paid", "Charged Off"]), "Drop row"),
        ("Validity", "issue_d", "Date can be read", issue.isna(), "Drop row"),
        ("Validity", "term", "36 or 60 months", ~term.isin(TERMS), "Drop row"),
        ("Validity", "fico_range_low", "FICO between 300 and 850",
         raw["fico_range_low"].notna() & ~raw["fico_range_low"].between(300, 850), "Keep, review"),
        ("Validity", "int_rate", "Between 0 and 40%", raw["int_rate"].notna() & ~raw["int_rate"].between(0, 40), "Keep, review"),
        ("Validity", "annual_inc", "Income above 0", raw["annual_inc"] <= 0, "Keep, review"),
        ("Validity", "dti", "DTI at most 100", raw["dti"] > 100, "Keep, review"),
        ("Validity", "revol_util", "Utilisation at most 100%", raw["revol_util"] > 100, "Keep, possible over-limit"),
        ("Consistency", "fico_range_high", "High end is not below low end",
         raw["fico_range_high"] < raw["fico_range_low"], "Keep, review"),
        ("Consistency", "funded_amnt", "Funded in full", raw["funded_amnt"] != raw["loan_amnt"], "Keep, review"),
        ("Consistency", "installment", "Within 2% of the payment formula", gap > 0.02, "Keep, review"),
    ]
    for col in ["emp_length", "mort_acc", "revol_util", "dti", "annual_inc", "fico_range_low", "fico_range_high",
                "loan_amnt", "installment", "int_rate", "open_acc", "pub_rec", "purpose", "home_ownership"]:
        rules.append(("Completeness", col, "No missing values", raw[col].isna(), "Impute"))

    out = pd.DataFrame([{
        "check": check, "column": col, "rule": rule, "rows_checked": len(raw),
        "failed": int(bad.sum()), "failed_pct": round(100 * bad.mean(), 3),
        "result": "PASS" if bad.sum() == 0 else ("REVIEW" if bad.mean() < 0.05 else "ATTENTION"),
        "treatment": action if bad.sum() else "None needed",
    } for check, col, rule, bad, action in rules])
    return out


def missing_by_year(df: pd.DataFrame, columns=("mort_acc", "emp_length", "revol_util", "dti")) -> pd.DataFrame:
    """Share of missing values per issue year: shows when a field started being collected."""
    wide = df.groupby("year")[list(columns)].agg(lambda s: 100 * s.isna().mean())
    return wide.round(2).reset_index().melt("year", var_name="column", value_name="missing_pct")


# ── Metrics ─────────────────────────────────────────────────────────────────

def gini(y_true, score) -> float:
    """Gini = 2 x AUC - 1. 0 = no better than chance, 1 = perfect ranking."""
    return 2 * roc_auc_score(y_true, score) - 1


def gini_interval(y_true, score):
    """95% confidence interval for Gini (DeLong's method, no resampling needed)."""
    y, s = np.asarray(y_true), np.asarray(score, dtype=float)
    bad, good = s[y == 1], s[y == 0]
    m, n = len(bad), len(good)
    ranks = rankdata(np.concatenate([bad, good]))
    # For each bad loan: share of good loans scored below it, and the reverse
    v_bad = (ranks[:m] - rankdata(bad)) / n
    v_good = 1 - (ranks[m:] - rankdata(good)) / m
    auc = v_bad.mean()
    se = np.sqrt(v_bad.var(ddof=1) / m + v_good.var(ddof=1) / n)
    return 2 * (auc - 1.96 * se) - 1, 2 * (auc + 1.96 * se) - 1


def _shares(values: pd.Series, bins) -> np.ndarray:
    """Share of rows in each bin, with missing values as a bin of their own."""
    if isinstance(bins, list):                                   # categories
        counts = [(values == b).sum() for b in bins]
        counts.append((values.notna() & ~values.isin(bins)).sum())   # values never seen before
    else:                                                        # numeric edges
        counts = list(np.histogram(values.dropna(), bins)[0])
    return np.array(counts + [values.isna().sum()]) / len(values)


def psi(reference: pd.Series, current: pd.Series, n_bins=10, include_missing=True) -> float:
    """Population Stability Index = sum((cur% - ref%) x ln(cur% / ref%)).

    Bins are the deciles of the reference sample. Text columns and numbers with
    few distinct values (such as the loan term) use one bin per value instead.
    With include_missing=False only the loans that have a value are compared.
    """
    reference, current = pd.Series(reference), pd.Series(current)
    if not include_missing:
        reference, current = reference.dropna(), current.dropna()
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > n_bins:
        inner = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, n_bins + 1)[1:-1]))
        if len(inner) == 1:          # one value dominates: give that value a bin of its own
            inner = np.array([inner[0], np.nextafter(inner[0], np.inf)])
        bins = np.concatenate([[-np.inf], inner, [np.inf]])
    else:
        bins = sorted(reference.dropna().unique())
    ref, cur = _shares(reference, bins), _shares(current, bins)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)   # avoid log(0)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _status(size: float, amber: float, red: float) -> str:
    size = round(size, 9)                        # 1 - 0.36/0.40 is 0.0999..., not 0.1
    if np.isnan(size):
        return "NO DATA"
    return "RED" if size > red else "AMBER" if size >= amber else "GREEN"


def psi_status(value: float) -> str:
    return _status(value, PSI_AMBER, PSI_RED)


def gini_status(value: float, benchmark: float, defaults: int = MIN_DEFAULTS) -> str:
    """Only a fall counts against the model. Too few defaults: no verdict."""
    if defaults < MIN_DEFAULTS:
        return "TOO FEW"
    if not benchmark > 0:                        # the benchmark itself does not rank loans
        return "NO DATA"
    return _status(1 - value / benchmark, GINI_DROP_AMBER, GINI_DROP_RED)


def calibration_status(ratio: float) -> str:
    return _status(abs(ratio - 1), CAL_AMBER, CAL_RED)


# ── Models ──────────────────────────────────────────────────────────────────

def build_models(numeric=NUMERIC) -> dict:
    """Logistic Regression and XGBoost with the original project's settings.
    Imputation and scaling sit inside the pipeline, so they learn from the
    training loans only."""
    def prep(scale):
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("scale", StandardScaler()))
        return ColumnTransformer([
            ("num", Pipeline(steps), list(numeric)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])
    return {
        "Logistic Regression": Pipeline([
            ("prep", prep(True)),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
        "XGBoost": Pipeline([
            ("prep", prep(False)),
            ("model", XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    random_state=RANDOM_STATE, n_jobs=-1))]),
    }


def score(model, df: pd.DataFrame) -> np.ndarray:
    """Predicted probability of default."""
    return model.predict_proba(df[FEATURES])[:, 1].astype(float)


# ── Monitoring tables ───────────────────────────────────────────────────────

def performance_table(benchmark: pd.DataFrame, monitored: pd.DataFrame,
                      pd_columns: dict, period: str, min_loans=300) -> pd.DataFrame:
    """Gini, score PSI and predicted vs actual bad rate, per model and period.
    `benchmark` is the development holdout: loans the model never trained on."""
    rows = []
    for name, col in pd_columns.items():
        base = gini(benchmark["target"], benchmark[col])
        groups = [("Benchmark", benchmark)] + list(monitored.groupby(period))
        for label, g in groups:
            if len(g) < min_loans or g["target"].nunique() < 2:
                continue
            value = gini(g["target"], g[col])
            low, high = gini_interval(g["target"], g[col])
            shift = 0.0 if label == "Benchmark" else psi(benchmark[col], g[col])
            actual, predicted = g["target"].mean(), g[col].mean()
            rows.append({
                "model": name, "period": str(label), "loans": len(g), "defaults": int(g["target"].sum()),
                "mature_pct": round(100 * g["mature"].mean(), 1),
                "bad_rate_pct": round(100 * actual, 2),
                "predicted_bad_rate_pct": round(100 * predicted, 2),
                "actual_to_predicted": round(actual / predicted, 3),
                "gini": round(value, 4), "gini_low": round(low, 4), "gini_high": round(high, 4),
                "gini_change_pct": round(100 * (value / base - 1), 1),
                "gini_status": gini_status(value, base, g["target"].sum()),
                "score_psi": round(shift, 4), "psi_status": psi_status(shift),
            })
    return pd.DataFrame(rows)


def feature_psi_table(development: pd.DataFrame, monitored: pd.DataFrame, period="year") -> pd.DataFrame:
    """PSI per feature. psi counts missing values as a bin; psi_values_only leaves
    them out, which separates a change in customers from a change in data collection."""
    rows = []
    for label, g in monitored.groupby(period):
        for f in FEATURES:
            full = psi(development[f], g[f])
            values = psi(development[f], g[f], include_missing=False)
            rows.append({"feature": f, "period": str(label), "psi": round(full, 4),
                         "psi_values_only": round(values, 4), "status": psi_status(full)})
    return pd.DataFrame(rows)


def fair_sample(df: pd.DataFrame) -> pd.DataFrame:
    """36-month loans that are fully observed: the only group that can be compared across years."""
    return df[(df["term_months"] == 36) & df["mature"]]


def like_for_like(benchmark: pd.DataFrame, monitored: pd.DataFrame, pd_columns: dict) -> pd.DataFrame:
    """Ranking and calibration on the fair sample. The first period is the benchmark
    holdout, which shows how well each model did at the start."""
    base, rows = {}, []
    for period, g in [("Benchmark", fair_sample(benchmark))] + list(fair_sample(monitored).groupby("year")):
        for name, col in pd_columns.items():
            actual, predicted, value = g["target"].mean(), g[col].mean(), gini(g["target"], g[col])
            base.setdefault(name, value)
            rows.append({
                "model": name, "period": str(period), "loans": len(g), "defaults": int(g["target"].sum()),
                "last_issue_month": g["issue_date"].max().strftime("%Y-%m"),
                "actual_pct": round(100 * actual, 2), "predicted_pct": round(100 * predicted, 2),
                "actual_to_predicted": round(actual / predicted, 3),
                "calibration_status": calibration_status(actual / predicted),
                "gini": round(value, 4), "gini_status": gini_status(value, base[name], g["target"].sum())})
    return pd.DataFrame(rows)


def pricing_check(train: pd.DataFrame, benchmark: pd.DataFrame, monitored: pd.DataFrame,
                  pd_columns: dict) -> pd.DataFrame:
    """How much of the model is the lender's own pricing? Compares each model with the
    interest rate alone, and with the same model trained without lender-set inputs."""
    borrower_only = build_models([c for c in NUMERIC if c not in LENDER_SET])
    for model in borrower_only.values():
        model.fit(train[FEATURES], train["target"])
    rows = []
    for period, g in [("Benchmark", fair_sample(benchmark)), ("2015", fair_sample(monitored[monitored["year"] == 2015]))]:
        actual = g["target"].mean()
        rows.append({"period": period, "ranked_by": "Interest rate alone", "loans": len(g),
                     "gini": round(gini(g["target"], g["int_rate"]), 4), "actual_to_predicted": None})
        scores = {name: g[col] for name, col in pd_columns.items()}
        scores.update({f"{name}, no lender-set inputs": score(model, g) for name, model in borrower_only.items()})
        rows += [{"period": period, "ranked_by": label, "loans": len(g), "gini": round(gini(g["target"], p), 4),
                  "actual_to_predicted": round(actual / p.mean(), 3)} for label, p in scores.items()]
    return pd.DataFrame(rows)


def shift_log_odds(p, shift):
    """Move every probability by the same amount on the log-odds scale.
    The ranking of the loans, and so the Gini, does not change."""
    odds = np.log(np.asarray(p) / (1 - np.asarray(p))) + shift
    return 1 / (1 + np.exp(-odds))


def calibration_shift(p, actual_rate) -> float:
    """The log-odds shift that makes the average prediction equal the actual rate."""
    return float(brentq(lambda s: shift_log_odds(p, s).mean() - actual_rate, -5, 5))


def recalibration_test(fit: pd.DataFrame, test: pd.DataFrame, pd_columns: dict) -> pd.DataFrame:
    """Learn one log-odds shift on `fit` and check it on later loans in `test`."""
    def months(df):
        return f"{df['issue_date'].min():%Y-%m} to {df['issue_date'].max():%Y-%m}"
    rows = []
    for name, col in pd_columns.items():
        shift = calibration_shift(fit[col], fit["target"].mean())
        actual, before = test["target"].mean(), test[col].mean()
        after = shift_log_odds(test[col], shift).mean()
        rows.append({"model": name, "fit_loans_issued": months(fit), "test_loans_issued": months(test),
                     "test_loans": len(test), "actual_pct": round(100 * actual, 2),
                     "predicted_before_pct": round(100 * before, 2),
                     "predicted_after_pct": round(100 * after, 2),
                     "ratio_before": round(actual / before, 3), "ratio_after": round(actual / after, 3),
                     "status_after": calibration_status(actual / after)})
    return pd.DataFrame(rows)


def outcome_known(df: pd.DataFrame, date) -> pd.Series:
    """Had the loan already ended by `date`? A default is only recorded about five
    months after the last payment; a borrower who never paid counts from the issue date."""
    last = df["last_payment_date"].fillna(df["issue_date"])
    wait = np.where(df["target"] == 1, 5, 0)
    return (last.dt.to_period("M") + wait).dt.to_timestamp() < pd.Timestamp(date)


def retraining_test(df: pd.DataFrame, pd_columns: dict, years) -> pd.DataFrame:
    """Does a newer model rank better than the frozen one? Two versions:
    'known' trains only on outcomes available on 1 January of the test year (realistic);
    'all' also uses outcomes that came later (best case)."""
    rows = []
    for year in years:
        now, past = df[df["year"] == year], df[df["year"] < year]
        known = past[outcome_known(past, f"{year}-01-01")]
        for name in pd_columns:
            result = {"year": int(year), "model": name, "loans": len(now),
                      "gini_frozen": round(gini(now["target"], now[pd_columns[name]]), 4)}
            for version, sample in [("known", known), ("all", past)]:
                model = build_models()[name].fit(sample[FEATURES], sample["target"])
                result[f"gini_retrained_{version}"] = round(gini(now["target"], score(model, now)), 4)
                result[f"gain_{version}"] = round(result[f"gini_retrained_{version}"] - result["gini_frozen"], 4)
            rows.append(result)
    return pd.DataFrame(rows)
