"""
Credit risk model monitoring: building blocks
=============================================
Small functions used by src/run_monitoring.py. Each one does a single job, so it
can be tested on its own (see tests/test_monitoring.py).

Positive class: 1 = Charged Off (default), 0 = Fully Paid.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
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

# A default is recorded only about five months after the last payment. So a loan counts
# as fully observed only this many months after its last due month; before that, late
# defaults are still missing from the file.
DEFAULT_LAG = 5
MATURITY_BUFFER = DEFAULT_LAG
SNAPSHOT_MIN_SHARE = 0.001                       # a month needs this share of all loans to count as the end of the file
CAP_COLUMNS, CAP_QUANTILE = ["dti", "annual_inc"], 0.99   # capped before Logistic Regression


# ── Load ────────────────────────────────────────────────────────────────────

def excel_date(s: pd.Series) -> pd.Series:
    """The sample stores dates as Excel day numbers (41852 = 1 Aug 2014), the full file as 'Aug-2014'."""
    numbers = pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="D", origin="1899-12-30")
    if numbers.notna().any() or pd.api.types.is_numeric_dtype(s):
        return numbers
    return pd.to_datetime(s.astype(object), format="%b-%Y", errors="coerce")


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=RAW_COLUMNS)


def snapshot_month(dates: pd.Series) -> pd.Timestamp:
    """The last payment month in the file. A few wrong future dates must not move it,
    or every loan would look mature: they are ignored, with a warning."""
    counts = dates.value_counts().sort_index()
    if counts.empty:
        return pd.NaT
    snapshot = counts.index[counts >= SNAPSHOT_MIN_SHARE * len(dates)].max()
    late = int((dates > snapshot).sum())
    if late:
        warnings.warn(f"{late} payment dates are after {snapshot:%Y-%m}, the end of the file: check them")
    return snapshot


def full_term_passed(df: pd.DataFrame, snapshot, buffer=MATURITY_BUFFER) -> pd.Series:
    observed = df["issue_date"].dt.to_period("M") + df["term_months"] + buffer
    return observed.dt.to_timestamp() <= snapshot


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
    df["mature"] = full_term_passed(df, snapshot_month(df["last_payment_date"]))
    return df


# ── Data quality ────────────────────────────────────────────────────────────

def expected_installment(amount, annual_rate_pct, months):
    """Monthly payment of a standard amortising loan."""
    r = annual_rate_pct / 1200
    return amount * r / (1 - (1 + r) ** -months)


def data_quality(raw: pd.DataFrame) -> pd.DataFrame:
    """Run every rule on the raw file. One row per rule, with the failures counted."""
    term = raw["term"].str.strip()
    issue, paid = excel_date(raw["issue_d"]), excel_date(raw["last_pymnt_d"])
    calc = expected_installment(raw["loan_amnt"], raw["int_rate"], term.map(TERMS))
    gap = (raw["installment"] - calc).abs() / calc

    rules = [  # check type, column, rule, failing rows, what the pipeline does
        ("Uniqueness", "all", "No fully duplicated rows", raw.duplicated(), "Keep, review"),
        ("Uniqueness", "id", "Loan id is unique", raw["id"].duplicated(), "Keep, review"),
        ("Validity", "loan_status", "Fully Paid or Charged Off",
         ~raw["loan_status"].isin(["Fully Paid", "Charged Off"]), "Drop row"),
        ("Validity", "issue_d", "Date can be read", issue.isna(), "Drop row"),
        ("Validity", "last_pymnt_d", "Between the issue date and the end of the file",
         (paid < issue) | (paid > snapshot_month(paid)), "Keep, ignored for the end of the file"),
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


def calibration_status(ratio: float, defaults: int = MIN_DEFAULTS) -> str:
    if defaults < MIN_DEFAULTS:
        return "TOO FEW"
    return _status(abs(ratio - 1), CAL_AMBER, CAL_RED)


# ── Models ──────────────────────────────────────────────────────────────────

class Cap(TransformerMixin, BaseEstimator):
    """Cap each column at a high quantile of the training loans, so that a placeholder
    such as DTI 999 cannot push the score to 0 or 1."""

    def fit(self, X, y=None):
        self.upper_ = pd.DataFrame(X).quantile(CAP_QUANTILE)
        return self

    def transform(self, X):
        return pd.DataFrame(X).clip(upper=self.upper_, axis=1)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


def build_models(numeric=NUMERIC) -> dict:
    """Logistic Regression and XGBoost with the original project's settings.
    Imputation and scaling sit inside the pipeline, so they learn from the
    training loans only."""
    def prep(scale):
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("scale", StandardScaler()))
        capped = [c for c in numeric if scale and c in CAP_COLUMNS]     # trees do not need it
        return ColumnTransformer([
            ("num", Pipeline(steps), [c for c in numeric if c not in capped]),
            ("capped", Pipeline([("cap", Cap())] + steps), capped),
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
    `benchmark` is the development holdout: loans the model never trained on.
    `gini` covers all finished loans and is not comparable between periods: terms are
    mixed and young loans are there only because they ended early. So gini_status is
    judged on fair_gini, from mature 36-month loans."""
    rows, fair_base = [], fair_sample(benchmark)
    for name, col in pd_columns.items():
        base = gini(benchmark["target"], benchmark[col])
        base_fair = gini(fair_base["target"], fair_base[col])
        groups = [("Benchmark", benchmark)] + list(monitored.groupby(period))
        for label, g in groups:
            if len(g) < min_loans or g["target"].nunique() < 2:
                continue
            value = gini(g["target"], g[col])
            low, high = gini_interval(g["target"], g[col])
            shift = 0.0 if label == "Benchmark" else psi(benchmark[col], g[col])
            actual, predicted = g["target"].mean(), g[col].mean()
            fair = fair_sample(g)
            fair_defaults = int(fair["target"].sum())
            fair_value = gini(fair["target"], fair[col]) if fair["target"].nunique() == 2 else np.nan
            rows.append({
                "model": name, "period": str(label), "loans": len(g), "defaults": int(g["target"].sum()),
                "mature_pct": round(100 * g["mature"].mean(), 1),
                "bad_rate_pct": round(100 * actual, 2),
                "predicted_bad_rate_pct": round(100 * predicted, 2),
                "actual_to_predicted": round(actual / predicted, 3),
                "gini": round(value, 4), "gini_low": round(low, 4), "gini_high": round(high, 4),
                "gini_change_pct": round(100 * (value / base - 1), 1),
                "fair_defaults": fair_defaults, "fair_gini": round(fair_value, 4),
                "gini_status": gini_status(fair_value, base_fair, fair_defaults),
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
                "calibration_status": calibration_status(actual / predicted, g["target"].sum()),
                "gini": round(value, 4), "gini_status": gini_status(value, base[name], g["target"].sum())})
    return pd.DataFrame(rows)


def pricing_check(train: pd.DataFrame, benchmark: pd.DataFrame, monitored: pd.DataFrame,
                  pd_columns: dict) -> pd.DataFrame:
    """How much of the model is the lender's own pricing? Compares each model with the
    interest rate alone, and with the same model trained without lender-set inputs.
    The top fifth is the riskiest 20% according to the full model, the same loans in each row:
    an average that looks better can still be worse there."""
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
        for label, p in scores.items():
            full = g[pd_columns[label.split(",")[0]]].to_numpy()
            top = full >= np.quantile(full, 0.8)
            rows.append({"period": period, "ranked_by": label, "loans": len(g), "gini": round(gini(g["target"], p), 4),
                         "actual_to_predicted": round(actual / p.mean(), 3),
                         "top_fifth_predicted_pct": round(100 * np.asarray(p)[top].mean(), 2),
                         "top_fifth_actual_pct": round(100 * g["target"].to_numpy()[top].mean(), 2)})
    return pd.DataFrame(rows)


def shift_log_odds(p, shift):
    """Move every probability by the same amount on the log-odds scale.
    The ranking of the loans, and so the Gini, does not change."""
    odds = np.log(np.asarray(p) / (1 - np.asarray(p))) + shift
    return 1 / (1 + np.exp(-odds))


def calibration_shift(p, actual_rate) -> float:
    """The log-odds shift that makes the average prediction equal the actual rate."""
    return float(brentq(lambda s: shift_log_odds(p, s).mean() - actual_rate, -5, 5))


def slope_recalibration(p_fit, y_fit, p) -> np.ndarray:
    """Recalibrate with an intercept and a slope, for when high and low risks are off by different amounts."""
    def log_odds(x):
        x = np.asarray(x)
        return np.log(x / (1 - x)).reshape(-1, 1)
    return LogisticRegression(C=1e9).fit(log_odds(p_fit), y_fit).predict_proba(log_odds(p))[:, 1]


def recalibration_bands(fit: pd.DataFrame, test: pd.DataFrame, pd_columns: dict, n_bands=5) -> pd.DataFrame:
    """Predicted and actual by risk band (1 = lowest predicted risk), before and after both
    recalibrations. An average can be right while the bands are wrong."""
    rows = []
    for name, col in pd_columns.items():
        shift = calibration_shift(fit[col], fit["target"].mean())
        scored = pd.DataFrame({
            "actual": test["target"], "before": test[col], "after_shift": shift_log_odds(test[col], shift),
            "after_slope": slope_recalibration(fit[col], fit["target"], test[col])})
        band = pd.qcut(test[col].rank(method="first"), n_bands, labels=range(1, n_bands + 1))
        for label, g in scored.groupby(band, observed=True):
            mean, defaults = g.mean(), int(g["actual"].sum())
            rows.append({"model": name, "risk_band": int(label), "loans": len(g), "defaults": defaults,
                         "actual_pct": round(100 * mean["actual"], 2),
                         **{f"predicted_{k}_pct": round(100 * mean[k], 2) for k in ("before", "after_shift", "after_slope")},
                         **{f"status_{k}": calibration_status(mean["actual"] / mean[k], defaults)
                            for k in ("before", "after_shift", "after_slope")}})
    return pd.DataFrame(rows)


def recalibration_test(fit: pd.DataFrame, test: pd.DataFrame, pd_columns: dict) -> pd.DataFrame:
    """Learn one log-odds shift on `fit` and check it on later loans in `test`. This checks the
    average only: see recalibration_bands for the risk groups."""
    def months(df):
        return f"{df['issue_date'].min():%Y-%m} to {df['issue_date'].max():%Y-%m}"
    rows = []
    for name, col in pd_columns.items():
        shift = calibration_shift(fit[col], fit["target"].mean())
        actual, before = test["target"].mean(), test[col].mean()
        after = shift_log_odds(test[col], shift).mean()
        sloped = slope_recalibration(fit[col], fit["target"], test[col]).mean()
        rows.append({"model": name, "fit_loans_issued": months(fit), "test_loans_issued": months(test),
                     "test_loans": len(test), "actual_pct": round(100 * actual, 2),
                     "predicted_before_pct": round(100 * before, 2),
                     "predicted_after_pct": round(100 * after, 2),
                     "ratio_before": round(actual / before, 3), "ratio_after": round(actual / after, 3),
                     "status_after_average": calibration_status(actual / after, test["target"].sum()),
                     "predicted_after_slope_pct": round(100 * sloped, 2)})
    return pd.DataFrame(rows)


def recalibration_sensitivity(train_all: pd.DataFrame, monitored: pd.DataFrame, snapshot, split) -> pd.DataFrame:
    """Does the recalibration result depend on two choices: which loans the model learns
    from, and how long a loan is given to finish? Repeats the test with each one changed."""
    train = train_all[train_all["mature"]]
    cases = [("As reported", train, MATURITY_BUFFER),
             ("Also trained on loans that had not run their term", train_all, MATURITY_BUFFER),
             ("Maturity buffer of 2 months", train, 2)]
    tables = []
    for label, sample, buffer in cases:
        loans = monitored[(monitored["term_months"] == 36) & full_term_passed(monitored, snapshot, buffer)].copy()
        models = build_models()
        for name, model in models.items():
            loans[name] = score(model.fit(sample[FEATURES], sample["target"]), loans)
        early = loans["issue_date"] < split
        table = recalibration_test(loans[early], loans[~early], {name: name for name in models})
        table.insert(0, "case", label)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def outcome_known(df: pd.DataFrame, date) -> pd.Series:
    """Had the loan already ended by `date`? A default is only recorded about DEFAULT_LAG
    months after the last payment; a borrower who never paid counts from the issue date."""
    last = df["last_payment_date"].fillna(df["issue_date"])
    wait = np.where(df["target"] == 1, DEFAULT_LAG, 0)
    return (last.dt.to_period("M") + wait).dt.to_timestamp() < pd.Timestamp(date)


def retraining_test(train: pd.DataFrame, fit: pd.DataFrame, test: pd.DataFrame, pd_columns: dict, split) -> pd.DataFrame:
    """Does a newer model beat the frozen one on the same mature test loans as the
    recalibration? Two versions, both adding the loans in `fit` to the training sample:
    'known' uses only outcomes available on the split date (realistic, but the newest
    loans are then the ones that ended early); 'all' also uses later outcomes (best case)."""
    pool = pd.concat([train, fit])
    rows = []
    for name, col in pd_columns.items():
        y, frozen = test["target"].to_numpy(), test[col].to_numpy()
        result = {"model": name, "test_loans": len(test), "actual_pct": round(100 * y.mean(), 2),
                  "gini_frozen": round(gini(y, frozen), 4)}
        for version, sample in [("known", pool[outcome_known(pool, split)]), ("all", pool)]:
            new = score(build_models()[name].fit(sample[FEATURES], sample["target"]), test)
            low, high = gini_gain_interval(y, frozen, new)
            result.update({f"gini_{version}": round(gini(y, new), 4),
                           f"gain_{version}": round(gini(y, new) - gini(y, frozen), 4),
                           f"gain_{version}_low": round(low, 4), f"gain_{version}_high": round(high, 4),
                           f"predicted_{version}_pct": round(100 * new.mean(), 2)})
        rows.append(result)
    return pd.DataFrame(rows)


def gini_gain_interval(y, old, new, draws=500):
    """95% bootstrap interval for the change in Gini on the same loans."""
    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            gains.append(gini(y[i], new[i]) - gini(y[i], old[i]))
    return tuple(np.percentile(gains, [2.5, 97.5])) if gains else (np.nan, np.nan)
