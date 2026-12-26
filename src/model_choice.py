"""
Which approval rule makes the most money, counted in real cash?

Every loan is worth what it really paid: total payments received minus the amount
lent. A rejected application is worth 0. Every cutoff is chosen on the validation
loans and scored on the test loans, for the models and for the simple rules alike.

1. All rules on the test loans of the notebook's split, with 95% bootstrap intervals
2. The same comparison on 20 other random splits, to see if the first one was lucky
3. The same comparison after a funding cost, as a share of the amount lent
4. Average cash per loan by grade, for the whole loan book

Run from the repo root:  python src/model_choice.py      (about a minute)
Output: docs/data/cash_*.csv, docs/data/grade_summary.csv
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from make_sample import need

DATA, SEED = "docs/data", 42
NUMERIC = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_low", "fico_range_high",
           "open_acc", "pub_rec", "revol_util", "mort_acc", "emp_length_missing"]
CATEGORICAL, ORDINAL = ["purpose", "home_ownership"], ["term", "emp_length"]
LENDER_PRICE = ["int_rate", "installment"]
YEARS = ["< 1 year"] + [f"{i} year{'s' if i > 1 else ''}" for i in range(1, 10)] + ["10+ years"]


def load():
    df = pd.read_csv("data/lending_club_80k.csv").drop_duplicates()
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    df["term"] = df["term"].str.strip().map({"36 months": 0, "60 months": 1})
    df["emp_length"] = df["emp_length"].str.strip().map({v: i for i, v in enumerate(YEARS)})
    df["emp_length_missing"] = df["emp_length"].isna().astype(int)
    for col in ["emp_length", "mort_acc"]:
        df[col] = df[col].fillna(df[col].median())
    df = df.dropna(subset=["dti", "revol_util"]).reset_index(drop=True)
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df["cash"] = df["total_pymnt"] - df["loan_amnt"]          # what the lender really gained or lost
    return df


def split(df, seed):
    train, rest = train_test_split(df, test_size=0.40, stratify=df["target"], random_state=seed)
    return (train, *train_test_split(rest, test_size=0.50, stratify=rest["target"], random_state=seed))


def build(kind, numeric, y):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              drop="first" if kind == "lr" else None), CATEGORICAL),
        ("ord", "passthrough", ORDINAL)])
    if kind == "lr":
        model = LogisticRegression(C=1.0, max_iter=2000)
    else:
        model = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                                  eval_metric="auc", random_state=SEED, n_jobs=2)
    return make_pipeline(pre, model)


RULES = {                                        # name: (model, numeric columns)
    "Logistic Regression": ("lr", NUMERIC),
    "XGBoost": ("xgb", NUMERIC),
    "Logistic Regression, no lender price": ("lr", [c for c in NUMERIC if c not in LENDER_PRICE]),
}


def risk_scores(train, val, test):
    """Score per rule (high = risky) for the validation and test loans, and the cutoffs to try."""
    out = {}
    for name, (kind, numeric) in RULES.items():
        m = build(kind, numeric, train["target"]).fit(train, train["target"])
        out[name] = (m.predict_proba(val)[:, 1], m.predict_proba(test)[:, 1], np.linspace(0.01, 0.99, 200))
    # Tiny offset: a loan exactly at the limit is approved
    out["Interest rate alone"] = (val["int_rate"].to_numpy(), test["int_rate"].to_numpy(), np.arange(6, 31.25, 0.25) + 1e-9)
    out["FICO score alone"] = (-val["fico"].to_numpy(), -test["fico"].to_numpy(), -np.arange(660, 800, 1) + 1e-9)
    out["Approve everyone"] = (np.zeros(len(val)), np.zeros(len(test)), [1])
    return out


def evaluate(scores, val, test, cost=0.0):
    """Cash per test application for each rule, after a cost per dollar lent."""
    v, t = (d["cash"].to_numpy() - cost * d["loan_amnt"].to_numpy() for d in (val, test))
    cuts = {n: max(c, key=lambda x: v[sv < x].sum()) for n, (sv, _, c) in scores.items()}
    if cost:                                     # with a cost, lending nothing can be the best choice
        cuts = {n: c if v[scores[n][0] < c].sum() > 0 else -np.inf for n, c in cuts.items()}
    approved = {n: scores[n][1] < c for n, c in cuts.items()}
    return cuts, approved, {n: np.where(a, t, 0.0) for n, a in approved.items()}


def one_split(seed):
    _, val, test = parts = split(load(), seed)
    _, _, cash = evaluate(risk_scores(*parts), val, test)
    return {"Seed": seed, **{n: c.mean() for n, c in cash.items()}}


def main():
    need("data/lending_club_80k.csv")
    _, val, test = parts = split(load(), SEED)
    scores = risk_scores(*parts)
    cuts, approved, cash = evaluate(scores, val, test)
    y = test["target"].to_numpy()
    rules = pd.DataFrame([{
        "Rule": n, "Cutoff": abs(cuts[n]), "Cash_per_Application": cash[n].mean(), "Approval_Rate": a.mean(),
        "Approved_Repaid": (a & (y == 0)).sum(), "Approved_Defaulted": (a & (y == 1)).sum(),
        "Default_Rate_Approved": y[a].mean(), "Return_on_Lent": cash[n].sum() / test["loan_amnt"].to_numpy()[a].sum(),
        "Test_AUC": roc_auc_score(y, scores[n][1])} for n, a in approved.items()])

    draws = np.random.default_rng(SEED).integers(0, len(test), (2000, len(test)))
    gaps = []
    for a, b in [("Logistic Regression", "Approve everyone"), ("Logistic Regression", "FICO score alone"),
                 ("Logistic Regression", "Interest rate alone"), ("Logistic Regression", "XGBoost"),
                 ("Logistic Regression, no lender price", "Approve everyone"), ("FICO score alone", "Approve everyone")]:
        d = cash[a] - cash[b]
        low, high = np.percentile([d[i].mean() for i in draws], [2.5, 97.5])
        gaps.append([a, b, d.mean(), low, high])
    gaps = pd.DataFrame(gaps, columns=["Rule", "Compared_with", "Gap_per_Application", "Low_95", "High_95"])

    costs = [{"Cost_per_Dollar_Lent": c, **{n: x.mean() for n, x in evaluate(scores, val, test, c)[2].items()}}
             for c in (0, 0.02, 0.04, 0.06)]
    curve = [(c, np.where(scores["Logistic Regression"][0] < c, val["cash"], 0).mean()) for c in np.linspace(0.01, 0.99, 200)]
    with ProcessPoolExecutor(3) as pool:
        splits = list(pool.map(one_split, range(100, 120)))

    book = pd.read_csv("data/lending_club_80k.csv").drop_duplicates()
    book = book.assign(cash=book["total_pymnt"] - book["loan_amnt"], default=book["loan_status"] == "Charged Off")
    book.groupby("grade").agg(Loans=("cash", "size"), Net_per_Loan=("cash", "mean"), Default_Rate=("default", "mean"),
                              Interest_Rate=("int_rate", "mean")).reset_index().round(
        {"Net_per_Loan": 2, "Default_Rate": 4, "Interest_Rate": 2}).to_csv(f"{DATA}/grade_summary.csv", index=False)

    for name, table, digits in [("rules", rules, 4), ("gaps", gaps, 2), ("funding_cost", pd.DataFrame(costs), 2),
                                ("splits", pd.DataFrame(splits), 2),
                                ("curve", pd.DataFrame(curve, columns=["Cutoff", "Cash_per_Application"]), 4)]:
        table.round(digits).to_csv(f"{DATA}/cash_{name}.csv", index=False)
        if name != "curve":
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    print(pd.DataFrame(splits).drop(columns="Seed").describe().round(1).to_string())


if __name__ == "__main__":
    main()
