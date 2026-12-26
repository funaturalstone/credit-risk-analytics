"""
Does an approval cutoff still earn more when only loans with time to finish are counted?

The file holds finished loans only. A loan issued late is in it only if it ended early,
by default or by early repayment, so late loans look worse than they are. The test in
model_choice.py mixes them in. This one does not:

- 36-month loans only, issued up to October 2015, so every loan had time to finish and a default time to be recorded (5 months)
- the model learns, and the cutoff is chosen, on loans issued up to 2014
- the rule is scored on loans issued from January to October 2015

Repeated for 10 splits of the older loans and 4 funding costs. All results are saved.

Run from the repo root:  python src/fair_test.py      (under a minute)
Output: docs/data/cash_fair_test.csv, docs/data/grade_finished.csv
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import model_choice as mc
from make_sample import need

COSTS = (0, 0.02, 0.04, 0.06)
START, END = "2015-01-01", "2015-11-01"                  # test loans: from START, before END
MODEL, ALL = "Logistic Regression", "Approve everyone"


def issued(df):
    return pd.to_datetime(df["issue_d"].astype(float), unit="D", origin="1899-12-30")


def fair_loans():
    """Older loans to learn from, newer loans to test on. All had time to finish."""
    df = mc.load()
    df = df[df["term"] == 0]
    date = issued(df)
    return df[date < START], df[(date >= START) & (date < END)]


def one_split(seed):
    old, new = fair_loans()
    train, val = train_test_split(old, test_size=0.25, stratify=old["target"], random_state=seed)
    scores, rows = mc.risk_scores(train, val, new), []
    for cost in COSTS:
        _, approved, cash = mc.evaluate(scores, val, new, cost)
        gain = cash[MODEL] - cash[ALL]
        rng = np.random.default_rng(1)
        low, high = np.percentile([gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(500)], [2.5, 97.5])
        rows.append({"Cost_per_Dollar_Lent": cost, "Seed": seed, **{n: c.mean() for n, c in cash.items()},
                     "Model_Approval_Rate": approved[MODEL].mean(), "Gain": gain.mean(), "Low_95": low, "High_95": high})
    return rows


def grades_with_time_to_finish():
    """Cash per loan by grade, 36-month loans that had time to finish."""
    df = pd.read_csv("data/lending_club_80k.csv", usecols=["id", "term", "issue_d", "grade", "loan_status", "total_pymnt", "loan_amnt"])
    df = df[(df["term"].str.strip() == "36 months") & (issued(df) < END)]
    df = df.assign(cash=df["total_pymnt"] - df["loan_amnt"], default=df["loan_status"] == "Charged Off")
    return df.groupby("grade").agg(Loans=("cash", "size"), Net_per_Loan=("cash", "mean"),
                                   Default_Rate=("default", "mean")).reset_index()


if __name__ == "__main__":
    need("data/lending_club_80k.csv")
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(sum(pool.map(one_split, range(10)), []))
    table.round(4).to_csv(f"{mc.DATA}/cash_fair_test.csv", index=False)
    grades_with_time_to_finish().round({"Net_per_Loan": 2, "Default_Rate": 6}).to_csv(f"{mc.DATA}/grade_finished.csv", index=False)
    print(table.groupby("Cost_per_Dollar_Lent").mean().drop(columns="Seed").round(2).T.to_string())
