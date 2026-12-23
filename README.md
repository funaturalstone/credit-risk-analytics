# Credit Risk Analytics: Lending Club

A credit scoring model that decides which loans to approve, tuned on the cash the loans really returned rather than accuracy, plus a SQL analysis of the same loan book. Individual project, April 2026, updated December 2026. The code was written with AI help; how it is checked is described under Checks.

![Dashboard: choosing loans with a risk model earns $551 per application, against $438 for approving everyone](docs/dashboard.png)

## Problem

A lender loses much more on a loan that defaults than it earns on a loan that is repaid. A model with high accuracy can still lose money if it gets the expensive cases wrong. So the question here is not "how accurate is the model" but "which approval rule makes the most money per loan".

## Data

- Lending Club loans, 80,000 rows, 19.8% of them charged off (defaulted)
- Only finished loans are used: Fully Paid or Charged Off
- The value of a loan is the cash it really returned: all payments received minus the amount lent. On average a repaid loan gained $2,324 and a defaulted loan lost $7,221.

The raw dataset is not in this repo. Put the CSV at `data/lending_club_80k.csv` (see How to run).

## Method

1. **Cleaning:** median imputation for missing values plus a flag column for missing employment length.
2. **Split:** 60% train, 20% validation, 20% test, stratified so each set keeps the same default rate.
3. **Preprocessing:** scaling for numeric columns, one-hot encoding for categories, ordinal encoding for term and employment length.
4. **Models:** Logistic Regression and XGBoost with class weighting for the imbalance.
5. **Value of a rule:** the cash returned by the loans it approves, divided by all applications. A rejected application counts as $0.
6. **Cutoff:** 200 cutoffs are tried on the validation set and the one that returns the most cash is kept. The simple rules (FICO only, interest rate only) are tuned the same way.
7. **Test:** the rule is scored on test loans that played no part in training or in choosing the cutoff.
8. **Repeat:** steps 2 to 7 are run again on 20 other random splits, to see if the first split was lucky.

## Results

Cash per application on test loans, before funding and running costs:

| Rule | Average of 20 splits | First split | Loans approved | AUC |
|---|---|---|---|---|
| XGBoost | $581 | $578 | 81% | 0.709 |
| Logistic Regression (chosen) | **$551** | $558 | 84% | 0.711 |
| Logistic Regression without the lender's interest rate | $552 | $551 | 85% | 0.687 |
| Interest rate alone | $498 | $478 | 86% | 0.687 |
| FICO score alone | $438 | $414 | 91% | 0.596 |
| Approve everyone | $438 | $417 | 100% | 0.500 |

- **The model earns 26% more than approving everyone**, and it was ahead in all 20 splits (15% to 39%). On the first split the gap is $141 per application (95% interval $87 to $195).
- **A FICO cutoff alone adds nothing.** The best one earns the same as approving everyone, because the good loans it rejects are worth as much as the bad ones it avoids.
- **Why Logistic Regression when XGBoost earned 5% more:** XGBoost was ahead in 19 of 20 splits, so the difference looks real, although on the first split alone it could be chance (95% interval -$13 to $50). Logistic Regression is chosen because each decision can be explained and checked, and the price of that choice is about $30 per application. A lender that puts profit first would pick XGBoost.
- **It does not need the lender's own price.** Lending Club set the interest rate from its own view of the risk. Without the interest rate and the instalment the model earns the same.
- **Funding costs matter.** If money costs 4% of the amount lent over the life of a loan, approving everyone earns nothing and the model earns $122 per application. At 6% the model keeps only $19.
- **Limits:** the splits reuse the same loans, so they show stability, not 20 independent tests. Rejected applicants are not in the data. The results do not count when the cash arrived.
- The strongest drivers of default in XGBoost (mean |SHAP|) are **interest rate, loan term (60 vs 36 months) and FICO score**.

**Corrections**

1. The first version counted the principal saved by rejecting a bad loan as a gain, on top of the loss already counted for approving it. That made "reject everything" look almost as profitable as the model.
2. The second version valued every repaid loan at the median profit ($1,519) and every default at the median loss ($5,712). Real losses and gains are spread unevenly, so this made approving everyone look much worse than it was ($86 instead of $417 per application) and made the model look twice as good as a FICO cutoff. The notebook, `src/credit_risk_pipeline.py` and `docs/dashboard_v2.*` still show that version. The results above replace it.

## Checks

A result is not accepted because the code ran. `tests/` covers three things:

- the monitoring functions, on small cases with known answers
- the saved results: counts add up, every rule was scored on the same loans, and the README and the dashboard show the saved numbers
- the raw data, when it is available: cash by grade and the 2015 default rate are counted again without pandas

The tests run on every push. The raw data is not in the repo, so the last group runs only on a computer that has the file.

## Model monitoring

A model that worked last year can quietly go wrong. This part freezes models trained on loans issued up to 2014 and checks them on loans issued from 2015 to 2018, using common credit model monitoring measures. It is a separate experiment from the results above, which use a random split.

![Monitoring dashboard](docs/monitoring_dashboard.png)

- **Ranking still works:** yearly Gini never falls more than 10% below the benchmark, and score PSI stays below 0.10.
- **Risk is underestimated:** on 36-month loans that ran their full term, predictions matched the benchmark sample, but 14.7% of 2015 loans defaulted against 12.0% predicted (Logistic Regression).
- **Action:** recalibrate, not rebuild. One adjustment learned on early 2015 loans moves the prediction for the following months from 11.7% to 14.2%, against 14.6% actual. Retraining on the outcomes known at the time did not improve the 2016 ranking.
- **Honest limit:** the interest rate alone ranks these loans about as well as the full model, because Lending Club already priced the risk into it.
- **Trap avoided:** the 2018 bad rate looks low mainly because the file holds finished loans only, and no 2018 loan had reached the end of its term.

One page with every finding and its limits: [docs/monitoring_summary.md](docs/monitoring_summary.md). SQL version of the portfolio checks: `sql/monitoring.sql`. Power BI build guide: [docs/powerbi/README.md](docs/powerbi/README.md).

```sh
python src/run_monitoring.py               # data checks, models, tables, dashboard and summary in one run
python -m unittest discover tests -v       # monitoring functions and the published numbers; also runs on every push
```

## SQL analysis

`sql/analysis.sql` answers eight questions about the loan book in SQLite, from simple `GROUP BY` queries to window functions and CTEs. Some of the findings:

- Default rate climbs from 5.9% in grade A to 47.4% in grade G, and 60-month loans default twice as often as 36-month loans (32.4% vs 15.8%).
- Debt consolidation accounts for $71.4M of the $114.5M lost on defaulted loans.
- Average cash per loan for each grade, using the same definition as the results above:

| Grade | Loans | Default rate | Cash per loan | Decision |
|---|---|---|---|---|
| A | 14,067 | 5.9% | $765 | lend |
| B | 23,265 | 13.3% | $707 | lend |
| C | 22,580 | 22.1% | $418 | lend |
| D | 12,075 | 30.3% | $122 | lend |
| E | 5,521 | 38.3% | -$233 | do not lend |
| F | 1,958 | 46.2% | -$846 | do not lend |
| G | 534 | 47.4% | -$1,000 | do not lend |

Grades E to G are 10% of the loans and lose money on average, even though they pay the highest interest rates.

## How to run

```sh
pip install -r requirements.txt

# model
jupyter notebook notebooks/credit_risk_pipeline.ipynb   # or: python src/credit_risk_pipeline.py data/lending_club_80k.csv
python src/model_choice.py                              # every rule in real cash, 20 splits, funding costs (about a minute)
python src/create_dashboard.py                          # rebuilds docs/dashboard.* from docs/data/ (the image needs Google Chrome)
python src/create_dashboard_v2.py                       # second layout, also uses data/lending_club.db (run sql/load_data.py first)

# SQL
python sql/load_data.py data/lending_club_80k.csv
sqlite3 -header -column data/lending_club.db < sql/analysis.sql
sqlite3 -header -column data/lending_club.db < sql/monitoring.sql
```

The numbers under Results come from `src/model_choice.py`, with the package versions in `requirements.txt`. The notebook and the shorter script show the earlier version based on median profit and loss (see Corrections).

## Repo contents

```
notebooks/credit_risk_pipeline.ipynb   full pipeline with outputs
src/credit_risk_pipeline.py            same pipeline as a script
src/model_choice.py                    every approval rule in real cash: the main results
src/create_dashboard.py                dashboard built from docs/data/
src/create_dashboard_v2.py             second dashboard layout (docs/dashboard_v2.*)
src/run_monitoring.py                  builds the whole monitoring report
src/monitoring.py                      metrics: data quality, Gini, PSI, calibration
src/monitoring_report.py               charts, Power BI workbook and summary
tests/                                 monitoring functions, and a second calculation of the published numbers
sql/load_data.py, sql/analysis.sql     SQL analysis
sql/monitoring.sql                     bad rate by year and grade-mix PSI in SQL
docs/powerbi/                          tables and guide for the Power BI page
docs/                                  dashboard image, HTML and result CSVs
```

Tanakit Tuadpitak, Bachelor of Science in Digital Transformation and Innovation, Thammasat University
