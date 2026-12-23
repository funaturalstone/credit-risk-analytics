# Credit Risk Analytics: Lending Club

A credit scoring model on 80,000 public loans, monitored on loans issued after the ones it learned from, plus a SQL analysis of the same loan book. Individual project, April 2026, updated December 2026. The code was written with AI help; how it is checked is described under Checks.

![Dashboard: the model still ranks borrowers well, but it predicts too few defaults](docs/dashboard.png)

## Problem

A lender loses much more on a loan that defaults than it earns on a loan that is repaid. A model with high accuracy can still lose money if it gets the expensive cases wrong. So this project asks two questions: does the model still work on newer loans, and does an approval cutoff really earn more money?

## Data

- Lending Club loans, 80,000 rows, 19.8% of them charged off (defaulted)
- Only finished loans are in the file: Fully Paid or Charged Off. A loan issued late is in it only if it ended early, by default or by early repayment, so late loans look worse than they are. About half of the rows had not had time to run their full term.
- The value of a loan is the cash it really returned: all payments received minus the amount lent. On average a repaid loan gained $2,324 and a defaulted loan lost $7,221.

The raw dataset is not in this repo. Put the CSV at `data/lending_club_80k.csv` (see How to run).

## Results

**1. The model needs recalibrating, not rebuilding.** Trained on loans issued up to 2014 and checked on newer ones, it still ranks borrowers, but 14.7% of 2015 loans defaulted against 12.0% predicted. Details are under Model monitoring.

**2. The approval cutoff earned nothing extra in a fair test.** The model learned on 36-month loans issued up to 2014, the cutoff was chosen on held-out older loans, and the rule was scored on 18,168 loans issued from January 2015 to January 2016. All of them had time to finish. Average of 10 splits of the older loans:

| Funding cost, share of the amount lent | Approve everyone | Model cutoff | Extra cash per application |
|---|---|---|---|
| 0% | $852 | $852 | $0 |
| 2% | $595 | $596 | $1 |
| 4% | $338 | $339 | $1 |
| 6% | $81 | $83 | $2 |

The best cutoff approves more than 99% of the loans: Lending Club had already screened these borrowers and priced their risk, so on average even the riskier grades paid enough interest to cover their losses. XGBoost and a FICO cutoff also came within $8 of approving everyone.

Limits: rejected applicants are not in the data, 60-month loans are left out because most of them had not had time to finish, and the results do not count when the cash arrived.

**Corrections**

1. The first version counted the principal saved by rejecting a bad loan as a gain, on top of the loss already counted for approving it. That made "reject everything" look almost as profitable as the model.
2. The second version valued every repaid loan at the median profit and every default at the median loss. Real losses and gains are spread unevenly, so approving everyone looked much worse than it was. The notebook, `src/credit_risk_pipeline.py` and `docs/dashboard_v2.*` still show that version.
3. The third version (`src/model_choice.py`) used real cash and reported 26% more cash than approving everyone, on random splits of all loans. The test loans came from the same mix as the training loans, including late loans that are in the file only because they ended early. In the fair test above the gain disappears. The same mistake made grades E to G look like loss makers.

**How it is built:** missing values are filled with the median, numbers are scaled and categories one-hot encoded, all learned from the training loans only. The models are Logistic Regression and XGBoost. A cutoff is chosen on loans the model did not train on, then scored on other loans.

## Checks

A result is not accepted because the code ran. `tests/` covers three things:

- the monitoring functions, on small cases with known answers
- the saved results: counts add up, every rule was scored on the same loans, and the README and the dashboard show the saved numbers
- the raw data, when it is available: cash by grade and the 2015 default rate are counted again without pandas

The tests run on every push. The raw data is not in the repo, so the last group runs only on a computer that has the file.

## Model monitoring

A model that worked last year can quietly go wrong. This part freezes models trained on loans issued up to 2014 and checks them on loans issued from 2015 to 2018, using common credit model monitoring measures.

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

`sql/analysis.sql` answers nine questions about the loan book in SQLite, from simple `GROUP BY` queries to window functions and CTEs. Some of the findings:

- Among 36-month loans that had time to finish, the default rate climbs from 5.4% in grade A to 28.7% in grade E.
- Every grade still made money on those loans before funding costs. Counting all loans in the file, grades E to G seem to lose money, but only because the late loans in the file are the ones that ended early:

| Grade | Loans with time to finish | Default rate | Cash per loan | Cash per loan, all loans in the file |
|---|---|---|---|---|
| A | 8,915 | 5.4% | $998 | $765 |
| B | 13,045 | 11.1% | $1,108 | $707 |
| C | 9,869 | 17.3% | $1,045 | $418 |
| D | 4,686 | 23.4% | $1,051 | $122 |
| E | 1,343 | 28.7% | $735 | -$233 |
| F | 271 | 39.5% | $181 | -$846 |
| G | 36 | 44.4% | $458 | -$1,000 |

Grades F and G have few loans here (271 and 36), so their averages are rough. Results by purpose, FICO band and term in `sql/analysis.sql` use all loans and carry the same bias.

## How to run

```sh
pip install -r requirements.txt

# model
jupyter notebook notebooks/credit_risk_pipeline.ipynb   # or: python src/credit_risk_pipeline.py data/lending_club_80k.csv
python src/model_choice.py                              # third version, every rule on random splits (about a minute)
python src/fair_test.py                                 # cash and grades on loans with time to finish: the results above
python src/create_dashboard.py                          # rebuilds docs/dashboard.* from docs/data/ (the image needs Google Chrome)
python src/create_dashboard_v2.py                       # second layout, also uses data/lending_club.db (run sql/load_data.py first)

# SQL
python sql/load_data.py data/lending_club_80k.csv
sqlite3 -header -column data/lending_club.db < sql/analysis.sql
sqlite3 -header -column data/lending_club.db < sql/monitoring.sql
```

The cash numbers under Results come from `src/fair_test.py`, with the package versions in `requirements.txt`. The notebook and the shorter script show the earlier version based on median profit and loss (see Corrections).

## Repo contents

```
notebooks/credit_risk_pipeline.ipynb   full pipeline with outputs
src/credit_risk_pipeline.py            same pipeline as a script
src/model_choice.py                    every approval rule on random splits (see Corrections)
src/fair_test.py                       the same rules on loans with time to finish: the main results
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
