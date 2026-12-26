# Credit Risk Analytics: Lending Club

A credit scoring model on 80,000 public loans, monitored on loans issued after the ones it learned from, plus a SQL analysis of the same loan book. A second part uses the full public file (2.26 million loans): it trains the model again on the 466,345 loans issued up to 2014, tests it on 2016 to 2018 and checks it against 28 Basel rules. Individual project, April 2026, updated December 2026. I planned the analysis, chose the tests and validated the results; AI helped write the code. How the results are checked is described under Checks.

![Dashboard: the model still ranks borrowers well, but it predicts too few defaults](docs/dashboard.png)

## Problem

A lender loses much more on a loan that defaults than it earns on a loan that is repaid. A model with high accuracy can still lose money if it gets the expensive cases wrong. So this project asks two questions: does the model still work on newer loans, and does an approval cutoff really earn more money?

## Data

- Lending Club loans, a sample of 80,000 rows, 19.8% of them charged off (defaulted). Everything below uses this sample, except the Basel rules, which use the full file
- Only finished loans are in the sample: Fully Paid or Charged Off. A loan issued late is in it only if it ended early, by default or by early repayment, so late loans look worse than they are. About half of the rows had not had time to run their full term.
- The value of a loan is the cash it really returned: all payments received minus the amount lent. On average a repaid loan gained $2,324 and a defaulted loan lost $7,221.

The raw data are too large for this repo, but anyone can rebuild them. All 80,000 loans are in the [public Lending Club file on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (licence CC0, no account needed), and `data/sample/lending_club_80k_ids.csv` lists their ids. From the repo root:

```sh
B=https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club
curl -L --create-dirs -o data/full/accepted_2007_to_2018Q4.csv.gz $B/accepted_2007_to_2018Q4.csv.gz   # 393 MB
python src/make_sample.py                  # writes data/lending_club_80k.csv, about a minute
```

A sample rebuilt this way gives the same results as the original in every script, in the notebook and in SQL, and the results below come out the same. One exception, with either file: the notebook's XGBoost numbers now differ a little from the ones saved from the first version (cutoff 0.52 instead of 0.54). That version is replaced, see Corrections.

## Results

**1. The model predicts too few defaults, and updating it does not reliably fix that.** Trained on loans issued up to 2014 and checked on newer ones in the 80,000-loan sample, it still ranks borrowers, but 14.7% of 2015 loans defaulted against 11.8% predicted. At best, with outcomes a real review would not have had yet, one adjustment fixes the average for 2015 but not the riskiest loans (see Model monitoring). On the full loan book, setting the default rates again every year did not close the gap in 2016 to 2018 (see Basel rules). So it is not ready for real use.

**2. The approval cutoff earned nothing extra in a fair test.** The model learned on 36-month loans issued up to 2014, the cutoff was chosen on held-out older loans, and the rule was scored on 13,560 loans issued from January to October 2015. All of them had time to finish, and for a default to be recorded. Average of 10 splits of the older loans:

| Funding cost, share of the amount lent | Approve everyone | Model cutoff | Extra cash per application |
|---|---|---|---|
| 0% | $879 | $879 | $0 |
| 2% | $623 | $624 | $1 |
| 4% | $367 | $368 | $1 |
| 6% | $112 | $113 | $2 |

The best cutoff approves more than 99% of the loans: Lending Club had already screened these borrowers and priced their risk, so on average even the riskier grades paid enough interest to cover their losses. XGBoost and a FICO cutoff also came within $8 of approving everyone.

Limits: rejected applicants are not in the sample, 60-month loans are left out because most of them had not had time to finish, and the results do not count when the cash arrived.

**Corrections**

1. The first version counted the principal saved by rejecting a bad loan as a gain, on top of the loss already counted for approving it. That made "reject everything" look almost as profitable as the model.
2. The second version valued every repaid loan at the median profit and every default at the median loss. Real losses and gains are spread unevenly, so approving everyone looked much worse than it was. The notebook, `src/credit_risk_pipeline.py` and `docs/dashboard_v2.*` still show that version.
3. The third version (`src/model_choice.py`) used real cash and reported 26% more cash than approving everyone, on random splits of all loans. The test loans came from the same mix as the training loans, including late loans that are in the file only because they ended early. In the fair test above the gain disappears. The same mistake made grades E to G look like loss makers.

**How it is built:** missing values are filled with the median, numbers are scaled and categories one-hot encoded, all learned from the training loans only. The models are Logistic Regression and XGBoost. A cutoff is chosen on loans the model did not train on, then scored on other loans.

## Checks

A result is not accepted because the code ran. `tests/` covers three things:

- the monitoring functions, on small cases with known answers
- the saved results: counts add up, every rule was scored on the same loans, and the README and the dashboard show the saved numbers
- the raw data, when it is available: cash by grade and the 2015 default rate are counted again without pandas, and the 2017 loan book is counted again with other code

The tests run on every push. The raw data are not in the repo, so the last group runs only on a computer that has the file.

## Model monitoring

A model that worked last year can quietly go wrong. This part freezes models trained on loans issued up to 2014 that had time to finish, and checks them on loans issued from 2015 to 2018, using common credit model monitoring measures. A loan counts as finished in time only 5 months after its last due month, because a default is recorded about 5 months after the last payment.

![Monitoring dashboard](docs/monitoring_dashboard.png)

- **Ranking still works on 2015 loans:** on 36-month loans with time to finish, Gini moved from 0.32 to 0.35. No verdict is given for 2016 to 2018: none of those loans had time to finish, and the pooled yearly Gini mixes 36- and 60-month loans, so it is not comparable.
- **Risk is underestimated:** predictions matched the benchmark sample, but 14.7% of 2015 loans defaulted against 11.8% predicted (Logistic Regression). Default rates were already rising in late 2014, inside the training period.
- **Action on this sample:** recalibrate first. In the best case, with outcomes that came later, one adjustment learned on January to June 2015 loans moves the average prediction for July to October 2015 from 11.5% to 14.2%, against 14.4% actual.
- **The average hides the groups:** the riskiest fifth stays too low (20.6% before, 25.0% after, 27.2% actual), and the safest fifth goes from about right to too high (4.9%, 6.2%, 5.1% actual).
- **Retraining helps the ranking a little, at best:** adding the January to June 2015 loans raises Gini by 0.011 if every later outcome were known. With only the outcomes known in July 2015 it falls by 0.025.
- **Cause not proven:** without the lender's interest rate and installment the average gap shrinks, but the riskiest fifth is predicted even lower. So the price can explain part of the average gap, not the gap among the riskiest loans.
- **Honest limit:** the interest rate alone ranks these loans about as well as the full model, because Lending Club already priced the risk into it.
- **Trap avoided:** the 2018 bad rate looks low mainly because the file holds finished loans only, and no 2018 loan had reached the end of its term.

One page with every finding and its limits: [docs/monitoring_summary.md](docs/monitoring_summary.md). SQL version of the portfolio checks: `sql/monitoring.sql`. Power BI report, two pages, with pictures and build guide: [docs/powerbi/README.md](docs/powerbi/README.md).

```sh
python src/run_monitoring.py               # data checks, models, tables, dashboard and summary in one run
python -m unittest discover tests -v       # monitoring functions and the published numbers; also runs on every push
```

## Basel rules

What would this model still need before a bank could use it? This part goes through 28 rules from the Basel framework (mainly CRE36, the minimum requirements for banks that use their own default estimates). It uses the full public Lending Club file: 2.26 million loans, including the ones still being repaid, and 27.6 million rejected applications. The Logistic Regression is trained again on all 466,345 loans issued up to 2014, to predict default within twelve months. Its score sorts the loans into risk groups, and the PD of a group is its average past default rate.

| Status | Rules |
|---|---|
| MET | 7 |
| PARTLY | 14 |
| NOT MET | 3 |
| NEEDS A BANK | 4 |

Basel asks for the chance of default within one year, so the whole loan book is checked every January. The estimates (PD) come from 2008 to 2015 and are tested on the next three years. Default dates are worked out from the last payment in the file, which ends in March 2019:

| Year | Actual defaults | PD, with the lender's price | PD, borrower facts only |
|---|---|---|---|
| 2016 | 7.3% | 6.2% | 6.6% |
| 2017 | 8.5% | 6.3% | 6.8% |
| 2018 | 7.9% | 6.3% | 6.6% |

- **The PDs are too low on average.** The actual rate is 6% to 48% above the PD in every case tried: other default dates, other numbers of pools, 36-month loans only, only loans that were not used to build the model, and no loans outside the lender's credit policy. The data do not say why.
- **The table shows the smaller gap.** 41% of the defaults in 2008 to 2010 are early loans outside the lender's own credit policy. They raise the PDs. Without them the gap is 29% to 48% with the lender's price, instead of 17% to 34%.
- **Not too low for everyone:** for grade A, the safest loans, the PD is too high. For grades E to G it is far too low.
- **Setting the PDs again every year does not close the gap.**
- **The risk order holds within each loan age:** in every test year, actual defaults rise from score band 1 to band 5. But the full model ranks no better than the lender's interest rate alone: Gini 0.41 to 0.43 for both on loans issued 2015 to 2017 in their first twelve months, and 0.33 to 0.37 for both on the whole books in the table.
- **US borrowers only:** the method can be reused, but another lender would have to train and test it again on its own loans, with days late for every month.

This is a learning exercise with this project's own reading of the rules, not an approval. Every rule with its paragraph, evidence and status: [docs/basel_rules.md](docs/basel_rules.md).

## SQL analysis

`sql/analysis.sql` answers nine questions about the loan book in SQLite, from simple `GROUP BY` queries to window functions and CTEs. Some of the findings:

- Among 36-month loans that had time to finish, the default rate climbs from 5.4% in grade A to 27.7% in grade E.
- Every grade still made money on those loans before funding costs. Counting all loans in the file, grades E to G seem to lose money, but only because the late loans in the file are the ones that ended early:

| Grade | Loans with time to finish | Default rate | Cash per loan | Cash per loan, all loans in the file |
|---|---|---|---|---|
| A | 7,739 | 5.4% | $996 | $765 |
| B | 11,380 | 11.0% | $1,138 | $707 |
| C | 8,703 | 17.0% | $1,091 | $418 |
| D | 4,261 | 22.8% | $1,125 | $122 |
| E | 1,204 | 27.7% | $831 | -$233 |
| F | 242 | 37.6% | $327 | -$846 |
| G | 25 | 32.0% | $1,714 | -$1,000 |

Grades F and G have few loans here (242 and 25), so their averages are rough. Results by purpose, FICO band and term in `sql/analysis.sql` use all loans and carry the same bias.

## How to run

```sh
pip install -r requirements.txt
python -m unittest discover tests                       # works without the data. Everything else, except create_dashboard.py, needs it: see Data

# model
jupyter notebook notebooks/credit_risk_pipeline.ipynb   # or: python src/credit_risk_pipeline.py data/lending_club_80k.csv
python src/model_choice.py                              # third version, every rule on random splits (about a minute)
python src/fair_test.py                                 # cash and grades on loans with time to finish: the results above
python src/basel_rules.py                               # Basel rules; first download the two full files (650 MB), see src/full_data.py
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
src/make_sample.py                     rebuilds the 80,000-loan sample from the public file
src/full_data.py                       reads the full Lending Club files
src/basel_rules.py                     one-year PD per pool, tests on later years, loss and capital
src/basel_report.py                    the Basel rules as a page
tests/                                 monitoring functions, and a second calculation of the published numbers
sql/load_data.py, sql/analysis.sql     SQL analysis
sql/monitoring.sql                     bad rate by year and grade-mix PSI in SQL
docs/powerbi/                          tables and guide for the Power BI report
docs/                                  dashboard image, HTML and result CSVs
```

Tanakit Tuadpitak, Bachelor of Science in Digital Transformation and Innovation, Thammasat University
