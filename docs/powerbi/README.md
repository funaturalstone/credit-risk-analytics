# The monitoring report in Power BI

**Page 1, "80,000-loan sample":** the monitoring results of `src/run_monitoring.py`.

![Power BI page 1: the 80,000-loan sample](../powerbi_report.png)

**Page 2, "Full file by year":** predicted and actual defaults, Gini and PSI by year on the full file of 2.26 million loans, from `src/basel_rules.py`.

![Power BI page 2: the full loan file by year](../powerbi_report_yearly.png)

The two pages use different loans and a different default measure (page 1: over the life of the loan; page 2: within one year), so their numbers are not meant to match.

The report was built in Power BI in the browser (app.powerbi.com). It reads `monitoring_powerbi.xlsx` from this repo's main branch, so after a push, Refresh brings in the new numbers. The workbook holds the tables of `docs/data/monitoring_*.csv`, plus `full_book_years` and `full_issue_years` with the yearly results from `basel_years.csv` and `basel_issue_years.csv` (model with the lender's price). One named table per sheet. The report shows Logistic Regression only. These are the steps to build it again.

## 1. Load

Create > Excel > link to the raw GitHub address of `monitoring_powerbi.xlsx` (or choose the file) > select `performance_year`, `like_for_like`, `recalibration`, `data_quality`, `full_book_years` and `full_issue_years`. No relationships are needed: each visual reads one table.

## 2. Clean up in Power Query

- `performance_year`, `like_for_like`, `recalibration`: keep the rows where `model` is Logistic Regression.
- `performance_year`: in `period`, replace "Benchmark" with "2014 and earlier". Rename `period` to `Loans issued`, `score_psi` to `Score PSI`.
- `like_for_like`: same replacement, and replace "2015" with "Jan-Oct 2015", because only those loans had time to finish. Rename `period` to `Loans issued`, `actual_pct` to `Actual default rate (%)`, `predicted_pct` to `Predicted default rate (%)`, `gini` to `Gini`.
- `recalibration`: rename `actual_pct` to `Actual default rate, newer loans (%)`, `predicted_before_pct` to `Predicted before adjusting (%)`, `predicted_after_pct` to `Predicted after adjusting (%)`.
- `full_book_years`, `full_issue_years`: no cleaning. Set `Year` and `Loans issued` to text.

## 3. Measures

```DAX
-- performance_year (format 0.000)
Highest score PSI = MAX ( performance_year[Score PSI] )
PSI by year = AVERAGE ( performance_year[Score PSI] )

-- like_for_like (format 0.0%)
Actual default rate = AVERAGE ( like_for_like[Actual default rate (%)] ) / 100
Predicted default rate = AVERAGE ( like_for_like[Predicted default rate (%)] ) / 100

-- like_for_like (format 0.00)
Gini, same kind of loans = AVERAGE ( like_for_like[Gini] )
Gini, 2015 loans =
CALCULATE ( [Gini, same kind of loans], like_for_like[Loans issued] = "Jan-Oct 2015" )

-- recalibration (format 0.0%)
Actual defaults = AVERAGE ( recalibration[Actual default rate, newer loans (%)] ) / 100
Predicted before adjusting = AVERAGE ( recalibration[Predicted before adjusting (%)] ) / 100
Predicted after adjusting = AVERAGE ( recalibration[Predicted after adjusting (%)] ) / 100

-- full_book_years (format 0.0%)
Predicted in the year = AVERAGE ( full_book_years[Predicted (%)] ) / 100
Actual in the year = AVERAGE ( full_book_years[Actual (%)] ) / 100

-- full_issue_years (format 0.00 and 0.000)
Gini by issue year = AVERAGE ( full_issue_years[Gini] )
Score PSI by issue year = AVERAGE ( full_issue_years[Score PSI] )
```

Each average covers one row, so it returns that row's value. Never sum Gini values or percentages.

## 4. Visuals

Page 1:

| Visual | Fields | Setting |
|---|---|---|
| Card | The three recalibration measures, `Gini, 2015 loans`, `Highest score PSI` | |
| Clustered column, calibration | X `Loans issued` from `like_for_like`, Y `Predicted default rate`, `Actual default rate` | Sort by `Loans issued`, ascending |
| Clustered column, ranking power | X `Loans issued` from `like_for_like`, Y `Gini, same kind of loans` | Sort by `Loans issued`, ascending |
| Clustered column, score stability | X `Loans issued` from `performance_year`, Y `PSI by year` | Same sort. Axis maximum 0.10, the alert level |

Page 2 (a copy of page 1 without the cards):

| Visual | Fields | Setting |
|---|---|---|
| Clustered column, one-year defaults | X `Year` from `full_book_years`, Y `Predicted in the year`, `Actual in the year` | Sort by `Year`, ascending |
| Clustered column, ranking power | X `Loans issued` from `full_issue_years`, Y `Gini by issue year` | Sort by `Loans issued`, ascending |
| Clustered column, score stability | X `Loans issued` from `full_issue_years`, Y `Score PSI by issue year` | Same sort. Axis maximum 0.10 |

## 5. Style

Design > Import theme > choose `credit_risk_theme.json`. It sets the header band, page colour, card accents, fonts and chart colours. Then, on each page, add two text boxes (the title and the note under the charts) and set the bar colour of the Gini chart to teal and the PSI chart to purple. Titles name what each chart shows, so readers can draw their own conclusion from the numbers.

## 6. Check it

| Table | Page | Values it must show |
|---|---|---|
| `monitoring_recalibration.csv` | 1 | 11.5% predicted, 14.4% actual, 14.2% after adjusting |
| `monitoring_like_for_like.csv` | 1 | Predicted 13.0, 11.8%. Actual 12.7, 14.7%. Gini 0.32, 0.35 |
| `monitoring_performance_year.csv` | 1 | PSI 0.000, 0.039, 0.038, 0.018, 0.054 |
| `basel_years.csv` | 2 | Predicted 6.2, 6.3, 6.3%. Actual 7.3, 8.5, 7.9% |
| `basel_issue_years.csv` | 2 | Gini 0.37, 0.43, 0.41, 0.41. PSI 0.000, 0.068, 0.062, 0.054 |

Last checked on 26 December 2026: both pages and the pictures above show these values.

## 7. Read it with care

- The 14.2% is a best case: the adjustment used outcomes that a real review would not have had yet.
- Gini on page 1 covers two periods only. No loan issued in 2016 to 2018 had time to finish, so the yearly `gini` in `performance_year` is not comparable and is left off the page. `gini_status` gives no verdict for those years.
- Page 2 can show Gini by year because every loan is judged on its first 12 months. Most loans issued in 2018 had not had 12 months when the data ended, so 2018 has no Gini or PSI there.
- On page 2 the loans issued up to 2014 built the model, so their Gini is not a test on new loans.
- The lender's interest rate alone ranks almost as well as the model: 0.41 to 0.43 for loans issued in 2015 to 2017.
