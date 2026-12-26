# The monitoring page in Power BI

![Power BI monitoring page](../powerbi_report.png)

The page was built in Power BI in the browser (app.powerbi.com). It reads `monitoring_powerbi.xlsx` from this repo's main branch, so after a push, Refresh brings in the new numbers. The workbook holds the same tables as `docs/data/monitoring_*.csv`, one named table per sheet. It shows the Logistic Regression model only. These are the steps to build it again.

## 1. Load

Create > Excel > link to the raw GitHub address of `monitoring_powerbi.xlsx` (or choose the file) > select `performance_year`, `like_for_like`, `recalibration` and `data_quality`. No relationships are needed: each visual reads one table.

## 2. Clean up in Power Query

- `performance_year`, `like_for_like`, `recalibration`: keep the rows where `model` is Logistic Regression.
- `performance_year`: in `period`, replace "Benchmark" with "2014 and earlier". Rename `period` to `Loans issued`, `score_psi` to `Score PSI`.
- `like_for_like`: same replacement, and replace "2015" with "Jan-Oct 2015", because only those loans had time to finish. Rename `period` to `Loans issued`, `actual_pct` to `Actual default rate (%)`, `predicted_pct` to `Predicted default rate (%)`, `gini` to `Gini`.
- `recalibration`: rename `actual_pct` to `Actual default rate, newer loans (%)`, `predicted_before_pct` to `Predicted before adjusting (%)`, `predicted_after_pct` to `Predicted after adjusting (%)`.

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
```

Each average covers one row, so it returns that row's value. Never sum Gini values or percentages.

## 4. Visuals

| Visual | Fields | Setting |
|---|---|---|
| Card | The three recalibration measures, `Gini, 2015 loans`, `Highest score PSI` | |
| Clustered column, calibration | X `Loans issued` from `like_for_like`, Y `Predicted default rate`, `Actual default rate` | Sort by `Loans issued`, ascending |
| Clustered column, ranking power | X `Loans issued` from `like_for_like`, Y `Gini, same kind of loans` | Sort by `Loans issued`, ascending |
| Clustered column, score stability | X `Loans issued` from `performance_year`, Y `PSI by year` | Same sort. Axis maximum 0.10, the alert level |

## 5. Style

Design > Import theme > choose `credit_risk_theme.json`. It sets the header band, page colour, card accents, fonts and chart colours. Then add two text boxes (the title and the note under the charts) and set the bar colour of the Gini chart to teal and the PSI chart to purple. Titles name what each chart shows, so readers can draw their own conclusion from the numbers.

## 6. Check it

| Table | Values the page must show |
|---|---|
| `monitoring_recalibration.csv` | 11.5% predicted, 14.4% actual, 14.2% after adjusting |
| `monitoring_like_for_like.csv` | Predicted 13.0, 11.8%. Actual 12.7, 14.7%. Gini 0.32, 0.35 |
| `monitoring_performance_year.csv` | PSI 0.000, 0.039, 0.038, 0.018, 0.054 |

Last checked on 26 December 2026: the page and the picture above show these values.

The 14.2% is a best case: the adjustment used outcomes that a real review would not have had yet. No loan issued in 2016 to 2018 had time to finish, so the yearly `gini` in `performance_year` is not comparable and is left off the page. `gini_status` gives no verdict for those years.
