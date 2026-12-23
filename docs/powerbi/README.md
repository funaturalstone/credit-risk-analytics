# The monitoring page in Power BI

![Power BI monitoring page](../powerbi_report.png)

The page was built in Power BI in the browser (app.powerbi.com) from `monitoring_powerbi.xlsx`, which holds the same tables as `docs/data/monitoring_*.csv`, one named table per sheet. It shows the Logistic Regression model only. These are the steps to build it again.

## 1. Load

Create > Excel > choose `monitoring_powerbi.xlsx` > select `performance_year`, `like_for_like`, `recalibration` and `data_quality`. No relationships are needed: each visual reads one table.

## 2. Clean up in Power Query

- `performance_year`, `like_for_like`, `recalibration`: keep the rows where `model` is Logistic Regression.
- `performance_year`: in `period`, replace "Benchmark" with "2014 and earlier". Rename `period` to `Loans issued`, `gini` to `Gini`, `score_psi` to `Score PSI`.
- `like_for_like`: same replacement, and replace "2016" with "Jan 2016", because only January 2016 loans had time to finish. Rename `period` to `Loans issued`, `actual_pct` to `Actual default rate (%)`, `predicted_pct` to `Predicted default rate (%)`.
- `recalibration`: rename `actual_pct` to `Actual default rate, newer loans (%)`, `predicted_before_pct` to `Predicted before adjusting (%)`, `predicted_after_pct` to `Predicted after adjusting (%)`.

## 3. Measures

```DAX
-- performance_year (format 0.00, PSI by year 0.000)
Lowest yearly Gini =
CALCULATE ( MIN ( performance_year[Gini] ), performance_year[Loans issued] <> "2014 and earlier" )
Highest score PSI = MAX ( performance_year[Score PSI] )
Gini by year = AVERAGE ( performance_year[Gini] )
PSI by year = AVERAGE ( performance_year[Score PSI] )

-- like_for_like (format 0.0%)
Actual default rate = AVERAGE ( like_for_like[Actual default rate (%)] ) / 100
Predicted default rate = AVERAGE ( like_for_like[Predicted default rate (%)] ) / 100

-- recalibration (format 0.0%)
Actual defaults = AVERAGE ( recalibration[Actual default rate, newer loans (%)] ) / 100
Predicted before adjusting = AVERAGE ( recalibration[Predicted before adjusting (%)] ) / 100
Predicted after adjusting = AVERAGE ( recalibration[Predicted after adjusting (%)] ) / 100
```

Each average covers one row, so it returns that row's value. Never sum Gini values or percentages.

## 4. Visuals

| Visual | Fields | Setting |
|---|---|---|
| Card | The three recalibration measures, `Lowest yearly Gini`, `Highest score PSI` | |
| Clustered column, calibration | X `Loans issued` from `like_for_like`, Y `Predicted default rate`, `Actual default rate` | Sort by `Loans issued`, ascending |
| Clustered column, ranking power | X `Loans issued` from `performance_year`, Y `Gini by year` | Sort by `Loans issued`, ascending |
| Clustered column, score stability | X `Loans issued` from `performance_year`, Y `PSI by year` | Same sort. Axis maximum 0.10, the alert level |

## 5. Style

Design > Import theme > choose `credit_risk_theme.json`. It sets the header band, page colour, card accents, fonts and chart colours. Then add two text boxes (the title and the note under the charts) and set the bar colour of the Gini chart to teal and the PSI chart to purple. Titles name what each chart shows, so readers can draw their own conclusion from the numbers.

## 6. Check it

| Table | Values the page must show |
|---|---|
| `monitoring_recalibration.csv` | 11.7% predicted, 14.6% actual, 14.2% after adjusting |
| `monitoring_like_for_like.csv` | Predicted 13.0, 12.0, 11.5%. Actual 12.7, 14.7, 15.1% |
| `monitoring_performance_year.csv` | Gini 0.40, 0.45, 0.41, 0.37, 0.41. PSI 0.000, 0.024, 0.021, 0.010, 0.044 |

The 14.2% is a best case: the adjustment used outcomes that a real review would not have had yet. Most loans issued in 2016 to 2018 had not reached full term, so their Gini is less certain.
