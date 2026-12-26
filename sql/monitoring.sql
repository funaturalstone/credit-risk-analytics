-- Portfolio monitoring in SQL (SQLite)
-- Build the database first:  python sql/load_data.py data/lending_club_80k.csv
-- Run everything:            sqlite3 -header -column data/lending_club.db < sql/monitoring.sql
--
-- "Bad" = loan_status 'Charged Off'. The file only holds finished loans, so the
-- bad rate of recent years is not comparable with older years (see M2).


-- M1. Loans, bad rate and change from the year before.
WITH yearly AS (
    SELECT strftime('%Y', issue_d)                  AS issue_year,
           COUNT(*)                                 AS loans,
           100.0 * AVG(loan_status = 'Charged Off') AS bad_rate
    FROM loans
    GROUP BY issue_year
)
SELECT issue_year,
       loans,
       ROUND(bad_rate, 2)                                             AS bad_rate_pct,
       ROUND(bad_rate - LAG(bad_rate) OVER (ORDER BY issue_year), 2)  AS change_pts
FROM yearly
ORDER BY issue_year;


-- M2. The fair comparison: 36-month loans that are fully observed. The file ends in
--     March 2019; a default takes about 5 more months to be recorded (same rule as src/monitoring.py).
SELECT strftime('%Y', issue_d)                            AS issue_year,
       COUNT(*)                                           AS loans,
       ROUND(100.0 * AVG(loan_status = 'Charged Off'), 2) AS bad_rate_pct
FROM loans
WHERE term = '36 months'
  AND date(issue_d, '+41 months') <= '2019-03-01'
GROUP BY issue_year
ORDER BY issue_year;


-- M3. PSI of the grade mix: loans issued up to 2014 against each later year.
--     PSI = sum((current share - reference share) x ln(current share / reference share))
--     Every grade is kept for every year; an empty share is set to 0.0001.
WITH counts AS (
    SELECT CASE WHEN issue_d < '2015-01-01' THEN 'reference'
                ELSE strftime('%Y', issue_d) END AS period,
           grade,
           COUNT(*) AS n
    FROM loans
    GROUP BY period, grade
),
shares AS (
    SELECT p.period, g.grade,
           MAX(0.0001, 1.0 * COALESCE(c.n, 0) / SUM(c.n) OVER (PARTITION BY p.period)) AS share
    FROM (SELECT DISTINCT period FROM counts) AS p
    CROSS JOIN (SELECT DISTINCT grade FROM counts) AS g
    LEFT JOIN counts AS c ON c.period = p.period AND c.grade = g.grade
)
SELECT cur.period                                                           AS issue_year,
       ROUND(SUM((cur.share - ref.share) * LN(cur.share / ref.share)), 4)   AS grade_psi
FROM shares AS cur
JOIN shares AS ref ON ref.grade = cur.grade AND ref.period = 'reference'
WHERE cur.period <> 'reference'
GROUP BY cur.period
ORDER BY cur.period;
