# Basel rules: where this project stands

_Written by `src/basel_rules.py`. Every number comes from the data._

**7 of 28 Basel rules met**, 14 partly, 3 not met, 4 need a real bank.

**Not ready for real use.** More loans defaulted than the PDs said in all three test years, with both models. Within each loan age, the pools put loans in the right order of risk; the model with the lender's price hardly ranks better than that price alone.

This is a learning exercise on US loans. MET is this project's own reading, not an approval. Basel's rules are for banks that ask to use their own estimates for capital; a national supervisor turns them into law. Where Basel leaves a limit to the bank, the limit here is this project's choice.

## 1. Basel rules

| # | Topic | Rule | Basel | Evidence | Status |
|---|---|---|---|---|---|
| 1 | Default | Default = more than 90 days late, or signs the borrower will not pay, such as a write-off | CRE36.68, 36.69 | Counted from the last payment, late loans included. Loans that passed 90 days late and recovered cannot be seen. 1,694 repaid loans had a hardship plan, which may also count. A write-off can come before the 90 days, so some defaults are dated a little late (at least 3,986). | **PARTLY** |
| 2 | PD | PD is the average of past one-year default rates | CRE36.63, 36.82 | The whole book every January, 2008 to 2018: new and running loans. The PDs come from 679,961 loan-years up to 2015. A loan counts once for every January it is on the book. | **MET** |
| 3 | PD | PD of at least 0.05% | CRE32.58 | Lowest pool: 2.18%. | **MET** |
| 4 | PD | At least five years of history | CRE36.82 | 8 years in a row, 2008 to 2015; the third loan year has 6. | **MET** |
| 5 | PD | A fair mix of good and bad years | CRE36.82 | The US recession is there but thin: 10,594 loan-years (7,906 different loans) and 807 defaults in 2008 to 2010, against 357,438 loans in 2015. 41% of those defaults are loans outside the lender's own credit policy, which are almost absent from the later years. The file covers one downturn. | **PARTLY** |
| 6 | PD | Add a margin for likely errors, larger when data are weak | CRE36.67 | Margin = 95% upper bound of the average. Enough for the whole book in 2 of 3 test years with the lender's price and 2 of 3 with borrower facts only. By pool it is too small in 18 and 18 of 45 pool-years. | **PARTLY** |
| 7 | Pools | Pools separate different levels of risk | CRE36.16 | In every test year and loan age, actual defaults rise from band to band: yes with the lender's price, yes with borrower facts only. | **MET** |
| 8 | Pools | Enough loans in each pool, and no pool too large | CRE36.24 | Enough in the test years: at least 420 defaults per pool and year. Not in the years the PDs come from: 107 of 210 pool-years have fewer than 100 (own minimum), and each year counts equally in the PD. Largest pool: 18% of the loans (own maximum 25%). | **PARTLY** |
| 9 | Pools | Take the age of the loan into account | CRE36.17 and footnote 2 | Pools are split by first, second and later years. In 2018 the rates were 6.7%, 9.3%, 8.0%. | **MET** |
| 10 | Pools | Keep late loans apart from the others | CRE36.17 (3) | Known only at the end of the file (2019-03), not for earlier years. The pools mix them. | **NOT MET** |
| 11 | Loss | A PD, a loss rate (LGD) and an amount owed (EAD) per pool | CRE36.17 | PD per pool. One LGD for all pools. EAD is the unpaid principal, without unpaid interest. | **PARTLY** |
| 12 | Loss | LGD is an economic loss: discounted, with collection costs | CRE36.76 | 90% of unpaid principal is lost after recovery fees (114,333 defaults). Recoveries have no dates, so they cannot be discounted, and some may still arrive after the file ends. The first makes the true loss higher, the second lower. | **PARTLY** |
| 13 | Loss | LGD fits a downturn, and is at least 30% | CRE36.83, CRE32.58 | The worst year is used: 94% for defaults in 2009, above the average and the floor. It rests on 346 loans and is not discounted (rule 12). | **PARTLY** |
| 14 | Model | Good predictive power | CRE36.33 (1) | Gini on new loans in their first twelve months, issued 2015 to 2017: 0.41 to 0.43 with the lender's price, 0.26 to 0.29 with borrower facts only. The lender's interest rate alone: 0.41 to 0.43. On the whole books of 2016 / 2017 / 2018: 0.37 / 0.33 / 0.33 with the lender's price, 0.37 / 0.33 / 0.33 for the rate alone. The model adds almost nothing to the rate. | **PARTLY** |
| 15 | Model | Right on average, with no known material bias | CRE36.33 (1) | Actual defaults against PD in 2016 / 2017 / 2018: +17% / +34% / +25% with the lender's price, +10% / +25% / +19% with borrower facts only. Own limit: 10%. Without early loans outside the credit policy the gap is larger: +29% / +48% / +37% and +22% / +38% / +32%. Too low on average, but too high for the safest grades (see weak spots). | **NOT MET** |
| 16 | Model | The inputs make sense | CRE36.25, 36.33 (1) | Inputs that push the wrong way: with the lender's price: revol_util (-0.08), pub_rec (-0.06); borrower facts only: revol_util (-0.03), pub_rec (-0.06). Below 0.05 counts as no effect. | **NOT MET** |
| 17 | Data | Check inputs for accuracy, completeness and fit | CRE36.33 (2) | 27 automatic checks on 2,260,668 loans: 12 find problems. 7 are missing values that the model fills in; 5 are odd values that are only marked, with nobody to review them. | **PARTLY** |
| 18 | Data | The data represent the lender's real borrowers | CRE36.33 (3), 36.66 | Every loan issued to 2014 is used (466,345), finished or not. Scores of later loans are stable (highest PSI 0.07). But the early years hold loans outside the credit policy, and there were no loans to two borrowers before 2015. | **PARTLY** |
| 19 | Testing | Test on loans the model did not see, and on a later period | CRE36.36 (2) | Built on loans and defaults up to December 2015, tested on 2016 to 2018, 2,407,899 loan-years. 38% / 15% / 4% of them are loans already used to build the model, in later years of their life. On the other loans alone, actual defaults against PD: +23% / +34% / +25% and +10% / +23% / +19%. | **MET** |
| 20 | Testing | Say where the model does not work | CRE36.36 (3) | See the table of weak spots below. | **MET** |
| 21 | Testing | Actual defaults fall in the expected range of each grade | CRE36.123 | Range = past swings between years. Inside it: 39 of 45 pool-years with the lender's price, 41 of 45 with borrower facts only. The range is wide, so this is an easy test. An exact test at the 5% level is harder: the rate differs from the PD in 42 and 38 of them, though with this many loans even small gaps count. Outside the range, 10 are above it and 0 below. | **PARTLY** |
| 22 | Testing | Written limits, and raise the estimates when defaults stay higher | CRE36.126 | Limits are in the code. Setting the PDs again every January does not close the gap: +17% / +32% / +19% and +10% / +23% / +15%. | **PARTLY** |
| 23 | Testing | Validate regularly, at least once a year | CRE36.33 (6), 36.123 | One command repeats everything. Nobody runs it on a schedule. | **PARTLY** |
| 24 | Capital | Stress test the capital with at least a mild recession | CRE36.50, 36.51 | On the 9.5 billion USD still owed: every PD times 1.66, as in the worst year seen (2009, when 60% of defaults were loans outside the credit policy). Capital goes from 12.0% to 13.7% and one-year expected loss from 7.2% to 11.9%. One simple scenario, no link to the economy. | **PARTLY** |
| 25 | Governance | People review the model's ratings, and overrides are recorded | CRE36.33 (4) and (5), 36.44 | No approval process exists. | **NEEDS A BANK** |
| 26 | Governance | The board approves the rating system | CRE36.54 | No board. | **NEEDS A BANK** |
| 27 | Governance | An independent unit runs it and an independent audit reviews it every year | CRE36.57, 36.59 | One person built and tested this. | **NEEDS A BANK** |
| 28 | Governance | Used in real decisions for at least three years | CRE36.60, 36.61 | Never used for a real decision. | **NEEDS A BANK** |

## 2. PD against what happened

Each January, every loan on the book that is not in default. A default is dated four months after the last payment, when the loan passes 90 days late. The file shows only the last payment before March 2019, so a payment made after a default moves its date. Loans that start and default inside one calendar year are never on the book in January: 4,439 / 3,623 / 4,438 defaults in 2016 / 2017 / 2018 are not counted here. The PDs come from 2008 to 2015. "Set again" uses every year known by that January.

| Model | Year | Loans | Defaults | Actual | PD | Conservative PD | PD set again |
|---|---|---|---|---|---|---|---|
| With the lender's price | 2016 | 636,337 | 46,145 | 7.25% | 6.21% | 7.84% | 6.21% |
| With the lender's price | 2017 | 836,043 | 70,726 | 8.46% | 6.31% | 7.99% | 6.43% |
| With the lender's price | 2018 | 935,519 | 73,637 | 7.87% | 6.28% | 7.98% | 6.60% |
| Borrower facts only | 2016 | 636,337 | 46,145 | 7.25% | 6.61% | 8.03% | 6.61% |
| Borrower facts only | 2017 | 836,043 | 70,726 | 8.46% | 6.79% | 8.36% | 6.88% |
| Borrower facts only | 2018 | 935,519 | 73,637 | 7.87% | 6.59% | 8.13% | 6.86% |

**Does this depend on the choices made here?** Repeated with the default dated a month earlier or later or by the number of instalments paid, 4 or 10 score bands, 36-month loans only, only loans that were not used to build the model, without early loans outside the credit policy, and with PDs weighted by the number of loans. In every case the actual rate was above the PD, by 6% to 48%, and by up to 54% with weighted PDs. The size changes, the direction does not. The data do not say why defaults rose.

## 3. PD per pool

Band 1 has the lowest risk. The actual rate is for 2016 to 2018 together.

| Model | Band | Age of the loan | PD | Conservative PD | Expected range | Actual | Defaults |
|---|---|---|---|---|---|---|---|
| With the lender's price | 1 | First year | 2.18% | 3.40% | 0.0% to 5.8% | 2.41% | 7,668 |
| With the lender's price | 1 | Second year | 3.87% | 5.18% | 0.2% to 7.6% | 3.93% | 9,031 |
| With the lender's price | 1 | Third year or later | 3.78% | 5.00% | 0.6% to 7.0% | 3.77% | 4,640 |
| With the lender's price | 2 | First year | 3.89% | 4.80% | 1.2% to 6.6% | 4.66% | 11,458 |
| With the lender's price | 2 | Second year | 6.09% | 7.68% | 1.6% to 10.6% | 7.31% | 12,757 |
| With the lender's price | 2 | Third year or later | 5.62% | 8.29% | 0.0% to 12.7% | 6.62% | 6,627 |
| With the lender's price | 3 | First year | 5.41% | 6.38% | 2.5% to 8.3% | 6.76% | 13,363 |
| With the lender's price | 3 | Second year | 8.60% | 11.76% | 0.0% to 17.5% | 9.85% | 14,151 |
| With the lender's price | 3 | Third year or later | 5.62% | 6.36% | 3.7% to 7.6% | 8.43% | 7,563 |
| With the lender's price | 4 | First year | 7.60% | 8.83% | 3.9% to 11.3% | 9.27% | 15,727 |
| With the lender's price | 4 | Second year | 9.82% | 12.23% | 3.0% to 16.6% | 12.67% | 15,976 |
| With the lender's price | 4 | Third year or later | 6.99% | 8.44% | 3.1% to 10.8% | 10.46% | 8,971 |
| With the lender's price | 5 | First year | 9.84% | 10.83% | 6.9% to 12.8% | 15.11% | 29,067 |
| With the lender's price | 5 | Second year | 14.44% | 20.21% | 0.0% to 30.7% | 17.99% | 22,869 |
| With the lender's price | 5 | Third year or later | 9.63% | 11.46% | 4.8% to 14.5% | 12.73% | 10,640 |
| Borrower facts only | 1 | First year | 2.45% | 3.40% | 0.0% to 5.3% | 3.02% | 6,883 |
| Borrower facts only | 1 | Second year | 4.28% | 5.62% | 0.5% to 8.1% | 4.33% | 6,577 |
| Borrower facts only | 1 | Third year or later | 4.06% | 5.69% | 0.0% to 8.4% | 3.90% | 3,256 |
| Borrower facts only | 2 | First year | 4.13% | 4.69% | 2.4% to 5.8% | 5.02% | 10,840 |
| Borrower facts only | 2 | Second year | 6.72% | 8.61% | 1.4% to 12.1% | 7.02% | 10,642 |
| Borrower facts only | 2 | Third year or later | 5.99% | 8.71% | 0.0% to 13.2% | 6.18% | 5,439 |
| Borrower facts only | 3 | First year | 5.09% | 6.51% | 0.8% to 9.3% | 6.59% | 14,485 |
| Borrower facts only | 3 | Second year | 8.61% | 11.74% | 0.0% to 17.5% | 9.13% | 14,398 |
| Borrower facts only | 3 | Third year or later | 5.99% | 7.23% | 2.7% to 9.3% | 7.61% | 7,144 |
| Borrower facts only | 4 | First year | 6.74% | 7.71% | 3.8% to 9.7% | 8.23% | 18,486 |
| Borrower facts only | 4 | Second year | 9.41% | 11.71% | 2.9% to 15.9% | 11.18% | 18,368 |
| Borrower facts only | 4 | Third year or later | 6.49% | 7.28% | 4.4% to 8.6% | 9.29% | 9,448 |
| Borrower facts only | 5 | First year | 9.41% | 10.05% | 7.5% to 11.3% | 11.25% | 26,589 |
| Borrower facts only | 5 | Second year | 12.22% | 15.25% | 3.6% to 20.8% | 14.10% | 24,799 |
| Borrower facts only | 5 | Third year or later | 8.15% | 9.59% | 4.4% to 12.0% | 11.42% | 13,154 |

## 4. Weak spots

Actual defaults against PD, 2016 to 2018. Above 1 = the PD is too low, below 1 = too high.

| Split | Group | Loan-years | Actual | PD, with the lender's price | Actual / PD | PD, borrower facts only | Actual / PD |
|---|---|---|---|---|---|---|---|
| Loan term | 36 months | 1,635,515 | 7.0% | 5.9% | 1.18 | 6.2% | 1.12 |
| Loan term | 60 months | 772,384 | 9.9% | 7.0% | 1.41 | 7.6% | 1.31 |
| Lender's grade | A | 409,789 | 2.4% | 3.3% | 0.72 | 4.6% | 0.52 |
| Lender's grade | B | 710,019 | 5.2% | 4.6% | 1.11 | 6.1% | 0.85 |
| Lender's grade | C | 722,431 | 8.6% | 6.7% | 1.28 | 7.2% | 1.19 |
| Lender's grade | D | 344,690 | 12.5% | 9.4% | 1.33 | 8.0% | 1.56 |
| Lender's grade | E | 160,387 | 16.2% | 10.7% | 1.51 | 8.5% | 1.89 |
| Lender's grade | F | 47,917 | 21.0% | 11.2% | 1.88 | 8.8% | 2.38 |
| Lender's grade | G | 12,666 | 25.3% | 11.1% | 2.29 | 9.0% | 2.82 |
| Age of the loan | First year | 1,124,136 | 6.9% | 5.3% | 1.31 | 5.6% | 1.23 |
| Age of the loan | Second year | 801,514 | 9.3% | 7.8% | 1.19 | 8.4% | 1.11 |
| Age of the loan | Third year or later | 482,249 | 8.0% | 6.1% | 1.31 | 6.3% | 1.27 |
| Applicants | Individual | 2,351,050 | 7.9% | 6.3% | 1.26 | 6.7% | 1.19 |
| Applicants | Joint App | 56,849 | 6.7% | 5.6% | 1.20 | 5.5% | 1.23 |

**Rejected applicants.** 27.6 million applications were rejected, against 2.26 million loans. Up to October 2013, 58% of the rejected ones with a valid score (300 to 850) were below 660, the lowest score among loans of 2009 to 2013. Nobody knows how they would have repaid, so the model must not be used on people the lender turns away today. Later scores are reported to be of another type and are not compared.

## 5. Documents

- [Basel CRE36, minimum requirements for the IRB approach, version of 1 January 2023](https://www.bis.org/basel_framework/chapter/CRE/36.htm?inforce=20230101&published=20221208)
- [Basel CRE32, risk components, version of 1 January 2023](https://www.bis.org/committees/bcbs/basel-framework/81396/chapter.pdf)
- [Basel CRE31, risk weight functions (formula for other retail loans), version of 1 January 2023](https://www.bis.org/committees/bcbs/basel-framework/81395/chapter.pdf)
- [Data: All Lending Club loan data, Kaggle, CC0](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
