# Forex Research | First EUR/USD experiment

Research plan and results register, 22 December 2026

**The first experiment is complete.** The multilayer perceptron (MLP) ranked first among the three selected models on the predictive test. The time-band reference, a simple forecast based on the time of day, scored better than all three. The MLP strategy failed both economic criteria.

Complete the ten follow-up analyses in [section 4](#4-research-inventory) and write the final English report in the original private repository. Preserve that version before preparing a separate copy for publication. The studies in [section 8](#8-future-research) fall outside this release.

[Research questions](#1-research-questions) · [Original experiment](#2-original-experiment) · [Additional findings](#3-additional-findings) · [Research inventory](#4-research-inventory) · [Economic robustness](#5-economic-robustness) · [Publication scope](#6-publication-scope) · [Limitations](#7-limitations) · [Future research](#8-future-research)

## 1. Research questions

| Question | What the evidence supports | What remains uncertain |
|---|---|---|
| Do recent prices help forecast which event will occur within four hours? | The exploratory analysis added two inputs to the session flags and barrier distance. These were the change between consecutive 15-minute closes and the latest candle's range. All three models improved their mean Brier scores in all three periods. The range accounted for most of the improvement on the predictive test. | None of the models beat the time-band reference on that test. The result depends on how the forecast represents time. |
| Can the models predict which barrier the price will reach first, given that it reaches one? | None of the 24 model and input combinations showed a clear improvement over a 50/50 forecast on the predictive test. | We have little evidence about very confident predictions because few signals qualified. |
| Did the forecast support a profitable strategy after costs? | The selected MLP averaged +0.0420 net pips per fixed-lot trade. Its 95% interval included zero. Removing the best 11 trades left −265.4051 pips. | The experiment cannot rule out small effects. A positive sample mean for another model does not validate a replacement strategy. |

### How to read the evidence

| Status | Meaning |
|---|---|
| Recorded | The original specification, decision records and reconciliation output document the method or result. The repository contains expected values for regression checks. |
| Exploratory | Earlier analyses produced these figures after the original results were known. The tables preserve them pending a repeatable, versioned analysis. |
| Planned | The ten issues define the checks to run on the existing sample. Their acceptance criteria specify what to verify without prescribing a result. |

Section 2 records the original experiment. Section 3 preserves exploratory results, including comparisons first reported in the [11 December analysis](../analisi-dati-test-2026-12-11.md). Section 5 separates earlier economic observations from planned checks. The original ranking and decision rules remain unchanged.

## 2. Original experiment

### Data and forecast

The [experiment specification](../primo-esperimento.md) and [glossary](../GLOSSARY.md) define the signal, barriers, timing and execution rules. The private archive contains 88,249,811 EUR/USD bid and ask ticks and 82,509 broker bars at 15-minute intervals. The normalized dataset contains 80 files. The archive begins on 3 April 2023 and ends on 28 July 2026. All dates and times below use UTC.

At each eligible 15-minute close, the model estimates the probability of each outcome over the next four hours. The midpoint between bid and ask can reach the upper barrier first, reach the lower barrier first or reach neither. The last outcome is expiry.

Both barriers lie at the same distance from the starting midpoint. For each eligible four-hour window in the preceding four weeks, we measure the largest absolute move from the starting midpoint. The barrier distance is the median of those moves, with a minimum of twice the estimated round-trip trading cost.

| Evaluation period | Purpose | Signals | Upper first | Lower first | Expiry |
|---|---|---:|---:|---:|---:|
| 1 Aug 2024 to 31 Jul 2025 | Four walk-forward validation quarters | 18,844 | 5,015 | 4,906 | 8,923 |
| 1 Aug 2025 to 31 Jan 2026 | Rank the selected candidates | 9,368 | 2,370 | 2,411 | 4,587 |
| 1 Feb to 28 Jul 2026 | Evaluate the strategy after selection | 9,250 | 2,123 | 2,397 | 4,730 |

The validation grid contained 20,348 candidates. Calendar rules excluded 176, unavailable four-hour trend information excluded 1,324, and missing 15-minute prices excluded four. The comparisons use the same eligible signals, even when a model omits a particular input.

Training included only outcomes observable strictly before each boundary. The predictive fit used 42,503 examples. Another ten outcomes were pending at that boundary. The economic fit used 51,881 examples. The last eligible signal occurred at 16:45 on 28 July 2026.

### Selection and scoring

The seven base inputs were the signed change between consecutive 15-minute closes, the high minus low of the latest candle, barrier distance, and four session flags for Sydney, Tokyo, London and New York. The trend variants added four-hour and daily changes. The [selection rule](../adr/0009-versione-per-famiglia.md) retained the base version unless the validation intervals supported adding trend. The [candidate configuration](../../config/predictive_models.json) records the inputs and parameters.

| Family | Selected parameters | Validation Brier | Predictive Brier | Predictive rank |
|---|---|---:|---:|---:|
| MLP | 8 hidden units, 25 epochs | 0.57974 | 0.58059 | 1 |
| Gradient boosting | Depth 2, 50 iterations | 0.58594 | 0.58292 | 2 |
| Multinomial logistic regression | C = 0.1 | 0.58262 | 0.58344 | 3 |
| Time-band reference | Training frequencies in six fixed four-hour UTC bands | 0.58713 | 0.57609 | Outside ranking |
| Overall history | Training frequencies across all hours | 0.63775 | 0.63017 | Outside ranking |

The multiclass Brier score sums the three squared probability errors for each signal and averages over signals. Lower scores are better. The protocol ranked candidates before rounding. It specified both references in advance and used overall history for the primary comparison. The four session flags can overlap. They encode time differently from the six consecutive four-hour bands.

| Predictive test | Brier | Upper contribution | Lower contribution | Expiry contribution |
|---|---:|---:|---:|---:|
| Overall history | 0.63017 | 0.18901 | 0.19116 | 0.25000 |
| Time-band reference | 0.57609 | 0.17816 | 0.18400 | 0.21393 |
| Logistic regression | 0.58344 | 0.18090 | 0.18374 | 0.21880 |
| Gradient boosting | 0.58292 | 0.18075 | 0.18440 | 0.21777 |
| MLP | 0.58059 | 0.18032 | 0.18358 | 0.21670 |
| Logistic regression with trend | 0.58303 | 0.18086 | 0.18377 | 0.21841 |
| Gradient boosting with trend | 0.57994 | 0.18066 | 0.18370 | 0.21558 |
| MLP with trend | 0.57913 | 0.18037 | 0.18301 | 0.21575 |

The [predictive decision record](../adr/0016-classifica-del-test-predittivo.md) reports a favorable result against overall history. The MLP improved the Brier score by 0.04958 with a 95% interval of [0.03748, 0.06180]. The corresponding improvements were 0.04726 [0.03736, 0.05692] for gradient boosting and 0.04674 [0.03499, 0.05782] for logistic regression. The better test scores of the trend variants did not change the selected candidates.

### Economic test

The simulation used spreads from the Pepperstone Razor UK demo feed and commission assumptions for an Italian retail Razor account in euros. Each simulation held at most one position. When flat, the strategy chose the side with the higher positive estimated net value, subject to entry checks. It used the first available quote with zero added latency. The €1,000 account also imposed risk, volume and margin constraints.

| Family | Simulation | Trades | Mean net pips | 95% interval for mean | Total net pips | Maximum drawdown | Final balance |
|---|---|---:|---:|---|---:|---:|---:|
| Logistic regression | One lot | 6 | −7.3694 | [−18.5087, 7.6990] | −44.2162 | 74.70 pips | N/A |
| Gradient boosting | One lot | 271 | +1.0549 | [−1.4238, 3.2939] | +285.8843 | 202.84 pips | N/A |
| MLP | One lot | 212 | +0.0420 | [−2.3693, 2.4965] | +8.8967 | 376.91 pips | N/A |
| Logistic regression | Account | 5 | −3.6513 | [−18.5184, 7.7221] | −18.2565 | €22.53 | €985.80 |
| Gradient boosting | Account | 266 | +0.9474 | [−1.4726, 3.1105] | +252.0041 | €76.98 | €1,113.39 |
| MLP | Account | 206 | −0.1770 | [−2.7543, 2.4058] | −36.4559 | €180.50 | €1,021.11 |

The [economic protocol](../adr/0019-test-economico-indipendente.md) applied two criteria to the first-ranked candidate at one fixed lot. The lower confidence bound for mean net pips had to exceed zero. Total net pips also had to remain positive after removing the best 5% of known trades, rounding the count up. The MLP failed both. The other five series provide context. Position sizing and skipped entries explain why the account balance and the unweighted pip total can move in opposite directions.

The [closing decision](../adr/0026-chiusura-della-specifica-madre.md) records agreement across stages S0 through S32. The [expected results](../../tests/expected_issue2.json) include values measured on earlier runs. Matching those checks establishes consistency with those runs. Synthetic tests and [signal-time replay](../adr/0021-riproduzione-sui-periodi-di-test.md) address separate questions about implementation and timing.

## 3. Additional findings

All results in this section are exploratory. The earlier analysis used the same periods repeatedly. It did not reserve a new test set or adjust intervals for multiple comparisons. Small differences between totals and components reflect rounding.

### 3.1 How much did the choice of reference matter?

Issue `#57` reproduced the figures in this subsection with versioned code. The [verified results](predictive-comparisons.md) add block-length checks and separate the planned comparisons from the retrospective ones.

The paired comparisons use the same signals on both sides. A positive difference favors the second forecast. Earlier analyses used 10,000 resamples of weekly blocks, seed 42, with 95% percentile intervals. The predictive test contained 27 blocks.

| Predictive Brier difference | Mean | 95% interval |
|---|---:|---|
| Gradient boosting minus MLP | +0.00233 | [−0.00291, 0.00846] |
| Logistic regression minus MLP | +0.00285 | [−0.00116, 0.00698] |
| Time-band reference minus logistic regression | −0.00735 | [−0.01925, 0.00753] |
| Time-band reference minus gradient boosting | −0.00683 | [−0.01709, 0.00502] |
| Time-band reference minus MLP | −0.00451 | [−0.01693, 0.01175] |

The original selection rule ranked the MLP first. All five intervals include zero, so the comparisons leave the relative performance of the models and the time-band reference uncertain.

Two additional references grouped barrier distances into five bins using training quantiles at each boundary. One used outcome frequencies within each bin. The other crossed the bins with the six UTC bands. Only previously observable outcomes entered the counts.

| Reference | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| Overall history | 0.63775 | 0.63017 | 0.62037 |
| Distance | 0.63861 | 0.63023 | 0.61780 |
| Time-band reference | 0.58713 | 0.57609 | 0.58374 |
| Time-band reference and distance | 0.58732 | 0.58118 | 0.58631 |

On the predictive test, adding three distance bins to the time-band reference gave a Brier score of 0.57819. With ten bins, the score was 0.58300. The time-band reference alone had the lowest score in each of these comparisons. With three bins in validation, the crossed reference scored better (0.58557 against 0.58713). The economic period column reports Brier scores. Section 2 reports trading results for those dates.

### 3.2 Does the forecast capture movement or direction?

Issue `#58` reproduced the figures in this subsection with versioned code. The [verified results](movement-direction-calibration.md) add paired intervals, block-length checks and predicted against observed frequencies.

Let `U`, `L` and `E` denote the forecast probabilities of upper first, lower first and expiry.

- **Movement.** Score `U + L` against whether either barrier was reached. Use all eligible signals. Its binary Brier score equals the expiry contribution to the multiclass score.
- **Direction.** Score `U / (U + L)` against whether the upper barrier came first. Evaluate only signals with a touch and a positive denominator. A constant 50/50 forecast scores 0.25. We learn which signals qualify only after observing the outcome.
- **Accuracy.** Count which of `U` and `L` was larger and whether that side won. This measure ignores the size of the probability difference. A forecast can have high accuracy and poorly calibrated probabilities.

| Predictive test | Movement Brier, 9,368 signals | Direction Brier, 4,781 touches |
|---|---:|---:|
| Overall history | 0.25000 | 0.24998 |
| Time-band reference | 0.21393 | 0.24995 |
| Logistic regression | 0.21880 | 0.25007 |
| Gradient boosting | 0.21777 | 0.25199 |
| MLP | 0.21670 | 0.25095 |

Expiry accounts for about 67% of the MLP's improvement over overall history, or 0.03330 of 0.04958. Better estimates of touch probability also affect the upper and lower contributions. The remaining share cannot be interpreted as a directional advantage.

The accuracy comparison includes only signals where the price reached a barrier. All five forecasts use this same sample. The always-up and always-down forecasts choose a fixed side in advance. Accuracy ignores entry rules and trading costs.

| Period | Touches | Always up | Always down | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 9,921 | 50.55% | 49.45% | 48.05% | 50.07% | 47.29% |
| Feb to Apr 2025, within validation | 2,461 | 55.02% | 44.98% | 45.18% | 49.98% | 45.14% |
| Predictive test | 4,781 | 49.57% | 50.43% | 49.55% | 47.81% | 49.22% |
| Economic period | 4,520 | 46.97% | 53.03% | 53.45% | 51.24% | 50.93% |

### 3.3 Did stronger preferences identify better forecasts?

Issue `#58` also reproduced the figures in this subsection. The [verified results](movement-direction-calibration.md#confidence) add calibration by side, intervals for the selected calls and a second way of forming the validation fifths, which changes the conclusion for logistic regression.

Directional confidence is `max(U, L) / (U + L)`. The first comparison uses the original candidates. The last column compares the highest and lowest fifths of confidence within each model. The analysis formed the fifths before filtering for touches, so the numbers of evaluated signals differ.

| Predictive test | Mean confidence on touches | Correct | Accuracy | Highest minus lowest fifth, percentage points and 95% interval |
|---|---:|---:|---:|---|
| Logistic regression | 50.81% | 2,369 | 49.55% | +1.05 [−9.09, 13.55] |
| Gradient boosting | 51.92% | 2,286 | 47.81% | −5.09 [−13.67, 4.05] |
| MLP | 51.49% | 2,353 | 49.22% | −4.15 [−12.91, 4.64] |

| Forecast confidence, upper endpoint excluded except at 100% | Logistic regression correct / touches | Gradient boosting correct / touches | MLP correct / touches |
|---|---:|---:|---:|
| 50% to 52% | 2,242 / 4,545 | 1,292 / 2,681 | 1,844 / 3,684 |
| 52% to 55% | 127 / 236 | 927 / 1,938 | 453 / 979 |
| 55% to 60% | No cases | 66 / 153 | 53 / 114 |
| 60% to 70% | No cases | 1 / 9 | 2 / 3 |
| 70% to 100% | No cases | No cases | 1 / 1 |

At 55% or above, gradient boosting favored only the upper barrier and was correct on 67 of 162 touches. The MLP was correct on 14 of 39 upper calls and 42 of 79 lower calls. Logistic regression never reached 55% in the test. The few observations above 60% cannot support a reliable trading threshold.

An always-up forecast agrees with every upper call by construction. To assess gradient boosting's high-confidence upper calls, compare how often the upper barrier came first among selected and unselected signals with a touch.

| Period | Upper calls at or above 55%, including expiries | Upper first / touches among selected | Selected upper rate | Upper rate among other touches |
|---|---:|---:|---:|---:|
| Validation | 1,025 | 293 / 442 | 66.29% | 49.82% |
| Feb to Apr 2025 | 312 | 147 / 203 | 72.41% | 53.45% |
| Apr 2025 | 264 | 134 / 181 | 74.03% | 51.91% |
| Predictive test | 367 | 67 / 162 | 41.36% | 49.86% |
| Economic period | 223 | 43 / 83 | 51.81% | 46.88% |

For February through April, the analysis kept the first selected signal and skipped any others in its four-hour window. Repeating this rule left 52 signals. The price reached a barrier in 27 cases, and the model predicted the correct side in 19.

A separate comparison matched selected touches to other touches on the same day and in the same UTC band. The upper barrier came first in 74.14% of the 174 selected touches with a match. The rate for the other touches was 78.44% after weighting them to match the selected group. This comparison relies on later outcomes within the day. A trader cannot use it to decide whether to enter at signal time.

### 3.4 When did the MLP outperform the time-band reference?

Issue `#61` checked the figures in this subsection with versioned code. The [verified results](validation-test-gap.md) add months, UTC hours, five seeds, overlapping windows and block lengths. They correct one score and replace the volatility figures. The midpoint change by period was not measured there and remains unverified.

The MLP's largest advantage over the time-band reference came in the validation quarter covering February through April 2025. The MLP also had its worst validation score that quarter.

| Period | Signals | MLP Brier | Time-band reference Brier |
|---|---:|---:|---:|
| Aug to Oct 2024 | 4,810 | 0.55324 | 0.54240 |
| Nov 2024 to Jan 2025 | 4,636 | 0.59037 | 0.59776 |
| Feb to Apr 2025 | 4,602 | 0.60082 | 0.62467 |
| May to Jul 2025 | 4,796 | 0.57581 | 0.58570 |
| Full validation | 18,844 | 0.57974 | 0.58713 |
| Predictive test | 9,368 | 0.58059 | 0.57609 |
| Economic period | 9,250 | 0.57962 | 0.58374 |

Volatility here means the sample standard deviation in pips of the midpoint change between the two latest 15-minute closes, over the evaluable signals of the period. Barrier distance reflects the preceding four weeks.

| Period | Volatility in pips | Mean distance in pips | Midpoint change in pips, unverified |
|---|---:|---:|---:|
| Validation | 6.16 | 21.52 | +598 |
| Feb to Apr 2025 | 7.42 | 25.75 | +1,076 |
| Apr 2025 | 10.00 | 32.39 | +505 |
| Predictive test | 4.77 | 18.16 | +429 |
| Economic period | 4.60 | 18.49 | −466 |

For August 2024 through January 2025, the time-band reference scored 0.56957 and the MLP scored 0.57147. For February through July 2025, the time-band reference scored 0.60478 and the MLP scored 0.58806. Two observations of the same calendar months cannot establish annual seasonality.

The analysis split validation signals into thirds by barrier distance and applied the same cutoffs to the predictive test. Section 3.1 used training data alone to define its bins.

| Distance per side | Validation signals | Predictive signals | Validation MLP | Validation time-band reference |
|---|---:|---:|---:|---:|
| Below 19.15 pips | 6,279 | 5,491 | 0.57315 | 0.57293 |
| 19.15 to below 23.60 pips | 6,218 | 3,876 | 0.58754 | 0.59034 |
| At least 23.60 pips | 6,347 | 1 | 0.57861 | 0.59804 |

The widest group accounted for about 89% of the net validation advantage. February through April accounted for about 79%, and April alone for about 61%. These groups overlap. Each share uses the sum of paired score differences in that subset divided by the sum across validation. Excluding April from scoring reduced the overall advantage from 0.00739 to 0.00318.

#### April 2025 in detail

| Measure | 1 to 15 April | 16 to 30 April |
|---|---:|---:|
| Signals | 806 | 802 |
| Volatility in pips | 11.63 | 8.02 |
| Mean distance in pips | 26.70 | 38.10 |
| Observed touch rate | 81.39% | 32.29% |
| Mean touch forecast, time-band reference | 52.09% | 52.15% |
| Mean touch forecast, MLP | 50.01% | 32.78% |
| Mean touch forecast, MLP without distance | 64.31% | 59.78% |
| Brier, time-band reference | 0.78501 | 0.61917 |
| Brier, MLP | 0.78957 | 0.50934 |
| Brier, MLP without distance | 0.67861 | 0.64114 |

In the first half of April, the MLP without distance scored 0.67861 and the full MLP scored 0.78957. In the second half, the full MLP scored 0.50934 and the MLP without distance scored 0.64114. The order reversed for all five initializations. Across April, the full MLP scored 0.64980, the MLP without distance scored 0.65992 and the time-band reference scored 0.70230.

On 18, 25, 29 and 30 April, the price reached a barrier on only 23 of 288 signals. Those dates accounted for about 58% of the MLP's net validation advantage over the time-band reference.

A plausible explanation is that the trailing distance remained wide after volatility fell. Agreement between two period averages cannot establish calibration at individual signals. The MLP favored the lower barrier on all 915 April signals that actually touched a barrier, while 515 touched the upper one first.

### 3.5 Which inputs helped?

Issues `#59` and `#60` reproduced the figures in this subsection with versioned code. The [verified results](input-contributions.md) add intervals for every input set, direction in all three periods, the position of the parameters in their grids and the five seeds at each training boundary. Their validation intervals differ slightly from the ones below, which drew blocks within each quarter.

The ablation study refitted each family with eight input sets. It preserved the target barriers, sample, temporal boundaries and selected hyperparameters. Removing distance hid it from the model while leaving the outcome definition intact. Each fit used only its own training data to standardize price inputs for logistic regression and the MLP. Gradient boosting used unscaled inputs.

Here, **change** means the signed difference between the two latest 15-minute closes. **Range** means the latest high minus low. **Recent prices** means change and range together. **Sessions** means the four market flags. Each cell below gives the Brier scores in the order **logistic regression / gradient boosting / MLP**, using seed 42 where applicable.

| Inputs | Validation | Predictive test | Economic period |
|---|---|---|---|
| All seven inputs | 0.58262 / 0.58594 / 0.57974 | 0.58344 / 0.58292 / 0.58059 | 0.58078 / 0.58322 / 0.57962 |
| Without distance | 0.59125 / 0.58677 / 0.58516 | 0.58441 / 0.58292 / 0.58053 | 0.58606 / 0.58497 / 0.58394 |
| Sessions only | 0.59708 / 0.59148 / 0.59145 | 0.58861 / 0.58461 / 0.58499 | 0.59169 / 0.58706 / 0.58693 |
| Sessions and distance | 0.59416 / 0.59278 / 0.59045 | 0.58863 / 0.58477 / 0.58491 | 0.58937 / 0.58586 / 0.58765 |
| Without change | 0.58257 / 0.58594 / 0.58316 | 0.58344 / 0.58292 / 0.58129 | 0.58077 / 0.58323 / 0.57881 |
| Without range | 0.59424 / 0.59040 / 0.58639 | 0.58864 / 0.58439 / 0.58466 | 0.58936 / 0.58532 / 0.58419 |
| Recent prices and distance | 0.59620 / 0.60354 / 0.59551 | 0.60436 / 0.60112 / 0.60088 | 0.59151 / 0.59232 / 0.59056 |
| Recent prices only | 0.61355 / 0.61066 / 0.61217 | 0.60769 / 0.60302 / 0.60252 | 0.59810 / 0.59720 / 0.59687 |

The original validation predictions matched the saved probabilities for all three families on all 18,844 signals in the exploratory rerun. None of the 24 combinations scored below the time-band reference of 0.57609 on the predictive test. A lower score for an exploratory variant in another period does not change the original ranking.

#### How much did recent prices add to sessions and distance?

Positive values show how much adding the last candle reduced the Brier score relative to sessions and distance alone. Each bracket shows a paired 95% weekly block interval.

| Family | Validation | Predictive test | Economic period |
|---|---|---|---|
| Logistic regression | +0.01154 [0.00603, 0.01862] | +0.00519 [0.00052, 0.01233] | +0.00858 [0.00451, 0.01361] |
| Gradient boosting | +0.00684 [0.00242, 0.01212] | +0.00185 [−0.00110, 0.00614] | +0.00264 [0.00046, 0.00509] |
| MLP | +0.01071 [0.00615, 0.01587] | +0.00431 [−0.00161, 0.01258] | +0.00803 [0.00389, 0.01305] |

All nine point estimates favor the full input set. Only logistic regression has an interval entirely above zero on the predictive test. The next comparison removes one input group at a time. These differences depend on which other inputs remain, so adding them together would double count interactions.

| Removed group | Predictive Brier increase, logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Sessions | +0.02092 | +0.01820 | +0.02029 |
| Range | +0.00520 | +0.00147 | +0.00406 |
| Distance | +0.00097 | +0.00001 | −0.00006 |
| Change | +0.00001 | +0.00000 | +0.00070 |

#### How much did distance alone contribute?

The following comparisons hold the remaining six inputs fixed. Each entry is the Brier score without distance minus the full score, with a paired 95% weekly block interval. The logistic regression results give the clearest evidence for a benefit in validation and the economic period. All three predictive-test intervals include zero.

| Family | Validation | Predictive test | Economic period |
|---|---|---|---|
| Logistic regression | +0.00863 [0.00167, 0.01637] | +0.00097 [−0.00236, 0.00535] | +0.00528 [0.00132, 0.00938] |
| Gradient boosting | +0.00083 [−0.00352, 0.00512] | +0.00001 [−0.00174, 0.00201] | +0.00175 [−0.00027, 0.00389] |
| MLP | +0.00542 [−0.00443, 0.01526] | −0.00006 [−0.00361, 0.00436] | +0.00432 [−0.00128, 0.01003] |

#### Did the inputs help predict direction?

| Inputs | Direction Brier, logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| All seven inputs | 0.25007 | 0.25199 | 0.25095 |
| Without distance | 0.25006 | 0.25178 | 0.25141 |
| Sessions only | 0.24989 | 0.25013 | 0.25035 |
| Sessions and distance | 0.24998 | 0.25075 | 0.25114 |
| Without change | 0.25006 | 0.25199 | 0.25198 |
| Without range | 0.24999 | 0.25073 | 0.25135 |
| Recent prices and distance | 0.25012 | 0.25098 | 0.25041 |
| Recent prices only | 0.25007 | 0.25020 | 0.25065 |

On the 4,781 predictive touches, a few estimates fell just below 0.25. No paired interval established a directional advantage over 50/50. In the economic period, logistic regression with recent prices and distance scored 0.24943. With two-week blocks, the interval for the estimated advantage included zero. The apparent advantage did not recur in validation or on the predictive test.

#### How sensitive was the MLP to initialization?

Removing an input changes the size and initialization of the first layer. The exploratory analysis repeated every MLP configuration with seeds 42 through 46. The table gives the mean increase in Brier after removing the indicated inputs across the five fits per configuration.

| Removed inputs | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| Sessions | +0.01631 | +0.01967 | +0.01134 |
| Distance | +0.00745 | +0.00042 | +0.00442 |
| Range | +0.00892 | +0.00391 | +0.00484 |
| Change | +0.00185 | +0.00022 | −0.00032 |
| Change and range together | +0.01284 | +0.00541 | +0.00831 |

Removing sessions or range increased the score for every seed and period. This does not hold for every validation quarter. Without sessions, four of the five seeds scored better from February to April 2025. Without range, one seed scored better in that quarter and another from May to July 2025. The effect of change varied. With distance held at zero after standardization and all seven input positions retained, the seed 42 MLP scored 0.58755, 0.58078 and 0.58325 respectively. Repeated seeds check initialization sensitivity on the same market history.

## 4. Research inventory

Issue numbers refer to the original private GitHub repository. The last column links each analysis to the numbered observations in the [December review](../analisi-dati-test-2026-12-11.md). Some observations inform more than one analysis.

| Issue | Group | What to verify | Blocked by | December observations |
|---|---|---|---|---|
| `#57` | RES-01 | Reconcile the predictive ranking and the choice between base and trend versions. Use paired intervals to compare candidates with each other and with the two original references. Check sensitivity to distance bins. | None | 2, 3, 10 |
| `#58` | RES-02 | Separate movement from direction. Check the two sample sizes, accuracy, confidence groups, calibration by outcome and sensitivity to overlapping windows. | None | 15 |
| `#59` | RES-03a | Reproduce eight input sets for each of the three model families on identical signals. Check the original predictions and identify selections at the edges of the parameter grids. | None | 9 |
| `#60` | RES-03b | Repeat the MLP comparisons with seeds 42 through 46. Compare removing distance with setting it to zero after standardization while keeping the first layer the same size. | `#59` | 9 |
| `#61` | RES-04 | Compare the MLP and the time-band reference across periods, volatility levels and barrier distances. Measure how much April 2025 contributed to the validation gap and check the result across seeds. | `#59`, `#60` | 13 |
| `#62` | RES-05a | Evaluate both economic criteria across the six simulations. Compare the full results with totals after removing the best trade or the best 5%. | None | 1, 8 |
| `#63` | RES-05b | Explain entry counts and the concentration of returns by period, hour and side. Compare net pips, returns relative to barrier distance and account balances. | None | 4, 5, 7, 8, 11 |
| `#64` | RES-05c | Measure the effect of extra costs on completed trades. Assess whether the data support a separate replay with different entry or execution assumptions. | None | 12 |
| `#65` | RES-05d | Compare one-lot model strategies with always-long, always-short and 16:00 UTC short rules under the same execution assumptions. | None | 4 |
| `#66` | RES-05e | Estimate detectable effects and sample requirements using the six series. Check dependence across economic weeks and distinguish mean precision from the probability of passing both criteria. | `#62` | 6, 14 |

The [replay decision](../adr/0021-riproduzione-sui-periodi-di-test.md) and [closing decision](../adr/0026-chiusura-della-specifica-madre.md) resolve the replay check that was pending in December. Issue `#61` uses that evidence to explain what the original checks establish.

### Evidence needed to cite a result

1. Preserve the original specification, candidate choices and recorded results. Check the sample counts, outcome totals and date boundaries before comparing scores.
2. Test formulas and edge cases with synthetic examples. Commit the procedure before citing its measurements. Record the source revision, exact command, eligible sample, exclusions, parameters and output. Follow the [measurement conventions](../adr/0020-controlli-dalla-retrospettiva-del-13.md). Use earlier in-memory figures for comparison only.
3. For paired comparisons, align signal timestamps and labels. Keep validation blocks inside their quarters. Report the resampling seed, number of defined draws, effect size and interval. Show whether two-week and four-week blocks alter the conclusion.
4. Explain discrepancies before replacing a figure. Record the outcome of each acceptance criterion and the repository checks. Keep unverified figures out of headline claims. Repeating an analysis on the same sample leaves its exploratory status unchanged.

### Where to find the original evidence

| Source | What to check |
|---|---|
| [Reconciliation pipeline](../../src/forex_prediction/reconcile/pipeline.py) and [report command](../../src/forex_prediction/reconcile/cli.py) | The private run of `uv run forex-issue2 reconcile` generates `artifacts/issue2_report.md` and the three families' validation predictions. The command writes local outputs and requires the normalized dataset. |
| [Brier calculations](../../src/forex_prediction/brier.py), [time splits and preprocessing](../../src/forex_prediction/walkforward.py) and [block intervals](../../src/forex_prediction/blocks.py) | Check training eligibility, reference frequencies, score definitions and resampling boundaries. |
| [Predictive test](../../src/forex_prediction/predictive_test.py) and [economic test](../../src/forex_prediction/economic_test.py) | Check the candidate fits, order of selection and interpretation of the fixed-lot criteria. |
| [Private-data import](../../src/forex_prediction/ingest.py) and [dataset checks](../../src/forex_prediction/dataset.py) | Check provenance, file integrity and time conversion on the private copy. |

The report and predictions live under the ignored `artifacts/` directory. The original reconciliation command does not produce the exploratory tables in section 3. The private archive and the local training cache do not belong in the public repository.

## 5. Economic robustness

The priority is to explain the six original simulations. The ablation study did not run new trading strategies. The exploratory figures below come from the [economic observations recorded on 11 December](../analisi-dati-test-2026-12-11.md). The original report applies the two pass criteria only to the first-ranked fixed-lot model.

Issue `#62` applied both criteria to all six series. None of them satisfies either one. The [economic robustness report](economic-robustness.md) gives the totals without the best trades, the intervals and the effect of volume on the euro results. It confirmed the logistic trade count and undefined draws below, and the gradient boosting totals without the best 14 trades.

Issue `#63` checked where the results were earned and why entries fell. The [trade concentration report](trade-concentration.md) confirmed the figures below on signals, entries, hours, sides and months. It traces the logistic drop mainly to the shorter period and the forecasts. The effect of barrier distance changes sign between validation quarters, so its small average does not rule it out. The cost figures and all interpretations remain exploratory.

Issue `#64` measured what an extra 0.2, 0.5 or 1.0 pips per trade would do. The [cost sensitivity report](cost-sensitivity.md) confirmed the cost figures below. With the same trades, the MLP at one lot is already negative at +0.2 pips, while gradient boosting at one lot stays slightly positive at +1.0. When the simulations decide again with the extra cost, gradient boosting at one lot also turns negative at +1.0 and logistic regression opens no trade. The gradient boosting account turns negative sooner: at +0.5 when replayed (−40.45 pips, −2.60 EUR) and at +1.0 with the same trades (−14.00 pips, −13.38 EUR). These results rest on few trades in one period. The extra costs are assumptions, and the effect of an order delay was not measured.

Issue `#65` compared the three one-lot strategies with three fixed rules: always long, always short, and short from 16:00 to 16:59 UTC. The [simple rules report](simple-rules.md) shows that all three rules lost money, by 1,366.47, 187.57 and 93.24 pips. Each model has a higher total than always long, with an interval entirely above zero. For the mean per trade, only the gradient boosting interval is entirely above zero. The MLP mean is higher but inconclusive, and the logistic regression mean is lower and also inconclusive. All comparisons with the two selling rules are inconclusive. Exposure differs widely, so a higher total can simply reflect fewer trades. The hour was chosen on these same data, so its result is exploratory. A rule using only the 16:00 signal was described but not calculated.

Issue `#66` estimated what the sample could detect. The [economic power report](economic-power.md) shows that the MLP at one lot would need a true advantage of about 3.28 net pips per trade for an 80% chance of a 95% interval above zero. With an advantage of 1 pip that chance is 23%, and it is optimistic: with no advantage the MLP would still pass 11.7% of the time instead of 2.5%. Detecting 1 pip with 80% power would take about 320 weeks. Passing both criteria with that power is not reachable at 0.5 or 1 pip, because removing the best 5% of trades costs about 1.3 pips per trade. Logistic regression has too few trades for an estimate. No dependence between economic weeks was detected, which does not prove that they are independent. The original decision does not change.

### Observations to reproduce

- **Logistic regression.** The fixed-lot strategy took six trades in four of 26 weeks. Its bootstrap produced 145 undefined draws out of 10,000. Only six of 9,212 signals observed while flat had positive estimated net value. Compare this with 854 fixed-lot entries in validation before explaining the drop.
- **Gradient boosting.** The best 14 fixed-lot trades contributed about 359.09 pips. Removing them left −73.21 pips. Removing the best 14 account trades left −107.86 pips. Excluding March and April 2026 left 100 fixed-lot trades totaling −21.45 pips.
- **MLP.** The 107 short trades contributed about +272.50 pips and the 105 long trades −263.60 pips. Of the 212 entries, 83 occurred between 16:00 and 17:00 UTC, including 79 shorts. That hour contributed +254.46 pips. The other entries lost 245.56 pips. March alone contributed −305.61 pips.
- **Costs.** Before commissions but after simulated spread, gradient boosting earned 449.90 pips and the MLP 136.90 pips at one lot. Commissions consumed about 164.02 and 128.00 pips respectively. The MLP retained less than nine pips.
- **Period dependence.** In validation the fixed-lot means were −1.0063 pips for logistic regression, −0.2387 for gradient boosting and −1.4661 for the MLP. The best validation Brier coincided with the worst mean net pips. Those forecasts and executed trades have different denominators.

### Planned checks using existing data

| Question | Comparison | Evidence to retain |
|---|---|---|
| Do a few trades account for the result? Answered in the [economic robustness report](economic-robustness.md). | Apply both original criteria descriptively to all six series. Remove the best trade and best 5% separately. | Known and unknown counts, removal count, residual total, mean interval and undefined draws. Keep the primary decision separate. |
| When did the strategy earn or lose money? Answered in the [trade concentration report](trade-concentration.md). | Split by month, week, UTC entry hour and side. Compare validation with the economic test. | Reconcile every split with the full totals. Include zero-entry weeks, drawdowns and results without the most influential periods. |
| How do results compare across different barrier distances? Answered in the [trade concentration report](trade-concentration.md#pips-and-barrier-distance). | For each trade, divide net pips by the barrier distance in pips at signal time. Average these ratios by family, simulation and period. | Report the mean ratio alongside mean net pips, the number of eligible trades and any exclusions. Check that the calculation averages individual ratios before rounding. |
| Why do entries differ? Answered in the [trade concentration report](trade-concentration.md#from-signals-to-trades). | Compare flat signals, expected net value, spread, expired entries, occupied positions, risk and margin exclusions. | Trace the drop in logistic trades and distinguish pip totals from volume-weighted euro outcomes. |
| How sensitive are results to execution assumptions? Answered in the [cost sensitivity report](cost-sensitivity.md), except for order delay. | Stress completed trades by an extra 0.2, 0.5 and 1.0 pip per round trip. Separately test a change to the entry decision or execution timing if feasible. | Label fixed-trade stress separately from a full replay. Avoid charging spread twice. State which costs are assumed. |
| Does the forecast improve on simple trading rules? Only partly answered in the [simple rules report](simple-rules.md): most comparisons are inconclusive. | Compare always-long, always-short and a fixed 16:00 UTC short rule under explicit timing, overlap, exit and cost assumptions. | Define entry eligibility before running the comparisons. Report exposure and trade counts. Mark the hour choice as retrospective. |
| What size of effect could the sample detect? Answered in the [economic power report](economic-power.md), except for logistic regression, which has too few trades. | Specify target effects, significance level and desired power. Account for weekly dependence, sparse entries and the separate trimmed-total rule. | Report uncertainty for each family and distinguish precision of a mean from probability of passing both criteria. |

The December review's estimate of roughly 1,000 trades used a dispersion of about 17 pips and a mean near one pip. It illustrates the scale required for a normal-approximation interval to clear zero at the assumed mean. At that size power is only about 50%, as the [economic power report](economic-power.md#why-1000-trades-would-not-be-enough) explains. The original economic report reused dependence checks from validation. The same report adds a [check on economic weeks](economic-power.md#sample-and-dependence).

## 6. Publication scope

> **Status of this section.** This was the plan as of 22 December 2026. The original repository was later closed without a separate data backup. This copy starts a new Git history instead of sanitizing the old one. It leaves out the market data, the original commits and tickets, and most of the work plans.

1. Complete all ten issues in the private repository. Write the final English report, separating the original decisions from the exploratory findings. Preserve the original S0 through S32 reconciliation.
2. Back up the original repository with the additional analyses, tests and report. Verify the backup and retain the original commit history and GitHub discussions privately.
3. Prepare **Forex Research** in a separate private repository. Sanitize its history and review the release contents before tagging the first experiment. The proposed tag is `experiment-01-v1.0.0`.
4. Make the release public only after the owner explicitly approves publication.

| Destination | Material |
|---|---|
| English README and article | Research questions, data provenance, temporal split, primary and time-band references, movement versus direction, fixed-lot outcome, uncertainty and limitations. Explain the role of AI in development. Select only verified figures. |
| Public research documentation | Original protocol, decision records and glossary in their original language. English results, checked aggregate tables, sample counts, sensitivity analyses and links to versioned procedures where available. |
| Private archive | Original Git and hosting metadata, broker ticks and bars, source manifests, personal paths, caches, raw logs, per-signal predictions and unreviewed working notes. |
| Later work | The studies in section 8 and any redesign of the research environment. |

Review broker rights and any quoted market data before publication. A public reader should be able to trace the method and inspect the evidence. Exact replication requires lawful access to the original data. The first release does not require a replacement feed or a public demo. The current plan leaves the project without an open-source license.

## 7. Limitations

- The data cover one currency pair, one demo feed and a limited set of market conditions. UK demo spreads and Italian account assumptions have not been compared directly with live execution.
- A forecast every 15 minutes with a four-hour horizon creates overlapping observations. Weekly blocks help preserve local dependence. The count of signals overstates the number of independent price movements.
- The validation period influenced configuration selection. Later analyses revisited the predictive and economic periods. Subgroups, dates, confidence thresholds and ablations chosen after inspection can make apparent effects look stronger.
- The three-class Brier score rewards probability estimates for expiry. A directional score conditional on a touch answers a different question. Neither metric incorporates transaction costs, exposure or the path of a position.
- A result that includes zero in its interval leaves the comparison unresolved. It cannot establish that the models are equivalent or that direction is unpredictable in general.
- The public record should distinguish checks derived from the specification, reproduction of previous runs and independent tests of the implementation. The original archive remains private.

## 8. Future research

Possible follow-up studies include hourly spread distributions, shifts in input distributions, confusion matrices and feature attribution. Further trading diagnostics include trade duration, profit factor, win/loss ratios and losing streaks. The current release already covers probability calibration under `#58`.

For a new experiment, define the directional metric, time-based references, minimum relevant effect, costs and evaluation horizon before looking at new outcomes. Test whether the order of recent candles adds information beyond their range and the session flags. Consider other pairs, alternative feeds and exit policies as separate studies.

Any independent test of a model or strategy chosen after these analyses requires previously unseen data after 28 July 2026. The first experiment stands on its own. Whether a future modular research environment will use this repository or a new one remains open.
