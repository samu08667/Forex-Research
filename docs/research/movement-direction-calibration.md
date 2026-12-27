# Movement, direction and calibration

Results for issue `#58` (RES-02), 23 December 2026. This page checks the exploratory figures in sections [3.2](research-plan.md#32-does-the-forecast-capture-movement-or-direction) and [3.3](research-plan.md#33-did-stronger-preferences-identify-better-forecasts) of the research plan and observation 15 of the [December review](../analisi-dati-test-2026-12-11.md).

- **Movement: in all three periods and in each validation quarter, every model predicted whether the price would touch a barrier better than overall history. Against the time bands, no interval over a whole period separates the models from the reference, and the quarters disagree: the bands did better than logistic regression in August to October 2024, while logistic regression and the MLP did better than the bands in February to April 2025.**
- **Direction: no model showed an advantage over a 50/50 forecast in any period or validation quarter. Over whole periods, two scored worse at every block length, the MLP in validation and gradient boosting on the predictive test.**
- **Confidence: no comparison between the highest and lowest confidence fifths showed that calls in the highest were more accurate, and for logistic regression in validation the conclusion depends on how the fifths are formed. The advantage of gradient boosting's upper calls at 55% confidence or above in validation depends on block length and does not appear on the predictive test.**

Every comparison on this page is retrospective and exploratory. The periods had already been inspected, and the intervals are not adjusted for multiple comparisons. Nothing here changes the ranking, the selected versions or the economic decision.

## Definitions

`U`, `L` and `E` are the forecast probabilities of upper first, lower first and expiry. The three models are the selected versions, without trend. The two references are the original ones, overall history and time bands.

| Term | Rule |
|---|---|
| Movement | Score `U + L` against whether either barrier was touched, on all evaluable signals. |
| Direction | Score `U / (U + L)` against whether the upper barrier came first, only on touches with `U + L > 0`. Touches with a zero sum are excluded and counted. A constant 50/50 forecast scores 0.25. |
| Call | The side with the larger probability. A tie counts in the direction score but is not a call, so it leaves accuracy and the confidence classes. |
| Directional confidence | `max(U, L) / (U + L)`. |
| Confidence fifths | Edges are the 20%, 40%, 60% and 80% quantiles of a model's confidence on all signals of the period, before filtering for touches. A value equal to an edge goes to the upper fifth. |
| Confidence classes | Edges at 50%, 52%, 55%, 60%, 70% and 100%. The lower endpoint is included and the upper one excluded, except at 100%. |
| Sparse group | Fewer than 30 touches, or touches in fewer than 10 weeks. This is only a warning. No group was removed. |
| High-confidence upper calls | Gradient boosting signals with `U > L` and confidence of at least 55%. The comparison group is every other touch in the same period. |
| Non-overlapping windows | In time order, keep a selected signal at `t` and skip the others through `t + 4 h` inclusive, because the outcome window includes its expiry. Filter for touches afterwards. |
| Matching | Cells are a UTC day crossed with a four-hour UTC band. Keep selected touches in cells that also contain another touch. Average the cell rates of the other touches, weighted by the selected touches in each cell. |

For four rules that the issue left open, each variant was run against a figure already in the research plan. The variant that reproduced it was kept.

| Rule | Variant kept | Alternative | Earlier figure |
|---|---|---|---|
| Fifths | Quantile edges: −5.09 points | Equal ranks: −4.42 points | −5.09, gradient boosting, predictive test |
| Selection at 55% | Upper calls only: 203 touches | Both sides: 268 touches | 203, February to April 2025 |
| Four-hour windows | Signal at exactly `t + 4 h` skipped: 52 signals, 27 touches, 19 correct | Signal kept: 54, 31 and 23 | 52, 27 and 19 |
| Matching weights | Weighted by selected touches: 78.44% | Unweighted: 67.32% | 78.44% |

These measurements come from `uv run python docs/superpowers/plans/2026-12-23-issue-58-misure.py` at commit `af802a0`.

The issue also left the threshold for sparse groups open. The limits of 30 touches and 10 weeks are a choice made for this analysis, with the size of each group already known. No earlier figure tests them. They decide only which groups carry the warning and are shown without rates.

**One choice was not settled by the earlier figures.** Validation has four fits per model, one for each training boundary, so its fifths can use edges from the whole period or from each boundary separately. The predictive and economic periods have a single boundary, where the two rules coincide. The main reading here uses whole-period edges, and the boundary reading always appears next to it. Both results were known before this choice was made. For logistic regression in validation they lead to different conclusions, as shown [below](#confidence).

## Movement

Movement error equals the expiry error of the three-outcome score. The probabilities sum to one, so `U + L` misses a touch by exactly as much as `E` misses an expiry. The largest gap on any signal was 4.4e-16, which is numerical rounding. The scores below are therefore also the expiry contributions.

| Period | Signals | Touches | Overall history | Time bands | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 18,844 | 9,921 | 0.24957 | 0.21552 | 0.21235 | 0.21393 | 0.20996 |
| Predictive test | 9,368 | 4,781 | 0.25000 | 0.21393 | 0.21880 | 0.21777 | 0.21670 |
| Economic period | 9,250 | 4,520 | 0.25079 | 0.22633 | 0.22457 | 0.22616 | 0.22344 |

A positive difference favors the model. The issue did not ask for intervals on movement. They were added so that the answer on movement rests on the same evidence as the answer on direction.

| Period | Movement Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| Validation | Overall history minus logistic regression | +0.03722 | [0.02934, 0.04504] | [0.02930, 0.04535] | [0.02790, 0.04709] |
| Validation | Overall history minus gradient boosting | +0.03564 | [0.02820, 0.04320] | [0.02714, 0.04440] | [0.02578, 0.04586] |
| Validation | Overall history minus MLP | +0.03961 | [0.03109, 0.04803] | [0.03066, 0.04848] | [0.02920, 0.05045] |
| Predictive test | Overall history minus logistic regression | +0.03121 | [0.02338, 0.03857] | [0.02304, 0.03903] | [0.02331, 0.03895] |
| Predictive test | Overall history minus gradient boosting | +0.03224 | [0.02566, 0.03858] | [0.02568, 0.03858] | [0.02662, 0.03827] |
| Predictive test | Overall history minus MLP | +0.03331 | [0.02546, 0.04118] | [0.02588, 0.04042] | [0.02670, 0.04013] |
| Economic period | Overall history minus logistic regression | +0.02621 | [0.01503, 0.03722] | [0.01780, 0.03490] | [0.01622, 0.03734] |
| Economic period | Overall history minus gradient boosting | +0.02463 | [0.01443, 0.03442] | [0.01778, 0.03133] | [0.01678, 0.03282] |
| Economic period | Overall history minus MLP | +0.02734 | [0.01584, 0.03856] | [0.01889, 0.03635] | [0.01745, 0.03893] |
| Validation | Time bands minus logistic regression | +0.00317 | [−0.00307, 0.00972] | [−0.00426, 0.01113] | [−0.00341, 0.01055] |
| Validation | Time bands minus gradient boosting | +0.00159 | [−0.00354, 0.00685] | [−0.00450, 0.00769] | [−0.00338, 0.00699] |
| Validation | Time bands minus MLP | +0.00556 | [−0.00061, 0.01208] | [−0.00151, 0.01331] | [−0.00060, 0.01276] |
| Predictive test | Time bands minus logistic regression | −0.00486 | [−0.01277, 0.00503] | [−0.01231, 0.00541] | [−0.01225, 0.00599] |
| Predictive test | Time bands minus gradient boosting | −0.00383 | [−0.01070, 0.00425] | [−0.01035, 0.00442] | [−0.00924, 0.00541] |
| Predictive test | Time bands minus MLP | −0.00276 | [−0.01089, 0.00797] | [−0.01047, 0.00848] | [−0.00974, 0.00870] |
| Economic period | Time bands minus logistic regression | +0.00176 | [−0.00479, 0.00846] | [−0.00529, 0.00832] | [−0.00747, 0.00979] |
| Economic period | Time bands minus gradient boosting | +0.00017 | [−0.00559, 0.00587] | [−0.00588, 0.00568] | [−0.00771, 0.00692] |
| Economic period | Time bands minus MLP | +0.00289 | [−0.00436, 0.01025] | [−0.00456, 0.01019] | [−0.00660, 0.01189] |

- **Against overall history.** All nine comparisons favor the model at every block length.
- **Against time bands.** All nine comparisons include zero at every block length. The mean favors the models in validation and the economic period, and the time bands on the predictive test. This leaves the comparison unresolved. It does not show that they are equivalent.

A forecast that knows only the four-hour band already captures most of the best model's gain over overall history in validation and the economic period, and more than any model's gain on the predictive test. Over whole periods, the gain therefore cannot be read as evidence that the models anticipate movement beyond the time of day. The validation quarters below do not settle the question either.

### Movement by validation quarter

Whole-period validation averages four quarters, each forecast by a different fit. Each cell shows the mean Brier difference, reference minus model, then the readings with one-week, two-week and four-week blocks. `M` means that the interval lies above zero and favors the model, `R` that it lies below zero and favors the reference, and `0` that it includes zero.

| Quarter | Reference | Logistic regression | Gradient boosting | MLP |
|---|---|---:|---:|---:|
| August to October 2024 | Overall history | +0.05580 (M M M) | +0.05696 (M M M) | +0.06002 (M M M) |
| August to October 2024 | Time bands | −0.01002 (R R R) | −0.00885 (R 0 R) | −0.00580 (0 0 R) |
| November 2024 to January 2025 | Overall history | +0.04433 (M M M) | +0.04166 (M M M) | +0.04509 (M M M) |
| November 2024 to January 2025 | Time bands | +0.00424 (0 0 0) | +0.00157 (0 0 0) | +0.00500 (0 0 0) |
| February to April 2025 | Overall history | +0.02941 (M M M) | +0.02279 (M M M) | +0.02808 (M M M) |
| February to April 2025 | Time bands | +0.01796 (M M M) | +0.01134 (M 0 M) | +0.01663 (M M M) |
| May to July 2025 | Overall history | +0.01920 (M M M) | +0.02075 (M M M) | +0.02491 (M M M) |
| May to July 2025 | Time bands | +0.00116 (0 0 0) | +0.00272 (0 0 0) | +0.00687 (0 0 0) |

These are the intervals for the comparisons with the time bands in which at least one excludes zero:

| Quarter | Movement Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| August to October 2024 | Time bands minus logistic regression | −0.01002 | [−0.01747, −0.00243] | [−0.01884, −0.00148] | [−0.01755, −0.00463] |
| August to October 2024 | Time bands minus gradient boosting | −0.00885 | [−0.01709, −0.00045] | [−0.01862, 0.00013] | [−0.01616, −0.00379] |
| August to October 2024 | Time bands minus MLP | −0.00580 | [−0.01449, 0.00336] | [−0.01544, 0.00469] | [−0.01244, −0.00193] |
| February to April 2025 | Time bands minus logistic regression | +0.01796 | [0.00456, 0.03216] | [0.00017, 0.03320] | [0.00513, 0.03834] |
| February to April 2025 | Time bands minus gradient boosting | +0.01134 | [0.00027, 0.02177] | [−0.00335, 0.02204] | [0.00024, 0.02025] |
| February to April 2025 | Time bands minus MLP | +0.01663 | [0.00329, 0.03221] | [0.00015, 0.03461] | [0.00395, 0.04136] |

- **Against overall history.** All twelve comparisons favor the model at every block length.
- **Against time bands, August to October 2024.** The bands did better than logistic regression at every block length. For gradient boosting and the MLP the reading also favors the bands, but it depends on block length.
- **Against time bands, February to April 2025.** Logistic regression and the MLP did better than the bands at every block length. For gradient boosting the two-week interval includes zero.
- **Against time bands, the other two quarters.** All six comparisons include zero at every block length.

The whole-period result against the time bands therefore hides quarters with opposite signs. February to April 2025 is the only quarter in which any model did better than the bands at every block length. This is limited evidence of information beyond the time of day: it comes from one quarter out of four, and the first quarter points the other way for logistic regression.

**Quarterly readings are weak evidence.** Each quarter has only 14, 7 and 4 calendar blocks at the three lengths, so the intervals are rough, above all with four-week blocks. The comparisons are exploratory, with no correction for multiple comparisons. Opposite signs in different quarters do not form a trend, and they do not show in which conditions a model would do better.

### Predicted and observed frequencies

All values are percentages of signals. The predicted value is the mean probability.

| Period | Training boundary | Outcome | Observed | Logistic regression | Gradient boosting | MLP | Overall history | Time bands |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Validation | 2024-08-01 | Upper | 26.17 | 25.68 | 25.00 | 25.03 | 25.15 | 25.04 |
| Validation | 2024-08-01 | Lower | 27.07 | 27.40 | 26.01 | 26.14 | 26.52 | 26.40 |
| Validation | 2024-08-01 | Expiry | 46.76 | 46.91 | 48.99 | 48.83 | 48.34 | 48.56 |
| Validation | 2024-11-01 | Upper | 27.87 | 25.21 | 22.27 | 26.96 | 25.32 | 25.88 |
| Validation | 2024-11-01 | Lower | 29.40 | 27.43 | 29.68 | 29.19 | 26.61 | 27.13 |
| Validation | 2024-11-01 | Expiry | 42.73 | 47.36 | 48.05 | 43.85 | 48.07 | 46.99 |
| Validation | 2025-02-01 | Upper | 29.42 | 23.77 | 25.60 | 22.15 | 25.67 | 25.68 |
| Validation | 2025-02-01 | Lower | 24.05 | 24.60 | 26.37 | 25.15 | 26.99 | 27.00 |
| Validation | 2025-02-01 | Expiry | 46.52 | 51.64 | 48.03 | 52.70 | 47.34 | 47.33 |
| Validation | 2025-05-01 | Upper | 23.14 | 23.68 | 26.75 | 23.73 | 26.13 | 26.00 |
| Validation | 2025-05-01 | Lower | 23.64 | 22.82 | 25.20 | 21.37 | 26.64 | 26.50 |
| Validation | 2025-05-01 | Expiry | 53.21 | 53.50 | 48.05 | 54.89 | 47.22 | 47.51 |
| Validation | All four quarters | Upper | 26.61 | 24.59 | 24.92 | 24.47 | 25.57 | 25.65 |
| Validation | All four quarters | Lower | 26.03 | 25.56 | 26.79 | 25.44 | 26.69 | 26.75 |
| Validation | All four quarters | Expiry | 47.35 | 49.85 | 48.28 | 50.09 | 47.74 | 47.60 |
| Predictive test | 2025-08-01 | Upper | 25.30 | 26.17 | 25.91 | 26.92 | 25.79 | 25.94 |
| Predictive test | 2025-08-01 | Lower | 25.74 | 26.78 | 26.60 | 26.79 | 26.30 | 26.46 |
| Predictive test | 2025-08-01 | Expiry | 48.96 | 47.04 | 47.49 | 46.29 | 47.91 | 47.60 |
| Economic period | 2026-02-01 | Upper | 22.95 | 25.25 | 25.46 | 25.06 | 25.70 | 25.64 |
| Economic period | 2026-02-01 | Lower | 25.91 | 25.75 | 25.68 | 25.45 | 26.19 | 26.12 |
| Economic period | 2026-02-01 | Expiry | 51.14 | 49.00 | 48.86 | 49.49 | 48.11 | 48.24 |

The errors follow a pattern across the six boundaries, in time order:

- **Upper.** All three models understated upper touches at the first three boundaries and overstated them at the last three. In the quarter from February 2025 they were 3.8 to 7.3 points too low.
- **Expiry.** Each model first overstated expiries and then understated them. The change came after four boundaries for logistic regression and the MLP, and after three for gradient boosting. On the predictive test, all three were 1.5 to 2.7 points too low.
- **Lower.** Only logistic regression alternated between overstating and understating at every boundary. The other two models show no regular pattern.

**The figures in observation 15 are reproduced, and its conclusion is partly supported.** In the economic period, the models overstated upper touches by 2.1 to 2.5 points, as the review reported. It concluded that the models do not capture the shift in outcomes since training. The overall-history forecast gives the training frequencies, so the shift can be measured against it:

- **Economic period.** The mean predictions moved in the right direction for both outcomes, but not far enough. Upper touches fell from 25.70% to 22.95%, and the models moved by 0.24 to 0.64 points, less than a quarter of the shift. Expiries rose from 48.11% to 51.14%, and the models moved by 0.75 to 1.38 points, less than half of the shift.
- **Other boundaries.** The direction is not consistent. For expiries, the models moved the right way in 10 of the 18 combinations of model and boundary, including the three in the economic period. One of the ten, gradient boosting in the November 2024 quarter, moved by only 0.02 points. At the February 2025 boundary and on the predictive test, all three moved the wrong way.

These are differences between means, with no intervals. The review also linked the additional expiries to narrower barriers from May to July. This analysis did not test that explanation.

## Direction

On the predictive test, 4,587 of the 9,368 signals expired without a touch. The other 4,781, made up of 2,370 upper and 2,411 lower, are the direction sample. No touch had a zero probability sum and no forecast had a tie, in any period. All five forecasts are therefore scored on the same touches, and every touch has a call.

**Nobody can know at signal time which signals belong to this sample.** A signal qualifies only if the price touches a barrier in the following four hours. The scores below describe direction given that a touch occurred. They do not describe the result of acting on every call, because about half the signals expire.

Direction Brier score, where 50/50 scores 0.25000 and lower is better:

| Period | Touches | Overall history | Time bands | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 9,921 | 0.25029 | 0.25169 | 0.25199 | 0.25268 | 0.25287 |
| February to April 2025 | 2,461 | 0.25142 | 0.25553 | 0.25409 | 0.24790 | 0.25484 |
| Predictive test | 4,781 | 0.24998 | 0.24995 | 0.25007 | 0.25199 | 0.25095 |
| Economic period | 4,520 | 0.24973 | 0.24976 | 0.24936 | 0.24954 | 0.25012 |

February to April 2025 is the third validation quarter, singled out after the results were known. The 0.24790 of gradient boosting there is better than 50/50 on average, but the interval includes zero at every block length, as shown [below](#direction-by-validation-quarter).

Accuracy of the calls, in percent. Always up and always down choose a fixed side in advance.

| Period | Always up | Always down | Overall history | Time bands | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 50.55 | 49.45 | 49.45 | 47.54 | 48.05 | 50.07 | 47.29 |
| February to April 2025 | 55.02 | 44.98 | 44.98 | 44.58 | 45.18 | 49.98 | 45.14 |
| Predictive test | 49.57 | 50.43 | 50.43 | 51.93 | 49.55 | 47.81 | 49.22 |
| Economic period | 46.97 | 53.03 | 53.03 | 51.88 | 53.45 | 51.24 | 50.93 |

### Differences from 50/50

A positive difference favors the model.

| Period | Direction Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| Validation | 50/50 minus logistic regression | −0.00199 | [−0.00387, −0.00016] | [−0.00411, 0.00002] | [−0.00417, 0.00009] |
| Validation | 50/50 minus gradient boosting | −0.00268 | [−0.00668, 0.00081] | [−0.00784, 0.00171] | [−0.00905, 0.00237] |
| Validation | 50/50 minus MLP | −0.00287 | [−0.00501, −0.00076] | [−0.00492, −0.00083] | [−0.00484, −0.00080] |
| Predictive test | 50/50 minus logistic regression | −0.00007 | [−0.00097, 0.00080] | [−0.00074, 0.00065] | [−0.00063, 0.00055] |
| Predictive test | 50/50 minus gradient boosting | −0.00199 | [−0.00363, −0.00024] | [−0.00376, −0.00016] | [−0.00348, −0.00021] |
| Predictive test | 50/50 minus MLP | −0.00095 | [−0.00222, 0.00048] | [−0.00215, 0.00021] | [−0.00174, 0.00010] |
| Economic period | 50/50 minus logistic regression | +0.00064 | [−0.00028, 0.00155] | [−0.00031, 0.00158] | [−0.00034, 0.00146] |
| Economic period | 50/50 minus gradient boosting | +0.00046 | [−0.00116, 0.00215] | [−0.00096, 0.00202] | [−0.00108, 0.00225] |
| Economic period | 50/50 minus MLP | −0.00012 | [−0.00141, 0.00122] | [−0.00143, 0.00125] | [−0.00122, 0.00106] |

- **No interval lies above zero.** No model showed a directional advantage over 50/50 in any period.
- **Two whole-period results favor 50/50 at every block length.** These are the MLP in validation and gradient boosting on the predictive test. In the other periods, the intervals for these two models include zero at every block length.
- **One depends on block length.** Logistic regression in validation scores worse than 50/50 with one-week blocks. With two-week and four-week blocks the interval includes zero.
- **The economic period is inconclusive.** Logistic regression and gradient boosting have mean scores slightly better than 50/50, with intervals that include zero.

### Differences from the references

Of the 18 whole-period comparisons with the two references, 12 include zero at every block length. The other six all favor the reference:

| Period | Direction Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| Validation | Overall history minus logistic regression | −0.00171 | [−0.00320, −0.00029] | [−0.00342, −0.00011] | [−0.00351, 0.00007] |
| Validation | Overall history minus MLP | −0.00259 | [−0.00436, −0.00081] | [−0.00433, −0.00090] | [−0.00430, −0.00090] |
| Predictive test | Overall history minus gradient boosting | −0.00201 | [−0.00351, −0.00043] | [−0.00364, −0.00036] | [−0.00341, −0.00037] |
| Predictive test | Overall history minus MLP | −0.00097 | [−0.00227, 0.00054] | [−0.00218, 0.00032] | [−0.00174, −0.00003] |
| Predictive test | Time bands minus gradient boosting | −0.00204 | [−0.00384, −0.00033] | [−0.00405, −0.00015] | [−0.00396, −0.00034] |
| Predictive test | Time bands minus MLP | −0.00100 | [−0.00248, 0.00054] | [−0.00233, 0.00035] | [−0.00195, −0.00003] |

Three of them hold at every block length: overall history against the MLP in validation, and both references against gradient boosting on the predictive test. The other three depend on block length. Overall history against logistic regression in validation is inconclusive with four-week blocks. Both references against the MLP on the predictive test exclude zero only with four-week blocks.

### Direction by validation quarter

The cells read as in the [movement table](#movement-by-validation-quarter): mean Brier difference, then the readings with one-week, two-week and four-week blocks. `R` favors the reference or 50/50.

| Quarter | Reference | Logistic regression | Gradient boosting | MLP |
|---|---|---:|---:|---:|
| August to October 2024 | 50/50 | −0.00261 (0 0 0) | −0.00332 (0 0 R) | −0.00550 (R R R) |
| August to October 2024 | Overall history | −0.00266 (0 0 0) | −0.00337 (0 0 0) | −0.00555 (R R R) |
| August to October 2024 | Time bands | −0.00139 (R R R) | −0.00210 (0 0 R) | −0.00428 (R R R) |
| November 2024 to January 2025 | 50/50 | −0.00063 (0 0 0) | −0.01096 (R 0 0) | −0.00034 (0 0 0) |
| November 2024 to January 2025 | Overall history | −0.00081 (0 0 0) | −0.01114 (R R 0) | −0.00051 (0 0 0) |
| November 2024 to January 2025 | Time bands | −0.00015 (0 0 0) | −0.01048 (R R R) | +0.00014 (0 0 0) |
| February to April 2025 | 50/50 | −0.00409 (0 R R) | +0.00210 (0 0 0) | −0.00484 (0 R R) |
| February to April 2025 | Overall history | −0.00268 (0 0 0) | +0.00352 (0 0 0) | −0.00342 (R R R) |
| February to April 2025 | Time bands | +0.00143 (0 0 M) | +0.00763 (M 0 0) | +0.00069 (0 0 0) |
| May to July 2025 | 50/50 | −0.00059 (0 0 0) | +0.00259 (0 0 0) | −0.00071 (0 0 0) |
| May to July 2025 | Overall history | −0.00061 (0 0 0) | +0.00256 (0 0 0) | −0.00074 (0 0 0) |
| May to July 2025 | Time bands | −0.00115 (0 0 0) | +0.00203 (0 0 0) | −0.00128 (0 0 0) |

These are the intervals for the comparisons in which at least one excludes zero:

| Quarter | Direction Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| August to October 2024 | 50/50 minus gradient boosting | −0.00332 | [−0.00751, 0.00105] | [−0.00776, 0.00205] | [−0.00681, −0.00009] |
| August to October 2024 | 50/50 minus MLP | −0.00550 | [−0.00965, −0.00141] | [−0.01006, −0.00149] | [−0.00858, −0.00291] |
| August to October 2024 | Overall history minus MLP | −0.00555 | [−0.00936, −0.00176] | [−0.00917, −0.00206] | [−0.00823, −0.00191] |
| August to October 2024 | Time bands minus logistic regression | −0.00139 | [−0.00234, −0.00045] | [−0.00206, −0.00046] | [−0.00174, −0.00085] |
| August to October 2024 | Time bands minus gradient boosting | −0.00210 | [−0.00466, 0.00106] | [−0.00476, 0.00090] | [−0.00440, −0.00041] |
| August to October 2024 | Time bands minus MLP | −0.00428 | [−0.00613, −0.00239] | [−0.00572, −0.00307] | [−0.00465, −0.00390] |
| November 2024 to January 2025 | 50/50 minus gradient boosting | −0.01096 | [−0.02330, −0.00171] | [−0.02615, 0.00044] | [−0.02705, 0.00175] |
| November 2024 to January 2025 | Overall history minus gradient boosting | −0.01114 | [−0.02228, −0.00291] | [−0.02496, −0.00089] | [−0.02583, 0.00032] |
| November 2024 to January 2025 | Time bands minus gradient boosting | −0.01048 | [−0.02011, −0.00333] | [−0.02253, −0.00255] | [−0.02296, −0.00135] |
| February to April 2025 | 50/50 minus logistic regression | −0.00409 | [−0.00788, 0.00019] | [−0.00814, −0.00013] | [−0.00828, −0.00056] |
| February to April 2025 | 50/50 minus MLP | −0.00484 | [−0.00918, 0.00040] | [−0.00710, −0.00200] | [−0.00719, −0.00204] |
| February to April 2025 | Overall history minus MLP | −0.00342 | [−0.00620, −0.00015] | [−0.00482, −0.00176] | [−0.00501, −0.00190] |
| February to April 2025 | Time bands minus logistic regression | +0.00143 | [−0.00034, 0.00300] | [−0.00030, 0.00288] | [0.00019, 0.00258] |
| February to April 2025 | Time bands minus gradient boosting | +0.00763 | [0.00018, 0.01539] | [−0.00116, 0.01671] | [−0.00158, 0.01875] |

- **Against 50/50.** No interval lies above zero in any quarter. The MLP in August to October 2024 scored worse at every block length. Four comparisons lean towards 50/50 but depend on block length, and the other seven include zero throughout.
- **Against the references.** Of the 24 comparisons, 15 include zero at every block length. Five favor the reference at every block length: both references against the MLP and the time bands against logistic regression in August to October 2024, the time bands against gradient boosting in November 2024 to January 2025, and overall history against the MLP in February to April 2025.
- **Readings that favor a model.** There are two, both against the time bands in February to April 2025. Logistic regression does better only with four-week blocks and gradient boosting only with one-week blocks. Neither conclusion holds across block lengths, and neither model is shown to do better than 50/50 in that quarter.
- **May to July 2025.** All nine comparisons include zero at every block length.

The limits stated for movement apply here too: 14, 7 and 4 blocks per quarter, exploratory comparisons and no correction. The changes of sign between quarters do not form a trend.

### Differences in accuracy

Each model was compared with always up and always down in each period. Of these 18 comparisons, 16 include zero at every block length. The other two depend on block length and appear below with one comparison for context.

| Period | Accuracy difference, points | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| Predictive test | Gradient boosting minus always down | −2.61 | [−6.42, 1.11] | [−6.36, 1.12] | [−4.16, −0.28] |
| Economic period | Logistic regression minus always up | +6.48 | [0.00, 12.59] | [0.18, 12.48] | [0.06, 11.95] |
| Economic period | Logistic regression minus always down | +0.42 | [−4.29, 5.74] | [−3.97, 5.75] | [−3.52, 6.10] |

In the economic period, logistic regression was more accurate than always up with two-week and four-week blocks, while the one-week interval reaches zero. This is not evidence of directional skill. The lower barrier came first in 53.03% of touches there, so always up was the weaker fixed choice, and logistic regression is not separated from always down. On the predictive test, gradient boosting was less accurate than always down only with four-week blocks.

## Confidence

### Highest against lowest fifth

Each cell shows correct calls, touches and accuracy. The fifths were formed before filtering for touches, so they contain similar numbers of signals but different numbers of touches. Repeated confidence values make the fifths of gradient boosting less even, with 1,611 to 2,083 signals in the economic period. In every row, the highest fifth has fewer touches than the lowest. The references have no fifths. At each boundary, overall history has a single confidence value.

| Period and edges | Model | Lowest fifth | Second | Third | Fourth | Highest fifth |
|---|---|---:|---:|---:|---:|---:|
| Validation, whole-period edges | Logistic regression | 1,215 / 2,374 (51.2%) | 1,102 / 2,302 (47.9%) | 1,044 / 2,219 (47.0%) | 872 / 1,863 (46.8%) | 534 / 1,163 (45.9%) |
| Validation, whole-period edges | Gradient boosting | 1,108 / 2,234 (49.6%) | 1,088 / 2,252 (48.3%) | 941 / 1,932 (48.7%) | 890 / 1,711 (52.0%) | 940 / 1,792 (52.5%) |
| Validation, whole-period edges | MLP | 1,177 / 2,373 (49.6%) | 1,048 / 2,233 (46.9%) | 920 / 2,069 (44.5%) | 931 / 2,032 (45.8%) | 616 / 1,214 (50.7%) |
| Validation, training-boundary edges | Logistic regression | 1,276 / 2,454 (52.0%) | 1,093 / 2,336 (46.8%) | 1,012 / 2,217 (45.6%) | 849 / 1,605 (52.9%) | 537 / 1,309 (41.0%) |
| Validation, training-boundary edges | Gradient boosting | 1,132 / 2,224 (50.9%) | 1,050 / 2,233 (47.0%) | 864 / 1,714 (50.4%) | 898 / 1,822 (49.3%) | 1,023 / 1,928 (53.1%) |
| Validation, training-boundary edges | MLP | 1,110 / 2,276 (48.8%) | 1,087 / 2,350 (46.3%) | 937 / 2,098 (44.7%) | 905 / 1,888 (47.9%) | 653 / 1,309 (49.9%) |
| Predictive test | Logistic regression | 628 / 1,253 (50.1%) | 550 / 1,221 (45.0%) | 535 / 1,026 (52.1%) | 416 / 812 (51.2%) | 240 / 469 (51.2%) |
| Predictive test | Gradient boosting | 573 / 1,133 (50.6%) | 544 / 1,153 (47.2%) | 453 / 927 (48.9%) | 419 / 915 (45.8%) | 297 / 653 (45.5%) |
| Predictive test | MLP | 512 / 1,021 (50.1%) | 545 / 1,060 (51.4%) | 536 / 1,085 (49.4%) | 473 / 991 (47.7%) | 287 / 624 (46.0%) |
| Economic period | Logistic regression | 646 / 1,233 (52.4%) | 571 / 1,095 (52.1%) | 443 / 791 (56.0%) | 385 / 708 (54.4%) | 371 / 693 (53.5%) |
| Economic period | Gradient boosting | 506 / 946 (53.5%) | 505 / 1,062 (47.6%) | 412 / 891 (46.2%) | 516 / 941 (54.8%) | 377 / 680 (55.4%) |
| Economic period | MLP | 580 / 1,093 (53.1%) | 532 / 1,021 (52.1%) | 493 / 986 (50.0%) | 362 / 779 (46.5%) | 335 / 641 (52.3%) |

The differences below are the accuracy of the highest fifth minus that of the lowest, in percentage points. A positive value means that the most confident calls were more accurate. The edges stay fixed across draws.

| Period and edges | Model | Mean | 1 week | 2 weeks | 4 weeks |
|---|---|---:|---|---|---|
| Validation, whole-period edges | Logistic regression | −5.26 | [−14.18, 4.40] | [−14.32, 4.46] | [−15.69, 5.76] |
| Validation, whole-period edges | Gradient boosting | +2.86 | [−4.36, 11.77] | [−4.85, 14.44] | [−5.36, 17.46] |
| Validation, whole-period edges | MLP | +1.14 | [−5.96, 8.52] | [−7.12, 9.42] | [−4.81, 7.10] |
| Validation, training-boundary edges | Logistic regression | −10.97 | [−18.24, −2.95] | [−17.82, −3.91] | [−18.94, −3.87] |
| Validation, training-boundary edges | Gradient boosting | +2.16 | [−4.78, 9.80] | [−4.65, 9.77] | [−5.04, 11.74] |
| Validation, training-boundary edges | MLP | +1.12 | [−5.15, 7.66] | [−5.39, 8.05] | [−4.53, 6.32] |
| Predictive test | Logistic regression | +1.05 | [−9.09, 13.55] | [−7.57, 12.25] | [−7.28, 12.94] |
| Predictive test | Gradient boosting | −5.09 | [−13.67, 4.05] | [−13.55, 2.79] | [−12.80, 4.32] |
| Predictive test | MLP | −4.15 | [−12.91, 4.64] | [−13.05, 3.88] | [−11.69, 2.70] |
| Economic period | Logistic regression | +1.14 | [−9.91, 13.00] | [−7.47, 12.21] | [−5.55, 9.67] |
| Economic period | Gradient boosting | +1.95 | [−5.76, 10.11] | [−3.38, 8.65] | [−3.90, 11.21] |
| Economic period | MLP | −0.80 | [−10.06, 8.68] | [−11.62, 9.03] | [−8.94, 6.83] |

- **No interval lies above zero.** The data do not show that higher confidence identified better calls. All intervals are wide, so they do not rule it out either.
- **Logistic regression in validation depends on the edges.** With whole-period edges the difference is −5.26 points and every interval includes zero. With training-boundary edges it is −10.97 points and every interval lies below zero, so the most confident calls were less accurate. Both results were known before whole-period edges were chosen as the main reading. The negative result should not be dismissed because of that choice.
- **The other two models do not depend on the edges.** Their validation intervals include zero under both rules.

### Calibration by side

Each cell shows correct calls and touches, then the observed accuracy with the mean confidence in parentheses, both in percent. A calibrated forecast would have the two values close together. Sparse groups show only counts. The classes have no intervals.

| Period | Model | Called side | 50% to 52% | 52% to 55% | 55% to 60% | 60% to 70% | 70% to 100% |
|---|---|---|---:|---:|---:|---:|---:|
| Validation | Logistic regression | Upper | 1,763 / 3,656, 48.22 (50.77) | 160 / 330, 48.48 (52.66) | 3 / 5, sparse | none | none |
| Validation | Logistic regression | Lower | 1,561 / 3,156, 49.46 (50.84) | 762 / 1,651, 46.15 (53.39) | 510 / 1,108, 46.03 (56.34) | 8 / 15, sparse | none |
| Validation | Gradient boosting | Upper | 1,047 / 2,236, 46.82 (51.01) | 752 / 1,445, 52.04 (52.84) | 84 / 124, 67.74 (57.05) | 209 / 318, 65.72 (62.18) | none |
| Validation | Gradient boosting | Lower | 901 / 1,825, 49.37 (51.07) | 1,036 / 2,043, 50.71 (53.39) | 383 / 787, 48.67 (56.81) | 555 / 1,143, 48.56 (63.70) | none |
| Validation | MLP | Upper | 972 / 2,018, 48.17 (50.84) | 620 / 1,409, 44.00 (53.21) | 179 / 336, 53.27 (56.69) | 13 / 19, sparse | none |
| Validation | MLP | Lower | 1,049 / 2,154, 48.70 (50.97) | 1,331 / 2,925, 45.50 (53.45) | 486 / 981, 49.54 (56.78) | 42 / 79, sparse | none |
| Predictive test | Logistic regression | Upper | 444 / 931, 47.69 (50.52) | 3 / 5, sparse | none | none | none |
| Predictive test | Logistic regression | Lower | 1,798 / 3,614, 49.75 (50.79) | 124 / 231, 53.68 (52.39) | none | none | none |
| Predictive test | Gradient boosting | Upper | 606 / 1,298, 46.69 (50.61) | 166 / 343, 48.40 (53.11) | 66 / 153, 43.14 (56.76) | 1 / 9, sparse | none |
| Predictive test | Gradient boosting | Lower | 686 / 1,383, 49.60 (50.81) | 761 / 1,595, 47.71 (53.17) | none | none | none |
| Predictive test | MLP | Upper | 1,147 / 2,288, 50.13 (51.01) | 208 / 469, 44.35 (52.78) | 11 / 35, 31.43 (56.47) | 2 / 3, sparse | 1 / 1, sparse |
| Predictive test | MLP | Lower | 697 / 1,396, 49.93 (50.81) | 245 / 510, 48.04 (53.22) | 42 / 79, 53.16 (55.55) | none | none |
| Economic period | Logistic regression | Upper | 825 / 1,631, 50.58 (50.47) | none | none | none | none |
| Economic period | Logistic regression | Lower | 1,329 / 2,428, 54.74 (50.92) | 262 / 461, 56.83 (52.28) | none | none | none |
| Economic period | Gradient boosting | Upper | 659 / 1,495, 44.08 (50.72) | 309 / 525, 58.86 (53.06) | 40 / 79, 50.63 (57.12) | 3 / 4, sparse | none |
| Economic period | Gradient boosting | Lower | 745 / 1,378, 54.06 (50.85) | 559 / 1,037, 53.91 (53.26) | 1 / 2, sparse | none | none |
| Economic period | MLP | Upper | 920 / 1,926, 47.77 (50.67) | 61 / 126, 48.41 (52.80) | 6 / 17, sparse | 3 / 5, sparse | 0 / 1, sparse |
| Economic period | MLP | Lower | 880 / 1,597, 55.10 (50.70) | 351 / 735, 47.76 (53.30) | 81 / 113, 71.68 (56.12) | none | none |

Of the 59 groups with touches, 13 are sparse. Confidence of 60% or more is sparse in every group outside validation.

Most calls stay below 55%. At 55% or above, 12 groups are not sparse. Observed accuracy was below the mean confidence in nine of them. The three exceptions are the two upper groups of gradient boosting in validation and the lower calls of the MLP at 55% to 60% in the economic period. The MLP result, 81 correct on 113 touches, compares with 486 of 981 in validation and 42 of 79 on the predictive test.

The lower side matters for the next section. In validation, gradient boosting also called the lower side at 55% or above, on 4,177 signals. It was correct on 938 of 1,930 touches, or 48.60%. The earlier analysis looked only at the upper side.

## The 67 of 162 result

On the predictive test, gradient boosting reached 55% confidence only on upper calls. It was correct on 67 of 162 touches. An always-up forecast would agree with every one of these calls, so the useful comparison is with how often the upper barrier came first among the other touches.

| Period | Selected signals, including expiries | Upper first / touches, selected | Selected upper rate | Other touches | Upper rate, other touches |
|---|---:|---:|---:|---:|---:|
| Validation | 1,025 | 293 / 442 | 66.29% | 9,479 | 49.82% |
| February to April 2025 | 312 | 147 / 203 | 72.41% | 2,258 | 53.45% |
| April 2025 | 264 | 134 / 181 | 74.03% | 734 | 51.91% |
| Predictive test | 367 | 67 / 162 | 41.36% | 4,619 | 49.86% |
| Economic period | 223 | 43 / 83 | 51.81% | 4,437 | 46.88% |

Difference in upper-first rate, selected minus other touches, in percentage points:

| Period | Mean, points | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| Validation | +16.47 | [5.09, 25.93] | [2.75, 26.54] | [−1.57, 27.87] |
| February to April 2025 | +18.96 | [2.33, 28.07] | [−7.10, 25.91] | [−10.62, 24.68] |
| Predictive test | −8.50 | [−17.66, 5.55] | [−18.15, 4.60] | [−18.17, 6.72] |
| Economic period | +4.93 | [−9.33, 21.10] | [−1.99, 12.11] | [−0.39, 12.71] |

- **Predictive test.** The selected touches did worse on average by 8.50 points, but every interval includes zero. The result does not establish that these calls were systematically wrong.
- **Validation.** The advantage of 16.47 points excludes zero with one-week and two-week blocks and includes it with four-week blocks. The conclusion depends on block length.
- **February to April 2025.** The advantage of 18.96 points excludes zero only with one-week blocks. This quarter has just 14, 7 and 4 calendar blocks at the three lengths, and one of the 14 has no signals.
- **Economic period.** Every interval includes zero.

The mean difference is positive in validation, negative on the predictive test and positive in the economic period. The validation result did not carry over to the predictive test.

### Overlapping windows

February to April 2025 had 312 selected signals. Keeping only non-overlapping four-hour windows leaves 52. The price touched a barrier in 27 of them, and the call was correct in 19, or 70.37%. The rate is close to the 72.41% of the full selection, but it rests on far fewer cases and has no interval.

### Matching by day and time band

Of the 203 selected touches in the same quarter, 174 had another touch on the same UTC day and in the same band, across 44 cells. The upper barrier came first in 74.14% of these selected touches and in 78.44% of the other touches, weighted to match. Within the same day and band, the selected calls did no better on average than the touches the model had not selected. This comparison has no interval. It suggests that the advantage in this quarter reflects the days and hours selected rather than a choice among signals within them.

### Where later information enters

The rule itself, `U > L` with confidence of at least 55%, uses only the forecast. The comparisons around it also use information that was not available at signal time:

- **The touch filter.** Whether a signal counts as a touch is known only after its outcome. This applies to selected and other touches, including those left after removing overlaps.
- **The other touches of the same day.** Matching uses outcomes from the same day and band, some of them later than the selected signal.
- **The edges of the fifths.** They use the confidence of every signal in the period, including later ones. The 55% rule does not depend on them.
- **The choice of rule and dates.** The 55% threshold, the upper side and the focus on February to April 2025 were chosen after seeing results.

None of these comparisons can serve as a trading rule.

## Reconciliation with earlier figures

| Source | Figure | Result |
|---|---|---|
| Section 3.2 | 9,368 predictive signals and 4,781 touches | Reproduced |
| Section 3.2 | Movement and direction scores of the five forecasts on the predictive test | Reproduced to five decimals |
| Section 3.2 | Expiry gives about 67% of the MLP's improvement over overall history, 0.03330 of 0.04958 | The share and the total are reproduced. The expiry difference is 0.03331 before rounding the two scores. The earlier 0.03330 subtracts the rounded scores, 0.25000 and 0.21670. |
| Section 3.2 | Touches, fixed-side accuracy and model accuracy in the three periods and in February to April 2025 | Reproduced |
| Section 3.3 | Mean confidence, correct calls and accuracy on the predictive test | Reproduced |
| Section 3.3 | Highest minus lowest fifth: +1.05, −5.09 and −4.15 points, with their intervals | Reproduced with quantile edges and one-week blocks. Longer blocks also include zero. |
| Section 3.3 | Correct calls and touches by confidence class | Reproduced, including the empty classes |
| Section 3.3 | At 55% or above: gradient boosting 67 of 162, only upper calls; MLP 14 of 39 upper and 42 of 79 lower; logistic regression none | Reproduced |
| Section 3.3 | Selected and other touches in the five date ranges, including April 2025 | Reproduced |
| Section 3.3 | 52 non-overlapping signals, 27 touches, 19 correct | Reproduced when a signal at exactly four hours is skipped |
| Section 3.3 | 174 matched touches, 74.14% against 78.44% | Reproduced with weights from the selected touches |
| Observation 15 | Observed economic frequencies of 22.95%, 25.91% and 51.14% | Reproduced |
| Observation 15 | Mean predictions of the MLP, 25.06%, 25.45% and 49.49%, and gradient boosting, 25.46%, 25.68% and 48.86% | Reproduced |
| Observation 15 | Training frequencies of 25.7%, 26.2% and 48.1% | Reproduced. They are the overall-history forecast at that boundary. |
| Observation 15 | Upper touches overstated by about two points | Reproduced: 2.1 points for the MLP and 2.5 for gradient boosting. Logistic regression, not listed there, overstated them by 2.3. |
| Observation 15 | The models do not capture the shift in outcomes | Partly supported. In the economic period, the mean predictions moved in the right direction but covered less than a quarter of the upper shift and less than half of the expiry shift. At the other boundaries the direction is not consistent. There are no intervals. See [above](#predicted-and-observed-frequencies). |
| Observation 15 | Narrower barriers from May to July increased expiries | Not tested here |

No figure in the research plan had to be corrected. The one numerical difference comes from rounding. For observation 15, the figures match, its conclusion about the shift is partly supported, and its explanation for the additional expiries was not tested.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `a0bc458cc2f232ce7cd4acd01283b904552ceb70` |
| Command | `uv run python scripts/calibration.py`, 31 seconds. It writes aggregates to the ignored `artifacts/issue58/results.md` |
| Forecasts | A private archive written by commit `78c434df37d44b9c1a2eee9149ab30e6c243bc9e`. No model is retrained. Exact replication requires lawful access to the EUR/USD data |
| Validation | 18,844 signals from 1 August 2024 to 31 July 2025, 9,921 touches |
| Validation quarters | In time order: 4,810 signals and 2,561 touches, 4,636 and 2,655, 4,602 and 2,461, 4,796 and 2,244 |
| Predictive test | 9,368 signals from 1 August 2025 to 31 January 2026, 4,781 touches |
| Economic period | 9,250 signals from 1 February to 28 July 2026, 4,520 touches |
| Exclusions | No indeterminate outcomes, zero sums or ties. Candidates excluded before forecasting are listed in the [benchmark comparisons](predictive-comparisons.md#how-to-reproduce) |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42 restarted for each interval, resampling without strata. Blocks do not cross quarter boundaries |
| Blocks at 1, 2 and 4 weeks | Validation 56, 28, 16. Each validation quarter 14, 7, 4. Predictive test 27, 14, 7. Economic period 26, 13, 7. These are calendar blocks. With one-week blocks, one block has no signals, the single Saturday that opens the February 2025 quarter. This leaves 55 blocks with signals in validation and 13 in February to April 2025. All other blocks have signals |
| Undefined draws | One of 10,000, for selected minus other touches in validation with four-week blocks. None in the other intervals |

The sign and interval rules follow [ADR 0027](../adr/0027-confronti-predittivi-retrospettivi.md). The script stops if the signal counts, the outcomes of each period or the predictive expiry contributions differ from the recorded values.

## Limitations

- All results are exploratory. Repeating them with versioned code does not make them confirmatory.
- There are 139 comparisons, each at three block lengths, 60 of them are the movement (24) and direction (36) comparisons on single validation quarters. There is no correction for multiple comparisons. With this many, some intervals can exclude zero by chance alone.
- Validation scores of the models are affected by selection, because the same period chose their parameters.
- An interval that includes zero leaves a comparison unresolved. It does not show that direction is unpredictable or that confidence carries no information.
- Forecasts overlap, since each looks four hours ahead every 15 minutes. The number of signals and touches overstates the independent evidence.
- Seven four-week blocks on each test period, and four in each validation quarter, give rough intervals. They are a sensitivity check.
- The confidence classes, the non-overlapping windows and the matched comparison have no intervals.
- The data cover one currency pair and one broker feed.
