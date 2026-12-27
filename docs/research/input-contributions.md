# Input contributions and MLP seeds

Results for issues `#59` (RES-03a) and `#60` (RES-03b), 23 December 2026. This page checks the exploratory figures in section [3.5](research-plan.md#35-which-inputs-helped) of the research plan and observation 9 of the [December review](../analisi-dati-test-2026-12-11.md).

- **Sessions and the last candle's range: removing either one raised the mean Brier score for every family in every period. For all three families the interval excludes zero at every block length for sessions on the predictive test, and for range in validation and the economic period.**
- **Distance helped logistic regression in validation and the economic period. For the other two families, and for all three on the predictive test, the intervals include zero, so the effect is unresolved. The effect of the last candle's change is also unresolved: every interval includes zero. For the MLP those intervals are wide, and in validation the estimate is +0.00342.**
- **Direction: no input set, in any family or period, had an interval above zero at every block length against a 50/50 forecast. None of the 24 combinations beat the time-band reference on the predictive test.**
- **For the MLP, removing sessions or range raised the score for all five seeds in each of the three periods. It did not at every training boundary: from February to April 2025 four of five networks scored better without sessions. The effect of distance is about the same when distance is set to zero as when its column is removed.**

Every comparison on this page is retrospective and exploratory. The periods had already been inspected, and the intervals are not adjusted for multiple comparisons. Nothing here changes the ranking, the selected versions, the parameters or the economic decision.

## Definitions

| Term | Rule |
|---|---|
| Change, range | Signed difference between the two latest 15-minute closes, and the latest high minus low. **Recent prices** means both. |
| Distance | Distance from the reference price to each barrier, in pips. Removing it hides it from the model and leaves the outcomes unchanged. |
| Sessions | The four market-session flags. |
| Input set | The original inputs a model receives after some are removed. Signals, outcomes, training boundaries and selected parameters stay the same, and each fit standardizes its price inputs on its own training data. Gradient boosting uses unscaled inputs. |
| Difference | Reduced input set minus full input set, on the same signals. **Positive means that removing the inputs made the score worse.** |
| Direction score | `U / (U + L)` against whether the upper barrier came first, only on touches where `U + L > 0`, in both sets when two are compared. A constant 50/50 forecast scores 0.25. |
| Zero-distance control | The MLP keeps all seven input positions, with distance set to zero in training and evaluation. |

In the tables with intervals, each cell gives the mean difference and its 95% interval with one-week blocks. **Bold** means that the interval excludes zero with one-, two- and four-week blocks. † means that the conclusion depends on block length. All other intervals include zero at the three lengths.

Contributions of different inputs do not add up. The inputs share information, so the effect of removing one depends on which others remain. In validation, removing change alone moved the logistic score by −0.00005, while removing change and range together moved it by +0.01154.

## Input sets

Mean Brier score, in the order logistic regression / gradient boosting / MLP, with seed 42 for the MLP.

| Inputs | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| All seven inputs | 0.58262 / 0.58594 / 0.57974 | 0.58344 / 0.58292 / 0.58059 | 0.58078 / 0.58322 / 0.57962 |
| Without distance | 0.59125 / 0.58677 / 0.58516 | 0.58441 / 0.58292 / 0.58053 | 0.58606 / 0.58497 / 0.58394 |
| Sessions only | 0.59708 / 0.59148 / 0.59145 | 0.58861 / 0.58461 / 0.58499 | 0.59169 / 0.58706 / 0.58693 |
| Sessions and distance | 0.59416 / 0.59278 / 0.59045 | 0.58863 / 0.58477 / 0.58491 | 0.58937 / 0.58586 / 0.58765 |
| Without change | 0.58257 / 0.58594 / 0.58316 | 0.58344 / 0.58292 / 0.58129 | 0.58077 / 0.58323 / 0.57881 |
| Without range | 0.59424 / 0.59040 / 0.58639 | 0.58864 / 0.58439 / 0.58466 | 0.58936 / 0.58532 / 0.58419 |
| Recent prices and distance | 0.59620 / 0.60354 / 0.59551 | 0.60436 / 0.60112 / 0.60088 | 0.59151 / 0.59232 / 0.59056 |
| Recent prices only | 0.61355 / 0.61066 / 0.61217 | 0.60769 / 0.60302 / 0.60252 | 0.59810 / 0.59720 / 0.59687 |

The time-band reference scores 0.58713 in validation, 0.57609 on the predictive test and 0.58374 in the economic period. On the predictive test none of the 24 combinations scored below it. The closest was the MLP without distance, at 0.58053. Nine combinations scored below it in validation and six in the economic period. In the economic period those six are the three families with all inputs or without change.

### Differences from the full input set

**Validation**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | **+0.00863 [0.00147, 0.01679]** | +0.00083 [−0.00380, 0.00543] | +0.00542 [−0.00467, 0.01549] |
| Change, range and distance | **+0.01447 [0.00876, 0.02082]** | +0.00554 [0.00124, 0.01029] † | **+0.01171 [0.00612, 0.01792]** |
| Change and range together | **+0.01154 [0.00559, 0.01909]** | **+0.00684 [0.00238, 0.01217]** | **+0.01071 [0.00553, 0.01653]** |
| Change | −0.00005 [−0.00011, 0.00001] | −0.00000 [−0.00000, 0.00000] | +0.00342 [−0.00038, 0.00734] |
| Range | **+0.01162 [0.00561, 0.01923]** | **+0.00445 [0.00115, 0.00844]** | **+0.00665 [0.00304, 0.01070]** |
| Sessions | +0.01358 [0.00187, 0.02391] † | **+0.01759 [0.00806, 0.02659]** | **+0.01577 [0.00616, 0.02500]** |
| Sessions and distance | **+0.03093 [0.01528, 0.04595]** | **+0.02472 [0.01129, 0.03725]** | **+0.03243 [0.01478, 0.04951]** |

**Predictive test**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | +0.00097 [−0.00236, 0.00535] | +0.00001 [−0.00174, 0.00201] | −0.00006 [−0.00361, 0.00436] |
| Change, range and distance | +0.00518 [−0.00001, 0.01366] † | +0.00169 [−0.00162, 0.00666] | +0.00439 [−0.00162, 0.01332] |
| Change and range together | **+0.00519 [0.00052, 0.01233]** | +0.00185 [−0.00110, 0.00614] | +0.00431 [−0.00161, 0.01258] |
| Change | +0.00001 [−0.00004, 0.00005] | +0.00000 [−0.00000, 0.00001] | +0.00070 [−0.00079, 0.00220] |
| Range | **+0.00520 [0.00054, 0.01235]** | +0.00147 [−0.00115, 0.00537] | +0.00406 [0.00042, 0.00932] † |
| Sessions | **+0.02092 [0.01029, 0.03019]** | **+0.01820 [0.00676, 0.02716]** | **+0.02029 [0.00962, 0.02990]** |
| Sessions and distance | **+0.02425 [0.01452, 0.03368]** | **+0.02011 [0.01075, 0.02854]** | **+0.02193 [0.01246, 0.03125]** |

**Economic period**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | **+0.00528 [0.00132, 0.00938]** | +0.00175 [−0.00027, 0.00389] | +0.00432 [−0.00128, 0.01003] |
| Change, range and distance | **+0.01091 [0.00578, 0.01687]** | **+0.00384 [0.00066, 0.00749]** | **+0.00731 [0.00074, 0.01441]** |
| Change and range together | **+0.00858 [0.00451, 0.01361]** | **+0.00264 [0.00046, 0.00509]** | **+0.00803 [0.00389, 0.01305]** |
| Change | −0.00001 [−0.00007, 0.00005] | +0.00000 [−0.00001, 0.00002] | −0.00081 [−0.00255, 0.00075] |
| Range | **+0.00858 [0.00451, 0.01360]** | **+0.00209 [0.00036, 0.00425]** | **+0.00457 [0.00143, 0.00804]** |
| Sessions | +0.01073 [−0.00046, 0.02140] † | +0.00910 [−0.00096, 0.01862] † | **+0.01094 [0.00039, 0.02081]** |
| Sessions and distance | **+0.01731 [0.00432, 0.02974]** | **+0.01397 [0.00373, 0.02377]** | **+0.01725 [0.00601, 0.02790]** |

- **Sessions.** All nine differences are positive. In validation the logistic interval includes zero with four-week blocks. In the economic period the logistic and boosting intervals include zero with one-week blocks only.
- **Change and range together.** This is the joint contribution of recent prices, given sessions and distance. All nine differences are positive. On the predictive test only the logistic interval excludes zero.
- **Range.** It accounts for almost all of the joint contribution in logistic regression, where the two rows are nearly equal.
- **Distance.** Only logistic regression has intervals above zero, in validation and the economic period.
- **Change.** All nine intervals include zero at every block length.

### Validation quarters

Mean Brier score by quarter, in the same order. Single quarters have no intervals.

| Inputs | August to October 2024 | November 2024 to January 2025 | February to April 2025 | May to July 2025 |
|---|---:|---:|---:|---:|
| All seven inputs | 0.55766 / 0.55649 / 0.55324 | 0.59165 / 0.60207 / 0.59037 | 0.59784 / 0.60587 / 0.60082 | 0.58431 / 0.58076 / 0.57581 |
| Without distance | 0.56059 / 0.55800 / 0.55289 | 0.59503 / 0.59622 / 0.58763 | 0.61266 / 0.60421 / 0.60972 | 0.59780 / 0.58976 / 0.59158 |
| Sessions only | 0.56424 / 0.55872 / 0.55692 | 0.60291 / 0.59952 / 0.59641 | 0.62867 / 0.62304 / 0.62956 | 0.59410 / 0.58627 / 0.58471 |
| Sessions and distance | 0.56254 / 0.55785 / 0.55986 | 0.60210 / 0.60721 / 0.60319 | 0.62556 / 0.62197 / 0.62640 | 0.58807 / 0.58585 / 0.57433 |
| Without change | 0.55764 / 0.55649 / 0.55316 | 0.59161 / 0.60207 / 0.60324 | 0.59772 / 0.60587 / 0.59578 | 0.58429 / 0.58076 / 0.58174 |
| Without range | 0.56253 / 0.55789 / 0.55830 | 0.60209 / 0.60645 / 0.59798 | 0.62588 / 0.61750 / 0.61618 | 0.58811 / 0.58148 / 0.57478 |
| Recent prices and distance | 0.58877 / 0.58764 / 0.58094 | 0.61835 / 0.62244 / 0.61228 | 0.58522 / 0.60269 / 0.59951 | 0.59276 / 0.60201 / 0.59009 |
| Recent prices only | 0.59363 / 0.58753 / 0.58374 | 0.62319 / 0.61826 / 0.61764 | 0.61628 / 0.61219 / 0.61782 | 0.62158 / 0.62504 / 0.62998 |

The value of an input was not constant over the year. From February to April 2025 all three families scored better without sessions, and the gap was largest for logistic regression. In the other three quarters removing sessions made every family worse.

## Direction

Direction Brier score, in the order logistic regression / gradient boosting / MLP. There are 9,921 touches in validation, 4,781 on the predictive test and 4,520 in the economic period. No touch had a zero sum and there were no ties.

| Inputs | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| All seven inputs | 0.25199 / 0.25268 / 0.25287 | 0.25007 / 0.25199 / 0.25095 | 0.24936 / 0.24954 / 0.25012 |
| Without distance | 0.25191 / 0.25039 / 0.25226 | 0.25006 / 0.25178 / 0.25141 | 0.24970 / 0.25058 / 0.25089 |
| Sessions only | 0.25169 / 0.25136 / 0.25193 | 0.24989 / 0.25013 / 0.25035 | 0.24971 / 0.24956 / 0.25007 |
| Sessions and distance | 0.25175 / 0.25450 / 0.25380 | 0.24998 / 0.25075 / 0.25114 | 0.24936 / 0.24919 / 0.25017 |
| Without change | 0.25198 / 0.25268 / 0.25401 | 0.25006 / 0.25199 / 0.25198 | 0.24937 / 0.24955 / 0.25133 |
| Without range | 0.25177 / 0.25378 / 0.25451 | 0.24999 / 0.25073 / 0.25135 | 0.24936 / 0.24925 / 0.25122 |
| Recent prices and distance | 0.25036 / 0.25465 / 0.25260 | 0.25012 / 0.25098 / 0.25041 | 0.24943 / 0.24886 / 0.24959 |
| Recent prices only | 0.25024 / 0.25052 / 0.25133 | 0.25007 / 0.25020 / 0.25065 | 0.24972 / 0.25007 / 0.25038 |

Directional accuracy, in the same order.

| Inputs | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| All seven inputs | 48.05% / 50.07% / 47.29% | 49.55% / 47.81% / 49.22% | 53.45% / 51.24% / 50.93% |
| Without distance | 47.93% / 49.81% / 47.83% | 48.99% / 48.53% / 50.03% | 49.80% / 50.11% / 49.36% |
| Sessions only | 47.52% / 48.19% / 47.60% | 49.72% / 49.19% / 48.82% | 49.76% / 50.07% / 51.35% |
| Sessions and distance | 48.56% / 48.75% / 48.10% | 50.26% / 48.48% / 48.82% | 52.99% / 54.25% / 51.57% |
| Without change | 47.79% / 50.07% / 48.68% | 49.70% / 47.81% / 49.93% | 53.05% / 51.37% / 49.85% |
| Without range | 48.44% / 49.32% / 48.11% | 50.07% / 48.88% / 49.88% | 53.19% / 52.99% / 48.81% |
| Recent prices and distance | 49.65% / 49.84% / 48.51% | 50.20% / 49.68% / 49.76% | 53.92% / 52.59% / 52.01% |
| Recent prices only | 49.56% / 50.14% / 49.92% | 50.01% / 49.91% / 50.39% | 52.96% / 49.40% / 50.35% |

### Differences from 50/50

Each cell is 0.25 minus the direction score, so positive means better than a constant 50/50 forecast.

**Validation**

| Inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| All seven inputs | −0.00199 [−0.00387, −0.00016] † | −0.00268 [−0.00668, 0.00081] | **−0.00287 [−0.00501, −0.00076]** |
| Without distance | −0.00191 [−0.00387, −0.00007] † | −0.00039 [−0.00189, 0.00114] | **−0.00226 [−0.00401, −0.00058]** |
| Sessions only | −0.00169 [−0.00349, 0.00004] | −0.00136 [−0.00278, 0.00005] | −0.00193 [−0.00386, −0.00011] † |
| Sessions and distance | −0.00175 [−0.00349, −0.00006] † | −0.00450 [−0.00925, −0.00027] † | **−0.00380 [−0.00636, −0.00136]** |
| Without change | −0.00198 [−0.00386, −0.00015] † | −0.00268 [−0.00668, 0.00081] | −0.00401 [−0.00741, −0.00093] † |
| Without range | −0.00177 [−0.00352, −0.00008] † | −0.00378 [−0.00821, 0.00020] | **−0.00451 [−0.00739, −0.00170]** |
| Recent prices and distance | −0.00036 [−0.00126, 0.00053] | −0.00465 [−0.00932, −0.00087] † | **−0.00260 [−0.00419, −0.00110]** |
| Recent prices only | −0.00024 [−0.00103, 0.00060] | −0.00052 [−0.00141, 0.00041] | −0.00133 [−0.00283, 0.00014] † |

**Predictive test**

| Inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| All seven inputs | −0.00007 [−0.00097, 0.00080] | **−0.00199 [−0.00363, −0.00024]** | −0.00095 [−0.00222, 0.00048] |
| Without distance | −0.00006 [−0.00092, 0.00076] | −0.00178 [−0.00331, −0.00016] † | −0.00141 [−0.00282, 0.00007] † |
| Sessions only | +0.00011 [−0.00064, 0.00083] | −0.00013 [−0.00093, 0.00066] | −0.00035 [−0.00116, 0.00046] |
| Sessions and distance | +0.00002 [−0.00083, 0.00085] | −0.00075 [−0.00187, 0.00041] | −0.00114 [−0.00281, 0.00061] |
| Without change | −0.00006 [−0.00096, 0.00080] | **−0.00199 [−0.00363, −0.00023]** | **−0.00198 [−0.00357, −0.00026]** |
| Without range | +0.00001 [−0.00084, 0.00084] | −0.00073 [−0.00183, 0.00039] | −0.00135 [−0.00259, 0.00007] † |
| Recent prices and distance | −0.00012 [−0.00089, 0.00064] | −0.00098 [−0.00285, 0.00102] | −0.00041 [−0.00139, 0.00064] |
| Recent prices only | −0.00007 [−0.00069, 0.00056] | −0.00020 [−0.00134, 0.00097] | −0.00065 [−0.00171, 0.00051] |

**Economic period**

| Inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| All seven inputs | +0.00064 [−0.00028, 0.00155] | +0.00046 [−0.00116, 0.00215] | −0.00012 [−0.00141, 0.00122] |
| Without distance | +0.00030 [−0.00064, 0.00120] | −0.00058 [−0.00202, 0.00085] | −0.00089 [−0.00263, 0.00076] |
| Sessions only | +0.00029 [−0.00065, 0.00119] | +0.00044 [−0.00040, 0.00125] | −0.00007 [−0.00127, 0.00107] |
| Sessions and distance | +0.00064 [−0.00029, 0.00156] | +0.00081 [−0.00091, 0.00270] | −0.00017 [−0.00224, 0.00184] |
| Without change | +0.00063 [−0.00029, 0.00155] | +0.00045 [−0.00117, 0.00216] | −0.00133 [−0.00364, 0.00092] |
| Without range | +0.00064 [−0.00028, 0.00156] | +0.00075 [−0.00086, 0.00253] | −0.00122 [−0.00336, 0.00084] |
| Recent prices and distance | +0.00057 [0.00003, 0.00111] † | +0.00114 [−0.00110, 0.00324] | +0.00041 [−0.00097, 0.00180] |
| Recent prices only | +0.00028 [−0.00029, 0.00081] | −0.00007 [−0.00117, 0.00101] | −0.00038 [−0.00142, 0.00072] |

Several mean differences are positive, but no interval stays above zero at every block length. The only one above zero with one-week blocks is logistic regression with recent prices and distance in the economic period. It includes zero with two-week blocks, and the same model scored worse than 0.25 in validation and on the predictive test. Eight combinations have intervals below zero at every block length, so they scored worse than 50/50: five MLP input sets in validation, and on the predictive test gradient boosting with all inputs or without change and the MLP without change.

### Effect of removing inputs on direction

**Validation**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | −0.00008 [−0.00062, 0.00045] | −0.00230 [−0.00574, 0.00043] | −0.00061 [−0.00185, 0.00059] |
| Change, range and distance | −0.00030 [−0.00087, 0.00025] | −0.00133 [−0.00518, 0.00225] | −0.00094 [−0.00238, 0.00063] |
| Change and range together | −0.00024 [−0.00048, −0.00000] † | +0.00181 [−0.00001, 0.00370] | +0.00093 [−0.00044, 0.00242] |
| Change | −0.00001 [−0.00004, 0.00002] | −0.00000 [−0.00001, 0.00000] | +0.00114 [−0.00140, 0.00393] |
| Range | −0.00022 [−0.00046, 0.00001] † | +0.00109 [−0.00029, 0.00252] | +0.00164 [−0.00006, 0.00337] |
| Sessions | −0.00163 [−0.00316, −0.00022] † | +0.00197 [0.00018, 0.00374] † | −0.00027 [−0.00220, 0.00165] |
| Sessions and distance | −0.00175 [−0.00325, −0.00035] † | −0.00216 [−0.00607, 0.00128] | −0.00154 [−0.00314, −0.00001] † |

**Predictive test**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | −0.00001 [−0.00029, 0.00027] | −0.00021 [−0.00134, 0.00075] | +0.00046 [−0.00091, 0.00174] |
| Change, range and distance | −0.00018 [−0.00054, 0.00020] | **−0.00185 [−0.00356, −0.00015]** | −0.00060 [−0.00215, 0.00095] |
| Change and range together | −0.00009 [−0.00021, 0.00004] | −0.00124 [−0.00244, −0.00006] † | +0.00019 [−0.00103, 0.00155] |
| Change | −0.00000 [−0.00002, 0.00001] | +0.00000 [−0.00001, 0.00001] | +0.00103 [−0.00037, 0.00235] † |
| Range | −0.00008 [−0.00020, 0.00005] | **−0.00126 [−0.00231, −0.00024]** | +0.00040 [−0.00099, 0.00174] |
| Sessions | +0.00006 [−0.00049, 0.00057] | −0.00101 [−0.00225, 0.00031] † | −0.00054 [−0.00187, 0.00083] |
| Sessions and distance | +0.00000 [−0.00048, 0.00047] | **−0.00179 [−0.00311, −0.00054]** | −0.00030 [−0.00167, 0.00102] |

**Economic period**

| Removed inputs | Logistic regression | Gradient boosting | MLP |
|---|---:|---:|---:|
| Distance | +0.00034 [−0.00002, 0.00074] | +0.00104 [−0.00025, 0.00250] | +0.00077 [−0.00012, 0.00169] |
| Change, range and distance | +0.00035 [−0.00002, 0.00076] | +0.00002 [−0.00144, 0.00177] | −0.00006 [−0.00109, 0.00099] |
| Change and range together | +0.00000 [−0.00002, 0.00002] | −0.00035 [−0.00135, 0.00072] | +0.00004 [−0.00128, 0.00134] |
| Change | +0.00001 [−0.00001, 0.00003] | +0.00001 [−0.00001, 0.00002] | +0.00121 [−0.00021, 0.00268] † |
| Range | −0.00001 [−0.00002, 0.00001] | −0.00029 [−0.00116, 0.00063] | +0.00109 [−0.00028, 0.00244] |
| Sessions | +0.00007 [−0.00066, 0.00075] | −0.00068 [−0.00212, 0.00087] | −0.00053 [−0.00204, 0.00097] |
| Sessions and distance | +0.00036 [−0.00041, 0.00110] | +0.00053 [−0.00122, 0.00250] | +0.00026 [−0.00084, 0.00138] |

No removal has an interval above zero at every block length, which would mean worse direction. On the predictive test, three removals for gradient boosting have intervals below zero at every block length, so direction improved with fewer inputs. The smaller sets still scored above 0.25. Nothing here suggests that the gain in the three-outcome score comes from predicting the side.

## Grid boundaries

| Model | Parameter | Selected | Starting grid | Position |
|---|---:|---:|---:|---:|
| logistic | c | 0.1 | 0.1, 1.0, 10.0 | lower boundary |
| boosting | depth | 2 | 2, 3, 4 | lower boundary |
| boosting | n_estimators | 50 | 50, 100, 200 | lower boundary |
| mlp | hidden | 8 | 8, 16 | lower boundary |
| mlp | epochs | 25 | 10, 25, 50 | interior |

Four of the five selected parameters sit at the lower end of their grid, which here is always the simplest model tried. The best value could lie below it. The number of epochs is inside its grid. The epoch grid could be extended upward only if 50 epochs improved the validation score by at least 0.001 over the best shorter duration ([ADR 0006](../adr/0006-rete-neurale-multistrato.md), decision 5). This did not happen for the base version. No further search was run. The reduced input sets keep these parameters, which were chosen with all inputs. A search dedicated to each set could change its score.

## MLP seeds

Every difference compares two networks with the same seed. The seed sets both the initial weights and the order of the training batches. Removing a column changes the size of the first layer, so it also changes the draws that follow. The [zero-distance control](#zero-distance-control) avoids this.

### How often removing inputs made the score worse

The ticket asks whether an effect holds “for every seed and period”. The table answers with the three periods and also with the six training boundaries, where the four validation quarters count separately.

| Difference | Five seeds in three periods | Five seeds at six training boundaries |
|---|---:|---:|
| Distance removed | 13 of 15 | 25 of 30 |
| Change, range and distance removed | 15 of 15 | 30 of 30 |
| Change and range together removed | 15 of 15 | 27 of 30 |
| Change removed | 11 of 15 | 22 of 30 |
| Range removed | 15 of 15 | 28 of 30 |
| Sessions removed | 15 of 15 | 26 of 30 |
| Sessions and distance removed | 15 of 15 | 29 of 30 |
| Distance set to zero minus all inputs | 14 of 15 | 27 of 30 |
| Distance removed minus distance set to zero | 9 of 15 | 15 of 30 |

Removing sessions or range raised the score in 15 of 15 cases by period, which confirms the earlier statement. By training boundary the counts are 26 and 28 of 30. The four exceptions for sessions all fall in February to April 2025. The two for range are seed 43 in that quarter and seed 42 in May to July 2025. Only removing all three price inputs raised the score in all 30 cases.

### Validation by seed

| Inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---:|---:|---:|---:|---:|
| All seven inputs | 0.57974 | 0.58178 | 0.57603 | 0.57642 | 0.57941 |
| Without distance | 0.58516 | 0.58610 | 0.58643 | 0.58620 | 0.58673 |
| Sessions only | 0.59145 | 0.59160 | 0.59240 | 0.59162 | 0.59200 |
| Sessions and distance | 0.59045 | 0.59322 | 0.59244 | 0.58897 | 0.59249 |
| Without change | 0.58316 | 0.57818 | 0.57911 | 0.57904 | 0.58314 |
| Without range | 0.58639 | 0.58801 | 0.58484 | 0.58800 | 0.59074 |
| Recent prices and distance | 0.59551 | 0.59285 | 0.59869 | 0.59313 | 0.59476 |
| Recent prices only | 0.61217 | 0.61157 | 0.61069 | 0.61161 | 0.61270 |
| Distance set to zero | 0.58755 | 0.58564 | 0.58598 | 0.58465 | 0.58727 |

| Removed inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance | +0.00542 | +0.00432 | +0.01040 | +0.00978 | +0.00732 | +0.00745 | 0.00265 | +0.00432 | +0.01040 | 5/5 |
| Change, range and distance | +0.01171 | +0.00983 | +0.01637 | +0.01519 | +0.01259 | +0.01314 | 0.00265 | +0.00983 | +0.01637 | 5/5 |
| Change and range together | +0.01071 | +0.01144 | +0.01642 | +0.01254 | +0.01308 | +0.01284 | 0.00220 | +0.01071 | +0.01642 | 5/5 |
| Change | +0.00342 | −0.00360 | +0.00308 | +0.00262 | +0.00374 | +0.00185 | 0.00307 | −0.00360 | +0.00374 | 4/5 |
| Range | +0.00665 | +0.00623 | +0.00882 | +0.01158 | +0.01133 | +0.00892 | 0.00251 | +0.00623 | +0.01158 | 5/5 |
| Sessions | +0.01577 | +0.01108 | +0.02266 | +0.01671 | +0.01535 | +0.01631 | 0.00416 | +0.01108 | +0.02266 | 5/5 |
| Sessions and distance | +0.03243 | +0.02979 | +0.03466 | +0.03518 | +0.03329 | +0.03307 | 0.00213 | +0.02979 | +0.03518 | 5/5 |

### Predictive test by seed

| Inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---:|---:|---:|---:|---:|
| All seven inputs | 0.58059 | 0.58054 | 0.58007 | 0.58243 | 0.57998 |
| Without distance | 0.58053 | 0.58142 | 0.58203 | 0.58125 | 0.58047 |
| Sessions only | 0.58499 | 0.58545 | 0.58428 | 0.58551 | 0.58483 |
| Sessions and distance | 0.58491 | 0.58787 | 0.58583 | 0.58643 | 0.58563 |
| Without change | 0.58129 | 0.58068 | 0.58095 | 0.58048 | 0.58128 |
| Without range | 0.58466 | 0.58438 | 0.58352 | 0.58553 | 0.58505 |
| Recent prices and distance | 0.60088 | 0.60022 | 0.59982 | 0.60057 | 0.60043 |
| Recent prices only | 0.60252 | 0.60226 | 0.60256 | 0.60198 | 0.60218 |
| Distance set to zero | 0.58078 | 0.58101 | 0.58048 | 0.58161 | 0.58026 |

| Removed inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance | −0.00006 | +0.00089 | +0.00196 | −0.00118 | +0.00049 | +0.00042 | 0.00116 | −0.00118 | +0.00196 | 3/5 |
| Change, range and distance | +0.00439 | +0.00491 | +0.00421 | +0.00308 | +0.00485 | +0.00429 | 0.00074 | +0.00308 | +0.00491 | 5/5 |
| Change and range together | +0.00431 | +0.00733 | +0.00576 | +0.00401 | +0.00565 | +0.00541 | 0.00133 | +0.00401 | +0.00733 | 5/5 |
| Change | +0.00070 | +0.00014 | +0.00088 | −0.00194 | +0.00130 | +0.00022 | 0.00128 | −0.00194 | +0.00130 | 4/5 |
| Range | +0.00406 | +0.00384 | +0.00346 | +0.00311 | +0.00507 | +0.00391 | 0.00074 | +0.00311 | +0.00507 | 5/5 |
| Sessions | +0.02029 | +0.01969 | +0.01975 | +0.01814 | +0.02045 | +0.01967 | 0.00091 | +0.01814 | +0.02045 | 5/5 |
| Sessions and distance | +0.02193 | +0.02173 | +0.02249 | +0.01955 | +0.02220 | +0.02158 | 0.00117 | +0.01955 | +0.02249 | 5/5 |

### Economic period by seed

| Inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---:|---:|---:|---:|---:|
| All seven inputs | 0.57962 | 0.58128 | 0.57917 | 0.57923 | 0.57974 |
| Without distance | 0.58394 | 0.58480 | 0.58382 | 0.58385 | 0.58473 |
| Sessions only | 0.58693 | 0.58817 | 0.58833 | 0.58731 | 0.58811 |
| Sessions and distance | 0.58765 | 0.58930 | 0.58834 | 0.58577 | 0.58954 |
| Without change | 0.57881 | 0.57885 | 0.57976 | 0.57979 | 0.58025 |
| Without range | 0.58419 | 0.58517 | 0.58553 | 0.58341 | 0.58495 |
| Recent prices and distance | 0.59056 | 0.59109 | 0.59133 | 0.59118 | 0.59160 |
| Recent prices only | 0.59687 | 0.59703 | 0.59741 | 0.59661 | 0.59708 |
| Distance set to zero | 0.58325 | 0.58487 | 0.58393 | 0.58309 | 0.58396 |

| Removed inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance | +0.00432 | +0.00352 | +0.00465 | +0.00462 | +0.00499 | +0.00442 | 0.00056 | +0.00352 | +0.00499 | 5/5 |
| Change, range and distance | +0.00731 | +0.00689 | +0.00916 | +0.00808 | +0.00837 | +0.00796 | 0.00089 | +0.00689 | +0.00916 | 5/5 |
| Change and range together | +0.00803 | +0.00802 | +0.00917 | +0.00654 | +0.00980 | +0.00831 | 0.00125 | +0.00654 | +0.00980 | 5/5 |
| Change | −0.00081 | −0.00244 | +0.00059 | +0.00056 | +0.00050 | −0.00032 | 0.00132 | −0.00244 | +0.00059 | 3/5 |
| Range | +0.00457 | +0.00389 | +0.00636 | +0.00418 | +0.00521 | +0.00484 | 0.00098 | +0.00389 | +0.00636 | 5/5 |
| Sessions | +0.01094 | +0.00980 | +0.01216 | +0.01195 | +0.01186 | +0.01134 | 0.00098 | +0.00980 | +0.01216 | 5/5 |
| Sessions and distance | +0.01725 | +0.01574 | +0.01824 | +0.01738 | +0.01734 | +0.01719 | 0.00090 | +0.01574 | +0.01824 | 5/5 |

SD is the sample standard deviation over the five seeds. In validation the full network itself ranges from 0.57603 to 0.58178 depending on the seed. This spread of 0.00575 is similar in size to the average effect of removing distance, so a single seed says little about effects that small.

### Validation quarters by seed

Mean increase, sample standard deviation in parentheses, and seeds with a positive difference.

| Removed inputs | August to October 2024 | November 2024 to January 2025 | February to April 2025 | May to July 2025 |
|---|---:|---:|---:|---:|
| Distance | +0.00234 (0.00164), 4/5 | +0.00148 (0.00246), 4/5 | +0.00701 (0.00956), 4/5 | +0.01876 (0.00201), 5/5 |
| Change, range and distance | +0.00578 (0.00130), 5/5 | +0.00843 (0.00146), 5/5 | +0.02779 (0.01007), 5/5 | +0.01100 (0.00199), 5/5 |
| Change and range together | +0.00735 (0.00106), 5/5 | +0.01407 (0.00191), 5/5 | +0.03112 (0.00851), 5/5 | −0.00040 (0.00237), 2/5 |
| Change | +0.00195 (0.00161), 4/5 | +0.00586 (0.00747), 4/5 | −0.00382 (0.01397), 2/5 | +0.00332 (0.00238), 5/5 |
| Range | +0.00525 (0.00104), 5/5 | +0.01385 (0.00793), 5/5 | +0.01625 (0.01483), 4/5 | +0.00081 (0.00127), 4/5 |
| Sessions | +0.03039 (0.00240), 5/5 | +0.02532 (0.00460), 5/5 | −0.00777 (0.01569), 1/5 | +0.01660 (0.00197), 5/5 |
| Sessions and distance | +0.03285 (0.00166), 5/5 | +0.02757 (0.00123), 5/5 | +0.01322 (0.00965), 4/5 | +0.05766 (0.00215), 5/5 |

For every removal, February to April 2025 has the largest spread between seeds. The standard deviations there run from 0.00851 to 0.01569, against 0.00793 at most in the other quarters.

### Zero-distance control

The control removes the information in distance while keeping the network's width and initial weights.

**Validation**

| Difference | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance set to zero minus all inputs | +0.00781 | +0.00386 | +0.00995 | +0.00822 | +0.00786 | +0.00754 | 0.00224 | +0.00386 | +0.00995 | 5/5 |
| Distance removed minus distance set to zero | −0.00238 | +0.00046 | +0.00045 | +0.00155 | −0.00054 | −0.00009 | 0.00148 | −0.00238 | +0.00155 | 3/5 |

**Predictive test**

| Difference | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance set to zero minus all inputs | +0.00018 | +0.00047 | +0.00041 | −0.00081 | +0.00028 | +0.00011 | 0.00053 | −0.00081 | +0.00047 | 4/5 |
| Distance removed minus distance set to zero | −0.00024 | +0.00041 | +0.00155 | −0.00037 | +0.00021 | +0.00031 | 0.00076 | −0.00037 | +0.00155 | 3/5 |

**Economic period**

| Difference | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance set to zero minus all inputs | +0.00363 | +0.00359 | +0.00476 | +0.00386 | +0.00422 | +0.00401 | 0.00049 | +0.00359 | +0.00476 | 5/5 |
| Distance removed minus distance set to zero | +0.00069 | −0.00007 | −0.00011 | +0.00076 | +0.00077 | +0.00041 | 0.00046 | −0.00011 | +0.00077 | 3/5 |

**By validation quarter**

| Difference | August to October 2024 | November 2024 to January 2025 | February to April 2025 | May to July 2025 |
|---|---:|---:|---:|---:|
| Distance set to zero minus all inputs | +0.00237 (0.00117), 5/5 | +0.00070 (0.00140), 4/5 | +0.00678 (0.00906), 4/5 | +0.02007 (0.00241), 5/5 |
| Distance removed minus distance set to zero | −0.00003 (0.00095), 2/5 | +0.00078 (0.00289), 3/5 | +0.00023 (0.00238), 2/5 | −0.00131 (0.00258), 2/5 |

Averaged over the seeds, setting distance to zero raised the Brier score by 0.00754, 0.00011 and 0.00401. Removing it raised the score by 0.00745, 0.00042 and 0.00442. The two versions differ from each other by at most 0.00041 on average, with no consistent sign. The change in network width does not appear to explain the effect of distance.

With seed 42 alone, the paired intervals are:

| Difference | Validation | Predictive test | Economic period |
|---|---:|---:|---:|
| Distance set to zero minus all inputs | +0.00781 [−0.00207, 0.01819] | +0.00018 [−0.00348, 0.00480] | +0.00363 [−0.00184, 0.00913] |
| Distance removed minus distance set to zero | **−0.00238 [−0.00381, −0.00103]** | −0.00024 [−0.00110, 0.00069] | +0.00069 [−0.00013, 0.00149] † |

In validation the seed 42 network without the distance column scored better than the control at every block length. Across the five seeds that difference averages −0.00009 and changes sign. The interval describes one pair of trained networks. It does not cover the variation between seeds.

### April 2025

The research plan reports a reversal within April 2025. The predictions of all five seeds are saved, so issue `#61` can study it without retraining. The two halves have 806 and 802 signals.

| Half | Inputs | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 to 15 April | All seven inputs | 0.78957 | 0.85462 | 0.74387 | 0.74902 | 0.81051 | 0.78952 |
| 1 to 15 April | Without distance | 0.67861 | 0.67898 | 0.68191 | 0.68423 | 0.68482 | 0.68171 |
| 1 to 15 April | Distance set to zero | 0.69016 | 0.68056 | 0.68599 | 0.67143 | 0.68110 | 0.68185 |
| 16 to 30 April | All seven inputs | 0.50934 | 0.53797 | 0.51682 | 0.51850 | 0.51876 | 0.52028 |
| 16 to 30 April | Without distance | 0.64114 | 0.63949 | 0.62894 | 0.63107 | 0.64205 | 0.63654 |
| 16 to 30 April | Distance set to zero | 0.64784 | 0.64417 | 0.63680 | 0.62384 | 0.63955 | 0.63844 |

The reversal appears with every seed: without distance the network scored better in the first half and worse in the second. The same happens with distance set to zero. Issue `#61` covers the analysis.

## Reconciliation with earlier figures

| Table in section 3.5 | Result |
|---|---|
| Brier scores of the 24 combinations in three periods | All 72 match at five decimals |
| Recent prices added to sessions and distance | All nine means match. The six test-period intervals match. The three validation intervals differ, see below |
| Predictive increase by removed group | All 12 match |
| Contribution of distance | All nine means match. The six test-period intervals match. The three validation intervals differ, see below |
| Direction scores on the predictive test, and 0.24943 in the economic period | All 25 match |
| Mean increase over five seeds | All 15 match |
| Zero-distance control with seed 42 | 0.58755, 0.58078 and 0.58325 match |
| Sessions and range worse “for every seed and period” | Confirmed for the three periods, not for every training boundary |

The earlier validation intervals drew blocks separately within each quarter. This page draws them from all quarters together, as [ADR 0027](../adr/0027-confronti-predittivi-retrospettivi.md) requires. Drawing by quarter, one quarter after the other from the same generator, reproduces all six earlier intervals at five decimals. The command is `uv run python docs/superpowers/plans/2026-12-23-issue-59-60-intervalli.py` at commit `d339bd1`. No conclusion changes: with one-week blocks, the same intervals exclude zero under both rules.

## How to reproduce

| Item | Value |
|---|---|
| Training | `uv run python scripts/build_input_study.py`, 114 seconds with 14 processes, at commit `e34944021e771ea53b96e6f296e2659eab40c0fd`. It runs 366 fits and writes the ignored `artifacts/issue59/input_study.parquet` |
| Analysis | `uv run python scripts/input_study.py`, 27 seconds, at commit `e34944021e771ea53b96e6f296e2659eab40c0fd`. It writes aggregates to the ignored `artifacts/issue59/results.md` |
| Reference archive | `uv run python scripts/build_analysis_archive.py`, at commit `e34944021e771ea53b96e6f296e2659eab40c0fd`. Exact replication requires lawful access to the EUR/USD data |
| Series | 24 combinations with seed 42, the eight MLP input sets with seeds 43 to 46, and the zero-distance control with seeds 42 to 46: 61 in all, each at six training boundaries |
| Validation | 18,844 signals from 1 August 2024 to 31 July 2025. By quarter 4,810, 4,636, 4,602 and 4,796 |
| Predictive test | 9,368 signals from 1 August 2025 to 31 January 2026 |
| Economic period | 9,250 signals from 1 February to 28 July 2026 |
| Exclusions | No indeterminate outcomes, zero sums or ties. Candidates excluded before forecasting are listed in the [benchmark comparisons](predictive-comparisons.md#how-to-reproduce) |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42 restarted for each interval, resampling without strata. Blocks do not cross quarter boundaries |
| Blocks at 1, 2 and 4 weeks | Validation 56, 28, 16. Predictive test 27, 14, 7. Economic period 26, 13, 7 |
| Undefined draws | None |

The analysis stops without writing if any check fails. With all inputs and seed 42, the predictions of the three families must match the original ones bit for bit in the three periods. The signal counts, the selected parameters and the recorded Brier scores must match `tests/expected_issue2.json`.

## Limitations

- All results are exploratory. Repeating them with versioned code does not make them confirmatory.
- More seeds measure how much the MLP depends on its initialization, on one market history. They do not show that a result holds on new dates. The five values are not a sample of periods, so they have no interval.
- There are 204 paired comparisons, each at three block lengths: 63 on the Brier score, 135 on direction and six for the control. There is no correction for multiple comparisons, so some intervals can exclude zero by chance.
- Validation scores of the full input set are affected by selection, because the same period chose its parameters. The reduced sets reuse those parameters, which may favor the full set.
- An interval that includes zero leaves a comparison unresolved. It does not show that an input is useless.
- Forecasts overlap, since each looks four hours ahead every 15 minutes. The number of signals overstates the independent evidence.
- Seven four-week blocks on each test period give rough intervals. They are a sensitivity check.
- The data cover one currency pair and one broker feed.
