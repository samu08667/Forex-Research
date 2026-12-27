# Validation and predictive test performance gap

Results for issue `#61` (RES-04), 25 December 2026. This page checks the exploratory figures in [section 3.4 of the research plan](research-plan.md#34-when-did-the-mlp-outperform-the-time-band-reference) and answers observation 13 of the [December review](../analisi-dati-test-2026-12-11.md).

- **The advantage changed from +0.00739 in validation to −0.00451 on the predictive test. Most of that change comes from the reference: the time-band Brier score fell by 0.01105, while the score of the original MLP (seed 42) rose by 0.00085. The sign of the MLP's own change depends on the seed.**
- **The validation advantage was concentrated. April 2025 supplied 60.60% of the net difference, and four dates in that month supplied 57.67%. Without April in the scoring, the difference is +0.00318.**
- **Every interval for a whole period includes zero at one, two and four weeks. Keeping only non-overlapping windows from the first signal, the validation difference is +0.00095 with April and −0.00572 without it. The data do not establish an advantage in either direction.**
- **Within April, the order of the MLP with and without distance reversed between the two halves for all five seeds.**
- **The reconciliation and the signal-time replay support the reproducibility of the figures and, on the sampled instants, the timing of the inputs. They do not explain the gap.**

Every comparison on this page is retrospective and exploratory. The periods had already been inspected, several groups were chosen after seeing the results, and the intervals are not adjusted for multiple comparisons. Nothing here changes the ranking, the selected versions, the parameters or the economic decision.

## Definitions

| Term | Rule |
|---|---|
| Difference, or advantage | Time-band Brier score minus MLP Brier score, on the same signals. **Positive favors the MLP.** |
| Periods | Validation, predictive test and economic dates, by UTC time of the signal. Starts are included and ends excluded. The economic dates only diagnose the forecasts. This page reports no returns, costs or simulations. |
| Contribution | Sum of the differences in a group divided by all signals of the period. The contributions of a full split add up to the difference of the period. |
| Share of the net difference | Sum of the differences in a group divided by the sum over the whole sample. It can be negative or exceed 100%. Shares of overlapping groups must not be added. |
| Volatility | Sample standard deviation, in pips, of the midpoint change between the two latest 15-minute closes known at the signal. It uses the evaluable signals of the group only. |
| Distance | Distance from the reference price to each barrier, in pips. |
| Thirds | Three groups of barrier distance. The edges come from all validation distances and are applied unchanged to the predictive test. A distance equal to an edge goes to the upper group. |
| Non-overlapping windows | In time order, keep a signal at `t` and skip the others through `t + 4 h` inclusive. |
| Thinning phase | One of 17 subsets formed by the index of the UTC quarter-hour modulo 17. Two signals in the same phase are more than four hours apart, and the 17 phases together contain every signal once. |
| Sparse group | Fewer than 30 touches, or touches in fewer than 10 weeks. This is only a warning. The row stays, and no conclusion is drawn from it. It is shown for hours and thirds. Months, April, its halves and the selected dates last less than 10 weeks by construction. |

**The thirds are not the reference bins.** They use the distances of the whole validation period, including later ones, so they are a retrospective split. The distance references in the [benchmark comparisons](predictive-comparisons.md#adding-barrier-distance-to-the-references) recompute their edges at each boundary from training data alone ([ADR 0027](../adr/0027-confronti-predittivi-retrospettivi.md)).

Tables without a seed column use seed 42, the original network.

## Reconciled totals

| Sample | Signals | Main reference Brier | Band Brier | MLP Brier | Band minus MLP |
|---|---:|---:|---:|---:|---:|
| Validation | 18,844 | 0.63775 | 0.58713 | 0.57974 | +0.00739 |
| Predictive test | 9,368 | 0.63017 | 0.57609 | 0.58059 | −0.00451 |
| Economic dates | 9,250 | 0.62037 | 0.58374 | 0.57962 | +0.00412 |

These are the original figures: 0.57974 against 0.58713 in validation and 0.58059 against 0.57609 on the predictive test.

## What changed between the periods

The change in the advantage is the change in the reference minus the change in the network. Each value is the predictive test minus validation, so a negative change in a score is an improvement.

| Seed | Forecast | Band change | Forecast change | Change in band minus forecast |
|---|---|---:|---:|---:|
| 42 | mlp | −0.01105 | +0.00085 | −0.01190 |
| 42 | without distance | −0.01105 | −0.00463 | −0.00641 |
| 43 | mlp | −0.01105 | −0.00124 | −0.00980 |
| 43 | without distance | −0.01105 | −0.00467 | −0.00637 |
| 44 | mlp | −0.01105 | +0.00404 | −0.01509 |
| 44 | without distance | −0.01105 | −0.00440 | −0.00664 |
| 45 | mlp | −0.01105 | +0.00600 | −0.01705 |
| 45 | without distance | −0.01105 | −0.00496 | −0.00609 |
| 46 | mlp | −0.01105 | +0.00057 | −0.01162 |
| 46 | without distance | −0.01105 | −0.00626 | −0.00478 |
| none | overall | −0.01105 | −0.00757 | −0.00347 |

- **The reference.** The time-band score improved by 0.01105. The main reference (`overall`), which knows neither the time of day nor the distance, also improved, by 0.00757.
- **The full MLP.** It shared little or none of that improvement. Its score rose with four seeds and fell by 0.00124 with seed 43.
- **The MLP without distance.** It improved with every seed, by less than the time bands. Its advantage was small to begin with.

This is arithmetic, not a cause. The observed outcomes also differ between the two samples, and they affect every score.

### By seed

**Time bands minus MLP**

| Sample | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | +0.00739 | +0.00535 | +0.01110 | +0.01071 | +0.00772 | +0.00846 | 0.00242 | +0.00535 | +0.01110 | 5 of 5 |
| August to October 2024 | −0.01084 | −0.00628 | −0.00807 | −0.00827 | −0.00825 | −0.00834 | 0.00163 | −0.01084 | −0.00628 | 0 of 5 |
| November 2024 to January 2025 | +0.00738 | +0.01008 | +0.00728 | +0.00847 | +0.00961 | +0.00856 | 0.00127 | +0.00728 | +0.01008 | 5 of 5 |
| February to April 2025 | +0.02386 | +0.00759 | +0.03222 | +0.03148 | +0.02045 | +0.02312 | 0.01002 | +0.00759 | +0.03222 | 5 of 5 |
| May to July 2025 | +0.00988 | +0.01031 | +0.01377 | +0.01197 | +0.00971 | +0.01113 | 0.00172 | +0.00971 | +0.01377 | 5 of 5 |
| Predictive test | −0.00451 | −0.00445 | −0.00398 | −0.00634 | −0.00389 | −0.00464 | 0.00099 | −0.00634 | −0.00389 | 0 of 5 |
| Economic dates | +0.00412 | +0.00246 | +0.00457 | +0.00451 | +0.00400 | +0.00393 | 0.00086 | +0.00246 | +0.00457 | 5 of 5 |

**Time bands minus MLP without distance**

| Sample | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | SD | Min | Max | Positive seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | +0.00197 | +0.00103 | +0.00070 | +0.00093 | +0.00040 | +0.00101 | 0.00059 | +0.00040 | +0.00197 | 5 of 5 |
| August to October 2024 | −0.01049 | −0.01032 | −0.01110 | −0.01097 | −0.01052 | −0.01068 | 0.00034 | −0.01110 | −0.01032 | 0 of 5 |
| November 2024 to January 2025 | +0.01013 | +0.00701 | +0.00400 | +0.00688 | +0.00740 | +0.00708 | 0.00218 | +0.00400 | +0.01013 | 5 of 5 |
| February to April 2025 | +0.01496 | +0.01646 | +0.01737 | +0.01758 | +0.01419 | +0.01611 | 0.00149 | +0.01419 | +0.01758 | 5 of 5 |
| May to July 2025 | −0.00589 | −0.00816 | −0.00664 | −0.00887 | −0.00864 | −0.00764 | 0.00131 | −0.00887 | −0.00589 | 0 of 5 |
| Predictive test | −0.00445 | −0.00534 | −0.00594 | −0.00516 | −0.00438 | −0.00505 | 0.00065 | −0.00594 | −0.00438 | 0 of 5 |
| Economic dates | −0.00020 | −0.00106 | −0.00007 | −0.00011 | −0.00099 | −0.00049 | 0.00049 | −0.00106 | −0.00007 | 0 of 5 |

Both networks beat the time bands in validation and trailed them on the predictive test with all five seeds. In validation the average advantage is +0.00846 with distance and +0.00101 without it. In May to July 2025 the two networks fall on opposite sides of the reference with every seed. For the full MLP, the spread between seeds is largest in February to April 2025. Direct differences between the two networks are in [input contributions](input-contributions.md#mlp-seeds).

Five seeds on the same history are not five periods, so they have no interval.

## Differences over time

### By quarter

The cuts at 1 November 2025 and 1 May 2026 continue the three-month pattern and are descriptive only. They are neither training nor resampling boundaries. Those rows are new and have no earlier source. They were checked by recombining them into their period. The last economic row is partial, because the data end on 28 July 2026.

**Validation**

| Quarter | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2024-08-01 to 2024-11-01 | 4,810 | 2,561 | 0.54240 | 0.55324 | −0.01084 | −0.00277 |
| 2024-11-01 to 2025-02-01 | 4,636 | 2,655 | 0.59776 | 0.59037 | +0.00738 | +0.00182 |
| 2025-02-01 to 2025-05-01 | 4,602 | 2,461 | 0.62467 | 0.60082 | +0.02386 | +0.00583 |
| 2025-05-01 to 2025-08-01 | 4,796 | 2,244 | 0.58570 | 0.57581 | +0.00988 | +0.00252 |
| all signals | 18,844 | 9,921 | 0.58713 | 0.57974 | +0.00739 | +0.00739 |

**Validation halves**

| Half | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2024-08-01 to 2025-02-01 | 9,446 | 5,216 | 0.56957 | 0.57147 | −0.00190 | −0.00095 |
| 2025-02-01 to 2025-08-01 | 9,398 | 4,705 | 0.60478 | 0.58806 | +0.01673 | +0.00834 |
| all signals | 18,844 | 9,921 | 0.58713 | 0.57974 | +0.00739 | +0.00739 |

**Predictive test**

| Quarter | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2025-08-01 to 2025-11-01 | 4,800 | 2,303 | 0.57020 | 0.58066 | −0.01046 | −0.00536 |
| 2025-11-01 to 2026-02-01 | 4,568 | 2,478 | 0.58227 | 0.58052 | +0.00175 | +0.00085 |
| all signals | 9,368 | 4,781 | 0.57609 | 0.58059 | −0.00451 | −0.00451 |

**Economic dates**

| Quarter | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02-01 to 2026-05-01 | 4,684 | 2,219 | 0.57422 | 0.55749 | +0.01673 | +0.00847 |
| 2026-05-01 to end of data (partial) | 4,566 | 2,301 | 0.59351 | 0.60232 | −0.00881 | −0.00435 |
| all signals | 9,250 | 4,520 | 0.58374 | 0.57962 | +0.00412 | +0.00412 |

The MLP trailed the time bands in the first validation quarter and led in the next three. On the predictive test it trailed in the first three months and led slightly in the last three. February to April shows a positive difference in both 2025 and 2026. Two years do not establish a seasonal pattern.

### By month

**Validation**

| Month | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2024-08 | 1,602 | 890 | 0.54435 | 0.55202 | −0.00767 | −0.00065 |
| 2024-09 | 1,518 | 873 | 0.57880 | 0.59651 | −0.01771 | −0.00143 |
| 2024-10 | 1,690 | 798 | 0.50786 | 0.51554 | −0.00768 | −0.00069 |
| 2024-11 | 1,540 | 1,062 | 0.64562 | 0.63331 | +0.01231 | +0.00101 |
| 2024-12 | 1,490 | 664 | 0.54813 | 0.54579 | +0.00234 | +0.00018 |
| 2025-01 | 1,606 | 929 | 0.59791 | 0.59057 | +0.00734 | +0.00063 |
| 2025-02 | 1,472 | 643 | 0.57491 | 0.55158 | +0.02334 | +0.00182 |
| 2025-03 | 1,522 | 903 | 0.59079 | 0.59668 | −0.00589 | −0.00048 |
| 2025-04 | 1,608 | 915 | 0.70230 | 0.64980 | +0.05249 | +0.00448 |
| 2025-05 | 1,602 | 684 | 0.58851 | 0.56799 | +0.02052 | +0.00174 |
| 2025-06 | 1,514 | 747 | 0.60450 | 0.59388 | +0.01063 | +0.00085 |
| 2025-07 | 1,680 | 813 | 0.56607 | 0.56699 | −0.00093 | −0.00008 |
| all signals | 18,844 | 9,921 | 0.58713 | 0.57974 | +0.00739 | +0.00739 |

**Predictive test**

| Month | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2025-08 | 1,524 | 747 | 0.58750 | 0.59179 | −0.00428 | −0.00070 |
| 2025-09 | 1,596 | 786 | 0.54766 | 0.57299 | −0.02533 | −0.00432 |
| 2025-10 | 1,680 | 770 | 0.57591 | 0.57785 | −0.00194 | −0.00035 |
| 2025-11 | 1,472 | 742 | 0.54744 | 0.56692 | −0.01948 | −0.00306 |
| 2025-12 | 1,568 | 833 | 0.55834 | 0.56286 | −0.00453 | −0.00076 |
| 2026-01 | 1,528 | 903 | 0.64039 | 0.61175 | +0.02864 | +0.00467 |
| all signals | 9,368 | 4,781 | 0.57609 | 0.58059 | −0.00451 | −0.00451 |

**Economic dates**

| Month | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02 | 1,472 | 596 | 0.54583 | 0.53588 | +0.00995 | +0.00158 |
| 2026-03 | 1,600 | 1,009 | 0.62721 | 0.60921 | +0.01800 | +0.00311 |
| 2026-04 | 1,612 | 614 | 0.54754 | 0.52589 | +0.02165 | +0.00377 |
| 2026-05 | 1,524 | 722 | 0.58528 | 0.60084 | −0.01556 | −0.00256 |
| 2026-06 | 1,596 | 944 | 0.62699 | 0.64503 | −0.01804 | −0.00311 |
| 2026-07 | 1,446 | 635 | 0.56524 | 0.55674 | +0.00849 | +0.00133 |
| all signals | 9,250 | 4,520 | 0.58374 | 0.57962 | +0.00412 | +0.00412 |

April 2025 has the worst score of the period for both forecasts, and the largest difference between them. On the predictive test the largest losses fall in September and November 2025, and January 2026 offsets part of them.

### By UTC hour

Hours without signals are omitted. The same comparison by four-hour band is in the [benchmark comparisons](predictive-comparisons.md#where-the-time-bands-gained-on-the-mlp).

**Validation**

| UTC hour | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution | Weeks with touches |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | 820 | 173 | 0.35759 | 0.35930 | −0.00171 | −0.00007 | 38 |
| 01 | 820 | 144 | 0.30562 | 0.32077 | −0.01514 | −0.00066 | 31 |
| 02 | 820 | 169 | 0.35155 | 0.35296 | −0.00141 | −0.00006 | 36 |
| 03 | 820 | 256 | 0.51098 | 0.46340 | +0.04759 | +0.00207 | 43 |
| 04 | 1,036 | 509 | 0.63523 | 0.69520 | −0.05997 | −0.00330 | 53 |
| 05 | 1,036 | 617 | 0.66196 | 0.72142 | −0.05946 | −0.00327 | 55 |
| 06 | 1,036 | 643 | 0.66847 | 0.65047 | +0.01800 | +0.00099 | 55 |
| 07 | 1,036 | 607 | 0.65966 | 0.63449 | +0.02518 | +0.00138 | 54 |
| 08 | 1,036 | 566 | 0.70559 | 0.62913 | +0.07646 | +0.00420 | 54 |
| 09 | 1,036 | 656 | 0.68417 | 0.65606 | +0.02811 | +0.00155 | 54 |
| 10 | 1,036 | 746 | 0.66290 | 0.64320 | +0.01970 | +0.00108 | 55 |
| 11 | 1,036 | 784 | 0.65330 | 0.64005 | +0.01326 | +0.00073 | 55 |
| 12 | 1,036 | 826 | 0.65151 | 0.67862 | −0.02711 | −0.00149 | 55 |
| 13 | 1,036 | 836 | 0.64986 | 0.66586 | −0.01600 | −0.00088 | 55 |
| 14 | 1,036 | 738 | 0.66486 | 0.65122 | +0.01364 | +0.00075 | 55 |
| 15 | 1,036 | 608 | 0.68464 | 0.62971 | +0.05493 | +0.00302 | 55 |
| 16 | 1,024 | 463 | 0.60944 | 0.59702 | +0.01242 | +0.00067 | 53 |
| 17 | 344 | 150 | 0.59038 | 0.58521 | +0.00517 | +0.00009 | 18 |
| 21 | 270 | 63 | 0.38902 | 0.40151 | −0.01249 | −0.00018 | 19 |
| 22 | 678 | 174 | 0.42471 | 0.42376 | +0.00095 | +0.00003 | 31 |
| 23 | 816 | 193 | 0.39597 | 0.37929 | +0.01668 | +0.00072 | 34 |
| all signals | 18,844 | 9,921 | 0.58713 | 0.57974 | +0.00739 | +0.00739 | 55 |

**Predictive test**

| UTC hour | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution | Weeks with touches | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 00 | 404 | 91 | 0.37599 | 0.36559 | +0.01039 | +0.00045 | 20 |  |
| 01 | 404 | 92 | 0.37991 | 0.37989 | +0.00001 | +0.00000 | 20 |  |
| 02 | 404 | 83 | 0.34813 | 0.34861 | −0.00047 | −0.00002 | 20 |  |
| 03 | 404 | 97 | 0.39786 | 0.39545 | +0.00240 | +0.00010 | 23 |  |
| 04 | 516 | 247 | 0.62782 | 0.66388 | −0.03606 | −0.00199 | 26 |  |
| 05 | 516 | 302 | 0.65678 | 0.72862 | −0.07184 | −0.00396 | 27 |  |
| 06 | 516 | 329 | 0.67102 | 0.66447 | +0.00655 | +0.00036 | 27 |  |
| 07 | 516 | 298 | 0.65468 | 0.65775 | −0.00307 | −0.00017 | 27 |  |
| 08 | 516 | 277 | 0.68980 | 0.63680 | +0.05301 | +0.00292 | 27 |  |
| 09 | 516 | 312 | 0.67980 | 0.69676 | −0.01696 | −0.00093 | 27 |  |
| 10 | 516 | 356 | 0.66749 | 0.67705 | −0.00956 | −0.00053 | 27 |  |
| 11 | 516 | 414 | 0.65100 | 0.63688 | +0.01412 | +0.00078 | 27 |  |
| 12 | 516 | 421 | 0.64832 | 0.64683 | +0.00149 | +0.00008 | 27 |  |
| 13 | 516 | 377 | 0.66083 | 0.66157 | −0.00074 | −0.00004 | 27 |  |
| 14 | 516 | 357 | 0.66652 | 0.67474 | −0.00822 | −0.00045 | 27 |  |
| 15 | 516 | 277 | 0.68923 | 0.68307 | +0.00615 | +0.00034 | 27 |  |
| 16 | 508 | 198 | 0.55167 | 0.58872 | −0.03706 | −0.00201 | 25 |  |
| 17 | 244 | 101 | 0.57104 | 0.56570 | +0.00534 | +0.00014 | 13 |  |
| 21 | 104 | 10 | 0.19434 | 0.19032 | +0.00401 | +0.00004 | 5 | sparse |
| 22 | 304 | 57 | 0.32270 | 0.32228 | +0.00042 | +0.00001 | 16 |  |
| 23 | 400 | 85 | 0.35764 | 0.34919 | +0.00845 | +0.00036 | 18 |  |
| all signals | 9,368 | 4,781 | 0.57609 | 0.58059 | −0.00451 | −0.00451 | 27 |  |

**Economic dates**

| UTC hour | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution | Weeks with touches | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 00 | 404 | 94 | 0.38608 | 0.39354 | −0.00745 | −0.00033 | 19 |  |
| 01 | 404 | 77 | 0.32576 | 0.35283 | −0.02708 | −0.00118 | 19 |  |
| 02 | 404 | 86 | 0.35801 | 0.36457 | −0.00656 | −0.00029 | 20 |  |
| 03 | 404 | 142 | 0.55526 | 0.51993 | +0.03534 | +0.00154 | 24 |  |
| 04 | 508 | 235 | 0.62367 | 0.64549 | −0.02181 | −0.00120 | 25 |  |
| 05 | 508 | 284 | 0.65012 | 0.72456 | −0.07444 | −0.00409 | 25 |  |
| 06 | 508 | 297 | 0.65663 | 0.64955 | +0.00708 | +0.00039 | 25 |  |
| 07 | 508 | 265 | 0.63803 | 0.62516 | +0.01286 | +0.00071 | 26 |  |
| 08 | 508 | 266 | 0.68575 | 0.62853 | +0.05722 | +0.00314 | 26 |  |
| 09 | 508 | 290 | 0.68023 | 0.66733 | +0.01290 | +0.00071 | 26 |  |
| 10 | 508 | 353 | 0.66555 | 0.66062 | +0.00493 | +0.00027 | 26 |  |
| 11 | 508 | 376 | 0.66023 | 0.65160 | +0.00863 | +0.00047 | 26 |  |
| 12 | 508 | 381 | 0.65813 | 0.66902 | −0.01089 | −0.00060 | 26 |  |
| 13 | 508 | 353 | 0.66590 | 0.65949 | +0.00640 | +0.00035 | 26 |  |
| 14 | 508 | 309 | 0.67772 | 0.65439 | +0.02333 | +0.00128 | 26 |  |
| 15 | 508 | 251 | 0.69376 | 0.65759 | +0.03617 | +0.00199 | 26 |  |
| 16 | 508 | 206 | 0.56414 | 0.56233 | +0.00181 | +0.00010 | 25 |  |
| 17 | 100 | 37 | 0.53618 | 0.51459 | +0.02159 | +0.00023 | 5 | sparse |
| 21 | 162 | 27 | 0.29341 | 0.30100 | −0.00759 | −0.00013 | 10 | sparse |
| 22 | 364 | 86 | 0.39110 | 0.38242 | +0.00869 | +0.00034 | 20 |  |
| 23 | 404 | 105 | 0.42444 | 0.41516 | +0.00928 | +0.00041 | 22 |  |
| all signals | 9,250 | 4,520 | 0.58374 | 0.57962 | +0.00412 | +0.00412 | 26 |  |

- **Hours 04 and 05.** The MLP trailed the time bands in all three periods. This weakness was already present in validation.
- **Hour 08.** This is the MLP's largest lead in all three periods.
- **Hours 07, 09, 10, 14 and 16.** The difference changed from positive in validation to negative on the predictive test, and was positive again on the economic dates.
- **Hours 03 and 15.** The MLP still led on the predictive test, by much less than in validation.

Single hours have no intervals.

## Sample profile

| Group | Signals | Volatility (pips) | Mean distance (pips) | Touches | Touch rate | Upper first | Upper rate | Lower first | Lower rate | Expiries | Expiry rate | Upper share of touches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 18,844 | 6.16 | 21.52 | 9,921 | 52.65% | 5,015 | 26.61% | 4,906 | 26.03% | 8,923 | 47.35% | 50.55% |
| Validation, 2024-08-01 to 2024-11-01 | 4,810 | 4.29 | 14.12 | 2,561 | 53.24% | 1,259 | 26.17% | 1,302 | 27.07% | 2,249 | 46.76% | 49.16% |
| Validation, 2024-11-01 to 2025-02-01 | 4,636 | 6.35 | 20.32 | 2,655 | 57.27% | 1,292 | 27.87% | 1,363 | 29.40% | 1,981 | 42.73% | 48.66% |
| Validation, 2025-02-01 to 2025-05-01 | 4,602 | 7.42 | 25.75 | 2,461 | 53.48% | 1,354 | 29.42% | 1,107 | 24.05% | 2,141 | 46.52% | 55.02% |
| Validation, 2025-05-01 to 2025-08-01 | 4,796 | 6.21 | 26.02 | 2,244 | 46.79% | 1,110 | 23.14% | 1,134 | 23.64% | 2,552 | 53.21% | 49.47% |
| Predictive test | 9,368 | 4.77 | 18.16 | 4,781 | 51.04% | 2,370 | 25.30% | 2,411 | 25.74% | 4,587 | 48.96% | 49.57% |
| Predictive test, 2025-08-01 to 2025-11-01 | 4,800 | 5.28 | 20.32 | 2,303 | 47.98% | 1,134 | 23.62% | 1,169 | 24.35% | 2,497 | 52.02% | 49.24% |
| Predictive test, 2025-11-01 to 2026-02-01 | 4,568 | 4.17 | 15.89 | 2,478 | 54.25% | 1,236 | 27.06% | 1,242 | 27.19% | 2,090 | 45.75% | 49.88% |
| Economic dates | 9,250 | 4.60 | 18.49 | 4,520 | 48.86% | 2,123 | 22.95% | 2,397 | 25.91% | 4,730 | 51.14% | 46.97% |
| Economic dates, 2026-02-01 to 2026-05-01 | 4,684 | 5.16 | 21.27 | 2,219 | 47.37% | 1,073 | 22.91% | 1,146 | 24.47% | 2,465 | 52.63% | 48.36% |
| Economic dates, 2026-05-01 to end of data (partial) | 4,566 | 3.95 | 15.63 | 2,301 | 50.39% | 1,050 | 23.00% | 1,251 | 27.40% | 2,265 | 49.61% | 45.63% |
| 1 to 15 April 2025 | 806 | 11.63 | 26.70 | 656 | 81.39% | 401 | 49.75% | 255 | 31.64% | 150 | 18.61% | 61.13% |
| 16 to 30 April 2025 | 802 | 8.02 | 38.10 | 259 | 32.29% | 114 | 14.21% | 145 | 18.08% | 543 | 67.71% | 44.02% |
| April 2025 | 1,608 | 10.00 | 32.39 | 915 | 56.90% | 515 | 32.03% | 400 | 24.88% | 693 | 43.10% | 56.28% |

The predictive test had lower volatility, narrower barriers and slightly fewer touches than validation. The two sides were close to balanced in both periods.

### Thirds of barrier distance

The edges are 19.15 and 23.60 pips.

**Validation**

| Distance per side | Signals | Volatility (pips) | Mean distance (pips) | Touches | Touch rate | Upper first | Upper rate | Lower first | Lower rate | Expiries | Expiry rate | Upper share of touches | Band Brier | MLP Brier | Band minus MLP | Weeks with touches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| below 19.15 pips | 6,279 | 5.08 | 14.79 | 3,629 | 57.80% | 1,769 | 28.17% | 1,860 | 29.62% | 2,650 | 42.20% | 48.75% | 0.57293 | 0.57315 | −0.00023 | 22 |
| 19.15 to below 23.60 pips | 6,218 | 5.97 | 21.53 | 3,305 | 53.15% | 1,637 | 26.33% | 1,668 | 26.83% | 2,913 | 46.85% | 49.53% | 0.59034 | 0.58754 | +0.00280 | 24 |
| at least 23.60 pips | 6,347 | 7.21 | 28.15 | 2,987 | 47.06% | 1,609 | 25.35% | 1,378 | 21.71% | 3,360 | 52.94% | 53.87% | 0.59804 | 0.57861 | +0.01943 | 24 |

**Predictive test**

| Distance per side | Signals | Volatility (pips) | Mean distance (pips) | Touches | Touch rate | Upper first | Upper rate | Lower first | Lower rate | Expiries | Expiry rate | Upper share of touches | Band Brier | MLP Brier | Band minus MLP | Weeks with touches | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| below 19.15 pips | 5,491 | 4.21 | 16.33 | 2,888 | 52.60% | 1,454 | 26.48% | 1,434 | 26.12% | 2,603 | 47.40% | 50.35% | 0.57751 | 0.57485 | +0.00267 | 17 |  |
| 19.15 to below 23.60 pips | 3,876 | 5.47 | 20.75 | 1,893 | 48.84% | 916 | 23.63% | 977 | 25.21% | 1,983 | 51.16% | 48.39% | 0.57420 | 0.58883 | −0.01464 | 13 |  |
| at least 23.60 pips | 1 | nan | 24.41 | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | 1 | 100.00% | nan | 0.05979 | 0.18470 | −0.12491 | 0 | sparse |

In validation the advantage grows with distance and is close to zero in the narrowest third. The predictive test has one signal in the widest third, so its volatility is undefined and the group supports no conclusion there. The kind of signal that supplied most of the validation advantage was almost absent.

The change is not only one of composition. In the middle third the difference itself moved from +0.00280 to −0.01464, while in the narrowest it moved from −0.00023 to +0.00267.

## Where the validation advantage came from

The denominator is always the summed difference over all 18,844 validation signals, +139.27933.

| Group | Signals | Touches | Summed difference | Contribution | All signals | Summed difference, all signals | Share of net difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| widest third | 6,347 | 2,987 | +123.32065 | +0.00654 | 18,844 | +139.27933 | 88.54% |
| February to April 2025 | 4,602 | 2,461 | +109.79665 | +0.00583 | 18,844 | +139.27933 | 78.83% |
| April 2025 | 1,608 | 915 | +84.40771 | +0.00448 | 18,844 | +139.27933 | 60.60% |
| 18, 25, 29 and 30 April 2025 | 288 | 23 | +80.32307 | +0.00426 | 18,844 | +139.27933 | 57.67% |

The groups overlap, so these shares must not be added. The next table shows each intersection.

| Group | Signals | Touches | Summed difference | Contribution | All signals | Summed difference, all signals | Share of net difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| widest third & February to April 2025 | 2,217 | 1,159 | +79.16971 | +0.00420 | 18,844 | +139.27933 | 56.84% |
| widest third & April 2025 | 1,574 | 886 | +78.11624 | +0.00415 | 18,844 | +139.27933 | 56.09% |
| widest third & 18, 25, 29 and 30 April 2025 | 288 | 23 | +80.32307 | +0.00426 | 18,844 | +139.27933 | 57.67% |
| February to April 2025 & April 2025 | 1,608 | 915 | +84.40771 | +0.00448 | 18,844 | +139.27933 | 60.60% |
| February to April 2025 & 18, 25, 29 and 30 April 2025 | 288 | 23 | +80.32307 | +0.00426 | 18,844 | +139.27933 | 57.67% |
| April 2025 & 18, 25, 29 and 30 April 2025 | 288 | 23 | +80.32307 | +0.00426 | 18,844 | +139.27933 | 57.67% |

All 288 signals of the four dates belong to the widest third, to April and to February through April. Those dates alone contributed +0.00426 of April's +0.00448.

### Without April

| Sample | Signals | Main reference Brier | Band Brier | MLP Brier | Band minus MLP |
|---|---:|---:|---:|---:|---:|
| Validation | 18,844 | 0.63775 | 0.58713 | 0.57974 | +0.00739 |
| Validation without April 2025 | 17,236 | 0.63604 | 0.57639 | 0.57320 | +0.00318 |
| Predictive test | 9,368 | 0.63017 | 0.57609 | 0.58059 | −0.00451 |

April is removed from scoring only. The networks are not retrained, so the one used from May to July 2025 had still learned from April. This table therefore does not show how the model would have performed without that month.

### Overlapping windows

**Non-overlapping windows, starting from the first signal**

| Sample | Signals | Main reference Brier | Band Brier | MLP Brier | Band minus MLP |
|---|---:|---:|---:|---:|---:|
| Validation | 1,240 | 0.62752 | 0.54327 | 0.54232 | +0.00095 |
| Validation without April 2025 | 1,134 | 0.62609 | 0.53001 | 0.53573 | −0.00572 |
| Predictive test | 616 | 0.62077 | 0.53548 | 0.54105 | −0.00557 |

**All 17 thinning phases**

| Band minus MLP | Lowest | Highest | Positive phases | Defined phases | Fewest signals | Most signals |
|---|---:|---:|---:|---:|---:|---:|
| Validation | −0.00104 | +0.01575 | 16 | 17 | 1,106 | 1,111 |
| Validation without April 2025 | −0.00596 | +0.01133 | 12 | 17 | 1,011 | 1,017 |
| Predictive test | −0.01169 | +0.00212 | 3 | 17 | 549 | 553 |

The reading depends on which signals are kept. In validation the difference shrinks to +0.00095 with the first rule and is positive in 16 of 17 phases. Without April it is negative with the first rule and positive in 12 phases. On the predictive test it is negative with the first rule and positive in only 3 phases.

The shares are unstable once overlaps are removed:

| Group | Signals | Touches | Summed difference | Contribution | All signals | Summed difference, all signals | Share of net difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| widest third | 417 | 191 | +9.17570 | +0.00740 | 1,240 | +1.17903 | 778.24% |
| February to April 2025 | 303 | 151 | +7.45987 | +0.00602 | 1,240 | +1.17903 | 632.71% |
| April 2025 | 106 | 58 | +7.02237 | +0.00566 | 1,240 | +1.17903 | 595.61% |
| 18, 25, 29 and 30 April 2025 | 18 | 0 | +6.10026 | +0.00492 | 1,240 | +1.17903 | 517.40% |

| Share of net difference | Lowest | Highest | Positive phases | Defined phases | Fewest signals | Most signals |
|---|---:|---:|---:|---:|---:|---:|
| widest third | 0.16% | 766.16% | 17 | 17 | 1,106 | 1,111 |
| February to April 2025 | −647.80% | 596.34% | 14 | 17 | 1,106 | 1,111 |
| April 2025 | −306.14% | 577.47% | 16 | 17 | 1,106 | 1,111 |
| 18, 25, 29 and 30 April 2025 | −379.31% | 595.85% | 16 | 17 | 1,106 | 1,111 |

With non-overlapping windows the net difference is close to zero, so dividing by it produces shares of several hundred percent. In some phases they are negative. The percentages from all signals describe that sample. They are not estimates of a stable quantity.

### Block length

Each cell is a 95% interval for the time-band score minus the MLP score.

| Sample | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---:|---:|---:|
| Validation, all signals | +0.00739 | [−0.00186, 0.01711] | [−0.00333, 0.01915] | [−0.00210, 0.01853] |
| Validation without April 2025, all signals | +0.00318 | [−0.00549, 0.01221] | [−0.00677, 0.01391] | [−0.00519, 0.01255] |
| Predictive test, all signals | −0.00451 | [−0.01693, 0.01175] | [−0.01612, 0.01235] | [−0.01534, 0.01304] |
| Economic dates, all signals | +0.00412 | [−0.00648, 0.01481] | [−0.00679, 0.01475] | [−0.00974, 0.01742] |
| Validation, non-overlapping windows | +0.00095 | [−0.01035, 0.01351] | [−0.01093, 0.01530] | [−0.01061, 0.01543] |
| Validation without April 2025, non-overlapping windows | −0.00572 | [−0.01521, 0.00383] | [−0.01437, 0.00310] | [−0.01402, 0.00281] |
| Predictive test, non-overlapping windows | −0.00557 | [−0.02129, 0.01123] | [−0.02173, 0.01121] | [−0.01560, 0.00231] |

No conclusion for these samples changes with block length, and all intervals include zero.

For the selected groups, the interval concerns the contribution to the validation difference, with the differences outside the group set to zero. This avoids dividing by a resampled total.

| Sample | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---:|---:|---:|
| Widest third | +0.00654 | [0.00003, 0.01400] | [−0.00110, 0.01574] | [−0.00083, 0.01622] |
| February to April 2025 | +0.00583 | [0.00052, 0.01233] | [−0.00060, 0.01422] | [−0.00011, 0.01440] |
| April 2025 | +0.00448 | [0.00052, 0.01012] | [0.00000, 0.01213] | [0.00000, 0.01247] |
| 18, 25, 29 and 30 April 2025 | +0.00426 | [0.00000, 0.01008] | [0.00000, 0.01182] | [0.00000, 0.01197] |

For the widest third, February to April and April, the interval lies above zero with one-week blocks and does not with two-week or four-week blocks. The conclusion depends on block length. For the four dates the lower bound is zero at every length. These groups were chosen because their differences were large, so the intervals are a sensitivity check and not evidence of an effect.

## April 2025

The second half starts on 16 April at 00:00 UTC. The time-band reference does not depend on the seed.

**1 to 15 April: 806 signals, 656 touches, observed touch rate 81.39%**

| Measure | Forecast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---:|---:|---:|---:|---:|
| Predicted touch rate | time bands | 52.09% | 52.09% | 52.09% | 52.09% | 52.09% |
| Predicted touch rate | MLP | 50.01% | 44.33% | 54.38% | 51.61% | 47.86% |
| Predicted touch rate | MLP without distance | 64.31% | 64.00% | 62.16% | 62.54% | 63.54% |
| Brier | time bands | 0.78501 | 0.78501 | 0.78501 | 0.78501 | 0.78501 |
| Brier | MLP | 0.78957 | 0.85462 | 0.74387 | 0.74902 | 0.81051 |
| Brier | MLP without distance | 0.67861 | 0.67898 | 0.68191 | 0.68423 | 0.68482 |

**16 to 30 April: 802 signals, 259 touches, observed touch rate 32.29%**

| Measure | Forecast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---:|---:|---:|---:|---:|
| Predicted touch rate | time bands | 52.15% | 52.15% | 52.15% | 52.15% | 52.15% |
| Predicted touch rate | MLP | 32.78% | 25.97% | 38.59% | 38.39% | 21.51% |
| Predicted touch rate | MLP without distance | 59.78% | 59.57% | 58.23% | 58.91% | 59.51% |
| Brier | time bands | 0.61917 | 0.61917 | 0.61917 | 0.61917 | 0.61917 |
| Brier | MLP | 0.50934 | 0.53797 | 0.51682 | 0.51850 | 0.51876 |
| Brier | MLP without distance | 0.64114 | 0.63949 | 0.62894 | 0.63107 | 0.64205 |

**Whole month: 1,608 signals, 915 touches, observed touch rate 56.90%**

| Measure | Forecast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---:|---:|---:|---:|---:|
| Predicted touch rate | time bands | 52.12% | 52.12% | 52.12% | 52.12% | 52.12% |
| Predicted touch rate | MLP | 41.41% | 35.17% | 46.50% | 45.02% | 34.72% |
| Predicted touch rate | MLP without distance | 62.05% | 61.79% | 60.20% | 60.73% | 61.53% |
| Brier | time bands | 0.70230 | 0.70230 | 0.70230 | 0.70230 | 0.70230 |
| Brier | MLP | 0.64980 | 0.69669 | 0.63063 | 0.63404 | 0.66500 |
| Brier | MLP without distance | 0.65992 | 0.65929 | 0.65549 | 0.65772 | 0.66349 |

- **First half.** Touches were far more frequent than any forecast expected. The network without distance predicted more of them than the other two and scored better than the time bands with every seed. The full MLP scored worse than the time bands with seeds 42, 43 and 46.
- **Second half.** Touches became rare while the barriers were wider on average. The full MLP lowered its predicted touch rate and scored better than the time bands with every seed. The network without distance kept predicting frequent touches and scored worse than the time bands with every seed.

### Reversal by seed

The two columns show the Brier score of the full MLP minus that of the MLP without distance.

| Seed | MLP minus without distance, 1-15 April | 16-30 April | Reversed |
|---|---:|---:|---|
| 42 | +0.11096 | −0.13180 | yes |
| 43 | +0.17565 | −0.10152 | yes |
| 44 | +0.06196 | −0.11212 | yes |
| 45 | +0.06479 | −0.11258 | yes |
| 46 | +0.12569 | −0.12328 | yes |

The order reversed with all five seeds. The version with distance set to zero, reported in [input contributions](input-contributions.md#april-2025), shows the same reversal.

### Reference and networks between the halves

Second half minus first half:

| Seed | Forecast | Band change | Forecast change | Change in band minus forecast |
|---|---|---:|---:|---:|
| 42 | mlp | −0.16584 | −0.28023 | +0.11439 |
| 42 | without distance | −0.16584 | −0.03746 | −0.12837 |
| 43 | mlp | −0.16584 | −0.31665 | +0.15082 |
| 43 | without distance | −0.16584 | −0.03949 | −0.12635 |
| 44 | mlp | −0.16584 | −0.22705 | +0.06121 |
| 44 | without distance | −0.16584 | −0.05297 | −0.11287 |
| 45 | mlp | −0.16584 | −0.23052 | +0.06468 |
| 45 | without distance | −0.16584 | −0.05315 | −0.11268 |
| 46 | mlp | −0.16584 | −0.29174 | +0.12591 |
| 46 | without distance | −0.16584 | −0.04278 | −0.12306 |

The time-band score improved by 0.16584 although its mean predicted touch rate barely moved, from 52.09% to 52.15%. The outcomes changed far more than the forecast did. The full MLP improved by more than the reference with every seed, and the network without distance by less.

### Side called by the MLP

| Called side | Signals | Touches | Upper first | Lower first |
|---|---:|---:|---:|---:|
| upper | 10 | 0 | 0 | 0 |
| lower | 1,598 | 915 | 515 | 400 |
| none | 0 | 0 | 0 | 0 |

The MLP assigned the larger probability to the lower barrier on every April signal that touched a barrier, while 515 of those 915 touched the upper one first. Fewer than half of those calls were right. The table counts sides only. The Brier score also depends on the probabilities given to each side, so how much the direction contributed to the April advantage remains undetermined.

## What the checks establish

Observation 13 noted that `OK` in the reconciliation does not always mean “correct”. It asked for issue `#44` to be closed and for the kinds of `OK` to be told apart. [ADR 0026](../adr/0026-chiusura-della-specifica-madre.md) records `#44` as closed. The stages fall into three levels.

| Level | Stages | What an `OK` shows |
|---|---|---|
| Checks against the specification | S0 to S11, within the limits below. S29. The invariants of the simulations in S31 (ADR 0026, decision 5) | The code reproduces counts, examples or rules that were set outside it |
| Agreement with earlier runs | S12 to S17, S19 to S26, and the counts of recorded cases in S31 | Reproducibility and internal consistency. The expected values came from the code, so an error present in the first run would pass |
| Signal-time replay | S18, S27, S28 and the example in S30 | On the sampled instants, a calculation limited to the history available at the signal gives the same thresholds, probabilities and decision as the full run, apart from one accepted discrepancy in S18. S30 also checks the values that the specification gives for its example |

S32 sits outside the three levels. It summarizes S22 and S26 and adds no independent evidence (ADR 0026, decision 6).

**Limits of S0 to S11.** The [specification](../primo-esperimento.md) gives the counts checked in S1 to S8 and S10. S0 compares the dataset with its own manifest. The two Brier scores in S9 come from issue `#2`, as [ADR 0001](../adr/0001-ricostruzione-segnali-issue-2.md) records, and not from the specification document.

**The original totals.** The MLP's 0.57974 is recorded in S14. The 0.58059 and 0.57609 on the predictive test are recorded in S22. All three belong to the second level. The 0.58713 of the time bands needs three separate statements:

- S11 compares the number of signals with the recorded one, checks the training counts and probabilities of each band, and recomputes the four quarterly Brier scores with a closed formula. The formula is a second calculation on the same counts. It is not a value from the specification.
- S11 prints the total of 0.58713, but its `OK` does not depend on that total.
- This analysis recomputes the total weighted by signals and matches it with [ADR 0002](../adr/0002-indicatori-e-fascia-oraria.md) and the [benchmark comparisons](predictive-comparisons.md#adding-barrier-distance-to-the-references). That is agreement with earlier runs, not a check against the specification.

**Replay results**, as recorded in the decision records. The replay was not run again here.

| Stage | Period | Distinct instants | Admitted in the replay | Admitted in the full run | Discrepancies | Source |
|---|---|---:|---:|---:|---|---|
| S18 | Validation | 57 | 40 | 39 | One, accepted | [ADR 0012](../adr/0012-riproduzione-al-segnale.md) |
| S27 | Predictive test | 22 | 16 | 16 | None | [ADR 0021](../adr/0021-riproduzione-sui-periodi-di-test.md) |
| S28 | Economic dates | 13 | 11 | 11 | None | [ADR 0021](../adr/0021-riproduzione-sui-periodi-di-test.md) |

The accepted discrepancy is the signal of 4 June 2025 at 21:30 UTC. The full run excludes it because of a gap that was not yet visible at the signal. In S27 and S28 the check on gap exclusions is satisfied vacuously: no candidate in either period met its conditions, so only synthetic tests exercise that code.

**What the replay leaves open.**

- It covers a sample chosen by category, such as clock changes and weekly reopenings. It does not cover every signal of April 2025.
- It does not cover the networks without distance or seeds 43 to 46.
- It compares inputs, probabilities and decisions. It does not explain why one forecast scored better than another, so it says nothing about the cause of the gap.

## Open hypotheses

None of these was tested here.

- **A distance that stayed wide.** Distance reflects the preceding four weeks. In the second half of April volatility fell from 11.63 to 8.02 pips, while the mean distance rose from 26.70 to 38.10. Barriers still wide after volatility fell may explain why touches became rare and why the MLP with distance did better there. The figures are compatible with this explanation and do not prove it.
- **Fewer signals of the kind that favored the MLP.** The near absence of the widest third on the predictive test may have contributed to the gap. The change of sign in the middle third shows that it would not be the whole explanation.
- **Selection on validation.** The MLP's parameters were chosen on the same validation signals, while the time bands had none to tune. This may have favored the MLP there. Its size was not measured.

Agreement between two averages does not prove that individual forecasts are calibrated. With seed 42 the full MLP predicted a touch rate of 32.78% in the second half of April against 32.29% observed, but the other four seeds ranged from 21.51% to 38.59%.

## Reconciliation with earlier figures

| Source | Figures | Result |
|---|---|---|
| [ADR 0002](../adr/0002-indicatori-e-fascia-oraria.md) | Time-band score in validation and in its four quarters | Reproduced |
| [Benchmark comparisons](predictive-comparisons.md) | Main reference and time bands in the three periods. Time bands minus MLP on the predictive test and the economic dates, with intervals at three block lengths. Four-hour bands, recombined from the hours | Reproduced |
| [Movement, direction and calibration](movement-direction-calibration.md) | Signals, touches and outcome shares in the four validation quarters and the three periods | Reproduced |
| [Input contributions](input-contributions.md#april-2025) | Both halves of April, five seeds, with and without distance | Reproduced |
| Section 3.4 | Scores by period and quarter, mean distances, thirds, shares, the score without April, touch rates and scores in the halves of April | Reproduced, except for the two rows below |
| Section 3.4 | MLP score from August 2024 through January 2025 | 0.57147, not 0.57146. The earlier value is what the two rounded quarterly scores give when weighted by signals. How it was obtained is not documented |
| Section 3.4 | Volatility, seven values | Not reproduced, see below |
| Section 3.4 | Midpoint change by period | Not measured here, so still unverified |

| Volatility in pips | This page | Section 3.4 before this check |
|---|---:|---:|
| Validation | 6.16 | 5.90 |
| February to April 2025 | 7.42 | 7.31 |
| April 2025 | 10.00 | 9.93 |
| 1 to 15 April 2025 | 11.63 | 11.79 |
| 16 to 30 April 2025 | 8.02 | 7.61 |
| Predictive test | 4.77 | 4.59 |
| Economic dates | 4.60 | 4.51 |

This page uses only the changes known at evaluable signals. The earlier figures have no versioned procedure. They may have used every 15-minute candle, including those without an evaluable signal, but no versioned measurement confirms it. The rule was not adjusted to match them. Both sets rank the periods in the same order. Section 3.4 now shows the values from this page.

Quarters inside the predictive test and the economic dates, single months and single hours have no earlier source at this level of detail. Their signals, touches and contributions add up to the period totals, up to rounding.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `1a6a838f6e3c6e6d10a63a69f3bf982c2cf1e124`, no uncommitted changes |
| Command | `uv run python scripts/performance_gap.py`, 3 to 4 seconds. It writes aggregates to the ignored `artifacts/issue61/results.md` |
| Input archives | `uv run python scripts/build_analysis_archive.py` and `uv run python scripts/build_input_study.py`. Both archives were written at commit `e34944021e771ea53b96e6f296e2659eab40c0fd` and reused, because the script accepts them only while their inputs are unchanged. Exact replication requires lawful access to the EUR/USD data |
| Validation | 18,844 evaluable signals from 1 August 2024 to 31 July 2025 |
| Predictive test | 9,368 evaluable signals from 1 August 2025 to 31 January 2026 |
| Economic dates | 9,250 evaluable signals from 1 February to 28 July 2026 |
| Exclusions | Candidates excluded before forecasting are listed in the [benchmark comparisons](predictive-comparisons.md#how-to-reproduce). This analysis excludes nothing more, except April or overlapping windows where a table says so |
| Forecasts | Time bands, main reference, and the MLP with all inputs and without distance, seeds 42 to 46. No model was trained |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42, resampling without strata. Blocks do not cross the original boundaries |
| Blocks at 1, 2 and 4 weeks | Validation 56, 28 and 16, also without April. Predictive test 27, 14 and 7. Economic dates 26, 13 and 7 |
| Undefined draws | 0 in every comparison |

The script stops without writing if outcomes, signal counts, selected parameters or recorded Brier scores differ from `tests/expected_issue2.json`, or if the seed 42 forecasts differ between the two archives.

## Limitations

- All three periods had already been inspected. Repeating the comparisons with versioned code does not make them confirmatory.
- The months, dates and distance groups were highlighted after seeing the results. There is no correction for multiple comparisons.
- Validation also selected the MLP's parameters, so its scores there may be optimistic. The size of this effect was not measured.
- Forecasts overlap, since each looks four hours ahead every 15 minutes. The number of signals overstates the independent evidence.
- Seven four-week blocks on each test period give rough intervals.
- Five seeds measure the sensitivity to the seed on a single history. The seed sets both the initial weights and the order of the training batches, so the two sources are not separated. The five seeds say nothing about other periods.
- Two years cannot establish a seasonal pattern.
- The data cover one currency pair and one broker feed.

## Acceptance criteria

| Id | Request | Evidence |
|---|---|---|
| 61.1 | Where the advantage changed | [What changed between the periods](#what-changed-between-the-periods), [Differences over time](#differences-over-time) |
| 61.2 | MLP with and without distance, five seeds | [By seed](#by-seed), [April 2025](#april-2025) |
| 61.3 | Replay evidence for observation 13 | [What the checks establish](#what-the-checks-establish) |
| 61.4 | Quarter, month, hour and period, with reconciled totals | [Reconciled totals](#reconciled-totals), [Differences over time](#differences-over-time) |
| 61.5 | Volatility, distance, touches, outcomes and thirds | [Sample profile](#sample-profile), with the note on reference bins in [Definitions](#definitions) |
| 61.6 | Shares, score without April, overlaps and blocks | [Where the validation advantage came from](#where-the-validation-advantage-came-from) |
| 61.7 | Halves of April, reversal, reference against MLP | [April 2025](#april-2025) |
| 61.8 | Three levels of evidence, hypotheses, no causal or seasonal claims | [What the checks establish](#what-the-checks-establish), [Open hypotheses](#open-hypotheses) |
| 61.9 | Plan reviewed first, existing sample, original rules preserved | The plan was reviewed before implementation. The three checks in [How to reproduce](#how-to-reproduce) tie the sample to the recorded one. No protocol module, configuration or reconciliation stage was changed |
| 61.10 | Synthetic tests, versioned analysis, explained discrepancies | `tests/test_performance_gap.py`, `tests/test_performance_gap_sensitivity.py`, `tests/test_performance_gap_tables.py`, `tests/test_performance_gap_script.py`, `tests/test_input_study_checks.py`, `tests/test_score_selection.py`. [How to reproduce](#how-to-reproduce), [Reconciliation with earlier figures](#reconciliation-with-earlier-figures) |
| 61.11 | Aggregate findings in English, private data kept private | This page contains aggregates only |
| 61.12 | Repository closure checks | Pending. The closure check runs after the final review. Its command, the first line of its summary and the result for each criterion will be recorded then |
