# Trade concentration and entry decisions

Results for issue `#63` (RES-05b), 25 December 2026. This page answers observations 4, 5, 7, 8 and 11 of the [December review](../analisi-dati-test-2026-12-11.md) and checks the related figures in [section 5 of the research plan](research-plan.md#5-economic-robustness). It continues the [economic robustness report](economic-robustness.md), which covers the two pass criteria, the best trades and the effect of volume.

- **Logistic regression almost stopped trading because its forecasts changed.** It fell from 854 entries in validation to six. The shorter period alone would leave about 419. On average, forecasts account for most of the rest. The effect of barrier distance is close to zero on average only because it has opposite signs in different quarters.
- **The MLP result is one hour against all the others.** Shorts entered between 16:00 and 17:00 UTC earned 265.39 pips at one lot. Longs in the other hours lost 252.68. In validation the same 16:00 shorts lost 155.36 pips.
- **Gradient boosting earned its total in two months.** Without March and April 2026, 100 trades remain and they lose 21.45 pips.
- **The unit can change the sign.** The MLP account lost 0.1770 pips per trade on average, but gained 0.0086 when each trade is divided by its own barrier distance.
- **A better Brier score did not mean better trades.** In validation the MLP had the best score and the worst return per trade.

This analysis is retrospective and exploratory. The period had already been inspected, the hours and months below were chosen after seeing their results, and there is no correction for multiple comparisons. No model was trained and no new strategy was simulated. The script rebuilds the original simulations and checks them against the recorded results. The original decision does not change: the MLP at one lot satisfies neither economic criterion.

## From signals to trades

A signal becomes a trade only if no position is open and one direction has a positive expected net value. The account must also find a volume whose estimated loss falls between 9 and 11 EUR and whose margin the balance covers ([ADR 0007](../adr/0007-vita-di-un-trade-a-un-lotto.md), [ADR 0008](../adr/0008-conto-da-1000-euro-e-confronto.md)).

| Period | Series | Admitted | Position open | Flat | Positive value | Risk | Margin | Entered | Per 1,000 | Per week |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression, one lot | 18,844 | 6,573 | 12,271 | 854 | 0 | 0 | 854 | 45.32 | 16.38 |
| Validation | Logistic regression, account | 18,844 | 5,989 | 12,855 | 1,095 | 319 | 0 | 776 | 41.18 | 14.88 |
| Validation | Gradient boosting, one lot | 18,844 | 10,416 | 8,428 | 1,267 | 0 | 0 | 1,267 | 67.24 | 24.30 |
| Validation | Gradient boosting, account | 18,844 | 9,645 | 9,199 | 1,817 | 641 | 0 | 1,176 | 62.41 | 22.55 |
| Validation | MLP, one lot | 18,844 | 11,949 | 6,895 | 1,404 | 0 | 0 | 1,404 | 74.51 | 26.93 |
| Validation | MLP, account | 18,844 | 8,817 | 10,027 | 3,123 | 675 | 1,435 | 1,013 | 53.76 | 19.43 |
| Economic | Logistic regression, one lot | 9,250 | 38 | 9,212 | 6 | 0 | 0 | 6 | 0.65 | 0.24 |
| Economic | Logistic regression, account | 9,250 | 35 | 9,215 | 6 | 1 | 0 | 5 | 0.54 | 0.20 |
| Economic | Gradient boosting, one lot | 9,250 | 2,504 | 6,746 | 271 | 0 | 0 | 271 | 29.30 | 10.66 |
| Economic | Gradient boosting, account | 9,250 | 2,475 | 6,775 | 287 | 21 | 0 | 266 | 28.76 | 10.47 |
| Economic | MLP, one lot | 9,250 | 1,095 | 8,155 | 212 | 0 | 0 | 212 | 22.92 | 8.34 |
| Economic | MLP, account | 9,250 | 1,068 | 8,182 | 218 | 12 | 0 | 206 | 22.27 | 8.11 |

"Flat" counts the signals that arrive with no open position. "Per 1,000" is entries per 1,000 admitted signals. No simulation had an expired entry, an entry skipped for its ticks, a missing quote, a tie between long and short, or a signal that could not be evaluated. Every one-lot opportunity therefore became a trade.

A flat count depends on earlier entries. A model that trades less holds fewer positions and stays flat more often, so a higher flat share in the economic test is a consequence of fewer entries, not a separate cause.

### Why entries fell

Entries equal admitted signals × flat share × positive share of flat signals × executed share. Each column below is the economic value divided by the validation value, and the first four columns multiply to the last.

| Series | Admitted | Flat share | Positive share | Executed share | Entries |
|---|---:|---:|---:|---:|---:|
| Logistic regression, one lot | 0.4909 | 1.5293 | 0.0094 | 1.0000 | 0.0070 |
| Logistic regression, account | 0.4909 | 1.4603 | 0.0076 | 1.1759 | 0.0064 |
| Gradient boosting, one lot | 0.4909 | 1.6306 | 0.2672 | 1.0000 | 0.2139 |
| Gradient boosting, account | 0.4909 | 1.5004 | 0.2145 | 1.4320 | 0.2262 |
| MLP, one lot | 0.4909 | 2.4095 | 0.1277 | 1.0000 | 0.1510 |
| MLP, account | 0.4909 | 1.6623 | 0.0855 | 2.9132 | 0.2034 |

The economic test has about half the signals of validation, which alone would halve the entries. The larger change is the positive share: far fewer flat signals had an expected value above zero. For the account, the executed share rises because volume and margin blocked fewer entries.

### Costs, risk range and margin

The decision uses the spread at the signal plus the commissions of one lot, in both simulations. The table counts the opportunities that the same flat signals would have offered without one part of the cost. It does not simulate the positions again.

| Period | Series | Flat | Positive | Without spread | Without commission | Mean spread | Mean commission |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression, one lot | 12,271 | 854 | 997 | 10,724 | 0.1661 | 0.5716 |
| Validation | Logistic regression, account | 12,855 | 1,095 | 1,258 | 11,292 | 0.1607 | 0.5715 |
| Validation | Gradient boosting, one lot | 8,428 | 1,267 | 1,490 | 7,341 | 0.2203 | 0.5683 |
| Validation | Gradient boosting, account | 9,199 | 1,817 | 2,052 | 8,094 | 0.2050 | 0.5688 |
| Validation | MLP, one lot | 6,895 | 1,404 | 1,577 | 5,823 | 0.2641 | 0.5721 |
| Validation | MLP, account | 10,027 | 3,123 | 3,362 | 8,894 | 0.1953 | 0.5776 |
| Economic | Logistic regression, one lot | 9,212 | 6 | 12 | 7,668 | 0.1725 | 0.6040 |
| Economic | Logistic regression, account | 9,215 | 6 | 12 | 7,671 | 0.1725 | 0.6040 |
| Economic | Gradient boosting, one lot | 6,746 | 271 | 334 | 5,692 | 0.2196 | 0.6034 |
| Economic | Gradient boosting, account | 6,775 | 287 | 353 | 5,720 | 0.2189 | 0.6033 |
| Economic | MLP, one lot | 8,155 | 212 | 259 | 6,889 | 0.1882 | 0.6039 |
| Economic | MLP, account | 8,182 | 218 | 267 | 6,912 | 0.1879 | 0.6039 |

Commissions weigh more than the spread in the decision. For logistic regression, removing the spread would have raised its economic opportunities from six to 12.

| Period | Account | Risk skips | Smallest volume too large | Largest volume too small | Range between two steps | Margin skips |
|---|---|---:|---:|---:|---:|---:|
| Validation | Logistic regression | 319 | 0 | 0 | 319 | 0 |
| Validation | Gradient boosting | 641 | 0 | 0 | 641 | 0 |
| Validation | MLP | 675 | 0 | 0 | 675 | 1,435 |
| Economic | Logistic regression | 1 | 0 | 0 | 1 | 0 |
| Economic | Gradient boosting | 21 | 0 | 0 | 21 | 0 |
| Economic | MLP | 12 | 0 | 0 | 12 | 0 |

Every risk skip had the same reason: one volume step gave an estimated loss below 9 EUR and the next one gave a loss above 11 EUR. No skip came from the minimum or the maximum volume. Margin blocked only the MLP account in validation, where the balance had fallen. The 1,435 skips count every flat signal of the account with a positive value, so one missed opportunity can be counted at many consecutive signals. Of these, 1,166 fall in the last quarter. The December review counted 203: the skips of that quarter on signals that became trades at one lot (table "Margin skips by validation quarter" of the [script output](#how-to-reproduce)). The effect of volume on the euro results is measured in the [economic robustness report](economic-robustness.md#volume).

### Expected net values

These are the better of the long and short expected net values, in pips. "All admitted" recomputes the rule on every admitted signal, whether or not a position was open.

| Period | Signals | Count | Mean | Min | P1 | P25 | Median | P75 | P99 | Max | Positive |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression, all admitted | 18,844 | −0.3235 | −14.1250 | −3.0470 | −0.4745 | −0.2938 | −0.0955 | 0.9371 | 7.3270 | 2,750 |
| Validation | Logistic regression, one lot | 12,271 | −0.4426 | −14.1250 | −3.6209 | −0.5146 | −0.3902 | −0.1856 | 0.8166 | 7.3270 | 854 |
| Validation | Logistic regression, account | 12,855 | −0.4242 | −14.1250 | −3.5458 | −0.5110 | −0.3807 | −0.1714 | 0.8604 | 7.3270 | 1,095 |
| Validation | Gradient boosting, all admitted | 18,844 | 0.2731 | −13.8412 | −3.0544 | −0.3473 | −0.1024 | 0.4322 | 4.4034 | 6.5399 | 7,659 |
| Validation | Gradient boosting, one lot | 8,428 | −0.2964 | −13.8412 | −4.1621 | −0.4695 | −0.2461 | −0.0762 | 3.8081 | 6.1151 | 1,267 |
| Validation | Gradient boosting, account | 9,199 | −0.1752 | −13.8412 | −4.1123 | −0.4591 | −0.2283 | −0.0565 | 4.1874 | 6.1151 | 1,817 |
| Validation | MLP, all admitted | 18,844 | −0.0830 | −14.2870 | −3.1657 | −0.3984 | −0.0982 | 0.2049 | 1.9304 | 6.5337 | 7,954 |
| Validation | MLP, one lot | 6,895 | −0.4212 | −14.2870 | −4.6036 | −0.5235 | −0.3572 | −0.0802 | 1.7211 | 6.5337 | 1,404 |
| Validation | MLP, account | 10,027 | −0.2408 | −14.2870 | −3.9837 | −0.4805 | −0.2486 | 0.1044 | 1.8459 | 6.5337 | 3,123 |
| Economic | Logistic regression, all admitted | 9,250 | −0.6109 | −13.2088 | −4.7556 | −0.5779 | −0.5199 | −0.4196 | −0.1283 | 0.1143 | 6 |
| Economic | Logistic regression, one lot | 9,212 | −0.6125 | −13.2088 | −4.7581 | −0.5781 | −0.5203 | −0.4208 | −0.1330 | 0.1143 | 6 |
| Economic | Logistic regression, account | 9,215 | −0.6123 | −13.2088 | −4.7579 | −0.5781 | −0.5203 | −0.4207 | −0.1330 | 0.1143 | 6 |
| Economic | Gradient boosting, all admitted | 9,250 | −0.4358 | −13.1613 | −4.8496 | −0.5403 | −0.3861 | −0.1781 | 0.7140 | 2.7197 | 1,172 |
| Economic | Gradient boosting, one lot | 6,746 | −0.5649 | −13.1613 | −5.3479 | −0.5602 | −0.4446 | −0.2719 | 0.3865 | 2.4859 | 271 |
| Economic | Gradient boosting, account | 6,775 | −0.5624 | −13.1613 | −5.3478 | −0.5601 | −0.4442 | −0.2706 | 0.3999 | 2.4859 | 287 |
| Economic | MLP, all admitted | 9,250 | −0.5486 | −13.1999 | −4.7243 | −0.5696 | −0.4682 | −0.3557 | 0.2930 | 9.6719 | 515 |
| Economic | MLP, one lot | 8,155 | −0.5905 | −13.1999 | −4.9904 | −0.5749 | −0.4799 | −0.3763 | 0.1391 | 9.6719 | 212 |
| Economic | MLP, account | 8,182 | −0.5896 | −13.1999 | −4.9818 | −0.5749 | −0.4797 | −0.3758 | 0.1509 | 9.6719 | 218 |

In the economic test the 99th percentile for logistic regression is below zero, and its maximum is 0.1143 pips.

## The logistic drop from 854 entries to six

The December count is confirmed: 9,212 signals arrived with no open position, and six had a positive expected net value. In validation there were 854 out of 12,271.

- **Length of the period.** At the validation rate of 45.32 entries per 1,000 signals, 9,250 signals would give about 419 entries. The shorter period explains the step from 854 to 419, not the step from 419 to six.
- **The rule's inputs.** Among all admitted signals, the share with a positive value fell from 14.594% to 0.065%. This share does not depend on open positions, so it can be split by input.

To split it, each input in turn takes the distribution it had in the other period, matched by rank: a signal in the middle of its own period receives the middle value of the other period, and so on. The order of the swaps matters, so the effect is the mean over all 24 orders. Ranges below are the lowest and highest effect of any single order. Each validation quarter has its own model and is compared with the economic test. The quarters are then averaged by their number of signals.

| Family | Direction | Start | Forecast | Distance | Cost | Mean at expiry | Residual | End |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | Validation to economic | 14.594 | −13.619 | +0.108 | −1.952 | +1.082 | −0.147 | 0.065 |
| Logistic regression | Economic to validation | 0.065 | +12.975 | +0.835 | +1.732 | −0.890 | −0.123 | 14.594 |
| Gradient boosting | Validation to economic | 40.644 | −23.784 | −2.341 | −2.875 | +0.535 | +0.491 | 12.670 |
| Gradient boosting | Economic to validation | 12.670 | +23.045 | +3.734 | +2.896 | −0.542 | −1.160 | 40.644 |
| MLP | Validation to economic | 42.210 | −33.132 | −3.043 | −2.417 | +0.797 | +1.152 | 5.568 |
| MLP | Economic to validation | 5.568 | +30.104 | +3.331 | +3.025 | −1.094 | +1.277 | 42.210 |

Values are percentage points of admitted signals. "Forecast" covers the difference between the upper and lower probabilities together with the expiry probability. "Residual" is what the four swaps leave unexplained. Two things contribute. Swapping separate distributions does not reproduce how the inputs occur together, and interpolating between ranks adds a small error: swapping a period with itself, which should change nothing, moves the share by at most 0.065 points.

The averages hide differences between quarters. This table shows the change from each validation quarter to the economic test, where the mean distance is 18.49 pips.

| Family | Validation quarter | Mean distance | Start | Forecast | Distance | Cost | Mean at expiry | Residual | End |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | Aug to Oct 2024 | 14.12 | 8.420 | −19.007 | +11.703 | −2.458 | +1.675 | −0.268 | 0.065 |
| Logistic regression | Nov 2024 to Jan 2025 | 20.32 | 22.196 | −17.718 | −2.393 | −4.086 | +2.367 | −0.302 | 0.065 |
| Logistic regression | Feb to Apr 2025 | 25.75 | 10.039 | −4.743 | −4.456 | −1.045 | +0.292 | −0.022 | 0.065 |
| Logistic regression | May to Jul 2025 | 26.02 | 17.807 | −12.771 | −4.723 | −0.254 | +0.003 | +0.002 | 0.065 |
| Gradient boosting | Aug to Oct 2024 | 14.12 | 13.098 | −19.200 | +17.294 | −3.340 | +0.714 | +4.105 | 12.670 |
| Gradient boosting | Nov 2024 to Jan 2025 | 20.32 | 58.067 | −39.258 | −2.750 | −4.073 | +0.892 | −0.207 | 12.670 |
| Gradient boosting | Feb to Apr 2025 | 25.75 | 37.679 | −10.677 | −14.827 | −3.314 | +0.460 | +3.348 | 12.670 |
| Gradient boosting | May to Jul 2025 | 26.02 | 54.274 | −26.001 | −9.657 | −0.831 | +0.083 | −5.199 | 12.670 |
| MLP | Aug to Oct 2024 | 14.12 | 36.965 | −40.769 | +8.801 | −3.482 | +0.939 | +3.114 | 5.568 |
| MLP | Nov 2024 to Jan 2025 | 20.32 | 39.754 | −28.715 | −4.086 | −3.708 | +1.393 | +0.930 | 5.568 |
| MLP | Feb to Apr 2025 | 25.75 | 50.761 | −35.914 | −8.469 | −1.834 | +0.802 | +0.222 | 5.568 |
| MLP | May to Jul 2025 | 26.02 | 41.639 | −27.073 | −8.707 | −0.659 | +0.075 | +0.292 | 5.568 |

- **On average, the forecast is the largest term for every family, in both directions.** For logistic regression it ranges from −17.735 to −10.311 points, depending on the order. It is also the largest term in each quarter for logistic regression and the MLP. For logistic regression the margin is small from February to April 2025: −4.743 against −4.456 for distance. For gradient boosting, distance outweighs the forecast in that quarter, −14.827 against −10.677.
- **Higher costs come second for logistic regression on average.** The mean commission rose from 0.5716 to 0.6040 pips on flat signals, because it is fixed in euros and depends on the EUR/USD price.
- **Barrier distance has opposite effects that cancel out.** Observation 7 suspected narrower barriers. The mean distance fell from 21.52 to 18.49 pips ([validation and test comparison](validation-test-gap.md)), but the economic barriers are wider than those of the first validation quarter and narrower than those of the other three. For logistic regression the effect is +11.703 points against the first quarter and between −4.723 and −2.393 against the others. The average of +0.108 is therefore not evidence that distance did not matter: narrower barriers did reduce the positive share relative to three quarters out of four.
- **The mean move at expiry worked the other way on average.** Observation 7 also suspected this input. On its own, its change slightly raised the share of positive values.

**The split describes arithmetic, not a cause.** It shows that the forecasts no longer left enough expected value to cover the cost. It does not show why. More training data, strong regularization or a different market could each produce less one-sided forecasts, and separating them would need further training.

## When the results were earned

Groups use the UTC entry time of executed trades. Weeks start on Sunday at 00:00 UTC. Every split adds up to the entries, known outcomes, pips and euros of its series, or the script stops. All outcomes are known.

### Months

| Month | Boosting, one lot | Pips | Boosting, account | EUR | MLP, one lot | Pips | MLP, account | EUR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-02 | 52 | −18.7862 | 52 | −7.69 | 25 | +33.9195 | 25 | +15.43 |
| 2026-03 | 104 | +128.2281 | 101 | +60.99 | 69 | −305.6077 | 64 | −152.86 |
| 2026-04 | 67 | +179.1013 | 65 | +61.43 | 41 | +92.3052 | 40 | +35.31 |
| 2026-05 | 22 | −4.7772 | 22 | −1.33 | 31 | +95.9666 | 31 | +58.77 |
| 2026-06 | 13 | +25.7450 | 13 | +16.18 | 21 | +87.6556 | 21 | +58.19 |
| 2026-07 | 13 | −23.6268 | 13 | −16.19 | 25 | +4.6576 | 25 | +6.27 |

March contributed −305.61 pips to the MLP at one lot. March and April contributed +307.33 to gradient boosting, more than its whole total. The slowdown of gradient boosting from May is visible in the table, but its cause was not measured. Logistic regression entered three trades in March, two in April and one in May, too few to split further.

For comparison, these are the validation months at one lot.

| Month | Logistic regression | Pips | Gradient boosting | Pips | MLP | Pips |
|---|---:|---:|---:|---:|---:|---:|
| 2024-08 | 66 | −53.8718 | 82 | −198.8365 | 117 | −226.1811 |
| 2024-09 | 69 | −114.6640 | 78 | +67.3436 | 108 | −263.5013 |
| 2024-10 | 59 | −40.5991 | 76 | −253.8942 | 106 | −300.5239 |
| 2024-11 | 113 | −18.0122 | 99 | +6.0591 | 124 | +143.7721 |
| 2024-12 | 92 | −57.4397 | 124 | −66.2486 | 101 | −37.6517 |
| 2025-01 | 115 | −154.8846 | 98 | +22.9890 | 140 | −84.9383 |
| 2025-02 | 39 | +165.4404 | 95 | −119.2451 | 111 | −135.7386 |
| 2025-03 | 41 | −150.7266 | 110 | −488.4243 | 130 | −508.3712 |
| 2025-04 | 121 | −256.8504 | 155 | +348.6802 | 183 | −258.4935 |
| 2025-05 | 72 | −128.9046 | 125 | +396.2013 | 123 | −80.1293 |
| 2025-06 | 40 | +58.7492 | 128 | +206.1291 | 92 | +0.8899 |
| 2025-07 | 27 | −107.6045 | 97 | −223.2367 | 69 | −307.5133 |

The same calendar month can have opposite results. March was the worst validation month for gradient boosting, with −488.42 pips in 2025, and its second best in the economic test.

### Weeks

| Week from | Boosting, one lot | Pips | Boosting, account | EUR | MLP, one lot | Pips | MLP, account | EUR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-02-01 | 14 | −26.1991 | 14 | −13.36 | 6 | +9.9161 | 6 | +5.03 |
| 2026-02-08 | 14 | −56.9546 | 14 | −27.78 | 9 | +0.4373 | 9 | −2.04 |
| 2026-02-15 | 11 | +4.4421 | 11 | +3.07 | 5 | −22.7666 | 5 | −11.58 |
| 2026-02-22 | 13 | +59.9254 | 13 | +30.39 | 5 | +46.3328 | 5 | +24.02 |
| 2026-03-01 | 13 | −81.3551 | 13 | −40.76 | 21 | −188.2866 | 21 | −100.34 |
| 2026-03-08 | 22 | +136.6731 | 22 | +67.56 | 11 | −20.8247 | 11 | −12.58 |
| 2026-03-15 | 28 | +137.0339 | 27 | +57.79 | 13 | +3.0163 | 11 | +2.01 |
| 2026-03-22 | 30 | −87.3505 | 28 | −31.65 | 17 | −122.4300 | 14 | −49.88 |
| 2026-03-29 | 22 | −33.4835 | 22 | −11.56 | 15 | +10.4078 | 14 | −4.92 |
| 2026-04-05 | 24 | +168.9721 | 22 | +58.59 | 14 | +88.7200 | 14 | +38.03 |
| 2026-04-12 | 17 | +124.0885 | 17 | +54.88 | 7 | −9.2911 | 7 | −2.32 |
| 2026-04-19 | 10 | −5.4063 | 10 | −2.74 | 7 | +19.7304 | 7 | +10.07 |
| 2026-04-26 | 6 | −69.4526 | 6 | −40.19 | 6 | +22.4447 | 6 | +12.41 |
| 2026-05-03 | 12 | +60.1906 | 12 | +37.60 | 10 | +63.2963 | 10 | +37.88 |
| 2026-05-10 | 3 | −23.1324 | 3 | −13.75 | 5 | +4.2568 | 5 | +2.60 |
| 2026-05-17 | 4 | −23.0183 | 4 | −13.85 | 7 | +12.9700 | 7 | +7.83 |
| 2026-05-24 | 2 | −1.2072 | 2 | −0.84 | 8 | −1.3457 | 8 | +0.43 |
| 2026-05-31 | 1 | N/S | 1 | N/S | 3 | +22.8931 | 3 | +15.78 |
| 2026-06-07 | 4 | +18.9974 | 4 | +11.53 | 4 | +45.0974 | 4 | +29.77 |
| 2026-06-14 | 1 | N/S | 1 | N/S | 5 | +35.5985 | 5 | +22.36 |
| 2026-06-21 | 4 | +18.0344 | 4 | +11.15 | 7 | −3.4454 | 7 | −2.07 |
| 2026-06-28 | 6 | +23.3393 | 6 | +12.48 | 6 | −7.5655 | 6 | −3.43 |
| 2026-07-05 | 4 | −12.6783 | 4 | −7.72 | 6 | −19.0641 | 6 | −11.65 |
| 2026-07-12 | 4 | −38.9796 | 4 | −23.84 | 8 | −10.0539 | 8 | −6.02 |
| 2026-07-19 | 2 | +6.0123 | 2 | +3.70 | 5 | +10.8369 | 5 | +7.45 |
| 2026-07-26 | 0 | 0.0000 | 0 | 0.00 | 2 | +18.0162 | 2 | +12.28 |

"N/S" marks a group of one trade, whose result is not shown in the week and hour tables. The last week is partial, because the test ends on Tuesday 28 July. Gradient boosting had 12 positive and 13 negative weeks at one lot, and one without entries. The MLP had 16 positive and 10 negative weeks.

### Long and short

| Period | Series | Long | Pips | EUR | Short | Pips | EUR |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression, one lot | 156 | −165.4037 | N/A | 698 | −693.9645 | N/A |
| Validation | Logistic regression, account | 130 | +5.5064 | −18.22 | 646 | −888.9166 | −415.34 |
| Validation | Gradient boosting, one lot | 523 | +391.6936 | N/A | 744 | −694.1767 | N/A |
| Validation | Gradient boosting, account | 486 | +315.6874 | +100.66 | 690 | −880.2635 | −492.74 |
| Validation | MLP, one lot | 383 | −802.3994 | N/A | 1,021 | −1,255.9809 | N/A |
| Validation | MLP, account | 153 | −554.9936 | −323.45 | 860 | −1,032.7396 | −551.07 |
| Economic | Logistic regression, one lot | 4 | −7.2046 | N/A | 2 | −37.0116 | N/A |
| Economic | Logistic regression, account | 3 | +18.7639 | +6.44 | 2 | −37.0204 | −20.63 |
| Economic | Gradient boosting, one lot | 167 | +165.6149 | N/A | 104 | +120.2694 | N/A |
| Economic | Gradient boosting, account | 162 | +132.5595 | +57.88 | 104 | +119.4447 | +55.51 |
| Economic | MLP, one lot | 105 | −263.5995 | N/A | 107 | +272.4963 | N/A |
| Economic | MLP, account | 100 | −284.1659 | −129.58 | 106 | +247.7100 | +150.69 |

The longs of the MLP lost in both periods. Its shorts lost in validation and gained in the economic test. Lower outcomes were more common than upper ones among the economic signals, 25.91% against 22.95% ([validation and test comparison](validation-test-gap.md)). This page does not measure how much of the short result comes from that.

### Hours

| Hour | Boosting, one lot | Pips | Boosting, account | EUR | MLP, one lot | Pips | MLP, account | EUR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 15 | +21.4976 | 15 | +13.06 | 8 | −64.2303 | 8 | −26.12 |
| 01 | 22 | −42.0101 | 22 | −16.82 | 6 | −36.2377 | 6 | −11.51 |
| 02 | 6 | −55.1129 | 6 | −28.40 | 1 | N/S | 1 | N/S |
| 03 | 5 | +23.8723 | 5 | +16.07 | 1 | N/S | 1 | N/S |
| 04 | 4 | −10.1362 | 4 | −4.20 | 0 | 0.0000 | 0 | 0.00 |
| 05 | 31 | +64.4326 | 30 | +37.27 | 3 | −29.5192 | 3 | −14.91 |
| 06 | 28 | −38.5303 | 28 | −23.30 | 2 | +28.0810 | 2 | +12.71 |
| 07 | 11 | +41.2495 | 11 | +3.98 | 9 | −154.4271 | 9 | −72.44 |
| 08 | 8 | −119.2371 | 8 | −50.31 | 0 | 0.0000 | 0 | 0.00 |
| 09 | 7 | +19.4975 | 6 | +0.30 | 10 | +89.8567 | 10 | +42.64 |
| 10 | 7 | +144.4626 | 7 | +63.12 | 7 | +11.0780 | 6 | +13.79 |
| 11 | 10 | −37.3225 | 8 | −15.12 | 14 | −130.4270 | 12 | −43.89 |
| 12 | 16 | −7.3649 | 16 | −6.18 | 8 | +29.8970 | 5 | −27.66 |
| 13 | 15 | +100.2206 | 14 | +32.08 | 7 | −36.6645 | 8 | −30.74 |
| 14 | 17 | +95.5291 | 17 | +50.43 | 10 | −46.4327 | 10 | −16.58 |
| 15 | 9 | +45.0547 | 9 | +27.11 | 12 | +26.5524 | 11 | +10.57 |
| 16 | 27 | +65.7951 | 27 | +34.06 | 83 | +254.4632 | 83 | +158.14 |
| 17 | 11 | −23.3262 | 11 | −11.06 | 20 | +3.5462 | 20 | −0.89 |
| 22 | 13 | −12.4383 | 13 | −4.83 | 7 | +33.5831 | 7 | +14.50 |
| 23 | 9 | +9.7512 | 9 | −3.89 | 4 | +62.9777 | 4 | +27.20 |

Hours not listed had no entries in either family. With 18 to 20 active hours and few trades in most of them, some large totals are expected by chance.

### Drawdown coverage

A drawdown is uncovered where the path of an open position cannot be reconstructed. The script counts these stretches for every month, week, hour and side of the economic test. There are none in any group of the six series, so the drawdowns below are fully covered.

| Series | Maximum drawdown | Peak (UTC) | Trough (UTC) | Uncovered stretches |
|---|---:|---:|---:|---:|
| Logistic regression, one lot | 74.7030 pips | 2026-03-05 | 2026-03-25 | 0 |
| Logistic regression, account | 22.53 EUR | 2026-03-05 | 2026-03-25 | 0 |
| Logistic regression, account | 2.2364% | 2026-03-05 | 2026-03-25 | 0 |
| Gradient boosting, one lot | 202.8355 pips | 2026-03-23 | 2026-03-30 | 0 |
| Gradient boosting, account | 76.98 EUR | 2026-03-23 | 2026-03-30 | 0 |
| Gradient boosting, account | 7.1931% | 2026-03-03 | 2026-03-10 | 0 |
| MLP, one lot | 376.9084 pips | 2026-03-02 | 2026-03-30 | 0 |
| MLP, account | 180.50 EUR | 2026-03-02 | 2026-04-07 | 0 |
| MLP, account | 17.6972% | 2026-03-02 | 2026-04-07 | 0 |

Depth is reported only for a whole series. The trades of one hour or one side do not form a continuous balance. Validation drawdowns are not part of the original experiment and were not added.

## The MLP between 16:00 and 17:00 UTC

| Period | Simulation | Entries at | Trades | Net pips | Mean net pips | EUR |
|---|---|---|---:|---:|---:|---:|
| Validation | One lot | 16:00 to 17:00, long | 11 | +12.3387 | +1.1217 | N/A |
| Validation | One lot | 16:00 to 17:00, short | 82 | −155.3642 | −1.8947 | N/A |
| Validation | One lot | Other hours, long | 372 | −814.7380 | −2.1902 | N/A |
| Validation | One lot | Other hours, short | 939 | −1,100.6166 | −1.1721 | N/A |
| Validation | Account | 16:00 to 17:00, long | 2 | −38.7626 | −19.3813 | −11.51 |
| Validation | Account | 16:00 to 17:00, short | 62 | −220.9636 | −3.5639 | −113.44 |
| Validation | Account | Other hours, long | 151 | −516.2310 | −3.4187 | −311.93 |
| Validation | Account | Other hours, short | 798 | −811.7760 | −1.0173 | −437.63 |
| Economic | One lot | 16:00 to 17:00, long | 4 | −10.9242 | −2.7310 | N/A |
| Economic | One lot | 16:00 to 17:00, short | 79 | +265.3874 | +3.3593 | N/A |
| Economic | One lot | Other hours, long | 101 | −252.6754 | −2.5017 | N/A |
| Economic | One lot | Other hours, short | 28 | +7.1089 | +0.2539 | N/A |
| Economic | Account | 16:00 to 17:00, long | 4 | −10.9093 | −2.7273 | −4.07 |
| Economic | Account | 16:00 to 17:00, short | 79 | +265.5275 | +3.3611 | +162.21 |
| Economic | Account | Other hours, long | 96 | −273.2567 | −2.8464 | −125.51 |
| Economic | Account | Other hours, short | 27 | −17.8175 | −0.6599 | −11.51 |

The December figures are confirmed. The MLP entered 83 of its 212 one-lot trades in this hour, and 79 of them were shorts. They earned 254.46 pips together, while the other 129 trades lost 245.57.

The hour does not carry over from one period to the other. In validation the MLP entered 93 trades in it, including 82 shorts, and lost 143.03 pips. The hour was singled out because of its economic result, so that result cannot also serve as evidence for it. A fixed rule that sells at 16:00 belongs to issue `#65`.

## Results without influential periods

The same eight exclusions apply to every series, so none was chosen for one model. The best and worst weeks and months are those of each series. For logistic regression the exclusions leave between zero and six trades and are not shown.

| Series | Trades kept | Removed | Remaining | Net pips | Mean net pips | EUR |
|---|---|---:|---:|---:|---:|---:|
| Gradient boosting, one lot | Without 16:00 entries | 27 | 244 | +220.0892 | +0.9020 | N/A |
| Gradient boosting, one lot | Only 16:00 entries | 244 | 27 | +65.7951 | +2.4369 | N/A |
| Gradient boosting, one lot | Without March | 104 | 167 | +157.6561 | +0.9440 | N/A |
| Gradient boosting, one lot | Without March and April | 171 | 100 | −21.4452 | −0.2145 | N/A |
| Gradient boosting, one lot | Without best week (2026-04-05) | 24 | 247 | +116.9122 | +0.4733 | N/A |
| Gradient boosting, one lot | Without worst week (2026-03-22) | 30 | 241 | +373.2348 | +1.5487 | N/A |
| Gradient boosting, one lot | Without best month (2026-04) | 67 | 204 | +106.7829 | +0.5234 | N/A |
| Gradient boosting, one lot | Without worst month (2026-07) | 13 | 258 | +309.5111 | +1.1997 | N/A |
| Gradient boosting, account | Without 16:00 entries | 27 | 239 | +166.6499 | +0.6973 | +79.33 |
| Gradient boosting, account | Only 16:00 entries | 239 | 27 | +85.3543 | +3.1613 | +34.06 |
| Gradient boosting, account | Without March | 101 | 165 | +125.4476 | +0.7603 | +52.41 |
| Gradient boosting, account | Without March and April | 166 | 100 | −21.9406 | −0.2194 | −9.03 |
| Gradient boosting, account | Without best week (2026-04-05) | 22 | 244 | +114.7306 | +0.4702 | +54.80 |
| Gradient boosting, account | Without worst week (2026-03-22) | 28 | 238 | +336.8244 | +1.4152 | +145.04 |
| Gradient boosting, account | Without best month (2026-04) | 65 | 201 | +104.6159 | +0.5205 | +51.96 |
| Gradient boosting, account | Without worst month (2026-07) | 13 | 253 | +275.5895 | +1.0893 | +129.58 |
| MLP, one lot | Without 16:00 entries | 83 | 129 | −245.5665 | −1.9036 | N/A |
| MLP, one lot | Only 16:00 entries | 129 | 83 | +254.4632 | +3.0658 | N/A |
| MLP, one lot | Without March | 69 | 143 | +314.5045 | +2.1993 | N/A |
| MLP, one lot | Without March and April | 110 | 102 | +222.1993 | +2.1784 | N/A |
| MLP, one lot | Without best week (2026-04-05) | 14 | 198 | −79.8232 | −0.4031 | N/A |
| MLP, one lot | Without worst week (2026-03-01) | 21 | 191 | +197.1833 | +1.0324 | N/A |
| MLP, one lot | Without best month (2026-05) | 31 | 181 | −87.0699 | −0.4810 | N/A |
| MLP, one lot | Without worst month (2026-03) | 69 | 143 | +314.5045 | +2.1993 | N/A |
| MLP, account | Without 16:00 entries | 83 | 123 | −291.0741 | −2.3665 | −137.02 |
| MLP, account | Only 16:00 entries | 123 | 83 | +254.6182 | +3.0677 | +158.14 |
| MLP, account | Without March | 64 | 142 | +289.7963 | +2.0408 | +173.97 |
| MLP, account | Without March and April | 104 | 102 | +222.1660 | +2.1781 | +138.66 |
| MLP, account | Without best week (2026-04-05) | 14 | 192 | −125.1759 | −0.6520 | −16.91 |
| MLP, account | Without worst week (2026-03-01) | 21 | 185 | +152.1114 | +0.8222 | +121.46 |
| MLP, account | Without best month (2026-05) | 31 | 175 | −132.5671 | −0.7575 | −37.66 |
| MLP, account | Without worst month (2026-03) | 64 | 142 | +289.7963 | +2.0408 | +173.97 |

**These are not alternative strategies.** The exclusions remove completed trades after seeing their results. Without those trades the simulations would have held other positions and, on the account, another balance and other volumes. The rows show how much each total depends on a period.

Gradient boosting stays positive without any single month, and turns negative without March and April together. The MLP is positive without its worst week or month and negative without its best ones, at one lot and on the account.

## Pips and barrier distance

The barrier distance changes with volatility, so ten pips can be a full target on a quiet day and half of one on a volatile day. Dividing each trade's net pips by the barrier distance of its own signal gives every trade a comparable scale.

| Period | Series | Trades | Excluded | Mean net pips | Mean of ratios | Ratio of means |
|---|---|---:|---:|---:|---:|---:|
| Validation | Logistic regression, one lot | 854 | 0 | −1.0063 | −0.0483 | −0.0466 |
| Validation | Logistic regression, account | 776 | 0 | −1.1384 | −0.0570 | −0.0542 |
| Validation | Gradient boosting, one lot | 1,267 | 0 | −0.2387 | −0.0249 | −0.0106 |
| Validation | Gradient boosting, account | 1,176 | 0 | −0.4801 | −0.0359 | −0.0218 |
| Validation | MLP, one lot | 1,404 | 0 | −1.4661 | −0.0783 | −0.0678 |
| Validation | MLP, account | 1,013 | 0 | −1.5674 | −0.0908 | −0.0782 |
| Economic | Logistic regression, one lot | 6 | 0 | −7.3694 | −0.4049 | −0.3172 |
| Economic | Logistic regression, account | 5 | 0 | −3.6513 | −0.2781 | −0.1595 |
| Economic | Gradient boosting, one lot | 271 | 0 | +1.0549 | +0.0450 | +0.0499 |
| Economic | Gradient boosting, account | 266 | 0 | +0.9474 | +0.0406 | +0.0449 |
| Economic | MLP, one lot | 212 | 0 | +0.0420 | +0.0168 | +0.0021 |
| Economic | MLP, account | 206 | 0 | −0.1770 | +0.0086 | −0.0091 |

- **Mean of ratios** divides each trade first and then averages. Every trade has the same weight.
- **Ratio of means** divides total pips by total distance. Trades with wide barriers weigh more. It always has the sign of the mean in pips.

No trade was excluded: every outcome is known and every distance is positive and finite. The values are not rounded before averaging.

For the MLP account, the mean in pips is negative and the mean of ratios is positive. Its trades with narrow barriers did better, relative to their distance, than those with wide barriers. This agrees with the euro result, because the account gives larger volumes to narrower barriers. The two are not identical: volumes move in steps, the target is a loss between 9 and 11 EUR, and commissions are rounded.

The change of unit does not rescue the validation results. All six means stay negative, and the families keep the same order.

## Brier score and return per trade

| Period | Family | Brier, all signals | Trades | Brier, trades | Expected net pips | Gross pips | Net pips |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression | 0.58262 | 854 | 0.61858 | +0.4206 | −0.4410 | −1.0063 |
| Validation | Gradient boosting | 0.58594 | 1,267 | 0.63623 | +0.9948 | +0.3313 | −0.2387 |
| Validation | MLP | 0.57974 | 1,404 | 0.60879 | +0.5148 | −0.8984 | −1.4661 |
| Economic | Logistic regression | 0.58078 | 6 | 0.67465 | +0.0391 | −6.7667 | −7.3694 |
| Economic | Gradient boosting | 0.58322 | 271 | 0.63028 | +0.3046 | +1.6601 | +1.0549 |
| Economic | MLP | 0.57962 | 212 | 0.59506 | +0.4037 | +0.6458 | +0.0420 |

Outcomes of the trades, as shares. "Favourable" is the barrier in the direction of the trade.

| Period | Family | Favourable, forecast | Observed | Adverse, forecast | Observed | Expiry, forecast | Observed |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Logistic regression | 0.3490 | 0.3244 | 0.2981 | 0.3349 | 0.3529 | 0.3407 |
| Validation | Gradient boosting | 0.3330 | 0.3228 | 0.2615 | 0.3173 | 0.4055 | 0.3599 |
| Validation | MLP | 0.3320 | 0.3063 | 0.2790 | 0.3405 | 0.3890 | 0.3533 |
| Economic | Logistic regression | 0.4115 | 0.1667 | 0.3831 | 0.5000 | 0.2054 | 0.3333 |
| Economic | Gradient boosting | 0.2960 | 0.3100 | 0.2507 | 0.2509 | 0.4534 | 0.4391 |
| Economic | MLP | 0.3108 | 0.3019 | 0.2587 | 0.2830 | 0.4305 | 0.4151 |

In validation the ranking by Brier score is MLP, logistic regression, gradient boosting. The ranking by net pips per trade is the reverse. The two measures can disagree for four reasons:

1. **They cover different signals.** The score averages all admitted signals. The return covers only the 854 to 1,404 trades that were entered. On those trades every family has a worse score than on all signals.
2. **The score has no direction.** It rewards three accurate probabilities, including expiry. A trade depends on which barrier is more likely, and a small error there can reverse the result. MLP trades in validation reached the favourable barrier 30.63% of the time against a forecast of 33.20%, and the adverse one 34.05% of the time against 27.90%.
3. **Pips weigh trades by distance.** The score treats a signal with narrow barriers like one with wide barriers.
4. **Only trades pay costs.** The MLP and logistic regression already lost before commissions in validation, so commissions were not the only reason.

Selecting positive expected values also selects forecast errors in the same direction. In validation the expected net value of the trades was positive for all three families and the realized mean was negative for all three.

Observation 11 says that the expected value uses only the difference between the upper and lower probabilities. The rule also adds the expiry probability multiplied by the mean move at expiry. The omission does not change the comparison above.

The economic ranking is different again: gradient boosting, MLP, logistic regression by return, with only six trades in the last case. Three families in two periods are too few to estimate a relation between score and return.

## Comparison with earlier figures

| Figure | December or research plan | This page |
|---|---:|---:|
| Logistic regression, flat signals and positive values | 9,212 and 6 | 9,212 and 6 |
| Logistic regression, highest expected value | 0.114 | 0.1143 |
| MLP, trades at 16:00, shorts, pips | 83, 79, +254.46 | 83, 79, +254.4632 |
| MLP, other hours | −245.56 | −245.5665 |
| MLP, short and long | +272.50 and −263.60 | +272.4963 and −263.5995 |
| MLP, March | −305.61 | −305.6077 |
| MLP in validation, shorts at 16:00 | 82, −155.4 | 82, −155.3642 |
| Gradient boosting without March and April | 100, −21.45 | 100, −21.4452 |
| Gradient boosting, positive and negative weeks | 12 and 13 | 12 and 13 |
| Validation gross pips, MLP, logistic, boosting | −0.898, −0.441, +0.331 | −0.8984, −0.4410, +0.3313 |

The figures agree to the decimals quoted, apart from a rounding difference of 0.01 in the other hours of the MLP.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `911705bb080ea638a33b2ae7b7e9d3065be4daab`, no uncommitted changes |
| Command | `uv run python scripts/trade_concentration.py`, about 35 seconds with the training cache. It writes aggregates to the ignored `artifacts/issue63/results.md` |
| Sample | EUR/USD. Validation: 1 August 2024 to 31 July 2025, 18,844 admitted signals per family. Economic test: 1 February to 28 July 2026, 9,250. Exact replication requires lawful access to the data |
| Exclusions | A signal without an entry is not a trade. An unknown outcome would count as an entry, make the total of its group unknown and stay out of means. There were none |
| Parameters | Cost of one lot in both simulations. Swaps matched by rank, ties in signal order, 24 orders, each validation quarter weighted by its signals |

The script first runs reconciliation stage S19 for the validation simulations and stages S23 to S26 for the economic test. It then recomputes every expected value from the forecasts and requires the exact values used by the simulations. If a check or a split fails, it stops without writing.

The rank swap was compared with random draws from the other period before it was chosen. On average over the quarters, the forecast was the largest term in every variant. The command is `uv run python docs/superpowers/plans/2026-12-25-issue-63-misure.py` at commit `0cdf661`.

## Limitations

- The economic test is one period of about six months, on one currency pair and one broker feed.
- The six series share the same prices, and the two simulations of a family share most of their trades.
- Many groups have few trades, and this page gives no intervals for them. The [economic power report](economic-power.md) covers dependence between weeks and detectable effects.
- The swap changes the distribution of each input and keeps only the rank order. Its residual is small on average but reaches several points in single quarters.
- The cost columns use the original simulations. Extra costs belong to issue `#64`.
- Spreads come from a demo feed, and commissions follow the assumptions of the original experiment.

## Acceptance criteria

| Id | Request | Evidence |
|---|---|---|
| 63.1 | Which trades explain the results | [When the results were earned](#when-the-results-were-earned), [Results without influential periods](#results-without-influential-periods) |
| 63.2 | Why entry counts changed | [Why entries fell](#why-entries-fell), [The logistic drop](#the-logistic-drop-from-854-entries-to-six) |
| 63.3 | Three families, at one lot and on the account | [From signals to trades](#from-signals-to-trades) and the tables that follow |
| 63.4 | ADRs 0007, 0008 and 0015, observations 4, 5, 7, 8 and 11 | [Hour 16](#the-mlp-between-1600-and-1700-utc), [Months](#months), [The logistic drop](#the-logistic-drop-from-854-entries-to-six), [Pips and barrier distance](#pips-and-barrier-distance), [Brier score and return per trade](#brier-score-and-return-per-trade) |
| 63.5 | Path to executed trades; spread, risk, volume and margin; expected values | [From signals to trades](#from-signals-to-trades) |
| 63.6 | From 854 to six, six of 9,212, period lengths | [The logistic drop](#the-logistic-drop-from-854-entries-to-six) |
| 63.7 | Month, week, hour and side; empty weeks, unknown outcomes, drawdown coverage; totals; pips and euros | [When the results were earned](#when-the-results-were-earned). Drawdown coverage applies to the economic test only |
| 63.8 | MLP hour 16, long and short, influential periods, boosting without March and April | [Hour 16](#the-mlp-between-1600-and-1700-utc), [Results without influential periods](#results-without-influential-periods) |
| 63.9 | Mean of ratios, exclusions, Brier and returns | [Pips and barrier distance](#pips-and-barrier-distance), [Brier score and return per trade](#brier-score-and-return-per-trade) |
| 63.10 | Plan reviewed first, existing sample, original rules preserved | The plan was reviewed before implementation. No protocol module, configuration or reconciliation stage was changed |
| 63.11 | Synthetic tests, versioned analysis, explained discrepancies | `tests/test_entry_decisions.py`, `tests/test_trade_concentration.py`, `tests/test_trade_concentration_tables.py`, `tests/test_trade_concentration_script.py`, [Comparison with earlier figures](#comparison-with-earlier-figures) |
| 63.12 | Findings in English, exploratory, private data kept private | This page contains aggregates only, and results of single-trade groups are withheld in the week and hour tables |
| 63.13 | Repository closure checks | `powershell -File scripts/verifica_chiusura.ps1`, run after the final review. The first line of its summary and the result for each criterion are in the closing comment of issue `#63` |
