# Predictive rankings and benchmark comparisons

Results for issue `#57` (RES-01), 22 December 2026. This page checks the exploratory figures in [section 3.1 of the research plan](research-plan.md#31-how-much-did-the-choice-of-reference-matter) and observations 2, 3 and 10 of the [December review](../analisi-dati-test-2026-12-11.md).

**The MLP ranked first among the three candidates, and the time-band reference scored better than all three on the predictive test.** Both statements hold because the protocol ranked only the candidates and kept the references outside the ranking. On that test the paired intervals do not separate the MLP from the other two candidates, or any candidate from the time bands. Every earlier figure checked here was reproduced.

## What is planned and what is exploratory

| Level | Comparison | Status |
|---|---|---|
| Primary | Overall history minus each candidate on the predictive test, one-week blocks | Fixed before the test in the [specification](../primo-esperimento.md) and [ADR 0016](../adr/0016-classifica-del-test-predittivo.md) |
| Secondary | Base minus trend for gradient boosting and the MLP on the predictive test, one-week blocks | Fixed before the test in [ADR 0009](../adr/0009-versione-per-famiglia.md) |
| Selection rule | Base minus trend in validation, one-week blocks | Chose the version of each family |
| Retrospective | Everything else, including two-week and four-week blocks | Exploratory, chosen after the results were known |

None of the retrospective comparisons changes the ranking, the selected versions or the economic decision. The intervals are not adjusted for multiple comparisons.

## Scores on the predictive test

All forecasts cover the same 9,368 signals from 1 August 2025 to 31 January 2026, with identical timestamps and outcomes: 2,370 upper, 2,411 lower and 4,587 expiry. Lower Brier scores are better. The last three columns are the outcome contributions, which sum to the score.

| Forecast | Role | Brier, unrounded | Upper | Lower | Expiry |
|---|---|---:|---:|---:|---:|
| Time bands | Reference | 0.5760853267982977 | 0.17816 | 0.18400 | 0.21393 |
| MLP with trend | Trend variant | 0.579125185013121 | 0.18037 | 0.18301 | 0.21575 |
| Gradient boosting with trend | Trend variant | 0.5799402537210488 | 0.18066 | 0.18370 | 0.21558 |
| MLP | Candidate, rank 1 | 0.5805923306154332 | 0.18032 | 0.18358 | 0.21670 |
| Gradient boosting | Candidate, rank 2 | 0.5829175284234535 | 0.18075 | 0.18440 | 0.21777 |
| Logistic regression with trend | Trend variant | 0.5830345230132435 | 0.18086 | 0.18377 | 0.21841 |
| Logistic regression | Candidate, rank 3 | 0.5834376319077322 | 0.18090 | 0.18374 | 0.21880 |
| Overall history | Reference | 0.630173243995795 | 0.18901 | 0.19116 | 0.25000 |

The recorded scores of 0.58059 for the MLP, 0.57609 for time bands and 0.63017 for overall history match. The MLP trails the time bands by 0.00451. The gap comes from the expiry contribution (0.00277) and the upper contribution (0.00216). The MLP is slightly better on the lower contribution (0.00042).

## Why validation kept the base versions

The [selection rule](../adr/0009-versione-per-famiglia.md) kept the base version unless the 95% interval of base minus trend lay entirely above zero. A positive difference favors the trend version. Validation blocks stay inside their quarters.

| Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| MLP minus MLP with trend | +0.00437 | [−0.00037, 0.00988] | [−0.00058, 0.01003] | [−0.00070, 0.01080] |
| Gradient boosting minus gradient boosting with trend | +0.00285 | [−0.00053, 0.00639] | [−0.00049, 0.00610] | [−0.00014, 0.00584] |
| Logistic regression minus logistic regression with trend | −0.00043 | [−0.00156, 0.00061] | [−0.00164, 0.00065] | [−0.00161, 0.00061] |

In validation the trend versions of the MLP and gradient boosting had better mean scores, but every interval includes zero, so all three families kept the base version. Two-week and four-week blocks would have led to the same choice.

On the predictive test the same difference was:

| Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| MLP minus MLP with trend | +0.00147 | [−0.00249, 0.00568] | [−0.00286, 0.00628] | [−0.00265, 0.00532] |
| Gradient boosting minus gradient boosting with trend | +0.00298 | [0.00056, 0.00535] | [0.00119, 0.00518] | [0.00101, 0.00513] |
| Logistic regression minus logistic regression with trend | +0.00040 | [−0.00018, 0.00100] | [−0.00015, 0.00097] | [−0.00029, 0.00116] |

For gradient boosting the interval favors the trend version at all three block lengths. The other two families remain inconclusive. The logistic regression interval is retrospective, because the protocol asked only for its mean difference. Promoting a trend version would require data after 28 July 2026.

## Primary comparison

A positive difference `A minus B` favors `B`. This sign applies to every table on this page.

| Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| Overall history minus MLP | +0.04958 | [0.03748, 0.06180] | [0.03824, 0.06044] | [0.03950, 0.06005] |
| Overall history minus gradient boosting | +0.04726 | [0.03736, 0.05692] | [0.03740, 0.05682] | [0.03823, 0.05678] |
| Overall history minus logistic regression | +0.04674 | [0.03499, 0.05782] | [0.03439, 0.05848] | [0.03485, 0.05849] |

Each candidate improved on overall history at every block length.

## Retrospective comparisons

| Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| Gradient boosting minus MLP | +0.00233 | [−0.00291, 0.00846] | [−0.00279, 0.00875] | [−0.00091, 0.00633] |
| Logistic regression minus MLP | +0.00285 | [−0.00116, 0.00698] | [−0.00086, 0.00683] | [−0.00018, 0.00567] |
| Logistic regression minus gradient boosting | +0.00052 | [−0.00369, 0.00412] | [−0.00410, 0.00458] | [−0.00296, 0.00400] |
| Time bands minus MLP | −0.00451 | [−0.01693, 0.01175] | [−0.01612, 0.01235] | [−0.01534, 0.01304] |
| Time bands minus gradient boosting | −0.00683 | [−0.01709, 0.00502] | [−0.01671, 0.00528] | [−0.01525, 0.00729] |
| Time bands minus logistic regression | −0.00735 | [−0.01925, 0.00753] | [−0.01859, 0.00815] | [−0.01858, 0.00912] |
| Overall history minus time bands | +0.05409 | [0.03689, 0.06950] | [0.03803, 0.06889] | [0.04009, 0.06516] |

- **Between candidates.** All intervals include zero. The first place of the MLP follows from the ranking rule, which orders mean scores without a significance threshold. In validation the MLP did separate from gradient boosting, by 0.00620 [0.00060, 0.01192] with one-week blocks, but that period also selected the parameters.
- **Against time bands.** The mean favors the time bands over every candidate, and all intervals include zero. This leaves the comparison unresolved. It does not show that they are equivalent.
- **Time bands against overall history.** On average, knowing the four-hour band alone improves on overall history by 0.05409, more than the MLP does (0.04958). An advantage over overall history therefore cannot be read as an advantage over the time of day.

### Where the time bands gained on the MLP

The fifth column weights each band difference by its share of signals. The six values sum to −0.00451, up to rounding. Negative values favor the time bands.

| UTC band | Signals | MLP | Time bands | Contribution to −0.00451 | Validation, bands minus MLP | Economic, bands minus MLP |
|---|---:|---:|---:|---:|---:|---:|
| 00:00 to 04:00 | 1,616 | 0.37239 | 0.37547 | +0.00053 | +0.00733 | −0.00144 |
| 04:00 to 08:00 | 2,064 | 0.67868 | 0.65257 | −0.00575 | −0.01907 | −0.01908 |
| 08:00 to 12:00 | 2,064 | 0.66187 | 0.67202 | +0.00224 | +0.03438 | +0.02092 |
| 12:00 to 16:00 | 2,064 | 0.66655 | 0.66622 | −0.00007 | +0.00637 | +0.01376 |
| 16:00 to 20:00 | 752 | 0.58125 | 0.55795 | −0.00187 | +0.01060 | +0.00506 |
| 20:00 to 24:00 | 808 | 0.31862 | 0.32348 | +0.00042 | +0.00617 | +0.00611 |

The band from 04:00 to 08:00 UTC accounts for a loss larger than the whole gap. The MLP also trailed the time bands there in validation and on the economic dates. From 08:00 to 12:00 the MLP was ahead in all three periods. In the band from 16:00 to 20:00, highlighted by observation 3, the MLP scored 0.58125 against 0.55795. These subgroups have no intervals and were examined after the fact, so they describe the gap without explaining its cause.

## Adding barrier distance to the references

Two further references use the frequencies of past outcomes by barrier distance, alone or crossed with the six UTC bands.

- **Bins.** Edges are training quantiles with linear interpolation. They are recomputed at each boundary from outcomes known strictly before it, and are the same for all bands.
- **Ties.** A distance equal to an edge goes to the upper bin. The outer bins are open. All edges were distinct. This rule reproduces the eight earlier distance figures. Sending ties to the lower bin does not, and moves scores by at most 0.0007.
- **Empty cells.** A signal in a cell without training examples stops the analysis, with no fallback or smoothing. None occurred. The smallest cell used had 131 examples, in validation with ten bins.

| Reference | Validation | Predictive test | Economic dates |
|---|---:|---:|---:|
| Overall history | 0.63775 | 0.63017 | 0.62037 |
| Time bands | 0.58713 | 0.57609 | 0.58374 |
| Distance, 5 bins | 0.63861 | 0.63023 | 0.61780 |
| Bands crossed with distance, 5 bins | 0.58732 | 0.58118 | 0.58631 |
| Distance, 3 bins | 0.63795 | 0.62955 | 0.61796 |
| Bands crossed with distance, 3 bins | 0.58557 | 0.57819 | 0.58384 |
| Distance, 10 bins | 0.64134 | 0.63006 | 0.61861 |
| Bands crossed with distance, 10 bins | 0.58929 | 0.58300 | 0.58867 |

Distance alone stays close to overall history. With five bins, crossing distance with the time bands gives a worse score than the bands alone in all three periods. On the predictive test this also holds with three and ten bins.

**One exception appears in validation.** With three bins the crossed reference scores 0.58557, better than the 0.58713 of the time bands. The order reverses on the predictive test. On the economic dates the two are 0.00010 apart, and their order depends on the tie rule. The ticket asked for three and ten bins only on the predictive test. The other periods are included so that this exception is visible.

## Forecast scores on the economic dates

These are Brier scores for the 9,250 signals from 1 February to 28 July 2026. They say nothing about returns, which are reported in [section 2 of the research plan](research-plan.md#economic-test).

| Forecast | Brier | Upper | Lower | Expiry |
|---|---:|---:|---:|---:|
| MLP | 0.57962 | 0.17377 | 0.18241 | 0.22344 |
| Logistic regression | 0.58078 | 0.17363 | 0.18258 | 0.22457 |
| Gradient boosting | 0.58322 | 0.17335 | 0.18371 | 0.22616 |
| Time bands | 0.58374 | 0.17263 | 0.18478 | 0.22633 |
| Overall history | 0.62037 | 0.17759 | 0.19199 | 0.25079 |

| Brier difference | Mean | 1 week | 2 weeks | 4 weeks |
|---|---:|---|---|---|
| Time bands minus MLP | +0.00412 | [−0.00648, 0.01481] | [−0.00679, 0.01475] | [−0.00974, 0.01742] |
| Time bands minus gradient boosting | +0.00052 | [−0.00815, 0.00912] | [−0.00879, 0.00907] | [−0.01134, 0.01115] |
| Time bands minus logistic regression | +0.00296 | [−0.00675, 0.01293] | [−0.00749, 0.01275] | [−0.01076, 0.01507] |

Here the three candidates have better mean scores than the time bands, as in validation, and again every interval includes zero. The order between the candidates and the time bands is not stable across periods.

## Reconciliation with the December review

| Observation | Result |
|---|---|
| 2. The first place of the MLP is not separable from the other candidates | Reproduced to five decimals. Unchanged with two-week and four-week blocks. |
| 3. No candidate demonstrably beats the time bands | Reproduced on the predictive test, in validation and on the economic dates, including the band from 16:00 to 20:00 UTC. |
| 10. Trend would have scored better on the test for two families | Reproduced. All three trend versions had a lower mean score. Only the gradient boosting interval excludes zero. |

No figure had to be corrected. One sentence in the research plan was too broad, because it did not mention the three-bin exception in validation. It now does.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `686ca69759de6ab3f57bdbe5cc5ce5a694199ca9`, no uncommitted changes in code or configuration |
| Command | `uv run python scripts/predictive_comparisons.py`, about 90 seconds. It writes aggregates to the ignored `artifacts/issue57/results.md` |
| Data | The existing private EUR/USD archive. Exact replication requires lawful access to it |
| Validation | 18,844 of 20,348 candidates. Excluded: 176 calendar, 1,324 four-hour trend, 4 missing 15-minute prices |
| Predictive test | 9,368 of 10,208 candidates. Excluded: 172 calendar, 668 four-hour trend |
| Economic dates | 9,250 of 9,906 candidates. Excluded: 656 four-hour trend |
| Indeterminate outcomes | None in any period |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42 restarted for each interval, resampling without strata |
| Blocks at 1, 2 and 4 weeks | Validation 56, 28, 16. Predictive test 27, 14, 7. Economic dates 26, 13, 7 |
| Undefined draws | 0 in every comparison |

The rules are recorded in [ADR 0027](../adr/0027-confronti-predittivi-retrospettivi.md). The script stops if its predictive scores differ from those of the original test.

## Limitations

- The predictive and economic periods had already been inspected. Repeating the comparisons with versioned code does not make them confirmatory.
- Validation scores of the candidates are optimistic, because the same period selected their parameters. The references had no parameters to tune.
- Seven four-week blocks on each test period give rough intervals. They are a sensitivity check.
- Forecasts overlap, since each looks four hours ahead every 15 minutes. The number of signals overstates the independent evidence.
- The data cover one currency pair and one broker feed.
