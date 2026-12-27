# Forecasting EUR/USD barrier events and evaluating a trading strategy

**First EUR/USD experiment** · 3 April 2023 to 28 July 2026 · All times in UTC

## Abstract

Can a model predict which of two price barriers EUR/USD will reach first, or whether it will reach neither within four hours? Does trading on those probabilities earn a profit after costs? The experiment used separate periods to select model configurations, rank three candidates and evaluate the trading strategy.

On 9,368 forecasts, the multilayer perceptron (MLP) ranked first among the candidates. Its mean Brier score was 0.58059, compared with 0.63017 for overall historical frequencies. Lower scores indicate smaller probability errors. A benchmark based solely on the time of day scored **0.57609**, the lowest observed error. In a retrospective comparison with the MLP, the 95% interval for the difference included zero.

During validation, all three candidates averaged a loss after costs. The MLP lost 1.4661 net pips per trade across 1,404 one-lot trades. In the separate economic test, it averaged **+0.0420 net pips per trade** over 212 one-lot trades. The nominal 95% interval ran from −2.3693 to +2.4965 pips. Removing the best 11 trades left −265.4051 pips. The strategy failed both prespecified economic criteria.

Retrospective analyses attributed about 67% of the MLP's improvement over overall history to the expiry component of the score. Among the 4,781 forecasts followed by a barrier touch, no candidate demonstrated a directional advantage over a 50/50 forecast. The economic sample had limited power to detect small gains.

[Design and methods](#1-research-questions-and-experimental-design) · [Original results](#5-original-experimental-results) · [Forecast diagnostics](#6-follow-up-analyses-of-predictive-performance) · [Economic robustness](#7-economic-robustness-and-statistical-power) · [Limitations](#8-discussion-and-limitations) · [Verification and AI](#9-research-methodology-verification-and-use-of-ai) · [Conclusions](#10-conclusions) · [Appendices](#appendices)

## 1. Research questions and experimental design

How accurately could models estimate the probabilities of three price events on dates held out for testing? Would a strategy using the highest-ranked candidate meet two profitability criteria on a later period? The [original protocol](../primo-esperimento.md) and [decision records](../adr/) are in Italian.

This was a historical simulation. The archive ended on 28 July 2026. The project recorded the specification on 1 December 2026, the predictive results on 8 December and the economic test results on 10 December. Throughout this report, *prespecified* means that the rule was set before the corresponding test results were recorded. These dates document the sequence of the analysis. They do not establish public preregistration.

The distinction matters even for a single forecast. A model could correctly assign a high probability to a quiet four hours while giving roughly equal probabilities to the two directions. That forecast could score well and give the trader little reason to buy or sell.

| Evaluation period | Decision | Signals | Upper first | Lower first | Expiry |
|---|---|---:|---:|---:|---:|
| 1 Aug 2024 to 31 Jul 2025 | Select one version per family | 18,844 | 5,015 | 4,906 | 8,923 |
| 1 Aug 2025 to 31 Jan 2026 | Rank the three candidates | 9,368 | 2,370 | 2,411 | 4,587 |
| 1 Feb to 28 Jul 2026 | Test the trading strategy | 9,250 | 2,123 | 2,397 | 4,730 |

The first part of the archive supplied the price history and initial training examples. Each training set included only outcomes observable **strictly before** its cutoff. The models trained again at the start of each validation quarter, once at the predictive cutoff and once at the economic cutoff. The economic fit retained the selected inputs and parameters.

Sections 2 to 5 cover the original design and results. Sections 6 and 7 report ten follow-up analyses on the same history. Those analyses could explain a result or suggest another hypothesis. They could not supply a fresh test of a choice made after seeing the results.

Sources include the [study register, section 2](research-plan.md#2-original-experiment), [predictive test results](../adr/0016-classifica-del-test-predittivo.md#risultati) and [economic test results](../adr/0019-test-economico-indipendente.md#risultati).

## 2. Data, signal construction and prediction target

The private archive contains 88,249,811 EUR/USD bid and ask ticks and 82,509 broker bars at 15-minute intervals. The quotes came from the Pepperstone Razor UK demo feed. The analysis used the midpoint of each bid and ask pair to measure price movements. One pip was 0.0001 in the EUR/USD quote.

At each eligible 15-minute close, the last tick strictly before the close supplied the starting midpoint. The forecast assigned probabilities to three mutually exclusive outcomes over the next four hours.

- **Upper first, U.** The midpoint reaches or exceeds the upper barrier first.
- **Lower first, L.** The midpoint reaches or falls below the lower barrier first.
- **Expiry, E.** Neither barrier is reached by the deadline.

Both barriers stayed the same distance from the starting midpoint. For each eligible four-hour window in the preceding four weeks, the procedure measured the largest absolute departure from that window's starting midpoint. The barrier distance was the larger of the median departure and twice the estimated round-trip cost. Only windows ending strictly before the forecast contributed.

For a 09:15 forecast, the last input bar covered 09:00 up to, but excluding, 09:15. A tick stamped 09:15 could already determine the first touch. A touch exactly at 13:15 counted. Tick order matters because a single bar can span both barriers without revealing which came first.

All forecasts shared the same eligible signals. The screening rules covered market hours, price gaps and the price history needed for the inputs. A known expiry required sufficient coverage through the deadline. An unresolved first touch would leave the outcome unknown. All admitted outcomes in the three periods were observable. [Appendix A](#a-sample-selection-and-training) gives the exclusions. Section 8.4 describes where the historical reconstruction used later information.

See the [data and forecast definitions](research-plan.md#data-and-forecast) and the [rules for reconstructing outcomes](../primo-esperimento.md#quotazioni-e-ricostruzione-degli-esiti).

## 3. Models, benchmarks and validation

The three families were multinomial logistic regression, gradient-boosted trees and a multilayer perceptron with one hidden layer. Each base model used seven inputs.

- The signed change between the latest two 15-minute midpoint closes.
- The high minus the low of the latest 15-minute midpoint bar.
- The distance to either barrier.
- Four flags for the Sydney, Tokyo, London and New York sessions. Several sessions could be open at once.

The trend versions added four-hour and daily price changes. Each fit of logistic regression and the MLP standardized price inputs using its own training history. The trees used unscaled inputs.

Two benchmarks used outcome frequencies from the training set. **Overall history**, the primary benchmark, assigned the same probabilities to every signal in a test period. **Time bands** used the frequencies for the signal's four-hour UTC band, starting at midnight. These six fixed bands divide the day differently from the models' overlapping local sessions.

For each signal, the multiclass Brier score adds the squared errors of the three probabilities. If the upper barrier came first, the score was `(U − 1)² + L² + E²`. The mean gives each signal equal weight. A perfectly predicted outcome scores zero.

Validation selected the lowest mean Brier within each version of a family. A trend version qualified for the ranking only if the entire 95% interval for **base minus trend** was above zero. The test then ranked one candidate per family by unrounded mean Brier. Both benchmarks stayed outside the ranking. The protocol required no minimum gap between first and second place.

The original intervals used 10,000 bootstrap draws of weekly blocks, a length chosen in validation. Forecast comparisons kept the two errors for each signal together. [Appendix B](#b-model-selection-and-uncertainty) gives the configurations and resampling rules.

Sources include the [model configurations](../../config/predictive_models.json), [rules for selecting one candidate per family](../adr/0009-versione-per-famiglia.md#decisioni) and [rules for ranking candidates by Brier score](../adr/0016-classifica-del-test-predittivo.md#decisioni).

## 4. Trading rules and economic evaluation

### 4.1. From probabilities to an order

Each simulation could hold one position at a time. While a position was open, forecasts still counted toward predictive accuracy. They could neither open another trade nor change the existing exit.

With no position open, the strategy estimated the net value of buying and selling in pips. Let *d* be the distance to either barrier, *m* the mean signed midpoint change on usable training examples that expired without a touch, and *c* the estimated round-trip spread and commissions for one standard lot.

| Direction | Estimated net value in pips |
|---|---|
| Buy, or long | d × (U − L) + m × E − c |
| Sell, or short | d × (L − U) − m × E − c |

The strategy chose the higher value only if it was positive and unique. The expiry term allowed for a price change even when neither barrier was reached. The simulation entered on the first available quote after the decision, with zero added order delay, provided the midpoint was still strictly between the barriers and the position met the relevant constraints. An immediate touch counted for prediction but gave no trade.

### 4.2. Realized profit

The simulation closed a trade at the first touch, using the quoted price even if it had moved beyond the barrier. With no touch, it used the first available quote at or after expiry. A long bought at the ask and sold at the bid. A short sold at the bid and bought back at the ask.

For example, a long earned `(exit bid − entry ask) / 0.0001` pips before commissions. The execution prices already included the spread. The simulation charged €2.60 per standard lot at entry and again at exit. For fractional lots it scaled each charge by volume and rounded it separately to the nearest cent. It converted each charge to pips using the midpoint at that execution.

Historical overnight financing rates (swap rates) were unavailable. A trade held through the 17:00 New York rollover would therefore have had an unknown net result. No trade crossed rollover in the economic test. A trade counted as profitable when its realized net result exceeded zero.

### 4.3. Two simulations and one primary decision

Each candidate had two separate simulations. Both began the economic period with no open position.

- **One fixed lot.** Each trade represented €100,000 of nominal exposure. This research simulation ignored balance and margin constraints. Its primary measure was mean net pips per completed trade.
- **€1,000 account.** The account chose a permitted volume targeting a €10 loss at the adverse barrier, subject to an estimated loss of €9 to €11 and sufficient margin at 30:1 leverage. The target stayed fixed in euros. A realized loss could exceed €11. Skipping an entry could leave the account free to take a later signal.

The [economic protocol](../primo-esperimento.md#intervalli-di-confidenza-e-criteri-economici) applied both conditions below to the **first-ranked candidate at one fixed lot**.

1. The lower limit of the two-sided 95% interval for mean net pips per trade had to exceed zero.
2. Total net pips had to remain positive after removing the best 5% of known trades, rounding the number removed up.

The first condition concerned uncertainty in the mean. The second tested how much the result depended on the largest gains. The other five series provided context.

See the [one-lot execution rules](../adr/0007-vita-di-un-trade-a-un-lotto.md), [account sizing rules](../adr/0008-conto-da-1000-euro-e-confronto.md) and [profitability criteria](../adr/0019-test-economico-indipendente.md#decisioni).

## 5. Original experimental results

### 5.1. Trading results during validation

From 1 August 2024 to 31 July 2025, the study used 18,844 signals across four quarters to select model configurations. The trading simulations helped determine how many weeks to resample together for the economic intervals. Profit played no role in selecting or ranking candidates. The validation results describe the same period used to tune the models.

**One fixed lot.** The MLP had the lowest validation Brier score among the three selected candidates ([Appendix B](#b-model-selection-and-uncertainty)) and the largest average loss per trade.

| Candidate | Trades | Mean net pips per trade | 95% interval for the mean |
|---|---:|---:|---:|
| MLP | 1,404 | −1.4661 | [−2.3481, −0.5705] |
| Gradient boosting | 1,267 | −0.2387 | [−1.3046, +0.8656] |
| Logistic regression | 854 | −1.0063 | [−2.0183, +0.0844] |

**Separate €1,000 accounts.** Each account carried its balance across the four validation quarters. The intervals describe mean net pips per trade. No intervals were estimated for the ending balances.

| Candidate | Trades | Mean net pips per trade | 95% interval for the mean | Final balance |
|---|---:|---:|---:|---:|
| MLP | 1,013 | −1.5674 | [−2.6698, −0.4294] | €125.48 |
| Gradient boosting | 1,176 | −0.4801 | [−1.6119, +0.7144] | €607.92 |
| Logistic regression | 776 | −1.1384 | [−2.2279, +0.0445] | €566.43 |

All six means were negative. Only the two MLP intervals lay entirely below zero. The later economic test started each account afresh at €1,000.

See the [validation simulations and weekly block intervals](../adr/0015-sei-simulazioni-e-blocchi-dei-pip.md#risultati) and the entries `simulations` and `pip_blocks` in the [recorded results](../../tests/expected_issue2.json).

### 5.2. Predictive test

All three families retained their base versions. On the 9,368 predictive signals, the MLP had the lowest mean error among the three candidates. The time-band benchmark had the lowest mean error across all forecasts evaluated.

| Forecast | Rank | Mean Brier | Overall history minus candidate | 95% interval for the difference |
|---|:---:|---:|---:|---:|
| MLP | 1 | 0.58059 | +0.04958 | [0.03748, 0.06180] |
| Gradient boosting | 2 | 0.58292 | +0.04726 | [0.03736, 0.05692] |
| Logistic regression | 3 | 0.58344 | +0.04674 | [0.03499, 0.05782] |
| Time bands | Outside ranking | 0.57609 | | |
| Overall history | Outside ranking | 0.63017 | | |

All three candidates improved on the primary benchmark. The ranking determined which strategy entered the primary economic test. The additional intervals comparing the candidates with one another and with time bands appear in section 6.1.

In the two prespecified secondary comparisons, the selected trend variants had lower mean Brier scores than their base versions. The **base minus trend** differences were +0.00298 [0.00056, 0.00535] for gradient boosting and +0.00147 [−0.00249, +0.00568] for the MLP. The study also recorded +0.00040 for logistic regression without an interval, as specified in the protocol. None of these comparisons changed the selection.

These comparisons measured the performance of complete model variants. The training samples and some model settings also differed ([Appendix B](#b-model-selection-and-uncertainty)), so the comparisons cannot isolate the contribution of the trend inputs.

See the [predictive test sample and candidate ranking](../adr/0016-classifica-del-test-predittivo.md#risultati), recorded under `predictive_signals` and `predictive_ranking` in the [original results](../../tests/expected_issue2.json).

### 5.3. Primary economic test at one fixed lot

Of 9,250 signals, 1,095 arrived while the MLP held a position. Of the 8,155 remaining signals, 212 had positive estimated net value and led to trades. All 212 outcomes were known, with entries in all 26 weeks.

| Prespecified test | Observed result | Decision |
|---|---|---|
| Lower 95% limit above zero | Mean **+0.0420** net pips per trade, interval **[−2.3693, +2.4965]** | Failed |
| Positive total after removing the best 5% | **+8.8967** net pips in full, **−265.4051** after removing 11 trades | Failed |

The largest peak-to-trough decline was 376.91 pips. The cumulative result had not recovered to that peak by the end of the test. **The strategy failed both economic criteria.**

The 95% level is nominal. A later simulation suggested that this interval could understate uncertainty in the MLP mean ([section 8.2](#82-statistical-limitations)).

The [original economic test results](../adr/0019-test-economico-indipendente.md#risultati) record the decision. The subsequent [entry breakdown](trade-concentration.md#from-signals-to-trades) and [trade totals](economic-robustness.md#second-criterion-removing-the-best-trades) detail the original series.

### 5.4. Separate €1,000 account simulation

The MLP account closed at **€1,021.11** after 206 trades. Its unweighted total was **−36.4559 pips**. Mean net pips per trade were −0.1770 [−2.7543, +2.4058]. The largest drawdown was €180.50, or 17.70% of the preceding peak. One realized loss exceeded €11.

The interval describes the mean in pips. The study did not estimate an interval for the euro balance. The account and the fixed-lot simulation shared 204 entries. Eight occurred only at one lot and two only in the account. Section 7.1 separates the effects of different entries and different volumes.

See the [original account simulations](../adr/0019-test-economico-indipendente.md#risultati) and the [comparison of all six trading simulations](economic-robustness.md#the-six-series). [Appendix C](#c-economic-results-for-all-six-simulations) lists all six series.

## 6. Follow-up analyses of predictive performance

The comparisons below are exploratory. Each study reused dates whose results were already known. The intervals have no adjustment for multiple comparisons. Unless otherwise stated, they use one-week blocks and a nominal 95% confidence level.

### 6.1. The role of the benchmark

On the same 9,368 signals, the MLP's lead over gradient boosting averaged 0.00233 Brier points [−0.00291, +0.00846]. Its lead over logistic regression was 0.00285 [−0.00116, +0.00698]. The time-band benchmark had a lower error, with a difference of −0.00451 [−0.01693, +0.01175] for time bands minus MLP. All three intervals included zero with one-, two- and four-week blocks.

![Paired Brier differences on 9,368 signals. Only the interval comparing the MLP with overall history lies wholly above zero.](figures/forecast-comparisons.svg)

*Figure 1. Each point is the comparator's mean Brier minus the MLP's. The lines show weekly block intervals. The comparison with overall history was prespecified. The other three intervals were calculated retrospectively.* [Paired comparisons of forecast errors](predictive-comparisons.md#retrospective-comparisons)

Time bands alone improved on overall history by 0.05409 [0.03689, 0.06950]. A model could therefore improve substantially on overall history by capturing how the event frequencies vary over the day. The data leave the difference between the MLP and the time bands unresolved.

### 6.2. Movement, direction and calibration

The predicted probability of **any touch** is U + L. Conditional on a touch, the predicted probability of **upper first** is U / (U + L). The first question uses every signal. The second uses only the 4,781 touches, excluding the 4,587 expiries. All forecasts assigned a positive probability to a touch. The trader cannot know at decision time which signals will enter this second sample.

| Predictive sample | MLP binary Brier | Comparator | Comparator minus MLP | 95% interval |
|---|---:|---|---:|---:|
| Any touch, 9,368 signals | 0.21670 | Overall history, 0.25000 | +0.03331 | [0.02546, 0.04118] |
| Any touch, 9,368 signals | 0.21670 | Time bands, 0.21393 | −0.00276 | [−0.01089, 0.00797] |
| Upper first, 4,781 touches | 0.25095 | Equal chances, 0.25000 | −0.00095 | [−0.00222, 0.00048] |

Because U + L = 1 − E, the squared error for any touch equals the expiry component of the three-outcome Brier. That component accounts for about **67%** of the MLP's total improvement over overall history. The upper and lower components also depend on how often a touch occurs. Their remaining contribution cannot be assigned entirely to direction.

No candidate demonstrated better directional probabilities than 50/50. Subtracting each model's error from 0.25000 gave −0.00007 [−0.00097, +0.00080] for logistic regression and −0.00199 [−0.00363, −0.00024] for gradient boosting. The latter interval favored equal chances.

Directional confidence was the probability of the more likely direction conditional on a touch, `max(U, L) / (U + L)`. The analysis ranked forecasts by this measure and divided them into fifths before filtering for touches. The fifths therefore contain different numbers of touches.

Greater confidence did not reliably identify better calls. The MLP got 287 of 624 touches right in its most confident fifth and 512 of 1,021 in its least confident fifth. The accuracy difference was −4.15 percentage points [−12.91, +4.64].

There was also a gap between average forecasts and observed frequencies. Across the 9,250 signals in the economic period, the MLP assigned an average 25.06% to upper first and 49.49% to expiry. The observed shares were 22.95% and 51.14%. These aggregate calibration figures are descriptive, with no intervals.

See the [movement scores](movement-direction-calibration.md#movement), [directional comparisons](movement-direction-calibration.md#differences-from-5050), [confidence groups](movement-direction-calibration.md#highest-against-lowest-fifth) and [outcome frequencies](movement-direction-calibration.md#predicted-and-observed-frequencies).

### 6.3. Input contributions and sensitivity to initialization

The follow-up fitted eight input sets for each of the three families, keeping the eligible signals, outcomes and selected parameters fixed. None of the 24 combinations scored below the time-band benchmark on the predictive test. The closest was the MLP without distance at 0.58053.

| Input removed from the MLP | Change in mean Brier on 9,368 signals | 95% interval |
|---|---:|---:|
| Four session flags | +0.02029 | [0.00962, 0.02990] |
| Latest bar's range | +0.00406 | [0.00042, 0.00932] |
| Change between closes | +0.00070 | [−0.00079, 0.00220] |
| Barrier distance | −0.00006 | [−0.00361, 0.00436] |
| Change and range together | +0.00431 | [−0.00161, 0.01258] |

Positive values mean that removing an input increased the error. The session effect persisted across all three block lengths for every family. The MLP range result depended on block length. Only logistic regression showed a clear joint contribution from change and range on this test, +0.00519 [0.00052, 0.01233]. Contributions overlap and cannot be added.

Across five MLP seeds, removing either sessions or range increased mean error in all 15 combinations of seed and whole period. Individual fits varied. In February to April 2025, four of five networks scored better without sessions. A control that kept the network's input width fixed and set standardized distance to zero also showed little average change on the predictive test, +0.00011 across seeds. The five seeds varied initialization and training order on one market history. They supply no interval across independent periods.

See [comparisons with the full input set](input-contributions.md#differences-from-the-full-input-set), [sensitivity to MLP initialization](input-contributions.md#how-often-removing-inputs-made-the-score-worse) and the [zero-distance control](input-contributions.md#zero-distance-control).

### 6.4. Changes across evaluation periods

| Sample | Signals | Time bands minus MLP | 95% interval |
|---|---:|---:|---:|
| Validation | 18,844 | +0.00739 | [−0.00186, +0.01711] |
| Validation excluding April 2025 from scoring | 17,236 | +0.00318 | [−0.00549, +0.01221] |
| Predictive test | 9,368 | −0.00451 | [−0.01693, +0.01175] |
| Economic period, forecasts only | 9,250 | +0.00412 | [−0.00648, +0.01481] |

The ranking between the MLP and time bands reversed between validation and the predictive test. The time-band error fell by 0.01105 while the original MLP's error rose by 0.00085. Most of the change in their gap therefore came from the benchmark. This arithmetic leaves the cause open.

April 2025 contributed 60.60% of the net validation difference on 1,608 signals. Four dates within April contributed 57.67% on 288 signals. These groups overlap. Removing April from scoring left the subsequent training history intact. When the analysis instead kept only non-overlapping windows starting at the first signal, the validation difference fell to +0.00095 [−0.01035, +0.01351] on 1,240 signals.

See [period comparisons](validation-test-gap.md#what-changed-between-the-periods), [April's contribution](validation-test-gap.md#where-the-validation-advantage-came-from) and [block intervals](validation-test-gap.md#block-length).

## 7. Economic robustness and statistical power

### 7.1. Robustness across the six simulations

The retrospective review applied the same two criteria to all six series. Every interval for mean net pips included zero. Every total turned or stayed negative after removing the best 5%. Only the MLP at one lot determined the original verdict.

![One-lot net pips before and after removing the largest gains. The MLP total turns negative without its best trade. Gradient boosting turns negative without its best 14.](figures/trade-concentration.svg)

*Figure 2. The original trade lists stay fixed. Removing the single best trade was an extra diagnostic. The prespecified 5% check applied to the MLP. The same calculation for gradient boosting was retrospective.* [Net pips before and after removing the best trades](economic-robustness.md#second-criterion-removing-the-best-trades)

Removing the best MLP trade turned +8.8967 pips into −17.0070. Gradient boosting earned +285.8843 pips on 271 trades, but the best 14 contributed about 359.09 pips. Removing them left −73.2055 pips. These totals measure concentration. They cannot estimate future returns because the analysis selected the trades to remove by their realized gains.

Two effects explain the MLP account result.

1. **Which trades occurred.** The 204 shared entries earned about 16 pips in each simulation. The eight trades unique to the fixed lot lost 7.11 pips. The two unique to the account lost 52.46 pips. This explains the opposite signs of the two pip totals.
2. **How much each trade weighed in euros.** At the account's mean volume, the same 206 trades would have lost €19.56. Actual volumes changed the result by +€40.67 to +€21.11. This accounting comparison holds the trade list fixed. It supplies no evidence that the sizing rule will help on new dates.

See the [analysis of how trade size and entry selection affected the account balance](economic-robustness.md#why-pips-and-euros-can-disagree).

### 7.2. Concentration of returns and entry decisions

The 83 MLP one-lot trades entered between 16:00 and 17:00 earned +254.46 pips. The other 129 lost 245.57. Within that hour, 79 shorts earned +265.39 pips. During validation, the 82 shorts in the same hour lost 155.36. The analysis singled out the hour after observing the gain.

For gradient boosting, excluding March and April 2026 left 100 trades and −21.45 pips.

Logistic regression made 854 one-lot trades in validation and six in the economic test. Applying the validation entry rate to the shorter test period gives about 419 trades. In the test, only six of the 9,212 signals received with no position open offered positive estimated net value.

A separate analysis included **all admitted signals**, even when a position was open. The share with positive estimated net value fell from 14.594% in validation to 0.065% in the economic test. Changes in forecast probabilities accounted for the largest part of that decline (−13.619 percentage points) in a retrospective breakdown. This analysis cannot say how many trades the forecasts prevented, because each entry affects which later signals the strategy can act on.

These subgroup totals and the entry breakdown are descriptive. No intervals were estimated for them. See the [decline in logistic regression entries](trade-concentration.md#the-logistic-drop-from-854-entries-to-six), [MLP trades between 16:00 and 17:00](trade-concentration.md#the-mlp-between-1600-and-1700-utc) and [results excluding influential periods](trade-concentration.md#results-without-influential-periods).

### 7.3. Sensitivity to transaction costs

At one lot, the MLP earned 150.7000 pips measured at midpoints. The spread consumed 13.8000 pips and commissions a further 128.0033. The remaining 8.8967 pips left little room for extra costs.

| Extra round-trip cost per trade | Original 212 MLP trades, net pips | Trades when entries were reconsidered | Net pips after reconsidering entries |
|---|---:|---:|---:|
| None | +8.8967 | 212 | +8.8967 |
| 0.2 pips | −33.5033 | 75 | −191.4341 |
| 0.5 pips | −97.1033 | 42 | −179.7479 |
| 1.0 pip | −203.1033 | 26 | −143.3661 |

The fixed list isolates an arithmetic charge. In the second calculation, the strategy knew the higher cost before deciding whether to enter. Changes in the selected trades explain why the loss did not increase steadily. For gradient boosting, an extra pip left +14.88 pips on the original 271 trades and −78.75 on the 19 trades selected with the higher cost.

These hypothetical scenarios kept forecasts and barriers fixed. The study estimated no intervals for them. See [costs in the original simulations](cost-sensitivity.md#costs-in-the-original-simulations), [cost changes with trades held fixed](cost-sensitivity.md#fixed-trade-list) and [trading decisions under alternative costs](cost-sensitivity.md#replayed-simulations).

### 7.4. Comparison with simple trading rules

Three rules used the same one-lot execution and exit assumptions. Each opened a position whenever an eligible signal arrived and it was free to trade. The hourly rule could use any quarter-hour signal from 16:00 through 16:45.

| Rule | Trades | Net pips | Mean per trade | 95% interval for mean |
|---|---:|---:|---:|---:|
| Always buy | 855 | −1,366.47 | −1.5982 | [−2.5179, −0.5923] |
| Always sell | 855 | −187.57 | −0.2194 | [−1.2581, +0.7421] |
| Sell during the 16:00 hour | 142 | −93.24 | −0.6566 | [−2.9068, +1.4899] |

All three models finished ahead of always buying in total pips. Exposure differed considerably. The MLP held a position for 18.1% of open-market hours, compared with 78.1% for always buying. Trading less can improve a total when the rule loses money.

Only gradient boosting clearly beat always buying on mean pips per trade, by +2.6531 [0.5528, 4.6119]. The MLP difference was +1.6402 [−0.2512, +3.7771]. All comparisons with either selling rule remained inconclusive for both mean and total. The comparisons paired calendar weeks across strategies, since the individual trades took place at different times.

See [trading opportunities and exposure](simple-rules.md#opportunities-and-exposure), [uncertainty in mean returns](simple-rules.md#uncertainty-of-each-mean) and [comparisons with simple trading rules](simple-rules.md#models-against-rules).

### 7.5. Statistical power and detectable effects

How often would a test this size detect a genuine gain? The retrospective power study resampled the 26 observed weeks, centered returns at zero and added the same hypothetical gain to each trade. It simulated 4,000 studies per case. The results below use the 212 MLP one-lot trades and one-week blocks.

| Assumed true mean in net pips | Probability of passing the interval criterion | Probability of passing both criteria |
|---|---:|---:|
| +0.5 | 16.8% | 16.1% |
| +1.0 | 23.2% | 23.1% |
| +2.0 | 44.9% | 44.9% |

Simulation error was at most about 1.6 percentage points either way. Uncertainty about which weeks happened to be observed was larger. To pass the interval criterion with 80% probability in 26 weeks, the estimated effect was **3.28 pips per trade**. The simulation interval was 3.24 to 3.35 pips. Resampling the observed weeks gave a much wider sampling range of 1.59 to 4.00.

These probabilities are optimistic. With a true mean of zero, 11.7% of simulated studies passed the interval criterion [10.7%, 12.7%], compared with the nominal 2.5% for the positive end of a two-sided 95% test. One unusually poor week accounted for nearly half the estimated variance. When the analysis [removed that week's trades](economic-power.md#why-false-positives-matter) and recentered the returns at zero, the false positive rate fell to 7.5%. The week explained only part of the excess.

For a one-pip effect, [interpolation on a logarithmic scale](economic-power.md#how-to-reproduce) between simulated study lengths gave an estimate of 320 weeks for 80% power on the interval criterion alone. The sampling range was 75 to 476 weeks.

With the observed distribution of returns and the same gain added to every trade, removing the best 5% cost about 1.3 pips per remaining trade in large samples. Under those assumptions, neither a half-pip nor a one-pip gain reached 80% power for both criteria together. These projections assume that market conditions and trading frequency continue to resemble the same six months. The logistic series had too few active weeks for a power estimate.

See [false positives](economic-power.md#precision-of-the-mean), [detectable effects](economic-power.md#minimum-detectable-effects), [power estimates](economic-power.md#power-for-the-target-effects) and [estimated sample requirements](economic-power.md#how-much-data-would-be-needed).

## 8. Discussion and limitations

### 8.1. Interpretation of the findings

The strongest predictive finding concerns the occurrence of a barrier touch. Nearly half the predictive signals expired. A forecast that recognizes periods when expiry is likely can reduce its error substantially. A trading decision also needs a difference between the two directions large enough to cover costs. The term *d* × (U − L) in section 4.1 shows why better estimates of total movement need not produce profitable trades.

The choice of benchmark changes the interpretation. Session flags helped all three models on the predictive test. A simpler division of the day into fixed bands achieved a lower observed error than any candidate. The experiment leaves open whether recent prices would help a model that already knew those same time bands.

### 8.2. Statistical limitations

The four-hour windows of forecasts issued 15 minutes apart overlap for three hours and 45 minutes. The signal count therefore overstates the number of independent price movements. Weekly resampling preserves some local dependence. The [economic dependence check](economic-power.md#does-one-block-predict-the-next) found no clear correlation between successive blocks, but 26 weeks provide little evidence about weak dependence.

The [power study](#75-statistical-power-and-detectable-effects) suggests that the nominal 95% interval for the MLP at one lot can be too narrow. When the simulated mean was zero, the lower limit exceeded zero in 11.7% of studies, well above the expected 2.5%. This finding concerns the 26-week simulation. It does not give a corrected interval for the observed mean. The original interval already included zero, and the strategy also failed the separate check on the largest gains.

Validation served both to choose configurations and to describe their performance. Its scores may be optimistic. The follow-ups also reused the test periods for many comparisons, some suggested by striking dates or hours. An interval containing zero leaves the direction of a difference unresolved. The experiment defined no margin for claiming equivalence.

### 8.3. Market data and execution assumptions

The study combined observed spreads from a UK demo feed with commission assumptions for an Italian retail Razor MT5 account in euros. There was no direct comparison with live quotes. The first available quote determined simulated execution with no extra order delay. The study did not measure latency effects, slippage or partial fills. Fixed-lot pips describe the trading rule at a common volume. Applying them to a €1,000 balance would ignore the account's margin and sizing constraints.

### 8.4. Information availability at signal time

The historical reconstruction used later information in some eligibility decisions. Two examples limit what the study can claim about real-time execution.

- **4 June 2025, 21:30.** A replay using only the preceding ticks admitted the signal. The complete archive revealed a gap and excluded it. The outcome would have been indeterminate, so the signal would not have contributed to the Brier score. The effect on validation trades was not measured.
- **24 and 31 December 2025.** The historical calendar used the last observed quotes to define when trading hours became uncertain. A read-only audit removed just those two exceptions. It found 16 additional signals, 15 with indeterminate outcomes and one observable lower touch. The predictive sample would have increased from 9,368 to 9,369. With unchanged predictions on the shared signals, one extra outcome could not reverse the ranking. The effect on retraining for the economic test remains unknown.

The report retains the original samples. The replay reused the historical calendar, so agreement with that replay cannot establish that all exclusions were knowable in real time.

See the [signal replay checks](../adr/0012-riproduzione-al-segnale.md#decisioni), [calendar exceptions in the predictive test](../adr/0016-classifica-del-test-predittivo.md#decisioni) and the [recorded calendar entries](../../config/calendar_exceptions.csv). The alternative counts come from the private closing audit described in section 9.3.

### 8.5. Generalizability of the results

The evidence covers one currency pair, one broker feed and about six months of economic evaluation. The six simulated series share the same prices. Changing seeds, removing inputs or isolating one hour cannot establish performance under different market conditions. A strategy chosen from these findings would need a separate evaluation on previously unseen data after 28 July 2026.

## 9. Research methodology, verification and use of AI

### 9.1. Research design and human decision-making

The author set the research objectives, developed the experimental plan through discussion with AI assistants and decided which proposals to accept. The author reviewed the logic of the proposed methods and sought further explanations when a choice was unclear. The [specification](../primo-esperimento.md) and [decision records](../adr/) document the rules that governed selection and evaluation.

### 9.2. AI-assisted development and review

The author delegated implementation, test development and technical review to AI agents. The author did not personally read or independently verify the generated code and could not assess every implementation detail. AI agents also assisted with the follow-up analyses and the preparation of this report. The verification evidence below describes the checks performed on the project. It does not establish independent human review of the software.

### 9.3. Verification procedures

The [recorded reconciliation](../adr/0026-chiusura-della-specifica-madre.md#risultati) covered 33 stages, S0 through S32. Some stages checked counts or examples specified independently of the implementation. Others matched scores and simulation results to [values saved from earlier runs](../../tests/expected_issue2.json). A match can reproduce an error shared by both runs. The final stage summarized the ranking and economic decision.

A [signal-time replay](validation-test-gap.md#what-the-checks-establish) examined 57 distinct validation instants, 22 predictive-test instants and 13 economic-test instants selected around events such as clock changes, reopenings and gaps. It found the June case in section 8.4 and no differences on the two test samples. Neither test period contained a signal excluded for a missing 15-minute price, so those samples did not exercise the June exclusion rule.

The private closing audit of 26 December 2026 examined revision `04c6a10fd3d0eb2742bf60fba630537fc150627a` in read-only mode. It matched the file inventory and hashes of 1,252 source files and 80 normalized files to the manifest. Across 168,564 decisions, all 6,490 validation trades and 966 economic trades matched their entry signals. The stored quarter assignments agreed with the original boundaries. Among admitted signals, the audit found no first quote with multiple ticks in the same millisecond and no immediate barrier touch.

These were targeted checks of the archived experiment. The audit did not repeat the full test suite or all 33 stages. The audit counts and the calendar sensitivity check are private observations, separate from the versioned study tables.

### 9.4. Data availability and reproducibility

The repository contains the protocol, [glossary](../GLOSSARY.md), decision records, [software dependencies](../../pyproject.toml), analysis procedures and aggregate results. The original tick data, broker bars, per-signal archives and training cache are private. Reproducing the numerical results requires access to the original data. The repository alone cannot regenerate them.

The [research register](research-plan.md#where-to-find-the-original-evidence) identifies the original procedures. Each follow-up report linked in sections 6 and 7 records the revision, input sample and procedure used for its measurements. This report summarizes those measurements without retraining models or running new trading experiments.

## 10. Conclusions

The MLP ranked first among the three selected candidates. All three improved on overall historical frequencies. Time bands alone gave the lowest observed Brier score, but the retrospective 95% interval for the difference from the MLP included zero. The follow-up evidence supports a gain over overall history in predicting whether a barrier would be reached. It provides no clear evidence of a directional gain over equal chances once a touch occurred.

During validation, the MLP had the lowest prediction error among the three candidates and the largest average one-lot loss. Its €1,000 account ended at €125.48. Validation also served to tune the models, so these results are descriptive.

In the subsequent economic test, the MLP's one-lot strategy failed both prespecified criteria. A fresh €1,000 account gained €21.11, a result that depended on the volumes assigned to its trades. The study did not establish a profitable strategy after costs. With 26 economic weeks and substantial variation in returns, it also could not reliably exclude modest gains.

## Appendices

### A. Sample selection and training

The table counts each exclusion once by its primary reason. The common sample retained the four-hour history requirement even for base models that did not use trend inputs.

| Period | Grid | Calendar | Missing four-hour trend | Missing 15-minute prices | Admitted |
|---|---:|---:|---:|---:|---:|
| Validation | 20,348 | 176 | 1,324 | 4 | 18,844 |
| Predictive test | 10,208 | 172 | 668 | 0 | 9,368 |
| Economic test | 9,906 | 0 | 656 | 0 | 9,250 |

| Training cutoff | Base training examples | Outcomes still pending | Subsequent evaluation signals |
|---|---:|---:|---:|
| 1 Aug 2024 | 23,649 | 10 | 4,810 |
| 1 Nov 2024 | 28,459 | 10 | 4,636 |
| 1 Feb 2025 | 33,105 | 0 | 4,602 |
| 1 May 2025 | 37,697 | 10 | 4,796 |
| 1 Aug 2025 | 42,503 | 10 | 9,368 |
| 1 Feb 2026 | 51,881 | 0 | 9,250 |

The last eligible signal occurred at 16:45 on 28 July 2026. A full four-hour window had to fit within the archive. See the [sample counts](predictive-comparisons.md#how-to-reproduce) and the keys `reconciliation`, `training`, `predictive_signals` and `economic_signals` in the [recorded results](../../tests/expected_issue2.json).

### B. Model selection and uncertainty

| Family | Selected base configuration | Validation Brier | Base minus trend, 95% interval |
|---|---|---:|---:|
| MLP | 8 hidden units, 25 epochs | 0.57974 | +0.00437 [−0.00037, +0.00988] |
| Gradient boosting | Depth 2, 50 iterations | 0.58594 | +0.00285 [−0.00053, +0.00639] |
| Logistic regression | L2 penalty, C = 0.1 | 0.58262 | −0.00043 [−0.00156, +0.00061] |

All three intervals included zero. The [configuration search](input-contributions.md#grid-boundaries) placed four of the five selected parameters at the simplest end of their grids. The study cannot identify the optimum beyond those grids.

The [trend comparisons](predictive-comparisons.md#why-validation-kept-the-base-versions) used the same validation signals for both versions. During training, the trend variants excluded [124 examples without a daily trend](../adr/0002-indicatori-e-fascia-oraria.md#decisioni) that the base variants retained. The [selected trend configurations](../../config/predictive_models.json) used depth 3 instead of 2 for gradient boosting and 10 epochs instead of 25 for the MLP. Logistic regression retained C = 0.1.

The protocol chose block length separately for prediction and trading. It compared the largest absolute correlation between adjacent block contributions with the 95th percentile from 10,000 random reorderings within validation quarters. Both checks retained one week.

Weeks began on Sunday at 00:00 UTC. Blocks respected validation quarter boundaries and retained partial weeks. Forecasts belonged to the week of the signal and trades to the week of entry. The predictive and economic tests contained 27 and 26 weekly blocks respectively. Each interval used a fresh random generator with seed 42. The limits were the 2.5th and 97.5th percentiles of defined draws. Each economic draw divided total known pips by the number of known trades in the sampled blocks, including repeated blocks. Empty weeks remained eligible for sampling.

See the [original interval rules](../primo-esperimento.md#intervalli-di-confidenza-e-criteri-economici) and [retrospective comparison rules](../adr/0027-confronti-predittivi-retrospettivi.md#decisioni).

### C. Economic results for all six simulations

These tables cover the economic test from 1 February to 28 July 2026. [Section 5.1](#51-trading-results-during-validation) gives the separate validation results. All entries had known results. Means and totals below are in net pips. The final column shows the total after removing the best 5%, calculated retrospectively for every series except the primary MLP one-lot series.

| Simulation | Trades | Mean | 95% interval | Total | Removed | Remaining total |
|---|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 212 | +0.0420 | [−2.3693, +2.4965] | +8.8967 | 11 | −265.4051 |
| Boosting, one lot | 271 | +1.0549 | [−1.4238, +3.2939] | +285.8843 | 14 | −73.2055 |
| Logistic, one lot | 6 | −7.3694 | [−18.5087, +7.6990] | −44.2162 | 1 | −69.7132 |
| MLP, account | 206 | −0.1770 | [−2.7543, +2.4058] | −36.4559 | 11 | −308.1956 |
| Boosting, account | 266 | +0.9474 | [−1.4726, +3.1105] | +252.0041 | 14 | −107.8613 |
| Logistic, account | 5 | −3.6513 | [−18.5184, +7.7221] | −18.2565 | 1 | −43.7767 |

Both logistic series traded in only four weeks. For each, 145 of 10,000 weekly draws contained no trades and left the mean undefined. All draws were defined for the other four series.

| Family | One-lot drawdown in pips | Account drawdown in euros | Account drawdown in percent | Final account balance |
|---|---:|---:|---:|---:|
| MLP | 376.91 | €180.50 | 17.70% | €1,021.11 |
| Gradient boosting | 202.84 | €76.98 | 7.19% | €1,113.39 |
| Logistic regression | 74.70 | €22.53 | 2.24% | €985.80 |

Drawdown measures the largest decline from a prior peak, including the liquidation value of open positions. The largest euro and percentage declines can occur at different times, as they did for gradient boosting. No intervals were estimated for drawdown, account balances or the totals after removing trades.

See the [results and uncertainty estimates for all six simulations](economic-robustness.md#the-six-series) and the [original economic test results](../adr/0019-test-economico-indipendente.md#risultati).
