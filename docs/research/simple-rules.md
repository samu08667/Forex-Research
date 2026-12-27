# Model strategies against simple trading rules

Results for issue `#65` (RES-05d), 26 December 2026. This page follows up observation 4 of the [December review](../analisi-dati-test-2026-12-11.md) and the [trade concentration report](trade-concentration.md#the-mlp-between-1600-and-1700-utc). It compares the three one-lot model strategies with three fixed rules on the same economic period.

- **All three rules lost money.** Always buying lost 1,366.47 pips, always selling lost 187.57, and selling between 16:00 and 16:59 UTC lost 93.24.
- **The only conclusive differences are against always long.** All three models have a higher total, with intervals entirely above zero. For the mean per trade, only the gradient boosting interval is entirely above zero. The MLP mean is also higher than the rule's, but its interval includes zero. The logistic regression mean is lower, also with an interval that includes zero. These readings hold with blocks of one, two and four weeks.
- **Against the two selling rules, every comparison is inconclusive.** The intervals include zero for the mean and for the total. This does not show that the strategies are equivalent.
- **Selling at every opportunity in the 16:00 hour did not reproduce the MLP result.** The MLP shorts entered in that hour earned 265.39 pips over 79 trades. The rule lost 93.24 over 142. This does not show that the MLP has skill, for the reasons given [below](#the-1600-hour).
- **A higher total can simply mean fewer trades.** Logistic regression has a higher total than always long after only six trades, and its mean per trade was lower.

This analysis is retrospective and exploratory. The period had already been inspected, and the 16:00 hour was chosen because it had done well on these same data. No model was trained. The [original decision](economic-robustness.md#original-decision) still rests on the MLP at one lot, and neither it nor the model ranking changes. No economic criterion is applied to the rules. Everything here is an offline historical simulation.

## The three rules

A rule has a fixed direction and uses no forecast. An **eligible signal** is an admitted signal on which the rule may open a trade.

| Rule | Direction | Eligible signals |
|---|---|---|
| Always long | Buy | Every admitted signal |
| Always short | Sell | Every admitted signal |
| Short 16:00-16:59 | Sell | Admitted signals at 16:00, 16:15, 16:30 and 16:45 UTC |

The rules, the comparisons and the block lengths were fixed in the plan at commit `6569d55`, before any rule was run on the real data. No other hour was tried.

- **No open position:** the rule enters at the first eligible signal.
- **Position already open:** the signal is lost and is not recovered later.
- **Exit within the hour:** the hour rule can enter again at the next eligible signal, so it can enter up to four times a day.
- **Missing 16:00 signal:** the next signal of the hour takes its place. The 16:00 signal was never missing on the 127 days with signals in that hour, so only synthetic tests cover this case.

The time is that of the signal, not of the entry. It is known when the decision is made.

### Exactly 16:00 was not calculated

A stricter rule would use only the 16:00 signal. It would enter at most once a day and never enter again after an exit. It would therefore skip the entries at 16:15, 16:30 and 16:45, and its result could differ from the one on this page.

That variant was not calculated. The project owner decided this before seeing any result. The whole hour is also the interval in which the MLP concentration had been measured.

### What is the same, and what is not

Rules and models use the same 9,250 admitted signals, period, ticks and first available quote. They also share the one-position limit, the barriers, the four-hour expiry, the spread and the commissions ([ADR 0007](../adr/0007-vita-di-un-trade-a-un-lotto.md)). Each series starts with no open position, and nothing carries over from validation.

**The only difference is who chooses the direction.** A model enters only when one direction has a positive expected net value. A rule always takes its side at an eligible signal when no position is open. In the code the rule gives its side a probability of 1. The expected values that follow are artificial, so they are not reported.

## Opportunities and exposure

| Series | Eligible signals | Position open | Flat | No positive value | Expired | Skipped | Entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 9,250 | 38 | 9,212 | 9,206 | 0 | 0 | 6 |
| Gradient boosting | 9,250 | 2,504 | 6,746 | 6,475 | 0 | 0 | 271 |
| MLP | 9,250 | 1,095 | 8,155 | 7,943 | 0 | 0 | 212 |
| Always long | 9,250 | 8,395 | 855 | 0 | 0 | 0 | 855 |
| Always short | 9,250 | 8,395 | 855 | 0 | 0 | 0 | 855 |
| Short 16:00-16:59 | 508 | 366 | 142 | 0 | 0 | 0 | 142 |

For the models every admitted signal is eligible. "Position open" is eligible signals minus flat ones. "Flat" counts the eligible signals that arrive with no open position, and the four columns after it split that count. No entry expired or was skipped, so every rule opportunity became a trade.

The hour rule entered 142 times in 127 days with signals, so at least 15 of its entries came after an earlier entry on the same day.

| Series | Entries | Hours in market | Share of open-market hours | Mean hours per entry |
|---|---:|---:|---:|---:|
| Logistic regression | 6 | 12.2 | 0.4% | 2.0 |
| Gradient boosting | 271 | 760.7 | 25.0% | 2.8 |
| MLP | 212 | 550.1 | 18.1% | 2.6 |
| Always long | 855 | 2,376.2 | 78.1% | 2.8 |
| Always short | 855 | 2,376.2 | 78.1% | 2.8 |
| Short 16:00-16:59 | 142 | 416.0 | 13.7% | 2.9 |

"Hours in market" are the hours with an open position. They count only ordinary market sessions inside the period, 3,043.8 hours in all. Exceptional closures are not subtracted, and the total is the same for every series. A trade with an unknown exit would count until its position is considered closed.

**Exposure is very different.** Always long and always short held a position for 78.1% of the open-market hours, logistic regression for 0.4%. The mean time per trade is closer, between 2.0 and 2.9 hours. The gap comes mainly from the number of trades.

## Results

| Series | Entries | Known | Unknown | Active weeks | Mean net pips | Total net pips | Maximum drawdown | Recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 6 | 6 | 0 | 4 | −7.3694 | −44.2162 | 74.7030 | No |
| Gradient boosting | 271 | 271 | 0 | 25 | +1.0549 | +285.8843 | 202.8355 | Yes |
| MLP | 212 | 212 | 0 | 26 | +0.0420 | +8.8967 | 376.9084 | No |
| Always long | 855 | 855 | 0 | 26 | −1.5982 | −1,366.4730 | 1,464.0131 | No |
| Always short | 855 | 855 | 0 | 26 | −0.2194 | −187.5730 | 569.2946 | No |
| Short 16:00-16:59 | 142 | 142 | 0 | 26 | −0.6566 | −93.2351 | 329.9871 | No |

Results and drawdowns are in pips. Every trade has a known result. An unknown result would still count as an entry and keep the position busy, but it would stay out of the means and make the total of its series unknown. An active week has at least one trade with a known result, out of 26. The drawdown has no uncovered stretches in any series.

Gradient boosting has the highest total and is the only series that recovered from its maximum drawdown. The interval for its mean still [includes zero](#uncertainty-of-each-mean). The [trade concentration report](trade-concentration.md) shows that March and April earned that total. The MLP ended close to zero.

### By month

Entries by month of entry:

| Month | Logistic regression | Gradient boosting | MLP | Always long | Always short | Short 16:00-16:59 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02 | 0 | 52 | 25 | 117 | 117 | 24 |
| 2026-03 | 3 | 104 | 69 | 185 | 185 | 28 |
| 2026-04 | 2 | 67 | 41 | 131 | 131 | 22 |
| 2026-05 | 1 | 22 | 31 | 138 | 138 | 21 |
| 2026-06 | 0 | 13 | 21 | 159 | 159 | 25 |
| 2026-07 | 0 | 13 | 25 | 125 | 125 | 22 |

Net pips:

| Month | Logistic regression | Gradient boosting | MLP | Always long | Always short | Short 16:00-16:59 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02 | 0.0000 | −18.7862 | +33.9195 | −72.9395 | −146.9395 | −73.5606 |
| 2026-03 | −41.1056 | +128.2281 | −305.6077 | −482.6094 | +169.8906 | −244.1355 |
| 2026-04 | +15.3981 | +179.1013 | +92.3052 | +0.2553 | −272.5447 | +92.8217 |
| 2026-05 | N/S | −4.7772 | +95.9666 | −238.9914 | −1.8914 | +7.0473 |
| 2026-06 | 0.0000 | +25.7450 | +87.6556 | −356.5943 | +80.4057 | +74.4480 |
| 2026-07 | 0.0000 | −23.6268 | +4.6576 | −215.5937 | −16.4937 | +50.1441 |

Mean net pips per trade:

| Month | Logistic regression | Gradient boosting | MLP | Always long | Always short | Short 16:00-16:59 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-02 | Undefined | −0.3613 | +1.3568 | −0.6234 | −1.2559 | −3.0650 |
| 2026-03 | −13.7019 | +1.2330 | −4.4291 | −2.6087 | +0.9183 | −8.7191 |
| 2026-04 | +7.6990 | +2.6732 | +2.2513 | +0.0019 | −2.0805 | +4.2192 |
| 2026-05 | N/S | −0.2171 | +3.0957 | −1.7318 | −0.0137 | +0.3356 |
| 2026-06 | Undefined | +1.9804 | +4.1741 | −2.2427 | +0.5057 | +2.9779 |
| 2026-07 | Undefined | −1.8174 | +0.1863 | −1.7247 | −0.1319 | +2.2793 |

"N/S" means not shown. It marks a month with a single known trade, because its total and mean would be the result of that one trade. The value can still be found by subtracting the other months from the series total. The mark only prevents a single trade from being read as a monthly result. The mean is undefined without trades.

**March decides the result of the hour rule.** It lost 244.14 pips in that month and earned 150.90 in the other five together. The month was singled out after seeing the table, so this describes the loss and does not correct it. The MLP also had its worst month in March.

### Uncertainty of each mean

| Series | Mean | 1 week | 2 weeks | 4 weeks | Undefined draws |
|---|---:|---:|---:|---:|---:|
| Logistic regression | −7.3694 | [−18.5087, 7.6990] | [−18.5080, 4.7877] | [−18.5087, 7.6990] | 145, 91, 196 |
| Gradient boosting | +1.0549 | [−1.4238, 3.2939] | [−0.6712, 2.3732] | [−0.9295, 2.5161] | 0 |
| MLP | +0.0420 | [−2.3693, 2.4965] | [−2.3968, 2.7911] | [−2.9378, 3.3910] | 0 |
| Always long | −1.5982 | [−2.5179, −0.5923] | [−2.5993, −0.5435] | [−2.3978, −0.6463] | 0 |
| Always short | −0.2194 | [−1.2581, 0.7421] | [−1.3509, 0.8643] | [−1.2619, 0.6485] | 0 |
| Short 16:00-16:59 | −0.6566 | [−2.9068, 1.4899] | [−3.1526, 1.8686] | [−3.7750, 2.1770] | 0 |

These are 95% intervals. Undefined draws are listed for blocks of one, two and four weeks where there are any. **Always long is the only series whose interval excludes zero**, and it lies below zero at all three lengths. The intervals of the other five include zero.

## Models against rules

Each difference is model minus rule. Trades are not paired: a model trade and a rule trade can start at different signals and need not correspond. What the two series share is the calendar. Each draw picks the same weeks for both, and the difference is taken draw by draw.

The two quantities answer different questions:

- **The mean per trade** ignores how many trades were made.
- **The total** depends on the number of trades. When a rule loses on average, a series that trades less tends to finish ahead of it.

Neither one adjusts for risk or for time in the market.

### Mean net pips per trade

| Model | Rule | Difference | 95% interval, 1 week | Reading |
|---|---|---:|---|---|
| Logistic regression | Always long | −5.7712 | [−17.2892, 8.4250] | Inconclusive |
| Logistic regression | Always short | −7.1500 | [−18.6756, 7.5987] | Inconclusive |
| Logistic regression | Short 16:00-16:59 | −6.7128 | [−18.7617, 6.5150] | Inconclusive |
| Gradient boosting | Always long | +2.6531 | [0.5528, 4.6119] | Model higher |
| Gradient boosting | Always short | +1.2743 | [−1.7552, 4.2014] | Inconclusive |
| Gradient boosting | Short 16:00-16:59 | +1.7115 | [−1.6209, 4.7452] | Inconclusive |
| MLP | Always long | +1.6402 | [−0.2512, 3.7771] | Inconclusive |
| MLP | Always short | +0.2613 | [−2.8971, 3.3964] | Inconclusive |
| MLP | Short 16:00-16:59 | +0.6986 | [−1.3454, 2.9629] | Inconclusive |

### Total net pips

| Model | Rule | Difference | 95% interval, 1 week | Reading |
|---|---|---:|---|---|
| Logistic regression | Always long | +1,322.2568 | [456.1963, 2,209.6176] | Model higher |
| Logistic regression | Always short | +143.3568 | [−741.1752, 1,015.5248] | Inconclusive |
| Logistic regression | Short 16:00-16:59 | +49.0189 | [−244.3803, 375.8097] | Inconclusive |
| Gradient boosting | Always long | +1,652.3572 | [899.9367, 2,490.5571] | Model higher |
| Gradient boosting | Always short | +473.4572 | [−792.6988, 1,860.5992] | Inconclusive |
| Gradient boosting | Short 16:00-16:59 | +379.1193 | [−323.4392, 1,162.5439] | Inconclusive |
| MLP | Always long | +1,375.3697 | [695.5418, 2,043.9411] | Model higher |
| MLP | Always short | +196.4697 | [−1,118.3578, 1,406.1328] | Inconclusive |
| MLP | Short 16:00-16:59 | +102.1318 | [−334.5328, 520.6855] | Inconclusive |

"Model higher" means that the whole interval is above zero. "Inconclusive" means that it includes zero.

**Only gradient boosting against always long reads "Model higher" for both the mean and the total.** For the other two models, only the total is conclusive. The MLP mean is higher by 1.64 pips, but its interval includes zero. Part of their lead in the total comes from trading less while the rule was losing. Logistic regression shows it best: its total is higher by 1,322.26 pips after six trades, while its mean per trade was lower by 5.77 pips, with an inconclusive interval.

**The logistic comparisons say little.** Six trades in four weeks cannot describe a strategy. With one-week blocks, 145 of the 10,000 draws contain none of its trades and leave the mean undefined. With two-week and four-week blocks there are 91 and 196. No other comparison has undefined draws.

### Other block lengths

One week is the reference length. **No reading changes with two-week or four-week blocks**, for the mean or for the total. The intervals are:

| Model | Rule | Mean, 2 weeks | Mean, 4 weeks | Total, 2 weeks | Total, 4 weeks |
|---|---|---|---|---|---|
| Logistic regression | Always long | [−16.8178, 5.6469] | [−16.9225, 8.7909] | [428.3084, 2,361.1948] | [526.9790, 2,158.3695] |
| Logistic regression | Always short | [−19.0995, 6.4195] | [−18.4610, 8.8062] | [−878.6530, 1,083.8360] | [−734.7160, 1,027.3060] |
| Logistic regression | Short 16:00-16:59 | [−19.3796, 5.5670] | [−19.7907, 7.2999] | [−292.1533, 403.4437] | [−288.9869, 464.3745] |
| Gradient boosting | Always long | [0.7476, 4.2592] | [0.7121, 3.7171] | [713.1029, 2,771.0704] | [907.4960, 2,619.0180] |
| Gradient boosting | Always short | [−0.7247, 3.1562] | [−0.8289, 3.5817] | [−610.3310, 1,612.3456] | [−430.0203, 1,708.6859] |
| Gradient boosting | Short 16:00-16:59 | [−1.1586, 4.2581] | [−2.1770, 5.0587] | [−164.0205, 968.2900] | [−298.5434, 1,156.4899] |
| MLP | Always long | [−0.2833, 4.1179] | [−0.7802, 4.9208] | [609.7859, 2,128.0843] | [763.5060, 2,058.4580] |
| MLP | Always short | [−2.9969, 3.6405] | [−3.3650, 3.9634] | [−1,283.8563, 1,479.8741] | [−1,353.8516, 1,458.8895] |
| MLP | Short 16:00-16:59 | [−0.8482, 2.4378] | [−0.9093, 2.6936] | [−255.8833, 446.7979] | [−323.3656, 490.0673] |

There are 26 blocks of one week, 13 of two weeks and seven of four weeks. Intervals from seven blocks are rough.

The nine comparisons are not corrected for multiple comparisons ([ADR 0027](../adr/0027-confronti-predittivi-retrospettivi.md)). They also share the same prices and reuse the same six series, so they are not nine independent pieces of evidence.

## The 16:00 hour

| Series | Trades | Net pips | Mean net pips |
|---|---:|---:|---:|
| MLP, shorts entered from 16:00 to 17:00 | 79 | +265.3874 | +3.3593 |
| Short 16:00-16:59 | 142 | −93.2351 | −0.6566 |

The first row comes from the [trade concentration report](trade-concentration.md#the-mlp-between-1600-and-1700-utc). The December review suspected that the MLP was close to a fixed rule of selling at the end of the European session. In this period, selling at every opportunity in that hour did not earn what the MLP shorts earned.

**This is not evidence that the MLP chose its trades well:**

- The MLP row selects trades by the time of entry, while the rule selects by the time of the signal.
- The two groups enter at different signals. The MLP may already hold a position when the hour begins, and the two can enter again at different times.
- The 79 shorts were singled out after seeing that they had earned money. In validation the MLP shorts of the same hour lost 155.36 pips.
- The comparison made here uses the whole MLP series, not those 79 trades. Its interval includes zero, for the mean and for the total.

**The rule's own result is exploratory too.** The hour was picked after seeing its outcome on these data. A gain would not have been evidence for the future, and the loss does not show that the hour is bad.

## Always long against always short

| Long entries | Short entries | Same signal | Same exit |
|---:|---:|---:|---:|
| 855 | 855 | 855 | 855 |

| Both rules together | Pips |
|---|---:|
| Mid-price movement | 0.0000 |
| Spread | −521.9000 |
| Commissions | −1,032.1459 |
| Net result | −1,554.0459 |

The two rules entered at the same 855 signals and left at the same times. That alone does not make the price movements cancel. When several quotes share a millisecond, each direction takes its own less favorable quote, and the two mid prices can differ. The breakdown measures this: **the combined mid-price movement is zero, so the whole combined loss is spread and commissions.** No swap was charged, because a trade held through a rollover would have an unknown result and there were none.

The costs are about 0.91 pips per trade, or 1,554.0459 divided by 1,710 trades: 0.31 of spread and 0.60 of commissions. Since the movements add up to zero and the costs do not, the two totals add up to a loss, and at least one of the rules had to lose. Here both did.

Always short lost less than always long, since prices on balance moved against the longs in these trades. This describes one period and is no reason to prefer selling.

## Comparison with earlier figures

| Figure | Earlier report | This page |
|---|---:|---:|
| Logistic regression, trades and total | 6 and −44.2162 | 6 and −44.2162 |
| Gradient boosting, trades and total | 271 and +285.8843 | 271 and +285.8843 |
| MLP, trades and total | 212 and +8.8967 | 212 and +8.8967 |
| Logistic regression, flat signals | 9,212 | 9,212 |
| Gradient boosting, flat signals | 6,746 | 6,746 |
| MLP, flat signals | 8,155 | 8,155 |
| Logistic regression, interval for the mean | [−18.5087, 7.6990] | [−18.5087, 7.6990] |
| Gradient boosting, interval for the mean | [−1.4238, 3.2939] | [−1.4238, 3.2939] |
| MLP, interval for the mean | [−2.3693, 2.4965] | [−2.3693, 2.4965] |
| Logistic regression, maximum drawdown | 74.7030 | 74.7030 |
| Gradient boosting, maximum drawdown | 202.8355 | 202.8355 |
| MLP, maximum drawdown | 376.9084 | 376.9084 |

There are no discrepancies. The earlier figures come from the [economic robustness](economic-robustness.md) and [trade concentration](trade-concentration.md) reports.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `89f314f2acd111aa24f5a36c594f26d665cd59d6` |
| Command | `uv run python scripts/rule_comparison.py`. It writes aggregates to the ignored `artifacts/issue65/results.md` |
| Sample | EUR/USD, 1 February to 28 July 2026, 9,250 admitted signals, the same for every series. Exact replication requires lawful access to the data |
| Exclusions | A signal without an entry is not a trade. An unknown result would count as an entry, make the total of its series unknown and stay out of means and intervals. There were none |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42, calendar blocks of one, two and four weeks. In a draw without trades the mean is undefined and the total is zero |
| Measurements for the plan | `uv run python docs/superpowers/plans/2026-12-25-issue-65-misure.py` at commit `b37f9b3`. It gives the 508 signals of the hour, the 127 days with all four of them and the number of blocks. It runs no rule |

The script stops without writing if any of its checks fails.

**Checks that could fail on wrong results:**

- Stages S23 to S26 compare the original simulations with the results recorded in `tests/expected_issue2.json`.
- The model trades are simulated again with the function used for the rules, and every column must equal the original.
- The three models must have the same signals and the same mean at expiry, and market sessions must not overlap.
- Each rule must take its side at every eligible signal without an open position, and never enter at another signal.
- For always long and always short, the mid-price movement, spread and commissions of every trade must give its net result, and no half-spread can be negative.

**Check that succeeds by construction:** each curve ends at the sum of the known pips. It only protects against programming errors.

## Limitations

- The economic test is one period of about six months, on one currency pair and one broker feed.
- The 16:00 hour was chosen on these same data. An independent check needs data after 28 July 2026.
- The six series share the same prices and can hold positions at the same time, so they are not independent.
- Exposure differs widely, and neither the mean nor the total adjusts for risk.
- An interval that includes zero leaves a comparison open. The [economic power report](economic-power.md) estimates how large an advantage of a single model the sample could detect. It does not cover these comparisons.
- The rules were run only at one lot and only on the economic period, not on the 1,000 EUR account or in validation.
- No signal was missing at 16:00 and no result was unknown, so only synthetic tests cover those cases for the rules.
- Spreads come from a demo feed, and commissions follow the assumptions of the original experiment.

## Acceptance criteria

| Id | Request | Evidence |
|---|---|---|
| 65.1 | Three one-lot model strategies against three fixed rules on the same dates | [Results](#results), [Models against rules](#models-against-rules) |
| 65.2 | ADRs 0007 and 0019, observation 4 | [What is the same, and what is not](#what-is-the-same-and-what-is-not), [The 16:00 hour](#the-1600-hour), stages S23 to S26 in [How to reproduce](#how-to-reproduce) |
| 65.3 | Eligible signals and entries specified before the results | [The three rules](#the-three-rules), plan at commit `6569d55` |
| 65.4 | Exactly 16:00 kept apart from the whole hour | [Exactly 16:00 was not calculated](#exactly-1600-was-not-calculated). The variant is described but was not run, by the owner's decision |
| 65.5 | Missing signal and open position defined; no tuning on outcomes | [The three rules](#the-three-rules) |
| 65.6 | Same boundaries, quotes, position limit, barriers, expiry and costs; differences documented; only information known at the decision | [What is the same, and what is not](#what-is-the-same-and-what-is-not) |
| 65.7 | Synthetic cases for missing signals, busy positions, expiry, opposing sides and costs | `tests/test_simple_rules.py` |
| 65.8 | Original model trades reproduced before the comparison | [Comparison with earlier figures](#comparison-with-earlier-figures), checks in [How to reproduce](#how-to-reproduce) |
| 65.9 | Opportunities, entries, known and unknown results, time in market, means, totals and drawdowns | [Opportunities and exposure](#opportunities-and-exposure), [Results](#results) |
| 65.10 | Common calendar periods, uncertainty from aligned blocks | [By month](#by-month), [Models against rules](#models-against-rules), [Other block lengths](#other-block-lengths) |
| 65.11 | Unequal exposure explained, unrelated trades not paired | [Opportunities and exposure](#opportunities-and-exposure), [Models against rules](#models-against-rules) |
| 65.12 | 16:00 comparison exploratory, decision and ranking unchanged, offline simulation only | Introduction, [The 16:00 hour](#the-1600-hour) |
| 65.13 | Plan reviewed first, existing sample, original rules preserved | The plan was reviewed before implementation. No configuration, expected value or reconciliation stage was changed. Stages S23 to S26 pass; the full S0 to S32 run is part of 65.16 |
| 65.14 | Synthetic tests, versioned analysis, explained discrepancies | `tests/test_simple_rules.py`, `tests/test_rule_comparison.py`, `tests/test_rule_comparison_tables.py`, `tests/test_rule_comparison_script.py`, [Comparison with earlier figures](#comparison-with-earlier-figures), [How to reproduce](#how-to-reproduce) |
| 65.15 | Findings in English, exploratory, private data kept private | This page contains aggregates only |
| 65.16 | Repository closure checks | `powershell -File scripts/verifica_chiusura.ps1`, which includes stages S0 to S32, runs after the final review. Its result is in the closing comment of issue `#65` |
