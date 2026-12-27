# Sensitivity to trading costs and execution assumptions

Results for issue `#64` (RES-05c), 25 December 2026. This page answers observation 12 of the [December review](../analisi-dati-test-2026-12-11.md) and checks the cost figures in [section 5 of the research plan](research-plan.md#5-economic-robustness). It follows the [economic robustness report](economic-robustness.md) and the [trade concentration report](trade-concentration.md).

Each trade was charged an extra 0.2, 0.5 or 1.0 pips, in two ways. The **fixed trade list** keeps the original trades and only lowers their results. The **replayed simulation** knows the extra cost before entering, so it decides again which trades to open.

- **The MLP has almost no room for extra costs.** At one lot, the series behind the original decision, it earned 8.90 pips over 212 trades. With 0.2 pips more per trade it loses in both calculations: 33.50 pips with the same trades, 191.43 when replayed.
- **Gradient boosting has more room, but the answer depends on the calculation.** At one lot with the same trades it still earns 14.88 pips at +1.0, out of the original 285.88. Replayed at +1.0, it loses 78.75 pips. The account runs out of room sooner. Replayed, it already loses 40.45 pips and 2.60 EUR at +0.5. With the same trades it loses 14.00 pips and 13.38 EUR at +1.0.
- **A higher cost did not help gradient boosting.** Replayed at +0.2, its total rises by 7.19 pips at one lot, and by 26.95 pips and 11.62 EUR on the account. This happens because different trades were entered, in a single period. It is not evidence that a higher cost is better.
- **Logistic regression stops trading.** Replayed, it opens no trade at any of the three costs. Its result "improves" to zero only because it avoids six trades, or five on the account, that together lost money.
- **The replayed results rest on few trades.** Gradient boosting at one lot falls from 271 trades to 177, 78 and 19. The MLP falls from 212 to 75, 42 and 26.

The three costs are assumptions chosen before seeing the results. They are not measurements of a real account. This analysis is retrospective and exploratory: the period had already been inspected. No model was trained, and no interval, drawdown or economic criterion was computed for these scenarios. The original decision still rests on the MLP at one lot, which [satisfies neither criterion](economic-robustness.md#original-decision).

## Costs in the original simulations

A long buys at the ask and sells at the bid. A short does the opposite. The spread is therefore already inside the execution prices, and only the commissions are subtracted afterwards ([ADR 0007](../adr/0007-vita-di-un-trade-a-un-lotto.md), decision 4).

| Series | Trades | Mid movement | Spread | After spread | Commissions | Net |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, one lot | 6 | −40.2500 | 0.3500 | −40.6000 | 3.6162 | −44.2162 |
| Logistic regression, account | 5 | −15.0000 | 0.3000 | −15.3000 | 2.9565 | −18.2565 |
| Gradient boosting, one lot | 271 | 466.2500 | 16.3500 | 449.9000 | 164.0157 | 285.8843 |
| Gradient boosting, account | 266 | 428.3000 | 15.2000 | 413.1000 | 161.0959 | 252.0041 |
| MLP, one lot | 212 | 150.7000 | 13.8000 | 136.9000 | 128.0033 | 8.8967 |
| MLP, account | 206 | 100.6500 | 12.7500 | 87.9000 | 124.3559 | −36.4559 |

Totals are in pips. The mid movement is the change of the mid price in the direction of the trade. "After spread" is the mid movement minus half the spread at entry and half at exit. "Net" is what remains after commissions. The script checks both steps on every trade and stops if one fails, so the spread cannot be counted twice. It also stops if half a spread is negative, because a wrong mid price could leave both steps correct. For the account it recomputes the commissions in pips from the euros charged, the volume and the mid prices. That check does not reuse the net result, so it can fail.

The 449.90 pips of gradient boosting and the 136.90 of the MLP match the figures in the ticket. Commissions took about 36% of the first and 93.5% of the second. They cost about 0.60 pips per trade, while the spread cost about 0.06.

| Observed in the data | Assumed |
|---|---|
| Bid and ask of the UK demo server | Commissions of the Italian retail account |
| Time from the signal to the first quote | Leverage, risk range and permitted volumes ([ADR 0008](../adr/0008-conto-da-1000-euro-e-confronto.md)) |
| | No added delay between signal and order |
| | The three extra costs |

## What the extra cost is

The extra cost is an amount in pips for each completed trade, entry and exit together. It is the same for longs and shorts and comes on top of the original costs. It is not a wider spread: prices, barrier touches and exits stay as observed.

"Completed" means that the result is known. A trade with an unknown result would still count as an entry, but it would pay no extra cost and make the total of its series unknown. **There were no unknown results in this sample.** That rule was therefore never used on real trades, and only synthetic tests cover it.

## Fixed trade list

Trades, volumes and exits stay the same. **The change in the mean is arithmetic, not a finding.** If each trade costs 0.2 pips more, the mean falls by 0.2 pips and the total by 0.2 times the number of trades.

| Series | Extra pips | Trades | Known | Unknown | Mean net pips | Total net pips | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression, one lot | Original | 6 | 6 | 0 | −7.3694 | −44.2162 | N/A |
| Logistic regression, one lot | 0.2 | 6 | 6 | 0 | −7.5694 | −45.4162 | −1.2000 |
| Logistic regression, one lot | 0.5 | 6 | 6 | 0 | −7.8694 | −47.2162 | −3.0000 |
| Logistic regression, one lot | 1.0 | 6 | 6 | 0 | −8.3694 | −50.2162 | −6.0000 |
| Logistic regression, account | Original | 5 | 5 | 0 | −3.6513 | −18.2565 | N/A |
| Logistic regression, account | 0.2 | 5 | 5 | 0 | −3.8513 | −19.2565 | −1.0000 |
| Logistic regression, account | 0.5 | 5 | 5 | 0 | −4.1513 | −20.7565 | −2.5000 |
| Logistic regression, account | 1.0 | 5 | 5 | 0 | −4.6513 | −23.2565 | −5.0000 |
| Gradient boosting, one lot | Original | 271 | 271 | 0 | +1.0549 | +285.8843 | N/A |
| Gradient boosting, one lot | 0.2 | 271 | 271 | 0 | +0.8549 | +231.6843 | −54.2000 |
| Gradient boosting, one lot | 0.5 | 271 | 271 | 0 | +0.5549 | +150.3843 | −135.5000 |
| Gradient boosting, one lot | 1.0 | 271 | 271 | 0 | +0.0549 | +14.8843 | −271.0000 |
| Gradient boosting, account | Original | 266 | 266 | 0 | +0.9474 | +252.0041 | N/A |
| Gradient boosting, account | 0.2 | 266 | 266 | 0 | +0.7474 | +198.8041 | −53.2000 |
| Gradient boosting, account | 0.5 | 266 | 266 | 0 | +0.4474 | +119.0041 | −133.0000 |
| Gradient boosting, account | 1.0 | 266 | 266 | 0 | −0.0526 | −13.9959 | −266.0000 |
| MLP, one lot | Original | 212 | 212 | 0 | +0.0420 | +8.8967 | N/A |
| MLP, one lot | 0.2 | 212 | 212 | 0 | −0.1580 | −33.5033 | −42.4000 |
| MLP, one lot | 0.5 | 212 | 212 | 0 | −0.4580 | −97.1033 | −106.0000 |
| MLP, one lot | 1.0 | 212 | 212 | 0 | −0.9580 | −203.1033 | −212.0000 |
| MLP, account | Original | 206 | 206 | 0 | −0.1770 | −36.4559 | N/A |
| MLP, account | 0.2 | 206 | 206 | 0 | −0.3770 | −77.6559 | −41.2000 |
| MLP, account | 0.5 | 206 | 206 | 0 | −0.6770 | −139.4559 | −103.0000 |
| MLP, account | 1.0 | 206 | 206 | 0 | −1.1770 | −242.4559 | −206.0000 |

The original means, and the original euro results and balances below, come from the [economic robustness report](economic-robustness.md#the-six-series).

The original mean is also the extra cost that brings a total to zero. That is 1.0549 pips per trade for gradient boosting at one lot, 0.9474 on its account and 0.0420 for the MLP at one lot. The other three series were already negative.

| Account | Extra pips | Result in EUR | Change in EUR | Final balance |
|---|---:|---:|---:|---:|
| Logistic regression | Original | −14.20 | N/A | 985.80 |
| Logistic regression | 0.2 | −14.63 | −0.43 | 985.37 |
| Logistic regression | 0.5 | −15.27 | −1.08 | 984.73 |
| Logistic regression | 1.0 | −16.35 | −2.15 | 983.65 |
| Gradient boosting | Original | +113.39 | N/A | 1,113.39 |
| Gradient boosting | 0.2 | +88.04 | −25.35 | 1,088.04 |
| Gradient boosting | 0.5 | +50.01 | −63.39 | 1,050.01 |
| Gradient boosting | 1.0 | −13.38 | −126.77 | 986.62 |
| MLP | Original | +21.11 | N/A | 1,021.11 |
| MLP | 0.2 | −0.25 | −21.36 | 999.75 |
| MLP | 0.5 | −32.30 | −53.41 | 967.70 |
| MLP | 1.0 | −85.71 | −106.82 | 914.29 |

The MLP account was already losing in pips, and at +0.2 its gain in euros is gone too. The fixed list does not check again whether a lower balance would still cover the margin.

### Weight of the volumes

In pips every trade pays the same. In euros the extra cost is proportional to the volume: one pip on 0.0555 lots is worth about 0.48 EUR.

| Account | Mean lots | EUR per extra pip and trade | Extra pips | Cost at mean volume, EUR | Volume effect, EUR |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.0500 | −0.43 | 0.2 | −0.43 | 0.00 |
| Logistic regression | 0.0500 | −0.43 | 0.5 | −1.08 | 0.00 |
| Logistic regression | 0.0500 | −0.43 | 1.0 | −2.15 | 0.00 |
| Gradient boosting | 0.0555 | −0.48 | 0.2 | −25.36 | +0.01 |
| Gradient boosting | 0.0555 | −0.48 | 0.5 | −63.41 | +0.02 |
| Gradient boosting | 0.0555 | −0.48 | 1.0 | −126.82 | +0.05 |
| MLP | 0.0602 | −0.52 | 0.2 | −21.36 | 0.00 |
| MLP | 0.0602 | −0.52 | 0.5 | −53.40 | −0.01 |
| MLP | 0.0602 | −0.52 | 1.0 | −106.80 | −0.02 |

The MLP pays slightly more per trade than gradient boosting because its mean volume is larger.

The volume effect is the total minus what it would be if every trade had the mean volume. **Here it is close to zero by construction.** The extra cost per lot is the same for every trade, apart from the EUR/USD rate at exit. This does not mean that volumes are unimportant. In the original results the effect was [40.67 EUR for the MLP](economic-robustness.md#volume), because profits per lot differed between trades.

## Replayed simulations

Each simulation starts again on 1 February 2026 with no open position and, for the account, 1,000 EUR. The extra cost is added to the cost estimated at the signal, and a trade is opened only if its expected net value stays above zero. On the account the extra cost also enters the estimated loss, which must fall between 9 and 11 EUR, and the balance that limits the margin. Forecasts, barriers and exit rules do not change.

| Series | Extra pips | Trades | Known | Unknown | Mean net pips | Total net pips | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression, one lot | Original | 6 | 6 | 0 | −7.3694 | −44.2162 | N/A |
| Logistic regression, one lot | 0.2, 0.5 or 1.0 | 0 | 0 | 0 | Undefined | 0.0000 | +44.2162 |
| Logistic regression, account | Original | 5 | 5 | 0 | −3.6513 | −18.2565 | N/A |
| Logistic regression, account | 0.2, 0.5 or 1.0 | 0 | 0 | 0 | Undefined | 0.0000 | +18.2565 |
| Gradient boosting, one lot | Original | 271 | 271 | 0 | +1.0549 | +285.8843 | N/A |
| Gradient boosting, one lot | 0.2 | 177 | 177 | 0 | +1.6558 | +293.0782 | +7.1939 |
| Gradient boosting, one lot | 0.5 | 78 | 78 | 0 | +0.1325 | +10.3330 | −275.5513 |
| Gradient boosting, one lot | 1.0 | 19 | 19 | 0 | −4.1445 | −78.7453 | −364.6296 |
| Gradient boosting, account | Original | 266 | 266 | 0 | +0.9474 | +252.0041 | N/A |
| Gradient boosting, account | 0.2 | 169 | 169 | 0 | +1.6506 | +278.9525 | +26.9483 |
| Gradient boosting, account | 0.5 | 68 | 68 | 0 | −0.5949 | −40.4514 | −292.4556 |
| Gradient boosting, account | 1.0 | 12 | 12 | 0 | −11.1933 | −134.3197 | −386.3239 |
| MLP, one lot | Original | 212 | 212 | 0 | +0.0420 | +8.8967 | N/A |
| MLP, one lot | 0.2 | 75 | 75 | 0 | −2.5525 | −191.4341 | −200.3309 |
| MLP, one lot | 0.5 | 42 | 42 | 0 | −4.2797 | −179.7479 | −188.6447 |
| MLP, one lot | 1.0 | 26 | 26 | 0 | −5.5141 | −143.3661 | −152.2629 |
| MLP, account | Original | 206 | 206 | 0 | −0.1770 | −36.4559 | N/A |
| MLP, account | 0.2 | 71 | 71 | 0 | −3.1688 | −224.9861 | −188.5302 |
| MLP, account | 0.5 | 40 | 40 | 0 | −3.1704 | −126.8175 | −90.3615 |
| MLP, account | 1.0 | 20 | 20 | 0 | −10.1664 | −203.3281 | −166.8721 |

| Account | Extra pips | Result in EUR | Change in EUR | Final balance |
|---|---:|---:|---:|---:|
| Logistic regression | Original | −14.20 | N/A | 985.80 |
| Logistic regression | 0.2, 0.5 or 1.0 | 0.00 | +14.20 | 1,000.00 |
| Gradient boosting | Original | +113.39 | N/A | 1,113.39 |
| Gradient boosting | 0.2 | +125.01 | +11.62 | 1,125.01 |
| Gradient boosting | 0.5 | −2.60 | −115.99 | 997.40 |
| Gradient boosting | 1.0 | −49.84 | −163.23 | 950.16 |
| MLP | Original | +21.11 | N/A | 1,021.11 |
| MLP | 0.2 | −90.99 | −112.10 | 909.01 |
| MLP | 0.5 | −55.13 | −76.24 | 944.87 |
| MLP | 1.0 | −85.64 | −106.75 | 914.36 |

The mean is undefined without trades. Changes are against the original simulation.

A higher cost does not always give a lower total. The MLP at one lot loses 191.43 pips at +0.2 and 143.37 at +1.0, with 75 and 26 trades. The loss is smaller because fewer trades were opened: the mean per trade is worse, −5.51 pips against −2.55.

### Why trades disappear

| Series | Extra pips | Position open | Positive value | Risk | Trades |
|---|---:|---:|---:|---:|---:|
| Logistic regression, one lot | Original | 38 | 6 | 0 | 6 |
| Logistic regression, one lot | 0.2, 0.5 or 1.0 | 0 | 0 | 0 | 0 |
| Logistic regression, account | Original | 35 | 6 | 1 | 5 |
| Logistic regression, account | 0.2, 0.5 or 1.0 | 0 | 0 | 0 | 0 |
| Gradient boosting, one lot | Original | 2,504 | 271 | 0 | 271 |
| Gradient boosting, one lot | 0.2 | 1,710 | 177 | 0 | 177 |
| Gradient boosting, one lot | 0.5 | 788 | 78 | 0 | 78 |
| Gradient boosting, one lot | 1.0 | 218 | 19 | 0 | 19 |
| Gradient boosting, account | Original | 2,475 | 287 | 21 | 266 |
| Gradient boosting, account | 0.2 | 1,655 | 195 | 26 | 169 |
| Gradient boosting, account | 0.5 | 700 | 82 | 14 | 68 |
| Gradient boosting, account | 1.0 | 157 | 30 | 18 | 12 |
| MLP, one lot | Original | 1,095 | 212 | 0 | 212 |
| MLP, one lot | 0.2 | 624 | 75 | 0 | 75 |
| MLP, one lot | 0.5 | 351 | 42 | 0 | 42 |
| MLP, one lot | 1.0 | 169 | 26 | 0 | 26 |
| MLP, account | Original | 1,068 | 218 | 12 | 206 |
| MLP, account | 0.2 | 565 | 80 | 9 | 71 |
| MLP, account | 0.5 | 307 | 45 | 5 | 40 |
| MLP, account | 1.0 | 123 | 29 | 9 | 20 |

"Position open" counts the signals that arrive during an earlier trade. "Positive value" counts the other signals whose expected net value is above zero. "Risk" counts those among them for which no permitted volume had an estimated loss in the range. Each simulation has 9,250 signals. The remaining ones had no positive value.

For logistic regression the reason is direct. Its [highest expected value](trade-concentration.md#expected-net-values) was 0.1143 pips, below the smallest extra cost.

No entry was skipped for lack of margin, in the original simulations or in the replayed ones. As with unknown results, only synthetic tests cover that case with an extra cost.

### Which trades changed

A replayed simulation has three groups of trades: those it shares with the original, those it no longer opens and those it adds. The change in the total equals the change on shared trades, minus the original result of removed trades, plus the result of added trades.

| Series | Extra pips | Shared | Removed | Added | Change on shared | Removed trades had earned | Added trades earned | Total change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression, one lot | 0.2, 0.5 or 1.0 | 0 | 6 | 0 | 0.0000 | −44.2162 | 0.0000 | +44.2162 |
| Logistic regression, account | 0.2, 0.5 or 1.0 | 0 | 5 | 0 | 0.0000 | −18.2565 | 0.0000 | +18.2565 |
| Gradient boosting, one lot | 0.2 | 108 | 163 | 69 | −21.6000 | +40.9148 | +69.7087 | +7.1939 |
| Gradient boosting, one lot | 0.5 | 38 | 233 | 40 | −19.0000 | +272.5839 | +16.0327 | −275.5513 |
| Gradient boosting, one lot | 1.0 | 10 | 261 | 9 | −10.0000 | +276.4086 | −78.2210 | −364.6296 |
| Gradient boosting, account | 0.2 | 100 | 166 | 69 | −19.9722 | −23.3517 | +23.5688 | +26.9483 |
| Gradient boosting, account | 0.5 | 33 | 233 | 35 | −16.4876 | +283.5035 | +7.5354 | −292.4556 |
| Gradient boosting, account | 1.0 | 4 | 262 | 8 | −3.9768 | +309.5409 | −72.8061 | −386.3239 |
| MLP, one lot | 0.2 | 67 | 145 | 8 | −13.4000 | +217.8241 | +30.8932 | −200.3309 |
| MLP, one lot | 0.5 | 34 | 178 | 8 | −17.0000 | +190.7382 | +19.0935 | −188.6447 |
| MLP, one lot | 1.0 | 21 | 191 | 5 | −21.0000 | +94.6559 | −36.6070 | −152.2629 |
| MLP, account | 0.2 | 60 | 146 | 11 | −12.0000 | +128.0630 | −48.4672 | −188.5302 |
| MLP, account | 0.5 | 28 | 178 | 12 | −13.9845 | +39.6893 | −36.6877 | −90.3615 |
| MLP, account | 1.0 | 11 | 195 | 9 | −10.9381 | +61.0254 | −94.9086 | −166.8721 |

Results are in net pips.

**Removed and added trades are not independent effects.** An avoided trade leaves the position free, so a later signal can open a trade that was blocked before. That trade can block others in turn.

Gradient boosting at +0.2 shows how little the improvement proves. At one lot the shared trades lose 21.60 pips to the extra cost, the removed trades had earned 40.91 and the added ones earn 69.71. The total rises by 7.19 only because the 69 added trades did well in this period. On the account the removed trades had lost 23.35 pips instead of earning. A similar rule on almost the same signals removes a group with the opposite sign.

For the MLP at +0.2 the 145 removed trades had earned 217.82 pips at one lot, so the replay gave up a group that had done well. The extra cost did not exclude all of them directly: some were lost only because another trade kept the position open. The figure describes the removed trades, not the results of all trades with a low expected value.

| Account | Extra pips | Shared | With a new volume | Change on shared, EUR | Removed trades had earned, EUR | Added trades earned, EUR | Total change, EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.2, 0.5 or 1.0 | 0 | 0 | 0.00 | −14.20 | 0.00 | +14.20 |
| Gradient boosting | 0.2 | 100 | 2 | −10.94 | −9.32 | +13.24 | +11.62 |
| Gradient boosting | 0.5 | 33 | 1 | −7.19 | +114.51 | +5.71 | −115.99 |
| Gradient boosting | 1.0 | 4 | 1 | +0.81 | +135.50 | −28.55 | −163.23 |
| MLP | 0.2 | 60 | 0 | −5.49 | +92.14 | −14.46 | −112.10 |
| MLP | 0.5 | 28 | 1 | −4.58 | +60.04 | −11.62 | −76.24 |
| MLP | 1.0 | 11 | 3 | −2.77 | +71.19 | −32.79 | −106.75 |

In the replayed account, euros also change because a shared trade can receive another volume. For gradient boosting at +1.0, the four shared trades end 0.81 EUR better although each pays one extra pip. One of them has a new volume.

The estimated loss explains why volumes must be chosen again. With the original volumes, the extra cost would push it above 11 EUR for 9, 28 and 84 of the 266 gradient boosting trades at +0.2, +0.5 and +1.0, and for 5, 10 and 60 of the 206 MLP trades. These counts come from the [measurements made for the plan](#how-to-reproduce).

## Order delay

The original simulations enter at the first quote at or after the signal, with no added delay. The table shows how long that quote took to arrive.

| Series | Trades | Median (ms) | 90th percentile (ms) | 99th percentile (ms) | Over 1 second |
|---|---:|---:|---:|---:|---:|
| Logistic regression, one lot | 6 | 207 | 483 | 586 | 0 |
| Logistic regression, account | 5 | 92 | 506 | 589 | 0 |
| Gradient boosting, one lot | 271 | 192 | 727 | 2,484 | 21 |
| Gradient boosting, account | 266 | 188 | 718 | 2,521 | 21 |
| MLP, one lot | 212 | 151 | 400 | 1,833 | 11 |
| MLP, account | 206 | 152 | 398 | 1,514 | 10 |

**This wait is a pause between ticks, not the delay of an order.** It says when the feed published its next price. It does not say how long an order would take to reach the broker and be filled.

No delay was simulated, by a decision taken before the results. The ticks have millisecond timestamps, so a hypothetical delay could be replayed. Any figure chosen for it would be another assumption. Measuring a real delay needs data that this project does not have:

- the time to send an order and the time to execute it;
- the difference between the requested price and the price obtained (slippage);
- how often an order is filled only in part or rejected.

A hypothetical delay would also need rules fixed in advance: which quote is used after the delay, what happens if a barrier is touched before the order arrives, which price sets the account volume, and whether exits are delayed too.

The extra costs do not replace that measurement. They show what a given average cost would do, whatever its cause.

## Comparison with earlier figures

| Figure | December or research plan | This page |
|---|---:|---:|
| Gradient boosting, one lot, after spread | 449.90 | 449.9000 |
| Gradient boosting, one lot, commissions | 164.02 (36%) | 164.0157 (36.5%) |
| Gradient boosting, one lot, net | 285.88 | 285.8843 |
| MLP, one lot, after spread | 136.90 | 136.9000 |
| MLP, one lot, commissions | 128.00 (93%) | 128.0033 (93.5%) |
| MLP, one lot, net | 8.90 | 8.8967 |
| Commission per trade | about 0.60 | 0.605 and 0.604 |
| Extra cost that brings gradient boosting to zero | about 1.05 | 1.0549 |
| Spread per trade | about 0.04 to 0.05 | 0.060 and 0.065 |

Percentages are shares of the result after spread. Where this page gives two values, the first is gradient boosting and the second the MLP, both at one lot.

Only the last row differs. The December review used the spread estimated at the signal. This page uses the spread paid at entry and exit.

The review expected half a pip more per trade to halve the gradient boosting mean. With the same trades it falls from 1.0549 to 0.5549. Replayed, it falls to 0.1325.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `98aaf08e36e774b429f6a6c1e042ed4ae4d25a49` |
| Command | `uv run python scripts/cost_sensitivity.py`. It writes aggregates to the ignored `artifacts/issue64/results.md` |
| Sample | EUR/USD, 1 February to 28 July 2026, 9,250 admitted signals per simulation. Exact replication requires lawful access to the data |
| Exclusions | A signal without an entry is not a trade. An unknown result would count as an entry, pay no extra cost, make the total of its series unknown and stay out of means, the cost table and the volume table. There were none |
| Parameters | Extra costs of 0.2, 0.5 and 1.0 pips per completed trade. Original barriers, forecasts, means at expiry and exit rules. No delay. The account starts from 1,000 EUR |
| Measurements for the plan | `uv run python docs/superpowers/plans/2026-12-25-issue-64-misure.py` at commit `64b462c219a985e293100a47a2e9baad24c0a4e3`. It gives the trades above 11 EUR, with the extra cost converted at the mid price of the adverse barrier, and the original distances below the raised minimum. The plan was written from its first version, at commit `e907fcc`, which used the exit rate and gave the same counts. It runs no extra-cost scenario |

The script stops without writing if any of its checks fails. Not all of them are evidence.

**Checks that could fail on wrong results:**

- Stages S23 to S26 compare the original simulations with the results recorded in `tests/expected_issue2.json`.
- The costs of every original trade must add up, and no half-spread may be negative.
- Synthetic tests cover the extra cost, including zero, unknown results and margin.

**Checks that succeed by construction:**

- The fixed list at zero extra cost equals the original, because it subtracts zero.
- The replay at zero extra cost equals the original, because the original simulations are computed as that replay.
- Shared, removed and added trades add up to the change in the total, because both sides sum the same columns.

The second group only protects against programming errors. That zero extra cost gives the original results is shown by stages S23 to S26 and the synthetic tests.

## Limitations

- The extra costs are hypothetical and equal for all trades. Real costs may vary with the hour, volatility and volume.
- Spreads come from a UK demo feed and have not been compared with live prices. Commissions follow the assumptions of the original experiment.
- The barriers stay the original ones. Their distance must be at least twice the estimated cost, and the extra cost would raise that minimum for every signal. Only 7, 9 and 13 of the 9,250 original distances would fall below the new minimum at +0.2, +0.5 and +1.0. Moving the barriers would change outcomes and training.
- The economic test is one period of about six months, on one currency pair. The six series share the same prices and are not independent.
- The replayed simulations leave few trades, and this page gives no intervals for them.
- No result was unknown and no entry was skipped for margin, so real data did not test those rules.
- The effect of order delay, slippage and partial fills remains unmeasured.

## Acceptance criteria

| Id | Request | Evidence |
|---|---|---|
| 64.1 | Effect of execution assumptions on the six simulations, with unchanged trades kept apart from changed ones | [Fixed trade list](#fixed-trade-list), [Replayed simulations](#replayed-simulations) |
| 64.2 | ADRs 0007, 0008 and 0019, observation 12 | [Costs in the original simulations](#costs-in-the-original-simulations), [Replayed simulations](#replayed-simulations), [Comparison with earlier figures](#comparison-with-earlier-figures), stages S23 to S26 in [How to reproduce](#how-to-reproduce) |
| 64.3 | Spread, commissions, first quote and zero delay; observed and assumed; 449.90 and 136.90 pips | [Costs in the original simulations](#costs-in-the-original-simulations), [Order delay](#order-delay) |
| 64.4 | Three extra costs on a fixed list; counts, means, totals and changes; volumes; unknown results | [Fixed trade list](#fixed-trade-list), [Weight of the volumes](#weight-of-the-volumes). No real result was unknown, so synthetic tests alone cover that part |
| 64.5 | Zero gives the original, one charge per trade, spread counted once | [How to reproduce](#how-to-reproduce), `tests/test_cost_sensitivity.py`, `tests/test_trade.py`, `tests/test_account.py`, `tests/test_validation_simulations.py`, `tests/test_economic_test.py` |
| 64.6 | A separate change to the entry decision, specified first, with entries, exits, positions and account rules replayed; counts and results reported separately | [Replayed simulations](#replayed-simulations). The scenarios were fixed in the plan at commit `1ecf15f`. Margin blocked no real entry, so synthetic tests alone cover that part |
| 64.7 | A change to execution timing, or the missing information and the limitation | Not simulated. [Order delay](#order-delay) lists what is missing |
| 64.8 | Plan reviewed first, existing sample, original rules preserved | The plan was reviewed before implementation. The simulation modules gained a parameter for the extra cost, zero by default. Stages S23 to S26 pass; the full S0 to S32 run is part of 64.11 |
| 64.9 | Synthetic tests, versioned analysis, explained discrepancies | The tests of 64.5, `tests/test_cost_sensitivity_tables.py`, `tests/test_cost_sensitivity_script.py`, [Comparison with earlier figures](#comparison-with-earlier-figures) |
| 64.10 | Findings in English, exploratory, private data kept private | This page contains aggregates only |
| 64.11 | Repository closure checks | Two independent final reviews are recorded in [prova-revisori.md](prova-revisori.md). The result of `powershell -File scripts/verifica_chiusura.ps1`, which includes stages S0 to S32, is in the closing comment of issue `#64` |
