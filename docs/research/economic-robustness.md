# Economic robustness of the six simulations

Results for issue `#62` (RES-05a), 25 December 2026. This page answers observations 1 and 8 of the [December review](../analisi-dati-test-2026-12-11.md) and checks the related figures in [section 5 of the research plan](research-plan.md#5-economic-robustness).

- **None of the six simulations satisfies either economic criterion.** The original decision rests on the MLP at one lot, which fails both. The other five readings are descriptive.
- **A few trades carry the positive totals.** Gradient boosting earned 285.88 pips at one lot. Without its best 14 trades of 271, the total is −73.21 pips. The MLP total turns negative after removing a single trade.
- **The MLP account gained 21.11 EUR while losing 36.46 pips.** The same trades at their mean volume would have lost 19.56 EUR. The gain in euros therefore depends on the volume given to each trade.
- **Logistic regression has too few trades for a conclusion.** It entered six times in four of 26 weeks.

This analysis is retrospective and exploratory. The period had already been inspected, and there is no correction for multiple comparisons. No model was trained and no new trading strategy was run.

## Original decision

The [experiment specification](../primo-esperimento.md) evaluates the fixed-lot simulation of the model ranked first by Brier score. That model is the MLP. It must satisfy two criteria ([ADR 0019](../adr/0019-test-economico-indipendente.md), decision 9):

1. The lower bound of the 95% block interval for mean net pips is above zero.
2. Total net pips stay above zero after removing the best 5% of known trades, with the count rounded up.

The MLP satisfies neither, so the original decision does not change. This page applies the same rules to the other five series for comparison. It does not promote another model. The specification says that a model chosen from its observed returns needs an independent check on data after 28 July 2026.

## The six series

| Family | Simulation | Role | Trades | Unknown | Total net pips | Mean net pips | Maximum drawdown | Final balance |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | One lot | Descriptive | 6 | 0 | −44.2162 | −7.3694 | 74.7030 pips | N/A |
| Logistic regression | Account | Descriptive | 5 | 0 | −18.2565 | −3.6513 | 22.53 EUR (2.2364%) | 985.80 EUR |
| Gradient boosting | One lot | Descriptive | 271 | 0 | +285.8843 | +1.0549 | 202.8355 pips | N/A |
| Gradient boosting | Account | Descriptive | 266 | 0 | +252.0041 | +0.9474 | 76.98 EUR (7.1931%) | 1,113.39 EUR |
| MLP | One lot | **Primary** | 212 | 0 | +8.8967 | +0.0420 | 376.9084 pips | N/A |
| MLP | Account | Descriptive | 206 | 0 | −36.4559 | −0.1770 | 180.50 EUR (17.6972%) | 1,021.11 EUR |

Each simulation started on 1 February 2026 from zero cumulative pips or 1,000 EUR, with no open position. Nothing carried over from validation. The two simulations of a family kept separate positions, so an entry skipped by one could leave it free for a later signal. Every trade has a known outcome.

The largest euro and percentage drawdowns are measured separately, each from its own peak. For gradient boosting they are two different episodes, both in March 2026, so 7.1931% is not the relative size of the 76.98 EUR loss. For the other two families they coincide.

## First criterion: interval for the mean

| Series | Mean | 95% interval | Active weeks | Weeks | Defined draws | Undefined draws | Reading |
|---|---:|---|---:|---:|---:|---:|---|
| Logistic regression, one lot | −7.3694 | [−18.5087, 7.6990] | 4 | 26 | 9,855 | 145 | Not satisfied |
| Logistic regression, account | −3.6513 | [−18.5184, 7.7221] | 4 | 26 | 9,855 | 145 | Not satisfied |
| Gradient boosting, one lot | +1.0549 | [−1.4238, 3.2939] | 25 | 26 | 10,000 | 0 | Not satisfied |
| Gradient boosting, account | +0.9474 | [−1.4726, 3.1105] | 25 | 26 | 10,000 | 0 | Not satisfied |
| MLP, one lot | +0.0420 | [−2.3693, 2.4965] | 26 | 26 | 10,000 | 0 | Not satisfied |
| MLP, account | −0.1770 | [−2.7543, 2.4058] | 26 | 26 | 10,000 | 0 | Not satisfied |

An active week contains at least one entry with a known outcome. Weeks without entries stay in the resampling. A draw is undefined when it contains no trades with a known outcome. All six intervals include zero.

**Logistic regression needs a caution.** The specification reserves "insufficient evidence" for trades that all come from one block. Here they come from four, so the formal reading is "not satisfied". Six trades in four weeks still cannot support a conclusion about the strategy, in either direction. The 145 undefined draws show how sparse the entries are.

## Second criterion: removing the best trades

| Series | Trades | Total | Without the best trade | Trades in the best 5% | Without the best 5% | Reading |
|---|---:|---:|---:|---:|---:|---|
| Logistic regression, one lot | 6 | −44.2162 | −69.7132 | 1 | −69.7132 | Not satisfied |
| Logistic regression, account | 5 | −18.2565 | −43.7767 | 1 | −43.7767 | Not satisfied |
| Gradient boosting, one lot | 271 | +285.8843 | +258.4836 | 14 | −73.2055 | Not satisfied |
| Gradient boosting, account | 266 | +252.0041 | +224.5804 | 14 | −107.8613 | Not satisfied |
| MLP, one lot | 212 | +8.8967 | −17.0070 | 11 | −265.4051 | Not satisfied |
| MLP, account | 206 | −36.4559 | −62.3826 | 11 | −308.1956 | Not satisfied |

Totals are in net pips. The reading applies to the 5% removal only, because the specification sets no rule for removing one trade. For logistic regression the two removals coincide, since 5% of five or six trades rounds up to one.

The best 14 gradient boosting trades at one lot contributed 359.09 pips, more than the whole total. One trade does not explain that result, but 14 do.

**The remaining total is not an expected return.** The removed trades are chosen after seeing their results, so removing winning trades always lowers the total. The figure shows how concentrated the gains were. It does not estimate what the strategy would earn without unusual trades.

## Why pips and euros can disagree

A pip total gives every trade the same weight. A euro total weights each trade by its volume. The account chooses a volume whose estimated loss falls between 9 and 11 EUR, so a trade with a smaller possible loss per lot gets a larger volume.

### Volume

| Family | Account trades | Mean lots | Result in EUR | Same trades at mean volume | Volume effect |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 5 | 0.0500 | −14.20 | −7.83 | −6.36 |
| Gradient boosting | 266 | 0.0555 | +113.39 | +120.40 | −7.01 |
| MLP | 206 | 0.0602 | +21.11 | −19.56 | +40.67 |

The volume effect is the result in euros minus the result of the same trades if each had the mean volume. It is an accounting identity on completed trades, not a new simulation. Rows may differ by 0.01 because of rounding.

For the MLP the effect is large enough to change the sign. Trades with a larger volume did better per lot than trades with a smaller one. For the other two families the effect is negative. One positive case in three, seen after the fact, does not show that the sizing rule gives an advantage.

### Skipped entries

| Family | Signals entered by | Entries | One-lot net pips | Account net pips | Account EUR | Why the other did not enter |
|---|---|---:|---:|---:|---:|---|
| Logistic regression | Both | 5 | −18.3172 | −18.2565 | −14.20 | N/A |
| Logistic regression | One lot only | 1 | −25.8990 | N/A | N/A | Risk range 1 |
| Logistic regression | Account only | 0 | N/A | 0.0000 | 0.00 | N/A |
| Gradient boosting | Both | 260 | +237.9931 | +237.8806 | +109.42 | N/A |
| Gradient boosting | One lot only | 11 | +47.8911 | N/A | N/A | Risk range 6, position open 5 |
| Gradient boosting | Account only | 6 | N/A | +14.1235 | +3.97 | Position open 6 |
| MLP | Both | 204 | +16.0093 | +16.0047 | +39.21 | N/A |
| MLP | One lot only | 8 | −7.1126 | N/A | N/A | Risk range 8 |
| MLP | Account only | 2 | N/A | −52.4606 | −18.10 | Position open 2 |

"Risk range" means that no permitted volume had an estimated loss between 9 and 11 EUR. "Position open" means that the other simulation still held an earlier trade.

On the 204 shared MLP trades, the two pip totals differ by less than 0.01. The pip totals of the two simulations have opposite signs because of the other entries. The account skipped eight trades that lost 7.11 pips at one lot, and it entered two others that lost 52.46 pips.

These groups are not separate causal effects. A skipped entry leaves the account free, so it can change which later signals are entered.

## Comparison with earlier figures

| Figure | December or research plan | This page |
|---|---:|---:|
| MLP, one lot, mean | +0.0420 | +0.0420 |
| MLP, one lot, without the best 11 trades | −265.4051 | −265.4051 |
| MLP, one lot, without the best trade | −17.01 | −17.0070 |
| Gradient boosting, one lot, without the best 14 trades | −73.21 | −73.2055 |
| Gradient boosting, account, without the best 14 trades | −107.86 | −107.8613 |
| Logistic regression, one lot, trades and active weeks | 6 and 4 | 6 and 4 |
| Logistic regression, one lot, undefined draws | 145 | 145 |
| MLP account, pips and euros | −36.46 and +21.11 | −36.4559 and +21.11 |

There are no discrepancies. The December review explained the euro result by comparing the mean volume of winning and losing trades. This page measures the effect in euros instead.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `66164e399f31f9343a543692fecad6c474ee35c4`, no uncommitted changes |
| Command | `uv run python scripts/economic_robustness.py`, about 30 seconds with the training cache. It writes aggregates to the ignored `artifacts/issue62/results.md` |
| Sample | EUR/USD, 1 February to 28 July 2026, 9,250 admitted signals per family. Exact replication requires lawful access to the data |
| Exclusions | A signal without an entry is not a trade. An unknown outcome would count as an entry and stay out of means, removals, remaining totals and the volume split. There were none |
| Intervals | 95% percentile intervals, 10,000 draws, seed 42, blocks of one week. The block length was fixed on validation |
| Removal | One trade, then 5% of known trades rounded up |

The script first runs reconciliation stages S23 to S26, which compare the signals, trade counts, balances, drawdowns, intervals and MLP criteria with `tests/expected_issue2.json`. If a stage fails, or if the weekly and entry groups do not add up to the series totals, it stops without writing.

It also writes a private weekly table for issue `#66`. The table has 26 rows per series, including weeks without entries. It stays out of the repository.

## Limitations

- The economic test is one period of about six months, on one currency pair and one broker feed.
- The six series are not independent. They share the same prices, and the two simulations of a family share most of their trades.
- The block length comes from validation. The [economic power report](economic-power.md#sample-and-dependence) checks the economic weeks and detects no dependence, which does not prove that they are independent.
- Passing or failing a criterion does not measure how large an advantage the sample could have detected. The [economic power report](economic-power.md) estimates it.
- Spreads come from a demo feed, and commissions follow the assumptions of the original experiment.
- The analysis of returns by month, hour, side and barrier distance belongs to issue `#63`.

## Acceptance criteria

| Id | Request | Evidence |
|---|---|---|
| 62.1 | Both criteria for each family, at one lot and on the account | [First criterion](#first-criterion-interval-for-the-mean), [Second criterion](#second-criterion-removing-the-best-trades) |
| 62.2 | Only the MLP at one lot decides | [Original decision](#original-decision), role column in [The six series](#the-six-series) |
| 62.3 | ADRs 0015 and 0019, observations 1 and 8 | [Original decision](#original-decision), [Why pips and euros can disagree](#why-pips-and-euros-can-disagree) |
| 62.4 | Reconciled counts, outcomes, pips, drawdowns and balances | [The six series](#the-six-series), stages S23 to S26 in [How to reproduce](#how-to-reproduce) |
| 62.5 | Independent starting states, position size and skipped entries | [The six series](#the-six-series), [Why pips and euros can disagree](#why-pips-and-euros-can-disagree) |
| 62.6 | Block intervals, active blocks, draws and the logistic case | [First criterion](#first-criterion-interval-for-the-mean) |
| 62.7 | Best trade and best 5% removed separately, with edge cases | [Second criterion](#second-criterion-removing-the-best-trades), `tests/test_economic_robustness.py` |
| 62.8 | MLP and gradient boosting figures reconciled | [Comparison with earlier figures](#comparison-with-earlier-figures) |
| 62.9 | Private weekly counts and outcomes | [How to reproduce](#how-to-reproduce) |
| 62.10 | Plan reviewed first, existing sample, original rules preserved | The plan was reviewed before implementation. No protocol module, configuration or reconciliation stage was changed |
| 62.11 | Synthetic tests, versioned analysis, explained discrepancies | `tests/test_economic_robustness.py`, `tests/test_economic_robustness_tables.py`, `tests/test_economic_robustness_script.py`, [Comparison with earlier figures](#comparison-with-earlier-figures) |
| 62.12 | Findings in English, exploratory, private data kept private | This page contains aggregates only |
| 62.13 | Repository closure checks | `powershell -File scripts/verifica_chiusura.ps1`, run after the final review. The first line of its summary and the result for each criterion are in the closing comment of issue `#62` |
