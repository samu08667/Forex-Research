# Protocol summary

> **AI translation.** This summary was written with AI, specifically so that English readers can understand the protocol I documented in Italian. The [Italian original](../primo-esperimento.md) is the reference if anything differs. It also contains the detailed calendar checks and exceptions omitted here.

## The question

Does the price history of EUR/USD help predict which of two price levels will be reached first? And is that forecast good enough to trade profitably after costs?

These are separate questions. A movement can be predictable and still be too small or too fast to trade at a profit.

## The forecast

At the close of an eligible 15-minute candle, each model estimates the probability of three outcomes over the next four hours:

1. the price reaches the upper level first;
2. the price reaches the lower level first;
3. the four hours expire without either level being reached.

The price used is the midpoint between bid and ask. Both levels are the same distance from it.

That distance is the larger of two values:

- the median of the largest movements seen in the four-hour windows of the previous four weeks;
- twice the estimated cost of opening and closing a trade.

The model can use only information available at that moment. A window used to calculate the median must have ended strictly before the signal.

## The inputs

| Version | Inputs |
|---|---|
| Base, 7 inputs | Change between the last two 15-minute closes, range of the last candle, distance to the levels, and four flags for the Sydney, Tokyo, London and New York sessions |
| Trend, 9 inputs | The base inputs plus the latest four-hour and daily price changes |

Both versions are evaluated on the same signals. The trend version is chosen for a model family only if the whole 95% interval for its improvement is above zero.

## The models

| Family | Settings compared |
|---|---|
| Multinomial logistic regression | L2 regularization with C = 0.1, 1 and 10 |
| Gradient-boosted trees | Depth 2, 3 and 4, read after 50, 100 and 200 iterations |
| Multilayer perceptron (MLP) | One hidden layer with 8 or 16 neurons, trained for 10, 25 and 50 epochs, with extensions up to 400 if the score keeps improving enough |

Two benchmarks need no model. One uses the overall frequency of each outcome in the training data. The other uses the frequencies for the same four-hour band of the day.

## The periods

| Period | Purpose |
|---|---|
| 3 April 2023 to 31 July 2024 | Initial price history and training examples |
| 1 August 2024 to 31 July 2025 | Validation over four quarters: choose settings and versions |
| 1 August 2025 to 31 January 2026 | Predictive test: rank the three candidates |
| 1 February to 28 July 2026 | Economic test: evaluate the strategy |

Models are retrained at the start of each validation quarter and once before each test. Training includes only outcomes already known strictly before that point.

## Scoring the forecasts

The main measure is the multiclass Brier score, which adds the squared errors of the three probabilities. Lower is better. The candidates are ranked by their average score on the same signals. The benchmarks are reported next to the ranking but are not part of it.

## From forecast to trade

When no position is open, the strategy estimates the net result of buying and selling. It chooses the better direction only if the estimate is positive. Otherwise it stays out.

- Entry uses the first quote at or after the signal. If the price is already at or beyond a level, there is no trade.
- Exit happens at the first level reached, or at the first available quote once four hours have passed.
- A buy uses the ask to enter and the bid to exit. A sell does the opposite. This includes the spread.
- Commissions are €2.60 per standard lot on each side.
- Only one position can be open in each simulation.

Each model has two simulations:

| Simulation | Rule |
|---|---|
| Fixed lot | Every trade uses one standard lot, with no account limits. This is the main economic test |
| €1,000 account | The volume targets an estimated loss of about €10, within a range of €9 to €11, with 1:30 leverage and margin limits |

## Deciding whether the strategy worked

The first-ranked candidate must meet both conditions in the fixed-lot simulation:

1. the lower limit of the 95% interval for average net pips per trade is above zero;
2. total net pips remain positive after removing the best 5% of trades.

The intervals come from 10,000 resamples of weekly or longer blocks. Keeping nearby signals together accounts for the fact that their four-hour windows overlap. The block length is chosen during validation.

## Missing or uncertain data

- For evaluation, all models and benchmarks use the same signals. If a required input or barrier is missing, the signal is excluded from the comparison. During training, only the trend versions excluded the [124 examples without a daily trend](../adr/0002-indicatori-e-fascia-oraria.md#decisioni). The base versions and benchmarks kept them.
- If a gap hides which level was reached first, the outcome is marked as unknown and left out of training and scoring.
- If a trade was opened but its result cannot be reconstructed, it is still counted, with an unknown result.
- Signals are excluded when the market is due to close within four hours or when its trading hours cannot be verified.

## Limits set in advance

The prices come from a UK demo feed, while the commissions refer to an Italian retail account. Choosing a different model after seeing these results would require a new test on data after 28 July 2026.

See the [final report](../research/final-report.md) for the results.
