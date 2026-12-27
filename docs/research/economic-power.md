# What the economic test could detect

Results for issue `#66` (RES-05e), 26 December 2026. This page answers observations 6 and 14 of the [December review](../analisi-dati-test-2026-12-11.md). It asks how large an advantage per trade the 26 economic weeks could have shown, and how much data smaller advantages would need.

- **The sample could only detect a large advantage.** For the MLP at one lot, the smallest advantage with an 80% chance of passing the main criterion is about 3.28 net pips per trade. Having only 26 weeks leaves a range of 1.59 to 4.00 around that figure. The series earned 0.04 per trade.
- **It could easily miss the advantages of interest.** With a true advantage of 0.5, 1 or 2 pips, the same series would pass with a probability of 17%, 23% or 45%. These figures are optimistic, because it would also pass 11.7% of the time with no advantage at all, against a nominal 2.5%.
- **Smaller advantages need much more data.** At 80% power the MLP needs about 78 weeks for 2 pips, 320 weeks (about six years) for 1 pip and 1,294 weeks (about 25 years) for 0.5 pips.
- **For 0.5 and 1 pip, no amount of data gives an 80% chance of passing both criteria.** Removing the best 5% of trades costs about 1.3 pips per trade. For 2 pips the MLP needs about 87 weeks.
- **Gradient boosting could not reliably detect these advantages either.** With one-week blocks its minimum is 3.46 pips at one lot. Logistic regression has five or six trades in four weeks, too few to report any of these figures.

An inconclusive result therefore does not show that a strategy has no advantage. It does not show that it has one either.

This analysis is retrospective and exploratory. Power is calculated after the test and does not reinterpret it. The [original decision](economic-robustness.md#original-decision) for the MLP at one lot stays "not satisfied" on both criteria.

## What was fixed in advance and what was observed

An **advantage** or **effect** is the true mean result per trade, in net pips after spread and commissions. **Power** is the probability that a test like this one passes a criterion when the advantage has a given size. The **minimum detectable effect** is the advantage at which power reaches 80%.

**Fixed before any power was calculated**, in the plan at commit `5ed9c97`:

- **Target effects:** 0.5, 1 and 2 net pips per trade, with a target power of 80%.
- **95% criterion:** the lower limit of the two-sided 95% interval is strictly above zero. Only the positive side counts, so the nominal error is 2.5%. The 90% interval is also reported, with a nominal error of 5%.
- **Trimmed criterion:** the total stays positive without the best 5% of known trades, with the count rounded up.
- **Near zero:** a 95% lower limit between −0.5 and 0. It is descriptive and never counts as a pass.
- **Block lengths:** one, two and four weeks. The original decision keeps one week, chosen on validation.
- **Simulation:** 4,000 studies per case, with horizons from 26 to 1,664 weeks.
- **Minimum for reporting:** five effective blocks, explained [below](#sample-and-dependence).

**Assumed, not observed:**

- **Blocks are independent.** Each simulated study draws the observed blocks with replacement, including partial and empty ones.
- **The future looks like these six months.** The market, the number of trades per week and the spread of results stay the same.
- **An advantage adds the same pips to every trade.** The observed mean is first removed, then the effect is added. This is also the assumed distribution for passing both criteria together. A real advantage would rather change how often each barrier is reached, so the joint probabilities depend on this choice.

**Observed:** the net pips of the known trades, their weeks and the number of trades in each week. All outcomes are known.

## How power is calculated

Each simulated study starts from trades whose mean has been set to zero. Adding an advantage of *d* pips to every trade raises both the lower limit and the mean of the trades left after trimming by exactly *d*. Each study therefore has a **critical effect** for each criterion, and it passes only if the advantage is strictly greater:

- **95% and 90% criteria:** minus the lower limit of the study's interval.
- **Trimmed criterion:** minus the mean of the trades left after removing the best 5%.
- **Both criteria:** the higher of the 95% and trimmed critical effects.

The critical effect does not depend on the advantage, so one simulation serves every target. **Power** is the share of studies with a critical effect below the advantage. The **minimum detectable effect** is the 80th percentile of the critical effects, taken as one of the simulated values without interpolation.

Simulation error is given as a 95% interval. For probabilities it is the Wilson interval. For the minimum effect it runs between two of the sorted critical effects, chosen with the binomial distribution so that they contain the true percentile with at least 95% probability.

**A study without an answer never passes the 95%, 90% or both criteria, but it can pass the trimmed one.** With fewer than two different active blocks, the critical effect is infinite for the 95% and 90% criteria, and so for both together. The same applies if none of its draws contains a trade. It is infinite for the trimmed criterion if no trades are left after trimming.

## Sample and dependence

**Effective blocks** correct the number of blocks for unequal trade counts: the squared number of trades divided by the sum of the squared counts per block. An active block has at least one trade. Undefined draws are those without trades, out of 10,000, in the interval of the original data.

| Series | Trades | Observed mean | Active / effective, 1 week (26 blocks) | 2 weeks (13) | 4 weeks (7) | Undefined draws, by length |
|---|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 212 | 0.0420 | 26 / 20.0 | 13 / 10.4 | 7 / 5.4 | 0 |
| MLP, account | 206 | −0.1770 | 26 / 20.5 | 13 / 10.7 | 7 / 5.6 | 0 |
| Gradient boosting, one lot | 271 | 1.0549 | 25 / 15.4 | 13 / 7.8 | 7 / 4.1 | 0 |
| Gradient boosting, account | 266 | 0.9474 | 25 / 15.7 | 13 / 8.0 | 7 / 4.2 | 0 |
| Logistic regression, one lot | 6 | −7.3694 | 4 / 3.6 | 4 / 3.6 | 3 / 2.6 | 145, 91, 196 |
| Logistic regression, account | 5 | −3.6513 | 4 / 3.6 | 4 / 3.6 | 3 / 2.8 | 145, 91, 196 |

Below five effective blocks, the power, minimum effect and required weeks are **too unstable to report**. The result would mostly reflect a handful of weeks. This excludes logistic regression at every length and gradient boosting at four weeks. The threshold is a judgment. It was set with the block counts already known, but before any power was.

The standard deviation of net pips per trade is 17.11 for gradient boosting and 16.51 for the MLP at one lot, 16.94 and 16.19 on the account. For the logistic series it is 18.94 and 18.59, from six and five trades.

### Does one block predict the next?

The original report reused the dependence check made on validation, where the correlation was 0.1739 against a threshold of 0.3566. This is the same check on the economic weeks. It takes the absolute correlation between consecutive blocks and compares it with the 95th percentile of 10,000 random reorderings.

| Series | 1 week | 2 weeks | 4 weeks |
|---|---:|---:|---:|
| All six | 0.1946 / 0.4499 | 0.2020 / 0.6285 | 0.6519 / 0.8398 |
| MLP, one lot | 0.0346 / 0.3626 | 0.1501 / 0.4778 | 0.2133 / 0.6169 |
| MLP, account | 0.0281 / 0.3673 | 0.2020 / 0.4751 | 0.1871 / 0.6287 |
| Gradient boosting, one lot | 0.0317 / 0.3817 | 0.0052 / 0.5390 | 0.3277 / 0.6731 |
| Gradient boosting, account | 0.0448 / 0.3820 | 0.0487 / 0.5333 | 0.3165 / 0.6869 |
| Logistic regression, one lot | 0.1946 / 0.2756 | 0.1227 / 0.4646 | 0.6519 / 0.6887 |
| Logistic regression, account | 0.1574 / 0.3444 | 0.0545 / 0.5016 | 0.6465 / 0.6781 |

Each cell shows the correlation, then the threshold. "All six" uses the largest correlation among the series.

**No dependence was detected at any length.** This does not prove that the weeks are independent. With 26, 13 or seven blocks, only a strong correlation would stand out: the thresholds for all six series are 0.45, 0.63 and 0.84. The logistic values at four weeks come close to their thresholds, but they rest on three active blocks. The check is retrospective, so the one-week length of the original decision does not change.

## Precision of the mean

Precision says how far the observed mean could be from the true one. It does not depend on the size of the advantage.

| Series | Block weeks | Block standard error | Median half-width | False positives |
|---|---:|---:|---:|---:|
| MLP, one lot | 1 | 1.2648 | 2.2872 | 0.117 (0.107 to 0.127) |
| MLP, one lot | 2 | 1.3785 | 2.4299 | 0.118 (0.108 to 0.128) |
| MLP, one lot | 4 | 1.7993 | 2.8787 | 0.245 (0.232 to 0.259) |
| MLP, account | 1 | 1.3419 | 2.4383 | 0.115 (0.105 to 0.125) |
| MLP, account | 2 | 1.4107 | 2.5093 | 0.117 (0.108 to 0.128) |
| MLP, account | 4 | 1.8807 | 3.0380 | 0.276 (0.262 to 0.290) |
| Gradient boosting, one lot | 1 | 1.1936 | 2.2410 | 0.025 (0.021 to 0.030) |
| Gradient boosting, one lot | 2 | 0.7254 | 1.4659 | 0.049 (0.042 to 0.056) |
| Gradient boosting, account | 1 | 1.1638 | 2.1887 | 0.025 (0.021 to 0.031) |
| Gradient boosting, account | 2 | 0.7020 | 1.4369 | 0.054 (0.047 to 0.061) |

- **Block standard error:** the typical error of the mean, calculated from whole blocks.
- **Median half-width:** half of the 95% interval in a typical simulated study.
- **False positives:** the share of studies that pass the 95% criterion with no advantage. The brackets give the 95% interval for simulation error.

### Why false positives matter

The nominal rate is 2.5%. Gradient boosting matches it with one-week blocks and has about twice as many with two-week blocks. **The MLP has 11.5% to 11.8% with one-week and two-week blocks, and 24.5% to 27.6% with four-week blocks.** Its interval is too narrow to keep its promise, so its power is overstated.

The next table splits the studies by whether they drew the worst block, the one that lowers the mean most.

| Series | Block weeks | Share of variance | Studies without it | False positives without it | False positives with it | Half-width without it | Half-width with it |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 1 | 0.498 | 0.367 | 0.317 | 0.000 | 1.7765 | 2.4630 |
| MLP, one lot | 2 | 0.519 | 0.348 | 0.337 | 0.000 | 1.8736 | 2.6153 |
| MLP, one lot | 4 | 0.754 | 0.336 | 0.729 | 0.000 | 1.4892 | 3.1589 |
| MLP, account | 1 | 0.447 | 0.367 | 0.311 | 0.001 | 2.0053 | 2.5898 |
| MLP, account | 2 | 0.492 | 0.348 | 0.336 | 0.000 | 1.9959 | 2.6619 |
| MLP, account | 4 | 0.767 | 0.336 | 0.821 | 0.000 | 1.4733 | 3.3560 |
| Gradient boosting, one lot | 1 | 0.135 | 0.376 | 0.052 | 0.009 | 2.2530 | 2.2377 |
| Gradient boosting, one lot | 2 | 0.329 | 0.370 | 0.128 | 0.002 | 1.2193 | 1.5822 |
| Gradient boosting, account | 1 | 0.129 | 0.376 | 0.052 | 0.009 | 2.2053 | 2.1835 |
| Gradient boosting, account | 2 | 0.347 | 0.370 | 0.141 | 0.002 | 1.1963 | 1.5387 |

"Share of variance" is the part of the squared block standard error that comes from the worst block. About a third of the studies miss that block, and almost all MLP false positives are among them. With four-week blocks, 87.5% of the MLP studies at one lot without it pass at an advantage of 0.5 pips, and none of the studies with it do. Nearly all of the reported 29.4% power therefore comes from studies that did not draw one block. The MLP figures at four weeks should not be used as estimates of power.

**This split is descriptive and does not show the cause.** Studies without the worst block have a better mean in any series. A more direct check neutralizes the block in the observed data, sets the mean back to zero and simulates again. It was done in two ways:

- **Emptied:** the block stays in the calendar without its trades.
- **Zeroed first:** the block keeps its trades, and their average is set to zero before the whole series is centered again. That last step shifts every trade, so the block ends with a mean below zero, though less negative than before.

These are the false positives in each case, with their simulation error:

| Series | Block weeks | Observed | Emptied | Zeroed first |
|---|---:|---:|---:|---:|
| MLP, one lot | 1 | 0.117 (0.107 to 0.127) | 0.075 (0.068 to 0.084) | 0.069 (0.061 to 0.077) |
| MLP, one lot | 2 | 0.118 (0.108 to 0.128) | 0.111 (0.101 to 0.121) | 0.090 (0.081 to 0.099) |
| MLP, one lot | 4 | 0.245 (0.232 to 0.259) | 0.155 (0.144 to 0.167) | 0.095 (0.087 to 0.105) |
| MLP, account | 1 | 0.115 (0.105 to 0.125) | 0.083 (0.075 to 0.092) | 0.078 (0.070 to 0.086) |
| MLP, account | 2 | 0.117 (0.108 to 0.128) | 0.135 (0.125 to 0.146) | 0.110 (0.100 to 0.120) |
| MLP, account | 4 | 0.276 (0.262 to 0.290) | 0.131 (0.121 to 0.142) | 0.096 (0.087 to 0.105) |
| Gradient boosting, one lot | 1 | 0.025 (0.021 to 0.030) | 0.024 (0.019 to 0.029) | 0.024 (0.019 to 0.029) |
| Gradient boosting, one lot | 2 | 0.049 (0.042 to 0.056) | 0.035 (0.029 to 0.041) | 0.032 (0.027 to 0.038) |
| Gradient boosting, account | 1 | 0.025 (0.021 to 0.031) | 0.025 (0.021 to 0.031) | 0.024 (0.020 to 0.029) |
| Gradient boosting, account | 2 | 0.054 (0.047 to 0.061) | 0.039 (0.033 to 0.045) | 0.035 (0.030 to 0.041) |

**The worst block explains only part of the MLP false positives.** At one lot the rate falls from 11.7% to about 7% with one-week blocks. With two-week blocks it falls only to between 9.0% and 11.1%, and on the account it does not clearly fall. The largest drop is with four-week blocks, from 24.5% to between 9.5% and 15.5% at one lot. In every case the MLP stays well above 2.5%.

Having few blocks with skewed results is a possible explanation for the rest. It was not tested.

These checks were added after seeing the results, to explain them. They changed no assumption or reported figure. They come from the second command in [How to reproduce](#how-to-reproduce), like the split of the gap from the formula and the cost of trimming below.

## Minimum detectable effects

These are the effects detectable with 80% power in 26 weeks, in net pips per trade.

| Series | Block weeks | 95% | Simulation error | Sampling range | 90% | Trimmed | Both |
|---|---:|---:|---:|---|---:|---:|---:|
| MLP, one lot | 1 | 3.28 | 3.24 to 3.35 | 1.59 to 4.00 | 2.92 | 2.34 | 3.28 |
| MLP, one lot | 2 | 3.37 | 3.32 to 3.41 | 1.45 to 4.07 | 3.04 | 2.44 | 3.37 |
| MLP, one lot | 4 | 4.02 | 3.97 to 4.05 | 0.82 to 4.85 | 3.69 | 2.83 | 4.02 |
| MLP, account | 1 | 3.49 | 3.42 to 3.54 | 1.69 to 4.16 | 3.08 | 2.41 | 3.49 |
| MLP, account | 2 | 3.47 | 3.42 to 3.51 | 1.39 to 4.14 | 3.12 | 2.48 | 3.47 |
| MLP, account | 4 | 4.38 | 4.32 to 4.45 | 0.96 to 5.35 | 4.00 | 2.91 | 4.38 |
| Gradient boosting, one lot | 1 | 3.46 | 3.41 to 3.50 | 2.48 to 4.17 | 3.07 | 2.43 | 3.46 |
| Gradient boosting, one lot | 2 | 2.67 | 2.62 to 2.73 | 1.39 to 4.19 | 2.28 | 1.98 | 2.67 |
| Gradient boosting, account | 1 | 3.39 | 3.35 to 3.44 | 2.47 to 4.09 | 3.02 | 2.41 | 3.39 |
| Gradient boosting, account | 2 | 2.60 | 2.55 to 2.66 | 1.27 to 4.12 | 2.22 | 1.95 | 2.60 |

**All the 95% values are above 2 pips**, so on these estimates the sample could not reliably detect any of the three targets. The sampling ranges are wide, and most of them start below 2 pips. The 90% interval lowers them by about 0.3 to 0.4 pips. Passing both criteria needs almost the same effect as the 95% criterion alone, because in 26 weeks the 95% criterion is the harder one.

The two ranges measure different things:

- **Simulation error** comes from using 4,000 studies. More studies would shrink it.
- **Sampling range** comes from having observed only 26 weeks. More computing cannot shrink it. It recalculates the standard error on 10,000 resamples of the observed blocks. For the MLP at one lot it runs from 1.59 to 4.00 pips. It cannot include weeks worse than those observed, so it may still be too narrow.

No sampling range is given for the trimmed criterion or for both together. Part of their minimum effect is a fixed cost that does not shrink with the standard error.

### Simulation against formula

The usual formula multiplies the block standard error by 2.80, which is 1.96 for the interval plus 0.84 for 80% power. It assumes a symmetric mean and the same known standard error in every study. In the simulation, each study estimates its own interval.

| Series | Block weeks | Simulated | Formula | Gap | Spread of means | Typical interval | Remainder |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 1 | 3.2842 | 3.5434 | −0.2592 | −0.1268 | −0.2602 | 0.1278 |
| MLP, one lot | 2 | 3.3680 | 3.8621 | −0.4941 | −0.1160 | −0.4607 | 0.0826 |
| MLP, one lot | 4 | 4.0193 | 5.0408 | −1.0215 | −0.1241 | −1.0560 | 0.1585 |
| MLP, account | 1 | 3.4887 | 3.7595 | −0.2708 | −0.1315 | −0.2429 | 0.1035 |
| MLP, account | 2 | 3.4736 | 3.9522 | −0.4787 | −0.1041 | −0.4159 | 0.0413 |
| MLP, account | 4 | 4.3763 | 5.2690 | −0.8927 | −0.0865 | −0.9480 | 0.1418 |
| Gradient boosting, one lot | 1 | 3.4564 | 3.3439 | 0.1125 | 0.0272 | 0.0352 | 0.0501 |
| Gradient boosting, one lot | 2 | 2.6726 | 2.0322 | 0.6405 | 0.0266 | 0.2513 | 0.3626 |
| Gradient boosting, account | 1 | 3.3897 | 3.2605 | 0.1291 | 0.0315 | 0.0367 | 0.0609 |
| Gradient boosting, account | 2 | 2.5991 | 1.9666 | 0.6326 | 0.0173 | 0.2575 | 0.3578 |

The last three columns add up to the gap, apart from rounding:

- **Spread of means:** how the simulated means differ from a normal distribution.
- **Typical interval:** how the median distance between mean and lower limit differs from 1.96 standard errors.
- **Remainder:** everything else, including any link between low means and wide intervals. That link was not measured separately.

**The MLP simulation gives smaller effects than the formula, mostly because its typical interval is narrower than the formula expects.** Its observed standard error depends heavily on one block that many studies miss. A narrow interval also makes false positives easier, so the smaller value is not better news. **Gradient boosting with two-week blocks goes the other way**, by 0.64 pips at one lot: its typical interval is wider than the formula expects, and the remainder adds more. With one-week blocks the gap for gradient boosting is only 0.11 to 0.13 pips.

The check on the worst block helps here too. This is the gap in pips, with the same neutralized data:

| Series | Block weeks | Observed | Emptied | Zeroed first |
|---|---:|---:|---:|---:|
| MLP, one lot | 1 | −0.2592 | −0.0914 | −0.0599 |
| MLP, one lot | 2 | −0.4941 | −0.3153 | −0.2083 |
| MLP, one lot | 4 | −1.0215 | 0.3248 | −0.3421 |
| MLP, account | 1 | −0.2708 | 0.0357 | 0.0644 |
| MLP, account | 2 | −0.4787 | −0.1123 | −0.0091 |
| MLP, account | 4 | −0.8927 | 0.2093 | −0.3329 |
| Gradient boosting, one lot | 1 | 0.1125 | 0.4566 | 0.4182 |
| Gradient boosting, one lot | 2 | 0.6405 | 0.8001 | 0.5720 |
| Gradient boosting, account | 1 | 0.1291 | 0.4492 | 0.3993 |
| Gradient boosting, account | 2 | 0.6326 | 0.8243 | 0.5936 |

**Neutralizing the block reduces the size of the MLP gap in every case**, so that block contributes to it. A gap of −0.32 to −0.21 pips remains at one lot with two-week blocks, and with four-week blocks its sign depends on the method. The formula value falls too, but the gap also shrinks as a share of it.

**The gap and the false positives do not move together**, so neither fully explains the other. On the MLP account with two-week blocks the gap almost closes, while false positives stay between 11.0% and 13.5%. For gradient boosting with one-week blocks the gap grows, while false positives stay near 2.5%.

## Power for the target effects

These are probabilities over 26 weeks with one-week blocks. Each has a simulation error of at most about 0.016 either way.

| Series | Effect | 95% | 90% | Near zero | Trimmed | Both |
|---|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 0.5 | 0.168 | 0.206 | 0.065 | 0.291 | 0.161 |
| MLP, one lot | 1.0 | 0.232 | 0.301 | 0.100 | 0.429 | 0.231 |
| MLP, one lot | 2.0 | 0.449 | 0.558 | 0.145 | 0.718 | 0.449 |
| MLP, account | 0.5 | 0.156 | 0.192 | 0.053 | 0.301 | 0.150 |
| MLP, account | 1.0 | 0.208 | 0.275 | 0.096 | 0.432 | 0.207 |
| MLP, account | 2.0 | 0.413 | 0.515 | 0.132 | 0.709 | 0.413 |
| Gradient boosting, one lot | 0.5 | 0.057 | 0.105 | 0.064 | 0.255 | 0.057 |
| Gradient boosting, one lot | 1.0 | 0.121 | 0.195 | 0.097 | 0.403 | 0.121 |
| Gradient boosting, one lot | 2.0 | 0.352 | 0.481 | 0.162 | 0.694 | 0.352 |
| Gradient boosting, account | 0.5 | 0.058 | 0.109 | 0.070 | 0.247 | 0.058 |
| Gradient boosting, account | 1.0 | 0.128 | 0.202 | 0.099 | 0.399 | 0.128 |
| Gradient boosting, account | 2.0 | 0.371 | 0.495 | 0.160 | 0.694 | 0.371 |

The columns answer different questions. "95%" and "90%" are the probability of a positive lower limit. "Trimmed" is the probability of a positive total without the best 5% of trades. "Both" requires the 95% and the trimmed criteria in the same study.

"Near zero" shows how often the test narrowly misses. For the MLP at one lot with an advantage of 1 pip, 10.0% of studies end there and 23.1% pass both criteria.

With longer blocks:

| Series | Block weeks | 95%: 0.5 pips | 1 pip | 2 pips | Both: 0.5 pips | 1 pip | 2 pips |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP, one lot | 2 | 0.158 | 0.221 | 0.417 | 0.158 | 0.221 | 0.417 |
| MLP, one lot | 4 | 0.294 | 0.322 | 0.339 | 0.294 | 0.322 | 0.339 |
| MLP, account | 2 | 0.145 | 0.199 | 0.397 | 0.145 | 0.198 | 0.397 |
| MLP, account | 4 | 0.300 | 0.332 | 0.336 | 0.300 | 0.332 | 0.336 |
| Gradient boosting, one lot | 2 | 0.133 | 0.276 | 0.614 | 0.090 | 0.241 | 0.613 |
| Gradient boosting, account | 2 | 0.142 | 0.289 | 0.637 | 0.091 | 0.251 | 0.634 |

The highest power for the 95% criterion is 63.7%, for the gradient boosting account at 2 pips with two-week blocks. The MLP values with four-week blocks barely move between 0.5 and 2 pips. Almost all the passes come from studies without the worst block, as shown [above](#why-false-positives-matter).

## How much data would be needed

These are the weeks needed for 80% power with one-week blocks. The number of trades assumes the observed pace, about 8.2 per week for the MLP and 10.4 for gradient boosting at one lot.

| Series | Effect | 95%: weeks | Trades | Sampling range | 90%: weeks | Trimmed: weeks | Both: weeks |
|---|---:|---:|---:|---|---:|---:|---:|
| MLP, one lot | 0.5 | 1,294 | 10,549 | 303 to more than 1,664 | 1,024 | Not reachable | Not reachable |
| MLP, one lot | 1.0 | 320 | 2,610 | 75 to 476 | 252 | Not reachable | Not reachable |
| MLP, one lot | 2.0 | 78 | 632 | 26 or fewer to 115 | 61 | 69 | 87 |
| MLP, account | 0.5 | 1,450 | 11,487 | 340 to more than 1,664 | 1,150 | Not reachable | Not reachable |
| MLP, account | 1.0 | 367 | 2,907 | 86 to 523 | 286 | Not reachable | Not reachable |
| MLP, account | 2.0 | 89 | 702 | 26 or fewer to 126 | 69 | 78 | 95 |
| Gradient boosting, one lot | 0.5 | 1,185 | 12,356 | 611 to more than 1,664 | 945 | Not reachable | Not reachable |
| Gradient boosting, one lot | 1.0 | 298 | 3,106 | 154 to 433 | 233 | Not reachable | Not reachable |
| Gradient boosting, one lot | 2.0 | 77 | 800 | 40 to 112 | 62 | 71 | 86 |
| Gradient boosting, account | 0.5 | 1,130 | 11,557 | 598 to 1,643 | 898 | Not reachable | Not reachable |
| Gradient boosting, account | 1.0 | 283 | 2,896 | 150 to 412 | 222 | Not reachable | Not reachable |
| Gradient boosting, account | 2.0 | 74 | 755 | 39 to 107 | 59 | 68 | 84 |

The sampling range has the same meaning as above and applies to the 95% weeks. Simulations stop at 1,664 weeks, so larger values appear only as "more than 1,664".

**These are not forecasts.** They assume that the market, the pace of trading and the spread of results stay as they were in these six months. Over many years that is unlikely. They show the scale of the problem.

### Why some targets are not reachable

Removing the best 5% of trades always lowers the mean. With these results, the cost settles at 1.30 to 1.31 pips per trade as the data grow. A strategy with an advantage below that ends with a negative trimmed total, however long it runs. **At 0.5 and 1 pip, a pass therefore becomes unlikely as the data grow.** The 42.9% trimmed power of the MLP at 1 pip reflects the luck of a short sample.

The criterion measures how concentrated the gains are. Failing it does not mean that the advantage is zero.

### Other block lengths

| Series | Block weeks | Effect | 95%: weeks | Sampling range | Trimmed: weeks | Both: weeks |
|---|---:|---:|---:|---|---:|---:|
| MLP, one lot | 2 | 0.5 | 1,519 | 282 to more than 1,664 | Not reachable | Not reachable |
| MLP, one lot | 2 | 1.0 | 369 | 69 to 540 | Not reachable | Not reachable |
| MLP, one lot | 2 | 2.0 | 85 | 26 or fewer to 124 | 76 | 92 |
| MLP, one lot | 4 | 0.5 | More than 1,664 | More than 69 to more than 1,664 | Not reachable | Not reachable |
| MLP, one lot | 4 | 1.0 | 631 | 26 to 920 | Not reachable | Not reachable |
| MLP, one lot | 4 | 2.0 | 141 | 26 or fewer to 205 | 130 | 161 |
| MLP, account | 2 | 0.5 | 1,596 | 256 to more than 1,664 | Not reachable | Not reachable |
| MLP, account | 2 | 1.0 | 388 | 62 to 550 | Not reachable | Not reachable |
| MLP, account | 2 | 2.0 | 90 | 26 or fewer to 128 | 81 | 96 |
| MLP, account | 4 | 0.5 | More than 1,664 | More than 80 to more than 1,664 | Not reachable | Not reachable |
| MLP, account | 4 | 1.0 | 706 | 34 to 1,056 | Not reachable | Not reachable |
| MLP, account | 4 | 2.0 | 161 | 26 or fewer to 241 | 147 | 177 |
| Gradient boosting, one lot | 2 | 0.5 | 467 | 126 to 1,150 | Not reachable | Not reachable |
| Gradient boosting, one lot | 2 | 1.0 | 132 | 36 to 325 | Not reachable | Not reachable |
| Gradient boosting, one lot | 2 | 2.0 | 41 | 26 or fewer to 100 | 26 or fewer | 44 |
| Gradient boosting, account | 2 | 0.5 | 442 | 106 to 1,112 | Not reachable | Not reachable |
| Gradient boosting, account | 2 | 1.0 | 124 | 30 to 313 | Not reachable | Not reachable |
| Gradient boosting, account | 2 | 2.0 | 39 | 26 or fewer to 98 | 26 or fewer | 43 |

"26 or fewer" and "more than 1,664" are the limits of the simulated range. When the weeks themselves are only a limit, the lower end of the sampling range is a limit too, as in "more than 69". Two-week blocks lower the requirement for gradient boosting and raise it slightly for the MLP. Four-week blocks roughly double it for the MLP. With so few blocks, these differences mostly show how uncertain the estimates are.

## Why 1,000 trades would not be enough

The December review calculated (1.96 × 17.1 / 1.05)², about 1,000 trades. It showed the scale needed for the interval to clear zero. It did not establish power, for four reasons:

1. **It gives about 50% power, not 80%.** At that size the expected lower limit is exactly zero, so about half of the studies fall below it. The same formula gives 1,019 trades for 50% and **2,082 for 80%**.
2. **It treats trades as independent.** Trades in the same week can share its conditions. For 1 pip and 80% power the same formula gives 2,295 trades. The simulation for gradient boosting at one lot asks for 3,106 with one-week blocks and 1,378 with two-week blocks. The difference between the two again shows how uncertain the block error is.
3. **It uses the observed mean as if it were the true advantage.** The interval for that mean, [−1.4238, 3.2939], includes zero.
4. **It ignores the trimmed criterion.** An advantage of 1.05 pips is below the cost of about 1.3, so no sample size would give 80% power for both criteria.

The three trade counts from the formula come from:

```powershell
uv run python -c "from forex_prediction.economic_power import independent_trades as f; print(*(round(f(17.1, *case)) for case in ((1.05, 0.5), (1.05, 0.8), (1.0, 0.8))))"
```

## What an inconclusive result means

**It does not prove that the advantage is zero.** With an advantage of 1 pip, the MLP test would miss it more than three times out of four.

**It does not prove that strategies are equivalent.** Equivalence needs a margin chosen before the test and an interval that lies entirely inside it. No margin was chosen here, and the observed intervals are several pips wide.

**It does not support the strategies either.** Low power explains why a real advantage could be missed. It is not evidence that one exists.

## Limiting cases

Synthetic tests in `tests/test_economic_power.py` cover these cases:

| Case | Result | Test |
|---|---|---|
| A single active block | The study cannot answer and never passes the 95% criterion | `test_single_active_block_never_succeeds` |
| No known trades | No study passes, whatever the effect | `test_no_known_trades` |
| Lower limit exactly zero | Not a pass, but counted as near zero | `test_exactly_zero_lower_bound_is_not_a_success`, `test_near_zero_includes_both_ends` |
| 5% is not a whole number of trades | The number removed is rounded up | `test_removal_count_rounds_up` |
| Draws without trades | Counted and left out of the interval | `test_undefined_draws_are_counted` |

In the reported cases, every simulated study could answer and no draw was undefined.

## Comparison with earlier figures

| Figure | Earlier | This page |
|---|---:|---:|
| Trade deviation, gradient boosting, one lot | 17.11 | 17.1082 |
| Trade deviation, MLP, one lot | 16.51 | 16.5079 |
| Weekly correlation and threshold, gradient boosting, one lot | 0.032 and 0.38 | 0.0317 and 0.3817 |
| Weekly correlation and threshold, MLP, one lot | 0.035 and 0.36 | 0.0346 and 0.3626 |
| Undefined draws, logistic regression, blocks of one, two and four weeks | 145, 91, 196 | 145, 91, 196 |
| Active and effective blocks, six series at three lengths | 18 pairs | The same 18 pairs |
| Trades for a mean of 1.05, independent trades | about 1,000 | 1,019 at 50% power, 2,082 at 80% |

There are no unexplained discrepancies. Both deviations divide by the number of trades minus one. Dividing by the number of trades would give 17.08 and 16.47. The trade count differs only because the December review rounded it.

The deviations, the correlations and the 1,000 trades come from the [December review](../analisi-dati-test-2026-12-11.md), and the undefined draws from the [simple rules report](simple-rules.md#uncertainty-of-each-mean). The block counts come from `uv run python docs/superpowers/plans/2026-12-26-issue-66-misure.py conteggi` at commit `477251d`.

## How to reproduce

| Item | Value |
|---|---|
| Revision | `995affbc2a479577f388904479cee6afa6bb0d84`, no uncommitted changes |
| Command | `uv run python scripts/economic_power.py`, about 90 seconds with the training cache. It writes aggregates to the ignored `artifacts/issue66/results.md` |
| Sample | EUR/USD, 1 February to 28 July 2026, 26 weeks including partial ones, known trades of the six simulations. Exact replication requires lawful access to the data |
| Exclusions | A signal without an entry is not a trade. An unknown outcome would stay out of every number. There were none. Weeks without trades stay in as empty blocks |
| Simulation | 4,000 studies per case, seed 42. Each study has 10,000 draws at 26 weeks and 1,000 at longer horizons. The horizons are 1, 2, 4, 8, 16, 32 and 64 times 26 weeks |
| Required weeks | Interpolated between two horizons on a logarithmic scale. A horizon is long enough only if the target is strictly greater than its minimum effect |
| Dependence | 10,000 random reorderings, for the six series together and for each one alone |
| Checks on the worst block, gap from the formula, cost of trimming | `uv run python docs/superpowers/plans/2026-12-26-issue-66-diagnosi.py` at commit `995affb`, about two minutes. It prints aggregates only. The studies with a neutralized block use the same number of studies, draws and seeds |

Both scripts first run reconciliation stages S23 to S26. The main script also recalculates the original intervals and requires them to be identical. If a check fails, it stops without writing. The second script repeats the simulated studies and stops if they do not match the blocks it assigns to them.

## Limitations

- The economic test is one period of about six months, on one currency pair and one broker feed. A simulation cannot add market conditions that the period did not contain.
- The six series share the same prices, and the two simulations of a family share most of their trades. They are not six independent pieces of evidence. There is no correction for multiple comparisons.
- The MLP power is optimistic. One bad block contributes to this in most cases but does not explain all of it.
- Adding the same pips to every trade is a simplification. It affects in particular the probability of passing both criteria.
- Drawing blocks independently ignores any dependence between them that the check could not detect.
- Spreads come from a demo feed, and commissions follow the assumptions of the original experiment.
- A strategy chosen after these analyses needs an independent check on data after 28 July 2026.

## Acceptance criteria

| Id | Request | Outcome | Evidence |
|---|---|---|---|
| 66.1 | Effects, significance, sidedness, power, uncertainty and simulation settings fixed first; assumptions separate from observations; the 1,000 trades explained | Met | [What was fixed in advance](#what-was-fixed-in-advance-and-what-was-observed), [Why 1,000 trades would not be enough](#why-1000-trades-would-not-be-enough) |
| 66.2 | Dependence on economic weeks, partial and empty weeks, three block lengths, effective blocks, undefined draws, sparse series | Met | [Sample and dependence](#sample-and-dependence) |
| 66.3 | Minimum effects and required data with uncertainty, or the reason for not reporting them | Met. Logistic regression, and gradient boosting at four weeks, are too unstable to report | [Minimum detectable effects](#minimum-detectable-effects), [How much data would be needed](#how-much-data-would-be-needed) |
| 66.4 | Precision, positive lower limit and both criteria kept separate; assumed distribution and simulation error stated | Met | [Precision of the mean](#precision-of-the-mean), [Power for the target effects](#power-for-the-target-effects) |
| 66.5 | Limiting cases tested; inconclusive is not equivalent | Met | [Limiting cases](#limiting-cases), [What an inconclusive result means](#what-an-inconclusive-result-means) |
| 66.6 | Plan reviewed first, existing sample, original rules preserved | Met for the plan, sample and rules. Stages S23 to S26 pass; the full S0 to S32 run is part of 66.9 | [How to reproduce](#how-to-reproduce) |
| 66.7 | Synthetic tests, versioned analysis, explained discrepancies | Met | `tests/test_economic_power.py`, `tests/test_economic_power_tables.py`, `tests/test_economic_power_script.py`, [Comparison with earlier figures](#comparison-with-earlier-figures) |
| 66.8 | Findings in English, exploratory, private data kept private | Met | This page contains aggregates only |
| 66.9 | Repository closure checks | **Pending** | `powershell -File scripts/verifica_chiusura.ps1`, to be run after the final review. Its result will be in the closing comment of issue `#66` |
