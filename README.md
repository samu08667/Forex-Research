# Forex Research

Can a machine learning model predict which of two price levels EUR/USD will reach first within four hours, and does trading on that forecast make money after costs?

This repository contains the protocol, code, tests and results of my first experiment on that question. I set the goals and the rules. AI agents wrote the code and the tests.

**Short answer:** the models learned something about *when* the price moves, but showed no clear ability to predict *which way*. The trading strategy failed both of the profitability criteria set before the test.

![Paired forecast comparisons on 9,368 signals](docs/research/figures/forecast-comparisons.svg)

## Results

| Question | Result |
|---|---|
| Which model ranked first? | The multilayer perceptron (MLP), with a mean Brier score of 0.58059 on 9,368 forecasts. Lower is better. |
| Did it beat a simple benchmark? | It beat overall historical frequencies (0.63017). Frequencies by time of day scored 0.57609, slightly better than the MLP. The 95% interval for that difference includes zero. |
| Could the models predict direction? | On the 4,781 forecasts where the price reached a level, none did demonstrably better than 50/50. |
| Was the strategy profitable? | It made +8.90 net pips over 212 trades, or +0.04 per trade, with a 95% interval from −2.37 to +2.50. Without its best 11 trades the total was −265.41 pips. |

Six months of trades are too few to rule out a small advantage. The [final report](docs/research/final-report.md) covers the method, the follow-up analyses and the limitations.

## How AI agents were used

I decided what to measure and approved the plans. Agents implemented them, wrote the tests and reviewed each other's work. I did not read or independently verify the generated code.

[Working with AI agents](docs/ai-workflow.md) shows the instructions they followed, three real work plans and a log comparing two AI reviewers on the same changes.

## Where to look

| Path | Contents |
|---|---|
| [`docs/research/final-report.md`](docs/research/final-report.md) | Final report, in English |
| [`docs/research/`](docs/research/) | Follow-up analyses, in English, and the reviewer log, in Italian |
| [`docs/primo-esperimento.md`](docs/primo-esperimento.md) | Original protocol, in Italian |
| [`docs/adr/`](docs/adr/) | 30 decision records, in Italian |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Project terms, in Italian |
| [`docs/ai-workflow.md`](docs/ai-workflow.md) | How the work with AI agents was organized |
| [`src/forex_prediction/`](src/forex_prediction/) | Data preparation, models, simulations and checks |
| [`scripts/`](scripts/) | Analysis and verification commands |
| [`tests/`](tests/) | Tests and the recorded results they compare against |

Identifiers in the code are in English. Comments and docstrings are in Italian.

## Running the checks

You need [uv](https://docs.astral.sh/uv/) and Python 3.14 or later.

```console
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -m "not archive and not source"
```

These tests use synthetic data. They check the code, but they do not reproduce the published numbers.

## What this copy leaves out

This is a cleaned copy of a private repository, with a new Git history.

- **Market data.** The broker ticks and bars are private, so the results cannot be recalculated from this repository alone. Individual quotes were also removed from the documents and tests. The price differences needed to explain the method remain.
- **Data import.** The import command is disabled because it can delete existing folders. The code remains for reference and for the synthetic tests.
- **Work history.** The original commits, tickets, discussions and 26 of the 29 work plans are not included. Commit hashes and issue numbers in the documents refer to the private repository.

The project is closed. It is a record of an experiment, not trading software or financial advice.

No open-source license is granted.
