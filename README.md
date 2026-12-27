# Forex-Research

*How I learned to manage a research project on my own with AI agents.*

## Why I started this project

Before starting this project, I'd already tried to build a trading bot with AI. I'd managed to develop a trading strategy, but I'd also accumulated a lot of unnecessary code and made several decisions I later regretted.

I'd started without a plan.

This time, I wanted to see how much I could accomplish with AI's help if I took the time to organize the work properly.

I chose to investigate whether machine learning could help me find a profitable trading strategy for EUR/USD.

## How I worked with AI agents

I dedicated an entire conversation to planning the experiment before development began.

I then broke the project down into GitHub tickets, opening a separate conversation for each one. The main agent proposed a plan, and I decided whether to approve it or request changes.

| Me | AI agents |
|---|---|
| Defined the research objectives | Proposed methods and explained alternatives |
| Organized the work into tickets | Prepared implementation plans |
| Approved plans or requested changes | Wrote the code and tests |
| Made the final decisions | Reviewed each other's work and investigated potential errors |

I didn't personally read the code the agents wrote. I understood the overall logic of the experiment, but I couldn't independently verify that every part of it had been implemented correctly.

Along the way, I experimented with reusable skills, independent code reviews, retrospectives and automated workflows in T3 Code.

**[Working with AI agents](docs/ai-workflow.md)** — Explore the instructions I used, three original work plans and a comparison of two AI reviewers across seven reviews.

## The EUR/USD experiment

Using more than 88 million historical price quotes, I compared three machine learning models.

- Logistic regression
- Gradient boosting
- A neural network

Every 15 minutes, whenever conditions allowed, the models estimated the probability of EUR/USD reaching an upper price threshold first, reaching a lower one first, or reaching neither within four hours.

A predefined trading strategy used those probabilities to decide whether to buy, sell or do nothing. All trades were simulated.

## What the results showed

Across 9,368 forecasts, the neural network achieved the lowest average prediction error among the three models. A simple benchmark based on the time of day performed slightly better, although the difference was too small to draw a firm conclusion.

None of the three models demonstrated a directional advantage over a 50/50 forecast when either threshold was reached.

The neural network's trading strategy produced the following results over six months at a fixed trade size.

| Metric | Result |
|---|---:|
| Simulated trades | 212 |
| Total after costs | +8.90 pips |
| Average per trade | +0.04 pips |
| 95% confidence interval for the average | −2.37 to +2.50 pips |
| Total excluding the best 5% of trades | −265.41 pips |

The strategy failed both profitability criteria I'd established before the test.

**The experiment did not establish a profitable trading strategy after costs.**

[Read the full research report](docs/research/final-report.md) for the methodology, additional analyses and limitations.

## What I learned

I learned how to turn an idea into a plan, divide the work into manageable tasks and coordinate several AI agents.

I also made mistakes. I gave the agents too much freedom over the software architecture, tried to automate too much at once and gradually lost sight of how the different parts of the project fit together.

Perhaps my biggest mistake was realizing too late that I'd asked the models a question that only partly addressed my original goal.

![Two hypothetical purchases of EUR/USD. Both trades expire without hitting a threshold. The first gains 8 pips after costs and the second loses 7.](docs/figures/two-trades.svg)

In both examples, I buy EUR/USD at 1.1000. The price stays between the thresholds for four hours. One trade makes money and the other loses money. For training purposes, I'd given them the same label.

If I were starting over today, I'd ask another agent to challenge my reasoning before writing any code.

There's one question in particular I'd want it to answer.

> Suppose everything works as planned. Can you give me an example where I get to the end of the project and still can't answer the question I started with?

**[How one project taught me to use AI better](https://medium.com/@salutini.samuele/how-one-project-taught-me-to-use-ai-better-85b695059564)** — Read the full story of how I worked with AI agents, the mistakes I made and what I'd do differently.

## Project status and reproducibility

This project is closed. This repository is a curated copy of the original private repository, with a new Git history.

The original tick data, broker bars, per-signal archives and training cache remain private. The data import command has been disabled. Reproducing the numerical results requires access to the original data.

References to historical commits and GitHub issues belong to the private repository.

## Explore the repository

| Resource | Description |
|---|---|
| [Working with AI agents](docs/ai-workflow.md) | Agent instructions, work plans and review process |
| [Research report](docs/research/final-report.md) | Experimental design, results and limitations |
| [Additional research](docs/research/) | Follow-up analyses and supporting evidence |
| [English guide](docs/en/index.md) | AI-assisted translations and summaries of the original Italian documents |
| [Decision records](docs/adr/) | 30 records documenting project decisions |
| [Source code](src/) | Data preparation, predictive models and trading simulations |
| [Tests](tests/) | Automated tests and expected results |
