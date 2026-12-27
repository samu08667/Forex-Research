# Working with AI agents

I am not a programmer. I used AI agents to write the code, the tests and the technical documentation for this experiment. This page explains how the work was divided and where to find real examples. Most of the linked files are in Italian and are kept as historical documents.

## Who did what

| Me | AI agents |
|---|---|
| Chose the question and the goals | Proposed methods and explained alternatives |
| Approved or changed each plan | Wrote the plans, the code and the tests |
| Decided on open rules and disputed findings | Reviewed the code and checked each other's findings |

I followed the logic of the experiment, but I did not read the code. The tests and reviews reduce the risk of errors. They do not replace an independent human review.

## From ticket to result

1. A ticket described one piece of work and its acceptance criteria. Each ticket had its own conversation.
2. The main agent read the ticket and the existing decisions, then proposed a plan.
3. I approved the plan or asked for changes before any code was written.
4. The agents implemented the plan and tested it. For larger tickets, the main agent assigned tasks to subagents.
5. Reviewers examined the complete change. The findings had to be backed by evidence, such as a failing test or a contradicted rule.
6. A final check ran before the ticket was closed.

## The instructions

| File | Purpose |
|---|---|
| [`CLAUDE.md`](../CLAUDE.md) | General instructions for every agent working on the project |
| [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) | What reviewers had to look for beyond the automatic checks |
| [`docs/agents/`](agents/) | Rules for subagents, reviewers, tickets and documentation |
| [`docs/adr/`](adr/) | Decisions that had to remain valid from one conversation to the next |
| [`.githooks/`](../.githooks/) and [`.github/workflows/`](../.github/workflows/) | Checks that ran before a push and on GitHub |

## Three work plans

The private repository contains 29 plans. These three show different kinds of work.

| Plan | Why it is here |
|---|---|
| [Economic test](superpowers/plans/2026-12-10-issue-13-test-economico.md) | Turns the profitability rules into tasks and tests |
| [Replay at signal time](superpowers/plans/2026-12-11-issue-44-riproduzione-periodi-di-test.md) | A long plan divided among subagents. It checks whether past decisions used information that was not yet available |
| [Forecast comparisons](superpowers/plans/2026-12-22-issue-57-confronti-predittivi.md) | A much shorter plan for one of the follow-up analyses |

The other files in that folder are measurement scripts cited by the reports and decision records.

## Two reviewers on the same change

For seven final reviews, Claude Opus 5.6 and Astra 6.3 examined the same version of the code with the same instructions. Neither saw the other's findings.

| Confirmed findings | Count |
|---|---:|
| Found only by Astra | 40 |
| Found only by Opus | 15 |
| Found by both | 7 |

Seven reviews are too few to say which model is better. The agent that judged the findings was also an Opus model, and errors missed by both reviewers are not counted. The [review log](research/prova-revisori.md) records each finding, its severity and the evidence.

## What I would change

The rules and documents grew too much. For a while, almost every retrospective added another check. [ADR 0029](adr/0029-meno-documenti-e-test-veloci-in-parallelo.md) records the decision to cut back.
