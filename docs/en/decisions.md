# Decision records

> **AI translation.** These short summaries were written with AI, specifically so that English readers can understand the decisions I documented in Italian. The [Italian records](../adr/) contain the full rules and evidence, and are the reference if anything differs.

An architecture decision record, or ADR, keeps a decision and its reasons in one place. In this project the records also cover statistical and trading rules.

## Data and forecasts

| Record | What was decided |
|---|---|
| [0001 Signal reconstruction](../adr/0001-ricostruzione-segnali-issue-2.md) | How to convert server time to UTC, treat gaps and trading hours, set the barriers and determine each outcome. Where the protocol left room for interpretation, the rules chosen were those that reproduced its expected counts. |
| [0002 Inputs and time bands](../adr/0002-indicatori-e-fascia-oraria.md) | How to calculate session holidays, keep the daily trend across market closures and build the time-band benchmark. |
| [0004 Logistic regression](../adr/0004-regressione-logistica.md) | Exact library versions, convergence rules and input scaling. Scaling uses training data only. |
| [0005 Gradient boosting](../adr/0005-gradient-boosting.md) | Tree settings and starting probabilities. The 50, 100 and 200 iteration results come from the same training run. |
| [0006 Neural network](../adr/0006-rete-neurale-multistrato.md) | A small network implemented directly in NumPy, with fixed initialization, training order and rules for longer training. |
| [0009 One version per family](../adr/0009-versione-per-famiglia.md) | How to choose between base and trend inputs using weekly blocks. All three families kept the base version. Two trend versions were declared in advance as secondary comparisons. |
| [0016 Predictive ranking](../adr/0016-classifica-del-test-predittivo.md) | How to train once before the test, rank the three candidates and report both benchmarks. It also records the calendar exceptions found in the test period. |
| [0027 Retrospective comparisons](../adr/0027-confronti-predittivi-retrospettivi.md) | How to label comparisons made after the results were known, so that they cannot change the original ranking. It adds benchmarks based on barrier distance. |

## Trading simulations

| Record | What was decided |
|---|---|
| [0007 Life of a trade](../adr/0007-vita-di-un-trade-a-un-lotto.md) | Entry, exit, costs and direction for the fixed-lot simulation, including quotes with the same timestamp and unknown results. |
| [0008 The €1,000 account](../adr/0008-conto-da-1000-euro-e-confronto.md) | How to choose the volume within the risk and margin limits, and how to compare the account with the fixed lot. |
| [0015 Six validation simulations](../adr/0015-sei-simulazioni-e-blocchi-dei-pip.md) | Two simulations for each candidate, carrying positions and balances across quarters. It also sets the block length for uncertainty in net pips. |
| [0019 Economic test](../adr/0019-test-economico-indipendente.md) | How to restart the six simulations on the final period, measure drawdown at each quote and apply the two economic criteria. |

## Checking the experiment

| Record | What was decided |
|---|---|
| [0003 Paths, clock and diagnostics](../adr/0003-percorsi-orologio-diagnostica.md) | One definition of the project folder, an explicit limit on supported years and error details that show where a result differs. |
| [0010 Reconciliation modules](../adr/0010-reconcile-in-moduli-per-gruppi-di-fasi.md) | Splitting a file of 1,858 lines into modules without changing its behavior. |
| [0012 Replay at the signal](../adr/0012-riproduzione-al-segnale.md) | The replay uses earlier ticks to reconstruct selected validation decisions, then checks entry on the first available quote. It compares both steps with the full run. Both use the same historical calendar, so the replay cannot detect [calendar exceptions determined later](../research/final-report.md#84-information-availability-at-signal-time). |
| [0021 Replay on the test periods](../adr/0021-riproduzione-sui-periodi-di-test.md) | Extending the same check to the predictive and economic tests. |
| [0026 Closing the main protocol](../adr/0026-chiusura-della-specifica-madre.md) | Final checks S29 to S32 on totals, training boundaries, a worked example and the simulations, plus the closing summary. |

## Code quality

| Record | What was decided |
|---|---|
| [0011 Size limits and moved code](../adr/0011-limiti-di-dimensione-e-confronto-del-codice-spostato.md) | Limits on function and module size, and a tool to confirm that moved code has not changed. |
| [0013 Checked protocol citations](../adr/0013-citazioni-della-specifica-controllate.md) | A test that checks references from code and documents to lines in the protocol. |
| [0017 Checks after ticket 12](../adr/0017-controlli-automatici-dalla-retrospettiva-del-12.md) | Automatic checks on glossary references and a single way to read configuration files. |
| [0018 Copied functions](../adr/0018-guardia-sulle-funzioni-copiate.md) | A test that rejects the same function in two modules. |
| [0020 Checks after ticket 13](../adr/0020-controlli-dalla-retrospettiva-del-13.md) | Stricter detection of copied functions, no imports of private names and reproducible commands for measurements. |
| [0022 Checks after ticket 44](../adr/0022-controlli-dalla-retrospettiva-del-44.md) | Shared instructions for subagents and coverage checks on changed code. |
| [0025 Checks after ticket 49](../adr/0025-controlli-dalla-retrospettiva-del-49.md) | Checking references to decisions across the repository and generating the closing summary automatically. |

## Working process

| Record | What was decided |
|---|---|
| [0014 Training cache](../adr/0014-cache-degli-addestramenti.md) | Reusing trained models only when their data, code and libraries are unchanged. |
| [0023 Incremental closing check](../adr/0023-verifica-di-chiusura-incrementale.md) | Repeating only the checks that a change could affect. Doubtful cases still trigger the full check. |
| [0024 One training run per full check](../adr/0024-un-solo-addestramento-nella-verifica-completa.md) | Sharing freshly trained models between reconciliation and tests. Later revised by ADR 0028. |
| [0028 Faster closing check](../adr/0028-verifica-di-chiusura-piu-veloce.md) | The closing check skips repeated calculations. If models need retraining, it trains them first. Reconciliation and the test suite then run in parallel. |
| [0029 Fewer documents](../adr/0029-meno-documenti-e-test-veloci-in-parallelo.md) | Writing new records only for rules that apply beyond one ticket, and pausing new automatic checks unless an error could change a number. |
| [0030 Rules after ticket 58](../adr/0030-regole-dalla-retrospettiva-del-58.md) | Linking every ticket request to a task and deliberately introducing errors to see whether the tests detect them. |
