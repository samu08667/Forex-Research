# Agent instructions

> **AI translation.** This page was translated with AI, specifically so that English readers can understand the instructions I used in Italian. [`CLAUDE.md`](../../CLAUDE.md) is the reference if anything differs.

> **Historical document.** These are the instructions the agents followed in the original private repository. The project is closed. Its tickets, dataset and archive are not part of this copy, so procedures that need them cannot be run here.

## Agent skills

### Issue tracker

Tickets and specifications were managed in GitHub Issues in the private repository. Before reading or commenting on a ticket with `gh`, read `docs/agents/issue-tracker.md`.

### Triage labels

To classify tickets, use the five labels described in `docs/agents/triage-labels.md`.

### Domain docs

Before working on any area of the project, read `docs/agents/domain.md`. The glossary (`docs/GLOSSARY.md`) and ADRs (`docs/adr/`) are the only source of terms and rules, whichever skill is being used, including Superpowers.

### Review

Anyone reviewing a diff, including a reviewer subagent, applies `CODING_STANDARDS.md`.

### Double final review: Opus and Astra (trial)

After finishing a non-trivial code change, and before declaring it complete, the coordinator has it reviewed separately by Opus and Astra. For a ticket, this double review is the final review of the whole diff, before `scripts/verifica_chiusura.ps1`. Reviews of individual tasks stay as they are.

1. Fix the diff in a commit and write one brief for both reviewers: the original request or ticket, the starting and final commits, the tests run and their results, and the glossary terms and ADRs that concern the change. Ask them to apply `CODING_STANDARDS.md`, to report only concrete problems with file, line and severity (Critical, Important, Minor), and not to modify anything or start other agents.
2. Start Astra first, with T3 Code's `delegate_task`: `mode` "async", `role` "review", `target` with `providerInstanceId` "codex", `model` "gpt-6.3-astra" and `options` `{"reasoningEffort": "high"}`. Then start Opus, with a new subagent and the same brief. Neither receives the other's findings.
3. Do not fix anything until you have both reports. A finding is valid only with evidence: a failing test, a command and its output, or text from the ticket, specification or an ADR that the code contradicts. If you reject a Critical or Important finding, show it to the user with the reason. The user decides.
4. Before making corrections, record the outcome in `docs/research/prova-revisori.md`, following the rules written there. Then fix all valid findings together.
5. Do at most one second round, only if the corrections are substantial, with the reviewer that found the most serious problem. Findings from that round are not entered in the log.
6. If `delegate_task` or Astra is unavailable, tell the user. Do not replace it with another model. That change is not entered in the log.

The user decides which reviewer to keep, and when. Report the totals when asked. Skip the double review for questions, documentation-only changes and minimal edits. If you are a subagent or a reviewer, do not start it.

## Working conventions

- Start from the ticket and the existing code. In the main specification, #1, read the sections the ticket touches (`docs/primo-esperimento.md`; get the index with `grep -n '^#'`). For a long file, read the map first (`grep -n '^def \|^class \|^    def '`; for an ADR, `grep -no '^## .*\|^[0-9]*\. \*\*[^*]*\*\*' docs/adr/NNNN-*.md`), then the parts you need. Stop at the plan for review before writing code, after running `uv run ruff format` on the plan. The pre-commit hook also checks code blocks in `.md` files.
- Read the whole ticket yourself. An Explore subagent gathers the specification, ADRs and existing code using the maps above. Its summary, under 150 lines, quotes with line numbers only the passages on which the plan depends. It lists the sections read and discarded, one line each, with the reason. Reread the quoted lines before writing the plan.
- A ticket that moves code without changing its logic proves it with `scripts/same_code.py` (ADR 0011).
- Citations of the form "riga N della specifica" (line N of the specification) in code and ADRs refer to `docs/primo-esperimento.md` and include a fragment of the quoted text (`riga 532: «…»`, ADR 0013). Get the index of sections with `grep -n '^#'`.
- `docs/GLOSSARY.md`, in the format described in `docs/agents/domain.md`, receives only new terms used in the code, not every term in the ticket (ADR 0029).
- Write a new ADR only when changing or setting a rule that also applies outside the ticket. In that case it is required even if a skill already saves specifications or plans elsewhere, for example in `docs/superpowers/`. The method, choices and results of a single analysis belong in its report in `docs/research/` (ADR 0029).
- Until #66 is closed, a retrospective does not add new automatic checks, except for an error that changed, or would have changed, a number (ADR 0029).
- Every subagent's brief includes the glossary terms and ADRs relevant to its task. Before writing or carrying out a plan with subagents, read `docs/agents/sdd.md`. If you write the code yourself, first read the sections "Prima di scrivere" (Before writing) and "Mentre scrivi" (While writing) in `docs/agents/sdd-implementer.md`.
- Expected values (counts, Brier scores) are kept in `tests/expected_issue2.json`.
- A rule the specification does not set must be decided by testing the alternatives against the counts in the specification, and recorded with the evidence: in a new numbered ADR if it also applies outside the ticket, otherwise in the report on the analysis. Thresholds and times set by a plan are also measured before being written down, with times measured in a process running alone. The same applies to a value from `tests/expected_issue2.json` that the plan uses with a meaning different from that of its key. Evidence in an ADR or report gives the command and the commit on which it ran. The measurement script is committed before it is cited (ADR 0020).
- If the ticks show a calendar exception not listed in the specification, stop and ask. Do not add it to `config/calendar_exceptions.csv` on your own.
- Before a ticket is closed, the closing check must pass in addition to the `.githooks/pre-push` hook: `powershell -File scripts/verifica_chiusura.ps1` (exit code 0). Run it after the final review and its corrections. The script chooses on its own (ADR 0023) between the full check and the incremental one. In the full check, models are retrained only if one of their inputs has changed, then reconcile and pytest run together (ADR 0028), with coverage of the diff. The incremental check reuses the reconcile result from the last recorded full check. `-Completa` forces the full check.
- During development, the fast suite is `uv run pytest -q -n 4 --dist loadgroup --no-loadscope-reorder -m "not slow"`. It runs in four processes (ADR 0030) and skips tests that train the models. The cache in `data/cache/` (ADR 0014) avoids retraining from one process to the next.
- In the closing comment on a ticket, report the first line of the closing-check summary, the outcome for each criterion and the PowerShell commands to reproduce it.
- The `data/eurusd` dataset is not in git. In the original, it was rebuilt with `uv run forex-issue2 ingest`. The command is disabled in this copy.
