# Review standards

> **AI translation.** This page was translated with AI, specifically so that English readers can understand the review rules I used in Italian. [`CODING_STANDARDS.md`](../../CODING_STANDARDS.md) is the reference if anything differs.

These are the rules a reviewer applies to every diff. `ruff` and the tests already check the mechanical ones, through the `.githooks/pre-push` hook and CI. This page covers what requires judgment. For every violation, cite the file and line. Formatting and line length are enforced by `ruff format` and `ruff check`, so they are not findings.

## Code

- Identifiers are in English. Docstrings and comments are in Italian.
- `tests/test_no_duplicate_functions.py` finds copies of a top-level function: the same body, even with different argument names or another docstring (ADR 0018, ADR 0020). What remains is judgment about helpers that are almost the same, for example across `logistic.py`, `boosting.py` and `mlp.py`. They are imported or moved to a shared module, not copied. A near copy is an Important finding, not a minor one. If the copies differ in one value, such as the number of decimals, they are merged with that value as a parameter.
- `tests/test_single_constructor.py` finds a record in `src/` with at least 8 fields that is built in more than one module (ADR 0022, decision 1). Smaller records are left to judgment, as are calculations repeated with the same calls, for example two functions that prepare `training_mask` and the average results at expiry. For each new function of this kind, use `grep` to look for an existing one, including outside the diff.
- Expected values (counts, Brier scores) are kept only in `tests/expected_issue2.json`, and tests that use them read them from there. A test with synthetic values says so in a comment. A synthetic test of a reconcile stage builds its own dictionary of expected values. If it starts from the real one and removes or changes keys, it breaks when a task records a new value.
- An assertion checks the expected value, not a property that a wrong result would also satisfy.
- An optimization (shortening a window, a cache, an early filter) has a test that fails if the optimization is removed. Identical results are not enough to protect it.
- When reviewing a cache or a stored value, ask what state produced the value and whether the key describes exactly that state: code that was loaded rather than code on disk, files read during the calculation, environment variables.
- A test for a branch or parameter fails if the branch is removed or the parameter is ignored. A test required by the plan that does not do this is still a finding. The coverage step in `scripts/verifica_chiusura.ps1` finds lines and branches in the diff that no test runs (ADR 0022, decision 4). What remains here is a test that runs the branch but would not fail if it were removed, which `scripts/mutation_check.py` can prove (ADR 0030, decision 2).
- A reconcile stage compares the expected value with a quantity calculated from the data in a way that does not depend on the expected value. A check that is true by construction, such as a sum of expected values or an equality between two counts of the same set, is a finding, even when the plan requires it.
- If a reconcile stage takes only one branch on the real data, for example because every candidate uses the base version, the opposite branch has a synthetic test. A passing stage does not prove that branch.

## Glossary and ADRs

- An entry in `docs/GLOSSARY.md` has the form described in `docs/agents/domain.md:10-13`. An entry that does not follow it is a finding. `tests/test_glossary_quantities.py` finds quantities (thresholds, numerical examples) in the text of an entry (ADR 0022, decision 2).
- All evidence cited in an ADR (alternatives compared, counts, times) names the test or command that reproduces it and the commit on which it ran, to be compared with the commits in the diff. `scripts/collect_count.ps1` counts the tests collected at a commit. Evidence from the commit that adds the ADR cites it as "the commit that adds this ADR", which `git log --diff-filter=A -- docs/adr/NNNN-*.md` finds, because its SHA does not yet exist while the ADR is being written. A file in `artifacts/`, outside git, is cited only if it is the output of the run that gave the stated result. An earlier or failed run is cited only as such. A claim without evidence is rewritten as a choice, with its reason.
- A new ADR that concerns a glossary term appears in that term's entry ("Codice: ADR N"). A list of files in an ADR (importers, callers) is complete and cites the `grep` that produces it. It names files and functions, without line numbers. `grep` gives the lines, and line numbers written in the ADR go out of date with the first change to the file.
- A decision that contradicts an existing ADR cites it and explains why it is being reconsidered.
- A new citation of the specification in an ADR includes the fragment of quoted text (ADR 0013, decision 3). `tests/test_spec_citations.py` checks the number and the fragment.
