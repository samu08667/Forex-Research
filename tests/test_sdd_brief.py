"""Test di `scripts/sdd_brief.py` (ADR 0022, decisione 3). Piani e brief sono sintetici."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("sdd_brief", ROOT / "scripts" / "sdd_brief.py")
sdd_brief = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sdd_brief)

PLAN = (
    "# Piano\n\n## Decisioni che il piano fissa (confermate)\n\n"
    "- **D1 Uno → ADR 0001, decisione 1.** primo\n- **D2 Due → solo piano.**\n  - dettaglio\n"
    "- **D3 Tre → ADR 0002, decisione 4.** terzo\n- **D10 Dieci → ADR 0002, decisione 5.** decimo\n"
    "- **D11 Senza destinazione.** ADR 0003, decisione 1 sta dopo il titolo\n\n"
    "## Global Constraints\n\n- vincolo A\n- vincolo B\n\n---\n\n### Task 1\n"
)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Decisioni: D1.", [1]),
        ("Decisioni: D2, D4, D5, D6.", [2, 4, 5, 6]),
        ("Decisioni: D1–D3. **Revisore sul modello della revisione finale.**", [1, 2, 3]),
        ("Decisioni: D7, D10.", [7, 10]),
    ],
)
def test_cited_decisions(line, expected):
    assert sdd_brief.cited(f"### Task\n\n{line}\n") == expected


def test_brief_without_decisions_cites_none():
    assert sdd_brief.cited("### Task\n\nnessuna riga\n") == []


def test_complete_appends_constraints_and_cited_decisions_only():
    text, wanted = sdd_brief.complete(PLAN, "### Task 1\n\nDecisioni: D2, D10.\n")
    assert wanted == [2, 10]
    assert text == (
        "### Task 1\n\nDecisioni: D2, D10.\n\n## Global Constraints (dal piano)\n\n- vincolo A\n- vincolo B\n\n"
        f"## Decisioni citate\n\n{sdd_brief.CITE_DESTINATION}\n- **D2 Due → solo piano.**\n  - dettaglio\n"
        "- **D10 Dieci → ADR 0002, decisione 5.** decimo\n"
    )


def test_brief_without_decisions_says_so():
    text, wanted = sdd_brief.complete(PLAN, "### Task 2\n")
    assert wanted == []
    assert text.endswith("## Decisioni citate\n\n(il task non cita decisioni)\n")


def test_plan_without_decisions_is_an_error():
    with pytest.raises(ValueError, match="Decisioni"):
        sdd_brief.complete("## Global Constraints\n\n- vincolo\n", "### Task 1\n")


def test_missing_decision_is_an_error():
    with pytest.raises(ValueError, match="D4"):
        sdd_brief.complete(PLAN, "Decisioni: D3, D4.\n")


def test_plan_without_constraints_is_an_error():
    with pytest.raises(ValueError, match="Global Constraints"):
        sdd_brief.complete("## Decisioni\n\n- **D1 Uno.**\n", "Decisioni: D1.\n")


def test_main_rewrites_the_brief(tmp_path, capsys):
    plan, brief = tmp_path / "plan.md", tmp_path / "task-1-brief.md"
    plan.write_text(PLAN, encoding="utf-8")
    brief.write_text("### Task 1\n\nDecisioni: D1.\n", encoding="utf-8")
    assert sdd_brief.main([str(plan), str(brief)]) == 0
    assert brief.read_text(encoding="utf-8").endswith("- **D1 Uno → ADR 0001, decisione 1.** primo\n")
    assert capsys.readouterr().out.strip().endswith("righe; decisioni D1")


def test_main_leaves_the_brief_on_error(tmp_path, capsys):
    plan, brief = tmp_path / "plan.md", tmp_path / "task-1-brief.md"
    plan.write_text(PLAN, encoding="utf-8")
    brief.write_text("Decisioni: D9.\n", encoding="utf-8")
    assert sdd_brief.main([str(plan), str(brief)]) == 1
    assert brief.read_text(encoding="utf-8") == "Decisioni: D9.\n"
    assert "D9" in capsys.readouterr().err


def test_decision_without_destination_is_copied_as_it_is():
    text, wanted = sdd_brief.complete(PLAN, "Decisioni: D1, D11.\n")
    assert wanted == [1, 11]
    assert text.endswith("- **D11 Senza destinazione.** ADR 0003, decisione 1 sta dopo il titolo\n")


def test_main_accepts_the_line_printed_by_task_brief(tmp_path, capsys):
    plan, brief = tmp_path / "plan.md", tmp_path / "task-1-brief.md"
    plan.write_text(PLAN, encoding="utf-8")
    brief.write_text("### Task 1\n\nDecisioni: D1.\n", encoding="utf-8")
    assert sdd_brief.main([str(plan), f"wrote {brief}: 3 lines\n"]) == 0
    assert brief.read_text(encoding="utf-8").endswith("primo\n")


def test_main_reports_a_missing_brief_in_one_line(tmp_path, capsys):
    plan = tmp_path / "plan.md"
    plan.write_text(PLAN, encoding="utf-8")
    assert sdd_brief.main([str(plan), str(tmp_path / "manca.md")]) == 1
    assert capsys.readouterr().err == f"{tmp_path / 'manca.md'}: file non trovato\n"
