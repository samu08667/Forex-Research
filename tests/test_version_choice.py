"""Confronti appaiati sulle configurazioni selezionate.

Tutti i valori di questo modulo sono sintetici: due trimestri da due segnali ciascuno, con run costruite
con le dataclass dei moduli di validazione. La probabilità di una run mescola l'indicatore dell'esito con
la distribuzione uniforme, `p = (1 - w) * indicatore + w / 3`, con `w` crescente da un segnale all'altro:
più `w` è piccolo, migliore è il Brier. In forma chiusa l'errore di un segnale vale `2 w² / 3`.
"""

import dataclasses
import math

import numpy as np
import pytest
from synth import ms
from validation_runs import (
    BOOSTING,
    BOUNDS,
    EXPECTED_REFERENCE,
    LOGISTIC,
    LOGISTIC_MISSING_ONE_SIGNAL,
    MLP,
    OUTCOMES,
    boosting_runs,
    logistic_runs,
    mlp_runs,
)

from forex_prediction import blocks, boosting, logistic, mlp, version_choice
from forex_prediction.blocks import (
    BlockInterval,
    CheckOutcome,
    DependenceCheck,
    DurationChoice,
    assign_blocks,
    block_contributions,
    block_interval,
    block_layout,
)
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS
from forex_prediction.version_choice import (
    FAMILIES,
    Candidate,
    FamilyScores,
    PairedScores,
    TrendChoice,
    candidates_table,
    choose_version,
    comparisons,
    paired_scores,
    trend_choice,
)
from forex_prediction.walkforward import MODEL_LIBRARIES, PINNED_LIBRARIES


def _scores():
    return paired_scores(OUTCOMES, LOGISTIC, BOOSTING, MLP, BOUNDS)


# ---- test --------------------------------------------------------------------------------------


def test_paired_scores_use_the_selected_configurations():  # sintetico: C = 0,1 vince sulla base
    s = _scores()
    assert s.families["logistic"].parameters == {"base": {"c": 0.1}, "trend": {"c": 0.1}}
    assert s.families["boosting"].parameters == {
        "base": {"depth": 2, "n_estimators": 50},
        "trend": {"depth": 3, "n_estimators": 50},
    }
    assert s.families["mlp"].parameters == {
        "base": {"hidden": 8, "epochs": 25},
        "trend": {"hidden": 8, "epochs": 10},
    }
    assert list(s.families) == list(FAMILIES) == ["logistic", "boosting", "mlp"]


def test_signals_and_quarters_follow_the_validation_order():
    s = _scores()
    assert s.signal_ms.tolist() == [1100, 1200, 2100, 2200]
    assert s.quarter.tolist() == [0, 0, 1, 1]
    assert s.signal_ms.dtype == np.int64 and s.quarter.dtype == np.int64


def test_series_are_the_selected_run_brier_per_signal():
    # forma chiusa: errore del segnale = 2 w² / 3, con w = 0,1 · (1, 2, 3, 4) per la logistica base con C = 0,1
    s = _scores()
    assert s.families["logistic"].brier["base"].tolist() == pytest.approx(
        [2 / 3 * w**2 for w in (0.1, 0.2, 0.3, 0.4)], abs=1e-15
    )
    # il boosting con trend sceglie profondità 3 e 50 iterazioni: w = 0,09 · (1, 2, 3, 4)
    assert s.families["boosting"].brier["trend"].tolist() == pytest.approx(
        [2 / 3 * w**2 for w in (0.09, 0.18, 0.27, 0.36)], abs=1e-15
    )


def test_series_means_equal_the_run_brier():
    s = _scores()
    chosen = {
        "logistic": {v: logistic.select_c(LOGISTIC[v]) for v in ("base", "trend")},
        "boosting": {v: boosting.select_configuration(BOOSTING[v]) for v in ("base", "trend")},
        "mlp": {v: mlp.select_configuration(MLP.runs[v]) for v in ("base", "trend")},
    }
    for family, f in s.families.items():
        for v in ("base", "trend"):
            assert f.mean[v] == chosen[family][v].brier
            assert f.brier[v].mean() == pytest.approx(f.mean[v], abs=1e-15)


def test_reference_is_the_training_frequencies_per_quarter():
    s = _scores()
    assert s.reference.tolist() == pytest.approx(EXPECTED_REFERENCE)  # calcolato a mano sopra


def test_nine_comparisons_in_order_and_sign():
    s = _scores()
    c = comparisons(s)
    expected_keys = [
        f"{family} {name}"
        for family in FAMILIES
        for name in ("base − riferimento", "trend − riferimento", "base − trend")
    ]
    assert list(c) == expected_keys
    assert len(c) == 9
    for family, f in s.families.items():
        assert np.array_equal(c[f"{family} base − riferimento"], f.brier["base"] - s.reference)
        assert np.array_equal(c[f"{family} trend − riferimento"], f.brier["trend"] - s.reference)
        assert np.array_equal(c[f"{family} base − trend"], f.brier["base"] - f.brier["trend"])


def test_comparison_sign_follows_the_better_forecaster():
    # sintetico: il trend ha w minore, quindi Brier minore: base − trend positivo; il riferimento è peggiore
    c = comparisons(_scores())
    assert (c["logistic base − trend"] > 0).all()
    assert (c["logistic base − riferimento"] < 0).all()


def test_different_signals_raise():
    with pytest.raises(ValueError, match="segnali"):
        paired_scores(OUTCOMES, LOGISTIC_MISSING_ONE_SIGNAL, BOOSTING, MLP, BOUNDS)


@pytest.mark.parametrize("family", FAMILIES)
def test_different_signals_raise_in_every_family(family):
    runs = {
        "logistic": (logistic_runs("drop"), BOOSTING, MLP),
        "boosting": (LOGISTIC, boosting_runs("drop"), MLP),
        "mlp": (LOGISTIC, BOOSTING, mlp_runs("drop")),
    }[family]
    with pytest.raises(ValueError, match="segnali"):
        paired_scores(OUTCOMES, *runs, BOUNDS)


def test_different_labels_raise():
    with pytest.raises(ValueError, match="etichette"):
        paired_scores(OUTCOMES, logistic_runs("labels"), BOOSTING, MLP, BOUNDS)


def test_quarters_not_matching_the_boundaries_raise():
    with pytest.raises(ValueError, match="trimestri"):
        paired_scores(OUTCOMES, LOGISTIC, BOOSTING, MLP, [1000, 2500, 3000])


# ---- scelta della versione (valori sintetici) --------------------------------------------------


def interval(lower, upper, weeks=1, mean=0.002, undefined=0):
    return BlockInterval(weeks, mean, lower, upper, undefined)


@pytest.mark.parametrize(
    "bounds, expected",
    [
        ([(0.001, 0.004)], ("trend", False, False)),
        ([(-0.001, 0.004)], ("base", False, False)),
        ([(0.001, 0.004), (0.002, 0.005)], ("trend", False, False)),
        ([(-0.001, 0.004), (-0.002, 0.005)], ("base", False, False)),
        ([(0.001, 0.004), (-0.0001, 0.004)], ("base", True, False)),
        ([(-0.0001, 0.004), (0.001, 0.004)], ("base", True, False)),
        ([(0.001, 0.004), (math.nan, math.nan)], ("base", False, True)),
        ([(-0.001, 0.004), (math.nan, math.nan)], ("base", False, True)),
        ([(math.nan, math.nan)], ("base", False, True)),
    ],
)
def test_choose_version(bounds, expected):
    intervals = tuple(interval(lo, up, weeks=w) for w, (lo, up) in enumerate(bounds, start=1))
    assert choose_version(intervals) == expected


def test_lower_bound_zero_keeps_base():
    assert choose_version((interval(0.0, 0.004),))[0] == "base"


def test_choose_version_needs_an_interval():
    with pytest.raises(ValueError, match="intervall"):
        choose_version(())


# ---- scelta con serie sintetiche: due trimestri reali di 92 giorni, un segnale al giorno --------

Q_BOUNDS = [ms("2024-08-01 00:00:00"), ms("2024-11-01 00:00:00"), ms("2025-02-01 00:00:00")]
DAY = 86_400_000


def _family(family, base, trend):
    return FamilyScores(
        family,
        {"base": {"p": 1}, "trend": {"p": 2}},
        {"base": base, "trend": trend},
        {"base": float(base.mean()), "trend": float(trend.mean())},
    )


def _synthetic_scores():
    """Segnali a mezzogiorno di ogni giorno di due trimestri; il trend vince per la logistica, perde per il boosting."""
    signal_ms = np.concatenate([np.arange(a + DAY // 2, b, DAY) for a, b in zip(Q_BOUNDS[:-1], Q_BOUNDS[1:])])
    quarter = np.repeat([0, 1], [(b - a) // DAY for a, b in zip(Q_BOUNDS[:-1], Q_BOUNDS[1:])])
    rng = np.random.default_rng(3)  # solo per variare le serie: il seme non è quello della procedura
    n = len(signal_ms)
    reference = 0.70 + 0.02 * rng.standard_normal(n)
    base = 0.65 + 0.02 * rng.standard_normal(n) + 0.03 * quarter  # il secondo trimestre ha un Brier più alto
    families = {
        "logistic": _family("logistic", base, base - 0.01 + 0.002 * rng.standard_normal(n)),
        "boosting": _family("boosting", base + 0.001, base + 0.011 + 0.002 * rng.standard_normal(n)),
        "mlp": _family("mlp", base + 0.002, base + 0.002 + 0.05 * rng.standard_normal(n)),
    }
    return PairedScores(signal_ms.astype(np.int64), quarter.astype(np.int64), reference, families)


SYNTHETIC = _synthetic_scores()


def _expected_interval(scores, family, weeks, **kwargs):
    layout = block_layout(Q_BOUNDS, weeks)
    block = assign_blocks(layout, scores.signal_ms)
    d = comparisons(scores)[f"{family} base − trend"]
    return block_interval(d, block, layout, n_resamples=200, **kwargs)


def test_versions_follow_the_lower_bound_of_each_family():
    choice = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200)
    assert choice.duration.durations == (1,)  # serie senza dipendenza: una sola durata
    assert {f: c.version for f, c in choice.candidates.items()} == {
        "logistic": "trend",
        "boosting": "base",
        "mlp": "base",
    }
    assert [c.family for c in choice.candidates.values()] == list(FAMILIES)


def test_intervals_are_base_minus_trend_at_the_chosen_duration():
    choice = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200)
    for family in FAMILIES:
        assert choice.candidates[family].intervals == (_expected_interval(SYNTHETIC, family, 1),)
    assert choice.candidates["logistic"].intervals[0].lower > 0 > choice.candidates["boosting"].intervals[0].lower


def test_stratified_variant_reaches_the_intervals():
    pooled = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200)
    strat = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200, stratified=True)
    for family in FAMILIES:
        assert strat.candidates[family].intervals == (_expected_interval(SYNTHETIC, family, 1, stratified=True),)
        assert strat.candidates[family].intervals != pooled.candidates[family].intervals


def test_the_dependence_check_runs_on_the_nine_comparisons(monkeypatch):
    seen = []

    def fake(contributions, layout, n_shuffles):
        seen.append((layout.weeks, list(contributions), n_shuffles))
        return DependenceCheck(layout.weeks, 0.1, (), 77, 0.5, CheckOutcome.INDEPENDENT)

    monkeypatch.setattr(blocks, "dependence_check", fake)
    choice = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=33, n_resamples=20)
    assert seen == [(1, list(comparisons(SYNTHETIC)), 33)]
    assert choice.duration.checks[0].defined_shuffles == 77


def _record_contributions(monkeypatch):
    recorded = {}

    def fake(contributions, layout, n_shuffles):
        recorded[layout.weeks] = contributions
        return DependenceCheck(layout.weeks, 0.1, (), 77, 0.5, CheckOutcome.INDEPENDENT)

    monkeypatch.setattr(blocks, "dependence_check", fake)
    return recorded


def test_contributions_deviate_from_the_overall_mean_by_default(monkeypatch):
    recorded = _record_contributions(monkeypatch)
    trend_choice(SYNTHETIC, Q_BOUNDS, n_resamples=20)
    layout = block_layout(Q_BOUNDS, 1)
    block = assign_blocks(layout, SYNTHETIC.signal_ms)
    for name, d in comparisons(SYNTHETIC).items():
        assert np.allclose(recorded[1][name], block_contributions(d, block, len(layout.start_ms)), atol=1e-12)


def test_quarter_mean_variant_centres_each_quarter_on_its_own_mean(monkeypatch):
    recorded = _record_contributions(monkeypatch)
    trend_choice(SYNTHETIC, Q_BOUNDS, n_resamples=20, quarter_mean=True)
    layout = block_layout(Q_BOUNDS, 1)
    block = assign_blocks(layout, SYNTHETIC.signal_ms)
    for name, d in comparisons(SYNTHETIC).items():
        centred = d.copy()
        for q in (0, 1):
            centred[SYNTHETIC.quarter == q] -= d[SYNTHETIC.quarter == q].mean()
        assert np.allclose(recorded[1][name], block_contributions(centred, block, len(layout.start_ms)), atol=1e-12)
    # il secondo trimestre ha un Brier più alto: con la media complessiva i contributi non sono centrati per trimestre
    default = _record_contributions(monkeypatch)
    trend_choice(SYNTHETIC, Q_BOUNDS, n_resamples=20)
    name = "logistic base − riferimento"
    assert not np.allclose(default[1][name], recorded[1][name], atol=1e-6)


def test_quarter_mean_variant_leaves_the_intervals_alone():
    default = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200)
    centred = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=100, n_resamples=200, quarter_mean=True)
    for family in FAMILIES:
        assert centred.candidates[family].intervals == default.candidates[family].intervals


def test_candidate_lists_the_features_and_parameters_of_the_chosen_version():
    choice = trend_choice(SYNTHETIC, Q_BOUNDS, n_shuffles=50, n_resamples=50)
    logistic_candidate, boosting_candidate = choice.candidates["logistic"], choice.candidates["boosting"]
    assert logistic_candidate.version == "trend"
    assert logistic_candidate.features == TREND_COLUMNS
    assert logistic_candidate.parameters == {"p": 2}  # sintetico: la versione con trend ha p = 2
    assert logistic_candidate.library == MODEL_LIBRARIES["logistic"]
    assert boosting_candidate.version == "base"
    assert boosting_candidate.features == BASE_COLUMNS
    assert boosting_candidate.parameters == {"p": 1}
    assert boosting_candidate.library == MODEL_LIBRARIES["boosting"]


def test_candidate_of_the_selected_configurations():
    choice = trend_choice(_scores(), BOUNDS, n_shuffles=50, n_resamples=50)
    c = choice.candidates["mlp"]
    assert c.features == (TREND_COLUMNS if c.version == "trend" else BASE_COLUMNS)
    assert c.parameters == _scores().families["mlp"].parameters[c.version]
    assert c.library == MODEL_LIBRARIES["mlp"]


def test_one_interval_per_duration_in_play():
    # sintetico: due blocchi settimanali in tutto, nessuna coppia di blocchi consecutivi: controllo indeterminato
    choice = trend_choice(_scores(), BOUNDS, n_shuffles=50, n_resamples=50)
    assert choice.duration.durations == (1, 2)
    for c in choice.candidates.values():
        assert [i.weeks for i in c.intervals] == [1, 2]


def test_duration_dependent_and_incomplete_flags_come_from_the_intervals(monkeypatch):
    # sintetico: scala forzata a (1, 2), con la versione con trend vincente solo a 1 settimana
    choice_in = DurationChoice((), (1, 2), False)
    monkeypatch.setattr(version_choice, "duration_choice", lambda series, boundaries, n_shuffles: choice_in)
    seq = iter([interval(0.001, 0.002, 1), interval(-0.001, 0.002, 2)] * 3)
    monkeypatch.setattr(version_choice, "block_interval", lambda *a, **k: next(seq))
    choice = trend_choice(SYNTHETIC, Q_BOUNDS, n_resamples=10)
    for c in choice.candidates.values():
        assert (c.version, c.duration_dependent, c.incomplete) == ("base", True, False)


# ---- tabella dei candidati ---------------------------------------------------------------------


def _table_choice():
    candidates = {
        "logistic": Candidate(
            "logistic",
            "trend",
            ("a", "b"),
            {"c": 0.1},
            "libreria L",
            (BlockInterval(1, 0.0123456, 0.001, 0.0251234, 0), BlockInterval(2, 0.0123456, -0.0005, 0.03, 3)),
            True,
            False,
        ),
        "boosting": Candidate(
            "boosting",
            "base",
            ("a",),
            {"depth": 2, "n_estimators": 50},
            "libreria B",
            (BlockInterval(2, 0.5, math.nan, math.nan, 40),),
            False,
            True,
        ),
    }
    checks = (
        DependenceCheck(1, 0.61234567, ("riga muta",), 9999, 0.5, CheckOutcome.DEPENDENT),
        DependenceCheck(2, math.nan, (), 0, math.nan, CheckOutcome.INDETERMINATE),
    )
    return TrendChoice(DurationChoice(checks, (1, 2), True), candidates)


def _rows(table):
    return [
        [cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("|")
    ]


def test_candidates_table_has_one_row_per_family_and_duration():
    rows = _rows(candidates_table(_table_choice()))
    header = rows[0]
    assert header == [
        "Famiglia",
        "Versione",
        "Feature",
        "Parametri",
        "Libreria",
        "Settimane",
        "Media",
        "Limite inferiore",
        "Limite superiore",
        "Estrazioni indefinite",
        "Note",
    ]
    assert rows[2] == [
        "logistic",
        "trend",
        "a, b",
        "c=0.1",
        f"libreria L, scikit-learn {PINNED_LIBRARIES['scikit-learn']}",
        "1",
        "0.01235",
        "0.00100",
        "0.02512",
        "0",
        "dipende dalla durata; dipendenza persistente a 4 settimane",
    ]
    assert rows[3][5:10] == ["2", "0.01235", "-0.00050", "0.03000", "3"]
    assert rows[4] == [
        "boosting",
        "base",
        "a",
        "depth=2, n_estimators=50",
        f"libreria B, scikit-learn {PINNED_LIBRARIES['scikit-learn']}",
        "2",
        "0.50000",
        "nan",
        "nan",
        "40",
        "confronto incompleto; dipendenza persistente a 4 settimane",
    ]


def test_candidates_table_names_the_pinned_version_of_the_library_package():
    # riga 13: «il nome e la versione esatta della libreria»; pacchetto per famiglia, versione da PINNED_LIBRARIES
    choice = _table_choice()
    for family, package in (("logistic", "scikit-learn"), ("boosting", "scikit-learn"), ("mlp", "numpy")):
        candidate = dataclasses.replace(choice.candidates["logistic"], family=family, library=MODEL_LIBRARIES[family])
        rows = _rows(candidates_table(TrendChoice(choice.duration, {family: candidate})))
        assert rows[2][4] == f"{MODEL_LIBRARIES[family]}, {package} {PINNED_LIBRARIES[package]}"


def test_candidates_table_lists_every_dependence_check():
    rows = _rows(candidates_table(_table_choice()))
    assert rows[5] == [
        "Settimane",
        "Massimo osservato",
        "Soglia",
        "Rimescolamenti definiti",
        "Serie indefinite",
        "Esito",
    ]
    assert rows[7] == ["1", "0.61235", "0.50000", "9999", "riga muta", "dipendente"]
    assert rows[8] == ["2", "nan", "nan", "0", "nessuna", "indeterminato"]
    assert len(rows) == 9


def test_candidates_table_has_no_note_when_nothing_is_flagged():
    candidate = Candidate(
        "mlp", "base", ("a",), {"hidden": 8}, "L", (BlockInterval(1, 0.1, 0.0, 0.2, 0),), False, False
    )
    choice = TrendChoice(
        DurationChoice((DependenceCheck(1, 0.1, (), 5, 0.2, CheckOutcome.INDEPENDENT),), (1,), False),
        {"mlp": candidate},
    )
    assert _rows(candidates_table(choice))[2][-1] == ""
