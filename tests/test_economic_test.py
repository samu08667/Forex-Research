"""Test economico indipendente: fine del periodo, segnali ammessi e `Pipeline` economica (issue #13)."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from synth import BOUNDARIES, economic_trades, make, ms, pip_interval, session_closing_at, world
from trade_paths import DEFINED_MEAN, LONG_P, MIN, NO_ROLLOVER, T, lane, signal_barriers

from forex_prediction.account import INITIAL_BALANCE_EUR, load_volume_specs, simulate_account
from forex_prediction.brier import ECONOMIC_BOUNDARIES, ECONOMIC_END_MS, TEST_END_MS, TrainingSet
from forex_prediction.candidate_models import QuarterModel
from forex_prediction.economic_test import (
    EconomicCriteria,
    TrimmedTotal,
    candidate_specs,
    economic_criteria,
    economic_fit_problems,
    economic_inputs,
    first_ranked,
    fit_economic_models,
    known_blocks,
    lower_bound_reading,
    trimmed_total,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.pip_blocks import pip_intervals
from forex_prediction.predictive_test import ModelSpec, PredictiveFit, load_model_specs
from forex_prediction.reconcile import Pipeline, dev_slice_problems
from forex_prediction.reconcile.core import DEV_END_MS, FIRST_SIGNAL_MS
from forex_prediction.trading_calendar import find_unlisted_gaps, grid_signals
from forex_prediction.validation_simulations import SIMULATIONS, executed_trades, simulate_validation
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import VERSIONS, iso_utc


def test_end_ms_admits_expiry_at_the_last_tick_and_cuts_the_next_signal():
    # valori sintetici: sessione che chiude alle 23:00 UTC, così solo `end_ms` ferma la griglia
    # ultimo tick 20:58:58.886 -> end_ms 20:58:58.887: ultimo segnale 16:45 (scadenza 20:45), 17:00 escluso
    sessions = [session_closing_at("2026-07-28 23:00:00")]
    signals = grid_signals(sessions, FIRST_SIGNAL_MS, ms("2026-07-28 20:58:58.887"))
    assert signals[-1] == ms("2026-07-28 16:45:00")
    # senza la fine, lo stesso calendario ammette fino alle 19:00 (scadenza 23:00): la fine è la sola causa del taglio
    assert grid_signals(sessions, FIRST_SIGNAL_MS, ms("2026-07-29 00:00:00"))[-1] == ms("2026-07-28 19:00:00")


def test_economic_end_is_one_ms_after_the_last_tick():
    assert ECONOMIC_END_MS == ms("2026-07-28 20:58:58.886") + 1
    assert ECONOMIC_BOUNDARIES == [TEST_END_MS, ECONOMIC_END_MS]


def test_pipeline_economic_shares_the_dataset_without_cache(tmp_path):
    # valori sintetici: nessun dato letto, solo i parametri della `Pipeline` economica
    dev = Pipeline(tmp_path, source_root=tmp_path / "src", cache_root=tmp_path / "cache")
    economic = dev.economic
    assert economic.end_ms == ECONOMIC_END_MS
    assert (economic.dataset_root, economic.source_root, economic.cache_root) == (
        dev.dataset_root,
        dev.source_root,
        None,
    )
    assert dev.economic is economic


@pytest.mark.archive
@pytest.mark.slow
def test_economic_signals_on_the_dataset(archive_pipeline, expected):
    e = archive_pipeline.economic
    o = e.outcomes
    period = o.signal_ms >= TEST_END_MS
    exp = expected["economic_signals"]
    assert int(period.sum()) == exp["admitted"]
    assert [iso_utc(o.signal_ms[period][0]), iso_utc(o.signal_ms[period][-1])] == exp["first_last"]
    assert [int((period & (o.outcome == k)).sum()) for k in Outcome] == exp["outcomes"]
    assert [g for g in find_unlisted_gaps(e.ticks, e.sessions, e.exceptions) if g[1] > TEST_END_MS] == []
    assert dev_slice_problems(archive_pipeline.predictive, e) == []


# ---- modelli del test economico (criterio 1) ----------------------------------------------

FIT_BOUNDARIES = BOUNDARIES[1:]  # sintetico: si addestra al secondo confine di `world()` e si prevede l'ultimo periodo


def spec(family, role="candidate", version="base", **parameters):
    """Modello sintetico: la chiave distingue i ruoli, i parametri sono i più piccoli che addestrano in fretta."""
    return ModelSpec(f"{family} {version} {role}", family, version, role, VERSIONS[version], parameters)


LOGISTIC = spec("logistic", c=0.1)
BOOSTING = spec("boosting", depth=2, n_estimators=50)
MLP = spec("mlp", hidden=8, epochs=10)
THREE = (LOGISTIC, BOOSTING, MLP)
SIX = (
    spec("logistic", "trend_difference", "trend", c=0.1),
    spec("boosting", "secondary", "trend", depth=2, n_estimators=50),
    LOGISTIC,
    spec("mlp", "secondary", "trend", hidden=8, epochs=10),
    BOOSTING,
    MLP,
)


def test_only_the_three_candidates_are_fitted():
    # dati sintetici di `tests/synth.py`: sei modelli, tre ruoli
    features, outcomes = world(per_period=200)
    fits = fit_economic_models(SIX, features, outcomes, FIT_BOUNDARIES)
    assert {family: fit.spec.role for family, fit in fits.items()} == {family: "candidate" for family in FAMILIES}
    assert {family: fit.spec for family, fit in fits.items()} == {s.family: s for s in THREE}


def test_example_known_at_the_boundary_is_not_in_training():
    # dati sintetici: due esempi emessi prima del confine, uno noto 1 ms prima e uno noto esattamente al confine
    features, outcomes = world(per_period=200)
    boundary = FIT_BOUNDARIES[0]
    before = np.flatnonzero(outcomes.signal_ms < boundary)
    known = outcomes.known_ms.copy()
    known[before[-2]], known[before[-1]] = boundary - 1, boundary
    moved = make(outcomes.signal_ms, outcomes.outcome, known)
    strictly_before = int(((moved.outcome != Outcome.INDETERMINATE) & (moved.known_ms < boundary)).sum())
    fit = fit_economic_models(THREE, features, moved, FIT_BOUNDARIES)["logistic"]
    assert fit.training.n == strictly_before
    known[before[-2]] = boundary  # anche il primo esce: l'addestramento perde esattamente un esempio
    both_out = make(outcomes.signal_ms, outcomes.outcome, known)
    assert fit_economic_models(THREE, features, both_out, FIT_BOUNDARIES)["logistic"].training.n == strictly_before - 1


def test_fit_problems_flag_a_signal_left_out_of_the_predictions():
    # dati sintetici: un esito indeterminato nel periodo esce da `validation_mask`, la previsione non lo ha
    features, outcomes = world(per_period=200)
    in_period = np.flatnonzero(outcomes.signal_ms >= FIT_BOUNDARIES[0])
    outcome = outcomes.outcome.copy()
    outcome[in_period[3]] = Outcome.INDETERMINATE
    indeterminate = make(outcomes.signal_ms, outcome, outcomes.known_ms)
    fits = fit_economic_models(THREE, features, indeterminate, FIT_BOUNDARIES)
    n = len(in_period)
    assert economic_fit_problems(fits, indeterminate, FIT_BOUNDARIES) == [
        f"{family}: {n - 1} segnali previsti su {n} emessi nel periodo" for family in FAMILIES
    ]
    clean = fit_economic_models(THREE, features, outcomes, FIT_BOUNDARIES)
    assert economic_fit_problems(clean, outcomes, FIT_BOUNDARIES) == []


@pytest.mark.parametrize("roles", [("secondary", "secondary"), ("candidate", "candidate"), ()])
def test_a_family_without_exactly_one_candidate_is_an_error(roles):
    # un boosting con zero candidati (solo secondari o nessuno) o con due: `ValueError`, nessun addestramento
    others = (LOGISTIC, MLP)
    boosting = tuple(spec("boosting", role, "base", depth=d, n_estimators=50) for d, role in enumerate(roles, 1))
    features, outcomes = world(per_period=20)
    with pytest.raises(ValueError, match=r"boosting: attesi un candidato, trovati \d"):
        candidate_specs(others + boosting)
    with pytest.raises(ValueError, match="boosting: attesi un candidato"):
        fit_economic_models(others + boosting, features, outcomes, FIT_BOUNDARIES)


@pytest.mark.archive
@pytest.mark.slow
def test_economic_fits_on_the_dataset(archive_pipeline, expected):
    fits = archive_pipeline.economic_fits
    assert economic_fit_problems(fits, archive_pipeline.economic.outcomes) == []
    candidates = {s.family: s for s in load_model_specs() if s.role == "candidate"}
    assert list(fits) == list(FAMILIES)
    for family, fit in fits.items():
        assert fit.spec.parameters == candidates[family].parameters
        assert fit.spec.features == candidates[family].features
        assert len(fit.signal_ms) == expected["economic_signals"]["admitted"]


# ---- sei simulazioni del test economico (criterio 2) --------------------------------------

SPECS = load_volume_specs()
SMALL_DISTANCE = 5.5  # pip: con questo stop il margine di 566,43 € ammette 16 centesimi di lotto, quello di 1.000 € 17
VALIDATION_END_BALANCE_EUR = 566.43  # saldo finale della validazione del primo esperimento (valore dell'issue #13)


def economic_mean(boundary_ms=TEST_END_MS):
    return dataclasses.replace(DEFINED_MEAN, boundary_ms=boundary_ms)


def synthetic_fit(signal_ms) -> PredictiveFit:
    """Fit sintetico: contano solo i segnali e le probabilità (`LONG_P`, direzione long)."""
    n = len(signal_ms)
    return PredictiveFit(
        LOGISTIC,
        TrainingSet(0, (0, 0, 0), 0),
        np.array(signal_ms, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        np.array([LONG_P] * n),
        QuarterModel("logistic", "base", 0, 1, lambda X: np.array([LONG_P] * len(X))),
    )


def test_economic_inputs_map_the_fit_signals_to_barrier_rows():
    # valori sintetici: il fit prevede i segnali 1 e 2 di tre barriere
    barriers = signal_barriers([T, T + MIN, T + 2 * MIN])
    fit, mean = synthetic_fit([T + MIN, T + 2 * MIN]), economic_mean()
    inputs = economic_inputs(fit, barriers.signal_ms, mean)
    assert inputs.rows.tolist() == [1, 2] and inputs.rows.dtype == np.int64
    assert np.array_equal(inputs.probabilities, fit.probabilities)
    assert inputs.expiry_mean is mean


@pytest.mark.parametrize("signals", [[T + 30_000], [T, T + 3 * MIN]])
def test_economic_inputs_reject_a_signal_missing_from_the_barriers(signals):
    # valori sintetici: un segnale fra due barriere e uno oltre l'ultima
    barriers = signal_barriers([T, T + MIN, T + 2 * MIN])
    with pytest.raises(ValueError, match="assenti"):
        economic_inputs(synthetic_fit(signals), barriers.signal_ms, economic_mean())


def test_economic_inputs_reject_a_mean_at_another_boundary():
    barriers = signal_barriers([T])
    with pytest.raises(ValueError, match="confine"):
        economic_inputs(synthetic_fit([T]), barriers.signal_ms, economic_mean(DEV_END_MS))


def test_economic_simulation_starts_flat_with_1000_eur():
    # valori sintetici: un solo segnale a T con stop a 5,5 pip, tocco a T + 30 min
    barriers = signal_barriers([T], distance=SMALL_DISTANCE)
    ticks = lane(touches=(T + 30 * MIN,))
    probabilities = np.array([LONG_P])
    inputs = economic_inputs(synthetic_fit([T]), barriers.signal_ms, economic_mean())
    sim = simulate_validation("logistic", ticks, barriers, [inputs], NO_ROLLOVER, SPECS)
    # volume a 1.000 € (17 centesimi, calcolato da `simulate_account`) e al saldo finale della validazione (16)
    v1 = simulate_account(ticks, barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER, SPECS).trades[0].volume_c
    carried = simulate_account(
        ticks, barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER, SPECS, balance_eur=VALIDATION_END_BALANCE_EUR
    )
    assert (v1, carried.trades[0].volume_c) == (17, 16)
    assert INITIAL_BALANCE_EUR == 1000.0
    assert len(sim.one_lot) == len(sim.account) == 1
    assert sim.account[0].trades[0].volume_c == v1
    assert not sim.account[0].position_open[0] and not sim.one_lot[0].position_open[0]
    assert sim.one_lot[0].trades[0].signal_ms == T  # nessuna posizione aperta al primo segnale
    assert sim.signal_ms[0].tolist() == [T]


def test_economic_simulations_with_an_extra_cost(tmp_path):
    # valori sintetici: la `Pipeline` riceve già pronti dati, fit e media del test economico (issue #64)
    p = Pipeline(tmp_path, end_ms=ECONOMIC_END_MS)
    data = SimpleNamespace(
        searchable_barriers=signal_barriers([T]),
        sessions=[],
        ticks=lane(touches=(T + 30 * MIN,)),
        volume_specs=SPECS,
    )
    fits, means = {"logistic": synthetic_fit([T])}, {"base": economic_mean()}
    p.__dict__.update(economic=data, economic_fits=fits, economic_expiry_means=means)
    base, charged = p.economic_simulations, p.economic_simulations_with(0.2)
    assert repr(base) == repr(p.economic_simulations_with(0.0))
    assert list(charged) == ["logistic"]
    for name in SIMULATIONS:
        before, after = (executed_trades(getattr(s["logistic"], name)).net_pips for s in (base, charged))
        assert (before - after).tolist() == pytest.approx([0.2])


@pytest.mark.archive
@pytest.mark.slow
def test_economic_simulations_on_the_dataset(archive_pipeline):
    p = archive_pipeline
    sims = p.economic_simulations
    assert list(sims) == list(FAMILIES)
    for family, sim in sims.items():
        fit = p.economic_fits[family]
        assert len(sim.one_lot) == len(sim.account) == 1
        assert np.array_equal(sim.signal_ms[0], fit.signal_ms)
        assert p.economic_expiry_means[fit.spec.version].boundary_ms == TEST_END_MS


# ---- criteri economici dei primi classificati (criterio 5) --------------------------------
# valori sintetici in tutta la sezione, tranne il test `slow` sul dataset


@pytest.mark.parametrize(("n", "excluded"), [(0, 0), (1, 1), (20, 1), (21, 2), (60, 3), (61, 4)])
def test_excluded_count_is_rounded_up_in_integers(n, excluded):
    # `math.ceil(0.05 * 60)` darebbe 4: il conteggio si fa in aritmetica intera
    assert trimmed_total(np.ones(n)).excluded == excluded


def test_trimmed_total_drops_the_best_trades():
    t = trimmed_total(np.array([10.0, -1.0, -2.0] + [0.5] * 17))  # n=20, esclude 10.0
    assert t == TrimmedTotal(20, 1, 5.5, "soddisfatto")


def test_trimmed_total_nonpositive_and_empty_readings():
    # residuo esattamente zero: il totale deve restare maggiore di zero
    assert trimmed_total(np.array([4.0, -1.0, 1.0])) == TrimmedTotal(3, 1, 0.0, "non soddisfatto")
    assert trimmed_total(np.array([7.0])) == TrimmedTotal(1, 1, 0.0, "non può sostenere un vantaggio")
    assert trimmed_total(np.array([])) == TrimmedTotal(0, 0, 0.0, "non può sostenere un vantaggio")


def test_unknown_results_are_not_in_the_trimmed_total():
    # 20 conosciuti (esclude il 10.0) più due sconosciuti, che non contano né in n né nella somma
    t = trimmed_total(np.array([np.nan, 10.0, np.nan, -1.0, -2.0] + [0.5] * 17))
    assert t == TrimmedTotal(20, 1, 5.5, "soddisfatto")


def test_lower_bound_readings_for_one_duration():
    assert lower_bound_reading((pip_interval(0.1),), blocks_with_known=3) == "soddisfatto"
    assert lower_bound_reading((pip_interval(-0.1),), blocks_with_known=3) == "non soddisfatto"


def test_lower_bound_exactly_zero_is_not_satisfied():
    assert lower_bound_reading((pip_interval(lower=0.0),), blocks_with_known=3) == "non soddisfatto"


def test_lower_bound_readings_for_two_durations_and_missing_interval():
    assert lower_bound_reading((pip_interval(0.1, 1), pip_interval(0.2, 2)), 3) == "soddisfatto"
    assert lower_bound_reading((pip_interval(0.1, 1), pip_interval(0.0, 2)), 3) == "dipende dalla durata dei blocchi"
    assert lower_bound_reading((pip_interval(-0.1, 1), pip_interval(0.0, 2)), 3) == "non soddisfatto"
    assert lower_bound_reading((pip_interval(0.1, 1), pip_interval(float("nan"), 2)), 3) == "confronto incompleto"
    assert lower_bound_reading((), 3) == "confronto incompleto"


@pytest.mark.parametrize("blocks", [0, 1])
def test_single_block_is_insufficient_evidence(blocks):
    # anche con un limite positivo: i conosciuti di un solo blocco non sostengono un vantaggio
    assert lower_bound_reading((pip_interval(0.1),), blocks_with_known=blocks) == "evidenza insufficiente"
    assert lower_bound_reading((pip_interval(0.1),), blocks_with_known=2) == "soddisfatto"


def test_ties_at_first_place_are_all_evaluated():
    assert first_ranked([(1, "mlp", 0.5), (1, "boosting", 0.5), (3, "logistic", 0.6)]) == ["mlp", "boosting"]
    assert first_ranked([(1, "mlp", 0.5), (2, "boosting", 0.6), (3, "logistic", 0.7)]) == ["mlp"]


MONDAY_1 = ms("2026-02-02 10:00:00")  # domenica 1 febbraio 2026 è il confine del test
MONDAY_2 = ms("2026-02-09 10:00:00")  # settimana successiva, stesso blocco di due settimane


def test_known_blocks_count_the_blocks_of_the_longest_duration_in_play():
    trades = economic_trades([MONDAY_1, MONDAY_2, MONDAY_2 + 1], [1.0, 2.0, np.nan])
    assert known_blocks(trades, (1,)) == 2
    assert known_blocks(trades, (1, 2)) == 1
    # il solo sconosciuto della seconda settimana non la conta
    assert known_blocks(economic_trades([MONDAY_1, MONDAY_2], [1.0, np.nan]), (1,)) == 1


def test_pip_intervals_use_the_durations_received():
    known = {"mlp one_lot": (np.array([MONDAY_1, MONDAY_2], dtype=np.int64), np.array([1.0, 3.0]))}
    found = pip_intervals(known, ECONOMIC_BOUNDARIES, (2,), n_resamples=50)
    assert [i.weeks for i in found["mlp one_lot"]] == [2]
    assert [i.weeks for i in pip_intervals(known, ECONOMIC_BOUNDARIES, (1, 2), n_resamples=50)["mlp one_lot"]] == [1, 2]


def test_economic_criteria_read_the_one_lot_series_of_each_family():
    one_lot = economic_trades([MONDAY_1, MONDAY_2], [2.0, 1.0])
    account = economic_trades([MONDAY_1], [-5.0])
    criteria = economic_criteria(
        ["mlp"],
        {"mlp one_lot": (pip_interval(0.1),), "mlp account": (pip_interval(-1.0),)},
        {"mlp one_lot": one_lot, "mlp account": account},
        {"mlp one_lot": 2, "mlp account": 1},
    )
    assert criteria == [EconomicCriteria("mlp", "soddisfatto", TrimmedTotal(2, 1, 1.0, "soddisfatto"))]


@pytest.mark.archive
@pytest.mark.slow
def test_economic_intervals_on_the_dataset(archive_pipeline, expected):
    p = archive_pipeline
    durations = expected["pip_blocks"]["durations"]
    intervals = p.economic_intervals
    assert list(intervals) == [f"{f} {s}" for f in FAMILIES for s in ("one_lot", "account")]
    for found in intervals.values():
        assert [i.weeks for i in found] == durations
    first = [key for place, key in expected["predictive_ranking"]["ranking"] if place == 1]
    assert first_ranked(p.predictive_test.ranking) == first
