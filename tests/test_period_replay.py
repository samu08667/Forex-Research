"""Riferimento completo e riproduzione al segnale dei periodi di test (issue #44).

Valori sintetici: `Pipeline` finte con un solo candidato ammesso a `T` (percorso di `tests/trade_paths.py`), fit
finti con probabilità e medie a scadenza scritte a mano. Il solo test con dati reali è quello dell'archivio.
"""

import numpy as np
import pytest
from synth import ms, synthetic_table, world
from trade_paths import INSIDE, NO_ROLLOVER, T, quotes, signal_barriers, touch_path

from forex_prediction.account import load_volume_specs
from forex_prediction.brier import DEV_END_MS, ECONOMIC_BOUNDARIES, TEST_BOUNDARIES, TEST_END_MS
from forex_prediction.candidate_models import QuarterModel
from forex_prediction.candidates import Candidates, Reason
from forex_prediction.candles import M15_MS, build_candles
from forex_prediction.dataset import BrokerBars
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import ModelSpec, PredictiveFit
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile import period_replay as period_replay_module
from forex_prediction.reconcile import pipeline as pipeline_module
from forex_prediction.reconcile.core import DAY, H4
from forex_prediction.reconcile.period_replay import GapScan, gap_scan, period_full_replay, period_sources
from forex_prediction.reconcile.pipeline import period_expiry_means
from forex_prediction.reconcile.replay import full_replay, replay_differences
from forex_prediction.replay_sample import sample_instants
from forex_prediction.trade import Direction, ExpiryMean, signal_choices, trade_life
from forex_prediction.walkforward import VERSIONS, usable_rows

MEAN = ExpiryMean(DEV_END_MS, 0.5, 10, 12, 3)  # sintetico: media a scadenza definita
PROBABILITIES = np.array([[0.6, 0.15, 0.25]])  # sintetico: probabilità del segnale a T


def fake(trend=True):
    """`Pipeline` finta con il solo candidato ammesso `T`; senza `trend` il trend giornaliero è sospeso."""
    p = Pipeline("non-usato", end_ms=T + 2 * H4)
    thresholds = type("Thresholds", (), {"n_expected": np.array([20]), "n_observed": np.array([19])})
    p.cands = Candidates(np.array([T], dtype=np.int64), np.zeros(1, dtype=np.uint8), thresholds)
    p.barriers = signal_barriers([T])
    p.features = synthetic_table([T], [[1.0, 2.0, 10.0, 1, 0, 0, 0]], [3.0], [4.0 if trend else np.nan])
    p.ticks, p.sessions, p.volume_specs = touch_path(), [], load_volume_specs()
    p.broker, p.exceptions, p.excluded_signals, p.closures, p.coverage = "broker", [], set(), [], {}
    return p


def fit(key="logistic", family="logistic", version="base", signals=(T,)):
    """Fit finto: previsioni di `PROBABILITIES` sui segnali `signals`, previsore che le ridà."""
    n = len(signals)
    spec = ModelSpec(key, family, version, "candidate", (), {})
    model = QuarterModel(family, version, DEV_END_MS, T + H4, lambda x: np.repeat(PROBABILITIES, len(x), axis=0))
    probabilities = np.repeat(PROBABILITIES, n, axis=0)
    return PredictiveFit(spec, None, np.array(signals, dtype=np.int64), np.zeros(n), probabilities, model)


@pytest.mark.parametrize("validation_rows", [[], [1]])
def test_full_replay_rejects_an_admitted_signal_outside_validation(validation_rows):
    # S18: il candidato ammesso a T è il primo segnale di `p.barriers`, che non è fra le righe di validazione
    p = fake()
    p.validation_rows = np.array(validation_rows, dtype=np.int64)
    with pytest.raises(ValueError, match="segnale ammesso fuori dalla validazione"):
        full_replay(p, T)


def test_period_full_replay_uses_the_fit_probabilities_and_the_period_mean():
    p, f = fake(), fit()
    full = period_full_replay(p, {"logistic": f}, {"base": MEAN}, T)
    np.testing.assert_array_equal(full.decision.probabilities["logistic"], f.probabilities[0])
    c, long_ev, short_ev = signal_choices(p.barriers, f.probabilities[:1], MEAN)
    assert full.decision.choice["logistic"] == int(c[0])
    assert full.decision.ev_long["logistic"] == float(long_ev[0])
    direction = Direction(full.entries["logistic"].direction)
    life = trade_life(p.ticks, T, int(p.barriers.mid2[0]), float(p.barriers.distance_pips[0]), direction, NO_ROLLOVER)
    assert full.entries["logistic"].entry == life.entry


def test_period_full_replay_rejects_an_admitted_signal_without_prediction():
    with pytest.raises(ValueError, match="logistic senza previsione"):
        period_full_replay(fake(), {"logistic": fit(signals=())}, {"base": MEAN}, T)


def test_period_full_replay_skips_a_trend_model_without_trend():
    without = fit("boosting trend", "boosting", "trend", signals=())
    full = period_full_replay(fake(trend=False), {"boosting trend": without}, {"trend": MEAN}, T)
    assert "boosting trend" not in full.decision.choice
    assert full.decision.reasons == 0


def test_period_full_replay_gives_the_excluded_forms():
    p = fake()
    assert period_full_replay(p, {"logistic": fit()}, {"base": MEAN}, T + H4).decision.reasons == -1
    p.cands = Candidates(p.cands.signal_ms, np.ones(1, dtype=np.uint8), p.cands.thresholds)
    assert period_full_replay(p, {"logistic": fit()}, {"base": MEAN}, T).decision.reasons == 1


def test_period_sources_hold_one_model_per_key_and_the_period_end():
    p = fake()
    fits = {"logistic": fit(), "boosting trend": fit("boosting trend", "boosting", "trend")}
    means = {"base": MEAN, "trend": ExpiryMean(DEV_END_MS, -0.5, 8, 9, 2)}
    src = period_sources(p, fits, means)
    assert {k: len(v) for k, v in src.models.items()} == {k: 1 for k in fits}
    assert src.models["logistic"] == [fits["logistic"].model]
    assert src.end_ms == p.end_ms
    assert src.expiry_means["logistic"] == [means["base"]]
    assert src.expiry_means["boosting trend"] == [means["trend"]]


def test_period_expiry_means_train_and_average_at_the_given_boundary(monkeypatch):
    # sintetico: segnali di `world()` attorno a DEV_END_MS, ogni scadenza con variazione 1 pip e uscita al segnale,
    # così `total` conta le sole scadenze che `training_mask` ammette al confine
    features, outcomes = world([DEV_END_MS - 10 * DAY, DEV_END_MS, DEV_END_MS + 10 * DAY], lag=H4)
    n = len(outcomes.signal_ms)
    moves = type("Moves", (), {"move_pips": np.ones(n), "entry_ms": outcomes.signal_ms, "exit_ms": outcomes.signal_ms})
    monkeypatch.setattr(pipeline_module, "expiry_moves", lambda ticks, barriers, o: moves)
    p = Pipeline("non-usato", end_ms=DEV_END_MS + 10 * DAY)
    p.features, p.outcomes, p.ticks, p.barriers = features, outcomes, "non-usati", "non-usate"

    def expiries_known_before(boundary_ms, version):
        expiry = outcomes.outcome == Outcome.EXPIRY
        return int((expiry & (outcomes.known_ms < boundary_ms) & usable_rows(features, version)).sum())

    means = period_expiry_means(p, DEV_END_MS)
    assert set(means) == set(VERSIONS)
    for version, mean in means.items():
        assert mean.boundary_ms == DEV_END_MS
        assert mean.total == expiries_known_before(DEV_END_MS, version) > 0
        assert mean.mean_pips == 1.0
    later = period_expiry_means(p, DEV_END_MS + 10 * DAY)
    for version in VERSIONS:
        assert later[version].total == expiries_known_before(DEV_END_MS + 10 * DAY, version) > means[version].total


G1 = ms("2024-05-14 21:30:00")  # segnale con la candela delle 21:15 che chiude in una lacuna
G2 = ms("2024-05-14 22:15:00")  # lacuna sulla candela delle 22:00, ma senza il bit PRICES_M15 nella Pipeline
OPEN = ms("2024-05-14 22:45:00")  # segnale con la candela delle 22:30 che non chiude in una lacuna
GAP_START, GAP_END = ms("2024-05-14 21:00:00"), ms("2024-05-14 23:00:00")


def gap_world(reasons=(Reason.PRICES_M15, 0, Reason.PRICES_M15)):
    """`Pipeline` finta con tre candidati in `G1`, `G2` e `OPEN` e i tick di una lacuna sotto `G1` e sotto `G2`.

    Valori sintetici: l'ultimo tick della candela delle 21:15 è alle 21:15:20 e il successivo alle 21:42 (come il
    4 giugno 2025 di ADR 0012, decisione 8), quello delle 22:00 è alle 22:00:10 e il successivo alle 22:30,
    mentre la candela delle 22:30 ha l'ultimo tick alle 22:35 e il successivo alle 22:46 (meno di 15 minuti dopo).
    """
    rows = [(ms(f"2024-05-14 {hm}:00"), *INSIDE) for hm in ("21:00", "21:05", "21:10")]
    rows += [(ms("2024-05-14 21:15:20"), *INSIDE), (ms("2024-05-14 21:42:00"), *INSIDE)]
    rows += [(ms(f"2024-05-14 {hm}:00"), *INSIDE) for hm in ("21:50", "21:55", "22:00")]
    rows += [(ms("2024-05-14 22:00:10"), *INSIDE)]
    rows += [(ms(f"2024-05-14 {hm}:00"), *INSIDE) for hm in ("22:30", "22:35", "22:46")]
    p = Pipeline("non-usato", end_ms=GAP_END)
    p.ticks = quotes(rows)
    p.c15 = build_candles(p.ticks, M15_MS)
    thresholds = type("Thresholds", (), {})
    signals = np.array([G1, G2, OPEN], dtype=np.int64)
    p.cands = Candidates(signals, np.array([int(r) for r in reasons], dtype=np.uint8), thresholds)
    return p


def gap_source(monkeypatch, reasons_at):
    """Sorgenti finte con i soli tick e il broker; `decide_at` ridà i motivi di `reasons_at` e registra gli istanti."""
    seen = []

    def decide(src, history, broker, t):
        seen.append(t)
        assert (history.utc_ms < t).all()  # lo storico al segnale, non i tick completi
        return type("Decision", (), {"reasons": reasons_at.get(t, -1)})

    monkeypatch.setattr(period_replay_module, "decide_at", decide)
    empty = np.array([], dtype=np.int64)
    return type(
        "Sources", (), {"ticks": gap_world().ticks, "broker": BrokerBars(empty, empty, empty, empty, empty)}
    ), seen


def test_gap_scan_lists_a_gap_exclusion_the_history_admits(monkeypatch):
    # `decide_at` è sostituito (ADR 0010, decisione 4): i candidati li sceglie `bars_ending_in_gap` sui tick sintetici
    src, seen = gap_source(monkeypatch, {G1: 0})
    assert gap_scan(gap_world(), src, GAP_START, GAP_END) == GapScan(1, [G1])
    assert seen == [G1]  # né G2 (senza il bit PRICES_M15) né OPEN (nessuna lacuna)


def test_gap_scan_ignores_a_candidate_the_history_also_excludes(monkeypatch):
    src, seen = gap_source(monkeypatch, {G1: int(Reason.CALENDAR)})
    assert gap_scan(gap_world(), src, GAP_START, GAP_END) == GapScan(1, [])
    assert seen == [G1]


def test_gap_scan_ignores_candidates_outside_the_period(monkeypatch):
    src, seen = gap_source(monkeypatch, {G1: 0})
    assert gap_scan(gap_world(), src, G1 + M15_MS, GAP_END) == GapScan(0, [])
    assert gap_scan(gap_world(), src, GAP_START, G1) == GapScan(0, [])  # la fine è esclusa
    assert seen == []


def recording_pipeline(monkeypatch):
    """`Pipeline` con periodi, fit e medie distinti; `period_replay` registra gli argomenti."""
    seen = []
    monkeypatch.setattr(pipeline_module, "period_replay", lambda *args: seen.append(args) or "riproduzione")
    p = Pipeline("non-usato")
    p.predictive, p.economic = object(), object()
    p.predictive_test = type("Test", (), {"fits": object()})
    p.predictive_expiry_means, p.economic_expiry_means = object(), object()
    p.economic_fits = object()
    return p, seen


def test_predictive_replay_uses_the_predictive_fits_means_and_boundaries(monkeypatch):
    p, seen = recording_pipeline(monkeypatch)
    assert p.predictive_replay == "riproduzione"
    assert seen == [(p.predictive, p.predictive_test.fits, p.predictive_expiry_means, TEST_BOUNDARIES)]


def test_economic_replay_uses_the_economic_fits_means_and_boundaries(monkeypatch):
    p, seen = recording_pipeline(monkeypatch)
    assert p.economic_replay == "riproduzione"
    assert seen == [(p.economic, p.economic_fits, p.economic_expiry_means, ECONOMIC_BOUNDARIES)]


@pytest.mark.archive
@pytest.mark.slow
def test_predictive_replay_matches_on_the_first_signal_of_the_period(archive_pipeline):
    r = archive_pipeline.predictive_replay
    first = int(r.sample["quarter_start"][0])
    full, replayed = r.pairs[sample_instants(r.sample).tolist().index(first)]
    assert replay_differences(full, replayed) == []
    assert set(full.decision.probabilities) == {s.key for s in archive_pipeline.model_specs}


@pytest.mark.archive
@pytest.mark.slow
def test_economic_replay_reproduces_the_three_candidates(archive_pipeline):
    r = archive_pipeline.economic_replay
    keys = {k for full, _ in r.pairs for k in full.decision.probabilities}
    assert keys == {"logistic", "boosting", "mlp"}
    assert all(int(t) >= TEST_END_MS for t in sample_instants(r.sample))
