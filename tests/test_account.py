"""Conto da 1.000 €: specifiche dei volumi e dimensionamento. I valori sono sintetici, salvo la riga reale del file."""

import dataclasses
import math

import numpy as np
import pytest
from config_helpers import at_row
from synth import ms
from trade_paths import (
    DEFINED_MEAN,
    INSIDE,
    LONG_P,
    MID2,
    MIN,
    NO_ROLLOVER,
    SHORT_P,
    TOUCH,
    UNDEFINED_MEAN,
    D,
    T,
    first_quote_on_threshold_path,
    gap_then_touch_path,
    gap_through_lower_rows,
    lane,
    quotes,
    signal_barriers,
    touch_path,
    wide_first_quote_rows,
)

from forex_prediction.account import (
    Decision,
    VolumeSpec,
    account_decision,
    commission_cents,
    entry_sizing,
    estimated_loss_eur,
    extra_cost_eur,
    load_volume_specs,
    margin_eur,
    one_lot_decisions,
    select_volume,
    simulate_account,
    size_entry,
    volume_spec_at,
)
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.simulation_comparison import compare_simulations
from forex_prediction.trade import Choice, Direction, simulate_one_lot, trade_life

# sintetici: specifiche come la riga reale del file di configurazione
SPEC = VolumeSpec(ms("2023-04-03 00:00:00"), 1, 10_000, 1)
SPECS = [SPEC]


def test_volume_specs_file_has_the_documented_row():
    (spec,) = load_volume_specs()
    assert (spec.valid_from_ms, spec.min_c, spec.max_c, spec.step_c) == (ms("2023-04-03 00:00:00"), 1, 10_000, 1)


def write_specs(tmp_path, *rows):
    path = tmp_path / "volume_specs.csv"
    path.write_text("valid_from_utc,volume_min,volume_max,volume_step,source\n" + "".join(r + "\n" for r in rows))
    return path


def test_volume_specs_reject_a_volume_finer_than_a_hundredth(tmp_path):
    # sintetico: passo 0,005
    path = write_specs(tmp_path, "2023-04-03T00:00:00Z,0.01,100,0.005,prova")
    with pytest.raises(ValueError, match="non è un multiplo di 0,01 lotti"):
        load_volume_specs(path)


def test_volume_specs_name_the_missing_column(tmp_path):
    # sintetico: intestazione senza volume_step
    path = tmp_path / "volume_specs.csv"
    path.write_text("valid_from_utc,volume_min,volume_max,source\n2023-04-03T00:00:00Z,0.01,100,prova\n")
    with pytest.raises(ValueError, match=at_row("volume_specs.csv", 1, ": manca la colonna 'volume_step'")):
        load_volume_specs(path)


def test_volume_specs_name_the_row_and_the_column_of_a_bad_step(tmp_path):
    # sintetico: passo 0,005
    path = write_specs(tmp_path, "2023-04-03T00:00:00Z,0.01,100,0.005,prova")
    with pytest.raises(
        ValueError, match=at_row("volume_specs.csv", 2, ", colonna 'volume_step': .*non è un multiplo di 0,01 lotti")
    ):
        load_volume_specs(path)


def test_volume_specs_reject_a_volume_that_is_not_a_number(tmp_path):
    # sintetico: volume massimo «cento»
    path = write_specs(tmp_path, "2023-04-03T00:00:00Z,0.01,cento,0.01,prova")
    with pytest.raises(ValueError, match=at_row("volume_specs.csv", 2, ", colonna 'volume_max': .*non è un numero")):
        load_volume_specs(path)


@pytest.mark.parametrize("text", ["Infinity", "-Infinity", "NaN"])
def test_volume_specs_reject_a_volume_that_is_not_finite(tmp_path, text):
    # sintetico: `Decimal` accetta questi testi, `int()` su di loro solleva OverflowError o ValueError senza riga
    path = write_specs(tmp_path, f"2023-04-03T00:00:00Z,0.01,{text},0.01,prova")
    with pytest.raises(
        ValueError, match=at_row("volume_specs.csv", 2, ", colonna 'volume_max': .*non è un numero finito")
    ):
        load_volume_specs(path)


def test_volume_specs_reject_dates_that_do_not_increase(tmp_path):
    # sintetico: la seconda riga non è successiva alla prima
    path = write_specs(
        tmp_path,
        "2024-01-01T00:00:00Z,0.01,100,0.01,prova",
        "2023-04-03T00:00:00Z,0.01,100,0.01,prova",
    )
    with pytest.raises(ValueError, match="valid_from_utc non crescente"):
        load_volume_specs(path)


def test_volume_specs_are_read_in_centi_lots_and_picked_by_date(tmp_path):
    # sintetico: due righe, la seconda restringe i volumi
    path = write_specs(
        tmp_path,
        "2023-04-03T00:00:00Z,0.01,100,0.01,prova",
        "2024-01-01T00:00:00Z,0.10,50.5,0.10,prova",
    )
    specs = load_volume_specs(path)
    assert [(s.valid_from_ms, s.min_c, s.max_c, s.step_c) for s in specs] == [
        (ms("2023-04-03 00:00:00"), 1, 10_000, 1),
        (ms("2024-01-01 00:00:00"), 10, 5_050, 10),
    ]
    assert volume_spec_at(specs, ms("2023-12-31 23:59:59")) is specs[0]
    assert volume_spec_at(specs, ms("2024-01-01 00:00:00")) is specs[1]


def test_volumes_run_from_the_minimum_by_step_up_to_the_maximum():
    # sintetico
    assert VolumeSpec(0, 10, 45, 10).volumes().tolist() == [10, 20, 30, 40]
    assert VolumeSpec(0, 1, 5, 1).volumes().dtype == np.int64


def test_no_spec_before_the_first_row():
    assert volume_spec_at(SPECS, ms("2023-04-02 23:59:59")) is None


def test_spec_is_valid_from_its_first_instant():
    assert volume_spec_at(SPECS, ms("2023-04-03 00:00:00")) is SPEC


def test_commission_is_rounded_per_side():
    assert [commission_cents(v) for v in (1, 9, 10, 11, 100)] == [3, 23, 26, 29, 260]


def test_commission_cents_accepts_an_array():
    assert commission_cents(np.array([1, 9, 100])).tolist() == [3, 23, 260]


def test_margin_is_notional_over_thirty():
    assert (margin_eur(1), margin_eur(9)) == (pytest.approx(33.333333), 300.0)


def test_long_estimated_loss():  # D = 10, INSIDE
    got = estimated_loss_eur(108_000, 108_002, MID2, D, Direction.LONG, np.array([9, 10, 11]))
    assert got == pytest.approx([9.0512882, 10.0658758, 11.0804634])


def test_short_estimated_loss():
    got = estimated_loss_eur(108_000, 108_002, MID2, D, Direction.SHORT, np.array([9, 10, 11]))
    assert got == pytest.approx([8.8688807, 9.8632007, 10.8575208])


def test_estimated_loss_follows_the_entry_tick_spread():  # tick (107_994, 108_010), spread 16 punti
    got = estimated_loss_eur(107_994, 108_010, MID2, D, Direction.LONG, np.array([8, 9]))
    assert got == pytest.approx([9.169, 10.302], abs=1e-3)


def test_sizing_takes_the_volume_closest_to_ten_euro():
    s = size_entry(108_000, 108_002, MID2, D, Direction.LONG, SPEC, 1000.0)
    assert (s.decision, s.volume_c, s.estimated_loss_eur, s.margin_eur) == (
        Decision.ENTERED,
        10,
        pytest.approx(10.0658758),
        pytest.approx(333.333333),
    )


def test_no_volume_in_the_band_is_a_risk_skip():  # D = 40: 0,02 -> 7,59 €, 0,03 -> 11,40 €
    s = size_entry(108_000, 108_002, MID2, 40.0, Direction.LONG, SPEC, 1000.0)
    assert (s.decision, s.volume_c) == (Decision.RISK, -1)
    assert math.isnan(s.estimated_loss_eur) and math.isnan(s.margin_eur)


def test_band_edges_are_included():
    assert select_volume(np.array([1, 2]), np.array([9.0, 11.0]), 1000.0).volume_c == 1  # entrambi a 1 € da 10
    assert select_volume(np.array([1]), np.array([11.0]), 1000.0).decision == Decision.ENTERED


def test_just_outside_the_band_is_a_risk_skip():
    assert select_volume(np.array([1, 2]), np.array([8.99, 11.01]), 1000.0).decision == Decision.RISK


def test_equal_distance_takes_the_smaller_volume():
    assert select_volume(np.array([3, 4]), np.array([9.5, 10.5]), 1000.0).volume_c == 3
    assert select_volume(np.array([4, 3]), np.array([10.5, 9.5]), 1000.0).volume_c == 3


def test_margin_equal_to_balance_is_enough():  # in fascia 0,09 (300,00 €) e 0,10 (333,33 €)
    assert size_entry(108_000, 108_002, MID2, D, Direction.LONG, SPEC, 300.0).volume_c == 9


def test_margin_below_every_band_volume_is_insufficient():
    s = size_entry(108_000, 108_002, MID2, D, Direction.LONG, SPEC, 299.99)
    assert (s.decision, s.volume_c) == (Decision.MARGIN_INSUFFICIENT, -1)


def test_balance_must_be_known():
    with pytest.raises(ValueError, match="il saldo noto è sempre finito"):
        size_entry(108_000, 108_002, MID2, D, Direction.LONG, SPEC, math.nan)


def test_missing_spec_makes_the_volume_unverifiable():
    assert size_entry(108_000, 108_002, MID2, D, Direction.LONG, None, 1000.0).decision == Decision.VOLUME_UNVERIFIABLE


def test_decision_values_are_the_documented_codes():
    assert [(d.name, d.value) for d in Decision] == [
        ("ENTERED", 0),
        ("POSITION_OPEN", 1),
        ("NOT_EVALUABLE", 2),
        ("NO_CHOICE", 3),
        ("POSITIVE_TIE", 4),
        ("EXPIRED", 5),
        ("SKIPPED_ORDER", 6),
        ("NO_QUOTE", 7),
        ("VOLUME_UNVERIFIABLE", 8),
        ("RISK", 9),
        ("MARGIN_INSUFFICIENT", 10),
        ("ORDER_DEPENDENT", 11),
    ]


def test_account_trade_on_the_touch_path():
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    decision, trade = account_decision(touch_path(), life, MID2, D, SPECS, 1000.0)
    assert (decision, trade.volume_c, trade.commission_eur) == (Decision.ENTERED, 10, pytest.approx(0.52))
    assert trade.net_eur == pytest.approx(8.5455961)  # 98 punti × 0,10 USD / 1,08101 − 0,52
    assert trade.net_pips == pytest.approx(9.2381348)  # 0,26 € per lato su 0,10 lotti = 2,60 € su 1 lotto


def test_account_trade_keeps_the_sizing_and_the_balance_state():
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    _, verified = account_decision(touch_path(), life, MID2, D, SPECS, 1000.0)
    _, unverified = account_decision(touch_path(), life, MID2, D, SPECS, 1000.0, balance_verified=False)
    assert (verified.life, verified.balance_verified, unverified.balance_verified) == (life, True, False)
    assert (verified.estimated_loss_eur, verified.margin_eur) == (pytest.approx(10.0658758), pytest.approx(333.333333))
    assert verified.pre_swap_eur == pytest.approx(8.5455961)


def test_expired_entry_is_a_skip_without_trade_and_commission():
    life = trade_life(first_quote_on_threshold_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert account_decision(first_quote_on_threshold_path(), life, MID2, D, SPECS, 1000.0) == (Decision.EXPIRED, None)


def test_mixed_first_quote_group_is_a_skipped_order():
    # sintetico: una quotazione dentro le soglie e una sulla soglia superiore (mid2 216_202) nello stesso millisecondo
    path = quotes([(T - 1000, 108_000, 108_002), (T + 1000, 108_000, 108_002), (T + 1000, 108_100, 108_102)])
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert account_decision(path, life, MID2, D, SPECS, 1000.0) == (Decision.SKIPPED_ORDER, None)


def test_no_quote_until_expiry_is_a_skip_without_trade():
    # sintetico: nessun tick dopo il segnale
    path = quotes([(T - 1000, 108_000, 108_002)])
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert account_decision(path, life, MID2, D, SPECS, 1000.0) == (Decision.NO_QUOTE, None)


def test_distinct_first_quotes_admitting_a_volume_enter_on_the_one_lot_tick():
    path = quotes(wide_first_quote_rows())
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    decision, trade = account_decision(path, life, MID2, D, SPECS, 1000.0)
    # INSIDE ammette 0,10 lotti, (107_994, 108_010) ammette 0,09: vince l'ask più alto con il suo volume
    assert (decision, trade.life.entry.price, trade.volume_c, trade.life.prudential) == (
        Decision.ENTERED,
        108_010,
        9,
        True,
    )


def test_volume_admitted_on_only_some_first_quotes_depends_on_the_order():
    # saldo 280 €: INSIDE ha in fascia 0,09 e 0,10 (300 e 333 € di margine), l'altro tick 0,08 (266,67 €)
    path = quotes(wide_first_quote_rows())
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert account_decision(path, life, MID2, D, SPECS, 280.0) == (Decision.ORDER_DEPENDENT, None)


def test_no_quote_admitting_a_volume_gives_the_reason_of_the_one_lot_tick():
    # sintetico: il solo volume 0,10; con saldo 300 € INSIDE (10,07 €, margine 333 €) è MARGIN_INSUFFICIENT e
    # (107_994, 108_010) (11,44 € circa) è RISK: nessuna ammette, vale il motivo del tick scelto dal lotto fisso
    path = quotes(wide_first_quote_rows())
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    only_ten = [VolumeSpec(SPEC.valid_from_ms, 10, 10, 10)]
    assert account_decision(path, life, MID2, D, only_ten, 300.0) == (Decision.RISK, None)


def test_no_spec_at_the_entry_instant_makes_the_volume_unverifiable():
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert account_decision(touch_path(), life, MID2, D, [], 1000.0) == (Decision.VOLUME_UNVERIFIABLE, None)


# sintetici: i percorsi dei test di `account_decision` con ingresso eseguito, prudenziale, misto, scaduto, saltato e
# senza volume ammesso o senza margine; (percorso, specifiche, saldo)
SIZING_CASES = [
    (touch_path(), SPECS, 1000.0),
    (quotes(wide_first_quote_rows()), SPECS, 1000.0),
    (quotes(wide_first_quote_rows()), SPECS, 280.0),
    (quotes(wide_first_quote_rows()), [VolumeSpec(SPEC.valid_from_ms, 10, 10, 10)], 300.0),
    (first_quote_on_threshold_path(), SPECS, 1000.0),
    (quotes([(T - 1000, 108_000, 108_002), (T + 1000, 108_000, 108_002), (T + 1000, 108_100, 108_102)]), SPECS, 1000.0),
    (quotes([(T - 1000, 108_000, 108_002)]), SPECS, 1000.0),
    (touch_path(), [], 1000.0),
    (touch_path(), SPECS, 10.0),
]


@pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
@pytest.mark.parametrize(("path", "specs", "balance"), SIZING_CASES)
def test_entry_sizing_matches_account_decision(path, specs, balance, direction):
    life = trade_life(path, T, MID2, D, direction, NO_ROLLOVER)
    decision, trade = account_decision(path, life, MID2, D, specs, balance)
    sized, sizing = entry_sizing(path, life.entry, direction, MID2, D, specs, balance)
    assert sized == decision
    if trade is None:
        assert sizing is None
    else:
        assert (sizing.volume_c, sizing.estimated_loss_eur, sizing.margin_eur) == (
            trade.volume_c,
            trade.estimated_loss_eur,
            trade.margin_eur,
        )


def test_entry_sizing_covers_every_entry_reason():
    # sintetico: i casi sopra coprono tutti i motivi d'ingresso del conto, così l'equivalenza non è banale
    seen = set()
    for path, specs, balance in SIZING_CASES:
        life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
        seen.add(entry_sizing(path, life.entry, Direction.LONG, MID2, D, specs, balance)[0])
    assert seen == {
        Decision.ENTERED,
        Decision.ORDER_DEPENDENT,
        Decision.RISK,
        Decision.EXPIRED,
        Decision.SKIPPED_ORDER,
        Decision.NO_QUOTE,
        Decision.VOLUME_UNVERIFIABLE,
        Decision.MARGIN_INSUFFICIENT,
    }


def test_unknown_exit_is_an_executed_trade_with_unknown_net():
    life = trade_life(gap_then_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    _, trade = account_decision(gap_then_touch_path(), life, MID2, D, SPECS, 1000.0)
    assert (trade.life.executed, trade.known, trade.commission_eur) == (True, False, pytest.approx(0.52))
    assert math.isnan(trade.net_eur) and math.isnan(trade.pre_swap_eur) and math.isnan(trade.net_pips)


def test_rollover_crossing_keeps_pre_swap_euro_and_unknown_net():
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, np.array([T + 10 * MIN]))
    _, trade = account_decision(touch_path(), life, MID2, D, SPECS, 1000.0)
    assert trade.pre_swap_eur == pytest.approx(8.5455961) and math.isnan(trade.net_eur)
    assert math.isnan(trade.net_pips) and not trade.known


def test_realized_loss_beyond_eleven_euro_is_flagged():
    path = quotes(gap_through_lower_rows())
    life = trade_life(path, T, MID2, D, Direction.LONG, NO_ROLLOVER)
    _, trade = account_decision(path, life, MID2, D, SPECS, 1000.0)
    # 0,10 lotti: (107_850 − 108_002) punti × 0,10 USD / (215_702 / 200_000) − 0,52 € = −15,2 / 1,07851 − 0,52
    assert trade.known and trade.net_eur == pytest.approx(-14.6135179) and trade.loss_over_limit


def test_a_loss_of_exactly_eleven_euro_is_within_the_limit():
    # sintetico: stesso trade del tocco, con il netto portato a −11,00 € esatti
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    _, trade = account_decision(touch_path(), life, MID2, D, SPECS, 1000.0)
    exact = dataclasses.replace(trade, net_eur=-11.0)
    beyond = dataclasses.replace(trade, net_eur=-11.0 - 1e-9)
    assert (exact.known, exact.loss_over_limit, beyond.loss_over_limit) == (True, False, True)


def test_an_unknown_net_is_never_a_loss_over_the_limit():
    life = trade_life(gap_then_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    _, trade = account_decision(gap_then_touch_path(), life, MID2, D, SPECS, 1000.0)
    assert trade.loss_over_limit is False


# Simulazione del conto (valori sintetici). Probabilità long [0,8, 0,1, 0,1], media a scadenza 0,0, costo stimato
# 0,5 pip: valore atteso netto +6,5 pip per il long, -7,5 per lo short (come nei test del lotto fisso). A D = 10 e
# saldo 1.000 € il long su INSIDE entra con 0,10 lotti (perdita stimata 10,07 €, margine 333,33 €).
GAP = (T + 1000, T + 20 * MIN + 1000)  # lacuna di 20 minuti dopo l'ingresso a T: uscita indeterminabile


def account(signals, probabilities, ticks, distance=D, mean=DEFINED_MEAN, **kwargs):
    barriers = signal_barriers(signals, distance=distance)
    return simulate_account(ticks, barriers, np.array(probabilities), mean, NO_ROLLOVER, SPECS, **kwargs)


def one_lot(signals, probabilities, ticks, distance=D, mean=DEFINED_MEAN, **kwargs):
    barriers = signal_barriers(signals, distance=distance)
    return simulate_one_lot(ticks, barriers, np.array(probabilities), mean, NO_ROLLOVER, **kwargs)


def test_one_lot_enters_and_the_account_skips_for_risk():  # un segnale, D = 40: 0,02 -> 7,59 €, 0,03 -> 11,40 €
    one = one_lot([T], [LONG_P], lane(), distance=40.0)
    acc = account([T], [LONG_P], lane(), distance=40.0)
    assert (one.entries, acc.entries, acc.skipped, acc.commission_eur, acc.trades) == (1, 0, 1, 0.0, [])
    assert acc.decision.tolist() == [Decision.RISK] and acc.busy_until_ms == -1 and acc.balance_eur == 1000.0


def test_account_skip_leaves_the_position_free_while_the_one_lot_is_busy():
    # S1 a T entra solo nel lotto fisso (RISK nel conto); S2 a T + 10 min: per il lotto fisso la posizione è occupata
    # fino alla scadenza, per il conto è libera e anche S2 è RISK
    one = one_lot([T, T + 10 * MIN], [LONG_P] * 2, lane(), distance=40.0)
    acc = account([T, T + 10 * MIN], [LONG_P] * 2, lane(), distance=40.0)
    assert one.position_open.tolist() == [False, True]
    assert acc.position_open.tolist() == [False, False]
    assert acc.decision.tolist() == [Decision.RISK, Decision.RISK] and acc.skipped == 2


def test_balance_carries_the_realized_result():  # tocco a T + 30 min, secondo segnale a T + 45 min
    # ciascun long entra a 108_002 con 0,10 lotti ed esce al tocco con bid 108_100 (mid2 216_202):
    # 98 punti × 0,10 USD / 1,08101 − 0,52 € = 8,5455961 €, 9,2381348 pip netti; il secondo tocco è a T + 75 min
    acc = account([T, T + 45 * MIN], [LONG_P] * 2, lane(touches=(T + 30 * MIN, T + 75 * MIN)))
    assert [t.net_eur for t in acc.trades] == [pytest.approx(8.5455961)] * 2
    assert acc.balance_eur == pytest.approx(1000.0 + acc.trades[0].net_eur + acc.trades[1].net_eur)
    assert (acc.entries, acc.known, acc.unknown, acc.unverified_balance_entries) == (2, 2, 0, 0)
    assert acc.decision.tolist() == [Decision.ENTERED, Decision.ENTERED] and acc.busy_until_ms == T + 75 * MIN
    assert (acc.mean_net_eur, acc.total_net_eur, acc.mean_net_pips) == (
        pytest.approx(8.5455961),
        pytest.approx(2 * 8.5455961),
        pytest.approx(9.2381348),
    )
    assert (acc.commission_eur, acc.balance_verified, acc.skipped) == (pytest.approx(1.04), True, 0)


def test_unknown_result_keeps_trading_on_the_known_balance():
    # S1 a T con lacuna di 20 minuti dopo l'ingresso: uscita indeterminabile, la posizione si libera al primo mid sulla
    # soglia dopo l'ingresso, a T + 60 min. S2 a T + 70 min (libera) esce al tocco a T + 100 min, S3 a T + 110 min
    # (libera) al tocco a T + 140 min: ciascuno 8,5455961 €
    touches = (T + 60 * MIN, T + 100 * MIN, T + 140 * MIN)
    acc = account([T, T + 70 * MIN, T + 110 * MIN], [LONG_P] * 3, lane(touches=touches, gap=GAP))
    assert acc.decision.tolist() == [Decision.ENTERED, Decision.ENTERED, Decision.ENTERED]
    assert (acc.entries, acc.unknown, acc.unverified_balance_entries, acc.balance_verified) == (3, 1, 2, False)
    assert [t.balance_verified for t in acc.trades] == [True, False, False]
    assert acc.balance_eur == pytest.approx(1000.0 + acc.trades[1].net_eur + acc.trades[2].net_eur)  # S1 escluso
    assert math.isnan(acc.trades[0].net_eur) and [t.net_eur for t in acc.trades[1:]] == [pytest.approx(8.5455961)] * 2
    assert math.isnan(acc.total_net_eur) and acc.mean_net_eur == pytest.approx(8.5455961)
    assert acc.commission_eur == pytest.approx(3 * 0.52)  # il trade sconosciuto paga comunque le commissioni
    assert acc.busy_until_ms == T + 140 * MIN


def test_unknown_result_blocks_the_position_until_the_observed_touch():
    # S2 a T + 40 min cade prima del tocco osservato a T + 60 min: posizione occupata, nessun ingresso
    acc = account([T, T + 40 * MIN], [LONG_P] * 2, lane(touches=(T + 60 * MIN,), gap=GAP))
    assert acc.decision.tolist() == [Decision.ENTERED, Decision.POSITION_OPEN]
    assert acc.position_open.tolist() == [False, True] and acc.busy_until_ms == T + 60 * MIN


def test_unknown_result_is_not_dropped_from_the_entries():
    # lo stesso trade con uscita indeterminabile conta fra gli ingressi del conto e del lotto fisso
    ticks = lane(gap=GAP)
    assert (account([T], [LONG_P], ticks).entries, one_lot([T], [LONG_P], ticks).entries) == (1, 1)


def test_balance_not_verified_at_the_start_marks_every_trade():
    acc = account([T], [LONG_P], lane(touches=(T + 30 * MIN,)), balance_verified=False)
    assert [t.balance_verified for t in acc.trades] == [False]
    assert (acc.unverified_balance_entries, acc.balance_verified) == (1, False)


def test_realized_loss_beyond_eleven_euro_is_counted():
    # long che esce sulla soglia inferiore con bid 107_850: netto −14,6135179 € (vedi il test del trade)
    acc = account([T], [LONG_P], quotes(gap_through_lower_rows()))
    assert acc.losses_over_limit == 1 and acc.trades[0].net_eur == pytest.approx(-14.6135179)
    assert acc.balance_eur == pytest.approx(1000.0 - 14.6135179)


def test_loss_within_the_limit_is_not_counted():
    acc = account([T], [LONG_P], touch_path())
    assert acc.losses_over_limit == 0


def test_initial_balance_and_position_carry_over():
    # posizione aperta fino a T + 1 min: S1 a T è occupato; S2 a T + 2 min è libero ma con 299,99 € il margine di 0,09 e
    # 0,10 lotti (300,00 e 333,33 €), i soli in fascia, è insufficiente
    acc = account([T, T + 2 * MIN], [LONG_P] * 2, lane(), busy_until_ms=T + MIN, balance_eur=299.99)
    assert acc.decision.tolist() == [Decision.POSITION_OPEN, Decision.MARGIN_INSUFFICIENT]
    assert (acc.trades, acc.skipped, acc.busy_until_ms, acc.balance_eur) == ([], 1, T + MIN, 299.99)


def test_direction_choice_matches_the_one_lot_simulation():
    # long, short e nessuna scelta (probabilità [0,2, 0,2, 0,6]: valore atteso -0,5 pip per entrambi);
    # i trade di T e T + 6 h scadono a T + 4 h e T + 10 h, quindi ogni segnale trova la posizione libera
    signals = [T, T + 6 * 60 * MIN, T + 12 * 60 * MIN]
    probabilities = [LONG_P, SHORT_P, [0.2, 0.2, 0.6]]
    ticks = lane(end=T + 14 * 60 * MIN)
    one, acc = one_lot(signals, probabilities, ticks), account(signals, probabilities, ticks)
    assert acc.choice.tolist() == one.choice.tolist() == [Choice.LONG, Choice.SHORT, Choice.NONE]
    assert np.array_equal(acc.ev_long, one.ev_long) and np.array_equal(acc.ev_short, one.ev_short)
    assert acc.decision[2] == Decision.NO_CHOICE


def test_positive_tie_is_skipped_without_trade():  # costo negativo (impossibile nei dati) per forzare la parità
    barriers = signal_barriers([T], cost=-1.0)
    acc = simulate_account(lane(), barriers, np.array([[0.5, 0.5, 0.0]]), DEFINED_MEAN, NO_ROLLOVER, SPECS)
    assert (acc.decision.tolist(), acc.choice.tolist(), acc.trades, acc.skipped) == (
        [Decision.POSITIVE_TIE],
        [Choice.TIE],
        [],
        0,
    )


def test_undefined_expiry_mean_makes_the_account_not_evaluable():
    # posizione iniziale aperta fino a T + 1 min: S1 occupato, S2 libero ma non valutabile; nulla cambia
    acc = account([T, T + 2 * MIN], [LONG_P, SHORT_P], lane(), mean=UNDEFINED_MEAN, busy_until_ms=T + MIN)
    assert (acc.evaluable, acc.trades, acc.busy_until_ms, acc.balance_eur) == (False, [], T + MIN, 1000.0)
    assert acc.decision.tolist() == [Decision.POSITION_OPEN, Decision.NOT_EVALUABLE]
    assert acc.position_open.tolist() == [True, False] and acc.choice.tolist() == [Choice.NONE, Choice.NONE]
    assert np.isnan(acc.ev_long).all() and np.isnan(acc.ev_short).all() and acc.skipped == 0
    assert acc.expiry_mean is UNDEFINED_MEAN


def test_account_without_trades_has_undefined_means_and_zero_total():
    acc = account([T], [LONG_P], lane(), distance=40.0)
    assert math.isnan(acc.mean_net_eur) and math.isnan(acc.mean_net_pips) and acc.total_net_eur == 0.0


# Confronto per segnale (valori sintetici).
H = 60 * MIN


def test_one_lot_decisions_follow_the_signal_states():
    # S1 entra, S2 a T + 10 min trova la posizione occupata, S3 (probabilità [0,2, 0,2, 0,6]) non ha scelta, S4 entra
    signals = [T, T + 10 * MIN, T + 6 * H, T + 12 * H]
    probabilities = [LONG_P, LONG_P, [0.2, 0.2, 0.6], SHORT_P]
    one = one_lot(signals, probabilities, lane(end=T + 14 * H))
    decisions = one_lot_decisions(one)
    assert decisions.dtype == np.int8
    assert decisions.tolist() == [Decision.ENTERED, Decision.POSITION_OPEN, Decision.NO_CHOICE, Decision.ENTERED]


def test_one_lot_decisions_take_the_entry_status_of_the_matching_trade():
    # S1 ha un gruppo misto (SKIPPED_ORDER, posizione libera), S2 entra: ogni stato va al suo segnale
    ticks = lane(entry=(INSIDE, TOUCH))
    one = one_lot([T, T + 10 * MIN], [LONG_P] * 2, ticks)
    assert one_lot_decisions(one).tolist() == [Decision.SKIPPED_ORDER, Decision.ENTERED]


@pytest.mark.parametrize(
    ("ticks", "expected"),
    [
        (first_quote_on_threshold_path(), Decision.EXPIRED),
        (quotes([(T - 1000, *INSIDE)]), Decision.NO_QUOTE),  # sintetico: nessun tick dopo il segnale
    ],
)
def test_one_lot_decisions_name_the_unexecuted_entries(ticks, expected):
    assert one_lot_decisions(one_lot([T], [LONG_P], ticks)).tolist() == [expected]


def test_one_lot_decisions_name_the_positive_tie():  # costo negativo (impossibile nei dati) per forzare la parità
    barriers = signal_barriers([T], cost=-1.0)
    one = simulate_one_lot(lane(), barriers, np.array([[0.5, 0.5, 0.0]]), DEFINED_MEAN, NO_ROLLOVER)
    assert one_lot_decisions(one).tolist() == [Decision.POSITIVE_TIE]


def test_one_lot_decisions_when_not_evaluable():
    # posizione iniziale aperta fino a T + 1 min: S1 occupato, S2 libero ma senza media a scadenza
    one = one_lot([T, T + 2 * MIN], [LONG_P, SHORT_P], lane(), mean=UNDEFINED_MEAN, busy_until_ms=T + MIN)
    assert one_lot_decisions(one).tolist() == [Decision.POSITION_OPEN, Decision.NOT_EVALUABLE]


def test_comparison_counts_each_signal_once():
    # sintetico: ingresso comune, solo conto (S2 rischio), solo lotto fisso (S3 posizione aperta), nessun ingresso
    c = compare_simulations(
        np.array([1, 2, 3, 4]),
        np.array([Decision.ENTERED, Decision.ENTERED, Decision.POSITION_OPEN, Decision.NO_CHOICE]),
        np.array([Decision.ENTERED, Decision.RISK, Decision.ENTERED, Decision.NO_CHOICE]),
    )
    assert (c.both, c.one_lot_only, c.account_only) == (1, 1, 1)
    assert c.differences() == [(2, "account", Decision.RISK), (3, "one_lot", Decision.POSITION_OPEN)]


def test_comparison_rejects_arrays_of_different_length():
    with pytest.raises(ValueError, match="lunghezze diverse"):
        compare_simulations(np.array([1, 2]), np.array([Decision.ENTERED]), np.array([Decision.ENTERED, Decision.RISK]))


def test_account_only_entry_names_the_one_lot_open_position():
    # sintetico: S1 (D = 40) entra solo nel lotto fisso, il conto salta per rischio; S2 a T + 15 min (D = 10) trova il
    # lotto fisso ancora aperto, il conto è libero ed entra con 0,10 lotti
    signals = np.array([T, T + 15 * MIN], dtype=np.int64)
    barriers = SignalBarriers(signals, np.full(2, MID2, dtype=np.int64), np.array([40.0, D]), np.full(2, 0.5))
    probabilities = np.array([LONG_P, LONG_P])
    one = simulate_one_lot(lane(), barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER)
    acc = simulate_account(lane(), barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER, SPECS)
    c = compare_simulations(barriers.signal_ms, one_lot_decisions(one), acc.decision)
    assert c.differences() == [(T, "account", Decision.RISK), (T + 15 * MIN, "one_lot", Decision.POSITION_OPEN)]
    assert (c.both, c.one_lot_only, c.account_only) == (0, 1, 1)
    assert [t.volume_c for t in acc.trades] == [10]


def test_every_reason_is_reported():
    # sintetico: il conto non entra per ciascuno dei quattro motivi del dimensionamento (rischio due volte), il lotto
    # fisso non entra due volte per la posizione aperta e una per l'ordine dei tick
    c = compare_simulations(
        np.arange(1, 9),
        np.array([Decision.ENTERED] * 5 + [Decision.POSITION_OPEN, Decision.POSITION_OPEN, Decision.SKIPPED_ORDER]),
        np.array(
            [Decision.VOLUME_UNVERIFIABLE, Decision.RISK, Decision.RISK, Decision.MARGIN_INSUFFICIENT]
            + [Decision.ORDER_DEPENDENT, Decision.ENTERED, Decision.ENTERED, Decision.ENTERED]
        ),
    )
    assert c.reasons() == {
        "account": {
            Decision.VOLUME_UNVERIFIABLE: 1,
            Decision.RISK: 2,
            Decision.MARGIN_INSUFFICIENT: 1,
            Decision.ORDER_DEPENDENT: 1,
        },
        "one_lot": {Decision.POSITION_OPEN: 2, Decision.SKIPPED_ORDER: 1},
    }


def test_reasons_are_empty_without_differences():
    c = compare_simulations(
        np.array([1, 2]),
        np.array([Decision.ENTERED, Decision.NO_CHOICE]),
        np.array([Decision.ENTERED, Decision.NO_CHOICE]),
    )
    assert c.differences() == [] and c.reasons() == {"account": {}, "one_lot": {}}


def test_entered_trades_count_even_with_unknown_result():
    # sintetico: lo stesso trade con uscita indeterminabile entra nel conto e nel lotto fisso: conta in `both`
    ticks = lane(gap=GAP)
    barriers = signal_barriers([T])
    probabilities = np.array([LONG_P])
    one = simulate_one_lot(ticks, barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER)
    acc = simulate_account(ticks, barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER, SPECS)
    assert (one.unknown, acc.unknown) == (1, 1)
    c = compare_simulations(barriers.signal_ms, one_lot_decisions(one), acc.decision)
    assert (c.both, c.one_lot_only, c.account_only, c.differences()) == (1, 0, 0, [])


# Costo extra per trade completato (issue #64), valori sintetici.


@pytest.mark.parametrize("direction, adverse", [(Direction.LONG, 1.079), (Direction.SHORT, 1.081)])
def test_extra_cost_raises_the_estimated_loss(direction, adverse):
    volumes = np.array([10])
    base = estimated_loss_eur(108_000, 108_002, MID2, D, direction, volumes)
    raised = estimated_loss_eur(108_000, 108_002, MID2, D, direction, volumes, extra_cost_pips=1.0)
    assert (raised - base).tolist() == pytest.approx([1.0 / adverse])  # 1 pip × 10 USD × 0,10 lotti


def test_extra_cost_can_lower_the_volume_or_skip_the_entry():
    # D = 10: con 1 pip in più 0,10 lotti perdono 10,99 € e 0,09 lotti 9,89 €; D = 38: 0,03 lotti passano da 10,84 a
    # 11,11 €, fuori fascia
    volumes = [account([T], [LONG_P], touch_path(), extra_cost_pips=c).trades[0].volume_c for c in (0.0, 1.0)]
    assert volumes == [10, 9]
    decisions = [account([T], [LONG_P], lane(), distance=38.0, extra_cost_pips=c).decision[0] for c in (0.0, 1.0)]
    assert decisions == [Decision.ENTERED, Decision.RISK]


def test_extra_cost_leaves_the_account_once():
    # 0,2 pip: il volume resta 0,10 lotti e il tocco esce a mid 1,08101
    base, charged = (account([T], [LONG_P], touch_path(), extra_cost_pips=c) for c in (0.0, 0.2))
    before, after = base.trades[0], charged.trades[0]
    assert after.volume_c == before.volume_c == 10
    assert before.net_eur - after.net_eur == pytest.approx(0.2 / 1.08101)
    assert before.net_pips - after.net_pips == pytest.approx(0.2)
    assert charged.balance_eur == pytest.approx(1000.0 + after.net_eur)
    assert (after.commission_eur, after.life) == (before.commission_eur, before.life)


def test_extra_cost_leaves_an_unknown_swap_alone():
    # rollover attraversato: 0,2 pip non cambiano il volume, e senza netto conosciuto il trade non paga nulla
    crossing = np.array([T + 10 * MIN])
    barriers, probabilities = signal_barriers([T]), np.array([LONG_P])
    base, charged = (
        simulate_account(touch_path(), barriers, probabilities, DEFINED_MEAN, crossing, SPECS, extra_cost_pips=c)
        for c in (0.0, 0.2)
    )
    before, after = base.trades[0], charged.trades[0]
    assert after.volume_c == before.volume_c == 10
    assert after.pre_swap_eur == before.pre_swap_eur == pytest.approx(8.5455961)
    assert after.life.pre_swap_pips == before.life.pre_swap_pips and math.isnan(after.life.net_pips)
    assert math.isnan(after.net_eur) and math.isnan(after.net_pips)
    assert charged.balance_eur == 1000.0


def test_extra_cost_in_euro_follows_volume_and_exit_rate():
    got = extra_cost_eur(0.5, np.array([5, 10]), np.array([200_000, 250_000]))
    assert got.tolist() == pytest.approx([0.25, 0.4])


def test_lower_balance_reaches_the_margin_of_the_next_entry():
    # il primo long perde 13,14 € con 0,09 lotti: restano 300,06 €, sopra i 300 € di margine; con 0,5 pip in più 299,64
    path = quotes(gap_through_lower_rows())
    signals, probabilities = [T, T + 45 * MIN], [LONG_P] * 2
    base, charged = (account(signals, probabilities, path, balance_eur=313.2, extra_cost_pips=c) for c in (0.0, 0.5))
    assert base.decision.tolist() == [Decision.ENTERED, Decision.ENTERED]
    assert charged.decision.tolist() == [Decision.ENTERED, Decision.MARGIN_INSUFFICIENT]
