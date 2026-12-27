"""Misure per il piano della #64 sulle sole simulazioni originali: nessuno scenario con costo extra viene eseguito.

Uso: `uv run python docs/superpowers/plans/2026-12-25-issue-64-misure.py`
"""

import json
import time

import numpy as np

from forex_prediction.account import INITIAL_BALANCE_EUR, RISK_MAX_EUR, Decision, extra_cost_eur, margin_eur
from forex_prediction.analysis_archive import ECONOMIC, trade_columns
from forex_prediction.outcomes import distance_mid2
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import run_stages
from forex_prediction.reconcile.economic_test import economic_test_stages
from forex_prediction.training_cache import default_cache_root
from forex_prediction.windows import PIP_MID2, commission_pips

EXTRA = (0.2, 0.5, 1.0)


def extra_cost_adverse_eur(trades, mid2_signal, extra_cost_pips):
    """Il costo extra di ogni trade al mid della soglia avversa, come in `estimated_loss_eur` (ADR 0008)."""
    offset = np.array([distance_mid2(d) for d in trades["distance_pips"]])
    return extra_cost_eur(extra_cost_pips, trades["volume_c"], mid2_signal - trades["choice"] * offset)


def over_limit(trades, mid2_signal, extra_cost_pips):
    """Trade la cui perdita stimata, con il volume originale e il costo extra, supera 11 €."""
    loss = trades["estimated_loss_eur"] + extra_cost_adverse_eur(trades, mid2_signal, extra_cost_pips)
    return int((loss > RISK_MAX_EUR).sum())


def main():
    started = time.perf_counter()
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    print(
        [(s.id, s.ok) for s in run_stages(economic_test_stages(p, expected))], f"{time.perf_counter() - started:.0f} s"
    )
    b = p.economic.searchable_barriers
    signals = next(iter(p.economic_simulations.values())).signal_ms[0]
    own = b.take(np.searchsorted(b.signal_ms, signals))  # `b` parte dallo storico: qui solo il test economico
    floor = np.isclose(own.distance_pips, 2 * own.cost_pips)
    raised = {c: int((own.distance_pips < 2 * (own.cost_pips + c)).sum()) for c in EXTRA}
    print(
        f"segnali {len(own)}, soglia al minimo per i costi {int(floor.sum())}, minimo alzato dal costo extra {raised}"
    )
    for family, sim in p.economic_simulations.items():
        table = trade_columns(ECONOMIC, sim, b)
        for name in ("one_lot", "account"):
            t = {
                k: v[(table["simulation"] == name) & (table["decision"] == Decision.ENTERED)] for k, v in table.items()
            }
            half_entry = np.abs(2 * t["entry_price"] - t["entry_mid2"]) / PIP_MID2
            half_exit = np.abs(2 * t["exit_price"] - t["exit_mid2"]) / PIP_MID2
            print(f"{family} {name}: ingressi {len(t['known'])}, conosciuti {int(t['known'].sum())}")
            mid = t["choice"].astype(np.int64) * (t["exit_mid2"] - t["entry_mid2"]) / PIP_MID2
            residual = np.abs(mid - half_entry - half_exit - t["gross_pips"]).max()
            fee = t["gross_pips"] - t["net_pips"]
            print(
                f"  mid {mid.sum():.4f}, spread {(half_entry + half_exit).sum():.4f}, "
                f"lordo {t['gross_pips'].sum():.4f}, commissioni {fee.sum():.4f}, "
                f"netto {t['net_pips'].sum():.4f}, scarto massimo {residual:.1e}"
            )
            rows = np.searchsorted(b.signal_ms, t["signal_ms"])
            wait = t["entry_ms"] - t["signal_ms"]
            print(
                f"  spread stimato al segnale {(b.cost_pips[rows] - 2 * commission_pips(b.mid2[rows])).sum():.4f}, "
                f"attesa ms {np.quantile(wait, (0.5, 0.9, 0.99))}, oltre 1 s {int((wait > 1000).sum())}"
            )
            if name == "account":
                before = INITIAL_BALANCE_EUR + np.concatenate([[0], np.cumsum(t["net_eur"])[:-1]])
                per_pip = extra_cost_eur(1.0, t["volume_c"], t["exit_mid2"])
                out = {c: over_limit(t, b.mid2[rows], c) for c in EXTRA}
                print(
                    f"  saldo minimo {before.min():.2f}, margine massimo {margin_eur(t['volume_c']).max():.2f}, "
                    f"euro per pip {per_pip.mean():.4f}, trade oltre 11 € col volume originale {out}"
                )
    clock = time.perf_counter()
    del p.economic_simulations
    p.economic_simulations
    print(f"sei simulazioni economiche: {time.perf_counter() - clock:.1f} s")


if __name__ == "__main__":
    main()
