"""Audit del criterio 3 dell'issue #16: dettaglio di ogni fase S0-S11, così com'è e con un errore forzato.

Uso: `uv run python docs/superpowers/plans/2026-12-03-issue-16-audit-dettaglio.py` dalla cartella del progetto.
"""

import copy
import json
import sys
from pathlib import Path

from forex_prediction.reconcile import Pipeline, default_stages

sys.stdout.reconfigure(encoding="utf-8")

expected = json.loads(Path("tests/expected_issue2.json").read_text(encoding="utf-8"))
p = Pipeline(Path("data/eurusd"))


# perturbazione dell'atteso che fa fallire ciascuna fase
def bump(e, path, delta=1, idx=None):
    d = e
    for k in path[:-1]:
        d = d[k]
    if idx is None:
        d[path[-1]] += delta
    else:
        d[path[-1]][idx] += delta


perturb = {
    "S0": None,
    "S1": lambda e: bump(e, ["ticks_dev"], 5),
    "S2": lambda e: bump(e, ["partitions", "utc_plus_3"], 1),
    "S3": lambda e: bump(e, ["bars", "discordant"], 1),
    "S4": lambda e: bump(e, ["grid", "grid_quarters"], 4, idx=2),
    "S5": lambda e: bump(e, ["windows", "usable_by_period"], 3, idx=3),
    "S6": lambda e: bump(e, ["reconciliation", "h4"], 2, idx=2),
    "S7": lambda e: e["outcomes"][2].__setitem__(1, e["outcomes"][2][1] + 1),
    "S8": lambda e: bump(e, ["training", "pending"], 1, idx=3),
    "S9": lambda e: bump(e, ["brier", "signals"], 1),
    "S10": lambda e: bump(e, ["daily_retained", "gap"], 1, idx=1),
    "S11": lambda e: bump(e, ["brier", "signals"], 1),
}

ids = [f"S{i}" for i in range(12)]
for sid, fn in zip(ids, default_stages(p, expected)):
    s = fn()
    print(f"===== {sid} ok={s.ok} | atteso {s.expected[:200]} | osservato {s.observed[:200]}")
    print(s.drilldown()[:2500])
for sid in ids:
    if perturb[sid] is None:
        continue
    e = copy.deepcopy(expected)
    perturb[sid](e)
    stage = default_stages(p, e)[ids.index(sid)]()
    print(f"##### FORZATO {sid} ok={stage.ok}\n  atteso {stage.expected[:300]}\n  osservato {stage.observed[:300]}")
    print(stage.drilldown()[:2500])
