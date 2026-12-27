"""Regole semplici per la simulazione a un lotto (issue #65): sempre long, sempre short, short nell'ora delle 16 UTC.

Ogni regola diventa una matrice di probabilità fittizie da passare a `simulate_one_lot`, così prima quotazione, una
sola posizione, soglie, scadenza, spread e commissioni sono quelli delle strategie dei modelli. Le probabilità seguono
l'ordine di `Outcome`: (1, 0, 0) chiede un long, (0, 1, 0) uno short, (0, 0, 1) nessun ingresso. Dipendono solo
dall'istante del segnale, noto alla decisione: `eligible_signals` dice su quali la regola può aprire.

Che cosa succede in `simulate_one_lot`:

- La direzione chiesta ha valore atteso netto `d − c` (distanza delle soglie meno costo stimato). Se non è positivo la
  simulazione non entra e il segnale non compare fra i trade. Per i segnali ammessi non può accadere, perché
  `compute_thresholds` fissa `d` ad almeno il doppio di `c`; può accadere con barriere costruite in altro modo.
- Con (0, 0, 1) il valore atteso è la media a scadenza, con segno opposto per long e short, meno `c`. Nessun ingresso
  vale quindi solo se la media in valore assoluto non supera `c`: chi usa le regole lo verifica sui propri segnali.
- A posizione aperta il segnale si salta e non si recupera. Una posizione si chiude al tocco o alla prima quotazione da
  quattro ore dopo il segnale in poi. Alle 16:00 una regola oraria trova quindi chiusa la posizione del giorno prima,
  salvo una posizione iniziale ancora aperta o una lunga lacuna nei tick.
- «short 16:00-16:59» entra a ogni segnale dell'ora a posizione libera. Se la posizione si chiude dentro l'ora rientra
  al segnale dopo, fino a quattro ingressi al giorno (minuti 0, 15, 30 e 45). Se manca il segnale delle 16:00 vale il
  successivo dell'ora.
- Con la media a scadenza indefinita la simulazione non è valutabile, come per i modelli.

I valori attesi registrati (`OneLotSimulation.ev_long` ed `ev_short`) nascono da queste probabilità fittizie: non hanno
significato previsivo e non si confrontano con quelli dei modelli.
"""

import numpy as np

from forex_prediction.candidates import DAY_MS
from forex_prediction.outcomes import Outcome

HOUR_MS = 3_600_000
# Per ogni regola l'esito a cui va probabilità 1 e l'intervallo del giorno UTC `[inizio, fine)`, in ms, dei segnali
# idonei. L'orario è quello del segnale, non quello dell'ingresso.
SIMPLE_RULES: dict[str, tuple[Outcome, int, int]] = {
    "always long": (Outcome.UPPER, 0, DAY_MS),
    "always short": (Outcome.LOWER, 0, DAY_MS),
    "short 16:00-16:59": (Outcome.LOWER, 16 * HOUR_MS, 17 * HOUR_MS),
}


def eligible_signals(rule: str, signal_ms: np.ndarray) -> np.ndarray:
    """Un bool per segnale: vero se la regola `rule` di `SIMPLE_RULES` può aprire un trade su quel segnale."""
    _, start, end = SIMPLE_RULES[rule]
    time_of_day = np.asarray(signal_ms, dtype=np.int64) % DAY_MS
    return (time_of_day >= start) & (time_of_day < end)


def rule_probabilities(rule: str, signal_ms: np.ndarray) -> np.ndarray:
    """Probabilità fittizie `(n, 3)` della regola `rule` di `SIMPLE_RULES` per i segnali dati."""
    outcome, _, _ = SIMPLE_RULES[rule]
    return np.eye(3)[np.where(eligible_signals(rule, signal_ms), outcome, Outcome.EXPIRY)]
