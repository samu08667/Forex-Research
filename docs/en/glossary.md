# Key terms

> **AI translation.** This selection was translated and simplified with AI, specifically so that English readers can understand the terms I documented in Italian. The [Italian glossary](../GLOSSARY.md) is complete and is the reference if anything differs.

## Forecasts

| Italian | English | Meaning |
|---|---|---|
| Prezzo mid | Mid price | Average of the bid and ask in the same quote |
| Segnale | Signal | An eligible 15-minute close for which the models produce probabilities |
| Soglia | Barrier | One of the two price levels fixed at the signal |
| Esito della tripla barriera | Triple-barrier outcome | Upper level first, lower level first, or neither by expiry. A touch exactly at expiry counts. |
| Primo tocco | First touch | First quote at which the mid price reaches a barrier |
| Scadenza | Expiry | End of the four-hour window without a touch |
| Escursione massima | Maximum excursion | Largest distance from the starting mid price within a window |
| Movimento | Movement | Predicted probability that either barrier will be reached |
| Direzione | Direction | Share of the predicted movement assigned to the upper barrier |

## Evaluation

| Italian | English | Meaning |
|---|---|---|
| Brier medio | Mean Brier score | Average squared error of the three probabilities, summed for each signal. Lower is better |
| Riferimento storico principale | Overall history benchmark | Outcome frequencies in the training data |
| Riferimento per fascia oraria | Time-band benchmark | Outcome frequencies for the same four-hour UTC band |
| Validazione walk-forward | Walk-forward validation | Four consecutive quarters, with models retrained before each one |
| Addestramento crescente | Expanding training set | All earlier signals whose outcome was already known |
| Candidato | Candidate | The one version of each model family entered in the ranking |
| Candidato secondario | Secondary candidate | A trend version declared before the test for comparison only |
| Confronto appaiato | Paired comparison | Difference between two forecasters' Brier scores for each signal, with equal weight for every signal |
| Confronto retrospettivo | Retrospective comparison | A comparison chosen after the test results were known, or read in a way not planned in advance |
| Ricampionamento a blocchi | Block resampling | Drawing whole groups of weeks to estimate uncertainty |

## Trading simulations

| Italian | English | Meaning |
|---|---|---|
| Simulazione a un lotto | Fixed-lot simulation | Every trade uses one standard lot, without account limits |
| Conto da 1.000 € | €1,000 account | Simulation with volume, risk and margin limits |
| Valore atteso netto | Expected net value | Estimated result of a direction after costs |
| Pip netti | Net pips | Trade result after spread, commissions and any overnight financing |
| Ingresso scaduto | Expired entry | The first quote is already at or beyond a barrier, so no trade is opened |
| Prezzo prudenziale | Conservative price | The less favorable price when quotes share the same millisecond and their order is unknown |
| Risultato sconosciuto | Unknown result | A trade that was opened but cannot be fully reconstructed |
| Drawdown massimo | Maximum drawdown | Largest fall from a previous peak |
| Criteri economici | Economic criteria | The two conditions the strategy had to meet |
| Potenza | Power | Probability that a study of this kind detects an advantage of a given size |

## Checks

| Italian | English | Meaning |
|---|---|---|
| Riconciliazione | Reconciliation | The ordered checks S0 to S32, which compare calculated values with expected ones |
| Storico al segnale | History at the signal | Only the data available before the signal |
| Riproduzione al segnale | Replay at the signal | The replay reconstructs the decision using price history up to the signal, then checks entry on the first available quote. It reuses the historical calendar, including exceptions determined later. |
| Discrepanza | Discrepancy | A replayed value that differs from the full run |
| Guardia | Guard test | A test that enforces a rule across the whole codebase |
| Verifica di chiusura | Closing check | The checks a ticket had to pass before it was closed |
