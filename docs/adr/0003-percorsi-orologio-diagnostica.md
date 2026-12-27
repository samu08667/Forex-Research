# ADR 0003 — Percorsi, intervallo dell'orologio e dettaglio delle fasi di `reconcile` (issue #16)

Stato: accettata il 2026-12-03 (issue #16).

## Contesto

La revisione della PR #14 ha lasciato tre rilievi Minor, rinviati nel commento di chiusura dell'issue #2. Primo rilievo: i percorsi predefiniti di `forex-issue2` erano relativi alla cartella da cui si lanciava il comando. Secondo: l'intervallo coperto dall'orologio del server (dal 2022 al 2027) non era segnato da nessuna parte. Terzo: il dettaglio di alcune fasi della riconciliazione non diceva dove stesse lo scostamento. Nessuno dei tre cambia i conteggi della specifica.

## Decisioni

1. **La cartella del progetto è definita in un solo punto.** `forex_prediction/paths.py` la ricava dalla posizione del pacchetto: da `src/forex_prediction/` risale di due livelli. Da lì derivano la configurazione (`config/…`), il dataset (`data/eurusd`), i valori attesi (`tests/expected_issue2.json`) e il report (`artifacts/issue2_report.md`). Le opzioni `--dataset`, `--expected` e `--report` passate dall'utente restano relative alla cartella corrente. Il calcolo richiede l'installazione modificabile di `uv sync`. Sotto pytest `src/` è già nel percorso di importazione, quindi lo verifica `test_installed_package_finds_the_project_root`, che importa il pacchetto in un processo separato, fuori dal progetto e senza `PYTHONPATH`: con un'installazione non modificabile la cartella trovata sarebbe dentro `.venv` e il test fallirebbe. Variante scartata: una variabile d'ambiente per la radice, perché non ha casi d'uso e aggiungerebbe un secondo punto da cui la radice dipende.
2. **L'intervallo dell'orologio resta 2022–2027**, per decisione dell'utente. Fuori dall'intervallo la conversione dà `ClockError`, e il dataset finisce il 28 luglio 2026. Il limite è segnato da un commento accanto a `_LAST_YEAR` in `clock.py`. Due test coprono il confine del 1° gennaio 2028: l'ultimo istante del 2027 si converte, il primo del 2028 dà `ClockError`. Resta aperta la possibilità di calcolare in futuro l'intervallo dai dati.
3. **Il dettaglio di ogni fase localizza lo scostamento.** Ogni fase è stata fatta fallire con un valore atteso alterato, usando lo script `docs/superpowers/plans/2026-12-03-issue-16-audit-dettaglio.py`. Esito:

   | Fase | Errore forzato | Prima della correzione |
   | --- | --- | --- |
   | S0 | (non forzabile dall'atteso) | già conforme: ogni problema nomina il file |
   | S1 | tick dello sviluppo + 5 | tick per mese di tutto il dataset, nessuna differenza, nessuna posizione per l'ordine |
   | S2 | UTC+3 + 1 | solo «nessuna partizione in contrasto con la regola di New York» |
   | S3 | discordanti + 1 | non nominava il conteggio diverso, e affermava senza verificarlo che le solo-broker fossero un unico buco |
   | S4 | trimestre 3 + 4 | settimane anomale di tutto il periodo, non del trimestre diverso |
   | S5 | usabili, trimestre 3 + 3 | solo finestre insufficienti per giorno |
   | S6, S7, S8, S11 | un conteggio + 1 o + 2 | già conformi: primo trimestre o confine diverso e relativi elementi |
   | S9 | segnali + 1 | differenze dei Brier, ma non dei segnali né per trimestre |
   | S10 | conservati per lacuna, trimestre 2 + 1 | il trend conservato mostrava solo le due liste intere |

   La regola è questa: il dettaglio di una fase con conteggi inizia con una riga «etichetta: osservato X, atteso Y (differenza d)» per ogni elemento diverso. Seguono le date, i giorni o i segnali, ristretti al primo periodo diverso. Corrette S1, S2, S3, S4, S5, S9 e S10. Un test di archivio per ciascuna forza l'errore e controlla il dettaglio.

## Conseguenze

- Nessun conteggio della specifica cambia: `tests/expected_issue2.json` e `config/` restano invariati.
- `uv run forex-issue2 reconcile` dà lo stesso esito da qualunque cartella. Da fuori dal progetto si lancia con `uv run --project <cartella del progetto>`.
- Prima di usare dati dal 1° gennaio 2028 va esteso l'intervallo dell'orologio.
