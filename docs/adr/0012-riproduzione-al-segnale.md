# ADR 0012 — Riproduzione al segnale sul campione di validazione (issue #10)

Stato: accettata il 2026-12-05 (issue #10). Le decisioni 1–8 sono state confermate dall'utente prima di scrivere il codice; la decisione 8 comprende il caso del 4 giugno 2025, deciso prima di eseguire S18 sui dati. Le decisioni 9 e 10 e le scelte del campione elencate nella decisione 7 registrano punti fissati durante l'implementazione, dove il piano lasciava libertà.

## Contesto

L'issue #10 chiede di rieseguire alcuni segnali di validazione con gli stessi modelli già addestrati e con i dati disponibili separatamente ai due istanti decisionali: alla chiusura M15 solo i tick strettamente precedenti; dopo la decisione, la sola prima quotazione. Chiede anche di dimostrare che cambiare solo la prima quotazione lascia invariate probabilità e scelta, di coprire confini H4, cambi d'ora, riaperture settimanali e lacune documentate, e di risolvere le discrepanze prima del test predittivo. La specifica (`docs/primo-esperimento.md`) fissa:

- riga 41: alla chiusura M15 si fissano indicatori, soglie, probabilità e, a posizione libera, la scelta fra long, short e nessun ingresso; la prima quotazione successiva serve a verificare l'ingresso e il prezzo; la previsione resta anche se quella quotazione fa scadere il segnale;
- riga 43: la previsione si fissa prima di elaborare i tick all'istante M15, che appartengono alla candela nuova e sono già utilizzabili per l'ingresso;
- riga 45: calendario ordinario documentato e variazioni comunicate dal broker entro l'istante del segnale;
- riga 47: finestre di quattro ore comprese nelle quattro settimane precedenti;
- riga 49: scadenza di ogni finestra storica strettamente precedente al segnale;
- riga 57: costo stimato dallo spread dell'ultima quotazione disponibile al segnale;
- righe 92–98: lacune e perdita degli input M15;
- righe 112–120: volume, margine e fascia di rischio del conto;
- righe 124–126: scelta solo a posizione libera, prima quotazione successiva al segnale, ingresso scaduto sulla soglia o oltre;
- righe 143–147: casi della prima quotazione nelle due valutazioni;
- righe 266–272: confini H4 e riapertura settimanale;
- righe 276–286: trend giornaliero;
- righe 342, 394–400, 413 e 416: le lacune di maggio 2024 e del 4 giugno 2025 e i quattro candidati del quarto trimestre esclusi per prezzi M15;
- riga 532: durante lo sviluppo si ripete il calcolo di alcuni segnali di validazione con il solo storico disponibile fino all'emissione, ripartendo dagli stessi modelli già addestrati; si confrontano soglie, probabilità e decisione con la simulazione completa e si verifica la causa di ogni differenza prima del test finale.

La riga 532 non dice quanti né quali segnali, e la specifica non dà conteggi contro cui provare varianti: le decisioni sotto sono scelte, motivate qui e provate dai test. Il codice è in `src/forex_prediction/candidate_models.py` (modelli del trimestre), `replay.py` (riproduzione di un segnale), `replay_sample.py` (campione) e `reconcile/replay.py` (fase S18, ADR 0010).

## Decisioni

1. **Modelli.** «Gli stessi modelli già addestrati» sono gli oggetti del walk-forward di S12–S14, non un nuovo addestramento. La logistica conserva il `LogisticRegression` del trimestre, il boosting il `GradientBoostingClassifier` (previsione allo stadio `n_estimators` selezionato), la MLP una copia dei pesi a ogni durata raggiunta: senza la copia, la rete del candidato a 25 epoche sarebbe già stata prolungata a 50. `candidate_models` ne ricava un previsore per trimestre (`QuarterModel`), `model_at` sceglie quello del trimestre del segnale. Test: `test_candidate_models_reproduce_the_selected_run`, `test_model_at_picks_the_quarter_and_rejects_outside`.
2. **Modelli riprodotti.** Cinque, con queste chiavi: `logistic`, `boosting` e `mlp` (i candidati della classifica, ADR 0009, decisione 10, tutti in versione base), più `boosting trend` e `mlp trend` (i candidati secondari, ADR 0009, decisione 11, dichiarati dalla costante `SECONDARY_CANDIDATES`). Per tutti e cinque si riproducono probabilità, scelta e verifica dell'ingresso, ciascuno con la media a scadenza della propria versione; così il trend H4 e quello giornaliero passano per un modello anche ai confini H4 e alle riaperture. Le nove feature si confrontano tutte. Un modello con trend non ha voce in un segnale senza trend (versione sospesa), né nella riproduzione né nell'esecuzione completa. Test: `test_candidate_models_keys_and_versions`, `test_model_key_names_the_version_only_off_the_ranked_candidate`, `test_secondary_equal_to_the_ranked_candidate_raises`.
3. **Storico al segnale.** Tick con `t − HISTORY_MS <= utc_ms < t` e barre del broker con `start_ms + 15 min <= t` (`history_before`), con `HISTORY_MS = 35 giorni`: 28 giorni di finestre (riga 47), la barra che chiude all'inizio della prima finestra e una settimana di margine per il trend giornaliero conservato. Le candele M15, H4 e giornaliere si estendono con candele vuote fino a quella che contiene `t` (`extend_candles`, e `build_candidates(..., d1=...)` riceve le giornaliere estese): senza tick dopo `t` mancherebbero la candela giornaliera di un segnale delle 00:00 e la M15 che chiude al segnale dopo una lacuna. Calendario, eccezioni, festività di sessione e specifiche dei volumi restano i file di `config/`: sono input documentati, non ricostruiti dai tick (riga 45). `decide_at` rifiuta con `ValueError` un tick con `utc_ms >= t` o una barra non chiusa. Test: `test_history_excludes_the_tick_at_the_signal_instant`, `test_history_starts_at_the_history_span`, `test_history_drops_broker_bars_not_closed_at_the_signal`, `test_decide_at_rejects_ticks_at_or_after_the_signal`, `test_midnight_signal_matches_the_pipeline`; il taglio a 35 giorni è un'ottimizzazione e `test_longer_history_gives_the_same_decision` lo confronta con uno storico più lungo.
4. **Stato della posizione.** La riproduzione riceve lo stato (`PositionState`: `busy_until_ms`, saldo noto, saldo verificato) e lo confronta a parità: nel campione è sempre la posizione libera con 1.000 € (`PositionState(-1, INITIAL_BALANCE_EUR, True)`). La catena di posizioni e saldi sui dati reali spetta all'issue #11 (eseguita: ADR 0015, decisioni 1 e 2; S18 riproduce comunque solo a posizione libera con 1.000 €). Con la posizione occupata (`busy_until_ms >= t`, ADR 0007, decisione 5) `check_entry` restituisce `POSITION_OPEN` senza leggere la prima quotazione. Test: `test_constants_and_initial_position_state`, `test_busy_position_does_not_read_the_quote`.
5. **Esecuzione completa di riferimento** (`full_replay`). Per ogni segnale del campione: motivi di esclusione di `Pipeline.cands`, barriere di `Pipeline.barriers`, feature di `Pipeline.features`, probabilità della run selezionata di ciascun modello (le stesse da cui `paired_scores` calcola i Brier di S17: `QuarterFit.probabilities`, `BoostingQuarter.probabilities[n_estimators]`, `MLPQuarter.probabilities[epochs]`, scelte da `version_choice.selected_run`), scelta con `signal_choices` e la media a scadenza della versione e del confine (`Pipeline.expiry_means`, lo stesso calcolo che usa S15), ingresso con `trade_life` e `account_decision` sui tick completi, saldo 1.000 €.
6. **Uguaglianza.** Interi, motivi, stati e scelte uguali esattamente. Feature, distanza e costo uguali esattamente, perché vengono dagli stessi interi con la stessa aritmetica. Le probabilità uguali entro `PROBABILITY_TOLERANCE = 1e-12` in valore assoluto, perché una riga sola e il lotto del trimestre possono passare per kernel BLAS diversi. Una scelta che cambia resta una discrepanza anche con le probabilità entro la tolleranza. `replay_differences` confronta solo i motivi se differiscono; altrimenti i campi del segnale e poi, per modello in ordine di chiave, `probabilities`, `choice`, `one_lot`, `decision`, `direction`, `entry_ms`, `price`, `volume_c`. S18 riporta lo scarto massimo osservato delle probabilità. Test: `test_replay_differences_accepts_probabilities_within_tolerance`, `test_replay_differences_flags_a_changed_choice_within_tolerance`, `test_replay_differences_reports_only_the_reasons_of_an_excluded_signal`, `test_replay_differences_names_a_differing_feature_and_a_missing_model`.
7. **Campione** (criterio 4; `replay_sample`). Sui candidati della griglia di validazione (`QUARTER_STARTS_UTC[0] <= t < QUARTER_STARTS_UTC[-1]`), ammessi o esclusi, una categoria per riga; un istante in più categorie si riproduce una volta (`sample_instants`).
   - `quarter_start`: il primo segnale ammesso di ciascun trimestre (cambio di modello).
   - `h4_boundary`: per trimestre, il primo segnale ammesso con `t % H4 == 0` e `t % DAY != 0`, e il segnale ammesso successivo.
   - `day_boundary`: per trimestre, il primo segnale ammesso con `t % DAY == 0`.
   - `weekly_reopen`: per trimestre, la prima sessione dopo un fine settimana: il primo candidato della sessione, l'ultimo candidato escluso per `TREND_H4` e il primo segnale ammesso.
   - `dst`: per ogni cambio d'ora nella validazione dei fusi di `SESSION_HOURS` (Sydney, Londra, New York; Tokyo non ne ha), il primo segnale ammesso dall'istante del cambio e, nelle 24 ore successive a quel segnale, ogni segnale ammesso in cui l'indicatore della sessione di quel centro cambia rispetto al segnale ammesso precedente.
   - `documented_gap`: ogni sequenza di candidati consecutivi della griglia esclusi per `CALENDAR` o `PRICES_M15`: il primo e l'ultimo della sequenza, l'ultimo segnale ammesso prima e il primo dopo; in più, tutti i candidati di validazione esclusi per `PRICES_M15`.

   **Scelte dove la regola lasciava libertà** (docstring di `replay_sample.py`):
   - `h4_boundary`: il segnale «successivo» è il primo ammesso dopo il confine fra tutti i candidati di validazione, anche se cade nel trimestre seguente.
   - `weekly_reopen`: la prima sessione dopo un fine settimana è la prima sessione della sua settimana (`trade.week_start_ms` dell'apertura diverso da quello della sessione precedente) che apre dal confine del trimestre e ha candidati di validazione; la prima sessione dell'elenco conta come riapertura. I candidati della sessione sono quelli con `open_ms < t <= close_ms`. L'ultimo escluso per `TREND_H4` si cerca prima del primo ammesso della sessione (in tutta la sessione se non ce n'è): un'esclusione dopo il primo ammesso non viene dalla riapertura. Se manca, si omette.
   - `dst`: la finestra è semiaperta, `[s, s + 24 h)` dal primo ammesso `s`; il segnale esattamente 24 ore dopo non entra. Il primo confronto degli indicatori è con `s`.
   - `documented_gap`: le sequenze sono voci consecutive dei candidati di validazione, anche a cavallo di un fine settimana; una sequenza che comincia prima della validazione è tagliata al suo inizio, perché il campione considera solo candidati di validazione. L'ammesso prima o dopo che manca fra i candidati di validazione si omette.
   - **Cambi d'ora.** Cadono tutti di domenica, a mercato chiuso: il primo segnale ammesso dopo ciascuno è il lunedì alle 04:00 UTC, alla fine delle esclusioni `TREND_H4` della riapertura. La categoria `dst` copre il cambio degli indicatori nella prima giornata; la domenica sera dopo il cambio la coprono i candidati di `weekly_reopen` (primo candidato ed ultimo escluso per `TREND_H4`).

   Test: `test_categories_are_the_six_of_d7`, `test_quarter_start_is_the_first_admitted_signal`, `test_h4_boundary_takes_the_first_non_midnight_boundary_and_the_next`, `test_day_boundary_takes_the_first_midnight_signal`, `test_weekly_reopen_takes_first_candidate_last_h4_exclusion_first_admitted`, `test_weekly_reopen_skips_sessions_of_a_week_already_open`, `test_dst_transitions_in_validation`, `test_dst_transitions_interval_is_half_open`, `test_dst_takes_the_session_flag_changes_after_the_transition`, `test_documented_gap_takes_run_edges_and_neighbours`, `test_sample_ignores_candidates_outside_the_boundaries`, `test_sample_instants_are_unique_and_sorted` (tutti in `tests/test_replay_sample.py`).
8. **Discrepanze.** Le cause possibili sono tre:
   - un errore della riproduzione (storico troppo corto, candela mancante): si corregge la riproduzione, con un test;
   - uno scarto numerico entro la tolleranza della decisione 6: non è una discrepanza;
   - una regola dell'esecuzione completa che usa dati successivi al segnale: ci si ferma e la si riporta all'utente con la causa e con le varianti della regola provate contro i conteggi della specifica (CLAUDE.md); non si cambia codice di produzione né `config/` prima della sua decisione.

   **Caso deciso: 4 giugno 2025, 21:30 UTC.** L'ultimo tick prima della lacuna è delle 21:15:19.719, il successivo delle 21:42:25.633 (riga 400). Il segnale delle 21:30 è escluso per `PRICES_M15` da `bars_ending_in_gap` (ADR 0001, decisione 9), che guarda il tick successivo al segnale. Alle 21:30 erano passati solo 14 min 40 s dall'ultimo tick, quindi con il solo storico al segnale il candidato risulta ammesso. **La regola resta**, perché la specifica ha deciso il caso in modo esplicito: la riga 400 dice che prima dell'interruzione era disponibile solo la chiusura delle 21:15 e conta zero previsioni ammesse; la riga 342 conta 4 istanti con input M15 indeterminati per la pausa del 4 giugno 2025, e la tabella della riga 413 («Mag–lug 2025») (con la riga 416) mette i 4 esclusi per prezzi M15 nel trimestre maggio–luglio 2025, tutti il 4 giugno. Il caso diventa una **discrepanza accettata**.
   - L'esito del segnale, se fosse ammesso, sarebbe comunque indeterminato (lacuna fra le 21:30 e le 21:42): il Brier non cambia in nessun caso. L'effetto economico è al più un trade in un anno di validazione.
   - **Elenco chiuso.** Le discrepanze accettate stanno nella chiave `replay.accepted` di `tests/expected_issue2.json` (istante, campo, modello, valore della riproduzione, valore completo) e in questo ADR. S18 è OK solo se le discrepanze osservate, ordinate, coincidono esattamente con l'elenco: un caso nuovo, o un caso atteso che sparisce, la fanno fallire; l'elenco non è un filtro. Test: `test_s18_passes_with_exactly_the_accepted_differences`, `test_s18_fails_on_a_new_difference`, `test_s18_fails_when_an_accepted_difference_disappears`.
   - L'elenco ha una sola voce: `["2025-06-04 21:30:00", "reasons", "", "0", "4"]`, cioè motivi 0 (ammesso) nella riproduzione e 4 (`PRICES_M15`) nell'esecuzione completa; il modello è vuoto perché la discrepanza è del segnale.
   - **Limite noto della stessa famiglia.** Le eccezioni di calendario fissate dall'ultimo tick osservato (per esempio la seduta parziale del 24 dicembre 2024, con l'orario incerto dall'ultimo tick delle 19:55:56.151 in `config/calendar_exceptions.csv`) usano anch'esse un dato successivo ai segnali che precedono quel tick. Per la decisione 3 sono input documentati e la riproduzione non le vede: S18 non le può segnalare come discrepanze.
9. **Due tempi e verifica dell'ingresso.** `replay_signal` calcola prima la decisione al segnale (`history_before`, `decide_at` → `SignalDecision`) e solo dopo legge la prima quotazione (`first_quote`: i tick del primo millisecondo con `utc_ms >= t`, compreso il tick marcato esattamente a `t`, vuota oltre la scadenza) in `check_entry`, per ogni chiave di `decision.choice`. `check_entry` usa `entry_quote` e `entry_sizing`, estratto da `account_decision` senza cambiarne la logica, così volume, margine e fascia vengono dalle funzioni di produzione. `EntryCheck.entry` è `None` quando la prima quotazione non si legge: posizione occupata, nessuna direzione (`NO_CHOICE`) o parità positiva (`POSITIVE_TIE`); nessuno stato d'ingresso descrive questi casi. `check_entry` dà `KeyError` per un modello senza scelta nella decisione. Test: `test_tick_at_the_signal_instant_is_the_first_quote_only`, `test_first_quote_on_the_threshold_expires_for_both`, `test_first_quote_after_expiry_is_no_quote`, `test_no_direction_does_not_read_the_quote`, `test_low_balance_gives_margin_insufficient`, `test_model_without_a_choice_is_a_key_error`.
   - **Prova del criterio 3** (`test_changing_only_the_first_quote_keeps_the_decision_and_expires_the_entry`). Segnale 2024-08-01 00:00 UTC (primo segnale di validazione: inizio del trimestre e mezzanotte), modello `boosting`, scelta short, distanza 11,5 pip (230 unità di `mid2`). Si sostituisce solo la prima quotazione con un tick esattamente sulla soglia superiore, con spread di 1 punto, perché `bid + ask` ha la parità dello spread e la soglia è dispari (con 2 punti sarebbe impossibile). Probabilità e scelta restano identiche, l'ingresso passa da eseguito a scaduto (`EXPIRED` per il lotto e per il conto), `simulate_one_lot` dà 0 ingressi e 1 ingresso scaduto, `simulate_account` 0 ingressi e 0,0 € di commissioni. `entry_quote` fa scadere anche il short sulla soglia superiore, perché la condizione è il mid strettamente fra le soglie. `test_removing_every_tick_after_the_signal_keeps_the_decision` toglie tutti i tick da `t` in poi: stessa decisione, e `NO_QUOTE` per ogni modello con una direzione.
10. **Fase S18.** `forex-issue2 reconcile` ha una fase S18 (`reconcile/replay.py`) che riproduce ogni istante del campione con `replay_signal` e lo confronta con `full_replay`. È OK solo se le discrepanze osservate coincidono con `replay.accepted` (decisione 8) **e** i conteggi coincidono con `replay.counts`: istanti per categoria, istanti distinti, ammessi, scelte long/short/nessuna per modello (nessuna = `NONE` o parità) e decisioni del conto per modello. `replay.counts.admitted` conta i segnali ammessi **nella riproduzione**; la colonna «ammessi (completa)» della tabella del report conta quelli dell'esecuzione completa. Differiscono di un segnale, il caso accettato del 4 giugno 2025 alle 21:30. I conteggi non sono della specifica: sono registrati dalla prima esecuzione, come quelli di S15 (ADR 0007, decisione 8). Test: `test_replay_counts_of_the_synthetic_sample`, `test_s18_fails_on_a_differing_count`, `test_s18_reports_the_maximum_probability_gap`, e sui dati `test_s18_passes_with_the_expected_values`, `test_s18_detail_names_the_differing_count`, `test_s18_without_expected_values_still_shows_the_table` (in `tests/test_reconcile.py`).

## Differenze trovate e loro soluzione

La prima esecuzione di S18 sui dati (`artifacts/issue10_s18_run1.txt`, fuori da git; S0–S17 OK, S18 fallita solo per la chiave `replay` mancante) ha trovato **una sola discrepanza**: il 4 giugno 2025 alle 21:30, campo `reasons`, riproduzione 0, esecuzione completa 4. È il caso deciso della decisione 8 ed è entrato in `replay.accepted`. Nessun'altra differenza: nessun errore della riproduzione da correggere, nessuna nuova regola dell'esecuzione completa con dati successivi al segnale, nessuna eccezione di calendario nuova nei tick.

Durante lo sviluppo i problemi che la riproduzione avrebbe incontrato sono stati affrontati prima di S18, con un test ciascuno: il segnale delle 00:00 senza tick nel nuovo giorno e la M15 che chiude al segnale dopo una lacuna (candele estese, decisione 3); il tick marcato esattamente all'istante del segnale (fuori dallo storico, dentro la prima quotazione); la barra del broker che inizia al segnale (non chiusa, esclusa).

## Risultati di S18

Dati di sviluppo; chiave `replay` di `tests/expected_issue2.json`. Riproduce: `uv run forex-issue2 reconcile --explain S18`.

| Categoria | Istanti | Ammessi (completa) | Con discrepanze |
| --- | ---: | ---: | ---: |
| `quarter_start` | 4 | 4 | 0 |
| `h4_boundary` | 8 | 8 | 0 |
| `day_boundary` | 4 | 4 | 0 |
| `weekly_reopen` | 12 | 4 | 0 |
| `dst` | 17 | 17 | 0 |
| `documented_gap` | 18 | 8 | 1 |

- **Istanti distinti:** 57 (un istante in più categorie conta una volta); **ammessi nella riproduzione:** 40, nell'esecuzione completa 39.
- **Contenuto del campione:** i primi segnali dei trimestri sono il 1° agosto 2024 00:00, il 1° novembre 2024 00:00, il 3 febbraio 2025 04:00 e il 1° maggio 2025 00:00; le riaperture danno per trimestre il primo candidato (21:30 o 22:30), l'ultimo escluso per `TREND_H4` (03:45) e il primo ammesso (04:00); i cambi d'ora sono 6 (Sydney 2, Londra 2, New York 2); le lacune documentate sono il 24 e il 31 dicembre 2024, il 18 aprile 2025 (Venerdì santo) e il 4 giugno 2025 (16:45, 21:30–22:15, 22:30).
- **Scelte** (long / short / nessuna) e **decisioni del conto**: ogni direzione scelta è entrata (`ENTERED`), il resto è `NO_CHOICE`; nel campione nessun ingresso scaduto e nessun `NO_QUOTE`.

  | Modello | Long | Short | Nessuna | `ENTERED` | `NO_CHOICE` |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | `logistic` | 0 | 6 | 34 | 6 | 34 |
  | `boosting` | 6 | 9 | 25 | 15 | 25 |
  | `mlp` | 5 | 10 | 25 | 15 | 25 |
  | `boosting trend` | 7 | 10 | 23 | 17 | 23 |
  | `mlp trend` | 1 | 6 | 33 | 7 | 33 |

- **Scarto massimo delle probabilità:** 2,22e-16, contro la tolleranza 1e-12.
- **Discrepanze:** solo quella accettata della decisione 8.

## Prove

- `uv run forex-issue2 reconcile --explain S18`: S0–S18 OK, codice di uscita 0, con la tabella per categoria, la discrepanza accettata «(ADR 0012)» e lo scarto massimo delle probabilità.
- `uv run pytest tests/test_replay.py -k first_quote`: la prima quotazione (tick all'istante del segnale, soglia, oltre la scadenza) e la prova del criterio 3.
- `uv run pytest tests/test_replay_sample.py tests/test_candidate_models.py`; `uv run pytest tests/test_reconcile.py -k "s18 or replay"`.
- `artifacts/issue10_s18_run1.txt` (fuori da git) è solo la corsa che ha trovato le discrepanze, prima di scrivere `replay.accepted`.

## Conseguenze

- `forex-issue2 reconcile` ha diciannove fasi (S0–S18). S18 non addestra nulla: usa i modelli di S12–S14 conservati per trimestre. La riconciliazione completa dura circa 6 min 13 s (`Measure-Command { uv run forex-issue2 reconcile }`: 372,98 s e, dopo il commit della fase S18, 373,69 s; `artifacts/issue10_timing.txt`). `--explain S18` esegue tutte le fasi e dura altrettanto: 382,06 s al commit `736a4c6`, con S0–S18 OK e codice di uscita 0 (`artifacts/issue10_s18_final.txt`). Con S0–S17 la riconciliazione durava 6 min 9 s (ADR 0009, Conseguenze); la durata della sola S18 non è misurata a parte.
- I test `archive` della riproduzione chiedono i walk-forward e `trend_choice` della `Pipeline` di sessione: la suite completa `uv run pytest` passa da circa 2 a circa 8 minuti (713 test passati in 472,70 s, 7 min 52 s; `artifacts/issue10_pytest_final.txt`). `test_reconcile_writes_predictions` e `test_reconcile_from_another_folder_gives_the_same_result` sostituiscono S18 con una fase finta, perché usano run finte dei modelli; S18 reale la provano i test della decisione 10.
- La catena di posizioni e saldi sui dati reali resta all'issue #11 (decisione 4; eseguita: ADR 0015, decisioni 1 e 2): la riproduzione confronta ancora solo a posizione libera con 1.000 €.
- **Per i periodi di test** (issue #12 e #13): la riproduzione al segnale si ripete sui loro dati, e si riportano a parte i segnali esclusi da `bars_ending_in_gap` che lo storico al segnale avrebbe ammesso, come il 4 giugno 2025 nella validazione. Un caso nuovo lì non si aggiunge all'elenco senza una decisione registrata. Per i periodi di test la riproduzione è rinviata all'issue #44 (ADR 0019, Conseguenze; eseguita: ADR 0021).
- I valori di `replay` non sono della specifica: se cambiano per un cambio di dati o di libreria, si ricontrollano con S12–S17 e si ricalibrano nel file dei valori attesi con una decisione registrata.
- **Chiamanti di `build_candidates`.** La riproduzione la riusa invece di riscriverla; chi la cambia deve tenere d'occhio tutti i chiamanti. `grep -rn "build_candidates(" src tests` dà:

  ```
  src/forex_prediction/candidates.py:181:def build_candidates(
  src/forex_prediction/reconcile/pipeline.py:155:        return build_candidates(
  src/forex_prediction/replay.py:157:    cands = build_candidates(
  tests/conftest.py:139:    return build_candidates(
  tests/test_candidates.py:165:    default = build_candidates(*args)
  tests/test_candidates.py:166:    given = build_candidates(*args, d1=d1)
  ```

  Cioè la definizione, l'esecuzione completa (`Pipeline`), la riproduzione (`decide_at`), la fixture dei test e il test del parametro `d1`.
