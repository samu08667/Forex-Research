# ADR 0021 — Riproduzione al segnale sui periodi di test (issue #44)

Stato: accettata il 2026-12-11 (issue #44). Le decisioni 1–9 sono D1–D9 del piano (`docs/superpowers/plans/2026-12-11-issue-44-riproduzione-periodi-di-test.md`, commit `c173cce`), confermate dall'utente il 2026-12-11 prima di scrivere il codice, con le alternative indicate scartate. Le regole sono state fissate prima della prima esecuzione sui dati.

## Contesto

L'ADR 0012 ha eseguito la riproduzione al segnale sul campione di validazione (fase S18). La specifica (`docs/primo-esperimento.md`) la chiede prima del test finale: riga 532: «Se troviamo una differenza, ne verifichiamo la causa prima del test finale.». L'ADR 0012, Conseguenze (`docs/adr/0012-riproduzione-al-segnale.md:110`), chiede di ripeterla sui periodi di test e di riportare a parte i segnali esclusi da `bars_ending_in_gap` che lo storico al segnale avrebbe ammesso, come il 4 giugno 2025 nella validazione. L'ADR 0019, Conseguenze, l'ha rinviata all'issue #44 e ha dichiarato il resoconto economico di S23–S26 definitivo solo dopo la sua chiusura.

Il ticket #44 chiede:

1. sul test predittivo (riga 298: «Su EUR/USD il test predittivo va dal 1° agosto 2025 al 31 gennaio 2026 inclusi») un campione di segnali ricalcolato con il solo storico fino all'emissione, partendo dai modelli del #12, con il confronto di soglie, probabilità dei tre esiti e decisione operativa con la simulazione completa, come in validazione;
2. lo stesso confronto sul test economico, con i modelli riaddestrati al 1° febbraio 2026 del #13 (riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia»);
3. per ciascun periodo, l'elenco dei segnali esclusi da `bars_ending_in_gap` che lo storico al segnale avrebbe ammesso; un caso nuovo non entra nell'elenco senza una decisione registrata in un ADR;
4. la causa verificata e documentata di ogni differenza;
5. i conteggi in `tests/expected_issue2.json`, controllati da una fase propria di `uv run forex-issue2 reconcile`.

La specifica non dice quanti né quali segnali riprodurre sui periodi di test e non dà conteggi contro cui provare varianti. Le decisioni sotto sono quindi scelte motivate, come quelle dell'ADR 0012, e le provano i test.

Il codice è in `src/forex_prediction/reconcile/period_replay.py` (riferimento completo del periodo, sorgenti della riproduzione comuni a S18 e ai periodi (`pipeline_sources`), ricerca delle esclusioni per lacuna, fasi S27 e S28), con modifiche a `predictive_test.py` e `candidate_models.py` (previsore dei modelli), `replay.py` (fine della tabella delle finestre), `candidates.py` (`closing_candle_index`), `reconcile/replay.py` (nucleo comune e confronto pubblico) e `reconcile/pipeline.py` (`predictive_expiry_means`, `predictive_replay`, `economic_replay`, `expiry_means_at`, `period_expiry_means`).

## Decisioni

1. **Modelli.** «Partendo dai modelli del #12» e «riaddestrati al 1° febbraio 2026 del #13» indicano gli oggetti addestrati da `fit_predictive_model`, cioè quelli di `Pipeline.predictive_test.fits` (S22) e di `Pipeline.economic_fits` (S23). Non c'è un nuovo addestramento e non si passa dalla cache degli addestramenti.
   - `PredictiveFit` riceve il campo `model: QuarterModel`, valido in `[boundaries[0], boundaries[1])`. Il previsore viene da `candidate_models.py`, dove `logistic_predictor`, `boosting_predictor` e `mlp_predictor` diventano pubblici (ADR 0020, decisione 2).
   - Per la MLP il previsore usa `snapshots[epochs]`, come nella validazione (ADR 0012, decisione 1).
   - Test: `test_fit_keeps_a_model_that_reproduces_its_probabilities` e `test_fit_model_covers_only_the_test_period` (`tests/test_predictive_test.py`, per ognuno dei sei modelli); `test_predictive_replay_matches_on_the_first_signal_of_the_period` (lento, `tests/test_period_replay.py`).
2. **Modelli riprodotti.**
   - Test predittivo: i sei modelli di `config/predictive_models.json`, con le chiavi di `ModelSpec.key`, cioè tutti i modelli del test predittivo, compresa `logistic trend`.
   - Test economico: i tre candidati, chiavi `logistic`, `boosting` e `mlp`, gli unici riaddestrati.
   - Un modello con trend non ha voce in un segnale senza trend, come nell'ADR 0012, decisione 2.
   - *Alternativa scartata:* sul test predittivo i cinque modelli della validazione, senza `logistic trend`.
   - Test: `test_period_sources_hold_one_model_per_key_and_the_period_end`, `test_period_full_replay_skips_a_trend_model_without_trend`, `test_economic_replay_reproduces_the_three_candidates` (lento).
3. **Fine della tabella delle finestre.** `ReplaySources` riceve `end_ms`, la fine della `Pipeline` del periodo, e `decide_at` lo passa a `build_window_table` al posto di `DEV_END_MS`.
   - Con `DEV_END_MS`, `grid_windows` non genera finestre dopo lo sviluppo, quindi sui segnali del test `n_expected` risulterebbe troppo basso.
   - La validazione resta con `DEV_END_MS` (la `Pipeline` di sviluppo finisce lì), quindi S18 non cambia.
   - `end_ms` è un confine di periodo fissato, non un dato successivo al segnale.
   - Test: `test_decide_at_builds_windows_up_to_the_end_of_the_sources` (`tests/test_replay.py`), `test_period_sources_hold_one_model_per_key_and_the_period_end`; S18 invariata: `test_s18_passes_with_the_expected_values` (lento, `tests/test_reconcile.py`).
4. **Media a scadenza e decisione operativa.**
   - Sul test economico la media è `Pipeline.economic_expiry_means`, a `TEST_END_MS` (ADR 0019, decisione 4).
   - Il test predittivo (#12) non ha una simulazione. La decisione operativa si calcola con le stesse funzioni di produzione, `signal_choices`, `trade_life` e `account_decision`, a posizione libera con 1.000 € come in S18. La media è quella a `DEV_END_MS` sui dati della `Pipeline` predittiva (`Pipeline.predictive_expiry_means`): un confine per periodo, come nell'ADR 0007, decisione 6.
   - Le due medie le calcola `period_expiry_means(test, boundary_ms)` in `reconcile/pipeline.py`, con la stessa funzione `expiry_means_at(p, boundaries)` delle medie ai quattro confini di validazione (`Pipeline.expiry_means`).
   - *Alternativa scartata:* sul test predittivo confrontare solo soglie, feature e probabilità, senza scelta né ingresso. Il ticket chiede la decisione operativa anche lì.
   - Test: `test_period_expiry_means_train_and_average_at_the_given_boundary`, `test_period_full_replay_uses_the_fit_probabilities_and_the_period_mean`, `test_predictive_replay_uses_the_predictive_fits_means_and_boundaries`, `test_economic_replay_uses_the_economic_fits_means_and_boundaries`.
5. **Riferimento completo del periodo** (`period_full_replay`).
   - Motivi, barriere, soglie e feature vengono dalla `Pipeline` del periodo.
   - Le probabilità sono quelle di `fit.probabilities` al segnale: le stesse del Brier di S22 e della simulazione di S24.
   - La scelta usa `signal_choices` con la media della decisione 4. L'ingresso usa `trade_life`, calcolata per quel segnale sui tick completi, e `account_decision` con 1.000 €.
   - Un segnale ammesso senza previsione in un fit dà `ValueError` con chiave e istante, non un salto silenzioso (ADR 0019, decisione 3). S27 e S28 lo riportano come fase fallita. Sui dati reali gli indeterminati sono 0 in entrambi i periodi.
   - Il calcolo di scelta, ingresso e `SignalDecision` è comune con `full_replay` di S18: `reference_replay` in `reconcile/replay.py`, senza copie (ADR 0018).
   - Test: `test_period_full_replay_uses_the_fit_probabilities_and_the_period_mean`, `test_period_full_replay_rejects_an_admitted_signal_without_prediction`, `test_period_full_replay_gives_the_excluded_forms`, `test_period_stage_turns_errors_into_a_failed_stage`.
6. **Campione e uguaglianza.**
   - Il campione è `replay_sample` con `boundaries = TEST_BOUNDARIES` sul test predittivo ed `ECONOMIC_BOUNDARIES` sul test economico. Ogni periodo è un solo «trimestre», perché ha un solo modello per chiave. Le sei categorie e le scelte dell'ADR 0012, decisione 7, restano come sono.
   - Sul test economico `documented_gap` può essere vuota, perché S23 conta 0 esclusioni per calendario e 0 per prezzi M15.
   - L'uguaglianza segue l'ADR 0012, decisione 6 (`replay_differences`, `PROBABILITY_TOLERANCE = 1e-12`).
   - *Alternativa scartata:* sotto-confini trimestrali solo per il campione, che darebbero più istanti per categoria.
   - Test: `test_predictive_replay_uses_the_predictive_fits_means_and_boundaries`, `test_economic_replay_uses_the_economic_fits_means_and_boundaries`, `test_period_stage_passes_with_an_empty_category` (`tests/test_reconcile_period_replay.py`).
7. **Esclusioni per lacuna** (criterio 3; `gap_scan`).
   - Si esaminano **tutti** i candidati del periodo, non solo quelli del campione, che soddisfano due condizioni: hanno il motivo `PRICES_M15`, e la loro candela M15 che chiude al segnale ha `bars_ending_in_gap` vero sui tick completi.
   - La candela si trova con `closing_candle_index(c15, sig)`, resa pubblica in `candidates.py`. I suoi chiamanti, da `grep -rn "closing_candle_index(" src`, sono `m15_input_loss` (`candidates.py:170`), `build_candidates` (`candidates.py:202`) e `gap_scan` (`reconcile/period_replay.py:134`).
   - Per ciascuno si calcola la decisione al segnale (`history_before`, `decide_at`) e si elencano quelli con motivi 0 nella riproduzione.
   - Un candidato escluso anche per calendario o H4 non compare, perché la riproduzione non lo ammette.
   - L'elenco è chiuso, come `replay.accepted` (ADR 0012, decisione 8): ogni periodo ha `gap_admitted` in `tests/expected_issue2.json`. Un caso osservato e non elencato fa fallire la fase, e così un caso elencato che sparisce. Prima di aggiungere un caso all'elenco ci si ferma e si chiede all'utente, poi lo si registra in questo ADR.
   - Test: `test_gap_scan_lists_a_gap_exclusion_the_history_admits`, `test_gap_scan_ignores_a_candidate_the_history_also_excludes`, `test_gap_scan_ignores_candidates_outside_the_period`, `test_period_stage_fails_on_an_unlisted_gap_case`, `test_period_stage_fails_when_a_listed_gap_case_disappears`, `test_period_stage_fails_on_a_differing_gap_scanned_count`.
8. **Fasi S27 e S28.**
   - Stanno nel modulo nuovo `reconcile/period_replay.py`, con `period_replay_stages(p, expected)` dopo `economic_test_stages` in `default_stages` (ADR 0010, decisione 5). S27 copre il test predittivo, S28 il test economico.
   - Le chiavi attese sono `replay_predictive` e `replay_economic`, entrambe con `accepted`, `gap_admitted` e `counts`. `counts` ha la forma di `replay.counts` (ADR 0012, decisione 10) più `gap_scanned`, il numero di candidati esaminati dalla decisione 7.
   - Una fase è OK solo se le discrepanze osservate coincidono con `accepted`, le esclusioni per lacuna ammesse con `gap_admitted` e i conteggi con `counts`. Il confronto è quello di S18, reso pubblico in `reconcile/replay.py` (`compare_replay`, `ReplayComparison`, `flatten_labels`) e riusato da S27 e S28.
   - I conteggi si registrano dalla prima esecuzione, dopo aver classificato le cause (ADR 0012, decisione 10). `ISSUES` riceve 44 (ADR 0017, decisione 3).
   - Test: `test_period_stage_passes_with_exactly_the_accepted_differences_and_gaps`, `test_period_stage_report_gives_the_scanned_count_and_no_instants_when_none_admitted`, `test_period_stage_fails_on_a_differing_count`, `test_period_stage_without_expected_values_still_shows_the_table`, `test_s28_reads_the_economic_key_and_replay`, `test_default_stages_end_with_s27_and_s28`, `test_report_title_includes_issue_44`; sui dati reali `test_s27_passes_with_the_expected_values`, `test_s28_passes_with_the_expected_values` e `test_s27_detail_names_the_differing_count` (lenti).
9. **Discrepanze.** Le cause e le reazioni sono quelle dell'ADR 0012, decisione 8:
   - un errore della riproduzione: si corregge, con un test;
   - uno scarto entro la tolleranza: non è una discrepanza;
   - una regola dell'esecuzione completa che usa dati successivi al segnale: ci si ferma e la si riporta all'utente, senza cambiare codice di produzione né `config/` prima della sua decisione.

   Ogni causa verificata si documenta in questo ADR (criterio 4). Test: `test_period_stage_fails_on_a_new_difference`, `test_period_stage_fails_when_an_accepted_difference_disappears`.

Fuori da questo ADR restano la catena di posizioni nella riproduzione (sempre posizione libera, ADR 0012, decisione 4) e le nuove eccezioni di calendario (`CLAUDE.md`: ci si ferma e si chiede).

## Risultati

Tutti i numeri di questa sezione vengono da un solo comando, lanciato in un processo da solo sul commit `734fb54`, in cui lo script è stato committato (ADR 0020, decisione 3):

```powershell
$env:FOREX_NO_CACHE = '1'; uv run python docs/superpowers/plans/2026-12-11-issue-44-misure.py
```

L'uscita della corsa è in `artifacts/issue44_misure.txt` (fuori da git). I conteggi sono registrati nelle chiavi `replay_predictive` e `replay_economic` di `tests/expected_issue2.json` (commit `6399abf`), e S27 e S28 li ricontrollano a ogni `uv run forex-issue2 reconcile` (riproduce: `uv run forex-issue2 reconcile --explain S28`).

**Istanti per categoria.**

| Categoria | Predittivo: istanti | Predittivo: ammessi (completa) | Economico: istanti | Economico: ammessi (completa) |
| --- | ---: | ---: | ---: | ---: |
| `quarter_start` | 1 | 1 | 1 | 1 |
| `h4_boundary` | 2 | 2 | 2 | 2 |
| `day_boundary` | 1 | 1 | 1 | 1 |
| `weekly_reopen` | 3 | 1 | 3 | 1 |
| `dst` | 8 | 8 | 8 | 8 |
| `documented_gap` | 8 | 4 | 0 | 0 |

- **Istanti distinti:** 22 sul test predittivo, 13 sul test economico (un istante in più categorie conta una volta). **Ammessi nella riproduzione:** 16 e 11, gli stessi dell'esecuzione completa.
- **Contenuto del campione, test predittivo:** primo segnale e mezzanotte il 1° agosto 2025 alle 00:00; confine H4 alle 04:00 e 04:15 dello stesso giorno; riapertura del 3 agosto 2025 (21:30, poi 03:45 e 04:00 del 4 agosto); otto istanti dei cambi d'ora di ottobre e novembre 2025; lacune documentate del 24, 25, 26 e 31 dicembre 2025 e del 1° e 2 gennaio 2026.
- **Contenuto del campione, test economico:** primo segnale il 2 febbraio 2026 alle 04:00, che è anche confine H4 e primo ammesso della riapertura; confine H4 successivo alle 04:15; mezzanotte il 3 febbraio; riapertura del 1° febbraio (22:30, poi 03:45 e 04:00 del 2 febbraio); otto istanti dei cambi d'ora di marzo e aprile 2026; nessuna lacuna documentata.
- **Scelte e decisioni del conto.** Ogni direzione scelta è entrata (`ENTERED`), il resto è `NO_CHOICE`.

  | Periodo | Modello | Long | Short | Nessuna | `ENTERED` | `NO_CHOICE` |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | predittivo | `logistic` | 0 | 0 | 16 | 0 | 16 |
  | predittivo | `boosting` | 0 | 0 | 16 | 0 | 16 |
  | predittivo | `mlp` | 0 | 0 | 16 | 0 | 16 |
  | predittivo | `logistic trend` | 1 | 0 | 15 | 1 | 15 |
  | predittivo | `boosting trend` | 0 | 2 | 14 | 2 | 14 |
  | predittivo | `mlp trend` | 1 | 0 | 15 | 1 | 15 |
  | economico | `logistic` | 0 | 0 | 11 | 0 | 11 |
  | economico | `boosting` | 3 | 0 | 8 | 3 | 8 |
  | economico | `mlp` | 0 | 1 | 10 | 1 | 10 |

- **Discrepanze:** 0 in entrambi i periodi. `accepted` è vuoto in tutte e due le chiavi.
- **Cause verificate (criterio 4):** l'elenco è vuoto. Senza discrepanze non c'è nessun errore della riproduzione da correggere, nessuna regola dell'esecuzione completa con dati successivi al segnale e nessuna eccezione di calendario nuova.
- **Scarto massimo delle probabilità:** 2,22e-16 in entrambi i periodi, contro la tolleranza 1e-12.
- **Esclusioni per lacuna:** 0 candidati esaminati (`gap_scanned = 0`) e 0 ammessi (`gap_admitted` vuoto) in entrambi i periodi: nessun candidato dei due periodi di test ha la candela M15 del segnale in una lacuna con il motivo `PRICES_M15`. Il motivo è che nessun candidato dei due periodi è escluso per prezzi M15: `predictive_signals.reasons.m15` ed `economic_signals.reasons.m15` valgono 0 in `tests/expected_issue2.json` (fasi S22 e S23). Sui dati reali il criterio 3 è quindi soddisfatto a vuoto, e il codice della scansione lo provano solo i test sintetici della decisione 7.
- **Tempi.**

  | Periodo | Addestramento, medie e dati | Riproduzione |
  | --- | ---: | ---: |
  | predittivo | 403,4 s | 1,6 s |
  | economico | 28,2 s | 1,1 s |

  Il primo tempo del test predittivo comprende la costruzione dei dati e gli addestramenti di sviluppo da cui dipende `predictive_test` (scelta del trend). La riproduzione vera e propria, campione e ricerca delle esclusioni per lacuna, dura pochi secondi.

## Prove

- **Misure:** il comando della sezione Risultati, sul commit `734fb54`.
- **Commit:**
  - `46a634d`: decisione 1;
  - `510815c`: decisione 3;
  - `fd591d8`: decisioni 2, 4, 5 e 6 sul test predittivo;
  - `6021a6c`: decisioni 2, 4 e 6 sul test economico;
  - `812fea5`: decisione 7;
  - `9e860e7`: decisione 8;
  - `734fb54`: script di misura;
  - `6399abf`: valori attesi e test sui dati reali.

  Piano: `c173cce`.
- **Test:** `uv run pytest -m "not slow"` per i test sintetici delle decisioni sopra; `uv run pytest tests/test_period_replay.py tests/test_reconcile_period_replay.py -m slow` per quelli sui dati reali; `uv run pytest tests/test_spec_citations.py tests/test_glossary_references.py` per le citazioni e i rimandi. La chiusura del ticket esegue tutti i test e la riconciliazione con la cache spenta (`scripts/verifica_chiusura.ps1`, `CLAUDE.md`).

## Conseguenze

- **Fasi.** `forex-issue2 reconcile` ha ventinove fasi (S0–S28). S27 e S28 non addestrano nulla: usano i modelli di S22 e di S23.
- **Dimensioni.** `reconcile/period_replay.py` ha 203 righe, sotto il limite di circa 500 per `reconcile/` (ADR 0010, decisione 5).
- **Resoconto economico.** Il resoconto economico di S23–S26 (ADR 0019) diventa definitivo con la chiusura dell'issue #44 (criterio 4), come chiede l'ADR 0019, Conseguenze.
- **Esclusioni per lacuna future.** Con dati nuovi o un'altra estensione dei periodi, un candidato escluso per lacuna che lo storico al segnale ammette fa fallire S27 o S28: ci si ferma, si chiede all'utente e si registra la decisione qui prima di aggiungerlo a `gap_admitted`.
- **Valori attesi.** I valori di `replay_predictive` e `replay_economic` non sono della specifica. Se cambiano per un cambio di dati o di libreria, si ricontrollano con S12–S26 e si ricalibrano nel file dei valori attesi con una decisione registrata.
