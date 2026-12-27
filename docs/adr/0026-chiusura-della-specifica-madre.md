# ADR 0026 — Chiusura della specifica madre

Stato: accettata il 2026-12-13 (issue #1). Le decisioni 1–6 sono D1–D6 del piano (`docs/superpowers/plans/2026-12-13-issue-1-chiusura-specifica-madre.md`, piano di lavoro non incluso in questa copia, commit `7855663`), confermate dall'utente il 2026-12-13 prima di scrivere il codice. Durante l'esecuzione chi coordinava il piano ha preso cinque precisazioni, e la revisione finale del branch altre tre (commit `fdfb179`); stanno tutte dentro le decisioni:
- decisione 3: le estrazioni si provano leggendo il diff e non con `scripts/same_code.py` (commit `bd704e9` e `8290c9d`);
- decisione 4: anche l'esecuzione completa alle 03:45 deve avere `TREND_H4`, e un istante fuori griglia non conta (codice nel commit `aa4f2e3`, test dei rami delle 03:45 nel commit `84d4b21`);
- decisione 5: i salti del conto per rischio e per margine si contano su tutte le decisioni del conto con quel motivo, non sui soli segnali in cui è entrato anche il lotto fisso (D5 del piano non lo fissava; commit `02c553e`);
- decisione 5: il controllo indipendente degli ingressi eseguiti sostituisce la forma del piano «ingressi uguali a conosciuti più sconosciuti», che era una tautologia (commit `572340c`);
- decisione 6: le letture «confronto incompleto» e «dipende dalla durata dei blocchi» danno inconcludente come quelle già elencate dal piano (commit `f559392`);
- revisione finale, decisione 2: S29 calcola i totali dai dati invece di sommare i valori per trimestre di `tests/expected_issue2.json`, che li avrebbe confrontati con sé stessi;
- revisione finale, decisione 4: S30 controlla la scadenza sull'esito del segnale delle 04:00 nei dati, non come `signal_ms + 4 h` confrontato con un valore atteso dello stesso json;
- revisione finale, decisione 5: S31 non conta più i salti con il lotto fisso entrato, che erano la somma degli stessi motivi del confronto già controllati da S13 e S24 e quindi passavano per costruzione.

Il resto delle decisioni, compresa la scelta asimmetrica sui criteri economici misti della decisione 6, è nel piano.

## Contesto

Il ticket #1 è la specifica madre del primo esperimento: i sotto-ticket #2–#13 e #44 sono chiusi e le fasi S0–S28 di `uv run forex-issue2 reconcile` ne riconciliano i valori. La sezione «Testing Decisions» del ticket (`gh issue view 1 --json body --jq .body`) chiede che la verifica passi da «**un unico punto osservabile, dall'archivio al resoconto dell'esperimento**» e fissa tre criteri, citati qui dal corpo del ticket:

1. «**Riproduzione del campione e del riferimento.** […] Verificare per ogni esempio di addestramento che il suo esito sia osservabile strettamente prima del confine. […] Dei 20.348 candidati della griglia ordinaria, riconciliare 176 esclusioni per calendario, 1.324 per trend H4 e 4 per prezzi M15. Tutti i 18.844 segnali ammessi hanno esito osservabile.»
2. «**Riproduzione delle decisioni all'emissione.** […] Verificare i confini M15 e H4, i cambi d'ora, la riapertura settimanale e le lacune documentate. Per esempio, il 5 agosto 2024 alle 03:45 UTC il trend H4 manca. Alle 04:00 diventa +20,10 pip e la scadenza è alle 08:00.»
3. «**Riconciliazione predittiva ed economica.** […] Verificare il caso di primo tocco sulla prima quotazione, il conto che salta un ingresso per rischio o margine e il trade eseguito con risultato sconosciuto. Ogni segnale saltato comporta zero nuove operazioni e zero nuove commissioni. Un'operazione eseguita resta conteggiata anche se il suo risultato è sconosciuto.»

e chiude con «Classifica, vantaggio predittivo e rendimento economico sono risultati da misurare, con esito favorevole, sfavorevole o inconcludente.» (criterio 4 del piano).

La specifica (`docs/primo-esperimento.md`) non contiene i criteri, ma i numeri che li sostengono:

- riga 408: «Validazione per emissione UTC | Griglia ordinaria | Esclusi per calendario | Esclusi per trend H4» (la tabella della griglia, i cui totali sono quelli del criterio 1);
- riga 416: «Dei 1.324 istanti esclusi per il trend H4, 1.280 precedono la seconda chiusura H4 dopo un fine settimana» e, nella stessa riga, «I quattro casi M15 cadono il 4 giugno 2025 UTC»;
- riga 418: «Il segnale delle 04:00 usa questa informazione e ha scadenza alle 08:00»;
- riga 475: «il codice verifica per ogni esempio incluso che l’istante UTC in cui l’esito è diventato osservabile sia strettamente precedente all’inizio del trimestre».

Quasi tutto era già coperto. Restavano scoperti i totali della tabella del ticket, il confine stretto controllato esempio per esempio, l'esempio del 5 agosto rifatto dallo storico al segnale, i salti senza operazioni né commissioni come invariante e un resoconto con un esito.

| Criterio | Già coperto da | Lacuna chiusa da |
| --- | --- | --- |
| 1 | S4, S6–S9 (`grid`, `reconciliation`, `outcomes`, `training`, `brier`) | S29 (decisioni 2 e 3) |
| 2 | S18 (ADR 0012), S27–S28 (ADR 0021); S10 per il 5 agosto, solo sull'esecuzione completa | S30 (decisione 4) |
| 3 | S12–S14, S19–S26; test sintetici di `test_account.py`, `test_outcomes.py`, `test_drawdown.py` | S31 (decisione 5) |
| 4 | `artifacts/issue2_report.md`, letture di S22 e S26 | S32 (decisione 6), questo ADR e il glossario |

Il codice è in `src/forex_prediction/reconcile/experiment.py`, con due estrazioni senza cambio di logica in `brier.py` (`training_rows`) e `candidates.py` (`primary_reason_masks`) e `walkforward.training_mask` che chiama `training_rows` (decisione 3).

## Decisioni

1. **Fasi S29–S32.** Le fasi della specifica madre stanno nel modulo nuovo `reconcile/experiment.py`, aggiunto in coda a `default_stages`, e i loro valori attesi sotto la chiave `experiment` di `tests/expected_issue2.json`.
   - Le fasi non addestrano: leggono le `cached_property` della `Pipeline` già calcolate da S0–S28.
   - `ISSUES` diventa `(1, 2, 3, …, 13, 44)`, quindi il titolo del rapporto comincia con «Riconciliazione issue #1, #2» (ADR 0017, decisione 3).
   - Test: `test_experiment_stages_end_with_s32`, `test_report_title_starts_with_issue_1` (`tests/test_reconcile_experiment.py`).
2. **Totali e ripartizioni del criterio 1.** S29 calcola dai dati i totali della finestra di validazione, li confronta con i totali del ticket e ripartisce gli istanti esclusi per il trend H4 fra le due fasce festive e gli altri casi.
   - I totali sono 20.348 candidati della griglia, 176 esclusi per calendario, 1.324 per trend H4, 4 per prezzi M15, 18.844 ammessi, esiti 5.015 superiori, 4.906 inferiori e 8.923 a scadenza (chiave `experiment.totals`). `validation_totals` li conta sui candidati di validazione per causa principale (`primary_reason_masks`) e sugli esiti dei segnali ammessi di validazione. I valori per trimestre li confrontano con i dati S4, S6 e S7; un test veloce controlla che le loro somme in `tests/expected_issue2.json` siano i totali del ticket.
   - La ripartizione è calcolata sui dati (`h4_split`), sui candidati di validazione la cui causa principale è il trend H4 (`primary_reason_masks`). Le due fasce festive vanno da `D 22:30` a `D+1 03:45` UTC, estremi inclusi, per D = 2024-12-25 e 2025-01-01 (riga 416: «fino alle 03:45 UTC del giorno seguente»); gli istanti fuori dalle fasce contano come «dopo il fine settimana» e devono cadere tutti di domenica o di lunedì UTC.
   - I giorni dei candidati di validazione esclusi per prezzi M15 devono essere il solo 2025-06-04 UTC.
   - Test: `test_ticket_totals_are_the_sums_of_the_values_by_quarter`, `test_h4_split_counts_holiday_edges_inclusive`, `test_h4_split_counts_sunday_and_monday_outside_the_holidays` (`tests/test_experiment.py`); `test_s29_fails_when_a_total_differs`, `test_s29_compares_the_totals_of_the_data_not_the_sums_of_the_expected_values`, `test_s29_fails_when_the_split_differs`.
3. **Confine stretto per esempio.** Per ogni trimestre di validazione e per ogni insieme di addestramento usato, ogni riga deve avere esito non indeterminato, noto strettamente prima del confine, entro quattro ore dal segnale, e per la scadenza noto esattamente quattro ore dopo.
   - Gli insiemi sono, ai quattro confini di validazione, il riferimento storico (`brier.training_rows`), la versione base e la versione con trend (`walkforward.training_mask`). Le quattro condizioni sono: esito diverso da indeterminato; `known_ms < confine`; `signal_ms < known_ms <= signal_ms + 4 h`; per l'esito a scadenza `known_ms == signal_ms + 4 h` (riga 475: «strettamente precedente all’inizio del trimestre»).
   - `strict_boundary_problems` riceve le righe e non le ricalcola, così un test sintetico gli passa righe sbagliate; il dettaglio elenca per ogni riga tutte le condizioni violate.
   - Le righe del riferimento vengono da `brier.training_rows`, estratta da `training_set` (commit `bd704e9`); `walkforward.training_mask` la chiama al posto della propria espressione (commit `8290c9d`). Nello stesso commit `bd704e9` `candidates.primary_reason_masks` è estratta da `primary_reason_counts`, che la chiama. Il piano chiedeva di provare le estrazioni con `scripts/same_code.py` (ADR 0011, decisione 4), ma lo script confronta per nome i corpi interi delle funzioni di primo livello e non può provare un'estrazione di funzione: il corpo della funzione di partenza cambia per costruzione. Le tre estrazioni sono state verificate leggendo il diff: l'espressione tolta è uguale al corpo della funzione nuova (Prove).
   - Test: `test_strict_boundary_flags_an_example_known_at_the_boundary`, `test_strict_boundary_accepts_rows_known_before_the_boundary`, `test_strict_boundary_flags_each_condition_alone`, `test_strict_boundary_lists_every_violated_condition_of_a_row`, `test_training_rows_is_the_mask_of_training_set`; `test_s29_fails_on_an_expiry_known_before_four_hours`.
4. **Esempio del 5 agosto dallo storico al segnale.** S30 rifà i due istanti dell'esempio con `replay_signal` e li confronta con `full_replay` tramite `replay_differences`, che non deve trovare differenze.
   - Alle 03:45 UTC il trend H4 manca nella riproduzione e nell'esecuzione completa: `reasons` è positivo e contiene `TREND_H4`, e la colonna `h4_trend` è `nan`. Un istante fuori griglia (`reasons` −1) non conta come `TREND_H4`: S30 lo segnala.
   - Alle 04:00 il segnale è ammesso (`reasons == 0`) e `h4_trend` vale 20,10 pip con tolleranza `1e-9`. La scadenza si controlla sull'esito del segnale nei dati (`expiry_problems`): l'esito c'è, è noto alle 08:00 o prima, ed esattamente alle 08:00 se è a scadenza (riga 418: «Il segnale delle 04:00 usa questa informazione e ha scadenza alle 08:00»). I valori attesi sono quelli di `examples.aug5`.
   - Il confronto con l'esecuzione completa vale per tutti e due gli istanti, anche alle 03:45.
   - La decisione operativa a posizione occupata resta quella di ADR 0012, decisione 4, e di ADR 0021, decisione 4: S30 la confronta a posizione libera e non la riesamina.
   - Test: `test_aug5_ok`, `test_aug5_accepts_a_barrier_touched_before_0800` e i tredici `test_aug5_flags_*` (fra cui `test_aug5_flags_an_off_grid_instant_at_0345`, `test_aug5_flags_a_difference_from_the_full_run_at_0345`, `test_aug5_flags_an_expiry_known_before_0800`, `test_aug5_flags_an_outcome_known_after_0800` e `test_aug5_flags_a_signal_without_outcome`), `test_s30_ok_on_synthetic_replays`, `test_s30_fails_and_describes_a_difference_from_the_full_run`, `test_s30_fails_on_an_expiry_of_the_data_known_before_0800`.
5. **Invarianti delle simulazioni.** S31 controlla le dodici serie delle simulazioni di validazione e del test economico: i lotti non entrati non hanno costi né uscita, e gli ingressi del conto sono quelli eseguiti.
   - *Lotto fisso:* ogni `TradeLife` non eseguita ha `commission_pips` e `gross_pips` a 0,0 ed `exit_ms` e `busy_until_ms` a −1 (`nan` è un problema).
   - *Conto:* il numero dei trade è uguale a quello delle decisioni `ENTERED`, e ogni trade ha l'ingresso eseguito.
   - *Operazione eseguita conteggiata* («Un'operazione eseguita resta conteggiata anche se il suo risultato è sconosciuto»): per trimestre e nel totale, gli ingressi di `simulation_counts` devono essere uguali alle vite eseguite del lotto fisso, con pip netti `nan` compresi, e alle decisioni `ENTERED` del conto, contate da `skip_problems` in modo indipendente. La prima forma del piano, ingressi uguali a conosciuti più sconosciuti, era una tautologia di `simulation_counts` ed è stata sostituita (commit `572340c`).
   - *Casi del criterio 3* (`case_counts`, chiave `experiment.cases`): primi tocchi sulla prima quotazione dei test predittivo ed economico; salti del conto per `RISK` e `MARGIN_INSUFFICIENT`, cioè tutte le decisioni del conto con quel motivo sulle dodici serie; i risultati sconosciuti, contati per simulazione, lotto fisso e conto separati (un ingresso sconosciuto in tutte e due conta due volte). I salti in cui il lotto fisso è entrato sono il confronto per segnale fra lotto fisso e conto, già controllato da S13 e S24 (motivi del confronto in `simulations.*` ed `economic_simulations.*`): S31 non lo ripete.
   - Se un caso vale zero sui dati, il dettaglio di S31 nomina i test sintetici che ne provano il ramo: per il primo tocco sulla prima quotazione `tests/test_outcomes.py::test_first_quote_touch_is_counted` e `tests/test_account.py::test_expired_entry_is_a_skip_without_trade_and_commission`; per il risultato sconosciuto `tests/test_account.py::test_entered_trades_count_even_with_unknown_result` e `::test_unknown_exit_is_an_executed_trade_with_unknown_net`. Che questi test esistano lo controlla `test_zero_case_tests_name_existing_tests`.
   - Il drawdown resta quello del test economico (S25, ADR 0019, decisione 7).
   - Test: i `test_skip_problems_*` e `test_skip_simulation_matches_the_one_lot_decisions` (`tests/test_experiment.py`); `test_case_counts_on_synthetic_simulations`, `test_s31_ok_on_synthetic_simulations`, `test_s31_names_the_synthetic_tests_of_the_zero_counts`, `test_s31_names_the_unknown_tests_without_unknown_results`, `test_zero_case_tests_name_existing_tests`, `test_s31_fails_when_a_case_count_differs`, `test_s31_fails_on_a_skipped_entry_with_a_commission`.
6. **Resoconto dell'esperimento.** S32 scrive in coda al rapporto la sezione «Resoconto del primo esperimento», con la classifica e gli esiti del primo classificato.
   - *Classifica:* i posti di `predictive_ranking.ranking` (S22), senza un esito: è un ordinamento, non un vantaggio.
   - *Vantaggio predittivo:* le letture del vantaggio di ogni primo classificato, una per durata dei blocchi. **Favorevole** se sono tutte «vantaggio supportato», **sfavorevole** se sono tutte «favorisce il riferimento». È **inconcludente** in ogni altro caso: una lettura «inconcludente» o «dipende dalla durata», letture diverse fra le durate dei blocchi, primi a pari merito che non concordano, nessuna lettura (riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano»).
   - *Rendimento economico:* i due criteri economici (limite inferiore, totale senza il 5% dei trade migliori) di ogni primo classificato, da S26 (`first_ranked_criteria`). **Inconcludente** se un criterio è «evidenza insufficiente», «non può sostenere un vantaggio», «confronto incompleto» o «dipende dalla durata dei blocchi», o se non ci sono primi classificati; **favorevole** se tutti i criteri sono «soddisfatto»; **sfavorevole** altrimenti.
   - *Scelta: il lato economico è asimmetrico.* È la regola «sfavorevole altrimenti» di D6 del piano, approvata dall'utente prima di scrivere il codice. Criteri misti, uno «soddisfatto» e uno «non soddisfatto», danno sfavorevole e non inconcludente. La specifica non dice che cosa danno criteri misti; li applica insieme al confronto principale (riga 226: «Applichiamo i seguenti criteri al confronto principale»). La scelta li legge come due condizioni che devono valere tutte e due perché ci sia un vantaggio economico: un criterio «non soddisfatto» è una lettura conclusiva che lo esclude, e l'inconcludente resta per le letture che non concludono.
   - Le letture e i criteri sono quelli già calcolati da S22 e S26: S32 non ricalcola nulla. La sezione del rapporto riporta accanto a ogni esito le letture su cui poggia.
   - Test: `test_predictive_verdict`, `test_economic_verdict` (parametrizzati su tutti i rami, `tests/test_experiment.py`); `test_experiment_summary_*`, `test_s32_ok_and_writes_the_report_section`, `test_s32_fails_when_a_verdict_differs`, `test_s32_fails_when_the_ranking_differs`, `test_s32_fails_without_the_expected_summary_but_shows_the_report`, `test_s32_fails_on_a_first_ranked_without_a_candidate`.

## Risultati

I valori osservati vengono dalla corsa di `uv run forex-issue2 reconcile` sul commit `fdfb179`, con la cache degli addestramenti accesa (ADR 0014): tutte le fasi S0–S32 coincidono con i valori attesi («Tutte le fasi coincidono con i valori attesi.»). L'uscita è in `artifacts/final-fix-reconcile.txt` e il rapporto in `artifacts/issue2_report.md`, fuori da git. Una corsa precedente sul commit `f559392`, con S29 che sommava i valori attesi e S31 con i salti a lotto fisso entrato, è in `artifacts/task5-reconcile.txt`.

- **S29.** Totali calcolati dai dati: 20.348 candidati, 176 esclusi per calendario, 1.324 per trend H4, 4 per prezzi M15, 18.844 ammessi; esiti 5.015, 4.906 e 8.923. Ripartizione del trend H4: 1.280 dopo il fine settimana e 44 nelle fasce festive; 0 istanti fuori dalle fasce che non cadono di domenica o di lunedì. Giorni M15: il solo 2025-06-04. Righe che violano il confine stretto: 0, sui quattro confini e sui tre insiemi.
- **S30.** 0 punti che non tornano: alle 03:45 manca il trend H4 nella riproduzione e nell'esecuzione completa; alle 04:00 il segnale è ammesso con trend 20,10 pip e il suo esito è noto entro la scadenza 2024-08-05 08:00; nessuna differenza dall'esecuzione completa nei due istanti.
- **S31.** Primi tocchi sulla prima quotazione: 0 sul test predittivo e 0 sul test economico. Salti del conto: 1.669 per rischio e 1.435 per margine sulle dodici serie. Risultati sconosciuti: 0. Punti che non tornano: 0.
- **S32.** Classifica: 1. mlp; 2. boosting; 3. logistic. Vantaggio predittivo: **favorevole** (mlp: «vantaggio supportato»). Rendimento economico: **sfavorevole** (mlp: «non soddisfatto», «non soddisfatto»).

Sui dati reali tre rami non si prendono: primo tocco sulla prima quotazione, risultato sconosciuto e confine stretto violato. Li provano i test sintetici delle decisioni 3 e 5. Gli esiti inconcludenti e il vantaggio sfavorevole li provano i test sintetici della decisione 6.

## Prove

- **Misure:** `uv run forex-issue2 reconcile` sul commit `fdfb179` (sezione Risultati). Gli stessi valori li controllano `test_s29_on_the_archive`, `test_s30_on_the_archive`, `test_s31_on_the_archive` e `test_s32_on_the_archive` (`tests/test_reconcile_experiment.py`, marcati `archive` e `slow`): `uv run pytest tests/test_reconcile_experiment.py -m slow`, girato con la cache accesa sul codice del commit `fdfb179`, con esito «4 passed». Non c'è uno script di misura: i valori attesi sono stati registrati in `tests/expected_issue2.json` dalle corse delle fasi.
- **Estrazioni senza cambio di logica (decisione 3):** verificate leggendo il diff, non con `scripts/same_code.py`, che non prova un'estrazione di funzione. In `git show bd704e9 -- src/forex_prediction/brier.py src/forex_prediction/candidates.py` l'espressione tolta da `training_set` è il corpo di `training_rows`, e il dizionario tolto da `primary_reason_counts` è il valore restituito da `primary_reason_masks`; in `git show 8290c9d -- src/forex_prediction/walkforward.py` l'espressione tolta da `training_mask` è uguale al corpo di `training_rows`. I conteggi di S6 e S8, che usano le funzioni di partenza, restano uguali ai valori attesi nella corsa della sezione Risultati.
- **Commit:**
  - `bd704e9`: decisioni 1, 2 e 3 (S29, estrazioni di `training_rows` e `primary_reason_masks`);
  - `3776e7c`: bozza di questo ADR, per i rimandi del codice;
  - `8290c9d`: decisione 3 (`training_mask` chiama `training_rows`);
  - `aa4f2e3` e `84d4b21`: decisione 4;
  - `02c553e` e `572340c`: decisione 5;
  - `1d9c22c` e `f559392`: decisione 6;
  - `fdfb179`: revisione finale (decisioni 2, 4 e 5; ordine degli argomenti di `aug5_problems`, dettaglio di S32).

  Piano: `7855663`.
- **Test:** `uv run pytest -m "not slow"` per i test sintetici delle decisioni sopra; `uv run pytest tests/test_reconcile_experiment.py -m slow` per quelli sui dati reali; `uv run pytest tests/test_spec_citations.py tests/test_glossary_references.py tests/test_glossary_quantities.py` per le citazioni, i rimandi e le voci del glossario. La chiusura del ticket esegue la verifica di chiusura (`scripts/verifica_chiusura.ps1`, `CLAUDE.md`).

## Conseguenze

- **Fasi.** `forex-issue2 reconcile` ha trentatré fasi (S0–S32). S29–S32 non addestrano nulla.
- **Dimensioni.** `reconcile/experiment.py` ha 470 righe (`wc -l`), sotto il limite di circa 500 per `reconcile/` (ADR 0010, decisione 5).
- **Confine stretto.** Le prime due condizioni della decisione 3 coincidono con la definizione di `training_rows`, quindi sui suoi insiemi valgono per costruzione: il controllo le tiene contro un cambio futuro di quella funzione. Le altre due (finestra di quattro ore, scadenza esatta) sono controlli nuovi sui dati.
- **Resoconto.** Il resoconto del primo esperimento è l'ultima sezione di `artifacts/issue2_report.md`. Gli esiti sono valori attesi misurati, non della specifica: se cambiano per un cambio di dati o di libreria, si ricontrollano con S22 e S26 e si aggiorna `experiment.summary` con una decisione registrata.
- **Glossario.** Entrano le voci Segnale in attesa al confine, Primo tocco, Decisione operativa, Cambio d'ora, Riapertura settimanale e Resoconto dell'esperimento; la voce Riconciliazione rimanda a questo ADR.
