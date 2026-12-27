# ADR 0019 — Test economico indipendente (issue #13)

Stato: accettata il 2026-12-10 (issue #13), a valle delle fasi S23–S26 di `forex-issue2 reconcile`. Le decisioni 1–9 sono quelle del piano (`docs/superpowers/plans/2026-12-10-issue-13-test-economico.md`, D1–D9). La decisione 9 contiene una decisione dell'utente del 2026-12-10 sulla durata dei blocchi. Le precisazioni prese durante l'esecuzione stanno dentro le decisioni 7, 8 e 9. La decisione 10 (fasi e formati) è stata presa durante l'esecuzione. Le regole sono state fissate prima di registrare i valori del test economico. I modelli sono quelli del file `config/predictive_models.json` dell'ADR 0016, uniti a `main` prima di aprire questo ticket.

## Contesto

L'issue #13 chiede di riaddestrare i tre candidati una sola volta al 1° febbraio 2026 e di eseguire da zero le sei simulazioni sul test economico. Il test va dal 1° febbraio all'ultimo tick del 28 luglio 2026. Chiede poi di riconciliarne conteggi, costi, perdite oltre 11 €, drawdown tick per tick e tempo di recupero, e di valutare i due criteri economici sul lotto fisso di ogni primo classificato. La specifica (`docs/primo-esperimento.md`) fissa:

- riga 3: «L’ultimo segnale con quattro ore di storico davanti a sé cade alle 16:45 UTC»
- riga 11: «Se più candidati condividono il minimo esatto, restano primi a pari merito e verifichiamo i criteri economici per ciascuno»
- riga 465: «Applichiamo il criterio all’emissione, prima di osservare eventuali tocchi»
- riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia»
- riga 471: «Ogni conto parte con un saldo di 1.000 € e nessuna posizione aperta»
- riga 473: «Ciascuna parte senza posizioni aperte e con zero pip netti cumulati»
- riga 179: «I due massimi possono cadere in momenti diversi»
- riga 183: «Quando la posizione si chiude, la commissione effettiva sostituisce quella stimata»
- riga 185: «Se una lacuna rende incerto il primo recupero, lo segnaliamo»
- riga 201: «Scegliamo separatamente la durata per i pip e quella per il Brier, usando i quattro trimestri di validazione»
- riga 210: «Se manca un intervallo, indichiamo che il confronto è incompleto»
- riga 226: «Se provengono da un unico blocco temporale, riportiamo la media e indichiamo che l’evidenza è insufficiente per sostenere un vantaggio economico»
- riga 228: «Il limite inferiore dell’intervallo di confidenza della media completa è maggiore di zero»
- riga 229: «Arrotondiamo per eccesso il numero da escludere»

La specifica non fissa alcuni punti: dove finisce il periodo in millisecondi, che cosa fare di un segnale senza previsione, come si costruisce un punto della curva, quando un tratto è scoperto, quale durata dei blocchi usare sul test e come si contano i blocchi con più durate. Le scelte si motivano qui e si provano con test sintetici (`tests/test_economic_test.py`, `tests/test_drawdown.py`, `tests/test_reconcile_economic_test.py`). La specifica non dà conteggi del test economico, tranne l'ultimo tick e l'ultimo segnale. I valori di S23–S26 sono prodotti dal codice e registrati alla prima esecuzione, come quelli del test predittivo (ADR 0016, decisione 12).

Il codice è in quattro moduli:

- `src/forex_prediction/economic_test.py`: modelli, ingressi, primi classificati e criteri economici;
- `src/forex_prediction/drawdown.py`: curve, drawdown massimo, recupero e copertura;
- `src/forex_prediction/reconcile/economic_test.py`: fasi S23–S26 (ADR 0010, decisione 5);
- `src/forex_prediction/reconcile/pipeline.py`: `Pipeline.economic`, `economic_fits`, `economic_expiry_means`, `economic_simulations` ed `economic_intervals`.

`ECONOMIC_END_MS` ed `ECONOMIC_BOUNDARIES` stanno in `src/forex_prediction/brier.py`, accanto a `TEST_END_MS`. Gli intervalli usano `pip_intervals`, estratto da `pip_blocks` in `src/forex_prediction/pip_blocks.py` senza cambiare S20.

## Decisioni

1. **Fine e ammissione.** `ECONOMIC_END_MS` è l'ultimo tick più 1 ms, 2026-07-28T20:58:58.887Z, escluso. `ECONOMIC_BOUNDARIES = [TEST_END_MS, ECONOMIC_END_MS]` fa del test un solo periodo. L'ammissione resta quella della griglia (`grid_signals(..., end_ms)`, ADR 0016, decisione 2): l'ultimo inizio ammesso è `end_ms − 1 − 4 h`, quindi la scadenza cade entro l'ultimo tick incluso. La regola si applica all'emissione (riga 465: «Applichiamo il criterio all’emissione, prima di osservare eventuali tocchi»). `Pipeline.economic` è una terza `Pipeline` sullo stesso dataset con `end_ms = ECONOMIC_END_MS`, senza cache. Sui dati reali l'ultimo candidato è alle 16:45, come dice la riga 3. Sui dati reali la sessione chiude alle 20:59 e ferma da sola la griglia alle 16:45, quindi lì il taglio di `end_ms` non si vede. Lo prova un test sintetico con la sessione che chiude alle 23:00. Test: `test_end_ms_admits_expiry_at_the_last_tick_and_cuts_the_next_signal`, `test_economic_end_is_one_ms_after_the_last_tick`, `test_pipeline_economic_shares_the_dataset_without_cache`, `test_economic_signals_on_the_dataset` (lento).
2. **Modelli.** Si addestrano le tre righe con ruolo `candidate` di `config/predictive_models.json`, una per famiglia (`candidate_specs`: `ValueError` se una famiglia ne ha zero o più di una). S22 le ha già controllate contro la validazione (ADR 0016, decisione 3). Ognuna è addestrata con `fit_predictive_model(spec, features, outcomes, ECONOMIC_BOUNDARIES)` sui dati della `Pipeline` economica (`fit_economic_models`, `Pipeline.economic_fits`). Ogni modello si addestra una sola volta, sui soli esempi con `known_ms < TEST_END_MS` (riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia»). I modelli non passano dalla cache (ADR 0014, decisione 8) e non riusano quelli del test predittivo (ADR 0016, Conseguenze). Test: `test_only_the_three_candidates_are_fitted`, `test_example_known_at_the_boundary_is_not_in_training`, `test_a_family_without_exactly_one_candidate_is_an_error`, `test_economic_fits_on_the_dataset` (lento).
3. **Segnali previsti.** `fit_predictive_model` prevede i segnali di `validation_mask`, che esclude gli esiti indeterminati. Questa esclusione dipende dall'esito, mentre l'ammissione si decide all'emissione (riga 465). Sui dati reali gli indeterminati del periodo sono 0 (misurato). Le funzioni di addestramento restano come sono. `economic_fit_problems` dà un messaggio per famiglia se i segnali previsti non sono tutti i segnali ammessi del periodo, e allora S23 fallisce. Un caso futuro richiede una decisione registrata. Test: `test_fit_problems_flag_a_signal_left_out_of_the_predictions`, `test_s23_fails_on_a_predictive_slice_difference_and_a_missing_prediction`.
4. **Media a scadenza.** La media si ricalcola al confine `TEST_END_MS` per la versione di ciascun candidato (`Pipeline.economic_expiry_means`). La formula è `expiry_mean(moves, outcomes, training_mask(features, outcomes, version, TEST_END_MS), TEST_END_MS)` sulla `Pipeline` economica: una media per confine e versione (ADR 0007, decisione 6). `economic_inputs` rifiuta con `ValueError` una media calcolata a un altro confine. Test: `test_economic_inputs_reject_a_mean_at_another_boundary`, `test_economic_simulations_on_the_dataset` (lento).
5. **Partenza da zero.** Ogni simulazione è `simulate_validation(family, ticks, barriers, [inputs], rollovers, specs)` con un solo periodo. La posizione parte libera (`busy_until_ms = -1`), il saldo parte da `INITIAL_BALANCE_EUR` ed è verificato (riga 471: «Ogni conto parte con un saldo di 1.000 € e nessuna posizione aperta»; riga 473: «Ciascuna parte senza posizioni aperte e con zero pip netti cumulati»). Nessuno stato passa dalla validazione (ADR 0015, Conseguenze). `economic_inputs` cerca le righe delle barriere con `barrier_rows`, lo stesso helper di `candidate_inputs`. Rifiuta con `ValueError` un segnale previsto che manca dalle barriere. Test: `test_economic_simulation_starts_flat_with_1000_eur`, `test_economic_inputs_map_the_fit_signals_to_barrier_rows`, `test_economic_inputs_reject_a_signal_missing_from_the_barriers`, `test_economic_counts_reject_more_than_one_period`.
6. **Curve.** Una curva ha un punto per ogni tick con la posizione aperta, dal tick d'ingresso incluso all'ultimo tick prima dell'uscita. Ha poi un punto all'istante d'uscita con il risultato realizzato.
   - Più tick nello stesso millisecondo danno punti distinti. All'istante d'uscita c'è un solo punto, e gli altri tick di quel millisecondo non entrano.
   - Tutti i tick del millisecondo d'ingresso sono punti con la posizione aperta, anche quelli che precedono il tick d'ingresso (`side="left"` in `drawdown._open_ticks`). La scelta è prudente, perché aggiunge punti alla curva e non ne toglie, ed è coerente con la regola dello stesso millisecondo.
   - Fra due posizioni la curva resta costante e non aggiunge punti. Un trade non eseguito non dà punti.
   - Il primo punto è `(TEST_END_MS, 0.0)` per il lotto fisso e `(TEST_END_MS, 1000.0)` per il conto. L'ultimo punto è l'ultimo tick (`ECONOMIC_END_MS − 1`) con il valore finale. Se l'uscita cade sull'ultimo tick, il punto non si ripete.
   - Lotto fisso con la posizione aperta: pip cumulati chiusi, più pip lordi al prezzo di liquidazione (bid per il long, ask per lo short), meno la commissione d'apertura `commission_pips(entry.mid2)`, meno la commissione di chiusura stimata `commission_pips(mid2 del tick)`.
   - Conto con la posizione aperta: saldo noto + `gross_points × volume_c / 100 / (mid2 / MID2_PER_EUR_USD)` al tick − `2 × commission_cents(volume_c) / 100` (ADR 0008, decisione 7).
   - All'uscita il valore è esattamente quello realizzato, `net_pips` o `net_eur` (riga 183: «Quando la posizione si chiude, la commissione effettiva sostituisce quella stimata»).

   Test: `test_one_lot_curve_starts_at_zero_and_ends_at_the_realized_net`, `test_open_long_is_valued_at_bid_minus_both_commissions`, `test_open_short_is_valued_at_ask`, `test_two_ticks_in_the_same_ms_are_two_points_and_the_exit_ms_is_one`, `test_account_curve_converts_at_the_tick_mid_and_ends_at_net_eur`, `test_exit_on_the_last_tick_is_the_last_point`, `test_a_trade_not_entered_adds_no_point`, `test_economic_curves_start_at_the_boundary_and_end_at_the_last_tick`.
7. **Drawdown e recupero.**
   - Il drawdown è il massimo di `picco corrente − valore`. Il picco è il primo punto in cui il massimo corrente prende il suo valore. A parità di profondità vale il primo drawdown nel tempo.
   - In percentuale vale il massimo di `(picco − valore) / picco × 100`, ciascuno con il proprio picco (riga 179: «I due massimi possono cadere in momenti diversi»). La regola presuppone picchi positivi, come quelli del conto; `max_drawdown` non controlla il caso contrario.
   - Il recupero è il primo punto dopo il minimo con valore ≥ picco. Il tempo di recupero è l'istante del recupero meno quello del picco. Senza recupero il drawdown è «ancora aperto» e il tempo corre fino all'ultimo punto.
   - L'uguaglianza col picco è un confronto esatto in virgola mobile (`>=`). Un recupero che manca il picco per un errore di arrotondamento resta quindi «ancora aperto». Il caso è accettato perché i valori sono somme degli stessi addendi.
   - Senza alcun calo, il drawdown è 0 e il recupero «non applicabile».

   Test: `test_max_drawdown_and_recovery_at_equality`, `test_equal_depths_take_the_first_drawdown`, `test_drawdown_still_open_runs_to_the_last_point`, `test_percent_and_euro_maxima_can_differ`, `test_flat_curve_has_no_drawdown`, `test_drawdown_values_of_the_synthetic_trade`, `test_drawdown_values_without_a_drop_and_still_open`.
8. **Copertura incompleta.** Un tratto è scoperto in due casi.
   - La posizione ha un risultato sconosciuto (netto non finito). Il tratto va dall'ingresso a `busy_until_ms`, senza punti. Il valore cumulato non cambia: per il conto il saldo noto resta quello, come in `simulate_account`.
   - Due punti consecutivi della stessa posizione distano più di `M15_MS`, la soglia di `find_unlisted_gaps` e delle lacune degli esiti. Una distanza di esattamente `M15_MS` è coperta.

   Precisazioni prese durante l'esecuzione:
   - Un trade che attraversa un rollover ha il netto sconosciuto (ADR 0007, decisione 4) ed è scoperto per tutta la sua vita, anche se i pip prima dello swap sono noti.
   - Sulle vite di `trade_life` il secondo caso non si presenta: la regola degli esiti rende già indeterminato un esito con una lacuna oltre 15 minuti fra ingresso e uscita. Il ramo è difensivo e il test lo raggiunge con tick diradati. Sui dati reali i tratti scoperti sono 0.
   - Il recupero è incerto se un tratto scoperto comincia prima del recupero e finisce dopo il minimo. Questo copre il recupero sul primo punto dopo un tratto scoperto e il tratto fra il minimo e il recupero (riga 185: «Se una lacuna rende incerto il primo recupero, lo segnaliamo»).
   - La stessa regola vale per un drawdown ancora aperto, con l'ultimo punto al posto del recupero: un tratto scoperto dopo il minimo può nascondere un recupero.

   S25 riporta i tratti scoperti per simulazione (numero e ore). Test: `test_unknown_result_is_an_uncovered_stretch_and_leaves_the_balance`, `test_gap_over_15_minutes_inside_a_position_is_uncovered`, `test_recovery_right_after_an_uncovered_stretch_is_uncertain`, `test_drawdown_values_without_a_drop_and_still_open` (drawdown ancora aperto e incerto), `test_s25_lists_the_uncovered_stretch_of_an_unknown_result`.
9. **Criteri economici.**
   - **Durata dei blocchi** (decisione dell'utente del 2026-12-10). Vale quella fissata in validazione per i pip netti, `p.pip_blocks.duration.durations`, oggi 1 settimana. Sui dati del test non si verifica la dipendenza (riga 201: «Scegliamo separatamente la durata per i pip e quella per il Brier, usando i quattro trimestri di validazione»). È lo stesso criterio del test predittivo (ADR 0016, decisione 8). Questa decisione riesamina l'ADR 0015, Conseguenze, che chiedeva una verifica propria: scegliere la durata sui dati del test vorrebbe dire fissare una parte del metodo dopo averli visti.
   - **Blocchi.** `block_layout(ECONOMIC_BOUNDARIES, weeks)` tratta il test come un solo periodo, con i blocchi parziali agli estremi. `Pipeline.economic_intervals` stima gli intervalli delle sei serie con `pip_intervals`.
   - **Primi classificati.** Sono tutti i candidati con posto 1 in `p.predictive_test.ranking` (riga 11: «Se più candidati condividono il minimo esatto, restano primi a pari merito e verifichiamo i criteri economici per ciascuno»). Ogni primo classificato si valuta sulla serie `"<famiglia> one_lot"`.
   - **Criterio 1, letture.** Le letture si controllano in quest'ordine:
     - «evidenza insufficiente» se i risultati conosciuti cadono in al più un blocco (riga 226: «Se provengono da un unico blocco temporale, riportiamo la media e indichiamo che l’evidenza è insufficiente per sostenere un vantaggio economico»);
     - «confronto incompleto» se manca un intervallo (nessun intervallo, o un limite `nan`; riga 210: «Se manca un intervallo, indichiamo che il confronto è incompleto»);
     - «soddisfatto» se il limite inferiore è > 0 in ogni intervallo in gioco (riga 228: «Il limite inferiore dell’intervallo di confidenza della media completa è maggiore di zero»);
     - «non soddisfatto» se è ≤ 0 in tutti; un limite esattamente 0 non soddisfa;
     - «dipende dalla durata dei blocchi» se gli intervalli discordano.
   - **Criterio 1, blocchi con conosciuti.** `known_blocks` conta i blocchi con almeno un risultato conosciuto alla durata più lunga in gioco, quella con meno blocchi (precisazione dell'esecuzione). Una conclusione chiede tutti gli intervalli, e un solo blocco alla durata più lunga rende degenere il suo. Oggi la durata è una sola e la regola non cambia alcun risultato.
   - **Criterio 2.** Si escludono `ceil(5 % × n)` trade in aritmetica intera, `(5 * n + 99) // 100`. In virgola mobile `math.ceil(0.05 * 60)` dà 4 invece di 3 (riga 229: «Arrotondiamo per eccesso il numero da escludere»). `n` conta i soli risultati conosciuti. Il totale residuo > 0 è «soddisfatto», ≤ 0 «non soddisfatto». Se non resta alcun trade la lettura è «non può sostenere un vantaggio» e il totale residuo vale 0.0, non `nan` (precisazione dell'esecuzione).

   Test: `test_excluded_count_is_rounded_up_in_integers`, `test_trimmed_total_drops_the_best_trades`, `test_trimmed_total_nonpositive_and_empty_readings`, `test_unknown_results_are_not_in_the_trimmed_total`, `test_lower_bound_readings_for_one_duration`, `test_lower_bound_exactly_zero_is_not_satisfied`, `test_lower_bound_readings_for_two_durations_and_missing_interval`, `test_single_block_is_insufficient_evidence`, `test_ties_at_first_place_are_all_evaluated`, `test_known_blocks_count_the_blocks_of_the_longest_duration_in_play`, `test_pip_intervals_use_the_durations_received`, `test_economic_criteria_read_the_one_lot_series_of_each_family`, `test_s26_evaluates_every_family_tied_at_first_place`, `test_s26_fails_on_a_first_ranked_key_without_a_candidate`, `test_economic_intervals_on_the_dataset` (lento).
10. **Fasi S23–S26 e formati** (decisa durante l'esecuzione). Le quattro fasi stanno in `reconcile/economic_test.py` e seguono S22.
    - **S23** (`economic_signals`) riporta:
      - le sezioni di `signal_values(p.economic, ECONOMIC_BOUNDARIES)` con `admitted`, `first_last` e `outcomes`;
      - una sezione `models` in più, non chiesta dal piano, che per famiglia riporta `[chiave, versione, esempi, segnali previsti]` come protezione dalle regressioni dell'addestramento.

      Fallisce su tre casi: una lacuna non elencata con fine dopo `TEST_END_MS`, una differenza fra la `Pipeline` economica ristretta al test predittivo e quella del test predittivo (`dev_slice_problems`), un problema della decisione 3.
    - **S24** (`economic_simulations`) riporta per famiglia:
      - i conteggi del solo totale, perché il periodo è uno (`economic_counts`, `ValueError` con più periodi);
      - saldo, perdite oltre 11 €, ingressi comuni e motivi;
      - le commissioni, in pip a un lotto sulle uscite conosciute e in € nel conto;
      - per simulazione, `[rollover attraversati, trade con swap sconosciuto]`. Il secondo conta i trade che attraversano un rollover con i pip prima dello swap noti; sui dati reali è 0.

      Se un rollover attraversato compare nel test, ci si ferma a chiedere se aprire la ricerca del tasso (ADR 0007, decisione 4).
    - **S25** (`economic_drawdowns`) riporta per ogni curva `[profondità, picco, minimo, recupero, tempo di recupero, incerto]`, in pip per il lotto fisso e in € e % per il conto, e `uncovered: [tratti, ore]`. Fallisce se il valore finale di una curva si scosta oltre 1e-9 dal totale netto conosciuto o dal saldo finale.
    - **S26** (`economic_criteria`) riporta:
      - i primi classificati;
      - gli intervalli `[settimane, media, inferiore, superiore, indefinite]` delle sei serie;
      - `[conosciuti, settimane con risultati]` per serie e le settimane totali;
      - per ogni primo classificato `[lettura del limite inferiore, blocchi con conosciuti, conosciuti, esclusi, totale residuo, lettura del totale]`.

      Il rapporto mette fianco a fianco trade, pip netti medi e drawdown massimo delle sei simulazioni.
    - **Formati.**
      - Pip e percentuali hanno 4 decimali, gli euro 2.
      - I tempi di recupero e le ore scoperte sono in ore a 4 decimali. Un intero in millisecondi potrebbe coincidere con le costanti `H4` o `DAY` di `src` e far scattare `test_no_expected_values_in_src`.
      - Gli istanti di `economic_drawdowns` sono stringhe UTC al secondo (`AAAA-MM-GG hh:mm:ss`). Quelli di `first_last` sono ISO con `+00:00`, come in `predictive_signals`.
      - Il recupero vale «ancora aperto» o «non applicabile» quando non c'è.
      - I confronti si fanno prima dell'arrotondamento.

    Test: `tests/test_reconcile_economic_test.py` (25 test, sintetici), fra cui `test_economic_counts_report_a_crossed_rollover_with_unknown_swap`, `test_s23_fails_on_an_unlisted_gap_after_the_test_end`, `test_s25_fails_when_the_curve_ends_off_the_final_balance`, `test_default_stages_end_with_s23_to_s26`.

## Risultati

Dati del test economico, dal 1° febbraio 2026 all'ultimo tick del 28 luglio 2026. I valori stanno nelle chiavi `economic_signals`, `economic_simulations`, `economic_drawdowns` ed `economic_criteria` di `tests/expected_issue2.json`. Non sono della specifica: sono prodotti dal codice e registrati alla prima esecuzione sul commit `9c8d538`.

- **S23, segnali.**
  - Candidati della griglia per causa principale: griglia 9.906, calendario 0, H4 656, M15 0, soglia 0, ammessi 9.250, dal 2026-02-02 04:00 al 2026-07-28 16:45 UTC.
  - Esiti: 2.123 alla soglia superiore, 2.397 alla soglia inferiore, 4.730 a scadenza, 0 indeterminati.
  - Addestramento al confine: 51.881 esempi (13.332 / 13.588 / 24.961), 0 in attesa.
  - I tre candidati sono tutti nella versione base: logistica `c` 0,1; gradient boosting profondità 2 e 50 iterazioni; MLP 8 neuroni e 25 epoche. Ognuno ha 51.881 esempi e 9.250 segnali previsti.
  - Nessuna lacuna non elencata dopo `TEST_END_MS`.
- **S24, simulazioni** (ingressi / conosciuti / sconosciuti, media dei pip netti):

  | Famiglia | Simulazione | Ingressi | Media | Commissioni | Saldo finale |
  | --- | --- | ---: | ---: | ---: | ---: |
  | logistica | lotto fisso | 6 / 6 / 0 | −7,3694 | 3,6162 pip | |
  | logistica | conto | 5 / 5 / 0 | −3,6513 | 1,28 € | 985,80 € |
  | gradient boosting | lotto fisso | 271 / 271 / 0 | 1,0549 | 164,0157 pip | |
  | gradient boosting | conto | 266 / 266 / 0 | 0,9474 | 76,96 € | 1.113,39 € |
  | MLP | lotto fisso | 212 / 212 / 0 | 0,0420 | 128,0033 pip | |
  | MLP | conto | 206 / 206 / 0 | −0,1770 | 64,54 € | 1.021,11 € |

  - Ogni conto ha 1 perdita oltre 11 € e 0 trade a saldo non verificato. Nessun rollover attraversato, nessun risultato sconosciuto.
  - Ingressi comuni / solo lotto fisso / solo conto: logistica 5 / 1 / 0, gradient boosting 260 / 11 / 6, MLP 204 / 8 / 2.
  - Motivi dei salti nel conto: logistica rischio 1; gradient boosting posizione aperta 5 e rischio 6; MLP rischio 8.
  - Motivi dei salti nel lotto fisso: gradient boosting posizione aperta 6; MLP posizione aperta 2.
- **S25, drawdown** (nessun tratto scoperto, nessun recupero incerto):

  | Serie | Drawdown | Picco → minimo (UTC) | Recupero | Ore |
  | --- | ---: | --- | --- | ---: |
  | logistica, lotto fisso | 74,7030 pip | 03-05 19:55:19 → 03-25 09:48:15 | ancora aperto | 3.481,0608 |
  | logistica, conto | 22,53 € / 2,2364 % | gli stessi istanti | ancora aperto | 3.481,0608 |
  | gradient boosting, lotto fisso | 202,8355 pip | 03-23 11:46:37 → 03-30 15:15:34 | 04-10 09:19:45 | 429,5522 |
  | gradient boosting, conto in € | 76,98 € | 03-23 13:00:25 → 03-30 15:15:34 | 04-10 13:24:21 | 432,3989 |
  | gradient boosting, conto in % | 7,1931 % | 03-03 17:34:29 → 03-10 09:45:46 | 03-13 09:44:42 | 232,1703 |
  | MLP, lotto fisso | 376,9084 pip | 03-02 08:02:15 → 03-30 18:37:04 | ancora aperto | 3.564,9454 |
  | MLP, conto | 180,50 € / 17,6972 % | 03-02 08:02:15 → 04-07 22:32:53 | 06-17 18:00:01 | 2.577,9628 |

  Per il gradient boosting i massimi in € e in % cadono in momenti diversi.
- **S26, criteri economici.**
  - Primo classificato: MLP (ADR 0016, Risultati). Durata dei blocchi: 1 settimana, dalla validazione. Settimane totali: 26. 10.000 estrazioni.
  - Intervalli (inferiore / superiore, estrazioni indefinite):

    | Serie | Media | Inferiore | Superiore | Indefinite | Conosciuti / settimane |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | logistica, lotto fisso | −7,3694 | −18,5087 | 7,6990 | 145 | 6 / 4 |
    | logistica, conto | −3,6513 | −18,5184 | 7,7221 | 145 | 5 / 4 |
    | gradient boosting, lotto fisso | 1,0549 | −1,4238 | 3,2939 | 0 | 271 / 25 |
    | gradient boosting, conto | 0,9474 | −1,4726 | 3,1105 | 0 | 266 / 25 |
    | MLP, lotto fisso | 0,0420 | −2,3693 | 2,4965 | 0 | 212 / 26 |
    | MLP, conto | −0,1770 | −2,7543 | 2,4058 | 0 | 206 / 26 |

  - MLP, lotto fisso, criterio 1: limite inferiore −2,3693 su 26 blocchi con conosciuti, «non soddisfatto».
  - MLP, lotto fisso, criterio 2: 212 conosciuti, 11 esclusi, totale residuo −265,4051 pip, «non soddisfatto».

## Prove

- **Misure prima del piano** (2026-12-10, commit `6811a36`, `uv run python docs/superpowers/plans/2026-12-10-issue-13-misure.py`, circa 20 s):
  - ultimo tick 2026-07-28T20:58:58.886Z;
  - `find_unlisted_gaps` dopo `TEST_END_MS`: nessuna lacuna non elencata;
  - 9.250 segnali ammessi con `signal_ms >= TEST_END_MS`, dal 2026-02-02T04:00Z al 2026-07-28T16:45Z;
  - esiti 2.123 / 2.397 / 4.730, 0 indeterminati, 0 segnali senza trend;
  - 18.500 vite forzate long e short sui 9.250 segnali, nessun rollover attraversato;
  - 13.579.448 tick nel periodo.

  S23 ha ritrovato gli stessi valori.
- **Prima corsa** (`uv run forex-issue2 reconcile --explain S26`, albero di `9c8d538` prima del commit):
  - S0–S22 OK; S23–S26 FAIL per le sole chiavi mancanti, con 0 anomalie in tutte e quattro;
  - codice di uscita 1, 117 s.
- **Registrazione e seconda corsa.** I valori osservati sono stati scritti nelle quattro chiavi. La seconda corsa (`uv run forex-issue2 reconcile`, stesso albero) dà S0–S26 tutte OK, «Tutte le fasi coincidono con i valori attesi.», codice di uscita 0, in circa 156 s. La durata è solo indicativa, perché la corsa girava in parallelo con pytest.
- **Dopo le correzioni della revisione.** Sul commit `f024d43` S0–S26 tutte OK, codice di uscita 0, con i valori attesi invariati, in circa 151 s (durata solo indicativa: la corsa girava in parallelo con pytest). Queste corse non dichiarano la cache spenta. La corsa con `FOREX_NO_CACHE = '1'` è quella della chiusura del ticket (`scripts/verifica_chiusura.ps1`).
- **Tolleranza del valore finale a lotto fisso (scelta).** Il valore finale della curva a lotto fisso è una somma degli stessi pip netti in un altro ordine rispetto al totale netto conosciuto, quindi può differirne per l'arrotondamento in virgola mobile; quello del conto è il saldo stesso. S25 confronta perciò il lotto fisso con la tolleranza 1e-9 (`PIP_TOLERANCE`) e il conto con `BALANCE_TOLERANCE_EUR`, a ogni corsa di `uv run forex-issue2 reconcile`. Le misure di durata e di scarto fatte durante lo sviluppo, con uno script non salvato, non sono riproducibili e qui non contano come prova.
- **Copertura dei rami di `drawdown.py` (scelta).** I test di `tests/test_drawdown.py` sono scritti per distinguere i rami che la decisione 7 fissa: recupero `>=` contro `>`, primo picco `>` contro `>=`, soglia della lacuna, drawdown ancora aperto, esclusione dei trade non eseguiti. Le mutazioni provate a mano durante lo sviluppo non hanno un comando che le ripeta e non contano come prova.
- **S20 invariata dall'estrazione di `pip_intervals`** (commit `9a08851`). `scripts/same_code.py` non si applica, perché il corpo di `pip_blocks` cambia. La prova è `uv run forex-issue2 reconcile --explain S20` sul commit `9054353`: S20 OK contro la chiave `pip_blocks` di `tests/expected_issue2.json`, uguale a quella del commit `020e227`, precedente l'estrazione: il comando stampa S0–S20 tutte OK, codice di uscita 0.
- **Durate dei test lenti** (`uv run pytest tests/test_economic_test.py -m slow` sull'albero del commit `9a08851`, cache degli addestramenti accesa; durate solo indicative): `test_economic_intervals_on_the_dataset` 396 s; segnali 22 s; addestramenti 14 s; simulazioni 1 s.
- **Commit:**
  - `dd20588`: decisione 1;
  - `c0721b0`: decisioni 2 e 3;
  - `29cd094`: decisioni 4 e 5;
  - `020e227`: decisioni 6–8;
  - `9a08851`: decisione 9;
  - `9c8d538`: decisione 10 e valori attesi;
  - `f024d43`: correzioni della revisione di S25–S26;
  - `9054353`: correzioni della revisione finale (helper pubblici, `Outcome`, titolo di S26).

  Piano: `a5f0784`.
- **Test:** `uv run pytest -m "not slow"` per i test delle decisioni sopra; `uv run pytest tests/test_spec_citations.py tests/test_glossary_references.py` per le citazioni e i rimandi. La chiusura del ticket esegue tutti i test con la cache spenta (`scripts/verifica_chiusura.ps1`, `CLAUDE.md`).

## Conseguenze

- **Esito della verifica economica principale.** Il primo classificato, la MLP, non soddisfa nessuno dei due criteri sul lotto fisso.
  - Criterio 1, «non soddisfatto»: il limite inferiore al 95% della media è −2,3693 pip, con media 0,0420 e limite superiore 2,4965, su 212 trade conosciuti in 26 settimane.
  - Criterio 2, «non soddisfatto»: dopo aver escluso gli 11 trade migliori il totale residuo è −265,4051 pip.

  L'esito si riporta così com'è. Le altre simulazioni servono al confronto. Una scelta di un altro modello in base a questi risultati richiederebbe dati successivi al 28 luglio 2026.
- **Riproduzione al segnale sui periodi di test.** L'ADR 0012, Conseguenze, chiede di ripetere la riproduzione al segnale sui periodi di test. Non è un criterio dell'issue #12 né dell'issue #13: per decisione dell'utente del 2026-12-10 va nell'issue #44, bloccata da questa. Il resoconto economico di S23–S26 è definitivo solo dopo la chiusura dell'issue #44. La riproduzione sui periodi di test è nell'ADR 0021 (fasi S27 e S28): 0 discrepanze e 0 esclusioni per lacuna ammesse in entrambi i periodi.
- **Durata dei blocchi sul test.** L'ADR 0015, Conseguenze, chiedeva una verifica propria della durata sui dati del test. La decisione 9 la riesamina: la durata dei pip resta quella della validazione.
- **Fasi.** `forex-issue2 reconcile` ha ventisette fasi (S0–S26). S23–S26 ricostruiscono dai tick la `Pipeline` economica e addestrano i tre modelli senza cache (ADR 0014, decisione 8), anche con la cache accesa.
- **Dimensioni.** I moduli nuovi stanno nei limiti: `economic_test.py` 192 righe, `drawdown.py` 193, `reconcile/economic_test.py` 501, al limite di circa 500 per `reconcile/` (ADR 0010, decisione 5). Le funzioni stanno sotto le 120 istruzioni (ADR 0011).
- **Valori attesi.** I valori della sezione Risultati non sono della specifica. Se cambiano per un cambio di dati o di libreria, vanno ricontrollati e ricalibrati nel file dei valori attesi con una decisione registrata, senza toccare il codice di produzione. Un cambio di libreria o di dati richiede di riverificare S12–S26.
- **Casi da fermare.** Se i tick dopo `TEST_END_MS` mostrano un'eccezione di calendario non elencata, S23 fallisce e non la aggiunge: ci si ferma e si chiede (`CLAUDE.md`). Lo stesso vale per un rollover attraversato nel test (decisione 10) e per un segnale ammesso senza previsione (decisione 3).
- **Comandi per riprodurre:** `uv run forex-issue2 reconcile --explain S26` (tutte le fasi OK, codice di uscita 0).
