# Prova dei revisori: Opus e Astra

Registro della revisione finale doppia descritta in `CLAUDE.md`. Serve all'utente per
decidere, quando vorrà, se tenere entrambi i revisori o uno solo.

## Come si compila

- Opus e Astra rivedono lo stesso commit con lo stesso brief, senza vedere i rilievi
  dell'altro. Conta solo il primo giro.
- Due rilievi sono lo stesso se descrivono lo stesso difetto, anche con parole o righe
  diverse. Due difetti diversi restano due rilievi anche se li risolve la stessa modifica.
- **Trovato da**: Opus, Astra o entrambi.
- **Gravità del revisore**: Critico, Importante o Minore, copiata dal suo report. Se lo
  hanno trovato entrambi con gravità diverse, si scrivono tutte e due.
- **Gravità di chi coordina**: assegnata secondo l'effetto reale, con il motivo quando è
  diversa da quella del revisore. Chi coordina è un modello Opus, quindi giudica anche sé
  stesso: per questo restano scritte entrambe.
- Quando le due gravità differiscono, quale vale lo decide l'utente alla fine, rivedendo
  tutte le righe insieme. Le correzioni non aspettano.
- **Esito**: valido, falso o dubbio. Valido e falso richiedono una prova; senza prova
  l'esito è dubbio. I dubbi non contano nei totali.
- Una modifica senza rilievi si registra comunque nei totali, con tutti zeri.
- Un difetto scoperto dopo, che era già nel diff rivisto, si aggiunge ai rilievi con
  «nessuno» in «Trovato da».

## Rilievi

| Modifica | Commit rivisto | Rilievo | Trovato da | Gravità del revisore | Gravità di chi coordina | Esito | Prova |
|---|---|---|---|---|---|---|---|
| #59 e #60 | `6972950` | `read_study` ricopia il controllo delle impronte di `read_archive` | Opus | Importante | Importante | valido | `CODING_STANDARDS.md`, «Una copia quasi uguale è un rilievo Importante, non minore»; i due corpi confrontati riga per riga |
| #59 e #60 | `6972950` | Le condizioni nuove di `scripts/input_study.py` non hanno una mutazione | Astra | Importante | Importante | valido | ADR 0030, decisione 2; `scripts/input_study.py` non compare nei due file di mutazioni |
| #59 e #60 | `6972950` | I titoli del resoconto dicono più dei dati: quota di sessioni e ampiezza, «no measurable difference» per la variazione | Opus | Minore | Importante: un lettore ne ricava una conclusione sbagliata | valido | `results.md`: per la MLP nel periodo economico distanza +0,00432 e ampiezza +0,00457; variazione in validazione +0,00342 [−0,00038, 0,00734] |
| #59 e #60 | `6972950` | `read_study` legge il file due volte: se cambia nel mezzo, parametri e colonne vengono da archivi diversi | Astra | Importante | Minore: serve che il file cambi proprio fra le due letture | valido | Simulazione con due tabelle: nessuna eccezione, colonne del secondo file con i parametri del primo |
| #59 e #60 | `6972950` | Il Brier registrato di validazione è il minimo della griglia, non quello dei parametri scelti | Astra | Importante | Minore: qui i due valori coincidono, nessun numero sbagliato | valido | Scambiati in memoria i Brier a 10 e 25 epoche: registrato 0,58111, confrontato 0,57974, nessun arresto |
| #59 e #60 | `6972950` | Il resoconto confonde il segno della media con l'intervallo che esclude lo zero | Astra | Minore | Minore | valido | Logistica con prezzi recenti e distanza, periodo economico: media +0,00057 alle tre durate, detta non positiva |
| #59 e #60 | `6972950` | La regola per allungare la griglia delle epoche è incompleta | Astra | Minore | Minore | valido | ADR 0006, decisione 5: serve un miglioramento minimo, non basta che vinca la durata più lunga |
| #59 e #60 | `6972950` | Sigle dei ticket sbagliate nel resoconto | entrambi | Minore | Minore | valido | Titoli dei ticket: RES-03a e RES-03b |
| #59 e #60 | `6972950` | Il piano di ricerca corregge «every seed and period» solo per le sessioni, non per l'ampiezza | Opus | Minore | Minore | valido | `results.md`: ampiezza 28 casi su 30 |
| #59 e #60 | `6972950` | I segnali registrati si rileggono in `scripts/input_study.py` e in `scripts/calibration.py` | Opus | Minore | Minore | valido | `CODING_STANDARDS.md`, calcoli ripetuti con le stesse chiamate; `recorded_samples` legge le stesse chiavi |
| #61 | `b244991` | `reversal_table` può attribuire il Brier della seconda metà di aprile al seme sbagliato | Astra | Importante | Importante | valido | Prova sintetica con la seconda metà nell'ordine 43, 42: le righe stampate sono «42, +0.50000, yes» e «43, -0.50000, no», con i valori scambiati. La corsa pubblicata usa lo stesso ordine nelle due metà |
| #61 | `b244991` | Nessun test distingue l'esclusione di aprile prima o dopo il diradamento in `scripts/performance_gap.py` | Astra | Importante | Importante | valido | Invertiti in memoria i due passi: 4 segnali in entrambi i casi e tutti i 28 test dello script passano. La mutazione registrata azzera `in_april`, non inverte i passi |
| #61 | `b244991` | Il parametro `name` di `side_table` si può ignorare senza far fallire alcun test | Astra | Importante | Importante | valido | Con `probabilities[MLP]` al posto di `probabilities[name]`, `test_called_sides_cover_every_signal` passa ancora; `CODING_STANDARDS.md` chiede che il test di un parametro fallisca se il parametro si ignora |
| #61 | `b244991` | Il resoconto esclude la scelta del lato come spiegazione del vantaggio di aprile, ma la tabella non lo verifica | Astra | Importante | Importante | valido | Controesempio con 515 esiti superiori e 400 inferiori: le probabilità (0,49, 0,51, 0) indovinano 400 lati su 915 e danno Brier 0,50271, contro 0,71945 di (0,90, 0,10, 0) che ne indovina 515 |
| #61 | `b244991` | Il resoconto attribuisce ai cinque semi la sola inizializzazione, non anche l'ordine dei lotti | Astra | Minore | Minore | valido | `src/forex_prediction/mlp.py`: lo stesso generatore `rng` produce i pesi iniziali e la permutazione degli esempi a ogni epoca |
| #61 | `b244991` | Il resoconto dà per certo l'ottimismo dei punteggi di validazione, altrove presentato come ipotesi | Astra | Minore | Minore | valido | `docs/research/validation-test-gap.md`: «so its scores there are optimistic» nei limiti, «may have favored the MLP there. Its size was not measured» fra le ipotesi |
| #61 | `b244991` | Nel task 4 il codice è stato scritto prima dei test | Astra | Minore | Minore | valido | Il report del task 4 dichiara la deviazione; il log del rosso riporta solo due errori di raccolta |
| #62 | `63b190e` | Nessun test dello script difende i primi classificati a pari merito | entrambi | Minore (Opus), Importante (Astra) | Importante: è un caso di «Review Focus» che i dati reali non provano | valido | Con `first_ranked_criteria(p, series)[1][:1]` i 41 test nuovi passano |
| #62 | `63b190e` | I test non difendono il controllo dei gruppi d'ingressi sul lotto fisso | entrambi | Minore (Opus), Importante (Astra) | Importante | valido | Tolto il lotto fisso dal ciclo di `group_problems`, i 41 test passano |
| #62 | `63b190e` | La quota del 5% in `series_robustness` può cambiare senza far fallire i test | Astra | Importante | Importante | valido | Con `trimmed_total(trades.net_pips, 1)` i 41 test passano: le serie sintetiche hanno troppo pochi trade |
| #62 | `63b190e` | I test non difendono gli intervalli per durata e per serie nello script e nel calcolo | Astra | Importante | Importante | valido | Con la sola prima durata, o con l'intervallo della MLP per tutte le serie, i 41 test passano |
| #62 | `63b190e` | I test non difendono conosciuti, ignoti e tolleranza nel controllo delle somme settimanali | Astra | Importante | Importante: quei conteggi servono al #66 | valido | Confrontati i soli ingressi, o con tolleranza zero, i 41 test passano |
| #62 | `63b190e` | Due helper dei test ripetono quelli di altri moduli | Astra | Importante | Minore: riguarda solo la manutenzione dei test | valido | `CODING_STANDARDS.md`, helper quasi uguali; `positive_interval` e `cells` confrontati con `interval` e `lines` |
| #62 | `63b190e` | Senza nessun intervallo `series_robustness` si ferma con un errore | Astra | Minore | Minore | valido | `ValueError: max() iterable argument is empty`; ADR 0019, decisione 9, prevede «confronto incompleto» |
| #62 | `63b190e` | Il resoconto mette in sequenza i trade saltati e quelli del solo conto nella MLP | entrambi | Minore | Minore | valido | Archivio `TRADES`: 6 degli 8 ingressi del solo lotto fisso precedono il primo del solo conto, uno segue anche il secondo |
| #62 | `63b190e` | La definizione di estrazione indefinita nel resoconto non dice che contano solo i trade conosciuti | Astra | Minore | Minore | valido | Riga 222 della specifica: «numero di operazioni con risultato conosciuto» |
| #62 | `63b190e` | Il resoconto non dice che i drawdown in euro e in percento possono riguardare cali diversi | Opus | Minore | Minore | valido | `tests/expected_issue2.json`, boosting sul conto: picco in euro del 23 marzo, in percento del 3 marzo 2026 |
| #62 | `63b190e` | Nessun test distingue le settimane attive dai blocchi della durata scelta | Opus | Minore | Minore | valido | Con `known_blocks` al posto di `weeks_with_known` i 41 test passano |
| #62 | `63b190e` | La tabella del volume non dice che con un ignoto somma i soli conosciuti | Opus | Minore | Minore | valido | Decisione D4 del piano: il totale parziale va dichiarato; nella tabella dei gruppi le stesse righe danno «unknown» |
| #63 | `cd33f67` | Il resoconto legge come quasi nullo l'effetto delle soglie, che è una media di trimestri opposti | Opus | Importante | Importante: un lettore ne ricava una conclusione sbagliata | valido | Scomposizione di ogni trimestre sui dati reali: per la logistica +11,70, −2,39, −4,46 e −4,72 punti; per il boosting nel terzo trimestre la distanza vale −14,83 e la previsione −10,68 |
| #63 | `cd33f67` | I minimi e i massimi della scomposizione non sono quelli di nessun ordine: sono medie degli estremi di ogni trimestre | entrambi | Minore (Opus), Importante (Astra) | Importante: cambia numeri pubblicati | valido | Mediando prima i trimestri a parità di ordine, la previsione della logistica va da −17,735 a −10,311 punti, non da −21,280 a −7,435 (stesso valore dai due revisori) |
| #63 | `cd33f67` | Con un ignoto il controllo delle somme non vede più errori nei pip e negli euro degli altri gruppi | Astra | Importante | Importante: è un caso del ticket che i dati reali non provano | valido | Un long ignoto e uno short da 2 pip: con 999 pip e 999 euro nel gruppo short `split_problems` restituisce una lista vuota |
| #63 | `cd33f67` | Il residuo della scomposizione comprende l'interpolazione dei quantili, non solo il legame fra i fattori | Astra | Importante | Minore: sui dati reali vale al massimo 0,065 punti | valido | `swap_effects(v, v)` su due segnali dà residuo 0,5; sui trimestri e sul test economico reali fra −0,021 e 0,065 punti |
| #63 | `cd33f67` | I test non difendono i 24 ordini, i fattori letti dallo script, il rango del costo e tutti i trimestri | Astra | Importante | Importante | valido | Cinque mutazioni (due soli ordini, differenza invertita, media a zero, costo per rango della scadenza, solo il primo trimestre) lasciano passare gli 89 test |
| #63 | `cd33f67` | I test non difendono l'istante delle specifiche dei volumi né il conteggio dei salti per margine | Astra | Importante | Importante | valido | Con le specifiche all'istante del segnale, o con zero salti per margine, passano gli 89 test |
| #63 | `cd33f67` | La memoria delle combinazioni già calcolate non ha un test | Astra | Importante | Minore: cambia solo il tempo di calcolo | valido | Con `if True` al posto di `if key not in shares` passano gli 89 test; `CODING_STANDARDS.md` chiede un test per ogni ottimizzazione |
| #63 | `cd33f67` | Lo script di misura del piano contiene le stesse funzioni del modulo | Astra | Importante | Minore: lo script è la prova del piano e non serve al codice | dubbio | I corpi di `by_rank` coincidono, ma a `0cdf661` il modulo non esisteva e l'ADR 0020 vuole lo script committato com'è stato eseguito; `CODING_STANDARDS.md` non dice se la regola vale per gli script di `docs/` |
| #63 | `cd33f67` | Il resoconto non spiega lo scarto fra 1.435 salti per margine e i 203 di dicembre | Astra | Minore | Minore | valido | Nel quarto trimestre 1.166 salti, 203 dei quali su segnali entrati a un lotto |
| #63 | `cd33f67` | «no trading simulation was run» è inesatto: le simulazioni originali si ricostruiscono | Astra | Minore | Minore | valido | `Pipeline` chiama `simulate_validation` per le simulazioni di validazione ed economiche |
| #63 | `cd33f67` | Una mutazione del Task 1 non si applica più dopo una rinomina | Astra | Minore | Minore | valido | `mutations-1.toml` cerca `_ratio(b, a)`, il modulo usa `ratio(b, a)` |
| #63 | `cd33f67` | «results of single-trade groups are withheld» non vale per la logistica | Opus | Minore | Minore | valido | Tabella per direzione: 4 long a un lotto e 3 sul conto, la differenza è un solo trade, già pubblicato nel resoconto del #62 |
| #63 | `cd33f67` | Il resoconto non dice che la causa del calo del boosting da maggio non è stata misurata | Opus | Minore | Minore | valido | Rilievo 5 di dicembre: «Il motivo è la distanza media delle soglie dei segnali ammessi, che cala»; il resoconto non lo riprende |
| #64 | `fed626f` | Un trade con swap ignoto paga il costo extra sul valore prima dello swap | Astra | Importante | Importante: è un caso di «Review Focus» che i dati reali non provano | valido | D2 del piano: «completato» vuol dire con risultato conosciuto; `charge_extra_cost` e `_account_trade` lo tolgono anche con netto sconosciuto. Nel campione non ci sono ignoti e il saldo usa solo i netti conosciuti |
| #64 | `fed626f` | Lo script di misura del piano converte la perdita stimata al cambio d'uscita, non a quello della soglia avversa | Astra | Importante | Minore: i conteggi pubblicati non cambiano | valido | Riga 116 della specifica e ADR 0008; ricalcolati da entrambi i revisori con il cambio giusto, i conteggi restano 9, 28, 84 e 5, 10, 60 |
| #64 | `fed626f` | La scomposizione dei costi accetta mezzi spread negativi | Astra | Minore | Minore | valido | Con `entry_mid2[0] += 200` su `two_sides("one_lot")` restituisce spread −8,9 pip senza errore; ADR 0007, decisione 8, chiede spread non negativi |
| #64 | `fed626f` | Nelle colonne delle simulazioni rifatte il costo stimato resta quello originale | Astra | Minore | Minore | valido | A +0,2 pip il primo segnale sintetico della MLP ha `cost_pips` 0,5 e valori attesi calcolati con 0,7; nessuna tabella usa la colonna |
| #64 | `fed626f` | Il resoconto attribuisce al basso valore atteso tutti i trade tolti alla MLP | Astra | Minore | Minore | valido | A +0,2 pip e un lotto i trade con valore atteso fino a 0,2 pip sono 143 (220,62 pip), i tolti 145 (217,82 pip) |
| #64 | `fed626f` | Il resoconto dice che il minimo delle soglie salirebbe per 7, 9 e 13 segnali | entrambi | Minore | Minore | valido | Il minimo è il doppio del costo e sale per tutti i 9.250 segnali; 7, 9 e 13 sono le distanze che finirebbero sotto il nuovo minimo |
| #64 | `fed626f` | Le somme di comuni, tolti e aggiunti e la lista fissa a costo zero sono vere per costruzione, ma presentate come prove | Opus | Minore | Minore | valido | `list_change` e `series_result` sommano le stesse colonne sugli stessi ingressi; `with_extra_cost(columns, 0.0)` sottrae zero |
| #64 | `fed626f` | Le sintesi sul boosting non dicono che il conto va in perdita prima del lotto fisso | Opus | Minore | Minore | valido | `results.md`: conto rifatto a +0,5 pip −40,4514 pip, a lista fissa e +1 pip −13,9959 pip |
| #65 | `3a1ea39` | Il resoconto attribuisce la perdita di always long più always short ai soli costi, ma segnali e uscite uguali non bastano a provarlo | Astra | Importante | Importante: è una conclusione pubblicata senza prova | valido | `double_touch_path`: stesso segnale e stessa uscita, ma la somma −1,8237 comprende −0,3 pip di movimento del mid; ADR 0007, decisione 8 |
| #65 | `3a1ea39` | Nessun test difende la direzione opposta a quella chiesta dalla regola nel controllo dello script | Astra | Minore | Minore | valido | Con `choice == Choice.NONE` al posto di `choice != SIDES[outcome]` passano i 120 test mirati |
| #65 | `3a1ea39` | Il filtro degli ingressi nel conteggio di long e short si può togliere senza far fallire i test | Astra | Minore | Minore | valido | Senza il filtro passano i 120 test mirati; con un ingresso saltato si contano 3 long su 2 ingressi |
| #65 | `3a1ea39` | `draw_means` calcola due volte somme e conteggi dei blocchi | Astra | Minore | Minore | valido | `draw_totals` chiama `block_sums` e `draw_means` lo richiama con gli stessi argomenti; `CODING_STANDARDS.md`, calcoli ripetuti |
| #65 | `3a1ea39` | L'avvio degli script del test economico è alla terza copia | Opus | Minore | Minore: è l'avvio di uno script, non un calcolo, e due copie c'erano già | valido | `economic_test_stages(p, expected)` con la stessa sequenza in `cost_sensitivity.py`, `economic_robustness.py` e `rule_comparison.py` |
| #65 | `3a1ea39` | La selezione delle righe di una simulazione è riscritta sul posto | Opus | Minore | Minore | valido | La stessa espressione in `economic_robustness.py`, `cost_sensitivity.py`, `rule_comparison.py` e nei test |
| #65 | `3a1ea39` | Il piano di lavoro dice ancora che `simple_rules.py` è provato solo su dati sintetici | Opus | Minore | Minore | valido | `docs/research/ticket-58-66-piano-di-lavoro.md`, «Moduli comuni»; il modulo è girato sui dati reali a `07ee332` |
| #66 | `474feb2` | La voce «Effetto minimo rilevabile» tratta il minimo come soglia sull'esito osservato: «Un esito sotto questo valore resta inconcludente» | entrambi | Importante (Opus), Minore (Astra) | Importante: un lettore scarterebbe un risultato che soddisfa il criterio | valido | Serie sintetica con vantaggio uguale al minimo: 289 dei 799 studi che superano il criterio al 95% hanno una media osservata sotto il minimo |
| #66 | `474feb2` | `required_weeks` considera sufficiente un effetto uguale al minimo rilevabile | Astra | Importante | Minore: serve un'uguaglianza esatta, che nei risultati pubblicati non c'è | valido | Decisione D4 del piano: «strettamente maggiore»; sei blocchi con pip −1 e 1: a 1 pip la potenza è 0,6095 a 26 settimane, ma la funzione restituisce 26 |
| #66 | `474feb2` | Lo script di diagnosi ricopia `_trimmed_critical` senza il caso del taglio che non lascia trade | Astra | Importante | Minore: riguarda uno script di misura, fermato da un controllo se le copie divergono | valido | `CODING_STANDARDS.md`: «Una copia quasi uguale è un rilievo Importante, non minore»; i due corpi confrontati |
| #66 | `474feb2` | «Zero mean» nella diagnosi e nel resoconto non dice che poi si ricentra tutta la serie, e la media del blocco non resta zero | Astra | Minore | Minore | valido | `neutralised` sottrae `level.mean()` dopo l'azzeramento; con [−5, 1, 1, 1, 1, 1] la media del blocco diventa −0,833 |
| #66 | `474feb2` | Con errore standard nullo l'intervallo campionario diventa `nan or fewer to nan or fewer` | Astra | Minore | Minore | valido | Sei blocchi con due trade opposti: `error_ratio_range` dà `(nan, nan)` e un avviso di divisione |
| #66 | `474feb2` | `simulate_studies` si ferma con un errore se tutte le estrazioni interne di uno studio sono indefinite | Astra | Minore | Minore | valido | Cinque blocchi attivi su 26 e una sola estrazione: `IndexError`; `block_interval` gestisce il caso |

## Totali per modifica

«Gravi» sono i rilievi validi Critici o Importanti. Ogni modifica ha due righe, una per
ciascuna gravità.

| Modifica | Gravità usata | Gravi solo Opus | Gravi solo Astra | Gravi entrambi | Minori validi solo Opus | Minori validi solo Astra | Minori validi entrambi | Falsi Opus | Falsi Astra |
|---|---|---|---|---|---|---|---|---|---|
| #59 e #60 | del revisore | 1 | 3 | 0 | 3 | 2 | 1 | 0 | 0 |
| #59 e #60 | di chi coordina | 2 | 1 | 0 | 2 | 4 | 1 | 0 | 0 |
| #61 | del revisore | 0 | 4 | 0 | 0 | 3 | 0 | 0 | 0 |
| #61 | di chi coordina | 0 | 4 | 0 | 0 | 3 | 0 | 0 | 0 |
| #62 | del revisore | 0 | 4 | 2 | 3 | 2 | 1 | 0 | 0 |
| #62 | di chi coordina | 0 | 3 | 2 | 3 | 3 | 1 | 0 | 0 |
| #63 | del revisore | 1 | 5 | 1 | 2 | 3 | 0 | 0 | 0 |
| #63 | di chi coordina | 1 | 3 | 1 | 2 | 5 | 0 | 0 | 0 |
| #64 | del revisore | 0 | 2 | 0 | 2 | 3 | 1 | 0 | 0 |
| #64 | di chi coordina | 0 | 1 | 0 | 2 | 4 | 1 | 0 | 0 |
| #65 | del revisore | 0 | 1 | 0 | 3 | 3 | 0 | 0 | 0 |
| #65 | di chi coordina | 0 | 1 | 0 | 3 | 3 | 0 | 0 | 0 |
| #66 | del revisore | 0 | 2 | 1 | 0 | 3 | 0 | 0 | 0 |
| #66 | di chi coordina | 0 | 0 | 1 | 0 | 5 | 0 | 0 | 0 |

Nel #62 due rilievi trovati da entrambi hanno gravità diverse, Minore per Opus e Importante per Astra. Nella riga «del
revisore» contano con la più alta.
Nel #63 vale lo stesso per un rilievo trovato da entrambi; un rilievo di Astra è dubbio e non conta nei totali.
Nel #66 vale lo stesso per il rilievo trovato da entrambi: Importante per Opus, Minore per Astra.
