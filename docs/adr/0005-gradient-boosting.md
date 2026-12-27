# ADR 0005 — Gradient boosting ad alberi nel walk-forward (issue #5)

Stato: accettata il 2026-12-04, a valle della fase S13 di `forex-issue2 reconcile`.

## Contesto

L'issue #5 chiede di riprodurre, nel walk-forward a quattro trimestri, le previsioni del gradient boosting ad alberi nella versione base (sette feature) e in quella con trend (nove feature), per le profondità 2, 3 e 4 valutate a 50, 100 e 200 iterazioni dello stesso addestramento. Chiede inoltre di registrare la libreria e la previsione iniziale, di riportare i Brier trimestrali accanto al riferimento storico principale e di scegliere la configurazione per versione. La specifica (`docs/primo-esperimento.md`) fissa:

- riga 13: nome e versione esatta della libreria, uguali nei quattro trimestri;
- riga 21: la previsione iniziale coincide con le frequenze dei tre esiti nell'addestramento;
- riga 23: tre profondità, tre numeri di iterazioni letti dallo stesso addestramento, nove combinazioni per versione, scelta sul Brier medio più basso;
- riga 25: entropia incrociata multiclasse come perdita, tasso di apprendimento 0,05;
- riga 27: frazione di campionamento 1 e tutte le feature a ogni nodo;
- riga 29: almeno 20 segnali per foglia e per ciascun gruppo di una divisione;
- riga 31: seme 42, uguale per tutte le configurazioni, per gli spareggi tra divisioni equivalenti;
- riga 475: walk-forward trimestrale con addestramento crescente;
- righe 494–498: Brier trimestrali accanto al riferimento principale, selezione sui 18.844 segnali con uguale peso, parità esatta a favore della profondità minore e poi di meno iterazioni, tre conteggi di classe non nulli prima di addestrare;
- riga 506: la standardizzazione riguarda solo la logistica e la MLP.

La specifica non fissa i valori dei Brier: quelli che seguono sono prodotti dal codice e non vengono dalla specifica. Dove la specifica non fissa una regola, le scelte sotto sono quelle provate contro i conteggi che la specifica fissa (addestramenti per confine, 18.844 segnali di validazione).

## Decisioni

1. **Libreria e versione.** Si usa `sklearn.ensemble.GradientBoostingClassifier` di scikit-learn 1.9.1, con numpy 2.5.5 e scipy 1.18.1: le stesse versioni fissate con `==` in `pyproject.toml` e `uv.lock` per la logistica, già in `PINNED_LIBRARIES`, e il nome della classe è in `MODEL_LIBRARIES["boosting"]` (riga 13 della specifica). `check_library_versions()` viene chiamata da `validate_boosting` prima di addestrare. Le divisioni sono esatte, senza discretizzare le feature.
   - **Variante scartata: `HistGradientBoostingClassifier`.** È circa dieci volte più veloce, ma discretizza le feature in 255 intervalli stimati sull'addestramento, cosa che la specifica non prevede, e oltre 10.000 esempi attiva da solo l'arresto anticipato se non lo si spegne. Provata con gli stessi altri parametri (`early_stopping=False`, `max_leaf_nodes=None`), **cambia il risultato** nella base: sceglie profondità 3 con 50 iterazioni, invece di profondità 2 con 50. Brier complessivi della variante (sonda fuori dal progetto, stessi addestramenti e stessi 18.844 segnali) a 50 / 100 / 200 iterazioni:

     | Versione | Profondità | 50 | 100 | 200 |
     | --- | ---: | ---: | ---: | ---: |
     | base | 2 | 0,586783 | 0,589561 | 0,595952 |
     | base | 3 | **0,585180** | 0,592308 | 0,601667 |
     | base | 4 | 0,588488 | 0,597695 | 0,612481 |
     | trend | 2 | 0,586758 | 0,587729 | 0,596628 |
     | trend | 3 | **0,583149** | 0,591108 | 0,600393 |
     | trend | 4 | 0,586922 | 0,598699 | 0,614738 |

     Nel trend sceglie la stessa configurazione di `GradientBoostingClassifier` (profondità 3, 50 iterazioni). La scelta della libreria incide quindi sul risultato della base, per questo è registrata qui con le prove.
2. **Dalla specifica ai parametri di scikit-learn 1.9.1.** Il modello è `GradientBoostingClassifier(loss="log_loss", learning_rate=0.05, n_estimators=200, subsample=1.0, max_depth=depth, min_samples_leaf=20, max_features=None, random_state=42)`; i parametri non elencati restano al predefinito. `make_model` ha un test (`test_model_parameters_follow_the_spec`) che li confronta con la tabella.

   | Specifica | Parametro |
   | --- | --- |
   | Entropia incrociata multiclasse (riga 25) | `loss="log_loss"` |
   | Tasso di apprendimento 0,05 (riga 25) | `learning_rate=0.05` |
   | Fino a 200 iterazioni valutate (riga 23) | `n_estimators=200` |
   | Frazione di campionamento 1 (riga 27) | `subsample=1.0` |
   | Tutte le feature a ogni nodo (riga 27) | `max_features=None` |
   | Almeno 20 segnali per foglia e per gruppo (riga 29) | `min_samples_leaf=20` |
   | Profondità massima 2, 3 o 4 (riga 23) | `max_depth=depth` |
   | Seme 42 (riga 31) | `random_state=42` |
   | Previsione iniziale uguale alle frequenze (riga 21) | `init=None` (predefinito) |
   | Nessun arresto anticipato | `n_iter_no_change=None` (predefinito) |
   | Un esempio, un peso (riga 496) | nessun `sample_weight` |

   Qualunque warning durante `fit` è un errore: `fit_boosting` solleva `RuntimeError` con la profondità e il testo del warning, così un parametro deprecato non resta nascosto. S13 intercetta `RuntimeError` e `ValueError` e fallisce con il tipo e il messaggio. Una classe assente nell'addestramento solleva `ValueError` con il confine e la classe mancante (riga 498 della specifica), perché scikit-learn addestrerebbe in silenzio un modello a due classi.
3. **Previsione iniziale.** Il boosting parte dal softmax dei punteggi iniziali del modello, `softmax(model._raw_predict_init(X), axis=1)`, che per ogni addestramento deve coincidere con `frequencies(training)` della versione entro `INITIAL_TOLERANCE = 1e-12` (riga 21 della specifica). Il confronto è con le frequenze dell'addestramento della stessa versione, non con il riferimento principale della base: la versione con trend ha 124 esempi in meno (ADR 0002, decisione 6; ADR 0004, decisione 5). Scarto massimo osservato in tutti gli 8 addestramenti (4 confini × 2 versioni): 5,55e-17, scritto nel report. Si usa un metodo privato (`_raw_predict_init`) perché i punteggi iniziali non hanno un metodo pubblico dedicato; è accettabile perché la versione è fissata, e un cambio di versione che lo rimuova o lo cambi fa fallire i test e ferma la riconciliazione con un errore, invece di passare in silenzio.
4. **Nessuna trasformazione stimata.** Il modello riceve le feature grezze della versione (`features.base()` o `features.trend()`), senza standardizzazione né altre trasformazioni (riga 506 della specifica: la standardizzazione riguarda solo la logistica e la MLP). Gli alberi dipendono soltanto dall'ordine dei valori di ogni feature, quindi una trasformazione monotona non cambierebbe le divisioni, e standardizzare aggiungerebbe solo una stima sull'addestramento da replicare. Test: `test_model_receives_raw_features` cattura la `X` passata a `fit`.
5. **Un addestramento per trimestre, versione e profondità.** `fit_quarter` addestra da capo a ogni confine, con `training_mask` (esiti noti strettamente prima delle 00:00 UTC del confine, ADR 0001, decisione 12; per il trend senza i segnali con trend sospeso) e con 200 iterazioni. Le previsioni a 50, 100 e 200 iterazioni si leggono dallo stesso modello con `staged_predict_proba`, non da altri addestramenti: la specifica dice che le valutazioni «osservano lo stesso addestramento in tre momenti» (riga 31). Le tre run della stessa profondità condividono i trimestri. In tutto gli addestramenti sono 24 (2 versioni × 3 profondità × 4 confini), non 72. Prove nei test: `test_staged_50_equals_a_separate_50_tree_model` (la previsione a 50 iterazioni coincide, entro 1e-12, con quella di un modello nuovo da 50 iterazioni con lo stesso seme), `test_fit_quarter_staged_index_is_pinned` (lo stesso confronto sull'indice dentro `fit_quarter`, e le previsioni a 50 e 200 differiscono) e `test_one_fit_per_depth_and_quarter` (un solo `fit` per profondità e trimestre).
6. **Selezione.** Per ogni versione vince la run con il Brier medio minimo sui 18.844 segnali, con lo stesso peso per ogni segnale e confrontato prima di arrotondare (righe 494–496 della specifica; ADR 0004, decisione 6). `select_configuration` usa la chiave `(brier, depth, n_estimators)` e `==` sul float: a parità esatta vince la profondità minore, poi meno iterazioni, qualunque sia l'ordine delle run. Una differenza anche di 1e-12 non è una parità. La scelta è separata per versione.
7. **Risultati.** I Brier complessivi (5 decimali) e le configurazioni scelte stanno in `tests/expected_issue2.json` (chiave `boosting`) come valori prodotti dal codice, non della specifica. Servono a rilevare un cambio di libreria o di dati, non a validare il modello. Risultati (S13, `artifacts/issue2_report.md`; in grassetto le configurazioni scelte):

   | Versione | Profondità | Iterazioni | T1 | T2 | T3 | T4 | Complessivo |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | base | **2** | **50** | **0,55649** | **0,60207** | **0,60587** | **0,58076** | **0,58594** |
   | base | 2 | 100 | 0,55513 | 0,61492 | 0,60395 | 0,58330 | 0,58893 |
   | base | 2 | 200 | 0,55530 | 0,63892 | 0,61223 | 0,60216 | 0,60170 |
   | base | 3 | 50 | 0,55377 | 0,60099 | 0,60115 | 0,59400 | 0,58720 |
   | base | 3 | 100 | 0,55350 | 0,61251 | 0,60345 | 0,59969 | 0,59197 |
   | base | 3 | 200 | 0,55419 | 0,62841 | 0,62208 | 0,63360 | 0,60924 |
   | base | 4 | 50 | 0,55104 | 0,59925 | 0,60085 | 0,60445 | 0,58866 |
   | base | 4 | 100 | 0,54997 | 0,61300 | 0,60902 | 0,61808 | 0,59723 |
   | base | 4 | 200 | 0,55476 | 0,62591 | 0,63523 | 0,65380 | 0,61712 |
   | trend | 2 | 50 | 0,55786 | 0,59982 | 0,61065 | 0,58136 | 0,58706 |
   | trend | 2 | 100 | 0,55673 | 0,59909 | 0,60525 | 0,58220 | 0,58548 |
   | trend | 2 | 200 | 0,56037 | 0,62530 | 0,60559 | 0,59453 | 0,59608 |
   | trend | **3** | **50** | **0,55349** | **0,59600** | **0,60200** | **0,58214** | **0,58309** |
   | trend | 3 | 100 | 0,55521 | 0,61194 | 0,59988 | 0,58707 | 0,58818 |
   | trend | 3 | 200 | 0,56405 | 0,62963 | 0,60639 | 0,59995 | 0,59966 |
   | trend | 4 | 50 | 0,55431 | 0,59298 | 0,60410 | 0,58441 | 0,58364 |
   | trend | 4 | 100 | 0,55904 | 0,61666 | 0,60900 | 0,59157 | 0,59370 |
   | trend | 4 | 200 | 0,57035 | 0,65854 | 0,61901 | 0,60406 | 0,61251 |
   | riferimento principale | | | 0,63998 | 0,65758 | 0,64147 | 0,61276 | 0,63775 |

   Le configurazioni scelte sono profondità 2 con 50 iterazioni nella base e profondità 3 con 50 nel trend. Tutte le 18 configurazioni battono il riferimento principale nel complesso (0,63775); il peggiore è la base con profondità 4 e 200 iterazioni (0,61712).
   - **Iterazioni.** Il Brier peggiora al crescere delle iterazioni a ogni profondità della base, e nel trend per profondità 3 e 4. Fa eccezione la profondità 2 del trend, il cui minimo è a 100 iterazioni (0,58548). Le 200 iterazioni sono la peggiore valutazione di ogni profondità, in entrambe le versioni. Il minimo cade a 50 iterazioni in cinque profondità su sei e a 100 nel trend con profondità 2.
   - **Confronto descrittivo con la logistica** (ADR 0004, decisione 6, C = 0,1). Base: boosting 0,58594 contro logistica 0,58262, quindi più alto di 0,00332. Trend: boosting 0,58309 contro logistica 0,58305, più alto di 0,00004, cioè sostanzialmente pari. Per trimestre, il boosting è migliore nel primo e nel quarto trimestre della base (0,55649 contro 0,55766; 0,58076 contro 0,58431) e peggiore nel secondo e nel terzo (0,60207 contro 0,59165; 0,60587 contro 0,59784). Nel trend è migliore nel primo e nel quarto (0,55349 contro 0,55715; 0,58214 contro 0,58529) e peggiore nel secondo e nel terzo (0,59600 contro 0,59170; 0,60200 contro 0,59909). Il boosting con 50 iterazioni non batte la logistica nel complesso. La versione con trend migliora la base nel boosting (0,58309 contro 0,58594, differenza 0,00285), cosa che nella logistica non succede. Questi numeri descrivono i Brier sui dati di sviluppo e non dicono nulla sulla capacità predittiva fuori campione: il confronto formale resta ai ticket successivi.
8. **Probabilità per segnale.** Le probabilità di ogni configurazione sono scritte in `artifacts/issue5_boosting_predictions.parquet` (`PREDICTIONS_BOOSTING`, `--boosting-predictions`), fuori da git, rigenerate da `forex-issue2 reconcile`. Una riga per segnale e configurazione (18 configurazioni × 18.844 segnali), con lo schema `PREDICTION_SCHEMA`: `version` (stringa), `depth` (int8), `n_estimators` (int16), `quarter_start_utc` e `signal_utc` (timestamp UTC al millisecondo), `p_upper`, `p_lower`, `p_expiry` (float64, nell'ordine di `Outcome`: superiore, inferiore, scadenza) e `outcome` (int8, 0, 1, 2). Servono ai ticket successivi per il confronto predittivo senza riaddestrare. Il file si scrive solo se S13 è OK: contiene sempre previsioni verificate, e se S13 fallisce (errore o valori diversi dagli attesi) il file precedente resta intatto.

## Conseguenze

- `forex-issue2 reconcile` ha quattordici fasi (S0–S13). S13 confronta gli addestramenti con S8 (base) e con la versione con trend, i Brier delle 18 configurazioni e le configurazioni scelte con `tests/expected_issue2.json`, controlla segnali identici tra le configurazioni, classi non nulle, previsione iniziale entro la tolleranza e probabilità finite con somma 1 (entro 1e-9), scrive la tabella nel report (`## Gradient boosting ad alberi`) e il parquet delle probabilità. Dura circa 6 minuti: gli addestramenti da 200 iterazioni durano 5–24 secondi ciascuno.
- `uv run pytest` non esegue il walk-forward intero del boosting. Solo i due test di archivio che eseguono S13 (`test_reconcile_from_another_folder_gives_the_same_result` e `test_reconcile_writes_predictions`, in `tests/test_reconcile.py`) sostituiscono `Pipeline.boosting` con previsioni fittizie, e un solo test di archivio addestra una configurazione leggera (`fit_quarter` per la base, profondità 2, primo confine). La verifica reale dei Brier e della scelta è S13 di `uv run forex-issue2 reconcile`, da eseguire prima di chiudere il ticket.
- Le parti del walk-forward comuni a più famiglie sono passate da `logistic.py` a `walkforward.py`, usato dalla logistica e dal boosting: le librerie fissate (`PINNED_LIBRARIES`, `MODEL_LIBRARIES`, `check_library_versions`), la matrice delle feature per versione, le maschere di addestramento e di validazione, il controllo degli stessi segnali, le colonne per segnale e la scrittura del parquet, la tabella markdown e i conteggi di addestramento. Un cambio di queste parti tocca entrambe le fasi S12 e S13.
- Un aggiornamento di scikit-learn, scipy o numpy non passa in silenzio: `check_library_versions()` fallisce finché le versioni registrate e `pyproject.toml` non vengono cambiate insieme. Dopo il cambio vanno riverificati S12 e S13: per il boosting, la previsione iniziale (`_raw_predict_init` è un metodo privato), l'equivalenza fra `staged_predict_proba` e un modello nuovo, i Brier e le configurazioni scelte.
- I valori della decisione 7 non sono della specifica: se cambiano per un cambio di dati o di libreria, vanno ricontrollati e ricalibrati nel file dei valori attesi con una decisione registrata, senza toccare il codice di produzione. La variante `HistGradientBoostingClassifier` (decisione 1) cambierebbe già la scelta della base: non si adotta senza riesaminare questa decisione.
