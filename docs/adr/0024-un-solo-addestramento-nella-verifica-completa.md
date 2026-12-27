# ADR 0024 — Un solo addestramento nella verifica completa

Stato: accettata il 2026-12-12, con la parte 2 del ticket #49, sullo stesso branch della parte 1 (ADR 0023, decisione 9). I valori di `forex-issue2 reconcile` non cambiano: la nuova variabile `FOREX_CACHE_REFRESH` decide solo se la cache degli addestramenti si legge.

## Contesto

La verifica completa (ADR 0023) lancia `uv run pytest` completo e `uv run forex-issue2 reconcile` con la cache spenta (ADR 0014, decisione 6: «La chiusura di un ticket gira con `$env:FOREX_NO_CACHE = '1'`»), quindi addestra le tre famiglie due volte, una per processo: su `b489e6a` pytest durava 840,1 s e reconcile 462,8 s (ADR 0023, Prove, punto 5). Il ticket #49, parte 2, chiede che i modelli si addestrino una volta sola, e fissa tre criteri:

- «Va provato che pytest legge le voci scritte in quella corsa… identici bit per bit»;
- «Va verificato che nessun test con monkeypatch…» scriva in cache una voce sbagliata (ADR 0014, Conseguenza sul monkeypatch);
- «Tempo della verifica completa prima e dopo, misurato in un processo da solo e riportato nell'ADR».

La specifica madre (`docs/primo-esperimento.md`) non tratta la verifica di chiusura: le decisioni sono scelte motivate, con le prove sotto.

## Decisioni

1. **Rinnovo della cache: `FOREX_CACHE_REFRESH`.** `REFRESH_ENV = "FOREX_CACHE_REFRESH"` in `training_cache.py`, attiva con un valore diverso da `""` e da `"0"`, come `FOREX_NO_CACHE`. `cache_refresh() -> bool` la legge a ogni chiamata. `cached(..., refresh: bool = False)` con `refresh` addestra senza leggere, scrive e stampa su stderr `cache rinnovata: <famiglia> addestrato e salvato`. `FOREX_NO_CACHE` vince: con `root=None` non si scrive niente.
   - `Pipeline.__init__(..., cache_root=None, cache_refresh=False, end_ms=...)`; `cli.py` e la fixture `archive_pipeline` passano `cache_refresh()`. Le due `Pipeline` interne (predittiva ed economica) passano ora `end_ms=` per parola chiave, perché il nuovo parametro sta prima di `end_ms`.
   - La modifica di `training_cache.py` cambia l'impronta di ogni famiglia (ADR 0014, decisioni 2 e 3): tutte le voci scritte prima diventano invalide e il primo rinnovo le riscrive.
   - Riesamina ADR 0014, decisione 6: la verifica finale non dipende comunque da un file scritto prima, perché le voci che pytest legge le scrive reconcile nella stessa corsa, da un addestramento da zero (decisione 3).
   - Test: `test_refresh_switch_values`, `test_refresh_trains_without_reading_and_overwrites`, `test_refresh_says_on_stderr_that_it_renewed`, `test_refresh_without_root_writes_nothing`, `test_pipeline_passes_cache_refresh_to_cached` (`tests/test_training_cache.py`), `test_reconcile_builds_the_pipeline_with_the_refresh_switch` (`tests/test_paths.py`).
2. **Ordine della verifica completa.** Riesaminato da ADR 0028, decisioni 4 e 5.
   1. reconcile sotto coverage, con `FOREX_CACHE_REFRESH=1` e senza `FOREX_NO_CACHE`: `uv run coverage run --branch --source=forex_prediction --context=reconcile --data-file=<out>\.coverage.reconcile -m forex_prediction.reconcile reconcile`;
   2. pytest con la cache accesa (né `FOREX_NO_CACHE` né `FOREX_CACHE_REFRESH`), con `--cov-context=test` come in ADR 0023, decisione 7;
   3. `coverage combine` dei due in `artifacts/chiusura/completa.coverage`, `coverage xml` dai dati uniti con il rcfile di ADR 0023, decisione 7 (`source = forex_prediction`, `branch = True`), e lo stesso diff-cover di ADR 0022, decisione 4. Il nome non comincia con `.coverage`, per l'unione automatica di coverage 7.18 (ADR 0023, decisione 7).
   - Le righe dell'addestramento le esegue reconcile, non più pytest, che legge dalla cache: senza i dati di reconcile la copertura del diff scenderebbe (ADR 0022, Prove, punto 3: 98% con la cache accesa).
   - Riesamina ADR 0022, decisione 4, «non è eseguito da nessun test»: conta come esecuzione anche reconcile, che confronta l'addestramento con i valori attesi di `tests/expected_issue2.json`.
   - Reconcile gira sotto coverage con `COVERAGE_CORE=ctrace` (ADR 0023, decisione 7): il costo è in Prove, punto 1.
3. **Prova che pytest legge le voci di quella corsa: fotografie della cache.** `cache_snapshot` (in `scripts/chiusura.py`) fotografa `data/cache/*.pkl` (nome, SHA-256, `mtime_ns`) all'inizio, dopo reconcile e dopo pytest; `chiusura.py cache-controllo` esce con 1 se:
   - una famiglia di `FAMILY_MODULES` non ha, dopo reconcile, un file con `mtime_ns` successivo all'inizio («reconcile non ha scritto la voce di <famiglia>»);
   - pytest ha aggiunto, tolto o cambiato un file («pytest ha scritto nella cache: <nome>», «pytest ha tolto dalla cache: <nome>»).

   Senza scritture di pytest e con le voci appena scritte, pytest ha letto solo quelle: una chiave diversa lo avrebbe fatto addestrare e scrivere.
   - Il legame fra famiglia e file è il prefisso `<famiglia>-`, lo stesso con cui `training_cache` scrive e pota i file (ADR 0014, decisione 4). `cache-controllo` esce con 1 anche se una fotografia manca o non si legge, e lo dice su stderr.
   - `cache-stato FILE` scrive una fotografia; `cache-stato` e `scegli` hanno `--cache-dir` (predefinito `<root>/data/cache`), così i test sintetici usano una cartella in `tmp_path`.
   - L'esito registrato salva la fotografia dopo pytest: `RECORD_FORMAT = 2`, e `registra --cache FILE` è obbligatorio. Senza fotografia `registra` non scrive e stampa «esito non registrato: fotografia della cache assente». Un esito di formato 1 (la parte 1) vale come assente (ADR 0023, decisione 5, caso 2), quindi la prima verifica dopo questo ADR è completa.
   - Una verifica incrementale accende la cache solo se la fotografia attuale coincide con quella registrata (`cache_on` di `scegli`), altrimenti lancia pytest con `FOREX_NO_CACHE=1`: le voci accese sono quelle che la completa registrata ha scritto e controllato. In entrambi i casi `cache-controllo --senza-famiglie` controlla che pytest non abbia scritto (reconcile non gira).
   - `registra` gira solo se pytest, copertura, reconcile e `cache-controllo` escono con 0.
   - Test (`tests/test_chiusura.py`): `test_fresh_entries_and_no_pytest_write_have_no_problems`, `test_old_entry_is_a_problem`, `test_missing_family_is_a_problem`, `test_entry_of_another_family_does_not_count_for_a_family`, `test_pytest_write_is_a_problem`, `test_pytest_new_file_is_a_problem`, `test_pytest_removed_file_is_a_problem`, `test_no_families_ignores_missing_entries`, `test_cache_snapshot_reads_hash_and_mtime`, `test_incremental_turns_the_cache_on_only_with_the_recorded_snapshot`, `test_record_format_1_is_unreadable`, `test_record_round_trip_keeps_the_cache`, `test_missing_cache_snapshot_is_not_recorded`, `test_record_keeps_the_cache_snapshot`, i sei `test_cache_controllo_*`, `test_cache_stato_writes_the_instant_and_the_entries`, `test_cache_stato_defaults_to_the_cache_under_the_root`, `test_scegli_turns_the_cache_on_only_when_it_is_the_recorded_one`.
4. **Monkeypatch dell'addestramento.** Una voce sbagliata richiede una scrittura. Nella verifica completa pytest non scrive (decisione 3, controllato a ogni corsa), e le voci che legge le ha appena scritte reconcile, che non usa monkeypatch. Le voci sporcate durante lo sviluppo le sovrascrive il rinnovo. In più, Prove, punto 3, elenca i test che una ricerca sui monkeypatch dell'addestramento trova, con la cache che ciascuno raggiunge.
5. **Identità bit per bit.** `test_cache_on_the_archive_is_bit_identical` resta com'è. Nella verifica completa `trained` viene dai file che reconcile ha appena scritto da un addestramento da zero: il test confronta quei valori con la loro riscrittura in `tmp_path` e le fasi S12 e seguenti con gli addestramenti sostituiti da funzioni che sollevano. Il confronto fra valore in memoria e valore riletto resta in `test_cached_results_are_bit_identical`. Il test sul dataset passa sia con `FOREX_NO_CACHE=1` sia dentro la verifica completa (Prove, punto 2).
   - *Alternativa:* far addestrare il test da zero dentro la verifica completa. Scartata: è l'addestramento doppio che il ticket toglie.
6. **Riepilogo.** Le righe di ADR 0023, decisione 8, restano. Dopo la prima si aggiungono:
   - la modalità della cache: `modalità della cache: FOREX_CACHE_REFRESH=1 per reconcile, cache accesa per pytest` (completa), `modalità della cache: cache accesa` o `modalità della cache: FOREX_NO_CACHE=1` (incrementale);
   - dopo la riga di reconcile, la riga della cache. Senza problemi: `cache: voci scritte da reconcile in questa corsa, lette da pytest senza scritture` (completa) o `cache: pytest non ha scritto nella cache` (incrementale). Con problemi una riga `cache: <problema>` per problema; con un codice di `cache-controllo` diverso da 0 e da 1 una sola riga `cache: chiusura.py cache-controllo esce con <codice>: <ultima riga>`.

   La prima riga resta quella di ADR 0023, decisione 8, che il commento di chiusura riporta (`CLAUDE.md`).

## Prove

Misure del 2026-12-12, nella radice del repository, da PowerShell, ognuna in un processo da solo.

1. **Tempo della verifica completa, prima e dopo.**
   - Prima: `Measure-Command { powershell -File scripts/verifica_chiusura.ps1 *>&1 | Out-File -Encoding utf8 artifacts\issue49_completa_prima.txt }` su `b489e6a`: 1308,5 s in tutto; pytest 840,1 s, reconcile 462,8 s senza coverage (ADR 0023, Prove, punto 5).
   - Dopo: lo stesso comando, con uscita in `artifacts\issue49_completa_dopo.txt`, su `63828c1`, tree pulito, con l'esito di formato 1 della parte 1: 995,2 s in tutto (dal `Measure-Command` della corsa, non dall'uscita), codice 0. Riepilogo (`artifacts\chiusura\riepilogo.txt`):

     ```text
     Verifica completa su 63828c1: nessuna verifica completa registrata
     modalità della cache: FOREX_CACHE_REFRESH=1 per reconcile, cache accesa per pytest
     uv run pytest: 1253 passed in 484.39s (0:08:04); 485,4 s; codice di uscita 0
     uv run forex-issue2 reconcile: 29/29 fasi OK; 494,8 s; codice di uscita 0
     cache: voci scritte da reconcile in questa corsa, lette da pytest senza scritture
     copertura dei rami sulle righe cambiate rispetto a main: Coverage: 100%; codice di uscita 0
     esito registrato per le verifiche successive
     ```

   - Il log di reconcile (`artifacts\chiusura\reconcile.txt`) comincia con `cache rinnovata: logistic addestrato e salvato`, `cache rinnovata: boosting addestrato e salvato`, `cache rinnovata: mlp addestrato e salvato`.
   - La verifica completa scende di 313,3 s (circa un quarto): pytest di 354,7 s, mentre reconcile sale di 32,0 s, per coverage con `ctrace` e per la scrittura delle voci (un campione ciascuno, su commit con test diversi: 1224 test su `b489e6a`, 1253 su `63828c1`).
2. **Identità bit per bit** (decisione 5).
   - Dentro la verifica completa del punto 1: `test_cache_on_the_archive_is_bit_identical` passa in 134,21 s (`artifacts\chiusura\pytest.txt`, `slowest 5 durations`), con `trained` letto dalle voci che reconcile aveva appena scritto.
   - Con la cache spenta, sullo stesso commit `63828c1`: `$env:FOREX_NO_CACHE = '1'; uv run pytest tests/test_training_cache.py -q -k archive --durations=3`, uscita in `artifacts\issue49_bit_identico.txt` → 1 passato, 37 deselezionati in 475,56 s (il test 473,12 s): `trained` viene da un addestramento da zero dello stesso processo.
3. **Monkeypatch dell'addestramento** (decisione 4). `rg -n -U --multiline-dotall 'monkeypatch\.setattr\(\s*[^)]*?(validate_|fit_|"fit"|MLPTraining|_make_run|installed_version|Pipeline, "(logistic|boosting|mlp)")' tests` su `6153276` (test identici a `63828c1`) trova 28 chiamate in 23 test. La ricerca su più righe prende anche le chiamate spezzate (`monkeypatch.setattr(` a fine riga). L'elenco è quello che questa ricerca trova:

   | test | sostituisce | cache raggiunta |
   |---|---|---|
   | `test_boosting.py`: `test_model_receives_raw_features`, `test_one_fit_per_depth_and_quarter` | `fit_boosting` | nessuna: `fit_quarter` e `validate_boosting` su `world()`, fuori dalla `Pipeline` (ADR 0014, decisione 8) |
   | `test_boosting.py`: `test_unexpected_warning_is_an_error`, `test_no_sample_weight`, `test_unexpected_warning_names_version_and_boundary` | `GradientBoostingClassifier.fit` | nessuna: dati sintetici o `fit_quarter` su `world()` |
   | `test_boosting.py`, `test_logistic.py`, `test_mlp.py`: `test_validate_checks_library_versions_first` | `installed_version` (e `fit_boosting`, `fit_quarter`) | nessuna: `validate_*` su `world()` |
   | `test_logistic.py::test_unexpected_warning_is_an_error` | `LogisticRegression.fit` | nessuna: dati sintetici |
   | `test_logistic.py::test_convergence_failure_names_the_boundary` | `fit_logistic` | nessuna: `validate_logistic` su `world()` |
   | `test_mlp.py`: `test_network_receives_standardized_training`, `test_one_training_per_quarter_and_combination` | `MLPTraining` | nessuna: addestramento su `world()` fuori dalla `Pipeline` |
   | `test_mlp.py`: `test_durations_stop_without_improvement`, `test_durations_double_up_to_400`, `test_extension_compares_with_all_earlier_durations` (helper `_fake_pipeline`) | `fit_quarter` e `_make_run` | nessuna: `validate_combination` fuori dalla `Pipeline` |
   | `test_predictive_test.py::test_fit_predictive_model_checks_library_versions` | `installed_version` | nessuna: i modelli del test predittivo non passano dalla cache (ADR 0014, decisione 8) |
   | `test_predictive_test.py::test_predictive_test_rejects_models_that_see_different_test_labels` | `fit_predictive_model` | nessuna, come sopra |
   | `test_walkforward.py::test_version_mismatch_is_an_error` | `installed_version` | nessuna: solo `check_library_versions()` |
   | `test_reconcile.py`: `test_reconcile_from_another_folder_gives_the_same_result`, `test_reconcile_writes_predictions` | le proprietà `Pipeline.boosting` e `Pipeline.mlp`, con run finte | `data/cache/`: `main(["reconcile", …])` costruisce la `Pipeline` con `cache_root=default_cache_root()`. La logistica, non sostituita, si legge lì (o in sviluppo si addestra e si scrive, con il codice su disco); le proprietà finte non passano da `cached` e non scrivono voci |
   | `test_training_cache.py::test_pipeline_uses_its_cache_root` | `validate_logistic` di `reconcile.pipeline` | `tmp_path`, oppure nessuna (`cache_root=None`) |
   | `test_training_cache.py::test_pipeline_passes_cache_refresh_to_cached` | `validate_logistic` di `reconcile.pipeline` | `tmp_path` |
   | `test_training_cache.py::test_cache_on_the_archive_is_bit_identical` | i tre `validate_*` con `_refuse` | `tmp_path`: la `Pipeline` sostituita ha `cache_root=tmp_path`, e `_refuse` solleva invece di addestrare |

   Solo i due test di `test_reconcile.py` raggiungono `data/cache/`, e nessuno vi scrive una voce sbagliata: la famiglia che vi leggono, la logistica, non è sostituita. `archive_pipeline`, che legge `data/cache/`, nel test dell'identità si valuta prima dei monkeypatch.
4. **Test sintetici.** `uv run pytest -q tests/test_training_cache.py tests/test_paths.py tests/test_chiusura.py -m "not slow"` su `63828c1`: 121 passati, 1 deselezionato. Sono i test delle decisioni 1 e 3.

## Conseguenze

- La verifica completa addestra le tre famiglie una volta, in reconcile, e dura circa un quarto meno (Prove, punto 1). La Conseguenza di ADR 0023 sull'addestramento doppio non vale più.
- Dopo una verifica completa `data/cache/` contiene le voci del commit verificato: lo sviluppo successivo le legge senza riaddestrare.
- Il monkeypatch dell'addestramento con la cache accesa resta un rischio per lo sviluppo, non per la chiusura: la Conseguenza di ADR 0014 vale fuori dalla verifica completa, dove il rinnovo sovrascrive comunque le voci.
- Un test nuovo che scrive in `data/cache/` durante la verifica completa la fa fallire con «pytest ha scritto nella cache»: si corregge il test, o la sua chiave diversa da quella di reconcile.
- Un'incrementale con una cache diversa da quella registrata (per esempio dopo un reconcile di sviluppo) lancia pytest con la cache spenta, quindi i test lenti cambiati riaddestrano.
