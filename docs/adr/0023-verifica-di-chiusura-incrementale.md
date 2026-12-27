# ADR 0023 — Verifica di chiusura incrementale

Stato: accettata il 2026-12-12, con la parte 1 del ticket #49. Il ramo parte da `7af91e2` (`main`, dopo la retrospettiva del #44); il piano è `b23ae77`. Il comportamento di `forex-issue2` non cambia.

## Contesto

La verifica di chiusura (ADR 0022, decisione 4) lancia `uv run pytest` completo e `uv run forex-issue2 reconcile` con la cache spenta (ADR 0014, decisione 6) e misura la copertura dei rami sulle righe cambiate. Dura circa 20 minuti, e la si rifà dopo ogni correzione della revisione finale, anche quando la correzione tocca solo un test o un documento. Il ticket #49, parte 1, chiede che dopo una verifica completa riuscita la successiva rifaccia solo ciò che le modifiche possono cambiare: riusa l'esito di reconcile se nessuno degli ingressi della riconciliazione è cambiato, lancia i test veloci e i file di test cambiati, e tiene valida la copertura del diff. La specifica madre (`docs/primo-esperimento.md`) non tratta la verifica di chiusura: le decisioni sono scelte motivate, con le prove sotto, non regole provate contro i conteggi della specifica.

## Decisioni

1. **La logica sta in `scripts/chiusura.py`, l'orchestrazione in `scripts/verifica_chiusura.ps1`.** `chiusura.py` ha tre sottocomandi: `scegli` (stampa la scelta in JSON), `registra` (scrive l'esito registrato) e `copertura` (filtra i dati di copertura). Il `.ps1` lancia pytest, diff-cover e reconcile e compone il riepilogo. I test sintetici stanno in `tests/test_chiusura.py`, che carica lo script con `importlib` come `tests/test_same_code.py`; i test di git creano un repository in `tmp_path`.
   - *Alternativa:* tutto nel `.ps1`. Scartata: i rami della scelta non avrebbero test sintetici, che il ticket chiede.
   - Estesa da ADR 0024, decisione 3: i sottocomandi `cache-stato` (fotografia della cache) e `cache-controllo` (controllo delle scritture nella cache).
   - Riesaminata da ADR 0025, decisione 3: il riepilogo lo compone il sottocomando `riepilogo`, con test; il `.ps1` raccoglie i fatti della corsa.
2. **L'esito registrato lo scrive solo una verifica completa riuscita su un working tree pulito.** Pytest, copertura e reconcile escono con 0 e `git status --porcelain` è vuoto: con modifiche non salvate il commit non descrive lo stato verificato.
   - File: `artifacts/chiusura/ultima_completa.json` e la copia dei dati di copertura `artifacts/chiusura/base.coverage`, fuori da git. Campi del JSON: `format` (1; 2 con la fotografia della cache, ADR 0024, decisione 3), `commit` (SHA intero), `finished` (ISO 8601, ora locale al secondo), `dataset` e `environment` (decisione 4), `reconcile` (la riga del riepilogo di reconcile, senza il prefisso `uv run forex-issue2 reconcile: `).
   - Il commit si cattura all'avvio: `scegli` emette `commit`, lo SHA intero di `HEAD` se il tree è pulito, altrimenti `null`, e il `.ps1` lo passa con `registra --commit=<valore>` (con `--commit <valore>` Windows PowerShell 5.1 perde l'argomento vuoto). `registra` scrive solo se `HEAD` è ancora quel commit e il tree è ancora pulito, così una verifica non registra un commit diverso da quello su cui è girata. Copia prima la copertura e poi il JSON, che è ciò che le verifiche successive leggono.
   - Una verifica incrementale non riscrive l'esito registrato: il confronto resta con l'ultima completa.
   - L'ultima riga del riepilogo dice se l'esito è stato registrato e, se no, perché: «modifiche non salvate», «HEAD è cambiato durante la verifica», «dataset senza manifest», «dati di copertura assenti», «la verifica incrementale non registra», «un controllo ha un codice di uscita diverso da 0». Estesa da ADR 0024, decisione 3: «fotografia della cache assente». Se `chiusura.py registra` stesso esce con un codice diverso da 0, il `.ps1` scrive «chiusura.py registra esce con <codice> (vedi `artifacts\chiusura\registra.txt`)».
   - Test: `test_dirty_tree_is_not_recorded`, `test_empty_commit_is_not_recorded`, `test_head_moved_during_the_verification_is_not_recorded`, `test_missing_coverage_data_is_not_recorded`, `test_clean_tree_without_dataset_is_not_recorded`, `test_clean_tree_is_recorded`, `test_record_round_trip`.
3. **Le modifiche sono il diff fra il commit registrato e il working tree.** `git diff --name-status --no-renames <commit>` (working tree e indice contro il commit) più `git ls-files --others --exclude-standard` (file nuovi non ignorati). `--no-renames` dà le due parti di una rinomina, così un file spostato fuori da `src/` conta come ingresso cancellato. Se `git cat-file -e <commit>^{commit}` fallisce, la verifica è completa. Il commit non deve essere un antenato di `HEAD`: conta il contenuto.
   - Test: `test_changes_since_sees_modified_staged_and_deleted_files`, `test_no_changes_is_an_empty_list`, `test_untracked_source_file_is_a_change`, `test_rename_out_of_src_is_two_changes`, `test_changes_since_unknown_commit_is_none`.
4. **Ingressi della riconciliazione: file del repository, dataset e ambiente.**
   - File e prefissi (`RECONCILE_INPUTS`): `src/`, `config/`, `tests/expected_issue2.json`, `pyproject.toml`, `uv.lock`, `scripts/verifica_chiusura.ps1`, `scripts/chiusura.py`. Gli ultimi due non li legge reconcile: cambiano la verifica stessa, e una verifica cambiata va rifatta per intero.
   - Dataset (`data/eurusd` non è in git): SHA-256 dello SHA-256 di `data/eurusd/manifest.json` e dell'elenco ordinato `(percorso relativo, dimensione, mtime_ns)` dei file sotto `data/eurusd`. L'elenco lo calcola `ingest.stat_fingerprint`, l'helper che `ingest.archive_fingerprint` già usava per l'archivio (stessa uscita di prima). Coglie anche un parquet riscritto senza ingest. Senza manifest l'impronta è `None`, che non coincide mai.
   - Ambiente: `training_cache.library_versions()`, cioè Python e le librerie di addestramento, già nella chiave della cache degli addestramenti (ADR 0014, decisione 3).
   - Guardia: `test_project_paths_are_reconcile_inputs_or_outputs` controlla che ogni costante di percorso di `forex_prediction.paths` sia un ingresso, il dataset o un'uscita (`artifacts/`, `data/cache/`): un percorso nuovo letto dal pacchetto non passa senza una scelta.
   - Prova dell'elenco: Prove, punto 1.
5. **Casi che fanno rifare la verifica completa**, nell'ordine in cui `choose` li controlla; il primo dà il motivo del riepilogo:
   1. opzione `-Completa`: «verifica completa richiesta con -Completa»;
   2. esito registrato assente, illeggibile o di un altro `format`: «nessuna verifica completa registrata»;
   3. commit registrato sconosciuto al repository: «il commit <7 caratteri> della verifica registrata non esiste nel repository»;
   4. impronta del dataset diversa o `None`: «il dataset è cambiato dalla verifica registrata»;
   5. ambiente diverso: «Python o le librerie sono cambiati dalla verifica registrata»;
   6. un ingresso cambiato, anche cancellato: «cambiato un ingresso della riconciliazione: <percorso>», con il primo percorso in ordine alfabetico;
   7. un file cambiato sotto `tests/` che non è un file di test (`conftest.py`, moduli comuni, dati): «cambiato un file dei test che non è un file di test: <percorso>»;
   8. un `conftest.py` fuori da `tests/` o uno dei file della radice `pytest.ini`, `setup.cfg`, `tox.ini`, `.coveragerc` (`TEST_CONFIG_FILES`): «cambiato un file che configura i test: <percorso>». Cambiano raccolta, marcatori o copertura anche dei test lenti che la incrementale non rilancia.

   Altrimenti la verifica è incrementale, con motivo «nessun ingresso della riconciliazione cambiato». Un file di test è `tests/**/test_*.py`. I casi 7 e 8 sono il «caso dubbio» del ticket («Un caso dubbio fa rifare la verifica completa»): un modulo comune, una fixture o la configurazione di pytest può cambiare l'esito di test che non sono cambiati, quindi si rilancia tutto.
   - Nel caso 2 rientra anche un esito registrato senza `artifacts/chiusura/base.coverage`: senza la copertura della completa la incrementale non può tenere valida la copertura del diff (decisione 7). Lo controlla `scegli` prima di leggere il JSON.
   - Import fra i moduli di `tests/`: un file di test che importa un modulo di `tests/` che non è un file di test (i moduli comuni come `synth` o `helper_rule`, `conftest`) rientra nel caso 7, perché quel modulo cambiato fa rifare la verifica completa. Un file di test che importa un altro file di test non si seguirebbe, ma non succede: la guardia `tests/test_no_imports_between_test_modules.py` (ADR 0018) fallisce su ogni import da un modulo `test_*`. Controllo a mano: `rg -n "^\s*(from|import) (tests\b|\.|test_)" tests` non trova niente su `cf9bfd3`.
   - Test del caso 8 e dell'esito senza copertura: `test_changed_test_configuration_file_gives_full` (uno per tipo di file), `test_test_configuration_names_elsewhere_are_not_test_configuration`, `test_scegli_without_the_recorded_coverage_is_full`.
6. **Test di una verifica incrementale.** `uv run pytest -q -m "not slow"`, poi, se ci sono file di test aggiunti o modificati ancora presenti, `uv run pytest -q -m slow <file>` con `--cov-append`. I file di test cancellati non si lanciano. Il codice 5 di pytest (nessun test lento nei file indicati) conta come riuscito. La cache resta spenta (`FOREX_NO_CACHE=1`). Riesaminata da ADR 0024, decisione 3: la cache si accende se coincide con quella registrata.
7. **La copertura del diff resta valida unendo i dati della completa, senza i test cambiati, ai test rilanciati.**
   - La verifica completa lancia pytest con `--cov-context=test`: ogni arco porta il test che l'ha eseguito (`tests/test_x.py::test_nome|run`).
   - La verifica di chiusura imposta `COVERAGE_CORE=ctrace`, solo nel `.ps1`: con Python 3.14 il core predefinito `sysmon` registra contesti dinamici incompleti (avviso `no-sysmon-context`), e togliere contesti incompleti toglierebbe archi sbagliati (Prove, punto 3). Lo sviluppo resta su `sysmon`. Costo: Prove, punti 2 e 5.
   - La verifica incrementale: `chiusura.py copertura` scrive i dati di `base.coverage` senza i contesti dei file di test cambiati o cancellati; `coverage combine --keep` li unisce ai dati dei test appena rilanciati in `artifacts/chiusura/incrementale.coverage`; `coverage xml` e lo stesso `diff-cover … --compare-branch=main --branch-coverage --fail-under=100` di ADR 0022, decisione 4.
   - È valido perché i sorgenti di `src/` sono identici a quelli della completa (decisione 5, caso 6): righe e rami hanno gli stessi numeri. Un test tolto o cambiato non copre più nulla finché non lo si rilancia.
   - Il filtro tiene ogni file misurato della base anche senza archi (`touch_file`), così un file coperto solo da test tolti risulta scoperto invece di sparire dal rapporto. Esce con 1 se la base manca o non ha archi (verifica lanciata senza `--cov-branch`).
   - I dati uniti non si chiamano `.coverage`: i comandi di rapporto di coverage 7.18 uniscono e cancellano da soli ogni `<file dei dati>.*` della cartella, e `.coverage` raccoglierebbe `.coverage.pytest`. `coverage combine` e `coverage xml` usano un rcfile scritto in `artifacts/chiusura/coveragerc` con `source = forex_prediction` e `branch = True`.
   - Test: `test_filter_drops_contexts_of_dropped_files`, `test_filter_drops_every_listed_file`, `test_filter_keeps_everything_without_dropped_files`, `test_filter_keeps_non_test_contexts`, `test_filter_matches_the_whole_file_name_and_escapes_it`, `test_filter_replaces_an_existing_output`, `test_copertura_subcommand_writes_the_filtered_file`, `test_filter_keeps_a_file_left_without_arcs`, `test_filter_refuses_a_missing_base_without_creating_files`, `test_filter_refuses_line_only_data`, `test_copertura_subcommand_reports_a_missing_base_on_stderr`, `test_filter_keeps_the_files_when_every_context_is_dropped`.
8. **Riepilogo e opzione.** La prima riga del riepilogo dice il tipo di verifica e il motivo:
   - `Verifica completa su <7 caratteri><modifiche>: <motivo>`;
   - `Verifica incrementale su <7 caratteri><modifiche> rispetto a <7 caratteri> (verifica completa del <finished>): <motivo>`.

   `<modifiche>` è ` (con modifiche non salvate)` o vuoto. In una incrementale la riga di reconcile è `uv run forex-issue2 reconcile: riusato dalla verifica completa su <7 caratteri>: <riga registrata>`. L'ultima riga è `esito registrato per le verifiche successive` o `esito non registrato: <motivo>` (decisione 2). Lo switch `-Completa` di `scripts/verifica_chiusura.ps1` forza la verifica completa. Il commento di chiusura di un ticket riporta la prima riga del riepilogo (`CLAUDE.md`). La riga della modalità della cache e la riga della cache: ADR 0024, decisione 6. Chi compone le righe: ADR 0025, decisione 3.
9. **La parte 2 del ticket #49 si impila sul branch della parte 1.** Il piano voleva due PR: la parte 1, misurata, in `main` senza chiudere il ticket, e la parte 2 (un solo addestramento nella verifica completa) da `main` aggiornato.
   - Durante l'esecuzione la parte 2 parte dal branch della parte 1: push e merge sono effetti verso l'esterno da confermare con l'utente, e fermarsi a metà per chiederli bloccherebbe il piano.
   - Push, PR e merge delle due parti si chiedono all'utente alla fine.
   - La revisione dell'intero branch con `CODING_STANDARDS.md` si fa una volta sola, alla fine, e copre le due parti.

## Prove

Misure del 2026-12-12, nella radice del repository, da PowerShell. Script di misura: `docs/superpowers/plans/2026-12-12-issue-49-misure.py`, committato prima di ogni misura (ADR 0020, decisione 3); versioni `2196046`…`efb8a4e`: `aperti` richiede l'ordine dell'audit hook di `db8220e`, `contesti` esiste da `efb8a4e`.

1. **Decisione 4, file aperti da reconcile.** `$env:FOREX_NO_CACHE = '1'; uv run python docs/superpowers/plans/2026-12-12-issue-49-misure.py aperti` su `62dfa7b`: il sottocomando installa un audit hook sugli eventi `open` e sui sottoprocessi, lancia `forex-issue2 reconcile` nello stesso processo ed elenca i file aperti sotto la radice, per gruppo. Esito: fasi S0–S28 OK, codice 0, 0 sottoprocessi (uscita in `artifacts/issue49_aperti.txt`; il tempo, 452 s, viene dal report dell'esecuzione, non dall'uscita).
   - `src/`: 17 moduli di `src/forex_prediction/` (`__init__`, `boosting`, `brier`, `candidates`, `candles`, `config_files`, `dataset`, `features`, `logistic`, `mlp`, `outcomes`, `paths`, `sessions`, `trading_calendar`, `training_cache`, `walkforward`, `windows`), 29 file di `src/forex_prediction/__pycache__/` e 15 di `src/forex_prediction/reconcile/__pycache__/` (gli altri moduli si caricano dal bytecode, che Python ricava dai sorgenti).
   - `config/`: i 6 file `calendar_exceptions.csv`, `predictive_models.json`, `session_holidays.csv`, `session_holidays_coverage.csv`, `signal_exclusions.csv`, `volume_specs.csv`.
   - `tests/`: solo `tests/expected_issue2.json`.
   - `data/`: 81 file sotto `data/eurusd/`.
   - `artifacts/`: `artifacts/issue2_report.md`, un'uscita.
   - `.venv/`: 911 file, coperti da `uv.lock` e dall'ambiente.
   - Limite: l'audit hook vede solo le aperture fatte da Python, non quelle delle librerie C (pyarrow, numpy). Le copre l'elenco dei percorsi del pacchetto, che la guardia `test_project_paths_are_reconcile_inputs_or_outputs` confronta con gli ingressi.
2. **Decisione 7, costo dei contesti e del core.** Su `62dfa7b`, cache degli addestramenti accesa (`-m "not slow"` non addestra), ogni comando in un processo da solo con `Measure-Command`, un campione ciascuno:

   | comando | tempo | esito |
   |---|---|---|
   | `uv run pytest -q -m "not slow" --cov=forex_prediction --cov-branch` (core `sysmon`) | 113,5 s | 1142 passati |
   | come sopra con `--cov-context=test` | 106,7 s | 1142 passati |
   | come il primo con `$env:COVERAGE_CORE = 'ctrace'` | 141,1 s | 1142 passati |
   | `ctrace` con `--cov-context=test` | 144,2 s | 1142 passati |

   - La differenza fra i primi due (circa 7%) è rumore: con `sysmon` i contesti non costano. `ctrace` con i contesti costa 1,27 volte `sysmon` sui test veloci.
3. **Decisione 7, contesti per core.** `uv run python docs/superpowers/plans/2026-12-12-issue-49-misure.py contesti tests/test_brier.py` su `efb8a4e`: con `sysmon` 23 test passati, 12 contesti misurati e l'avviso `no-sysmon-context`; con `ctrace` 23 test, 24 contesti, nessun avviso (il contesto vuoto non si conta). Con `sysmon` manca metà dei contesti dei 23 test (12 contro 24).
4. **Decisioni 2, 3, 5 e 7, test sintetici per ramo.** `uv run pytest -q tests/test_chiusura.py` su `b489e6a`: 52 passati. Ogni caso della decisione 5 ha un test che fallisce se il ramo si toglie:

   | caso | test |
   |---|---|
   | 1, `-Completa` | `test_force_gives_full`, `test_scegli_completa_option_forces_full` |
   | 2, esito assente o illeggibile | `test_missing_record_gives_full`, `test_unreadable_record_is_none` |
   | 3, commit sconosciuto | `test_unknown_commit_gives_full`, `test_scegli_with_a_commit_missing_from_the_repository_is_full` |
   | 4, dataset | `test_changed_or_missing_dataset_gives_full`, `test_dataset_fingerprint_sees_manifest_and_files` |
   | 5, ambiente | `test_changed_environment_gives_full`, `test_environment_has_python_and_the_libraries` |
   | 6, ingresso | `test_changed_input_gives_full` (uno per voce di `RECONCILE_INPUTS`), `test_first_changed_input_in_alphabetical_order_is_the_reason`, `test_input_wins_over_test_support_file` |
   | 7, file dei test che non è di test | `test_changed_test_support_file_gives_full`, `test_first_changed_test_support_file_in_alphabetical_order_is_the_reason` |
   | incrementale | `test_only_tests_and_docs_give_incremental`, `test_deleted_test_file_is_dropped_not_run`, `test_test_file_in_a_subfolder_is_a_test_file`, `test_scegli_prints_the_choice_as_json` |

   I test della registrazione (decisione 2), delle modifiche (decisione 3) e del filtro (decisione 7) sono elencati nelle decisioni.
5. **Verifica completa.** `Measure-Command { powershell -File scripts/verifica_chiusura.ps1 *>&1 | Out-File -Encoding utf8 artifacts\issue49_completa_prima.txt }` su `b489e6a`, tree pulito, nessun esito registrato, in un processo da solo: 1308,5 s in tutto, codice 0. Riepilogo:

   ```text
   Verifica completa su b489e6a: nessuna verifica completa registrata
   uv run pytest: 1224 passed in 839.01s (0:13:59); 840,1 s; codice di uscita 0
   uv run forex-issue2 reconcile: 29/29 fasi OK; 462,8 s; codice di uscita 0
   copertura dei rami sulle righe cambiate rispetto a main: Coverage: 100%; codice di uscita 0
   esito registrato per le verifiche successive
   ```

   - È il tempo «prima» della verifica completa per la parte 2 del ticket #49.
   - Costo della copertura sulla completa, indicativo: pytest 840,1 s contro 745,95 s di `uv run pytest -q` senza copertura, lanciato dallo script di `57d79da` (`git show 57d79da:scripts/verifica_chiusura.ps1`); l'uscita di quella corsa è persa e il valore viene dal suo riepilogo. Il rapporto, circa 1,13, comprende insieme copertura, contesti e `ctrace`; un campione ciascuno, su commit con test diversi (il ramo aggiunge `tests/test_chiusura.py`).
6. **Verifica incrementale.** `Measure-Command { powershell -File scripts/verifica_chiusura.ps1 *>&1 | Out-File -Encoding utf8 artifacts\issue49_incrementale.txt }` sul commit che aggiunge questo ADR (tocca solo `docs/` e `CLAUDE.md`), con l'esito registrato del punto 5, in un processo da solo: 154,8 s in tutto, codice 0, contro i 1308,5 s della completa. Riepilogo:

   ```text
   Verifica incrementale su a2cbcb4 rispetto a b489e6a (verifica completa del 2026-12-12T16:14:50): nessun ingresso della riconciliazione cambiato
   uv run pytest -m "not slow": 1195 passed, 29 deselected in 147.11s (0:02:27); 148,1 s; codice di uscita 0
   uv run forex-issue2 reconcile: riusato dalla verifica completa su b489e6a: 29/29 fasi OK; 462,8 s; codice di uscita 0
   copertura dei rami sulle righe cambiate rispetto a main: Coverage: 100%; codice di uscita 0
   esito non registrato: la verifica incrementale non registra
   ```

   - Nessun file di test è cambiato, quindi non gira `pytest -m slow`; quasi tutto il tempo è dei test veloci con `ctrace`.

## Conseguenze

- Dopo una verifica completa registrata, una correzione che tocca solo documenti, script fuori dagli ingressi o file di test senza test lenti si verifica in pochi minuti invece di circa 20 (Prove, punti 5 e 6). Un file di test cambiato con test lenti li rilancia a cache spenta (da ADR 0024, decisione 3, solo se la cache è diversa da quella registrata), quindi riaddestra; un file dei test che non è un file di test o un file che configura i test (decisione 5, casi 7 e 8) o una correzione in `src/` o `config/` rifà la verifica completa.
- La verifica completa costa di più per copertura, contesti e `ctrace` (Prove, punto 5).
- L'esito registrato vive in `artifacts/chiusura/`, fuori da git: un altro checkout o una cartella pulita rifà la verifica completa.
- Un ingresso nuovo di reconcile (un percorso in `forex_prediction.paths`) va aggiunto a `RECONCILE_INPUTS`, o la guardia della decisione 4 fallisce. Un'apertura fuori da `paths` non la vede nessuna guardia: resta al giudizio della revisione.
- La verifica completa resta lunga perché pytest riaddestra i modelli che reconcile ha già addestrato: il secondo addestramento è la parte 2 del ticket #49, tolto da ADR 0024.
