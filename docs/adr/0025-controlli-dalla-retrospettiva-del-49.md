# ADR 0025 — Controlli dalla retrospettiva del #49

Stato: accettata il 2026-12-13, dopo la retrospettiva della sessione dell'issue #49. Il ramo parte da `90d0010`, la fine del #49. Il comportamento di `forex-issue2` non cambia. Decisione 1 rivista lo stesso giorno, dopo il merge della PR #53: la freccia nel piano da obbligatoria diventa facoltativa.

## Contesto

La sessione del #49 è stata eseguita con subagenti, un revisore per task e una revisione finale. Le revisioni hanno preso i difetti prima della fine, ma tre di questi si potevano prendere con un controllo automatico, e due attriti hanno speso tempo dei subagenti.

- **Numero del piano scambiato per numero dell'ADR.** Il piano numerava le sue decisioni D1–D15, e gli ADR 0023 e 0024 le hanno numerate da capo: D12 del piano è diventata ADR 0024, decisione 3. La docstring di `scripts/chiusura.py` citava la decisione 12 dell'ADR 0023, che ne ha nove. Questo e altri rimandi fra codice, ADR e glossario li ha trovati solo la revisione finale (correzione in `2663515`): `tests/test_glossary_references.py` controllava solo il glossario.
- **Riepilogo senza test.** Il riepilogo della verifica di chiusura lo componeva `scripts/verifica_chiusura.ps1`, che non ha test. Al Task 8 la modalità della cache è finita in fondo alla prima riga, fuori dal formato di ADR 0023, decisione 8: l'ha preso il revisore (correzione in `63828c1`).
- **Brief.** `task-brief` stampa `wrote PERCORSO: N lines`; passata a `scripts/sdd_brief.py`, quella riga dava un traceback.
- **Riassunto di Explore.** Il riassunto del contesto per il piano era di circa 49.000 caratteri e si leggeva in due volte.
- **Attese.** Gli implementatori dei Task 5 e 9 aspettavano verifiche di chiusura di 16–22 minuti con cicli di `sleep` scritti a mano, in tre forme diverse.

## Decisioni

1. **Il brief ricorda di citare la destinazione di una decisione, non il suo numero nel piano.** `scripts/sdd_brief.py` mette in testa alle decisioni citate del brief la regola: il codice, i test e gli ADR citano l'ADR e la decisione in cui la decisione del piano finisce, non il numero DN. Quando il numero nell'ADR è già deciso, la voce del piano può dirlo con una freccia, per esempio `- **D12 Prova della cache → ADR 0024, decisione 3.**`, che passa nel brief con il resto della voce.
   - *Alternativa:* freccia obbligatoria, con `sdd_brief.py` che esce con 1 se manca (la prima versione di questa decisione, nella PR #53). Scartata:
     - il rimando sbagliato del #49 puntava a una decisione che non esiste, e lo prende già la decisione 2;
     - la freccia obbliga a numerare gli ADR mentre si scrive il piano, ma durante l'esecuzione le decisioni si fondono, si dividono o cambiano ordine (nel #49 le quindici decisioni del piano sono diventate le nove di ADR 0023 e le sei di ADR 0024), e una freccia rimasta vecchia dà all'implementatore un numero sbagliato come se fosse quello giusto.
   - Test: `test_complete_appends_constraints_and_cited_decisions_only`, `test_decision_without_destination_is_copied_as_it_is`.
2. **I rimandi a un ADR si controllano in tutto il repository.** `tests/test_glossary_references.py` controlla, oltre al glossario, i rimandi di `src/`, `scripts/`, `tests/`, `.githooks/`, `docs/adr/`, `docs/agents/`, `CLAUDE.md` e `CODING_STANDARDS.md` (`REPOSITORY_FILES`): l'ADR esiste e ha le decisioni citate. Restano fuori i due file che citano apposta rimandi rotti (`SYNTHETIC_REFERENCES`): i test sintetici della guardia e le prove di ADR 0017. Le righe con un numero di decisione fuori da un rimando si cercano ancora solo nel glossario: negli ADR «decisione 3» senza ADR rimanda all'ADR stesso.
   - Limite dichiarato: un rimando a una decisione che esiste ma dice altro passa. Resta al revisore, aiutato dalla regola del brief (decisione 1).
   - Test: `test_repository_references_point_to_existing_decisions`, `test_reference_problems_name_the_file`, `test_synthetic_reference_files_exist`.
3. **Il riepilogo della verifica di chiusura lo compone `chiusura.py riepilogo`.** Riesamina la divisione di ADR 0023, decisione 1: anche il testo del riepilogo è logica, e sta in `scripts/chiusura.py`. Il `.ps1` scrive in `artifacts/chiusura/fatti.json` commit, modifiche non salvate, secondi e codici di uscita di ogni controllo, il log della copertura e i dati uniti. `chiusura.py riepilogo --fatti FILE` legge quel file, `scelta.json` e i log della cartella, scrive `riepilogo.txt` e, se la verifica è completa e riuscita, registra l'esito come `registra`. Esce con 1 se un controllo è fallito; il `.ps1` stampa il riepilogo ed esce con lo stesso codice. I secondi hanno una cifra decimale e il punto delle migliaia, come prima (`1.308,5`).
   - Test: `test_full_summary_follows_the_adr_format`, `test_incremental_summary_follows_the_adr_format`, `test_incremental_summary_without_slow_tests_and_with_the_cache_off`, `test_cache_lines_give_one_line_per_problem`, `test_cache_lines_give_the_last_line_of_an_unexpected_error`, `test_coverage_line_without_a_coverage_line_is_the_last_line_of_the_log`, `test_failed`, `test_decimal_writes_seconds_like_powershell_in_italian`, `test_riepilogo_of_a_full_verification_that_passed_records_it`, `test_riepilogo_of_a_failed_full_verification_does_not_record`, `test_riepilogo_of_an_incremental_verification_does_not_record`, `test_riepilogo_reads_json_with_a_bom`.
4. **`sdd_brief.py` accetta la riga di `task-brief`.** Il secondo argomento è il percorso del brief o la riga `wrote PERCORSO: N lines`. Un file che manca dà una riga su stderr e il codice 1.
   - Test: `test_main_accepts_the_line_printed_by_task_brief`, `test_main_reports_a_missing_brief_in_one_line`.
5. **Puntatori per gli agenti.**
   - `CLAUDE.md`: il riassunto di Explore sta sotto le 150 righe e cita solo i passaggi su cui il piano decide; `docs/agents/sdd.md` si legge anche per scrivere il piano, perché ne fissa il formato delle decisioni.
   - `docs/agents/sdd-implementer.md`: un comando che dura minuti parte in background con l'uscita in `artifacts/`, e l'implementatore aspetta la notifica di fine.
   - `docs/agents/sdd.md`: il formato delle voci delle decisioni e la riga di `task-brief` come argomento.

## Prove

1. **Decisione 2.** Sul commit che aggiunge questo ADR, `uv run pytest -q tests/test_glossary_references.py` passa: dopo la correzione `2663515` del #49 i rimandi fuori dal glossario puntano a decisioni che esistono.
   - Il controllo avrebbe preso il rimando del Contesto. Sul file di prima della correzione (`git show cf9bfd3:scripts/chiusura.py > chiusura_cf9.py`), `uv run python -c "import sys; sys.path.insert(0, 'tests'); from test_glossary_references import adr_decisions, problems, references; print(problems(references(open(sys.argv[1], encoding='utf-8').read()), adr_decisions(), 'scripts/chiusura.py'))" chiusura_cf9.py` stampa `['scripts/chiusura.py:24: ADR 0023 non ha la decisione 12']` (commit che aggiunge questo ADR).
2. **Decisione 3.** Il riepilogo nuovo coincide con quello della verifica completa del #49 su `90d0010` (`artifacts/chiusura/riepilogo.txt`). Il controllo, fatto a mano su una copia di `artifacts/chiusura`, lanciava la coda del `.ps1` con i secondi e i codici di quella corsa. Le righe sono uguali, tranne l'ultima: la copia non registra perché il working tree aveva modifiche non salvate. Lo script intero: `powershell -File scripts/verifica_chiusura.ps1` su `88b2633`, il commit che aggiunge questo ADR, esce con 0 in 984,9 s e scrive questo riepilogo:

   ```text
   Verifica completa su 88b2633: cambiato un ingresso della riconciliazione: scripts/chiusura.py
   modalità della cache: FOREX_CACHE_REFRESH=1 per reconcile, cache accesa per pytest
   uv run pytest: 1285 passed in 473.59s (0:07:53); 474,7 s; codice di uscita 0
   uv run forex-issue2 reconcile: 29/29 fasi OK; 494,7 s; codice di uscita 0
   cache: voci scritte da reconcile in questa corsa, lette da pytest senza scritture
   copertura dei rami sulle righe cambiate rispetto a main: Coverage: 100%; codice di uscita 0
   esito registrato per le verifiche successive
   ```

## Conseguenze

- Un rimando a un ADR o a una decisione che non esiste, in qualunque file controllato, non passa più il `pre-push` né la CI.
- Un piano scritto prima di questo ADR resta valido: la freccia nelle decisioni è facoltativa.
- Il formato del riepilogo cambia in `chiusura.py` e nei suoi test; il `.ps1` raccoglie solo i fatti.
