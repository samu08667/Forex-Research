# ADR 0022 — Controlli dalla retrospettiva del #44

Stato: accettata il 2026-12-12, dopo la retrospettiva della sessione dell'issue #44. Il ramo parte da `cfa21d1`, la fine del #44 con i due test della Prova 3. Il comportamento di `forex-issue2` non cambia.

## Contesto

La sessione del #44 è stata eseguita con subagenti, un revisore per task e una revisione finale. La retrospettiva ha trovato cinque problemi che nessun controllo prendeva prima della revisione finale.

- **Copie fra un task e l'altro.** Al Task 3 (`fd591d8`) `reconcile/period_replay.py` costruiva `ReplaySources` riempiendo gli stessi campi di `Pipeline.replay_sources`, e `Pipeline.period_expiry_means` ripeteva il corpo di `Pipeline.expiry_means`. Il revisore del task vedeva solo il proprio diff, e la guardia dell'ADR 0018 confronta corpi uguali, non quasi uguali. Le copie le ha trovate la revisione finale (correzione in `8209286`).
- **Rami senza test.** Al Task 6 il ramo «nessuna esclusione ammessa» del rapporto di S27 e S28 non aveva un test, e la revisione finale ha trovato in `gap_scan` un ritorno anticipato che nessun test faceva fallire. La regola di `CODING_STANDARDS.md` c'era, ma si applicava leggendo.
- **Una soglia nel glossario.** Al Task 8 (`eb5dc9e`) la voce «Esclusione per lacuna» diceva «una lacuna di oltre 15 minuti», mentre `docs/agents/domain.md` tiene le soglie solo negli ADR. Il revisore l'ha segnalato come minore.
- **Strumenti dei subagenti riscritti a mano.** Lo script che completa i brief con i Global Constraints e le decisioni citate e i due file di regole per implementatori e revisori sono stati scritti nella cartella di lavoro della sessione e cancellati alla fine. La memoria dell'agente chiedeva di costruire i brief così, ma lo strumento non esisteva.
- **Altri attriti.** Un test sintetico di S28 dipendeva dal fatto che `tests/expected_issue2.json` non avesse ancora la chiave `replay_predictive`, e si è rotto quando il Task 7 l'ha registrata. Gli elenchi di chiamanti dell'ADR 0012 con i numeri di riga si sono spostati con il diff. La riga di `CLAUDE.md` sul tracker non diceva quando leggere `docs/agents/issue-tracker.md`, e il primo comando `gh` della sessione non ha stampato i commenti.

## Decisioni

1. **Un record di `src/` con almeno 8 campi si costruisce in un solo modulo.** `tests/test_single_constructor.py` cerca le classi `NamedTuple` e `@dataclass` di primo livello con almeno `MIN_FIELDS = 8` campi annotati e fallisce se una è chiamata (`R(...)` o `modulo.R(...)`) in più moduli di `src/`.
   - L'eccezione `SignalDecision` resta in `ALLOWED`: il riferimento completo la ricostruisce apposta per confrontarla con `decide_at` (ADR 0012). Un test fallisce se un'eccezione non serve più.
   - La soglia è la più bassa misurata che non aggiunge eccezioni (Prove, punto 1): con 7 campi entrerebbe `Stage`, che ogni modulo di `reconcile/` costruisce per le sue fasi.
   - Limite dichiarato: la guardia non vede i calcoli ripetuti, come i due corpi delle medie a scadenza. Quelli restano al giudizio di `CODING_STANDARDS.md`, e `docs/agents/sdd-reviewer.md` li mette fra i rischi che il revisore di un task controlla sempre fuori dal diff.
2. **Il testo di una voce del glossario non porta quantità.** `tests/test_glossary_quantities.py` cerca un numero seguito da un'unità di tempo, da pip, € o % nel testo di ogni voce (le righe dopo `**termine**` fino alla riga vuota).
   - Passano le quantità che compaiono nel nome di un termine (`Conto da 1.000 €`, `Perdita realizzata oltre 11 €`) e le coppie (termine, quantità) di `ALLOWED`, ciascuna con il motivo: «95%» in «Ricampionamento a blocchi» e in «Criteri economici», «5%» in «Criteri economici». Un test fallisce se un'eccezione non serve più.
3. **Gli strumenti dei subagenti stanno nel repository.** `docs/agents/sdd.md` descrive la procedura per chi coordina. `docs/agents/sdd-implementer.md` e `docs/agents/sdd-reviewer.md` sono le regole che il dispatch indica per percorso. `scripts/sdd_brief.py PIANO BRIEF` aggiunge al brief i Global Constraints del piano e le decisioni della riga `Decisioni:` del task, anche oltre D9, ed esce con 1 se il task cita una decisione che il piano non ha. `CLAUDE.md` rimanda a `docs/agents/sdd.md` dalla riga sui brief dei subagenti.
   - Test (piani sintetici): `tests/test_sdd_brief.py`.
4. **La verifica di chiusura misura la copertura dei rami sulle righe cambiate.** `scripts/verifica_chiusura.ps1` lancia pytest con `--cov=forex_prediction --cov-branch` e poi `diff-cover --compare-branch=main --branch-coverage --fail-under=100`. Esce con 1 anche se una riga cambiata o un ramo cambiato non è eseguito da nessun test, ed elenca le righe nel riepilogo. `pytest-cov` e `diff-cover` entrano nelle dipendenze di sviluppo. Riesaminata da ADR 0024, decisione 2: nella verifica completa conta come esecuzione anche reconcile, misurato con coverage e unito ai dati di pytest.
   - L'hook `pre-push` resta com'è: salta i test lenti, quindi la copertura del diff sarebbe incompleta.
   - La regola di `CODING_STANDARDS.md` sui rami resta per il caso che la copertura non vede: un test che esegue il ramo ma passerebbe anche se lo si togliesse.
5. **Regole di revisione e puntatori.**
   - `CODING_STANDARDS.md`: un test sintetico di una fase costruisce il proprio dizionario dei valori attesi; un elenco di chiamanti in un ADR nomina file e funzioni senza numeri di riga; per ogni funzione nuova che costruisce un record o ripete un calcolo si cerca con `grep` quella esistente; i rimandi alle guardie delle decisioni 1, 2 e 4.
   - `CLAUDE.md`: «Prima di leggere o commentare un ticket con `gh`, leggi `docs/agents/issue-tracker.md`».

## Prove

Misure del 2026-12-12, nella radice del repository. Script: `docs/superpowers/plans/2026-12-12-retro-44-misure.py`, nello stesso commit di questo ADR. Usa le funzioni delle due guardie di questo commit sulle sorgenti di un checkout (`git worktree add --detach <cartella> <commit>`): `uv run python docs/superpowers/plans/2026-12-12-retro-44-misure.py <checkout>`.

1. **Decisione 1, soglia.** Record costruiti in più moduli di `src/`, senza eccezioni:

   | checkout | ≥ 5 campi | ≥ 7 | ≥ 8 | ≥ 10 |
   |---|---|---|---|---|
   | `e0d922f` (`main`, base del #44) | 6 | 2 | 1 | 1 |
   | `fd591d8` (Task 3 del #44) | 8 | 3 | 2 | 2 |
   | `3b1f9c2` (fine del #44) | 7 | 2 | 1 | 1 |

   - Con 8 o 10 campi l'unico record su `e0d922f` e `3b1f9c2` è `SignalDecision`. Su `fd591d8` (e su `eb5dc9e`, prima della correzione `8209286`) si aggiunge `ReplaySources: reconcile/period_replay.py, reconcile/pipeline.py`, la copia del Contesto.
   - Con 7 campi si aggiunge `Stage`. Con 5 si aggiungono `BrokerBars`, `EntryCheck`, `Manifest` e `PipBlocks`, costruiti in due moduli per motivi propri: per esempio `Manifest` lo scrive `ingest` e lo rilegge `dataset`.
2. **Decisione 2, eccezioni.** Sul glossario di `e0d922f`, `fd591d8` e `3b1f9c2` la guardia senza eccezioni trova le tre quantità di `ALLOWED`, e con le eccezioni nessuna. Su `eb5dc9e` (Task 8 del #44) trova anche `GLOSSARY.md:277 Esclusione per lacuna: 15 minuti`.
3. **Decisione 4, copertura.** Sul codice di `3b1f9c2` (fine del #44), con la cache accesa: `uv run pytest -q --cov=forex_prediction --cov-branch --cov-report=xml:artifacts/cov/full.xml` (1141 passati), poi `uv run diff-cover artifacts/cov/full.xml --compare-branch=main --branch-coverage`: 196 righe cambiate su 199 eseguite (98%).
   - Le tre righe scoperte sono in `reconcile/replay.py`: il `ValueError` di `full_replay` per un segnale ammesso fuori dalla validazione, spostato dal #44, e il ramo `except` di `s18`, che dal #44 restituisce `failed_stage`. Sono due rami di errore che nessun test eseguiva. I loro test sono entrati nel #44 (`57d79da`, `tests/test_period_replay.py` e `tests/test_reconcile.py`). Su `cfa21d1`, con la cache spenta, `powershell -File scripts/verifica_chiusura.ps1` di questo commit dà 1145 test passati e copertura del diff al 100%.
   - `--branch-coverage` fa contare come scoperta anche una riga con un ramo preso a metà (`uv run diff-cover --help`). Sul diff del #44 non cambia l'elenco: i rami presi a metà del rapporto stanno fuori dalle righe cambiate.
4. **Suite.** Su base `3b1f9c2` più le modifiche, `uv run pytest -q -m "not slow and not archive and not source"`: 1084 passati; `uv run ruff check .` e `uv run ruff format --check .` puliti. La verifica di chiusura con la cache spenta non è ancora girata su questo ramo.

## Conseguenze

- Un record grande riempito in due moduli e una soglia nel testo di una voce del glossario non passano più il `pre-push` né la CI.
- La verifica di chiusura può fallire anche con pytest e reconcile verdi: le righe senza test si coprono o si tolgono prima di chiudere il ticket.
- Le regole per i subagenti cambiano in un solo posto, `docs/agents/`, e valgono per ogni piano.
- La verifica di chiusura resta lunga (circa 20 minuti a cache spenta): la verifica incrementale e un solo addestramento per corsa sono il ticket #49. Verifica incrementale: ADR 0023; un solo addestramento: ADR 0024.
