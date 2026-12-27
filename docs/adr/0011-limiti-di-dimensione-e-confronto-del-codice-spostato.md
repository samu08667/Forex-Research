# ADR 0011 — Limiti di dimensione del codice e confronto del codice spostato

Stato: accettata il 2026-12-05, dopo la retrospettiva dell'issue #27. Il comportamento di `forex-issue2` non cambia: l'ADR registra controlli e strumenti di sviluppo.

## Contesto

`src/forex_prediction/reconcile.py` è arrivato a 1858 righe senza che nessun controllo lo segnalasse, e l'issue #27 l'ha diviso (ADR 0010). La crescita veniva da una funzione: ogni fase nuova era una closure in più dentro `default_stages`, che al commit `bedf7a9` aveva 396 istruzioni. `ruff` non ha una regola sulla lunghezza di un modulo, ma ha `PLR0915` (troppe istruzioni in una funzione). Il criterio «nessun modulo oltre circa 500 righe» dell'issue #27 e il confronto del codice spostato (`artifacts/issue27_same_code.py`, fuori da git) sono stati verificati a mano, una volta sola.

## Decisioni

1. **Funzioni: `PLR0915` con al massimo 120 istruzioni.** In `pyproject.toml` (`select` e `[tool.ruff.lint.pylint] max-statements = 120`); gira con `ruff check` nell'hook `pre-push` e nella CI. 120 e non il valore predefinito 50: le funzioni di gruppo di reconcile (ADR 0010, decisione 2) arrivano a 107 istruzioni (`model_stages`) e con 50 andrebbero eccezioni a quattro funzioni sane. `C901` (complessità) resta fuori: con la soglia predefinita 10 segnala anche fasi leggibili come `s14` (14).
2. **Moduli di `src/forex_prediction`: al massimo 600 righe.** Test `test_no_source_module_exceeds_the_line_limit` in `tests/test_module_size.py`. 600 e non 500: con 500 `account.py` (551 righe) richiederebbe un'eccezione e `trade.py` (500 righe) bloccherebbe il push alla prima riga aggiunta, così un ticket su altro diventerebbe anche lo split di quel modulo. Il limite ferma la crescita senza freno; quando dividere un modulo lo decide un ticket. Il «circa 500 righe» dell'ADR 0010, decisione 5, resta l'obiettivo per i moduli di reconcile.
3. **I file di test restano fuori dal limite.** ADR e piani citano i file di test come prova (per esempio ADR 0005 e 0006 rimandano a `test_reconcile_writes_predictions` in `tests/test_reconcile.py`, 1399 righe); dividerli romperebbe quelle citazioni. Un file di test lungo non è importato da altro codice. Si divide solo in un ticket che aggiorna anche le citazioni.
4. **Codice spostato senza modifiche: `scripts/same_code.py`.** Confronta l'AST di un file a un commit con il file o la cartella attuale: nomi di primo livello e funzioni annidate (closure), per nome, anche se la funzione esterna ha cambiato nome o modulo. Stampa i nomi mancanti, diversi, duplicati e solo nel nuovo; codice di uscita 0 se non ci sono differenze, 1 altrimenti. Le differenze attese si motivano nella PR. Le funzioni rinominate nel passaggio si confrontano con `--rename vecchio=nuovo` (ripetibile), e il codice vecchio può passare a più file nuovi (percorsi nuovi multipli): ADR 0017, decisione 2.

## Conseguenze

- Una funzione che supera 120 istruzioni o un modulo che supera 600 righe blocca `pre-push` e CI: si divide, o si rialza la soglia aggiornando questo ADR con la motivazione.
- I ticket di solo spostamento (come #27) citano `scripts/same_code.py` come prova invece di uno script usa-e-getta.

## Prove

- `uv run ruff check . --select PLR0915`: nessuna segnalazione sul codice attuale con 120.
- `git show bedf7a9:src/forex_prediction/reconcile.py > old.py; uv run ruff check old.py --select PLR0915`: segnala `default_stages` (396 > 120), cioè il controllo avrebbe fermato la crescita da cui è nata l'issue #27.
- `uv run ruff check . --select PLR0915 --config 'lint.pylint.max-statements=50'`: quattro segnalazioni (`model_stages` 107, `reference_stages` 71, `data_stages` 64, `signal_stages` 61), la motivazione di 120.
- `uv run pytest tests/test_module_size.py`: passa con 600; con `MAX_MODULE_LINES = 500` fallisce su `account.py: 551`.
- `uv run python scripts/same_code.py bedf7a9 src/forex_prediction/reconcile.py src/forex_prediction/reconcile`: `default_stages: diverso` più le sei funzioni di gruppo e `__all__` «solo nel nuovo», lo stesso esito di `artifacts/issue27_same_code.txt`. Con un parametro aggiunto a `s15` in una copia del pacchetto segnala anche `closure s15: diverso`.
