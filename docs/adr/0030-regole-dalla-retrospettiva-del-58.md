# ADR 0030 — Regole dalla retrospettiva del #58

Stato: accettata il 2026-12-23, dopo la retrospettiva della sessione dell'issue #58. Il ramo parte da `f3e986c`. Il comportamento di `forex-issue2` non cambia.

## Contesto

La sessione del #58 è stata eseguita con subagenti, un revisore per task e una revisione finale. Le revisioni non hanno trovato cifre sbagliate, ma quattro attriti si ripeterebbero nei ticket #59-#66.

- **Una richiesta persa nel piano.** «What to build» chiedeva il confronto fra i trimestri di validazione. La tabella «Copertura del ticket» elencava solo i criteri di accettazione, quindi la mancanza non si vedeva: l'ha trovata la revisione finale (correzioni in `a0bc458` e `f58f940`).
- **Condizioni che nessun test difendeva.** Nei Task 1 e 2 la copertura era al 100%, ma il revisore ha trovato filtri e rami che si potevano togliere senza far fallire un test (correzioni in `380afff` e `81f7bfc`).
- **Prove di mutazione riscritte ogni volta.** Tre subagenti hanno scritto ciascuno il proprio script, con le prove in fila; uno modificava i file del working tree e poi li ripristinava.
- **Suite veloce in un processo solo** nel comando di sviluppo, mentre hook e CI ne usano quattro (ADR 0029, decisione 4).

## Decisioni

1. **La copertura del ticket comprende «What to build».** La tabella del piano ha una riga per ogni richiesta e per ogni criterio di accettazione; una restrizione è scritta nella riga. Procedura in `docs/agents/sdd.md`.
2. **Ogni condizione nuova ha la sua mutazione rilevata.** `scripts/mutation_check.py` applica ogni mutazione a una copia temporanea dei file, lancia i test indicati, alcune prove insieme, e dice quale test fallisce. L'implementatore ne riporta l'uscita e il revisore la confronta con il diff. Un esito vale solo se gli stessi test passano sulla copia senza mutazioni.
   - È uno strumento che si lancia durante il task: hook, CI e verifica di chiusura restano come sono, come chiede ADR 0029, decisione 3.
   - Limite dichiarato: `data/` non si copia, quindi i test sul dataset risultano saltati. L'elenco delle mutazioni lo scrive chi implementa: una condizione dimenticata resta al revisore.
   - Test (repository sintetico): `tests/test_mutation_check.py`.
3. **La suite veloce di sviluppo gira in quattro processi**, con le opzioni di ADR 0029, decisione 4. Il comando sta in `CLAUDE.md`.
4. **Un commit porta l'attribuzione del modello che ha scritto il codice**, anche se il dispatch ne nomina un altro.

## Prove

Misure su Windows, 16 processori logici, un campione ciascuna, sul commit che aggiunge questo ADR.

1. **Decisione 2.** Sei condizioni del #58, elencate in `docs/superpowers/plans/2026-12-23-retro-58-mutazioni.toml`: tutte rilevate.

   | Comando | Durata |
   | --- | --- |
   | `uv run python scripts/mutation_check.py docs/superpowers/plans/2026-12-23-retro-58-mutazioni.toml --jobs 1` | 57 s |
   | lo stesso con `--jobs 4` (predefinito) | 22 s |

2. **Decisione 3.** `uv run pytest -q -n 4 --dist loadgroup --no-loadscope-reorder -m "not slow"`: 1559 passati in 78 s. Su `ec0231a`, con 1545 test, lo stesso comando durava 59 s e `uv run pytest -m "not slow"`, in un processo solo, circa 170 s.

## Conseguenze

- Il report di un implementatore è più lungo di una riga per condizione; il revisore non riscrive le prove.
- Il tempo risparmiato su un ticket intero non è misurato: si vedrà dal #59.
