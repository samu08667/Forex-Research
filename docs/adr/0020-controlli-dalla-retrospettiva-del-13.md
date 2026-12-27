# ADR 0020 — Controlli dalla retrospettiva del #13

Stato: accettata il 2026-12-10, dopo la retrospettiva dell'issue #13 (ticket #46). Il ramo parte da `7739e9c`, la fine del #13. Il comportamento di `forex-issue2` non cambia.

## Contesto

La retrospettiva della sessione dell'issue #13 ha trovato tre problemi che nessun controllo prendeva.

- **Quasi-copia non vista dalla guardia.** Nel commit `9c8d538` il modulo `reconcile/economic_test.py` aveva `_iso`, cioè `walkforward.iso_utc` e `tests/synth.py` `iso` con un altro nome dell'argomento. La guardia dell'ADR 0018 mette nella chiave i nomi degli argomenti e la docstring, quindi non vedeva la copia. L'ha trovata il revisore del task.
- **Nomi privati importati da altri moduli.** `account.py` importa `_iso_ms` da `trading_calendar.py` e `training_cache.py` importa `_installed_version` da `walkforward.py`: un helper privato che serve altrove è un'interfaccia senza docstring e senza nome pubblico, e nessun controllo lo segnala.
- **Prove non riproducibili.** Gli implementatori dei Task 4 e 5 del #13 hanno misurato con script temporanei fuori dal repository, e la prima stesura delle Prove dell'ADR 0019 li citava senza comando né commit: l'ha trovato solo la revisione finale. I tempi di reconcile (156 s e 151 s) sono stati misurati mentre girava pytest, e l'ADR li ha dovuti dare come solo indicativi.

La retrospettiva ha proposto anche un limite rigido di 500 righe per i moduli di `reconcile/`. Non si adotta: l'ADR 0010, decisione 5, vuole un limite indicativo («circa 500 righe»), il limite rigido di 600 righe dell'ADR 0011 vale già per tutto `src/`, e una soglia rigida a 500 sarebbe un numero non misurato.

## Decisioni

1. **La guardia sulle funzioni copiate ignora la docstring e i nomi degli argomenti.** `copy_key` in `tests/test_no_duplicate_functions.py` cambia la chiave dell'ADR 0018, decisione 1.
   - Ogni argomento si chiama per la sua posizione nella firma (`a0`, `a1`, …: prima i solo posizionali, poi gli ordinari, `*args`, i solo per parola chiave, `**kwargs`), nella firma e in ogni nome del corpo. L'ordine degli argomenti, i valori predefiniti e le parole chiave delle chiamate (`g(left=x)`) restano nella chiave.
   - La docstring iniziale esce dalla chiave, salvo quando è l'unica istruzione del corpo: due funzioni vuote con docstring diverse non sono una copia.
   - Nome, decoratori e annotazione di ritorno restano fuori, come nell'ADR 0018.
   - La copia che la nuova chiave trova oggi, `brier._utc_ms` e `reconcile/references.ms_utc`, diventa una funzione sola: `brier.utc_ms`, pubblica e con docstring, che `references.py` importa; la usa anche `ECONOMIC_END_MS` (ADR 0019).
   - Test (valori sintetici): `test_copies_with_other_argument_names_are_found`, `test_copies_with_other_docstrings_are_found`, `test_argument_order_still_counts`, `test_other_keyword_names_in_calls_are_not_a_copy`, `test_functions_with_only_a_docstring_keep_it`.
   - Il giudizio sugli helper quasi uguali con corpi diversi resta in `CODING_STANDARDS.md` (ADR 0018, decisione 4).
2. **Nessun modulo importa un nome privato dal pacchetto.** `tests/test_no_private_imports.py` fallisce su ogni `from forex_prediction… import _nome` e su ogni import relativo di un `_nome`, anche dentro una funzione, in `src/`, `tests/` e `scripts/`.
   - Un helper che serve fuori dal suo modulo è pubblico: perde il `_` iniziale e ha una docstring. I nomi di oggi: `trading_calendar._iso_ms` → `iso_ms`, `walkforward._installed_version` → `installed_version`, `trade._life_window` → `life_window` (lo importano i test di `tests/test_trade.py`).
   - Gli helper usati da tutte e due le guardie sul codice (`repository_sources`, `ROOT`, `FOLDERS`) passano in `tests/python_sources.py`, un modulo comune dei test (ADR 0018, decisione 2).
   - Limite dichiarato: la guardia legge gli import, non gli accessi agli attributi (`modulo._nome`) né le stringhe di `monkeypatch.setattr`.
3. **Le misure delle prove si rifanno con un comando e un commit.** `CLAUDE.md`, alla riga sulle soglie e i tempi, aggiunge che i tempi si misurano in un processo da solo e che una prova in un ADR dà il comando e il commit su cui gira; uno script di misura si committa prima di citarlo.

## Prove

Misure del 2026-12-10, nella radice del repository. Script delle varianti: `docs/superpowers/plans/2026-12-10-retro-13-varianti.py`, nello stesso commit di questo ADR; i checkout si ottengono con `git worktree add --detach <cartella> <commit>`.

1. **Decisione 1, varianti della chiave.** `uv run python docs/superpowers/plans/2026-12-10-retro-13-varianti.py <checkout>` stampa i gruppi di copie per quattro chiavi: A quella dell'ADR 0018, B senza docstring, C con gli argomenti per posizione, D con tutte e due le modifiche.

   | checkout | A | B | C | D |
   |---|---|---|---|---|
   | `6811a36` (`main`) | 0 | 1 | 0 | 1 |
   | `7739e9c` (fine del #13) | 0 | 1 | 0 | 1 |
   | `9c8d538` (Task 6 del #13) | 0 | 2 | 0 | 2 |

   - Il gruppo di `6811a36` e `7739e9c` è `brier.py:26 _utc_ms, reconcile/references.py:31 ms_utc`, che differiscono solo nella docstring.
   - Su `9c8d538` il secondo gruppo è `reconcile/economic_test.py:99 _iso, walkforward.py:109 iso_utc` con B, e con D comprende anche `tests/synth.py:48 iso`, che differisce anche nel nome dell'argomento: D è la sola chiave che trova la copia intera.
   - Sul ramo di questo ADR (base `7739e9c` più le modifiche) le quattro chiavi danno 0 gruppi.
2. **Decisione 2, import privati.** La funzione della guardia, lanciata su un checkout di `6811a36` con `uv run python -c "import sys; sys.path.insert(0, 'tests'); from pathlib import Path; from test_no_private_imports import private_imports; root = Path(sys.argv[1]); print(*private_imports((p.relative_to(root).as_posix(), p.read_text(encoding='utf-8')) for f in ('src', 'tests', 'scripts') for p in sorted((root / f).rglob('*.py'))), sep='\n')" <checkout>`, trova tre righe: `account.py:39 … _iso_ms`, `training_cache.py:27 … _installed_version`, `tests/test_trade.py:40 … _life_window` (la riga dell'istruzione `from`, che in `test_trade.py` va a capo). Dopo le rinomine `uv run pytest -q tests/test_no_private_imports.py` passa.
   - Lo spostamento di `repository_sources` in `tests/python_sources.py` si controlla con `uv run python scripts/same_code.py 6811a36 tests/test_no_duplicate_functions.py tests/python_sources.py tests/test_no_duplicate_functions.py` (ADR 0011): uscita 1, con le sole righe `copy_key: diverso` e i cinque test nuovi «solo nel nuovo».
3. **Suite.** Su base `7739e9c` più le modifiche, `uv run pytest -q -m "not slow"`: 1075 passati. La verifica di chiusura con la cache spenta sta nel commento di chiusura del ticket #46.

## Conseguenze

- Una funzione copiata con un altro nome degli argomenti o un'altra docstring non passa più il `pre-push` né la CI; il revisore resta responsabile dei corpi quasi uguali.
- Un helper privato non si importa: o resta nel suo modulo, o diventa pubblico con una docstring.
- `brier`, `trading_calendar`, `walkforward` e `trade` cambiano nel testo: le chiavi della cache degli addestramenti (ADR 0014) che li comprendono cambiano, e il primo reconcile riaddestra.
- La chiave dell'ADR 0018, decisione 1, vale con le modifiche della decisione 1 di questo ADR.
