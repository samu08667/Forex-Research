# ADR 0018 — Guardia sulle funzioni copiate

Stato: accettata il 2026-12-09 (ticket #38). La chiave della decisione 1 è cambiata con l'ADR 0020, decisione 1: docstring e nomi degli argomenti non contano più. Il comportamento di `forex-issue2` non cambia.

## Contesto

La retrospettiva del #36 ha trovato `write_csv` copiato in più moduli di test. Un test guardia, `tests/test_no_imports_between_test_modules.py`, vieta a un modulo di test di importare da un altro `test_*`: chi voleva riusare un helper definito in un modulo di test non poteva importarlo, e lo copiava. La guardia sugli import spingeva quindi verso la copia, e nessun controllo vedeva la copia stessa.

Su `dd77f18` ci sono cinque gruppi di funzioni di primo livello copiate fra moduli: `make`, `fake_reference`, `ticks_of`, `h4` e `sessions`. Il ticket #38 chiede una guardia che li veda e, per i test, indichi dove va l'helper condiviso.

## Decisioni

1. **Una guardia fallisce se due moduli diversi definiscono la stessa funzione di primo livello.** `tests/test_no_duplicate_functions.py` legge ogni `*.py` sotto `src/`, `tests/` e `scripts/` (con le sottocartelle) e confronta le funzioni `def` e `async def` che stanno nel corpo del modulo.
   - **Chiave di confronto**: `ast.dump(node.args)` più l'`ast.dump` di ogni istruzione di `node.body`. Nome, decoratori e annotazione di ritorno restano fuori: la guardia segue la lettera del ticket («stessi argomenti e stesso corpo») e trova la copia anche con un altro nome o un altro decoratore. Una docstring è la prima istruzione del corpo, quindi fa parte della chiave: due funzioni uguali ma con docstring diverse non sono una copia, in linea con «stesso corpo» del ticket.
   - **Perimetro**: solo il primo livello (`tree.body`). Restano fuori i metodi e le funzioni annidate.
   - **Esclusioni**: le funzioni `test_*`; i gruppi le cui copie stanno in un solo file, perché due funzioni uguali nello stesso file sono un rilievo di giudizio, non una copia fra moduli.
   - **Messaggio**: una riga per gruppo, `percorso:riga nome, percorso:riga nome`, con le copie ordinate per percorso e riga e le righe in ordine alfabetico; i percorsi sono relativi alla radice e con `/`. Il testo che precede le righe è `funzione copiata fra moduli (` + `SHARED_HELPER_RULE` + `; in src/ e scripts/ si importa dal modulo che la definisce):`.
   - **Regola comune**: `SHARED_HELPER_RULE` sta in `tests/helper_rule.py`, un modulo comune senza prefisso `test_`, e va importata da tutte le guardie che citano la regola, così i messaggi non possono divergere. Il testo è «un helper usato da più moduli di test sta in un modulo comune senza prefisso `test_` (come tests/trade_paths.py) e da lì si importa».
   - **Varianti provate** (tabella in Prove 1): la chiave A (argomenti e corpo) trova i cinque gruppi del ticket. Con i decoratori (B) si perdono `h4` e `sessions`, che differiscono solo nello `scope` della fixture; con il nome (C) il gruppo `ticks_of` perde `tests/test_dataset.py:9 make`; con l'annotazione di ritorno (D) il risultato è quello di A; il nodo intero (E) somma le perdite di B e C.
   - Il commit che introduce la guardia lascia rosso `test_no_function_is_copied_between_modules`, con i cinque gruppi di Prove 1: li toglie il commit successivo del ticket. Il ramo si pubblica solo alla fine e l'hook `pre-push` gira al push, quindi nessun push avviene con la guardia rossa.
2. **Le copie di oggi si tolgono spostando l'helper in un modulo comune dei test, o importandolo dove esiste già.** Un modulo comune dei test è un modulo di `tests/` senza prefisso `test_`; gli altri moduli lo importano (ADR 0018, decisione 1, `SHARED_HELPER_RULE`). Destinazioni:
   - `make`: si importa da `tests/synth.py`, dove esiste già con lo stesso corpo; `tests/test_brier.py` toglie la propria copia;
   - `QUARTERS_4` e `fake_reference` di boosting e MLP: nuovo `tests/reference_quarters.py`, con il commento «sintetici»; `tests/test_boosting.py` e `tests/test_mlp.py` lo importano. `tests/test_logistic.py` ha un `fake_reference` e un `QUARTERS_4` diversi (5 confini, `QUARTERS_4[:-1]`) e non si tocca;
   - `ticks_of`: nuovo `tests/tick_rows.py`; `tests/test_candles.py` e `tests/test_windows.py` lo importano, e `tests/test_dataset.py` lo importa al posto del proprio `make`, che ne era la copia con un altro nome. Il `ticks_of` di `tests/test_features.py` è diverso (bid = ask) e resta;
   - fixture `h4`: in `tests/conftest.py`, con `scope="session"`, perché le fixture non si importano; le copie di `tests/test_candles.py` e `tests/test_features.py` (la seconda con `scope="module"`) si tolgono;
   - fixture `sessions`: le copie di `tests/test_windows.py` e `tests/test_trading_calendar.py` si tolgono, perché `tests/conftest.py` ne ha già una (a `dd77f18` in `tests/conftest.py:109`) uguale con `scope="session"`;
   - dopo lo spostamento si tolgono gli import e le costanti rimasti senza uso (`ruff check` per gli import; `grep` per le costanti di modulo, come `H4` in `tests/test_candles.py`).
   - Lo spostamento si prova con `scripts/same_code.py` (ADR 0011, decisione 4; ADR 0017, decisione 2): le uniche differenze ammesse sono quelle di Prove 2.
3. **Le due guardie sui moduli di test dicono la stessa regola, e la dicono con una costante.** `tests/test_no_imports_between_test_modules.py` e `tests/test_no_duplicate_functions.py` costruiscono il messaggio d'errore con `SHARED_HELPER_RULE` di `tests/helper_rule.py` (decisione 1), ciascuna con una funzione `failure_message`. Le guardie non possono importare l'una dall'altra, perché sono moduli `test_*` e la prima lo vieta; per questo la regola sta in un modulo comune senza prefisso `test_`.
   - **Messaggio dell'import**: `import da un altro modulo di test (` + `SHARED_HELPER_RULE` + `):` e, a capo, una riga per import nella forma `percorso:riga modulo`, con il percorso relativo alla radice e con `/` (`.as_posix()`). Prima la guardia citava un testo suo («sposta gli helper in un modulo comune, come tests/trade_paths.py») e scriveva i percorsi con il separatore del sistema.
   - **Una funzione per guardia, con lo stesso nome**: `failure_message` ha un corpo diverso nelle due guardie (l'intestazione del messaggio cambia), quindi `tests/test_no_duplicate_functions.py` non la vede come copia.
   - **Prova che il messaggio è quello**: ogni guardia ha un test sul testo completo di `failure_message`, costruito con la costante; il test cade se `failure_message` smette di usare `SHARED_HELPER_RULE`. Un messaggio scritto a mano nell'`assert` resta un rilievo di revisione.
4. **La guardia prende le copie esatte, il giudizio resta a `CODING_STANDARDS.md`.** `tests/test_no_duplicate_functions.py` decide dove il confronto è meccanico: funzioni di primo livello con gli stessi argomenti e lo stesso corpo, fra moduli diversi (decisione 1). `CODING_STANDARDS.md` tiene la regola per ciò che un confronto sull'AST non dice: gli helper quasi uguali (per esempio fra `logistic.py`, `boosting.py` e `mlp.py`), che si importano o si spostano in un modulo comune; una copia quasi uguale è un rilievo Importante, non minore; se le copie differiscono in un valore (per esempio i decimali), si unificano con quel valore come parametro.
   - **Precedente**: `docs/adr/0017-controlli-automatici-dalla-retrospettiva-del-12.md:22` (Decisioni, punto 1) lascia fuori dal controllo automatico una regola di giudizio e la tiene in `CODING_STANDARDS.md`; qui lo stesso confine passa fra copia esatta e copia quasi uguale.

## Prove

Ogni misura è del 2026-12-09, nella radice del repository. Il commit «base» è `dd77f18`, l'ultimo di `main` prima del ticket.

1. **Decisione 1, guardia sulle funzioni copiate** (commit `f7a2ee4`).
   - Varianti della chiave: script del commit `f7a2ee4`, sorgenti di `dd77f18`. Lo script legge `src/`, `tests/` e `scripts/`, quindi anche i file che `f7a2ee4` aggiunge (`tests/test_no_duplicate_functions.py` e `tests/helper_rule.py`, che non contengono funzioni copiate). Misurato con il comando `uv run python <percorso assoluto di docs/superpowers/plans/2026-12-09-issue-38-varianti.py> <worktree>`, lanciato da un worktree di `dd77f18` e da uno di `f7a2ee4`: i due output sono identici e stampano

     | Variante | Gruppi | Cosa trova |
     |---|---|---|
     | A argomenti e corpo | 5 | i cinque gruppi del ticket |
     | B con i decoratori | 3 | perde `h4` e `sessions` |
     | C con il nome | 5 | il gruppo `ticks_of` perde `tests/test_dataset.py:9 make` |
     | D con l'annotazione di ritorno | 5 | come A |
     | E nodo intero | 3 | le perdite di B e di C insieme |

     I cinque gruppi di A sono: `tests/synth.py:137 make, tests/test_brier.py:38 make`; `tests/test_boosting.py:369 fake_reference, tests/test_mlp.py:573 fake_reference`; `tests/test_candles.py:24 ticks_of, tests/test_dataset.py:9 make, tests/test_windows.py:24 ticks_of`; `tests/test_candles.py:167 h4, tests/test_features.py:152 h4`; `tests/test_trading_calendar.py:38 sessions, tests/test_windows.py:164 sessions`.
   - `uv run pytest tests/test_no_duplicate_functions.py -q` sul commit della guardia: 8 test passano e `test_no_function_is_copied_between_modules` fallisce, con un messaggio che elenca esattamente i cinque gruppi di A (le funzioni `test_*` sono escluse, le sorgenti dei test sulle funzioni sono sintetiche).
   - Mutazioni applicate a mano, una alla volta, al file del commit della guardia e annullate prima della successiva; a ciascuna cade il test indicato, oltre a `test_no_function_is_copied_between_modules`:
     - decoratori nella chiave: `test_copies_with_other_names_and_decorators_are_found`;
     - senza il filtro sui file diversi (`len(copies) > 1`): `test_methods_nested_functions_and_one_file_are_ignored`;
     - `ast.walk` al posto di `tree.body`: `test_methods_nested_functions_and_one_file_are_ignored`;
     - senza `node.args` nella chiave: `test_other_defaults_are_not_a_copy`;
     - senza il `sorted(...)` esterno di `copied_functions` (lista al posto di `sorted(...)`): `test_groups_are_sorted_alphabetically`, aggiunto dalla revisione finale con due gruppi in ordine inverso; la mutazione lascia verdi gli altri test del file.

2. **Decisione 2, copie di oggi nei moduli comuni** (commit `e174f2c`; base `dd77f18`, `git merge-base HEAD origin/main`).
   - File del commit (`git show --name-status --format= e174f2c`): nuovi `tests/reference_quarters.py` e `tests/tick_rows.py`; modificati `tests/conftest.py`, `tests/test_boosting.py`, `tests/test_brier.py`, `tests/test_candles.py`, `tests/test_dataset.py`, `tests/test_features.py`, `tests/test_mlp.py`, `tests/test_trading_calendar.py`, `tests/test_windows.py`, questo ADR e `docs/GLOSSARY.md`.
   - Guardia: `uv run pytest tests/test_no_duplicate_functions.py -q` dà 9 passed (prima del commit 8 passed e 1 failed, Prove 1).
   - Test: `uv run pytest -m "not slow" --collect-only -q`, lanciato in un worktree per commit, raccoglie 980 test su `dd77f18` (980/1000, 20 deselezionati), 989 su `f7a2ee4` (989/1009; la guardia aggiunge 9 test) e 989 su `e174f2c` (989/1009): lo spostamento non toglie né aggiunge test; `uv run pytest -m "not slow" -q` dopo lo spostamento: 989 passed, nessuno saltato (il dataset `data/eurusd` c'è). `uv run ruff check .` e `uv run ruff format --check .` passano.
   - Confronto del codice spostato, un file vecchio alla volta: `uv run python scripts/same_code.py dd77f18 OLD NEW...`, con il codice di uscita fra parentesi.

     | Percorsi dopo `dd77f18` | Uscita |
     |---|---|
     | `tests/test_brier.py tests/test_brier.py tests/synth.py` (1) | 11 righe `solo nel nuovo`, una per ogni nome di primo livello di `synth.py` diverso da `make`: `BAR_SCHEMA`, `BOUNDARIES`, `TICK_SCHEMA`, `make_source`, `ms`, `synthetic_choice`, `synthetic_table`, `synthetic_xy`, `world`, `write_bars`, `write_ticks`; `make` non compare, quindi il suo corpo è uguale a quello tolto da `tests/test_brier.py` |
     | `tests/test_boosting.py tests/test_boosting.py tests/reference_quarters.py` (0) | `nessuna differenza` |
     | `tests/test_mlp.py tests/test_mlp.py tests/reference_quarters.py` (0) | `nessuna differenza` |
     | `tests/test_windows.py tests/test_windows.py tests/tick_rows.py` (1) | `primo livello sessions: mancante` (la fixture è in `tests/conftest.py:109` a `dd77f18`) |
     | `tests/test_candles.py tests/test_candles.py tests/tick_rows.py` (1) | `primo livello h4: mancante` (ora in `tests/conftest.py`); `primo livello M15,H4: mancante` e `primo livello M15: solo nel nuovo`, che sono la stessa riga della costante tolta, vedi sotto |
     | `tests/test_dataset.py tests/test_dataset.py tests/tick_rows.py --rename make=ticks_of` (0) | `nessuna differenza` |
     | `tests/test_features.py tests/test_features.py` (1) | `primo livello h4: mancante` |
     | `tests/test_trading_calendar.py tests/test_trading_calendar.py` (1) | `primo livello sessions: mancante` |
     | `tests/conftest.py tests/conftest.py` (1) | `primo livello h4: solo nel nuovo` |

   - Costante tolta: `M15, H4 = 900_000, 14_400_000` di `tests/test_candles.py` diventa `M15 = 900_000`, perché l'unico altro uso di `H4` era la fixture `h4` tolta. `git grep -n '\bH4\b' dd77f18 -- tests/test_candles.py` dà `tests/test_candles.py:16` (la costante) e `tests/test_candles.py:168` (`return build_candles(dev_ticks, H4)`, nella fixture); `grep -n '\bH4\b' tests/test_candles.py` dopo lo spostamento non dà righe. `H4` resta in `tests/test_features.py`, `tests/test_windows.py` e `tests/test_trading_calendar.py`, dove altre righe lo usano (`grep -c '\bH4\b'`: 3, 4 e 2).
   - Import tolti perché senza uso (segnalati da `uv run ruff check .`): `Ticks` in `tests/test_candles.py`, `tests/test_dataset.py` e `tests/test_windows.py`; `numpy` in `tests/test_dataset.py`; `QuarterReport` in `tests/test_boosting.py` e `tests/test_mlp.py`; `date` e `ordinary_sessions` in `tests/test_windows.py`; `date` e `ordinary_sessions` in `tests/test_trading_calendar.py`.

3. **Decisione 3, una regola sola nei messaggi** (commit `2aa82df`; base `dd77f18`).
   - Rosso prima della modifica: aggiunto `test_failure_message_states_the_shared_rule` a `tests/test_no_imports_between_test_modules.py` senza `failure_message`, `uv run pytest tests/test_no_imports_between_test_modules.py -q` dà 1 failed (`NameError: name 'failure_message' is not defined`) e 1 passed.
   - Verde dopo: `uv run pytest tests/test_no_imports_between_test_modules.py tests/test_no_duplicate_functions.py -q` dà 11 passed. I due test `test_failure_message_states_the_shared_rule` (uno per guardia) confrontano il messaggio con il testo costruito da `SHARED_HELPER_RULE`.
   - `uv run ruff check .`, `uv run ruff format --check .` e `uv run pytest tests/test_glossary_references.py -q` passano: il rimando «ADR 0018, decisioni 1 e 3» di «Guardia» trova la decisione 3 in questo ADR.

4. **Decisione 4, giudizio in `CODING_STANDARDS.md`** (commit `01483bc`; base `dd77f18`).
   - La riga sugli helper di `CODING_STANDARDS.md` (sezione Codice) dice che le copie esatte le trova `tests/test_no_duplicate_functions.py` e lascia al revisore gli helper quasi uguali; il testo della regola sugli helper quasi uguali e sul parametro per i valori diversi è quello di prima.
   - `uv run ruff format --check .` e `uv run pytest tests/test_glossary_references.py tests/test_spec_citations.py -q` passano: la citazione dell'ADR 0017 è scritta con il percorso e il numero di riga, senza «riga N», che `tests/test_spec_citations.py` leggerebbe come citazione della specifica.

## Conseguenze

- Una funzione di primo livello copiata fra moduli non passa il `pre-push` né la CI: `test_no_function_is_copied_between_modules` fallisce con una riga per gruppo e la regola di `SHARED_HELPER_RULE`.
- I metodi, le funzioni annidate e i `test_*` restano al revisore, insieme agli helper quasi uguali (decisione 4): la guardia non li vede.
- Chi vuole riusare un helper di un modulo di test lo sposta in un modulo comune senza prefisso `test_` e da lì lo importa; non lo copia e non lo importa da un altro `test_*`.
