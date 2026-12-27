# ADR 0010 — Riconciliazione divisa in moduli per gruppi di fasi (issue #27)

Stato: accettata il 2026-12-05 (issue #27). Il comportamento di `forex-issue2 reconcile` non cambia: l'ADR registra solo la struttura del codice. Aggiornato dall'ADR 0012: il modulo `replay.py` con la fase S18 e la sua funzione di gruppo `replay_stages`.

## Contesto

`src/forex_prediction/reconcile.py` era arrivato a 1858 righe: S0–S17, i controlli `*_problems`, la pipeline, le tabelle di dettaglio e la riga di comando nello stesso file. L'issue #27 chiede di dividerlo senza cambiare il comportamento (scala S0–S17 OK, `--variants` identico a `main`, import esistenti validi) e lascia la divisione esatta al piano. Le fasi erano closure dentro `default_stages`, e i test sostituiscono alcune funzioni con `monkeypatch.setattr("forex_prediction.reconcile.…")`.

## Decisioni

1. **Pacchetto e moduli.** `reconcile.py` diventa il pacchetto `src/forex_prediction/reconcile/`, un modulo per gruppo di fasi più nucleo e riga di comando:

    | Modulo | Contenuto |
    | --- | --- |
    | `core.py` | `Stage`, `run_stages`, costanti e formattatori comuni (`fmt`, `per_quarter`, `describe_differences`) |
    | `pipeline.py` | `Pipeline` |
    | `data.py` | S0–S4, `first_unordered`, `contiguous_runs` |
    | `signals.py` | S5–S8 |
    | `references.py` | S9–S11, `band_reference_problems` |
    | `models.py` | S12–S14, `logistic_problems`, `boosting_problems`, `mlp_problems` |
    | `trading.py` | S15–S16, `trade_problems`, `account_problems`, `account_counts` |
    | `version.py` | S17, `trend_choice_problems`, `trend_variants`, `variants_report` |
    | `replay.py` | S18, `full_replay`, `replay_differences`, `replay_counts` |
    | `cli.py` | `default_stages`, `format_report`, `build_parser`, `main` |
    | `__main__.py` | `python -m forex_prediction.reconcile` |

    Ogni nome è definito in un solo modulo. `[project.scripts]` (`forex_prediction.reconcile:main`) non cambia.
2. **Funzioni di gruppo.** Ogni modulo di fasi espone `<gruppo>_stages(p, expected, …)` (`data_stages`, `signal_stages`, `reference_stages`, `model_stages`, `trade_stages`, `version_stages`) con le closure delle fasi spostate senza riscriverle; come prima, definiscono le closure senza calcolare nulla. `default_stages` in `cli.py` concatena le sette liste (con `replay_stages`) nell'ordine S0–S18. Una closure si può spostare in un altro modulo solo insieme alla funzione che la definisce: è l'unica forma nuova. Il dettaglio delle fasi resta identico (ADR 0003, decisione 3).
3. **`__init__.py` solo riesporta.** Conserva la docstring originale, importa i nomi che già si importavano da `forex_prediction.reconcile` (`DATASET_DIR`, `Pipeline`, `Stage`, `build_parser`, `main`, `default_stages`, i `*_problems`, `trend_variants`, `per_quarter` e gli altri usati da test e script di analisi) e li elenca in `__all__`; non definisce funzioni né classi. Test: `test_package_reexports_the_names_defined_in_its_modules`.
4. **Monkeypatch sul modulo in cui il nome viene cercato.** Una sostituzione ha effetto solo se punta al modulo che usa il nome: il test di S11 sostituisce `forex_prediction.reconcile.references.band_validation_report`, non `forex_prediction.brier.band_validation_report`. `version_choice`, `boosting` e `mlp` si usano come moduli (`version_choice.trend_choice(...)`), così le sostituzioni dei test sugli attributi del modulo continuano ad avere effetto. `Pipeline` nei moduli di fasi serve solo alle annotazioni e si importa sotto `if TYPE_CHECKING:` da `forex_prediction.reconcile.pipeline`, per evitare import circolari (`pipeline` importa `version`).
5. **Fasi nuove.** Una fase S18… va nel modulo del suo gruppo, oppure in un modulo nuovo con la propria funzione `<gruppo>_stages` aggiunta alla concatenazione di `default_stages`, tenendo ogni modulo sotto circa 500 righe.

## Conseguenze

- Nessun modulo supera circa 500 righe; il più lungo è `trading.py` (415 righe).
- Gli import esistenti (`tests/conftest.py`, `tests/test_paths.py`, `tests/test_reconcile.py`, `tests/test_sessions.py`, `artifacts/analysis/per_quarter.py`, `docs/superpowers/plans/2026-12-03-issue-16-audit-dettaglio.py`) restano validi. L'unico cambio nei test esistenti è il bersaglio del monkeypatch di S11.
- Chi sostituisce una funzione in un test deve puntare al modulo di destinazione, non al pacchetto: `forex_prediction.reconcile.<modulo>.<nome>`.
- La struttura dei moduli non è nel ticket né nella specifica: se un gruppo di fasi cresce oltre il limite, si divide secondo la decisione 5 e si aggiorna questo ADR.

## Prove

Le esegue la verifica finale del ticket; gli esiti si riportano nella PR e nel commento di chiusura, non qui.

- `uv run pytest`, uscita in `artifacts/issue27_pytest.txt`.
- `uv run forex-issue2 reconcile`, S0–S17 OK e codice di uscita 0, uscita in `artifacts/issue27_reconcile.txt`.
- `uv run forex-issue2 reconcile --variants`, confronto di `artifacts/issue27_variants_branch.txt` con `artifacts/issue27_variants_main.txt` (uscita di `main` a `bedf7a9`).
- `artifacts/issue27_same_code.py`: confronto del codice spostato con quello di `main`.
- Prova negativa del monkeypatch di S11 (fase di spostamento di `references.py`): con bersaglio `forex_prediction.brier.band_validation_report` il test fallisce; con `forex_prediction.reconcile.references.band_validation_report` passa.
