# Riproduzione al segnale sui periodi di test (issue #44) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ripetere la riproduzione al segnale (ADR 0012) sul test predittivo e sul test economico, riportare a parte le esclusioni per lacuna che lo storico al segnale ammetterebbe, e controllare tutto in due fasi nuove di `forex-issue2 reconcile`.

**Architecture:** la riproduzione (`replay.py`) resta quella della validazione. Cambia solo la fine della tabella delle finestre, che oggi è fissata a `DEV_END_MS`. I modelli del test predittivo e del test economico conservano un previsore (`QuarterModel`) accanto alle probabilità, così la riproduzione parte dagli stessi oggetti di S22 e S23 senza riaddestrare. Un nuovo modulo `reconcile/period_replay.py` costruisce l'esecuzione completa del periodo, il campione, la ricerca delle esclusioni per lacuna e le fasi S27 e S28. Il nucleo di `full_replay` diventa comune ai due usi.

**Tech Stack:** Python 3, numpy, scikit-learn (modelli già addestrati), pytest, `uv`, `ruff`.

**Spec:** ticket #44 (riportato sotto), specifica madre #1 `docs/primo-esperimento.md`:
- riga 532: «Se troviamo una differenza, ne verifichiamo la causa prima del test finale.»
- riga 298: «Su EUR/USD il test predittivo va dal 1° agosto 2025 al 31 gennaio 2026 inclusi»
- riga 465: «Per il test economico ammettiamo solo i segnali la cui scadenza a quattro ore cade entro l’ultimo tick»
- riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia»

Le altre fonti sono ADR 0012 (riga 110, Conseguenze), ADR 0016, decisioni 2–4, e ADR 0019, decisioni 1–5 e Conseguenze.

## Criteri di accettazione (testo del ticket)

1. «Test predittivo (1° agosto 2025 – 1° febbraio 2026): ricalcolare un campione di segnali con il solo storico fino all'istante di emissione, partendo dai modelli del #12, e confrontare soglie, probabilità dei tre esiti e decisione operativa con quelle della simulazione completa, come in validazione (ADR 0012).»
2. «Test economico (1° febbraio – 28 luglio 2026): stesso confronto con i modelli riaddestrati al 1° febbraio 2026 del #13.»
3. «Riportare a parte, per ciascun periodo, i segnali esclusi da `bars_ending_in_gap` che lo storico al segnale avrebbe ammesso. Un caso nuovo non entra nell'elenco senza una decisione registrata in un ADR.»
4. «Ogni differenza trovata ha la causa verificata e documentata; il resoconto finale dell'esperimento è definitivo solo dopo la chiusura di questo ticket.»
5. «I conteggi della riproduzione stanno in `tests/expected_issue2.json` e `uv run forex-issue2 reconcile` li controlla in una fase propria.»

| Criterio | Task |
|---|---|
| 1 | 1, 2, 3 (codice), 7 (dati) |
| 2 | 1, 2, 4 (codice), 7 (dati) |
| 3 | 5 (codice), 7 (dati) |
| 4 | 7 (cause), 8 (documentazione) |
| 5 | 6 (fasi), 7 (valori attesi) |

## Termini del glossario

**Pertinenti** (`docs/GLOSSARY.md`): Storico al segnale, Decisione al segnale, Riproduzione al segnale, Discrepanza della riproduzione, Discrepanza accettata, Barre vuote in entrambe le fonti, Esclusione per calendario, Test predittivo, Modelli del test predittivo, Test economico, Modelli del test economico, Candidato (della classifica), Riconciliazione, Dettaglio della fase, Cache degli addestramenti, Test lento, Guardia, Nome privato, Modulo comune dei test, Rimando a una decisione.

**Da aggiungere** (Task 8):
- **Esclusione per lacuna**: un candidato escluso per `PRICES_M15` perché la candela M15 che chiude al segnale finisce in una lacuna di oltre 15 minuti (`bars_ending_in_gap`). Lo si sa solo dal tick successivo al segnale.
- **Riferimento completo del periodo**: l'esecuzione completa con cui si confronta la riproduzione su un periodo di test.

**Da aggiornare** (Task 8): Riproduzione al segnale, Discrepanza accettata, Modelli del test predittivo, Modelli del test economico e Riconciliazione (S0–S28) ricevono il rimando ad ADR 0021.

## ADR

- **Pertinenti:**
  - 0012: tutte le decisioni, in particolare la 3 (storico), la 5 (esecuzione completa), la 6 (uguaglianza), la 7 (campione), la 8 (discrepanze, elenco chiuso) e la 10 (fase). Più le Conseguenze, riga 110.
  - 0016: decisioni 2, 3 e 4.
  - 0019: decisioni 1, 2, 3, 4 e 5, più le Conseguenze.
  - 0007: decisione 6 (media a scadenza).
  - 0010: decisioni 2, 4 e 5 (moduli di fasi).
  - 0011: decisioni 1 e 2 (limiti).
  - 0013: citazioni della specifica.
  - 0014: decisioni 7 e 8.
  - 0017: decisione 3 (`ISSUES`).
  - 0020: decisioni 2 e 3.
- **Da scrivere:** 0021, «Riproduzione al segnale sui periodi di test», con le decisioni D1–D9 qui sotto, i risultati e le prove (Task 8).
- **Da aggiornare** (Task 8):
  - 0012, Conseguenze, riga 110: rimando ad ADR 0021.
  - 0019, Conseguenze: la riproduzione sui periodi di test è eseguita, ADR 0021.

## Decisioni che il piano fissa (confermate in revisione il 2026-12-11)

ADR 0012 e il ticket non le fissano. La specifica non dà conteggi contro cui provare varianti, quindi sono scelte motivate, come le decisioni di ADR 0012. Ciascuna diventa una decisione di ADR 0021.

- **D1 Modelli.** «Partendo dai modelli del #12» e «riaddestrati al 1° febbraio 2026 del #13» indicano gli oggetti addestrati da `fit_predictive_model`, quelli di `Pipeline.predictive_test.fits` (S22) e di `Pipeline.economic_fits` (S23). Non c'è un nuovo addestramento né la cache.
  - `PredictiveFit` riceve un campo `model: QuarterModel`, valido in `[boundaries[0], boundaries[1])`, costruito con i previsori di `candidate_models.py`, che diventano pubblici.
  - Per la MLP il previsore usa `snapshots[epochs]`.
- **D2 Modelli riprodotti.**
  - Test predittivo: i sei modelli di `config/predictive_models.json`, con le chiavi di `ModelSpec.key`, cioè tutti i modelli del test predittivo.
  - Test economico: i tre candidati, chiavi `logistic`, `boosting` e `mlp`, gli unici riaddestrati.
  - Un modello con trend non ha voce in un segnale senza trend, come in ADR 0012, decisione 2.
  - *Alternativa:* sul test predittivo i cinque della validazione, senza `logistic trend`.
- **D3 Fine della tabella delle finestre.** `ReplaySources` riceve `end_ms`, la fine della `Pipeline` del periodo. `decide_at` lo passa a `build_window_table` al posto di `DEV_END_MS`.
  - Con `DEV_END_MS`, `grid_windows` non genera finestre dopo lo sviluppo, quindi sui segnali del test `n_expected` risulterebbe troppo basso.
  - La validazione resta con `DEV_END_MS`, quindi S18 non cambia.
  - `end_ms` è un confine di periodo fissato, non un dato successivo al segnale.
- **D4 Media a scadenza e decisione operativa.**
  - Sul test economico la media è `Pipeline.economic_expiry_means`, a `TEST_END_MS` (ADR 0019, decisione 4).
  - Il test predittivo (#12) non ha una simulazione. La «decisione operativa» completa si calcola con le stesse funzioni di produzione, cioè `signal_choices`, `trade_life` e `account_decision`, a posizione libera con 1.000 € come in S18. La media è quella a `DEV_END_MS`, sui dati della `Pipeline` predittiva (`Pipeline.predictive_expiry_means`), un confine per periodo come ADR 0007, decisione 6.
  - Le due medie le calcola una sola funzione, `period_expiry_means(test, boundary_ms)`.
  - *Alternativa:* sul test predittivo confrontare solo soglie, feature e probabilità, senza scelta né ingresso. Il ticket però chiede la decisione operativa anche lì.
- **D5 Riferimento completo del periodo** (`period_full_replay`).
  - Motivi, barriere, soglie e feature vengono dalla `Pipeline` del periodo.
  - Le probabilità sono quelle di `fit.probabilities` al segnale, cioè le stesse del Brier di S22 e della simulazione di S24.
  - La scelta usa `signal_choices` con la media di D4.
  - L'ingresso usa `trade_life`, calcolata per quel segnale sui tick completi, e `account_decision` con 1.000 €.
  - Un segnale ammesso senza previsione in un fit dà `ValueError` con chiave e istante, non un salto silenzioso (ADR 0019, decisione 3). Sui dati reali gli indeterminati sono 0 in entrambi i periodi.
  - Il calcolo di scelta, ingresso e `SignalDecision` è comune con `full_replay` (`reference_replay`): niente copie (ADR 0018, CODING_STANDARDS).
- **D6 Campione e uguaglianza.**
  - Il campione è `replay_sample` con `boundaries = TEST_BOUNDARIES` per il test predittivo e `ECONOMIC_BOUNDARIES` per il test economico. Ogni periodo è un solo «trimestre», perché ha un solo modello per chiave. Le sei categorie e le scelte di ADR 0012, decisione 7, restano come sono.
  - Sul test economico `documented_gap` può essere vuota, perché S23 conta 0 esclusioni per calendario e 0 per M15.
  - L'uguaglianza segue ADR 0012, decisione 6 (`replay_differences`, `PROBABILITY_TOLERANCE`).
  - *Alternativa:* sotto-confini trimestrali solo per il campione, che darebbero più istanti per categoria.
- **D7 Esclusioni per lacuna** (criterio 3).
  - Si esaminano **tutti** i candidati del periodo, non solo il campione, la cui candela M15 che chiude al segnale ha `bars_ending_in_gap` vero sui tick completi.
  - Per ciascuno si calcola la decisione al segnale (`history_before`, `decide_at`). Si elencano quelli con motivi 0 nella riproduzione.
  - L'elenco è chiuso, come `replay.accepted`: ogni periodo ha `gap_admitted` in `expected_issue2.json`, e all'inizio è vuoto.
  - Un caso osservato e non elencato fa fallire la fase. Prima di aggiungerlo all'elenco ci si ferma e si chiede all'utente, poi lo si registra in ADR 0021 (ADR 0012, decisione 8).
  - Un candidato escluso anche per calendario o H4 non compare, perché la riproduzione non lo ammette.
- **D8 Fasi S27 e S28.**
  - Stanno nel modulo nuovo `reconcile/period_replay.py`, con `period_replay_stages(p, expected)` dopo `economic_test_stages` in `default_stages` (ADR 0010, decisione 5).
  - S27 copre il test predittivo, S28 il test economico.
  - Le chiavi attese sono `replay_predictive` e `replay_economic`, entrambe con `accepted`, `gap_admitted` e `counts`. `counts` ha la forma di `replay.counts` più `gap_scanned`, il numero di candidati esaminati da D7.
  - Una fase è OK solo se le discrepanze osservate coincidono con `accepted`, i casi di lacuna con `gap_admitted` e i conteggi con `counts`.
  - I conteggi si registrano dalla prima esecuzione, dopo aver classificato le cause (ADR 0012, decisione 10). `ISSUES` riceve 44.
- **D9 Discrepanze.** Le cause e le reazioni sono quelle di ADR 0012, decisione 8:
  - errore della riproduzione: si corregge, con un test;
  - scarto entro la tolleranza: non è una discrepanza;
  - regola dell'esecuzione completa che usa dati successivi al segnale: **ci si ferma e si riporta all'utente**, senza cambiare codice di produzione né `config/` prima della sua decisione.

  ADR 0021 documenta ogni causa verificata (criterio 4).

**Fuori dal ticket:** la catena di posizioni nella riproduzione (sempre posizione libera, ADR 0012, decisione 4) e nuove eccezioni di calendario (CLAUDE.md: fermarsi e chiedere).

## Global Constraints

- Chi rivede applica `CODING_STANDARDS.md`. Il revisore dei task che scrivono ADR o glossario usa lo stesso modello della revisione finale.
- Gli identificatori sono in inglese, docstring e commenti in italiano.
- I valori attesi stanno solo in `tests/expected_issue2.json`. Un test sintetico lo dice in un commento.
- Ogni modulo di `src/forex_prediction` resta sotto 600 righe (`tests/test_module_size.py`) e ogni modulo di `reconcile/` sotto circa 500 (ADR 0010, decisione 5). Una funzione ha al più 120 istruzioni (ADR 0011, decisione 1).
- Nessun nome privato importato da un altro modulo (ADR 0020, decisione 2) e nessuna funzione copiata (ADR 0018, ADR 0020, decisione 1).
- Una citazione della specifica nel codice ha la forma `riga N: «…»` (ADR 0013).
- Un test che addestra sul dataset è marcato `slow`, e anche `archive` se legge l'archivio (ADR 0014, decisione 7).
- Una prova in un ADR dà il comando e il commit. Lo script di misura si committa prima di citarlo (ADR 0020, decisione 3).
- Davanti a una discrepanza non classificabile come errore della riproduzione, o a un'eccezione di calendario nuova, ci si ferma e si chiede all'utente (D9, CLAUDE.md).
- Durante lo sviluppo si lancia `uv run pytest -m "not slow"`. Prima di chiudere, `powershell -File scripts/verifica_chiusura.ps1` con la cache spenta.
- Prima di ogni commit `uv run ruff format` e `uv run ruff check`. L'hook controlla anche i blocchi di codice dei `.md`.

## Review Focus

1. **Segnali dei primi giorni di un periodo:** la loro storia di 35 giorni attraversa il confine. La riproduzione deve avere le finestre dopo `DEV_END_MS` e quindi le stesse `n_expected` della `Pipeline` del periodo. Test: `test_decide_at_builds_windows_up_to_the_end_of_the_sources` (Task 2).
2. **Segnale ammesso senza previsione in un fit:** deve dare `ValueError` con chiave e istante, non un modello senza voce. Test: `test_period_full_replay_rejects_an_admitted_signal_without_prediction` (Task 3).
3. **Periodo senza lacune documentate** (test economico): la categoria `documented_gap` ha 0 istanti e la fase resta OK. Test: `test_period_stage_passes_with_an_empty_category` (Task 6).
4. **Modello con trend a trend sospeso:** non ha voce né nella riproduzione né nel riferimento, quindi niente discrepanza. Test: `test_period_full_replay_skips_a_trend_model_without_trend` (Task 3).
5. **Lacuna su un candidato escluso anche per calendario:** non entra fra le esclusioni per lacuna ammesse. Test: `test_gap_scan_ignores_a_candidate_the_history_also_excludes` (Task 5).

## File

- Modify: `src/forex_prediction/candidate_models.py` (previsori pubblici)
- Modify: `src/forex_prediction/predictive_test.py` (`PredictiveFit.model`)
- Modify: `src/forex_prediction/replay.py` (`ReplaySources.end_ms`, `decide_at`)
- Modify: `src/forex_prediction/reconcile/replay.py` (`reference_replay` comune, `full_replay` che lo usa)
- Create: `src/forex_prediction/reconcile/period_replay.py` (riferimento completo del periodo, sorgenti, campione, ricerca delle lacune, S27 e S28)
- Modify: `src/forex_prediction/reconcile/pipeline.py` (`replay_sources` con `end_ms`, `period_expiry_means`, `predictive_expiry_means`, `predictive_replay`, `economic_replay`)
- Modify: `src/forex_prediction/reconcile/cli.py` (`default_stages`, `ISSUES`)
- Modify: `tests/expected_issue2.json` (`replay_predictive`, `replay_economic`)
- Create: `tests/test_period_replay.py`, `tests/test_reconcile_period_replay.py`
- Modify: `tests/test_predictive_test.py`, `tests/test_replay.py`, `tests/test_economic_test.py`, `tests/test_reconcile_economic_test.py`, `tests/test_reconcile.py` (costruttori e fasi finte)
- Create: `docs/superpowers/plans/2026-12-11-issue-44-misure.py`, `docs/adr/0021-riproduzione-sui-periodi-di-test.md`
- Modify: `docs/GLOSSARY.md`, `docs/adr/0012-riproduzione-al-segnale.md`, `docs/adr/0019-test-economico-indipendente.md`, `docs/analisi-dati-test-2026-12-11.md`

---

### Task 1: i modelli dei periodi di test conservano il previsore

Criteri 1 e 2: «partendo dai modelli del #12» e «con i modelli riaddestrati al 1° febbraio 2026 del #13».
Glossario: Modelli del test predittivo, Modelli del test economico, Cache degli addestramenti, Nome privato. ADR: 0012, decisione 1; 0016, decisione 4; 0019, decisione 2; 0014, decisione 8; 0020, decisione 2.
Decisioni: D1.

**Files:**
- Modify: `src/forex_prediction/candidate_models.py:48-58` (i tre previsori diventano pubblici, con docstring)
- Modify: `src/forex_prediction/predictive_test.py:155-192`
- Test: `tests/test_predictive_test.py`, e i costruttori di `PredictiveFit` in `tests/test_economic_test.py:182` e `tests/test_reconcile_economic_test.py:51`

**Interfaces:**
- Produces:
  - `logistic_predictor(quarter: QuarterFit) -> Callable[[np.ndarray], np.ndarray]`
  - `boosting_predictor(quarter: BoostingQuarter, n_estimators: int) -> Callable[[np.ndarray], np.ndarray]`
  - `mlp_predictor(quarter: MLPQuarter, epochs: int) -> Callable[[np.ndarray], np.ndarray]`
  - `PredictiveFit(spec, training, signal_ms, labels, probabilities, model: QuarterModel)`, con `model.quarter_start_ms == boundaries[0]`, `model.quarter_end_ms == boundaries[1]`, `model.family == spec.family` e `model.version == spec.version`.
- Consumes: `QuarterModel`, `model_at` di `candidate_models.py`. `candidate_models.py` non deve importare `predictive_test.py`: controllare che non nasca un import circolare.

- [ ] **Step 1: Write the failing tests** in `tests/test_predictive_test.py`, sui dati sintetici esistenti (`spec`, `FIT_BOUNDARIES`, il parametro `model` dei test di `fit_predictive_model`):

```python
def test_fit_keeps_a_model_that_reproduces_its_probabilities(model):
    # dati sintetici: il previsore conservato ridà le probabilità del fit sulle righe dei segnali previsti
    features, outcomes = ...  # i dati sintetici dei test di fit_predictive_model esistenti
    fit = fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)
    rows = np.searchsorted(features.signal_ms, fit.signal_ms)
    X = feature_matrix(features, model.version)[rows]
    np.testing.assert_allclose(fit.model.predict(X), fit.probabilities, rtol=0, atol=PROBABILITY_TOLERANCE)
    assert (fit.model.family, fit.model.version) == (model.family, model.version)


def test_fit_model_covers_only_the_test_period(model):
    fit = fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)
    assert model_at([fit.model], FIT_BOUNDARIES[0]) is fit.model
    with pytest.raises(ValueError):
        model_at([fit.model], FIT_BOUNDARIES[1])
```

L'implementatore completa `features, outcomes` con il costruttore sintetico già usato da `test_fit_predictive_model_trains_only_on_outcomes_known_before_the_boundary`. Le righe di `X` si trovano come nei test esistenti. Se `features.signal_ms` non è il nome giusto, usare quello di `FeatureTable`.

- [ ] **Step 2: Run** `uv run pytest tests/test_predictive_test.py -k "keeps_a_model or covers_only" -v`. Expected: FAIL con `AttributeError: 'PredictiveFit' object has no attribute 'model'`.
- [ ] **Step 3: Implement.** Rinominare i tre previsori senza `_` e aggiornare `_predictors`. In `fit_predictive_model`, costruire `QuarterModel(spec.family, spec.version, start_ms, end_ms, predict)` con:
  - logistica: `logistic_predictor(quarter)`;
  - boosting: `boosting_predictor(quarter, parameters["n_estimators"])`;
  - MLP: `mlp_predictor(quarter, parameters["epochs"])`, dopo `advance_to`.

  Aggiungere il campo `model` all'ultimo posto di `PredictiveFit` e aggiornare i costruttori nei test (`grep -rn "PredictiveFit(" src tests`). Nei test un `QuarterModel` finto con `predict=lambda X: ...` basta.
- [ ] **Step 4: Run** `uv run pytest tests/test_predictive_test.py tests/test_economic_test.py tests/test_reconcile_economic_test.py tests/test_candidate_models.py -m "not slow" -v`, poi `uv run pytest -m "not slow"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: i modelli dei periodi di test conservano il previsore (issue #44)`.

### Task 2: la decisione al segnale costruisce le finestre fino alla fine del periodo

Criteri 1 e 2: «ricalcolare un campione di segnali con il solo storico fino all'istante di emissione».
Glossario: Storico al segnale, Decisione al segnale. ADR: 0012, decisione 3; 0016, decisione 2; 0019, decisione 1.
Decisioni: D3.

**Files:**
- Modify: `src/forex_prediction/replay.py:80-104` (`ReplaySources`) e `:154` (`decide_at`)
- Modify: `src/forex_prediction/reconcile/pipeline.py:287-303` (`replay_sources` passa `end_ms=self.end_ms`)
- Test: `tests/test_replay.py`

**Interfaces:**
- Produces: `ReplaySources(..., models, expiry_means, end_ms: int)`, un campo obbligatorio in fondo. `decide_at` usa `src.end_ms` in `build_window_table`.
- Consumes: niente di nuovo.

- [ ] **Step 1: Write the failing test** in `tests/test_replay.py`, sintetico, con i costruttori di `synth`:

```python
def test_decide_at_builds_windows_up_to_the_end_of_the_sources():
    # dati sintetici: una sessione che continua dopo DEV_END_MS, un segnale 2 giorni dopo DEV_END_MS
    # con end_ms = DEV_END_MS la tabella non ha le finestre del segnale; con la fine del periodo sì
    t = DEV_END_MS + 2 * DAY_MS + ...  # una chiusura M15 dentro la sessione sintetica
    early = decide_at(sources_with(end_ms=DEV_END_MS), history, broker, t)
    late = decide_at(sources_with(end_ms=TEST_END_MS), history, broker, t)
    table = build_window_table(history, c15, broker, sessions, exceptions, TEST_END_MS)
    assert late.n_expected == expected_windows(table, t)  # stesso calcolo della Pipeline con end_ms = TEST_END_MS
    assert late.n_expected != early.n_expected
```

`sources_with`, `history`, `broker`, `c15` ed `expected_windows` sono helper locali del test, costruiti con `synth`. Il valore atteso viene dalla `build_window_table` di produzione, chiamata con la stessa fine. Il test deve fallire se `decide_at` ignora `src.end_ms`: questo lo garantisce l'ultima asserzione.
- [ ] **Step 2: Run** `uv run pytest tests/test_replay.py -k end_of_the_sources -v`. Expected: FAIL con `TypeError` (campo `end_ms` sconosciuto).
- [ ] **Step 3: Implement** il campo e il suo uso, e la `Pipeline` che passa `self.end_ms`. Aggiornare `grep -rn "ReplaySources(" src tests`.
- [ ] **Step 4: Run** `uv run pytest tests/test_replay.py -m "not slow" -v`, poi `uv run pytest -m "not slow"`. Expected: PASS. S18 non cambia: lo prova il Task 7 con `test_s18_passes_with_the_expected_values` (archive, slow).
- [ ] **Step 5: Commit** `fix: la decisione al segnale usa la fine del periodo delle sorgenti (issue #44)`.

### Task 3: riferimento completo e riproduzione del test predittivo

Criterio 1: «confrontare soglie, probabilità dei tre esiti e decisione operativa con quelle della simulazione completa, come in validazione (ADR 0012)».
Glossario: Riproduzione al segnale, Discrepanza della riproduzione, Test predittivo, Modelli del test predittivo, Candidato (della classifica), Nome privato. ADR: 0012, decisioni 2, 4, 5, 6 e 7; 0016, decisioni 2 e 3; 0007, decisione 6; 0019, decisione 3; 0018; 0020, decisione 2.
Decisioni: D2, D4, D5, D6.

**Files:**
- Modify: `src/forex_prediction/reconcile/replay.py:42-112`. Il nucleo comune è `reference_replay`, e `full_replay` costruisce i suoi argomenti e lo chiama.
- Create: `src/forex_prediction/reconcile/period_replay.py`
- Modify: `src/forex_prediction/reconcile/pipeline.py`. `period_expiry_means` sostituisce il corpo di `economic_expiry_means`, e si aggiungono `predictive_expiry_means` e `predictive_replay`.
- Test: `tests/test_period_replay.py`

**Interfaces:**
- Produces (in `reconcile/replay.py`):
  - `class ReferenceModel(NamedTuple)`: `version: str`, `signal_ms: np.ndarray`, `probabilities: np.ndarray`, `mean: ExpiryMean`.
  - `reference_replay(p: Pipeline, row: int, k: int, models: dict[str, ReferenceModel], life: Callable[[Direction], TradeLife]) -> SignalReplay`. `p` dà ticks, barriere, soglie, feature e `volume_specs`. `row` è la riga di `p.barriers` e `k` quella di `p.cands`. Un modello senza il segnale in `signal_ms` non ha voce.
- Produces (in `reconcile/period_replay.py`):
  - `period_full_replay(test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean], signal_ms: int) -> SignalReplay`. Ha le stesse forme di `full_replay` per fuori griglia ed esclusi. Dà `ValueError(f"{fmt(t)}: {key} senza previsione per un segnale ammesso")` quando un fit di versione base, o di versione trend con trend al segnale, non ha il segnale.
  - `period_sources(test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean]) -> ReplaySources`, con `models={key: [fit.model]}`, `expiry_means={key: [means[fit.spec.version]]}` ed `end_ms=test.end_ms`.
  - `class PeriodReplay(NamedTuple)`: `sample: dict[str, np.ndarray]`, `pairs: list[tuple[SignalReplay, SignalReplay]]`, `gaps: GapScan`.
  - `class GapScan(NamedTuple)`: `scanned: int`, `admitted: list[int]`, gli istanti in ordine crescente. Fino al Task 5 `period_replay` mette `GapScan(0, [])`.
  - `period_replay(test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean], boundaries: list[int]) -> PeriodReplay`.
- Produces (in `Pipeline`):
  - `period_expiry_means(test: Pipeline, boundary_ms: int) -> dict[str, ExpiryMean]`, funzione di modulo in `pipeline.py`.
  - `predictive_expiry_means`, a `DEV_END_MS` su `self.predictive`.
  - `predictive_replay: PeriodReplay`, con `self.predictive_test.fits`, `predictive_expiry_means` e `TEST_BOUNDARIES`.
- Consumes: `PredictiveFit.model` (Task 1), `ReplaySources.end_ms` (Task 2), `replay_sample`, `sample_instants`, `replay_signal`, `trade_life`, `rollover_instants`, `account_decision`, `signal_choices`.

- [ ] **Step 1: Write the failing tests** in `tests/test_period_replay.py`. Quelli sintetici usano una `Pipeline` finta (sottoclasse con `cached_property` sostituite, o `SimpleNamespace`, come in `tests/test_reconcile_predictive.py`) e fit finti con `QuarterModel(predict=...)`:

```python
def test_period_full_replay_uses_the_fit_probabilities_and_the_period_mean():
    # dati sintetici: un segnale ammesso, un fit "logistic" con probabilità note, media nota
    full = period_full_replay(fake, {"logistic": fit}, {"base": mean}, t)
    np.testing.assert_array_equal(full.decision.probabilities["logistic"], fit.probabilities[0])
    c, long_ev, short_ev = signal_choices(one_barrier, fit.probabilities[:1], mean)
    assert full.decision.choice["logistic"] == int(c[0])


def test_period_full_replay_rejects_an_admitted_signal_without_prediction():
    with pytest.raises(ValueError, match="logistic senza previsione"):
        period_full_replay(fake, {"logistic": fit_without_t}, {"base": mean}, t)


def test_period_full_replay_skips_a_trend_model_without_trend():
    # dati sintetici: trend sospeso al segnale (trend_usable falso), fit "boosting trend" senza il segnale
    full = period_full_replay(fake_without_trend, {"boosting trend": fit_without_t}, {"trend": mean}, t)
    assert "boosting trend" not in full.decision.choice


def test_period_sources_hold_one_model_per_key_and_the_period_end():
    src = period_sources(fake, fits, means)
    assert {k: len(v) for k, v in src.models.items()} == {k: 1 for k in fits}
    assert src.end_ms == fake.end_ms
    assert src.expiry_means["logistic"] == [means["base"]]


def test_period_expiry_means_are_at_the_given_boundary():
    # dati sintetici
    assert {m.boundary_ms for m in period_expiry_means(fake, DEV_END_MS).values()} == {DEV_END_MS}
```

Più un test archive+slow:

```python
@pytest.mark.archive
@pytest.mark.slow
def test_predictive_replay_matches_on_the_first_signal_of_the_period(archive_pipeline):
    r = archive_pipeline.predictive_replay
    first = int(r.sample["quarter_start"][0])
    full, replayed = r.pairs[sample_instants(r.sample).tolist().index(first)]
    assert replay_differences(full, replayed) == []
    assert set(full.decision.probabilities) == {s.key for s in archive_pipeline.model_specs}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_period_replay.py -m "not slow" -v`. Expected: FAIL con `ModuleNotFoundError: forex_prediction.reconcile.period_replay`.
- [ ] **Step 3: Implement.**
  - Estrarre `reference_replay` da `full_replay` senza cambiarne la logica. `full_replay` cerca la vita in `p.trade_lives` e mantiene il `ValueError` «fuori dalla validazione».
  - `period_full_replay` calcola la vita con `trade_life(test.ticks, t, mid2, distance, d, rollover_instants(test.sessions))`.
  - `economic_expiry_means` diventa `period_expiry_means(self.economic, TEST_END_MS)`.
- [ ] **Step 4: Run** `uv run pytest tests/test_period_replay.py tests/test_replay.py tests/test_reconcile.py -m "not slow" -v`, poi `uv run pytest -m "not slow"`. Expected: PASS. Poi `uv run pytest tests/test_period_replay.py -m slow -v`. Expected: PASS. Se fallisce con una discrepanza, applicare D9 prima di toccare il codice.
- [ ] **Step 5: Commit** `feat: riferimento completo e riproduzione del test predittivo (issue #44)`.

### Task 4: riproduzione del test economico

Criterio 2: «Test economico (1° febbraio – 28 luglio 2026): stesso confronto con i modelli riaddestrati al 1° febbraio 2026 del #13».
Glossario: Test economico, Modelli del test economico, Riproduzione al segnale. ADR: 0019, decisioni 1, 2, 4 e 5; 0012, decisioni 4 e 6.
Decisioni: D2, D4, D5, D6.

**Files:**
- Modify: `src/forex_prediction/reconcile/pipeline.py` (`economic_replay`)
- Test: `tests/test_period_replay.py`

**Interfaces:**
- Produces: `Pipeline.economic_replay: PeriodReplay`, ottenuto da `period_replay(self.economic, self.economic_fits, self.economic_expiry_means, ECONOMIC_BOUNDARIES)`.
- Consumes: `period_replay` (Task 3), `economic_fits`, `economic_expiry_means`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_economic_replay_uses_the_economic_fits_means_and_boundaries(monkeypatch):
    # dati sintetici: period_replay sostituita registra gli argomenti
    seen = {}
    monkeypatch.setattr(pipeline_module, "period_replay", lambda *a: seen.setdefault("args", a))
    p = FakePipeline(...)  # economic, economic_fits, economic_expiry_means sostituite
    p.economic_replay
    assert seen["args"] == (p.economic, p.economic_fits, p.economic_expiry_means, ECONOMIC_BOUNDARIES)


@pytest.mark.archive
@pytest.mark.slow
def test_economic_replay_reproduces_the_three_candidates(archive_pipeline):
    r = archive_pipeline.economic_replay
    keys = {k for full, _ in r.pairs for k in full.decision.probabilities}
    assert keys == {"logistic", "boosting", "mlp"}
    assert all(int(t) >= TEST_END_MS for t in sample_instants(r.sample))
```

Un test analogo con la registrazione degli argomenti si aggiunge per `predictive_replay`, se il Task 3 non lo ha già: deve fallire se si scambiano medie o confini.
- [ ] **Step 2: Run** `uv run pytest tests/test_period_replay.py -k economic -m "not slow" -v`. Expected: FAIL (`AttributeError: economic_replay`).
- [ ] **Step 3: Implement** la proprietà.
- [ ] **Step 4: Run** `uv run pytest -m "not slow"`, poi `uv run pytest tests/test_period_replay.py -k economic -m slow -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: riproduzione al segnale del test economico (issue #44)`.

### Task 5: esclusioni per lacuna che lo storico al segnale ammetterebbe

Criterio 3: «Riportare a parte, per ciascun periodo, i segnali esclusi da `bars_ending_in_gap` che lo storico al segnale avrebbe ammesso. Un caso nuovo non entra nell'elenco senza una decisione registrata in un ADR.»
Glossario: Esclusione per lacuna (nuovo, Task 8), Storico al segnale, Discrepanza accettata, Esclusione per calendario. ADR: 0001, decisione 9; 0012, decisioni 3 e 8 e Conseguenze, riga 110.
Decisioni: D7.

**Files:**
- Modify: `src/forex_prediction/reconcile/period_replay.py`
- Test: `tests/test_period_replay.py`

**Interfaces:**
- Produces:
  - `gap_scan(test: Pipeline, src: ReplaySources, start_ms: int, end_ms: int) -> GapScan`. I candidati di `test.cands` in `[start_ms, end_ms)` hanno il bit `Reason.PRICES_M15` e la candela che chiude al segnale ha `bars_ending_in_gap(test.ticks, test.c15)` vero. Per ciascuno si chiama `decide_at(src, *history_before(src.ticks, src.broker, t), t)` e si tengono quelli con `reasons == 0`.
  - `PeriodReplay.gaps` ora è `gap_scan(test, src, *boundaries)`.
- Consumes: `GapScan` (Task 3), `bars_ending_in_gap`, `Reason`, `history_before`, `decide_at`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_gap_scan_lists_a_gap_exclusion_the_history_admits():
    # dati sintetici: l'ultimo tick della candela delle 21:15 alle 21:15:20, il successivo alle 21:42;
    # segnale delle 21:30 escluso per PRICES_M15 nella Pipeline, ammesso dallo storico
    scan = gap_scan(fake, src, start, end)
    assert scan == GapScan(1, [t_2130])


def test_gap_scan_ignores_a_candidate_the_history_also_excludes():
    # dati sintetici: stessa lacuna, ma il segnale è anche escluso per calendario
    scan = gap_scan(fake_calendar, src_calendar, start, end)
    assert scan == GapScan(1, [])


def test_gap_scan_ignores_candidates_outside_the_period():
    assert gap_scan(fake, src, t_2130 + M15_MS, end) == GapScan(0, [])
```

Il caso sintetico riprende il 4 giugno 2025 di ADR 0012, decisione 8. Se costruirlo con `synth` è troppo oneroso, `decide_at` si può sostituire con monkeypatch su `forex_prediction.reconcile.period_replay.decide_at` (ADR 0010, decisione 4). In quel caso la selezione dei candidati per `bars_ending_in_gap` resta sui dati sintetici veri.
- [ ] **Step 2: Run** `uv run pytest tests/test_period_replay.py -k gap_scan -v`. Expected: FAIL (`ImportError: gap_scan`).
- [ ] **Step 3: Implement.** L'indice della candela che chiude al segnale è quello di `m15_input_loss` (`candidates.py:166`). Se serve fuori dal modulo, si estrae in una funzione pubblica di `candidates.py`, senza copiarlo.
- [ ] **Step 4: Run** `uv run pytest -m "not slow"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: esclusioni per lacuna ammesse dallo storico al segnale (issue #44)`.

### Task 6: fasi S27 e S28

Criterio 5: «I conteggi della riproduzione stanno in `tests/expected_issue2.json` e `uv run forex-issue2 reconcile` li controlla in una fase propria.»
Glossario: Riconciliazione, Dettaglio della fase, Discrepanza accettata, Modulo comune dei test. ADR: 0010, decisioni 2, 4 e 5; 0012, decisioni 8 e 10; 0017, decisione 3.
Decisioni: D7, D8.

**Files:**
- Modify: `src/forex_prediction/reconcile/period_replay.py` (`period_replay_stages`)
- Modify: `src/forex_prediction/reconcile/cli.py:34-56`
- Test: `tests/test_reconcile_period_replay.py`. Modify: `tests/test_reconcile_economic_test.py:441-449`, e in `tests/test_reconcile.py` una fase finta `_fake_period_replay` accanto a `_fake_economic_test`, dove le altre vengono sostituite.

**Interfaces:**
- Produces: `period_replay_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]`, che restituisce `[s27, s28]`:
  - S27 si chiama «Riproduzione al segnale sul test predittivo», chiave `replay_predictive`, `p.predictive_replay`, report `## Riproduzione al segnale sul test predittivo`;
  - S28 si chiama «Riproduzione al segnale sul test economico», chiave `replay_economic`, `p.economic_replay`, report `## Riproduzione al segnale sul test economico`.
  - `ISSUES` finisce con 44.
  - Il report di ogni fase ha la tabella del campione (`sample_table`), le discrepanze accettate, lo scarto massimo e la sezione «Esclusioni per lacuna ammesse dallo storico al segnale», con `scanned` e gli istanti.
- Consumes: `replay_differences`, `ReplayDifference`, `replay_counts`, `max_probability_gap`, `sample_table`, `format_difference` di `reconcile/replay.py`; `_flatten` diventa pubblico (`flatten_labels`) con docstring; `PeriodReplay`, `GapScan`.

- [ ] **Step 1: Write the failing tests** in `tests/test_reconcile_period_replay.py`, con una `Pipeline` finta le cui `predictive_replay` ed `economic_replay` sono `PeriodReplay` sintetici (riusare il campione sintetico di S18 in `tests/test_reconcile.py`; se serve a due moduli, spostarlo in un modulo comune dei test, ADR 0018, decisione 2):

```python
def test_period_stage_passes_with_exactly_the_accepted_differences_and_gaps():
    ...
    # S27 ok con accepted, gap_admitted e counts uguali ai sintetici


def test_period_stage_fails_on_a_new_difference(): ...


def test_period_stage_fails_on_an_unlisted_gap_case():
    # dati sintetici: GapScan(1, [t]) e gap_admitted vuoto → fase fallita, dettaglio con
    # "esclusione per lacuna nuova: <istante>"
    ...


def test_period_stage_fails_on_a_differing_gap_scanned_count(): ...


def test_period_stage_passes_with_an_empty_category():
    # dati sintetici: documented_gap con 0 istanti; counts.sample.documented_gap == 0 → ok
    ...


def test_period_stage_without_expected_values_still_shows_the_table(): ...


def test_s28_reads_the_economic_key_and_replay():
    # S28 con solo `replay_economic` atteso è ok, S27 con le stesse chiavi no
    ...


def test_default_stages_end_with_s27_and_s28():
    stages = default_stages(Pipeline("non-usato"), {})
    assert len(stages) == 29
    assert [s.__name__ for s in stages[-2:]] == ["s27", "s28"]


def test_report_title_includes_issue_44():
    assert ISSUES[-1] == 44
    assert report_title().endswith(", #13 e #44")
```

`test_default_stages_end_with_s23_to_s26` e `test_report_title_includes_issue_13` si aggiornano: la prima controlla `stages[-8:-2]`, la seconda passa a `ISSUES[-2] == 13`.
- [ ] **Step 2: Run** `uv run pytest tests/test_reconcile_period_replay.py -v`. Expected: FAIL (`ImportError: period_replay_stages`).
- [ ] **Step 3: Implement** le due fasi con una sola funzione interna parametrizzata da identificativo, nome, chiave e proprietà, non due copie. `failed_stage` gestisce `RuntimeError` e `ValueError`, come S18.
- [ ] **Step 4: Run** `uv run pytest tests/test_reconcile_period_replay.py tests/test_reconcile.py tests/test_reconcile_economic_test.py -m "not slow" -v`, poi `uv run pytest -m "not slow"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: fasi S27 e S28 della riproduzione sui periodi di test (issue #44)`.

### Task 7: esecuzione sui dati, cause delle differenze e valori attesi

Criteri 1–5 sui dati reali. Criterio 4: «Ogni differenza trovata ha la causa verificata e documentata».
Glossario: Discrepanza della riproduzione, Discrepanza accettata, Esclusione per lacuna, Riconciliazione. ADR: 0012, decisioni 8 e 10; 0020, decisione 3.
Decisioni: D7, D8, D9.

**Files:**
- Create: `docs/superpowers/plans/2026-12-11-issue-44-misure.py`
- Modify: `tests/expected_issue2.json` (`replay_predictive`, `replay_economic`)
- Test: `tests/test_reconcile_period_replay.py` (archive+slow)

**Interfaces:**
- Consumes: S27, S28 e `Pipeline.predictive_replay` ed `economic_replay`.
- Produces: le chiavi attese, con la forma di D8.

- [ ] **Step 1: Write the measurement script.** Lo script `2026-12-11-issue-44-misure.py` costruisce `Pipeline(DATASET_DIR)` senza cache, misura in un processo da solo il tempo di `predictive_replay` e di `economic_replay` (escluso l'addestramento, misurato a parte), e stampa:
  - istanti per categoria;
  - discrepanze con `format_difference`;
  - scarto massimo;
  - `GapScan` di ogni periodo.

  Committarlo: `chore: script di misura della riproduzione sui periodi di test (issue #44)`.
- [ ] **Step 2: Run** `$env:FOREX_NO_CACHE = '1'; uv run python docs/superpowers/plans/2026-12-11-issue-44-misure.py | Tee-Object artifacts/issue44_misure.txt`. Annotare il commit (`git rev-parse HEAD`).
- [ ] **Step 3: Classify** ogni discrepanza e ogni caso di `GapScan.admitted` secondo D9:
  - errore della riproduzione: torna al task del codice coinvolto, con un test che lo riproduce;
  - scarto entro la tolleranza: niente da fare;
  - **altro**: si chiamano «altro» una regola che usa dati successivi al segnale, un caso di lacuna ammesso o un'eccezione di calendario nuova. In questi casi **fermati e riporta all'utente** istante, campo, valori, causa verificata e varianti provate. Non si tocca né codice di produzione né `config/`. Un caso accettato entra in `accepted` o `gap_admitted` solo dopo la decisione dell'utente, che il Task 8 registra in ADR 0021.
- [ ] **Step 4: Record** `replay_predictive` e `replay_economic` in `tests/expected_issue2.json` dalla prima esecuzione verde, con `accepted`, `gap_admitted` e `counts`.
- [ ] **Step 5: Write the archive tests**, sul modello di quelli di S18 (`tests/test_reconcile.py:1708-1730`):
  - `test_s27_passes_with_the_expected_values`;
  - `test_s28_passes_with_the_expected_values`;
  - `test_s27_detail_names_the_differing_count`: si altera un conteggio letto dal JSON, e il dettaglio deve nominarne l'etichetta.

  Tutti hanno `@pytest.mark.archive` e `@pytest.mark.slow`.
- [ ] **Step 6: Run** `uv run pytest tests/test_reconcile_period_replay.py tests/test_reconcile.py -k "s18 or s27 or s28" -v`. S18 deve restare verde con gli stessi `replay.counts`: questo prova il Task 2 e il refactoring di `full_replay`. Poi `uv run forex-issue2 reconcile --explain S28`. Expected: S0–S28 OK, codice 0.
- [ ] **Step 7: Commit** `test: valori attesi della riproduzione sui periodi di test (issue #44)`.

### Task 8: ADR 0021, glossario e rimandi

Criterio 4: «Ogni differenza trovata ha la causa verificata e documentata; il resoconto finale dell'esperimento è definitivo solo dopo la chiusura di questo ticket.» Criterio 3: «senza una decisione registrata in un ADR».
Glossario: tutti i termini pertinenti; formato di `docs/agents/domain.md:10-13`; Rimando a una decisione. ADR: 0012, 0013, 0017, decisione 1; 0019; 0020, decisione 3.
Decisioni: D1–D9. **Revisore sul modello della revisione finale.**

**Files:**
- Create: `docs/adr/0021-riproduzione-sui-periodi-di-test.md`
- Modify: `docs/GLOSSARY.md`, `docs/adr/0012-riproduzione-al-segnale.md:110`, `docs/adr/0019-test-economico-indipendente.md` (Conseguenze, riga 209), `docs/analisi-dati-test-2026-12-11.md:191`

- [ ] **Step 1: Write ADR 0021.**
  - Contesto: riga 532 con il frammento, ADR 0012, riga 110, e il ticket.
  - Decisioni: D1–D9 come confermate in revisione, ciascuna con i suoi test.
  - Risultati:
    - istanti per categoria e per periodo;
    - discrepanze, ciascuna con la causa verificata;
    - scarto massimo;
    - esclusioni per lacuna esaminate e ammesse;
    - tempi.

    Ogni numero ha il comando dello script del Task 7 e il commit su cui è girato.
  - Conseguenze:
    - il numero di fasi diventa 29 (S0–S28);
    - le righe di `reconcile/period_replay.py`;
    - la nota che il resoconto economico (S23–S26) è definitivo con la chiusura del #44.
- [ ] **Step 2: Glossario.** Aggiungere «Esclusione per lacuna» e «Riferimento completo del periodo», con `Regole: ADR 0021, decisione N.`. Aggiungere il rimando ad ADR 0021 alle voci elencate in «Da aggiornare».
- [ ] **Step 3: Rimandi.**
  - ADR 0012, riga 110: «eseguita: ADR 0021».
  - ADR 0019, Conseguenze: la riproduzione sui periodi di test è in ADR 0021.
  - `docs/analisi-dati-test-2026-12-11.md:191`: la riproduzione sui periodi di test non manca più, con l'esito e il rimando ad ADR 0021. Il resoconto resta provvisorio fino alla chiusura del ticket.
- [ ] **Step 4: Run** `uv run pytest tests/test_glossary_references.py tests/test_spec_citations.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `docs: ADR 0021, glossario e rimandi della riproduzione sui periodi di test (issue #44)`.

### Task 9: revisione finale e chiusura

Tutti i criteri. Glossario e ADR: quelli dei task precedenti.

- [ ] **Step 1:** revisione dell'intero branch con `CODING_STANDARDS.md` (subagente revisore, modello più capace). Correggere i rilievi.
- [ ] **Step 2: Run** `powershell -File scripts/verifica_chiusura.ps1`. Expected: `uv run pytest` completo verde, `uv run forex-issue2 reconcile` con 29/29 fasi OK e codice di uscita 0 (riepilogo in `artifacts\chiusura\riepilogo.txt`).
- [ ] **Step 3:** commento di chiusura sul ticket #44, con l'esito per criterio e i comandi PowerShell per riprodurlo:

```powershell
$env:FOREX_NO_CACHE = '1'
uv run forex-issue2 reconcile --explain S28
uv run python docs/superpowers/plans/2026-12-11-issue-44-misure.py
powershell -File scripts/verifica_chiusura.ps1
```
