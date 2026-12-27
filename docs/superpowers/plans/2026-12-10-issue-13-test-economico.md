# Test economico indipendente e resoconto finale — piano (issue #13)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** riaddestrare una sola volta i tre candidati al 1° febbraio 2026, eseguire da zero le sei simulazioni sul periodo 1° febbraio – 28 luglio 2026 (scadenza entro l'ultimo tick), riconciliarne conteggi, costi, perdite oltre 11 €, drawdown tick per tick e tempo di recupero, e valutare i due criteri economici sul lotto fisso di ogni primo classificato.

**Architecture:** una terza `Pipeline` (`end_ms = ECONOMIC_END_MS`, senza cache) ricostruisce dai tick segnali, esiti, feature e barriere fino all'ultimo tick. Un modulo di dominio nuovo, `economic_test.py`, addestra i candidati con `fit_predictive_model` sui confini `ECONOMIC_BOUNDARIES`, esegue le sei simulazioni con `simulate_validation` su un solo periodo e calcola i criteri economici; un secondo modulo nuovo, `drawdown.py`, costruisce le curve tick per tick e misura drawdown massimo e tempo di recupero. Le fasi S23–S26 stanno in un modulo nuovo `reconcile/economic_test.py` (ADR 0010, decisione 5).

**Tech Stack:** Python, numpy, scikit-learn 1.9.1, pytest, `uv`; nessuna libreria nuova.

**Spec:** issue #13 (`gh issue view 13`, nessun commento) e specifica madre #1 in `docs/primo-esperimento.md`, righe 3, 11, 13, 110, 116, 151, 171, 177, 179, 181, 183, 185, 187, 189, 191, 193, 195, 199, 201, 203, 210, 214, 216, 218, 220, 222, 224, 226, 228, 229, 231, 298, 465, 469, 471, 473. Indice: `grep -n '^#' docs/primo-esperimento.md`.

**Misure fatte prima del piano** (2026-12-10, commit `6811a36`, `uv run python docs/superpowers/plans/2026-12-10-issue-13-misure.py`, circa 20 s): ultimo tick 2026-07-28T20:58:58.886Z; `find_unlisted_gaps` dopo `TEST_END_MS`: nessuna lacuna non elencata; segnali ammessi con `signal_ms >= TEST_END_MS`: 9.250, dal 2026-02-02T04:00Z al 2026-07-28T16:45Z; esiti 2.123 superiore, 2.397 inferiore, 4.730 scadenza, 0 indeterminati; 0 segnali senza trend; vite forzate long e short su tutti i 9.250 segnali: 18.500, nessun rollover attraversato; 13.579.448 tick nel periodo.

## Criteri di accettazione (testo del ticket)

1. «Al **1° febbraio 2026 alle 00:00 UTC** riaddestrare **una sola volta ciascuno dei tre candidati**, usando solo esempi con esito noto strettamente prima di quell'istante e mantenendo le feature e i parametri selezionati. Usare i modelli così ottenuti fino alla fine del test.» → Task 2.
2. «Avviare tutte e sei le simulazioni al confine **senza posizioni aperte**: ogni conto riparte da 1.000 € e ciascun riferimento a un lotto da zero pip netti cumulati.» → Task 3 (conto e posizione), Task 4 (zero pip e 1.000 € come primo valore delle curve).
3. «Ammettere solo segnali del periodo con scadenza entro l'ultimo tick del **28 luglio 2026 alle 20:58:58.886 UTC** incluso. L'ultimo candidato M15 è alle 16:45 UTC con scadenza alle 20:45 UTC.» → Task 1.
4. «Riconciliare ingressi e motivi dei salti, costi e swap, risultati conosciuti e sconosciuti, media dei pip netti, perdite realizzate oltre 11 € sul conto, drawdown tick per tick e tempo di recupero. Documentare la copertura incompleta.» → Task 4 (drawdown, recupero, copertura), Task 6 (fasi di riconciliazione).
5. «Per ogni primo classificato valutare sul lotto fisso il limite inferiore al 95% della media strettamente positivo e il totale netto positivo dopo aver tolto il 5% dei trade migliori, arrotondando per eccesso il numero da togliere. Riportare l'esito anche se sfavorevole o inconcludente.» → Task 5.

Glossario e ADR → Task 7. Chiusura → Task 8.

## Termini del glossario

**Già presenti, usati dal piano** (`docs/GLOSSARY.md`): Segnale, Candidato (della classifica), Classifica predittiva, Test predittivo, Addestramento crescente, Cache degli addestramenti, Test lento, Simulazione a un lotto, Conto da 1.000 €, Posizione, Ingresso scaduto, Ingresso saltato, Pip netti, Risultato sconosciuto, Rollover, Media dei pip a scadenza, Saldo noto, Saldo non verificato, Ingresso comune / ingresso in una sola simulazione, Motivo della differenza, Perdita realizzata oltre 11 €, Sei simulazioni di validazione, Blocco, Durata dei blocchi, Ricampionamento a blocchi, Estrazione indefinita, Riconciliazione, Dettaglio della fase.

**Da aggiungere** (Task 7), una o due frasi ciascuna, con il rimando all'ADR 0019:

- **Test economico**: il periodo dal 1° febbraio 2026 all'ultimo tick del 28 luglio 2026 su cui le sei simulazioni ripartono da zero con i modelli riaddestrati al suo confine; ammette i segnali con scadenza entro l'ultimo tick, decisa all'emissione.
- **Modelli del test economico**: i tre candidati (della classifica) riaddestrati una sola volta alle 00:00 UTC del 1° febbraio 2026, con le feature e i parametri di validazione; non passano dalla cache.
- **Primo classificato**: il candidato al primo posto della classifica predittiva, o ciascuno dei pari merito esatti al primo posto; il suo lotto fisso è la verifica economica principale.
- **Curva del drawdown**: i pip netti cumulati del lotto fisso, o il valore del conto in euro, aggiornati a ogni tick con il valore di liquidazione della posizione aperta meno la commissione di chiusura stimata.
- **Drawdown massimo**: il calo più ampio della curva da un picco a un minimo successivo; per il conto in euro e in percentuale del picco, ciascuno con il proprio picco.
- **Tempo di recupero**: dal picco del drawdown massimo al primo punto successivo al minimo in cui la curva torna al livello del picco; «ancora aperto» se non torna entro l'ultimo tick.
- **Copertura incompleta del drawdown**: un tratto di posizione aperta il cui percorso non si ricostruisce (risultato sconosciuto, o tick distanti più di 15 minuti).
- **Criteri economici**: il limite inferiore dell'intervallo al 95% della media dei pip netti strettamente positivo e il totale netto positivo dopo aver tolto il 5% dei trade migliori, valutati sul lotto fisso di ogni primo classificato.

**Da aggiornare** (Task 7): Blocco, Durata dei blocchi, Ricampionamento a blocchi (valgono anche nel test economico, «test economico: ADR 0019»), Riconciliazione (fasi S0–S26), Cache degli addestramenti (nemmeno i modelli del test economico passano da qui), Sei simulazioni di validazione (rimando al test economico, che riparte da zero).

## ADR

**Pertinenti:** 0007 (decisioni 4–6: swap, risultato sconosciuto, posizione occupata, media a scadenza per confine), 0008 (decisioni 4–8: saldo noto, motivi, risultato in euro, confronto), 0009 (decisioni 2, 6, 7, 11), 0010 (decisione 5), 0011 (limiti), 0012 (Conseguenze, riga 110: riproduzione al segnale sui periodi di test), 0013, 0014 (decisione 8), 0015 (decisioni 2–8 e Conseguenze righe 114 e 116), 0016 (decisioni 2, 4, 6, 8, 12 e Conseguenze riga 122), 0017 (decisione 3: `ISSUES`), 0018.

**Da scrivere:** ADR 0019 «Test economico indipendente» (Task 7), con le decisioni D1–D9 qui sotto, i loro test e le prove.

**Da aggiornare:** ADR 0015, Conseguenze (riga 114: rimando; riga 116: riesaminata dall'ADR 0019, D9, la durata resta quella della validazione), e ADR 0016, Conseguenze (riga 122): rimando all'ADR 0019.

## Decisioni che il piano fissa (da confermare in revisione)

- **D1 Fine e ammissione.** `ECONOMIC_END_MS` = ultimo tick + 1 ms = 2026-07-28T20:58:58.887Z, `ECONOMIC_BOUNDARIES = [TEST_END_MS, ECONOMIC_END_MS]`. L'ammissione resta quella della griglia (`grid_signals(..., end_ms)`: ultimo inizio ≤ `end_ms − 1 − 4 h`, quindi scadenza ≤ ultimo tick incluso, riga 465), decisa all'emissione. L'ultimo candidato è alle 16:45 (misurato).
- **D2 Modelli.** Le tre righe con ruolo `candidate` di `config/predictive_models.json` (già controllate contro la validazione da S22, `model_spec_problems`), una per famiglia, addestrate con `fit_predictive_model(spec, features, outcomes, ECONOMIC_BOUNDARIES)` sui dati della `Pipeline` economica: un solo addestramento per modello, esempi con `known_ms < TEST_END_MS`, senza cache (ADR 0014, decisione 8; ADR 0016, riga 122).
- **D3 Segnali previsti.** `fit_predictive_model` prevede i segnali di `validation_mask`, che esclude gli esiti indeterminati: un'esclusione che dipende dall'esito, mentre la riga 465 decide all'emissione. Sui dati reali gli indeterminati del periodo sono 0 (misurato). Decisione: nessuna modifica alle funzioni di addestramento; S23 fallisce se i segnali previsti non sono tutti i segnali ammessi del periodo. Un caso futuro richiede una decisione registrata.
- **D4 Media a scadenza.** Ricalcolata al confine `TEST_END_MS` per la versione di ciascun candidato: `expiry_mean(moves, outcomes, training_mask(features, outcomes, version, TEST_END_MS), TEST_END_MS)` sulla `Pipeline` economica (ADR 0007, decisione 6: una media per confine e versione).
- **D5 Partenza da zero.** Ogni simulazione è `simulate_validation(family, ticks, barriers, [inputs], rollovers, specs)` con un solo periodo: posizione libera (`busy_until_ms = -1`), saldo `INITIAL_BALANCE_EUR`, saldo verificato; nessuno stato passa dalla validazione (ADR 0015, riga 114).
- **D6 Curve.** Un punto per ogni tick con la posizione aperta, dal tick d'ingresso (incluso) all'ultimo tick prima dell'uscita, più un punto all'istante d'uscita con il risultato realizzato; fra due posizioni la curva è costante e non aggiunge punti. Primo punto: `(TEST_END_MS, 0.0)` per il lotto fisso, `(TEST_END_MS, 1000.0)` per il conto; ultimo punto: l'ultimo tick (`ECONOMIC_END_MS − 1`) con il valore finale. Lotto fisso, posizione aperta: pip cumulati chiusi + pip lordi al prezzo di liquidazione (bid per il long, ask per lo short) − commissione d'apertura (`commission_pips(entry.mid2)`) − commissione di chiusura stimata (`commission_pips(mid2 del tick)`) (righe 179 e 183). Conto: saldo noto + `gross_points × volume_c / 100 / (mid2 / 200.000)` al tick − `2 × commission_cents(volume_c) / 100` (riga 181; ADR 0008, decisione 7). All'uscita il valore è esattamente quello realizzato (`net_pips`, `net_eur`).
- **D7 Drawdown e recupero.** Drawdown = massimo di `picco corrente − valore`; il picco è il primo punto in cui il massimo corrente prende il suo valore; a parità di profondità vale il primo drawdown nel tempo. Percentuale: massimo di `(picco − valore) / picco × 100` con il proprio picco (riga 179: «I due massimi possono cadere in momenti diversi»). Recupero: primo punto dopo il minimo con valore ≥ picco; tempo = istante del recupero − istante del picco; senza recupero «ancora aperto» e tempo fino all'ultimo tick (riga 185). Nessun calo: drawdown 0, recupero non applicabile.
- **D8 Copertura incompleta.** Un tratto è scoperto se la posizione ha risultato sconosciuto (dall'ingresso a `busy_until_ms`; per il conto il saldo noto non cambia) o se due tick consecutivi con la posizione aperta distano più di `M15_MS` (la soglia di `find_unlisted_gaps` e delle lacune degli esiti). Si riportano i tratti scoperti per simulazione; il recupero è «incerto» se cade sul primo punto dopo un tratto scoperto o se un tratto scoperto sta fra il minimo e il recupero (riga 185).
- **D9 Criteri economici.** Durata dei blocchi (decisione dell'utente del 2026-12-10): quella fissata in validazione per i pip netti, `p.pip_blocks.duration.durations`, oggi 1 settimana; nessuna verifica della dipendenza sui dati del test (riga 201: «Scegliamo separatamente la durata per i pip e quella per il Brier, usando i quattro trimestri di validazione»; stesso criterio del test predittivo, ADR 0016, decisione 8, riga 536). Riesamina l'ADR 0015, riga 116, che chiedeva una verifica propria: scegliere la durata sui dati del test vorrebbe dire fissare una parte del metodo dopo averli visti. Blocchi: `block_layout(ECONOMIC_BOUNDARIES, weeks)`, il test come un solo periodo con i blocchi parziali (riga 220). Criterio 1: «soddisfatto» se il limite inferiore è > 0 in ogni intervallo in gioco, «non soddisfatto» se è ≤ 0 in tutti, «dipende dalla durata dei blocchi» se discordano (riga 210), «confronto incompleto» se manca un intervallo (limite `nan`), «evidenza insufficiente» se i conosciuti vengono da un solo blocco (riga 226). Criterio 2: esclusi `ceil(5 % × n)` in aritmetica intera (`(5 * n + 99) // 100`), totale residuo > 0 «soddisfatto», ≤ 0 «non soddisfatto», nessun trade residuo «non può sostenere un vantaggio» (riga 229). Primi classificati: tutti i candidati con posto 1 in `p.predictive_test.ranking` (riga 11).
- **Fuori dal ticket:** la riproduzione al segnale sui periodi di test (ADR 0012, riga 110) non è un criterio del #12 né del #13. Decisione dell'utente del 2026-12-10: va nella issue #44 (bloccata da #13). Il #13 non la fa; ADR 0019 (Conseguenze) e commento di chiusura dicono che il resoconto economico resta in attesa del #44 per essere definitivo.

## Global Constraints

- Chi rivede applica `CODING_STANDARDS.md` (identificatori in inglese, docstring e commenti in italiano; helper esistenti importati e non copiati; valori attesi solo in `tests/expected_issue2.json`; un test che prova un ramo fallisce se il ramo si toglie; un'asserzione verifica il valore atteso).
- Moduli di `src/forex_prediction` ≤ 600 righe (`tests/test_module_size.py`), moduli di `reconcile/` sotto circa 500 (ADR 0010, decisione 5), funzioni ≤ 120 istruzioni (ADR 0011). `account.py` ha 591 righe: non aggiungervi codice.
- Citazioni della specifica nella forma `riga N: «frammento esatto»` (ADR 0013, `tests/test_spec_citations.py`).
- `SEED`, `N_RESAMPLES`, `BLOCK_WEEKS`, `INTERVAL` da `blocks.py`; `INITIAL_BALANCE_EUR`, `RISK_MAX_EUR`, `commission_cents` da `account.py`; `commission_pips` da `windows.py`; `M15_MS` dal modulo che lo definisce oggi: non ridefinirli.
- Nessuna eccezione di calendario nuova: se `find_unlisted_gaps` dopo `TEST_END_MS` trova una lacuna, ci si ferma e si chiede (`CLAUDE.md`).
- Nessuna tabella dei tassi swap (ADR 0007, decisione 4): un rollover attraversato dà netto sconosciuto; se compare nel test, S24 lo riporta e ci si ferma a chiedere se aprire il ticket della ricerca del tasso.
- I valori del test economico non vengono dalla specifica, tranne quelli misurati sopra: si registrano in `tests/expected_issue2.json` alla prima esecuzione di S23–S26 (ADR 0015, decisione 8; ADR 0016, decisione 12). Arrotondamento a 4 decimali per pip e percentuali, 2 per gli euro, `"nan"` per un valore indefinito; confronti prima dell'arrotondamento.
- I test che addestrano sul dataset sono marcati `slow` (ADR 0014, decisione 7). I tempi si misurano prima di scriverli.
- Nessun nome pubblico di `src/` comincia con `test` o `Test` (pytest lo raccoglierebbe).

## Review Focus

1. **Il 5 % con aritmetica in virgola mobile**: `math.ceil(0.05 * 60)` dà 4, non 3. Con n = 60 si escludono 3 trade, con n = 61 se ne escludono 4, con n = 1 se ne esclude 1 e non resta nulla. Test in Task 5.
2. **Segnale delle 17:00 escluso solo dalla chiusura della sessione**: sui dati reali la sessione chiude alle 20:59 e ferma già la griglia alle 16:45, quindi la regola di `end_ms` non si vedrebbe. Test sintetico con la sessione che chiude dopo le 21:00 in Task 1.
3. **Limite inferiore esattamente 0**: non soddisfa il criterio (riga 228: «maggiore di zero»). Test in Task 5.
4. **Più tick nello stesso millisecondo con la posizione aperta, o l'uscita sullo stesso millisecondo di altri tick**: un punto per tick, e all'istante d'uscita un solo punto con il valore realizzato. Test in Task 4.
5. **Curva che non recupera mai, o che recupera esattamente al livello del picco**: «ancora aperto» con il tempo fino all'ultimo tick; recupero all'uguaglianza. Test in Task 4.

---

### Task 1: Fine del test economico e segnali ammessi

Criterio 3: «Ammettere solo segnali del periodo con scadenza entro l'ultimo tick del **28 luglio 2026 alle 20:58:58.886 UTC** incluso. L'ultimo candidato M15 è alle 16:45 UTC con scadenza alle 20:45 UTC.»

Glossario: Segnale, Test economico (nuovo), Riconciliazione. ADR: 0016 (decisione 2: `TEST_END_MS`, `grid_signals` con `end_ms`), 0014 (decisione 8), 0019 (D1, da scrivere nel Task 7).

**Files:**
- Modify: `src/forex_prediction/brier.py:41-44` (costanti)
- Modify: `src/forex_prediction/reconcile/pipeline.py` (proprietà `economic`)
- Modify: `src/forex_prediction/reconcile/predictive.py:179` (`signal_values` con `boundaries`)
- Test: `tests/test_trading_calendar.py` (o il file che oggi prova `grid_signals`), `tests/test_economic_test.py` (nuovo)

**Interfaces:**
- Produces: `ECONOMIC_END_MS: int` (= `_utc_ms("2026-07-28T20:58:58.887")`), `ECONOMIC_BOUNDARIES: list[int] = [TEST_END_MS, ECONOMIC_END_MS]` in `brier.py`; `Pipeline.economic -> Pipeline` (`cached_property`: stesso dataset, `end_ms = ECONOMIC_END_MS`, `cache_root = None`); `signal_values(test: Pipeline, boundaries: list[int] = TEST_BOUNDARIES) -> dict`.

- [ ] **Step 1: Test che falliscono**

```python
def test_end_ms_admits_expiry_at_the_last_tick_and_cuts_the_next_signal():
    # valori sintetici: sessione che chiude alle 23:00 UTC, così solo `end_ms` ferma la griglia
    # ultimo tick 20:58:58.886 → end_ms 20:58:58.887: ultimo segnale 16:45 (scadenza 20:45), 17:00 escluso
    signals = grid_signals([session_closing_at("2026-07-28 23:00")], FIRST_SIGNAL_MS, ms("2026-07-28 20:58:58.887"))
    assert signals[-1] == ms("2026-07-28 16:45")


def test_economic_end_is_one_ms_after_the_last_tick():
    assert ECONOMIC_END_MS == ms("2026-07-28 20:58:58.886") + 1
    assert ECONOMIC_BOUNDARIES == [TEST_END_MS, ECONOMIC_END_MS]


@pytest.mark.slow
def test_economic_signals_on_the_dataset(archive_pipeline, expected):
    e = archive_pipeline.economic
    o = e.outcomes
    period = o.signal_ms >= TEST_END_MS
    exp = expected["economic_signals"]
    assert int(period.sum()) == exp["admitted"]  # 9250
    assert [iso(o.signal_ms[period][0]), iso(o.signal_ms[period][-1])] == exp["first_last"]
    assert [int((period & (o.outcome == k)).sum()) for k in Outcome] == exp["outcomes"]  # [2123, 2397, 4730, 0]
    assert [g for g in find_unlisted_gaps(e.ticks, e.sessions, e.exceptions) if g[1] > TEST_END_MS] == []
    assert dev_slice_problems(archive_pipeline.predictive, e) == []
```

Aggiungere a `tests/expected_issue2.json` la chiave `economic_signals` con i valori misurati: `admitted` 9250, `first_last` `["2026-02-02T04:00:00+00:00", "2026-07-28T16:45:00+00:00"]`, `outcomes` `[2123, 2397, 4730, 0]` (ordine di `Outcome`: superiore, inferiore, scadenza, indeterminato). Gli helper `ms`, `iso`, `session_closing_at` vengono dal modulo comune dei test, se ci sono; altrimenti si aggiungono lì.

- [ ] **Step 2:** `uv run pytest tests/test_economic_test.py tests/test_trading_calendar.py -v` → FAIL (`ECONOMIC_END_MS` non definito).
- [ ] **Step 3:** costanti in `brier.py`, `Pipeline.economic` sul modello di `Pipeline.predictive`, parametro `boundaries` di `signal_values` (S21 lo chiama con il valore predefinito, invariato). Se il test sintetico passa senza modifiche a `grid_signals`, va bene: prova la regola esistente con la nuova fine.
- [ ] **Step 4:** stesso comando → PASS; `uv run pytest -m "not slow"` verde.
- [ ] **Step 5: Commit** `feat: fine del test economico e Pipeline economica (issue #13)`.

### Task 2: Modelli del test economico

Criterio 1: «Al **1° febbraio 2026 alle 00:00 UTC** riaddestrare **una sola volta ciascuno dei tre candidati**, usando solo esempi con esito noto strettamente prima di quell'istante e mantenendo le feature e i parametri selezionati. Usare i modelli così ottenuti fino alla fine del test.»

Glossario: Candidato (della classifica), Addestramento crescente, Modelli del test predittivo, Modelli del test economico (nuovo), Cache degli addestramenti, Test lento. ADR: 0016 (decisioni 3 e 4, riga 122), 0014 (decisione 8), 0019 (D2, D3).

**Files:**
- Create: `src/forex_prediction/economic_test.py`
- Modify: `src/forex_prediction/reconcile/pipeline.py` (proprietà `economic_fits`)
- Test: `tests/test_economic_test.py`

**Interfaces:**
- Consumes: `ECONOMIC_BOUNDARIES`, `Pipeline.economic` (Task 1); `ModelSpec`, `PredictiveFit`, `fit_predictive_model`, `load_model_specs` da `predictive_test.py`.
- Produces: `candidate_specs(specs: tuple[ModelSpec, ...]) -> dict[str, ModelSpec]` (chiavi `FAMILIES`, solo ruolo `candidate`; `ValueError` se una famiglia ne ha zero o più di uno); `fit_economic_models(specs: tuple[ModelSpec, ...], features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int] = ECONOMIC_BOUNDARIES) -> dict[str, PredictiveFit]`; `economic_fit_problems(fits: dict[str, PredictiveFit], outcomes: SignalOutcomes, boundaries: list[int] = ECONOMIC_BOUNDARIES) -> list[str]` (un problema per famiglia se `fit.signal_ms` non è uguale ai segnali con `boundaries[0] <= signal_ms < boundaries[1]`, D3); `Pipeline.economic_fits -> dict[str, PredictiveFit]` (sui dati di `self.economic`, specifiche `self.model_specs`).

- [ ] **Step 1: Test che falliscono** (dati sintetici di `tests/synth.py`, commento che lo dice)

```python
def test_only_the_three_candidates_are_fitted(...):
    fits = fit_economic_models(specs_with_six_roles, features, outcomes, boundaries)
    assert {f: fit.spec.role for f, fit in fits.items()} == {f: "candidate" for f in FAMILIES}


def test_example_known_at_the_boundary_is_not_in_training(...):
    # un esempio con known_ms == boundaries[0] resta fuori; uno con known_ms == boundaries[0] - 1 entra
    fit = fit_economic_models(...)["logistic"]
    assert fit.training.n == n_known_strictly_before


def test_fit_problems_flag_a_signal_left_out_of_the_predictions(...):
    # un esito indeterminato nel periodo: `validation_mask` lo toglie, D3 lo segnala
    assert economic_fit_problems(fits, outcomes_with_one_indeterminate, boundaries) == [expected_message]
    assert economic_fit_problems(fits, outcomes, boundaries) == []


def test_two_candidates_for_one_family_is_an_error(): ...
```

Più un test `slow` sul dataset: `economic_fit_problems(p.economic_fits, p.economic.outcomes) == []` e, per ogni famiglia, `fit.spec.parameters` e `fit.spec.features` uguali a quelli della riga `candidate` del file dei modelli e `len(fit.signal_ms) == expected["economic_signals"]["admitted"]`.

- [ ] **Step 2:** `uv run pytest tests/test_economic_test.py -m "not slow" -v` → FAIL (modulo mancante).
- [ ] **Step 3:** implementare le tre funzioni in `economic_test.py` (docstring di modulo con riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia») e la proprietà della `Pipeline`, senza `cache_root`.
- [ ] **Step 4:** stesso comando → PASS; poi `uv run pytest tests/test_economic_test.py -m slow -v` → PASS (annotare il tempo).
- [ ] **Step 5: Commit** `feat: riaddestramento dei candidati al confine del test economico (issue #13)`.

### Task 3: Sei simulazioni del test economico

Criterio 2: «Avviare tutte e sei le simulazioni al confine **senza posizioni aperte**: ogni conto riparte da 1.000 € e ciascun riferimento a un lotto da zero pip netti cumulati.»

Glossario: Sei simulazioni di validazione, Simulazione a un lotto, Conto da 1.000 €, Posizione, Media dei pip a scadenza, Saldo noto, Test economico (nuovo). ADR: 0007 (decisioni 5, 6), 0008 (decisione 4), 0015 (decisioni 2, 7 e riga 114), 0019 (D4, D5).

**Files:**
- Modify: `src/forex_prediction/economic_test.py`
- Modify: `src/forex_prediction/reconcile/pipeline.py` (proprietà `economic_simulations`)
- Test: `tests/test_economic_test.py`

**Interfaces:**
- Consumes: `fit_economic_models` (Task 2); `QuarterInputs`, `simulate_validation`, `ValidationSimulation` da `validation_simulations.py`; `expiry_moves`, `expiry_mean`, `rollover_instants` da `trade.py`; `training_mask` da `walkforward.py`.
- Produces: `economic_inputs(fit: PredictiveFit, barrier_signal_ms: np.ndarray, mean: ExpiryMean) -> QuarterInputs` (`ValueError` se un segnale del fit manca dalle barriere o se `mean.boundary_ms` non è `TEST_END_MS`); `Pipeline.economic_expiry_means -> dict[str, ExpiryMean]` (per versione, al confine `TEST_END_MS`, sui dati economici); `Pipeline.economic_simulations -> dict[str, ValidationSimulation]` (chiavi `FAMILIES`, un solo periodo).

- [ ] **Step 1: Test che falliscono** (sintetici)

```python
def test_economic_simulation_starts_flat_with_1000_eur(...):
    # valori sintetici: un primo segnale che con 1.000 € entra a volume v1 e con il saldo finale della
    # validazione (566,43 €) entrerebbe a un volume diverso
    sim = simulate_validation("logistic", ticks, barriers, [economic_inputs(fit, barriers.signal_ms, mean)], rollovers, specs)
    assert sim.account[0].trades[0].volume_c == v1
    assert sim.one_lot[0].trades[0].signal_ms == first_signal_ms  # nessuna posizione aperta al primo segnale


def test_economic_inputs_reject_a_mean_at_another_boundary(...):
    with pytest.raises(ValueError):
        economic_inputs(fit, barriers.signal_ms, mean_at_dev_end)
```

Più un test `slow`: per ogni famiglia `len(p.economic_simulations[f].one_lot) == 1` e `p.economic_expiry_means[v].boundary_ms == TEST_END_MS`.

- [ ] **Step 2:** `uv run pytest tests/test_economic_test.py -m "not slow" -v` → FAIL.
- [ ] **Step 3:** implementare `economic_inputs` (stessa ricerca delle righe di `candidate_inputs`: importarla o estrarne l'helper comune, non copiarla) e le due proprietà della `Pipeline`.
- [ ] **Step 4:** stesso comando → PASS; `-m slow` sul file → PASS.
- [ ] **Step 5: Commit** `feat: sei simulazioni del test economico da zero (issue #13)`.

### Task 4: Curve, drawdown massimo, tempo di recupero e copertura

Criterio 4 (parte): «… drawdown tick per tick e tempo di recupero. Documentare la copertura incompleta.» e criterio 2 (zero pip netti cumulati e 1.000 € come primo valore delle curve, righe 471 e 473).

Glossario: Posizione, Pip netti, Risultato sconosciuto, Saldo noto, Curva del drawdown, Drawdown massimo, Tempo di recupero, Copertura incompleta del drawdown (nuovi). ADR: 0007 (decisione 4: pip lordi e commissioni), 0008 (decisione 7: risultato in euro), 0019 (D6, D7, D8).

**Files:**
- Create: `src/forex_prediction/drawdown.py`
- Test: `tests/test_drawdown.py`

**Interfaces:**
- Consumes: `Ticks`; `TradeLife` da `trade.py`; `AccountTrade`, `INITIAL_BALANCE_EUR`, `commission_cents` da `account.py`; `commission_pips` da `windows.py`.
- Produces:
  - `@dataclass(frozen=True) Curve(utc_ms: np.ndarray, value: np.ndarray, uncovered: list[tuple[int, int]])` (int64, float64; tratti scoperti `[inizio, fine]` in ms).
  - `one_lot_curve(ticks: Ticks, trades: list[TradeLife], start_ms: int, last_ms: int) -> Curve` (valore in pip, primo punto `(start_ms, 0.0)`).
  - `account_curve(ticks: Ticks, trades: list[AccountTrade], start_ms: int, last_ms: int, initial_eur: float = INITIAL_BALANCE_EUR) -> Curve`.
  - `@dataclass(frozen=True) Drawdown(depth: float, peak_ms: int, trough_ms: int, recovery_ms: int, still_open: bool, recovery_time_ms: int, recovery_uncertain: bool)` (`recovery_ms = -1` se ancora aperto; con `depth == 0` istanti -1 e tempo 0).
  - `max_drawdown(curve: Curve, percent: bool = False) -> Drawdown`.

- [ ] **Step 1: Test che falliscono** (tick sintetici con prezzi in punti, valori calcolati a mano nel commento)

```python
def test_one_lot_curve_starts_at_zero_and_ends_at_the_realized_net():
    curve = one_lot_curve(ticks, [long_trade], START, LAST)
    assert (curve.utc_ms[0], curve.value[0]) == (START, 0.0)
    assert curve.value[curve.utc_ms == long_trade.exit_ms].tolist() == [long_trade.net_pips]
    assert curve.value[-1] == long_trade.net_pips and curve.utc_ms[-1] == LAST


def test_open_long_is_valued_at_bid_minus_both_commissions():
    # tick a metà vita: bid 108_020, ingresso ask 108_000 → +2,0 pip lordi
    assert curve.value[k] == pytest.approx(2.0 - commission_pips(entry_mid2) - commission_pips(tick_mid2), abs=1e-12)


def test_open_short_is_valued_at_ask(): ...


def test_two_ticks_in_the_same_ms_are_two_points_and_the_exit_ms_is_one(): ...


def test_account_curve_converts_at_the_tick_mid_and_ends_at_net_eur():
    curve = account_curve(ticks, [account_trade], START, LAST)
    assert curve.value[0] == 1000.0
    assert curve.value[-1] == pytest.approx(1000.0 + account_trade.net_eur, abs=1e-9)


def test_unknown_result_is_an_uncovered_stretch_and_leaves_the_balance(): ...


def test_gap_over_15_minutes_inside_a_position_is_uncovered(): ...  # 15 minuti esatti: coperto


def test_max_drawdown_and_recovery_at_equality():
    # valori sintetici 0, 5, 2, 5, 1, 6: picco al primo 5 (t1), calo massimo 4 a t4, recupero a t5 (6 >= 5)
    d = max_drawdown(Curve(t, np.array([0, 5, 2, 5, 1, 6.0]), []))
    assert (d.depth, d.peak_ms, d.trough_ms, d.recovery_ms, d.recovery_time_ms) == (4.0, t[1], t[4], t[5], t[5] - t[1])


def test_drawdown_still_open_runs_to_the_last_point(): ...


def test_percent_and_euro_maxima_can_differ():
    # valori sintetici 100, 50, 1000, 600: in euro 400 da t2 a t3, in percentuale 50 % da t0 a t1
    curve = Curve(t, np.array([100.0, 50.0, 1000.0, 600.0]), [])
    assert (max_drawdown(curve).depth, max_drawdown(curve).peak_ms) == (400.0, t[2])
    assert (max_drawdown(curve, percent=True).depth, max_drawdown(curve, percent=True).peak_ms) == (50.0, t[0])


def test_recovery_right_after_an_uncovered_stretch_is_uncertain(): ...


def test_flat_curve_has_no_drawdown(): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_drawdown.py -v` → FAIL.
- [ ] **Step 3:** implementare `drawdown.py` con operazioni vettoriali per trade (13,6 milioni di tick nel periodo: nessun ciclo Python sui tick). Selezione dei tick di un trade con `np.searchsorted` su `ticks.utc_ms`, come `_life_window`. Il ramo `percent=True` ha un test che fallisce se lo si ignora.
- [ ] **Step 4:** stesso comando → PASS.
- [ ] **Step 5: Commit** `feat: curve tick per tick, drawdown massimo e tempo di recupero (issue #13)`.

### Task 5: Criteri economici dei primi classificati

Criterio 5: «Per ogni primo classificato valutare sul lotto fisso il limite inferiore al 95% della media strettamente positivo e il totale netto positivo dopo aver tolto il 5% dei trade migliori, arrotondando per eccesso il numero da togliere. Riportare l'esito anche se sfavorevole o inconcludente.»

Glossario: Classifica predittiva, Primo classificato, Criteri economici (nuovi), Blocco, Durata dei blocchi, Ricampionamento a blocchi, Estrazione indefinita. ADR: 0009 (decisioni 2, 6, 7), 0015 (decisioni 3–6 e riga 116), 0016 (decisioni 6 e 8), 0019 (D9).

**Files:**
- Modify: `src/forex_prediction/economic_test.py`
- Modify: `src/forex_prediction/reconcile/pipeline.py` (proprietà `economic_intervals`), `src/forex_prediction/pip_blocks.py` (`pip_intervals`)
- Test: `tests/test_economic_test.py`

**Interfaces:**
- Consumes: `known_series`, `weeks_with_known`, `total_weeks` da `pip_blocks.py`; `Pipeline.pip_blocks` (durata della validazione); `BlockInterval` da `blocks.py`; `ranking` di `PredictiveTest`; `executed_trades` da `validation_simulations.py`.
- Produces:
  - `@dataclass(frozen=True) TrimmedTotal(known: int, excluded: int, residual_total: float, reading: str)`; `trimmed_total(net_pips: np.ndarray, share_percent: int = 5) -> TrimmedTotal` (solo i conosciuti; letture `"soddisfatto"`, `"non soddisfatto"`, `"non può sostenere un vantaggio"`).
  - `lower_bound_reading(intervals: tuple[BlockInterval, ...], blocks_with_known: int) -> str` (letture di D9: `"soddisfatto"`, `"non soddisfatto"`, `"dipende dalla durata dei blocchi"`, `"confronto incompleto"`, `"evidenza insufficiente"`).
  - `first_ranked(ranking: list[tuple[int, str, float]]) -> list[str]` (famiglie al posto 1).
  - `@dataclass(frozen=True) EconomicCriteria(family: str, lower_bound: str, trimmed: TrimmedTotal)`; `economic_criteria(families: list[str], intervals: dict[str, tuple[BlockInterval, ...]], trades: dict[str, ExecutedTrades], block_counts: dict[str, int]) -> list[EconomicCriteria]` (serie `"<famiglia> one_lot"`).
  - In `pip_blocks.py`: `pip_intervals(known_by_name: dict[str, tuple[np.ndarray, np.ndarray]], boundaries: list[int], durations: tuple[int, ...], n_resamples: int = N_RESAMPLES, stratified: bool = False) -> dict[str, tuple[BlockInterval, ...]]`, estratta dal ciclo degli intervalli di `pip_blocks` (che la chiama: S20 invariata, provata da `same_code.py` o dai test esistenti), non copiata.
  - `Pipeline.economic_intervals -> dict[str, tuple[BlockInterval, ...]]` (`pip_intervals` sulle sei serie di `pip_series(self.economic_simulations)`, `ECONOMIC_BOUNDARIES`, `self.pip_blocks.duration.durations`).

- [ ] **Step 1: Test che falliscono** (valori sintetici)

```python
@pytest.mark.parametrize(("n", "excluded"), [(1, 1), (20, 1), (21, 2), (60, 3), (61, 4)])
def test_excluded_count_is_rounded_up_in_integers(n, excluded):
    assert trimmed_total(np.ones(n)).excluded == excluded


def test_trimmed_total_drops_the_best_trades():
    t = trimmed_total(np.array([10.0, -1.0, -2.0] + [0.5] * 17))  # n=20, esclude 10.0
    assert (t.excluded, t.residual_total, t.reading) == (1, 5.5, "soddisfatto")


def test_trimmed_total_nonpositive_and_empty_readings(): ...  # residuo 0.0 → "non soddisfatto"; n=1 → "non può sostenere un vantaggio"


def test_unknown_results_are_not_in_the_trimmed_total(): ...  # nan ignorati in n e nella somma


def test_lower_bound_exactly_zero_is_not_satisfied():
    assert lower_bound_reading((interval(lower=0.0),), blocks_with_known=3) == "non soddisfatto"


def test_lower_bound_readings_for_two_durations_and_missing_interval(): ...  # >0 e ≤0 → "dipende…"; nan → "confronto incompleto"


def test_single_block_is_insufficient_evidence(): ...


def test_ties_at_first_place_are_all_evaluated():
    assert first_ranked([(1, "mlp", 0.5), (1, "boosting", 0.5), (3, "logistic", 0.6)]) == ["mlp", "boosting"]
```

Un test sintetico che `pip_intervals` usa le durate ricevute (con `durations=(2,)` l'intervallo ha `weeks == 2`: fallisce se il parametro si ignora). Più un test `slow`: ogni serie di `p.economic_intervals` ha un solo intervallo con `weeks == 1`, cioè la durata di `expected["pip_blocks"]["durations"]`, e `first_ranked(p.predictive_test.ranking) == ["mlp"]` (dal valore `predictive_ranking` già nel file).

- [ ] **Step 2:** `uv run pytest tests/test_economic_test.py -m "not slow" -v` → FAIL.
- [ ] **Step 3:** implementare; il numero di blocchi con conosciuti viene da `assign_blocks` sul layout della durata in gioco (riga 226: «Se provengono da un unico blocco temporale»).
- [ ] **Step 4:** stesso comando → PASS; `-m slow` → PASS.
- [ ] **Step 5: Commit** `feat: criteri economici dei primi classificati (issue #13)`.

### Task 6: Fasi S23–S26 del resoconto finale

Criterio 4: «Riconciliare ingressi e motivi dei salti, costi e swap, risultati conosciuti e sconosciuti, media dei pip netti, perdite realizzate oltre 11 € sul conto, drawdown tick per tick e tempo di recupero. Documentare la copertura incompleta.» E il resoconto di criteri 1, 3 e 5 (riga 224: «riportiamo fianco a fianco numero di trade, pip netti medi e drawdown massimo»).

Glossario: Riconciliazione, Dettaglio della fase, Ingresso saltato, Motivo della differenza, Ingresso comune / ingresso in una sola simulazione, Risultato sconosciuto, Perdita realizzata oltre 11 €, Rollover, e i nuovi del Task 4–5. ADR: 0010 (decisione 5), 0015 (decisioni 7, 8), 0016 (decisione 12), 0017 (decisione 3), 0019.

**Files:**
- Create: `src/forex_prediction/reconcile/economic_test.py`
- Modify: `src/forex_prediction/reconcile/cli.py:33` (`default_stages` concatena `economic_test_stages` dopo `predictive_stages`), `cli.py:54` (`ISSUES` con 13)
- Modify: `tests/expected_issue2.json` (chiavi `economic_signals` completata, `economic_simulations`, `economic_drawdowns`, `economic_criteria`)
- Test: `tests/test_reconcile_economic_test.py`

**Interfaces:**
- Consumes: tutto quanto prodotto dai Task 1–5; `Stage`, `failed_stage`, `rounded` da `reconcile/core.py`; `simulation_problems`, `simulation_counts`, `counts_labels`, `simulations_table`, `pip_series` da `reconcile/economic.py`; `signal_values`, `dev_slice_problems` da `reconcile/predictive.py`; `pip_blocks_table`.
- Produces: `economic_test_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]` con quattro fasi:
  - **S23** «Modelli e segnali del test economico»: `signal_values(p.economic, ECONOMIC_BOUNDARIES)` contro `economic_signals`; problemi da `find_unlisted_gaps` dopo `TEST_END_MS`, `dev_slice_problems(p.predictive, p.economic)`, `economic_fit_problems`; tabella dei tre modelli (famiglia, versione, parametri, esempi di addestramento, segnali previsti).
  - **S24** «Sei simulazioni del test economico»: `simulation_counts` (ingressi, conosciuti, sconosciuti, media, totale; motivi dei salti per simulazione e motivo; ingressi comuni o in una sola simulazione; perdite oltre 11 € sul totale dei conosciuti; saldo finale), commissioni totali in euro e in pip, rollover attraversati e trade con swap sconosciuto; `simulation_problems` come anomalie; chiave `economic_simulations`.
  - **S25** «Drawdown e tempo di recupero»: per le sei curve profondità (pip; euro e percentuale per il conto), istanti di picco, minimo e recupero, tempo di recupero o «ancora aperto», «incerto», numero e durata totale dei tratti scoperti; nel rapporto la sezione «Copertura incompleta» elenca i tratti scoperti, o dice esplicitamente che non ce ne sono. Anomalie: valore finale della curva diverso dal totale netto conosciuto (pip) o dal saldo finale (euro) oltre 1e-9. Chiave `economic_drawdowns`.
  - **S26** «Criteri economici dei primi classificati»: tabella fianco a fianco delle sei simulazioni (trade, pip netti medi, drawdown massimo, riga 224), la tabella degli intervalli delle sei serie (conosciuti, settimane con risultati, settimane totali, media, limiti, estrazioni indefinite, con la durata della validazione), e per ogni primo classificato le due letture con limite inferiore, esclusi e totale residuo. Chiave `economic_criteria`.

- [ ] **Step 1: Test che falliscono**: per ogni fase un test con una `Pipeline` finta (sul modello di `tests/test_reconcile_economic.py`) che verifica `ok` con attesi uguali, `ok == False` e il dettaglio che nomina la voce diversa con attesi diversi, e la nota sulla chiave mancante; per S25 un test che il rapporto contiene «Copertura incompleta» con un tratto scoperto e la frase di copertura completa senza; per S23 un test che una lacuna non elencata dopo `TEST_END_MS` fa fallire la fase. Test di `report_title()` con `#13`.
- [ ] **Step 2:** `uv run pytest tests/test_reconcile_economic_test.py -v` → FAIL.
- [ ] **Step 3:** implementare il modulo sotto circa 500 righe e collegarlo a `default_stages`.
- [ ] **Step 4:** test → PASS. Poi `uv run forex-issue2 reconcile --explain S26`: alla prima esecuzione S23–S26 falliscono per le chiavi mancanti e stampano le tabelle. Controllare che i valori misurati coincidano (9.250 ammessi, ultimo 16:45, 0 indeterminati, 0 rollover attraversati, 0 lacune non elencate); se compare un rollover attraversato o una lacuna non elencata, fermarsi e chiedere. Registrare gli osservati nelle quattro chiavi di `tests/expected_issue2.json` e rilanciare: tutte le fasi OK, codice di uscita 0. Annotare il tempo totale.
- [ ] **Step 5: Commit** `feat: fasi S23–S26 del test economico (issue #13)`.

### Task 7: ADR 0019 e glossario

Glossario: tutti i termini «Da aggiungere» e «Da aggiornare» in apertura, nella forma di `docs/agents/domain.md:10-13`. ADR: 0019 nuovo; 0015 e 0016 (Conseguenze) aggiornati.

**Files:**
- Create: `docs/adr/0019-test-economico-indipendente.md`
- Modify: `docs/GLOSSARY.md`, `docs/adr/0015-sei-simulazioni-e-blocchi-dei-pip.md:114-116`, `docs/adr/0016-classifica-del-test-predittivo.md:122`

- [ ] **Step 1:** scrivere l'ADR 0019 con le decisioni D1–D9 (citazioni della specifica con frammento, ADR 0013), i test che le provano, le misure di questo piano (comando e commit `6811a36`), i risultati di S23–S26 (osservati del Task 6, commit su cui sono girati) e, in Conseguenze, gli esiti dei criteri economici e la riproduzione al segnale sui test rimandata alla issue #44 (il resoconto è definitivo solo dopo la sua chiusura).
- [ ] **Step 2:** voci del glossario (una o due frasi, «Regole di calcolo: ADR 0019, decisione N.»); aggiornare le voci elencate e i rimandi degli ADR 0015 e 0016.
- [ ] **Step 3:** `uv run pytest tests/test_glossary_references.py tests/test_spec_citations.py -v` → PASS.
- [ ] **Step 4: Commit** `docs: ADR 0019 e glossario del test economico (issue #13)`.

### Task 8: Revisione finale e chiusura

- [ ] **Step 1:** revisione dell'intero ramo con `CODING_STANDARDS.md`; correggere i rilievi.
- [ ] **Step 2:** `powershell -File scripts/verifica_chiusura.ps1` (imposta `FOREX_NO_CACHE=1`, lancia `uv run pytest` completo e `uv run forex-issue2 reconcile`): atteso codice di uscita 0, S0–S26 OK.
- [ ] **Step 3:** commento di chiusura sul ticket #13 con l'esito per criterio (anche se sfavorevole o inconcludente, criterio 5) e i comandi PowerShell per riprodurlo:

```powershell
$env:FOREX_NO_CACHE = '1'
uv run pytest
uv run forex-issue2 reconcile --explain S26
```
