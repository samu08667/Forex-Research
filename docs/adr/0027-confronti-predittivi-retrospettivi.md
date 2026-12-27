# ADR 0027 — Confronti predittivi retrospettivi e riferimenti con la distanza (issue #57)

Stato: accettata il 2026-12-22 (issue #57). Le decisioni 1–6 sono quelle del piano (`docs/superpowers/plans/2026-12-22-issue-57-confronti-predittivi.md`, D1–D6), approvato prima del codice.

## Contesto

L'issue #57 chiede di spiegare perché la MLP è prima fra i candidati mentre il riferimento per fascia oraria ha un Brier più basso sul test predittivo, e di rifare con codice versionato i confronti esplorativi dell'analisi dell'11 dicembre (`docs/analisi-dati-test-2026-12-11.md`, rilievi 2, 3 e 10) e del Research Plan (`docs/research/research-plan.md`, sezione 3.1). I risultati del test erano già noti quando questi confronti sono stati scelti. La classifica (ADR 0016), la scelta delle versioni (ADR 0009) e le fasi S0–S32 (ADR 0026) non cambiano.

La specifica (`docs/primo-esperimento.md`) fissa:

- riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano.»
- riga 216: «eseguiamo 10.000 ricampionamenti a blocchi per ciascun confronto di Brier»
- riga 538: «Se comprende zero, il confronto è inconcludente.»

## Decisioni

1. **Segno.** «A meno B» è `Brier_A − Brier_B` segnale per segnale: una media positiva favorisce B. Le coppie sono boosting meno MLP, logistica meno MLP, logistica meno boosting; riferimento principale meno ciascun candidato; riferimento per fascia meno ciascun candidato; riferimento principale meno riferimento per fascia. `aligned_scores` rifiuta con `ValueError` istanti o esiti diversi fra i previsori.
2. **Livelli.** Ogni riga porta il suo livello. *Primario*: riferimento principale meno candidato sul test predittivo, alla durata scelta in validazione (ADR 0016, decisione 8). *Secondario fissato prima*: base meno trend di boosting e MLP sul test predittivo, alla stessa durata (ADR 0009, decisione 11). L'intervallo base meno trend della logistica sul test è retrospettivo: per la logistica il protocollo chiede la sola differenza delle medie. *Regola di scelta*: base meno trend in validazione, alla stessa durata (ADR 0009, decisione 8). *Retrospettivo*: tutto il resto, comprese le altre durate degli stessi confronti. Un confronto retrospettivo è esplorativo e non cambia nessuna decisione.
3. **Intervalli.** `paired_comparison` senza modifiche: 10.000 estrazioni, un `default_rng(42)` nuovo per intervallo, ricampionamento senza strati, blocchi di 1, 2 e 4 settimane che non attraversano i trimestri, estrazioni indefinite contate. Nessuna correzione per confronti multipli: il resoconto lo dichiara.
4. **Classi di distanza.** I bordi sono i quantili `k/n` (interpolazione lineare di numpy) della distanza sugli esempi di `training_rows`, cioè con esito noto strettamente prima del confine. Si ricalcolano a ogni confine e sono gli stessi per tutte le fasce. Inizio incluso e fine esclusa: una distanza uguale a un bordo va nella classe superiore. Le classi estreme sono aperte. Fra due bordi coincidenti la classe resta vuota; si riporta il numero di bordi distinti.
5. **Celle vuote.** Un segnale da valutare in una classe, o in una cella di fascia e classe, senza esempi di addestramento è un `ValueError`, come per il riferimento per fascia (ADR 0016, decisione 5). Nessun ripiego e nessuna lisciatura: un ripiego sarebbe un altro previsore. Si riporta la più piccola cella con segnali da valutare.
6. **Periodi.** Validazione, test predittivo e date del test economico hanno gli stessi riferimenti: principale, per fascia, per distanza, per fascia e distanza, con 5 classi; 3 e 10 classi sono la sensibilità, riportata in tutti e tre i periodi. Sulle date economiche si aggiungono i Brier dei tre candidati. I rendimenti non entrano in queste tabelle.

## Risultati

Le tabelle stanno in `docs/research/predictive-comparisons.md`. In breve:

- La classifica resta MLP, boosting, logistica. Il confronto primario favorisce ogni candidato sul riferimento principale a 1, 2 e 4 settimane.
- Sul test predittivo sono inconcludenti tutti i confronti fra candidati e tutti quelli fra riferimento per fascia e candidati, alle tre durate. In nessun periodo la lettura di un confronto cambia con la durata.
- In validazione base meno trend è inconcludente per le tre famiglie anche a 2 e 4 settimane: la scelta della versione base non dipende dalla durata.
- Il riferimento per fascia e distanza con 5 classi è peggiore del riferimento per fascia nei tre periodi. Con 3 classi in validazione è migliore (0,58557 contro 0,58713), sul test predittivo l'ordine si inverte. Sulle date economiche i due distano 0,00010 e l'ordine dipende dalla regola dei pareggi.

## Prove

- **Misure:** `uv run python scripts/predictive_comparisons.py` sul commit `686ca69`, senza modifiche non salvate, scrive `artifacts/issue57/results.md`. Lo script si ferma se i Brier dei modelli e dei due riferimenti originali non sono identici a quelli di `Pipeline.predictive_test`. Estrazioni indefinite: 0 in ogni confronto.
- **Ripetibilità:** la stessa corsa con `OMP_NUM_THREADS` e `OPENBLAS_NUM_THREADS` a 4 e a 1 dà un file identico. Dura circa 90 secondi, quasi tutti nei nove addestramenti dei due test: il processo a parte per le date economiche ne risparmia pochi.
- **Pareggi (decisione 4):** la regola riproduce tutte le otto cifre con la distanza registrate nel Research Plan. La variante opposta (`side="left"` in `distance_bin`) no: cambiando quel solo argomento su `686ca69` e rilanciando lo script, la validazione con 5 classi dà per esempio 0,58668 invece di 0,58732 per fascia e distanza. Con 3 classi sulle date economiche dà 0,58357, sotto lo 0,58374 del riferimento per fascia; con la regola adottata è 0,58384.
- **Celle (decisione 5):** nessun segnale cade in una cella vuota; la più piccola cella usata ha 131 esempi (validazione, 10 classi).
- **Test sintetici:** `uv run pytest tests/test_distance_references.py tests/test_predictive_comparisons.py`. Coprono pareggi, bordi coincidenti, esito noto al confine, celle vuote, segno, livelli, disallineamenti, trimestri ed estrazioni indefinite.

## Conseguenze

- `docs/research/research-plan.md`, sezione 3.1, rimanda ai risultati verificati e dichiara l'eccezione delle 3 classi in validazione. Nessuna cifra è cambiata.
- Nessun modulo che addestra è cambiato, e nessuna fase di `forex-issue2 reconcile` si aggiunge: i confronti retrospettivi non diventano valori attesi.
