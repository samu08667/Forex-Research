# ADR 0013 — Citazioni della specifica controllate da un test

Stato: accettata il 2026-12-06, dopo la retrospettiva dell'issue #10. Il comportamento di `forex-issue2` non cambia: l'ADR registra un controllo di sviluppo.

## Contesto

Codice, test e ADR citano la specifica per numero di riga («riga 532 della specifica»): circa 240 citazioni prima di questo ADR. Nessun controllo le verificava. Nell'issue #10 il piano citava la `riga 513` (vuota) per la frase della riga 532 («ripetiamo il calcolo di alcuni segnali di validazione»), e l'errore è passato nella docstring di `candidate_models.py`; l'ADR 0012 citava la `riga 412` per la riga di tabella che sta alla 413. Le revisioni dei singoli task non li hanno visti: li ha trovati la revisione finale del branch, con una tornata di correzioni in più.

## Decisioni

1. **Ogni riga citata esiste e non è vuota.** `tests/test_spec_citations.py` legge le citazioni `riga N`, `righe N–M` ed elenchi (`righe 96 e 330`, `righe 342, 394–400 e 416`) in `src/`, `tests/`, `docs/adr/` e `docs/GLOSSARY.md`. Per ogni riga citata (gli estremi, per un intervallo) controlla che esista e non sia vuota né un separatore di tabella. Uno scarto di una riga in un paragrafo cade quasi sempre sulla riga vuota fra due paragrafi: è il caso della `riga 513`.
2. **Frammento del testo citato.** Subito dopo la citazione, anche dopo «della specifica», si può scrivere un frammento fra virgolette basse: `riga 532: «ripetiamo il calcolo di alcuni segnali di validazione»` o `riga 413 («Mag–lug 2025»)`. Il test controlla che il frammento compaia nella riga citata o in una dell'intervallo, a meno di enfasi markdown e spazi. È il controllo che ferma lo scarto fra due righe piene, come 412 e 413.
3. **Frammento obbligatorio in `src/` e `tests/`, richiesto per le citazioni nuove degli ADR.** Le 19 citazioni di codice e test hanno ora il frammento, e il test lo impone. Le circa 220 citazioni degli ADR esistenti restano senza: aggiungerlo a ognuna riscriverebbe la prosa di undici ADR per un controllo che la decisione 1 copre già in parte. Una citazione nuova in un ADR porta il frammento; lo controlla chi rivede (`CODING_STANDARDS.md`).
4. **Impronta della specifica.** Il test confronta lo SHA-256 del testo di `docs/primo-esperimento.md`, con i fine riga normalizzati (CRLF su Windows, LF in CI), con `SPEC_SHA256`. Se la specifica cambia, le righe possono spostarsi: il test fallisce finché qualcuno non ricontrolla le citazioni e aggiorna l'impronta.
5. **Le righe di altri file si citano come `file.py:N`.** La parola «riga» resta alla specifica. L'ADR 0006 citava due righe del sorgente di scikit-learn con `riga 623` e `riga 1335`; ora usa `_multilayer_perceptron.py:623` e `:1335`.
6. **Il codice inline non è una citazione.** Un testo fra backtick, come `riga 513` in questo ADR, è un esempio: il test lo salta, così un ADR può citare una citazione sbagliata.
7. **I piani in `docs/superpowers/` restano fuori.** Lì «riga» indica spesso righe di altri file (per esempio `reconcile.py` nel piano dell'issue #27). Un errore del piano viene fermato quando passa nel codice o in un ADR.

## Conseguenze

- Il test gira con `pytest -m "not archive and not source"`, quindi nell'hook `pre-push` e nella CI, in meno di un secondo.
- Una modifica della specifica richiede un passaggio in più: ricontrollare le citazioni e aggiornare `SPEC_SHA256`.

## Prove

- `uv run pytest tests/test_spec_citations.py`: 10 test passano. Cinque usano una specifica sintetica di cinque righe e provano riga vuota, riga oltre la fine, separatore di tabella, frammento sulla riga sbagliata e frammento in un intervallo; due provano la lettura delle forme di citazione e il codice inline.
- Con `riga 513`, `riga 531` o `riga 533` al posto di `riga 532` in `src/forex_prediction/candidate_models.py`, il test fallisce: riga vuota e frammento assente.
