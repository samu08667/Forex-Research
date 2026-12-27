# Regole per ogni implementatore di un task

Leggile per intero prima di cominciare (ADR 0022, decisione 3).

## Prima di scrivere

- Il branch è già quello giusto: lavori sul branch corrente, senza cambiarlo e senza push. `config/` resta com'è.
- Il brief finisce con i Global Constraints del piano e le decisioni che il task cita, confermate dall'utente: ti
  vincolano come il testo del task.
- I revisori applicano `CODING_STANDARDS.md`: leggilo. Del glossario (`docs/GLOSSARY.md`) e degli ADR (`docs/adr/`)
  leggi le voci che il brief cita. Di un file lungo leggi prima la mappa (`grep -n '^def \|^class \|^    def '`),
  poi le parti che servono.
- Prima di scrivere una funzione che costruisce un record (`NamedTuple`, dataclass) o ripete un calcolo che esiste
  già, cerca con `grep` la funzione che lo fa e chiamala: due moduli che riempiono gli stessi campi sono una copia.
- Se qualcosa non è chiaro, chiedi prima: report NEEDS_CONTEXT con la domanda.

## Mentre scrivi

- TDD: scrivi il test, guardalo fallire per il motivo atteso, implementa, guardalo passare. Ogni ramo e ogni
  parametro nuovo ha un test che fallisce se il ramo si toglie.
- Prima del report, o della revisione finale se non c'è un report, prova ogni condizione nuova (ramo, filtro,
  parametro), in `src/` e in `scripts/`, con `scripts/mutation_check.py` (uso nella
  docstring): una mutazione che la toglie, con i soli test che la difendono. Una NON RILEVATA chiede un test nuovo; se
  la mutazione non può cambiare nessun risultato, il report dice perché (ADR 0030, decisione 2).
- Itera con i test mirati. I test lenti girano con la cache accesa (ADR 0014); nella verifica di chiusura completa si rinnova solo se un ingresso dell'addestramento è cambiato (ADR 0028).
- Un comando che dura minuti (verifica di chiusura, misure) parte con `run_in_background` e l'uscita in un file di
  `artifacts/`; poi aspetti la notifica di fine (ADR 0025, decisione 5).
- Un test sintetico di una fase di reconcile costruisce il proprio dizionario dei valori attesi.
- Prima del commit: la suite veloce una volta, con il comando di `CLAUDE.md`, `uv run ruff format`,
  `uv run ruff check`.
- Commit con il messaggio del brief, che finisce con la riga di attribuzione del modello che ha scritto il codice: il
  tuo, anche se il dispatch ne nomina un altro.
- Limiti: moduli di `src/` sotto 600 righe, di `reconcile/` circa 500; funzioni fino a 120 istruzioni; nessun nome
  privato importato da un altro modulo. Se un file cresce oltre l'intento del piano, report DONE_WITH_CONCERNS invece
  di ristrutturare.
- Fermati con BLOCKED, riportando istante, campo e valori, davanti a una discrepanza con i valori attesi o con la
  specifica che non sai classificare, e davanti a un'eccezione di calendario nuova: codice di produzione e `config/`
  restano come sono.
- I subagenti li lancia solo chi coordina: la revisione arriva da lì.

## Report

- Il report completo va nel file indicato dal dispatch: che cosa hai fatto, test e risultati, prova del TDD
  (comando ROSSO con l'uscita che fallisce e perché era attesa; comando VERDE con l'uscita), uscita di
  `scripts/mutation_check.py` con almeno una riga per ogni condizione nuova, file cambiati, autorevisione, dubbi.
- Ripreso con i rilievi di una revisione: correggi, rilancia i test che li coprono, aggiungi un report della
  correzione allo stesso file.
- La risposta finale, sotto le 15 righe: stato (DONE | DONE_WITH_CONCERNS | BLOCKED | NEEDS_CONTEXT), commit (SHA
  breve e oggetto), una riga di esito dei test, dubbi, percorso del report.
