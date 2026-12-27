> **Documento storico.** Sono le istruzioni con cui gli agenti hanno lavorato nel repository privato originale. Il
> progetto è chiuso: ticket, dataset e archivio non fanno parte di questa copia, quindi le procedure che li usano non
> si possono eseguire qui. Per i controlli disponibili vedi `README.md`.

## Agent skills

### Issue tracker

Ticket e specifiche si gestivano su GitHub Issues nel repository privato. Prima di leggere o commentare un ticket con `gh`,
leggi `docs/agents/issue-tracker.md`.

### Triage labels

Per classificare i ticket, usa le cinque etichette descritte in
`docs/agents/triage-labels.md`.

### Domain docs

Prima di toccare un'area del progetto leggi `docs/agents/domain.md`: glossario
(`docs/GLOSSARY.md`) e ADR (`docs/adr/`) sono la fonte unica di termini e
regole, con qualunque skill si lavori (anche Superpowers).

### Revisione

Chi rivede un diff (subagente revisore compreso) applica `CODING_STANDARDS.md`.

### Revisione finale doppia: Opus e Astra (in prova)

Quando hai finito una modifica al codice non banale, e prima di dichiararla
conclusa, chi coordina la fa rivedere a Opus e ad Astra, separatamente. In un ticket
la doppia revisione è la revisione finale sull'intero diff, prima di
`scripts/verifica_chiusura.ps1`; le revisioni dei singoli task restano come sono.

1. Fissa il diff in un commit e scrivi un solo brief per entrambi: richiesta
   originale o ticket, commit di partenza e finale, test eseguiti con l'esito, termini
   del glossario e ADR che riguardano la modifica. Chiedi di applicare
   `CODING_STANDARDS.md`, di segnalare solo problemi concreti con file, riga e gravità
   (Critico, Importante, Minore), e di non modificare nulla né avviare altri agenti.
2. Avvia prima Astra, con `delegate_task` di T3 Code: `mode` "async", `role` "review",
   `target` con `providerInstanceId` "codex", `model` "gpt-6.3-astra" e `options`
   `{"reasoningEffort": "high"}`. Poi avvia Opus, con un subagente nuovo e lo stesso
   brief. Nessuno dei due riceve i rilievi dell'altro.
3. Non correggere nulla finché non hai entrambi i report. Un rilievo è valido solo con
   una prova: un test che fallisce, un comando con la sua uscita, o il testo del ticket,
   della specifica o di un ADR che il codice contraddice. Se scarti un rilievo Critico
   o Importante, mostralo all'utente con il motivo: decide l'utente.
4. Prima di correggere, registra l'esito in `docs/research/prova-revisori.md`, con le
   regole scritte lì. Poi correggi insieme tutti i rilievi validi.
5. Fai al massimo un secondo giro, solo se le correzioni sono sostanziali, con chi ha
   trovato il problema più grave. I suoi rilievi non entrano nel registro.
6. Se `delegate_task` o Astra non sono disponibili, dillo all'utente: non
   sostituirla con un altro modello. Quella modifica non entra nel registro.

Chi tenere, e quando deciderlo, lo stabilisce l'utente: riporta i totali quando li chiede.
Salta la doppia revisione per domande, sola documentazione e modifiche minime. Se sei
un subagente o un revisore, non avviarla.

## Convenzioni di lavoro

- Parti dal ticket e dal codice esistente; della
  specifica madre #1 leggi le sezioni che il ticket tocca (`docs/primo-esperimento.md`;
  indice con `grep -n '^#'`). Di un file lungo leggi prima la mappa
  (`grep -n '^def \|^class \|^    def '`; di un ADR
  `grep -no '^## .*\|^[0-9]*\. \*\*[^*]*\*\*' docs/adr/NNNN-*.md`), poi le parti che servono. Fermati al
  piano per la revisione prima di scrivere codice, dopo `uv run ruff format` sul
  piano (l'hook pre-commit controlla anche i blocchi di codice dei file `.md`).
- Il ticket lo leggi tu per intero; specifica, ADR e codice esistente li raccoglie
  un subagente Explore con le mappe qui sopra. Il suo riassunto, sotto le 150 righe,
  cita testualmente con il numero di riga i soli passaggi su cui il piano decide ed
  elenca in una riga ciascuna le sezioni lette e scartate, con il motivo. Prima di
  scrivere il piano rileggi le righe citate.
- Un ticket che sposta codice senza cambiarne la logica lo prova con
  `scripts/same_code.py` (ADR 0011).
- Le citazioni «riga N della specifica» nel codice e negli ADR rimandano a
  `docs/primo-esperimento.md` e portano un frammento del testo citato
  (`riga 532: «…»`, ADR 0013); l'indice delle sezioni si ottiene con `grep -n '^#'`.
- In `docs/GLOSSARY.md`, nel formato di `docs/agents/domain.md`, entrano solo i
  termini nuovi usati nel codice, non tutti quelli del ticket (ADR 0029).
- Un nuovo ADR si scrive solo quando si cambia o si fissa una regola valida anche
  fuori dal ticket; in quel caso serve anche se una skill salva già specifiche o
  piani altrove (per esempio `docs/superpowers/`). Metodo, scelte e risultati di
  una singola analisi stanno nel suo resoconto in `docs/research/` (ADR 0029).
- Fino alla chiusura del #66 una retrospettiva non aggiunge nuovi controlli
  automatici, salvo per un errore che ha cambiato, o avrebbe cambiato, un numero
  (ADR 0029).
- Il brief di ogni subagente riporta i termini del glossario e gli ADR che
  riguardano il suo compito. Per scrivere o eseguire un piano con subagenti, leggi
  prima `docs/agents/sdd.md`; se il codice lo scrivi tu, leggi prima le sezioni «Prima di
  scrivere» e «Mentre scrivi» di `docs/agents/sdd-implementer.md`.
- I valori attesi (conteggi, Brier) stanno in `tests/expected_issue2.json`.
- Una regola che la specifica non fissa va decisa provando le varianti contro i
  conteggi della specifica e registrata con le prove: in un nuovo ADR numerato se
  vale anche fuori dal ticket, altrimenti nel resoconto dell'analisi.
  Anche le soglie e i tempi che un piano fissa si misurano prima di scriverli, i
  tempi in un processo da solo, e così un valore di `tests/expected_issue2.json` che il
  piano usa con un significato diverso da quello della sua chiave.
  Una prova in un ADR o in un resoconto dà il comando e il commit su cui gira; lo
  script di misura si committa prima di citarlo (ADR 0020).
- Se i tick mostrano un'eccezione di calendario non elencata nella specifica,
  fermati e chiedi: non aggiungerla da solo a `config/calendar_exceptions.csv`.
- Prima di chiudere un ticket, oltre all'hook `.githooks/pre-push`, deve
  passare la verifica di chiusura, `powershell -File scripts/verifica_chiusura.ps1`
  (codice di uscita 0): lanciala dopo la revisione finale e le sue correzioni.
  Lo script sceglie da solo (ADR 0023) la verifica completa (i modelli
  si riaddestrano solo se un loro ingresso è cambiato, poi reconcile e pytest
  girano insieme, ADR 0028;
  copertura del diff) o quella incrementale, che riusa reconcile dell'ultima
  completa registrata; `-Completa` forza la completa.
- Durante lo sviluppo la suite veloce è
  `uv run pytest -q -n 4 --dist loadgroup --no-loadscope-reorder -m "not slow"`: gira in
  quattro processi (ADR 0030) e salta i test che addestrano i modelli. La cache in
  `data/cache/` (ADR 0014) evita di riaddestrare fra un processo e l'altro.
- Nel commento di chiusura di un ticket riporta la prima riga del riepilogo della
  verifica di chiusura, l'esito per criterio e i comandi PowerShell per riprodurlo.
- Il dataset `data/eurusd` non è in git. Nell'originale si ricostruiva con
  `uv run forex-issue2 ingest`; in questa copia il comando è disabilitato.
