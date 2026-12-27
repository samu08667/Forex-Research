# Esecuzione di un piano con subagenti

Vale per chi coordina un piano con `superpowers:subagent-driven-development` (ADR 0022, decisione 3). Le regole del
progetto per i subagenti stanno in due file, uguali per ogni piano: il dispatch le indica per percorso invece di
copiarle.

- Implementatori: `docs/agents/sdd-implementer.md`.
- Revisori dei task: `docs/agents/sdd-reviewer.md`.

## Copertura del ticket

Il piano ha una tabella «Copertura del ticket» con una riga per ogni richiesta di «What to build» e una per ogni criterio
di accettazione, ciascuna con il task che la realizza (ADR 0030, decisione 1). Se il piano restringe una richiesta, la
riga dice che cosa resta fuori e cita la decisione che l'utente ha confermato. Il Task 1 parte quando chi coordina ha
riletto il ticket frase per frase e ogni richiesta ha la sua riga.

## Brief

1. Estrai il task con lo script `task-brief` della skill.
2. Completalo con `uv run python scripts/sdd_brief.py PIANO BRIEF`, dove BRIEF è il percorso o la riga
   `wrote …: N lines` che `task-brief` stampa: aggiunge in fondo i Global Constraints del piano e le decisioni che il
   task cita nella riga `Decisioni: D…`. Il piano ha quindi:
   - una sezione `## Global Constraints`;
   - una sezione che comincia con `## Decisioni`, con una voce `- **DN …` per decisione; quando il numero nell'ADR
     è già deciso, la voce può dirlo: `- **DN titolo → ADR NNNN, decisione M.**` (ADR 0025, decisione 1);
   - in ogni task la riga `Decisioni:`.
3. Il dispatch dà il percorso del brief, del file di regole e del report, e i termini del glossario e gli ADR del
   task (`CLAUDE.md`).

## Revisori

- Il revisore di un task che tocca un ADR o il glossario usa il modello della revisione finale.
- Il pacchetto di revisione si fa sul BASE registrato prima del dispatch dell'implementatore.

## Cache

Durante lo sviluppo i test lenti girano con la cache accesa (ADR 0014). La verifica di chiusura
(`scripts/verifica_chiusura.ps1`) si lancia una volta, dopo la revisione finale e le sue correzioni: nella completa
la cache si rinnova solo se un ingresso dell'addestramento è cambiato (ADR 0028).
