# ADR 0029 — Meno documenti per ticket e test veloci in parallelo

Stato: accettata il 2026-12-23, su richiesta diretta prima dei ticket #58-#66. Il ramo parte da `8df94c3`. Il comportamento di `forex-issue2` non cambia.

## Contesto

I ticket #58-#66 sono analisi retrospettive sullo stesso campione. `CLAUDE.md` chiedeva una voce di glossario per ogni termine nuovo del ticket e un ADR per ogni decisione: con nove analisi si scriverebbero molte voci e molti ADR che valgono per un solo resoconto. Le retrospettive hanno inoltre aggiunto controlli automatici quasi a ogni ticket (ADR 0017, 0018, 0020, 0022 e 0025).

L'hook `.githooks/pre-push` e la CI eseguivano i test veloci in un solo processo. La verifica di chiusura usa già più processi (ADR 0028, decisione 5).

## Decisioni

1. **Glossario: solo i termini nuovi usati nel codice.** Un termine che compare solo nel ticket o nel resoconto si spiega nel resoconto.
2. **ADR: solo per una regola valida anche fuori dal ticket.** Si scrive quando la regola si cambia o si fissa. Metodo, scelte e risultati di una singola analisi stanno nel suo resoconto in `docs/research/`. Le prove del resoconto seguono ADR 0020 come quelle di un ADR: comando, commit, script committato prima di citarlo.
3. **Retrospettive: nessun nuovo controllo automatico fino alla chiusura del #66.** Fa eccezione un errore che ha cambiato, o avrebbe cambiato, un numero. I controlli esistenti restano tutti attivi.
4. **Test veloci in quattro processi nell'hook e nella CI.** Il comando è `uv run pytest -q -n 4 --dist loadgroup --no-loadscope-reorder -m "not archive and not source"`. Le opzioni di distribuzione sono quelle di `scripts/verifica_chiusura.ps1`, perché `tests/conftest.py` ordina i gruppi e xdist non deve riordinarli. Il numero di processi è fisso, uguale nei due punti: quattro è il valore misurato qui sotto.

Restano invariati il piano approvato prima del codice, lo stop davanti a un'eccezione di calendario non elencata, la revisione finale, la verifica di chiusura e ADR 0020.

## Prove

Misure in un container Linux a 4 core sul commit `8df94c3`, un campione ciascuna.

| Comando | Esito | Durata |
| --- | --- | --- |
| `uv run pytest -q -m "not archive and not source"` | 1375 passati | 97,85 s |
| `uv run pytest -q -n 4 --dist loadgroup --no-loadscope-reorder -m "not archive and not source"` | 1375 passati | 39 s |

Il tempo su Windows, dove gira l'hook, non è misurato. Non è misurato nemmeno quello del runner di GitHub.

## Conseguenze

- Le regole 1-3 stanno in `CLAUDE.md`; la 2 anche in `docs/agents/domain.md`. Gli ADR e le voci di glossario già scritti restano come sono.
- Chi cerca il metodo di un'analisi dei ticket #58-#66 lo trova nel resoconto, non negli ADR.
- Un difetto di processo che non tocca i numeri può ripetersi fino al #66: lo prende la revisione, non un controllo nuovo.
- Su una macchina con meno di quattro core il guadagno può sparire. In quel caso si misura e si cambia il numero nei due punti.
