# GitHub Issues

Usa GitHub CLI (`gh`) dalla cartella del progetto. Prima di creare il primo
ticket della sessione, verifica con `gh repo view --json nameWithOwner` che
la destinazione sia il repository privato del progetto.

- Per pubblicare un ticket o una specifica, usa
  `gh issue create --title "Titolo" --body-file testo.md`.
- Per leggere un ticket con la discussione, usa
  `gh issue view <numero> --json title,body,comments` (`--comments` con gh 2.105.0 non
  stampa nulla ed esce con 0); per un campo solo, `--json` con `--jq`
  (per esempio `gh issue view <numero> --json body --jq .body`), senza passare da Python.
- Un criterio di accettazione che chiede l'esito di un comando riporta l'uscita
  osservata lanciandolo prima di pubblicare il ticket, oppure dice «da verificare»
  e chi scrive il piano lo lancia per primo.
- Per cercare i ticket aperti, usa `gh issue list --state open`.
  Aggiungi `--label` per filtrare per etichetta.
- Per applicare o rimuovere un’etichetta, usa `gh issue edit <numero>`
  con `--add-label` o `--remove-label`.
- Per collegare un ticket a un ticket padre, usa
  `gh issue edit <padre> --add-sub-issue <figlio>`.
- Per registrare una dipendenza, usa
  `gh issue edit <ticket> --add-blocked-by <bloccante>`.
  Il ticket è sbloccato quando tutti i suoi bloccanti sono chiusi.
- Per chiudere un ticket, registra prima l’esito con
  `gh issue comment <numero> --body-file esito.md`, poi chiudilo. Se una PR
  con «Closes #<numero>» lo chiude al merge, il commento va pubblicato prima
  del merge; senza PR, esegui `gh issue close <numero>` dopo il commento.
- I controlli della CI compaiono qualche secondo dopo `gh pr create`: se
  `gh pr checks <n> --watch` risponde «no checks reported», rilancialo.
- Per il merge di una PR, esci prima dal suo branch: `git switch main`,
  `gh pr merge <n> --merge --delete-branch` (cancella il branch remoto e
  quello locale), `git pull --ff-only`.

PRs as a request surface: no.
