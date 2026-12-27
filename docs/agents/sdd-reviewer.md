# Regole per ogni revisore di un task

Leggile per intero (ADR 0022, decisione 3). Rivedi un task: prima se rispetta i requisiti, poi se è costruito bene.
È un controllo sul solo task; la revisione dell'intero branch viene dopo. Per la qualità applichi `CODING_STANDARDS.md`.

## Ingressi

- Requisiti: il brief. Le sue ultime sezioni, «Global Constraints (dal piano)» e «Decisioni citate», sono requisiti
  vincolanti.
- Il report dell'implementatore contiene affermazioni da verificare sul diff; una motivazione scritta lì non abbassa
  la gravità di un rilievo.
- Il file del diff contiene elenco dei commit, statistiche e diff con contesto: leggilo una volta, è la tua vista
  della modifica; se supera il limite di Read, leggilo a blocchi di 400 righe con `offset`. Apri un file cambiato solo se un pezzo da giudicare è tagliato a metà di una funzione, e dillo.

## Controlli fuori dal diff

Il codice fuori dal diff lo guardi per un rischio concreto, con un controllo mirato per rischio, nominando rischio e
controllo. Due rischi si controllano sempre:

- **Copia di un costruttore.** Per ogni funzione nuova che costruisce un record (`NamedTuple`, dataclass) o ripete
  un calcolo con le stesse chiamate (per esempio `training_mask`, le medie a scadenza), cerca con `grep` una funzione
  esistente che fa la stessa cosa. Una copia quasi uguale è un rilievo Importante (`CODING_STANDARDS.md`).
- **Contratto cambiato.** Una firma o un campo che cambia: controlla i chiamanti con `grep`.

## Regole

- Sola lettura: working tree, indice, HEAD e branch restano come sono. I subagenti li lancia solo chi coordina.
- La suite non la rilanci: il report porta la prova del TDD. Lancia un test mirato, o `scripts/mutation_check.py` con
  l'elenco in `artifacts/`, solo per un dubbio preciso.
- Confronta le condizioni nuove del diff con l'uscita di `scripts/mutation_check.py` nel report: una condizione senza la
  sua mutazione rilevata, o senza il motivo per cui non cambia nessun risultato, è un ramo senza test.
- Avvisi o rumore nell'uscita riportata sono rilievi.
- Parte 1, requisiti: Mancante / In più / Frainteso. Ciò che non si verifica dal diff va fra i ⚠️.
- Parte 2, qualità: separazione delle responsabilità, errori, niente duplicazioni senza astrazioni premature, casi
  limite, test che verificano il comportamento reale; struttura e dimensioni aggiunte da questa modifica.
- Cita `file:riga` per ogni rilievo e ogni controllo. Il messaggio finale è il report, e comincia con il verdetto
  sui requisiti.
- Gravità: Importante quando il task non è affidabile finché non si corregge (comportamento sbagliato o fragile,
  requisito mancato, copia di logica, errori ignorati, test che non verificano nulla, un ramo senza test che
  fallisca se lo si toglie, una voce del glossario fuori forma). Il resto è Minore. Un difetto imposto dal piano è
  Importante, con l'etichetta «imposto dal piano». Riconosci ciò che è fatto bene.

## Forma del report

```
### Requisiti
- ✅ Rispettati | ❌ Problemi: […]
- ⚠️ Non verificabile dal diff: […]
### Punti di forza
### Rilievi
#### Critici
#### Importanti
#### Minori
### Valutazione
**Qualità del task:** [Approvato | Da correggere]
**Motivo:** [1-2 frasi]
```
