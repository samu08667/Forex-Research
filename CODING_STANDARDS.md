# Standard di revisione

Regole che chi fa una revisione applica a ogni diff. Quelle meccaniche le
controllano già `ruff` e i test (hook `.githooks/pre-push` e CI): qui restano le
scelte di giudizio. Per ogni violazione cita file e riga. Forma e lunghezza
delle righe le impongono `ruff format` e `ruff check`: non sono rilievi.

## Codice

- Identificatori in inglese; docstring e commenti in italiano.
- Le copie di una funzione di primo livello (stesso corpo, anche con altri nomi degli
  argomenti o un'altra docstring) le trova `tests/test_no_duplicate_functions.py`
  (ADR 0018, ADR 0020). Qui resta il giudizio
  sugli helper quasi uguali (per esempio fra `logistic.py`, `boosting.py` e `mlp.py`):
  si importano o si spostano in un modulo comune, non si copiano. Una copia quasi
  uguale è un rilievo Importante, non minore; se le copie differiscono in un valore
  (per esempio i decimali), si unificano con quel valore come parametro.
- Un record di `src/` con almeno 8 campi costruito in più moduli lo trova
  `tests/test_single_constructor.py` (ADR 0022, decisione 1). Restano al giudizio i record
  più piccoli e i calcoli ripetuti con le stesse chiamate (per esempio due funzioni che
  preparano `training_mask` e le medie a scadenza): per ogni funzione nuova di questo tipo
  si cerca con `grep` quella esistente, anche fuori dal diff.
- I valori attesi (conteggi, Brier) stanno solo in `tests/expected_issue2.json`;
  i test che li usano li leggono da lì. Un test con valori sintetici lo dice in un commento.
  Un test sintetico di una fase di reconcile costruisce il proprio dizionario dei valori
  attesi: se parte da quello reale togliendo o cambiando chiavi, si rompe quando un task
  registra un valore nuovo.
- Un'asserzione verifica il valore atteso, non una proprietà che anche un
  risultato sbagliato soddisferebbe.
- Un'ottimizzazione (taglio di una finestra, cache, filtro anticipato) ha un
  test che fallisce se la si toglie: i risultati identici non bastano a difenderla.
- Una cache o un valore memorizzato si rivede chiedendo quale stato ha prodotto
  il valore e se la chiave descrive proprio quello: codice caricato e non codice
  su disco, file letti durante il calcolo, variabili d'ambiente.
- Un test che prova un ramo o un parametro fallisce se quel ramo si toglie o il
  parametro si ignora. Un test prescritto dal piano che non lo fa è comunque un rilievo.
  Le righe e i rami del diff che nessun test esegue li trova la copertura di
  `scripts/verifica_chiusura.ps1` (ADR 0022, decisione 4); qui resta il test che passa sul
  ramo ma non fallirebbe se lo si togliesse, e lo prova `scripts/mutation_check.py`
  (ADR 0030, decisione 2).
- Una fase di reconcile confronta il valore atteso con una quantità calcolata dai dati per una
  strada che il valore atteso non alimenta. Un controllo vero per costruzione (una somma dei
  valori attesi, un'uguaglianza fra due conteggi dello stesso insieme) è un rilievo, anche
  quando lo prescrive il piano.
- Se sui dati reali una fase di reconcile prende un solo ramo (per esempio tutti
  i candidati in versione base), il ramo opposto ha un test sintetico: la fase
  verde non lo prova.

## Glossario e ADR

- Una voce di `docs/GLOSSARY.md` ha la forma descritta in `docs/agents/domain.md:10-13`;
  una voce che non la rispetta è un rilievo. Le quantità (soglie, esempi numerici) nel testo
  di una voce le trova `tests/test_glossary_quantities.py` (ADR 0022, decisione 2).
- Ogni prova citata in un ADR (varianti confrontate, conteggi, tempi) indica il
  test o il comando che la riproduce e il commit su cui è girata, da confrontare
  con i commit del diff (i test raccolti a un commit li conta
  `scripts/collect_count.ps1`). Una prova girata sul commit che aggiunge l'ADR lo cita
  come «il commit che aggiunge questo ADR» (lo trova
  `git log --diff-filter=A -- docs/adr/NNNN-*.md`), perché il suo SHA non esiste
  ancora mentre si scrive. Un file in `artifacts/` (fuori da git) si
  cita solo se è l'uscita della corsa che dà il risultato affermato: una corsa
  precedente o fallita si cita solo come tale. Un'affermazione senza prova si
  riformula come scelta, con la motivazione.
- Un nuovo ADR che riguarda un termine del glossario compare nella voce di quel
  termine («Codice: ADR N»). Un elenco di file in un ADR (importatori, chiamanti)
  è completo e cita il `grep` che lo produce. Nomina file e funzioni, senza numeri di
  riga: le righe le dà il `grep`, e scritte nell'ADR invecchiano al primo diff del file.
- Una decisione che contraddice un ADR esistente lo cita e spiega perché lo riesamina.
- Una citazione nuova della specifica in un ADR porta il frammento del testo citato
  (ADR 0013, decisione 3); numero e frammento li controlla `tests/test_spec_citations.py`.
