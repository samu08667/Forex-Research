# ADR 0028 — Verifica di chiusura più veloce

Stato: accettata il 2026-12-22, su richiesta diretta dopo la chiusura dell'issue #57. Il ramo parte da `fac0f30`. I valori di `forex-issue2 reconcile` non cambiano.

## Contesto

La verifica completa su `b3243cd` (issue #57) è durata circa 22 minuti e 45 secondi: reconcile 650,7 s, poi pytest 688,2 s. Le cause, misurate:

- reconcile e pytest giravano uno dopo l'altro, quasi sempre su un solo core;
- i modelli si riaddestravano a ogni verifica completa, uno alla volta, anche quando nessun ingresso dell'addestramento era cambiato: circa 460 s fra boosting e MLP;
- i modelli dei due test (predittivo ed economico) non passavano dalla cache, quindi li riaddestrava ogni processo e ogni test che ne aveva bisogno;
- alcuni calcoli ripetevano lavoro inutile, per esempio la maschera delle finestre usabili ricalcolata intera per ogni segnale.

## Decisioni

1. **Calcoli ripetuti tolti, stessi bit.** `compute_thresholds` calcola la maschera delle finestre usabili una volta e la mediana senza i controlli generici di `np.median`; `compute_outcomes_at` cerca le lacune una volta e confronta interi con interi; la correlazione dei rimescolamenti fa le operazioni di `np.corrcoef` senza i suoi controlli. Nessuna regola cambia.
   - Test: `tests/test_windows.py`, `tests/test_outcomes.py`, `test_correlation_has_the_bits_of_corrcoef_without_calling_it`. Ogni ottimizzazione ha un test che fallisce se la si toglie.
2. **Addestramenti in più processi.** `parallel.training_map` distribuisce addestramenti che non condividono stato e hanno ciascuno il proprio seme: il numero di processi cambia solo la durata. Il predefinito sono i processori logici meno due; `FOREX_WORKERS` lo sostituisce. `forex-issue2 train` addestra da zero tutte le famiglie insieme e rinnova la cache.
   - I thread di OpenBLAS restano quelli predefiniti: con `OPENBLAS_NUM_THREADS=1` i pesi della MLP sono identici, ma alcune previsioni cambiano nell'ultimo bit (Prove, punto 3).
3. **I modelli dei due test passano dalla cache.** Riesamina ADR 0014, decisione 8. Le famiglie `predictive` ed `economic` hanno la stessa impronta delle altre, più i modelli di `config/predictive_models.json` (`parameters`). I test sul dataset leggono questi modelli invece di riaddestrarli.
4. **La verifica completa riaddestra solo se serve.** Riesamina ADR 0024, decisioni 2 e 3. I modelli si riusano solo se la cache è, voce per voce, quella di una verifica completa riuscita e registrata, se dataset, Python e librerie sono gli stessi e se nessun ingresso dell'addestramento (moduli delle famiglie, `config/`, `Pipeline`) è cambiato né da quella verifica né rispetto a `main`. In ogni altro caso, e sempre con `-Completa`, `train` riaddestra da zero.
   - `cache-controllo` fallisce se una famiglia da riaddestrare non è stata scritta, se una voce riusata non è quella registrata o se reconcile o pytest scrivono nella cache. Il riepilogo dice quale verifica ha addestrato i modelli.
   - Limite: una causa di differenza fuori dall'impronta (per esempio un altro processore) si vede solo riaddestrando. Per questo c'è `-Completa`.
5. **reconcile e pytest nello stesso momento.** Dopo l'eventuale addestramento, reconcile e pytest partono insieme, e pytest usa più processi (pytest-xdist). `tests/conftest.py` assegna i test che leggono il dataset a gruppi, così i dati non si ricostruiscono in ogni processo.
   - La copertura si misura solo su pytest: le sole righe che reconcile e `train` aggiungevano erano quelle di `reconcile/__main__.py` (Prove, punto 4). Il controllo può solo diventare più severo.
   - I test sul dataset più lunghi sono divisi in parti, e i due che lanciavano lo stesso `reconcile` intero leggono una sola esecuzione; le asserzioni sono le stesse.
   - I test `reconcile_twin` (le fasi da S12 in poi con i modelli letti dalla cache) restano in `uv run pytest`, ma la verifica completa li esclude: nello stesso momento reconcile esegue tutte le fasi con i modelli della stessa cache, e `cache-controllo` prova che non ha addestrato.

## Prove

Misure del 2026-12-22 su un Ryzen 7 5800X (8 core), un campione ciascuna, con `powershell -File scripts/verifica_chiusura.ps1`.

1. **Durata della verifica completa.**

   | | Prima (`b3243cd`) | Con riaddestramento (`4c0de71`) | Con modelli riusati |
   | --- | --- | --- | --- |
   | addestramento | dentro reconcile | 68,6 s | - |
   | reconcile | 650,7 s | 92,2 s | 88,1 s |
   | pytest | 690,0 s | 95,3 s | 92,5 s |
   | totale | circa 1.365 s | 176,6 s | 102,4 s |

   Su `4c0de71`: 1463 test passati, 33/33 fasi OK, copertura 100%. Questo ramo cambia ingressi dell'addestramento, quindi riaddestra sempre: il caso con i modelli riusati è misurato con `MAIN_BRANCH = "HEAD"` in `scripts/chiusura.py`, modifica temporanea e non salvata. In quella corsa falliscono solo i 4 test di `tests/test_chiusura.py` che fissano il confronto con `main`.
2. **Stessi risultati.** Finestre, candidati, esiti (anche con `inclusive=False`) e feature dei tre periodi hanno le stesse impronte SHA-256 prima e dopo la decisione 1, e le voci di logistica, boosting e MLP addestrate in parallelo sono identiche bit per bit a quelle scritte in serie su `b3243cd`. Confronti fatti una volta con script non versionati. Restano a difenderli `tests/test_parallel.py` e i test della decisione 1, su dati sintetici, e i valori attesi di reconcile. Per i modelli dei due test non esisteva una voce precedente: valgono i valori attesi di S22 e S23.
3. **Thread di OpenBLAS.** Con 2, 4 e il numero predefinito di thread la MLP trend a 16 neuroni coincide bit per bit con la voce precedente; con 1 i pesi coincidono e le previsioni differiscono al più di 1,1e-16. Misura fatta una volta, script non versionato.
4. **Copertura.** Nella prima verifica con questo codice, ancora con reconcile e `train` sotto coverage, gli archi presenti nei loro dati e non in quelli di pytest erano quattro, tutti di `reconcile/__main__.py`.

## Conseguenze

- L'obiettivo di un minuto non è raggiunto. Le due catene più lunghe, reconcile e i test sui due periodi, durano circa 90 s ciascuna mentre girano insieme; aggiungere processi non le accorcia.
- Un ticket che cambia un ingresso dell'addestramento paga circa 70 s in più.
- Le righe di `reconcile/__main__.py` cambiate in un ramo risultano scoperte: serve un test.
