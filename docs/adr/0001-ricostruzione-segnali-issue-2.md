# ADR 0001 — Ricostruzione dei segnali di validazione (issue #2)

Stato: accettata il 2026-12-01, a valle della riproduzione dei 18.844 segnali e del Brier storico.

## Contesto

L'issue #2 chiede di riprodurre dai tick bid/ask EUR/USD i segnali di validazione, i tre esiti per trimestre e il Brier del riferimento storico (0,63998 sul primo trimestre, 0,63775 sul complesso). `docs/primo-esperimento.md` fissa le regole a parole. In alcuni punti il testo non basta per ricavare il numero: le scelte sotto sono quelle che riproducono tutti i valori attesi, e ciascuna cita la riga del documento che la sostiene. I valori attesi stanno solo in `tests/expected_issue2.json`.

## Decisioni

1. **Dataset nel progetto.** `forex-issue2 ingest` importa una volta, in sola lettura, i tick e le barre M15 del broker di EUR/USD in `data/eurusd/` (ignorata da git). Parquet mensili in UTC con prezzi in punti interi (1 punto = 0,00001) e `seq` (partizione di origine e riga) che conserva l'ordine originale. Il `manifest.json` ha gli hash di sorgente e dataset e nessuna data, così una seconda importazione è identica. Nessun backup dei file grezzi: l'archivio vecchio resta la sorgente.
2. **Prezzi e distanze.** `mid2 = bid + ask` in punti (due volte il mid): resta intero, 1 pip = 20 unità. I tocchi confrontano interi. La distanza delle soglie è `max(mediana, 2 × costo)`, con costo = spread dell'ultima quotazione + 5,20 € × mid / 10 USD per pip.
3. **Orologio.** UTC = server − 2 h (ora solare di New York) o − 3 h (ora legale). Il tick è convertibile solo se esattamente un offset è coerente con l'ora di New York; altrimenti `ClockError`. Un offset costante per partizione (264 a UTC+2, 596 a UTC+3).
4. **Sessione ordinaria.** Dalle 17:01 di New York del giorno prima alle 16:59 NY del giorno lavorativo (domenica sera per il lunedì), cioè la pausa 23:59–00:01 del server. Griglia dei candidati dalla **seconda** chiusura M15 dopo ogni riapertura, scadenza dentro la sessione (riga 332). Finestre storiche dalla **prima** chiusura. Riproduce 48.032 finestre, 45.864 candidati e 5.148 / 5.138 / 4.924 / 5.138 per trimestre.
5. **Eccezioni di calendario** in `config/calendar_exceptions.csv` (chiusure e festività sul server, dalle tabelle di `primo-esperimento.md`) e `config/signal_exclusions.csv` (13 maggio 2024 21:30 e 14 maggio 2024 16:00). Ogni riga cita la sezione della specifica. `find_unlisted_gaps` verifica che nei tick non ci siano altri buchi oltre ai due noti.
6. **Barre del broker.** `DISCORDANT` = massimo o minimo bid diversi, non apertura o chiusura (righe 96 e 330). Con i quattro prezzi le barre erano 13, con i due estremi 9. La chiusura con due mid diversi nell'ultimo ms si risolve col bid di chiusura del broker (riga 330, l'8 aprile 2024 alle 14:30).
7. **Finestra storica «usabile».** Chiusura iniziale e tutte le 16 barre interne coincidono col broker su apertura, massimo, minimo e chiusura bid, ogni barra ha tick, e la barra che inizia alla scadenza non è un buco (righe 326 e 344). Provate e scartate: solo tick (44 finestre insufficienti), più chiusura iniziale = broker (52), più estremi discordanti (56). La regola adottata dà 47.627 usabili, 57 insufficienti ([53, 0, 0, 0, 4] per periodo), 1.571 su 1.579 con mediana 15,35 pip il 13 maggio 2024 e 1.507 con 15,10 pip il 14 maggio.
8. **Chiusure H4 e giornaliere.** Osservabile se la candela ha tick e la coda dopo l'ultimo tick ha al più 15 minuti di mercato aperto (sessioni ordinarie; per le giornaliere si sottraggono le sole chiusure anticipate documentate). Il trend H4 al segnale richiede le chiusure di `floor4h(t)` e `floor4h(t) − 4 h`.
9. **Perdita degli input M15.** Chiusura mancante (barra solo-broker nei due quarti d'ora), ampiezza indeterminata (barra solo-tick, o discordante dopo una lacuna di oltre 15 minuti terminata al più 4 ore prima), oppure segnale emesso dentro una lacuna. Le barre vuote in entrambe le fonti sono motivo di calendario (riga 336). Dà 48 candidati prima della validazione e [0, 0, 0, 4] nei trimestri.
10. **Trend giornaliero.** Uno stato (`FRESH`, `RETAINED_SCHEDULED`, `RETAINED_GAP`, `SUSPENDED`) per ogni segnale. `SUSPENDED` **non** esclude dal campione comune: con l'esclusione l'addestramento sarebbe di 23.525 esempi invece di 23.649. Il confronto base/trend dovrà escludere i sospesi da sé (riga 284: «sospendiamo il confronto»). Conservati: 806 per trimestre dopo la pausa programmata, 124 per lacuna nel secondo.
11. **Esiti.** Soglia raggiunta (`>=`/`<=`), tick alla scadenza incluso, tick uguale al segnale già utilizzabile. Indeterminato se tra il segnale e il primo tocco, o fino alla scadenza, c'è una lacuna di oltre 15 minuti tra tick consecutivi, oppure se soglie opposte sono toccate nello stesso millisecondo (l'ordine di file non è dimostrabile). Nei dati nessun segnale ammesso è indeterminato.
12. **Addestramento.** Solo esiti noti strettamente prima delle 00:00 UTC del confine, un esempio un peso; il Brier complessivo è la media per segnale, non la media dei trimestri.

## Conseguenze

- Una verifica completa si esegue con `uv run forex-issue2 reconcile`. Si ferma alla prima fase che non coincide e `--variants` prova le regole alternative di S5 e S7.
- Cambiare una scelta qui sopra richiede di rieseguire `reconcile`: le regole 4, 7, 9 e 10 sono quelle che spostano più conteggi.
- Le regole 8–10 sono state confermate solo dai conteggi del periodo 2023–2025; le settimane dopo il 1° agosto 2025 non sono state controllate.
