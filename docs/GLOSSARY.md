# Ricerca sulle previsioni Forex

Il progetto studia le previsioni della direzione di un cambio e il loro possibile impiego in una strategia di trading.

## Terminologia

**Prezzo mid**  
Media aritmetica del bid e dell’ask della stessa quotazione. È il prezzo di riferimento per le soglie della previsione.

**Sessione valutaria**  
Finestra oraria convenzionale associata all’attività di un centro valutario, espressa nell’ora locale del centro. Le sessioni di più centri possono sovrapporsi.

**Escursione massima**  
Il massimo scostamento assoluto del prezzo mid dal mid iniziale di una finestra. Può verificarsi sopra o sotto il valore iniziale.

**Esito della tripla barriera**  
Il primo evento osservato dopo una previsione determina l’esito. Il cambio raggiunge prima la soglia superiore, raggiunge prima la soglia inferiore oppure arriva alla scadenza senza aver raggiunto nessuna delle due.

**Capacità predittiva**  
Capacità del modello di anticipare la direzione del cambio su dati successivi all’addestramento. Si valuta confrontando le previsioni del modello con quelle di una regola di riferimento sullo stesso periodo.

**Utilità per il trading**  
Risultato economico ottenibile in simulazione applicando una regola di trading alle previsioni, tenuto conto dello spread e delle eventuali commissioni. Il riferimento di ricerca è la simulazione a un lotto; il conto da 1.000 € vi aggiunge i vincoli di volume e margine. Regole: ADR 0007; ADR 0008.

**Cartella del progetto**  
La cartella che contiene `pyproject.toml`. Da lì partono tutti i percorsi predefiniti, qualunque sia la cartella da cui si lancia il comando. Regole: ADR 0003, decisione 1.

**Orologio del server**  
Conversione degli istanti del server del broker in UTC. Copre un intervallo limitato di anni: fuori dall'intervallo dà un errore. Regole: ADR 0001, decisione 3; intervallo coperto: ADR 0003, decisione 2.

**Riconciliazione**  
La scala di fasi S0–S32 di `forex-issue2 reconcile`. Confronta i valori osservati con quelli attesi e si ferma alla prima fase diversa. Regole: ADR 0001 e ADR 0002 (Conseguenze), ADR 0003, decisione 3, ADR 0004 (Conseguenze), ADR 0005 (Conseguenze), ADR 0006 (Conseguenze), ADR 0007 (Conseguenze), ADR 0008 (Conseguenze e decisione 8), ADR 0009 (Conseguenze), ADR 0012, decisione 10, ADR 0015 (Conseguenze), ADR 0016 (decisioni 10 e 12), ADR 0019, decisione 10, ADR 0021, decisione 8, ADR 0026 (decisioni 2–6). Codice: ADR 0010 (un modulo per gruppo di fasi); ADR 0026, decisione 1 (fasi della specifica madre). Titolo del rapporto: ADR 0017, decisione 3. Cache: ADR 0014.

**Dettaglio della fase**  
Il testo che la riconciliazione stampa per una fase, al primo scostamento o con `--explain Sn`. Serve a localizzare lo scostamento: elementi diversi tra osservato e atteso, poi date o segnali. Regole: ADR 0003, decisione 3.

**Segnale**  
Chiusura M15 ammessa, a cui il modello assegna le probabilità dei tre esiti. Regole: ADR 0001.

**Validazione walk-forward**  
Quattro trimestri dal 1° agosto 2024 al 31 luglio 2025. All'inizio di ciascuno il modello si riaddestra da capo sull'addestramento crescente. Regole: ADR 0001, decisione 12; ADR 0004, decisioni 3 e 6. Cache: ADR 0014.

**Addestramento crescente**  
Tutti i segnali dal primo utilizzabile con esito noto strettamente prima delle 00:00 UTC del confine del trimestre. Vale anche al confine del test predittivo, dove ogni modello si addestra una sola volta. Regole: ADR 0001, decisione 12; test predittivo: ADR 0016, decisione 4; test economico: ADR 0019, decisione 2; controllo per esempio: ADR 0026, decisione 3.

**Segnale in attesa al confine**  
Un segnale emesso prima del confine di un trimestre il cui esito diventa osservabile al confine o dopo. Non entra nell'addestramento crescente né nel riferimento storico principale di quel confine; può entrare in quelli dei confini successivi. Regole: ADR 0001, decisione 12; controllo per esempio: ADR 0026, decisione 3.

**Previsione fuori addestramento**  
La probabilità che il modello addestrato al confine di un trimestre emette per un segnale di quel trimestre, che non ha visto in addestramento. Regole di calcolo: ADR 0015, decisione 1.

**Cache degli addestramenti**  
I risultati del walk-forward delle tre famiglie e i modelli dei test predittivo ed economico, salvati su disco e riusati da un processo successivo solo se l'impronta dell'addestramento è la stessa. Non è un prodotto. Regole: ADR 0014, decisioni 1, 4, 5 e 6; modelli dei due test: ADR 0028, decisione 3; rinnovo e verifica di chiusura: ADR 0024; ADR 0028, decisione 4.

**Rinnovo della cache**  
Modalità della cache degli addestramenti che addestra senza leggere e scrive il risultato, attivata da `FOREX_CACHE_REFRESH` o da `forex-issue2 train`. Regole: ADR 0024; ADR 0028, decisione 2.

**Impronta dell'addestramento**  
Lo SHA-256 di tutto ciò che decide il walk-forward di una famiglia: feature ed esiti in ingresso, confini, sorgenti dei moduli di `forex_prediction` che la famiglia importa, versioni di Python e delle librerie di addestramento. Regole: ADR 0014, decisioni 2 e 3.

**Test lento**  
Un test marcato `slow` perché addestra i modelli sul dataset del progetto, direttamente o attraverso la `Pipeline`. Regole: ADR 0014, decisione 7.

**Versione base e versione con trend**  
Le sette feature (`BASE_COLUMNS`) e le nove (`TREND_COLUMNS`), calcolate sugli stessi segnali; la versione con trend esclude dal proprio addestramento i segnali con trend giornaliero sospeso, e per ogni famiglia se ne sceglie una sola in validazione. Regole: ADR 0002, decisione 6; ADR 0004, decisione 5; scelta per famiglia: ADR 0009, decisione 8.

**Feature in pip**  
Le feature misurate in pip (variazione M15, ampiezza M15, distanza delle soglie, trend H4, trend giornaliero), contrapposte ai quattro indicatori di sessione binari. Regole: ADR 0004, decisione 4.

**Standardizzazione**  
Si sottrae la media e si divide per la deviazione standard delle feature in pip, calcolate sul solo addestramento. Vale solo per la logistica e la MLP: il gradient boosting usa i valori grezzi. Regole: ADR 0004, decisione 4; ADR 0005, decisione 4; ADR 0006, decisione 4.

**Configurazione**  
Famiglia, versione e parametri di un modello. Per la logistica sono la versione e il valore di C; per il gradient boosting, la versione, la profondità e le iterazioni; per la MLP, la versione, i neuroni e le epoche. Regole: ADR 0004, decisioni 2 e 6; ADR 0005, decisioni 2 e 6; ADR 0006, decisioni 5 e 6.

**Insieme di feature**  
Le feature di base che un modello riceve quando se ne tolgono alcune (`INPUT_SETS`): confini, esiti e parametri restano quelli della versione base, così la differenza di punteggio misura il contributo delle feature tolte.

**Controllo con distanza a zero**  
La rete che riceve tutte le feature di base, con la distanza delle soglie sostituita da zero in addestramento e in valutazione (`ZERO_DISTANCE`). Toglie l'informazione della distanza senza cambiare la larghezza dell'ingresso, quindi neppure i pesi iniziali del seme.

**Bordo della griglia**  
Il primo o l'ultimo dei valori provati per un parametro. Un parametro scelto al bordo dice che il valore migliore potrebbe stare fuori dalla griglia.

**Riferimento storico principale**  
Le frequenze complessive dei tre esiti nell'addestramento, usate come probabilità per ogni segnale. Regole: ADR 0001, decisione 12; test predittivo: ADR 0016, decisione 5.

**Brier medio**  
Per ogni segnale, la somma dei tre errori quadratici tra probabilità ed esito. Il Brier medio è la media sui segnali, non sui trimestri. Regole: ADR 0001, decisione 12; ADR 0004, decisione 6.

**Convergenza**  
L-BFGS termina perché ha raggiunto il criterio della tolleranza (stato 0 di scipy), non perché ha esaurito il limite di iterazioni. Regole: ADR 0004, decisione 3.

**Gradient boosting ad alberi**  
La seconda famiglia di modelli. Somma i punteggi di una successione di alberi di regressione, uno per esito a ogni iterazione, partendo dalla previsione iniziale. Regole: ADR 0005, decisioni 1, 2 e 4.

**Iterazione (del boosting)**  
Un passo dell'addestramento del gradient boosting: aggiunge tre alberi, uno per esito. Le valutazioni a 50, 100 e 200 iterazioni osservano lo stesso addestramento in tre momenti. Regole: ADR 0005, decisione 5.

**Profondità**  
Il numero massimo di divisioni dalla radice a una foglia di un singolo albero del gradient boosting (2, 3 o 4). Regole: ADR 0005, decisioni 2 e 6.

**Previsione iniziale**  
Le probabilità del gradient boosting prima del primo albero. Coincidono con le frequenze dei tre esiti nell'addestramento della versione: per la base il riferimento storico principale, per il trend le frequenze degli esempi senza i segnali con trend sospeso. Regole: ADR 0005, decisione 3.

**Rete neurale multistrato (MLP)**  
La terza famiglia di modelli. Ha uno strato nascosto ReLU da 8 o 16 neuroni e un'uscita softmax sui tre esiti. Regole: ADR 0006, decisioni 1, 2 e 3.

**Neuroni**  
Il numero di unità dello strato nascosto della MLP (8 o 16). Regole: ADR 0006, decisioni 2 e 6.

**Epoca**  
Un passaggio completo sugli esempi di addestramento rimescolati, in gruppi da 64, con un aggiornamento di Adam per gruppo. Regole: ADR 0006, decisioni 2 e 3.

**Prolungamento**  
Il raddoppio della durata di un addestramento della MLP, che riparte dagli stessi pesi e dallo stesso stato di Adam. È autorizzato dal miglioramento del Brier medio rispetto al migliore delle durate precedenti della combinazione. Regole: ADR 0006, decisione 5.

**Simulazione a un lotto**  
Il riferimento di ricerca che apre ogni operazione con 1 lotto standard (100.000 EUR), con spread e commissioni ma senza vincoli di saldo, rischio o margine. Regole: ADR 0007, decisioni 2, 5 e 7.

**Regola semplice**  
Una direzione fissa, senza modello, applicata ai suoi segnali idonei nella simulazione a un lotto. Regole di calcolo: docs/research/simple-rules.md.

**Segnale idoneo**  
Segnale ammesso su cui una regola semplice o un modello può aprire un trade. Regole di calcolo: docs/research/simple-rules.md.

**Tempo a mercato**  
Le ore in cui una serie ha una posizione aperta, contate solo a mercato aperto e dentro il periodo. La sua quota è sulle ore di mercato aperto del periodo. Regole di calcolo: docs/research/simple-rules.md.

**Posizione**  
L'operazione aperta di una simulazione, dall'ingresso all'uscita. Ogni simulazione ne ha al più una. Regole: ADR 0007, decisione 5.

**Prima quotazione**  
I tick del primo millisecondo con quotazioni all'istante del segnale o dopo. Un tick con orario uguale al segnale è già successivo alla decisione. Regole: ADR 0007, decisione 1; quota sul test predittivo: ADR 0016, decisione 7. Codice: ADR 0012, decisione 9.

**Primo tocco**  
Il primo tick, all'istante del segnale o dopo e fino alla scadenza inclusa, in cui il cambio raggiunge la soglia superiore o quella inferiore: dà l'esito della tripla barriera. Se cade sulla prima quotazione, l'ingresso non si esegue: è scaduto, o saltato se la prima quotazione è mista. Regole: ADR 0001, decisione 11; ADR 0007, decisione 2; conteggio nelle simulazioni: ADR 0026, decisione 5.

**Ingresso scaduto**  
La prima quotazione ha il mid sulla soglia o oltre. Nessuna operazione e nessuna commissione; l'esito resta nel Brier. Regole: ADR 0007, decisione 2.

**Ingresso saltato**  
L'ingresso non si simula, senza operazione né commissione, per tre cause: l'ordine dei tick della prima quotazione è incerto, non arriva nessuna quotazione prima della scadenza, oppure i valori attesi netti di long e short sono uguali e positivi (parità positiva). Per il conto da 1.000 € si aggiungono le cause del dimensionamento: volume non verificabile, rischio, margine insufficiente, ammissibilità dipendente dall'ordine dei tick. Regole: ADR 0007, decisioni 2 e 7; ADR 0008, decisioni 5 e 6.

**Prezzo prudenziale**  
Il prezzo di esecuzione meno favorevole fra i tick dello stesso millisecondo quando il loro ordine non è dimostrabile. Si conta una volta per trade, anche se riguarda sia l'ingresso sia l'uscita. Regole: ADR 0007, decisioni 1 e 3.

**Pip netti**  
Il risultato di un trade nella direzione della posizione, dai prezzi bid/ask di esecuzione, meno le commissioni di apertura e chiusura e lo swap. Regole: ADR 0007, decisione 4.

**Risultato sconosciuto**  
Trade eseguito i cui pip netti non sono ricostruibili, per un'uscita indeterminabile o per uno swap senza tasso. Il trade resta conteggiato; per il conto da 1.000 € non lo esclude dagli ingressi successivi. Regole: ADR 0007, decisioni 4 e 5; ADR 0008, decisione 4.

**Rollover**  
L'istante giornaliero in cui il broker applica lo swap a una posizione aperta, alle 17:00 di New York. Regole: ADR 0007, decisione 4.

**Media dei pip a scadenza**  
La media con segno, in pip, della variazione del mid dal tick di ingresso al tick di uscita sulle scadenze utilizzabili dell'addestramento. È indefinita senza scadenze utilizzabili; la copertura è il numero di settimane distinte da cui vengono le osservazioni, con la nota di una sola settimana. Regole: ADR 0007, decisione 6; test economico: ADR 0019, decisione 4.

**Copertura della media a scadenza**  
Il numero di settimane distinte (dalla domenica 00:00 UTC, assegnate dal tick d'ingresso) da cui vengono le scadenze utilizzabili della media dei pip a scadenza. Una copertura di una sola settimana è segnalata, perché la media dipende allora da un unico tratto di mercato. Regole: ADR 0007, decisione 6.

**Valore atteso netto**  
Per long e short, la somma dei tre risultati lordi pesati con le probabilità del modello, meno il costo stimato al segnale. Regole: ADR 0007, decisione 7.

**Conto da 1.000 €**  
La simulazione che apre ogni operazione con il volume che porta la perdita stimata più vicino all'obiettivo della fascia di rischio, con leva, saldo e margine. Ogni modello ne ha una, accanto alla simulazione a un lotto. Regole: ADR 0008, decisioni 1–8.

**Volume**  
La quantità di un'operazione in lotti standard (1 lotto = 100.000 EUR). Nel codice è un intero in centesimi di lotto (`volume_c`). Regole: ADR 0008, decisioni 1 e 2.

**Specifiche dei volumi**  
Volume minimo, massimo e passo dei lotti EUR/USD ammessi a una data, da `config/volume_specs.csv`. Senza specifiche valide alla data il volume non è verificabile. Regole: ADR 0008, decisioni 1 e 5. Lettura: ADR 0017, decisione 4.

**Perdita stimata**  
La perdita in euro di un volume alla soglia avversa, dal prezzo d'ingresso con lo spread del tick d'ingresso, più le commissioni di apertura e chiusura, prima dello swap. Regole: ADR 0008, decisione 3.

**Fascia di rischio**  
L'intervallo in cui deve cadere la perdita stimata del volume scelto, attorno a un obiettivo riferito al capitale iniziale. Regole: ADR 0008, decisione 5.

**Margine richiesto**  
La parte del valore nominale in euro del volume che la leva richiede come garanzia, da confrontare con il saldo noto. Regole: ADR 0008, decisione 4.

**Saldo noto**  
Il capitale del conto usato per il margine: quello iniziale più i soli risultati netti conosciuti, in euro. Un trade con risultato sconosciuto non lo cambia. Regole: ADR 0008, decisione 4.

**Saldo non verificato**  
Lo stato del conto dopo il primo trade con risultato sconosciuto. Il conto continua a operare con il saldo noto, e ogni trade aperto in questo stato si conta a parte. Regole: ADR 0008, decisione 4.

**Ingresso comune / ingresso in una sola simulazione**  
Un segnale in cui entrano entrambe le simulazioni dello stesso modello, oppure una sola. Regole: ADR 0008, decisione 8.

**Sei simulazioni di validazione**  
Il lotto fisso e il conto da 1.000 € di ciascuno dei tre candidati, eseguiti in catena sui quattro trimestri di validazione. Non continuano nel test economico, dove le sei simulazioni ripartono da zero. Regole di calcolo: ADR 0015, decisioni 1, 2 e 7; test economico: ADR 0019, decisione 5.

**Passaggio di trimestre**  
Uno dei tre confini interni della validazione. Le simulazioni lo attraversano conservando la posizione aperta e, per il conto, il saldo; un trimestre non valutabile lascia passare lo stato invariato. Regole di calcolo: ADR 0015, decisione 2.

**Motivo della differenza**  
Perché una simulazione non entra su un segnale in cui l'altra entra: posizione aperta, volume non verificabile, rischio, margine insufficiente, ammissibilità dipendente dall'ordine dei tick. Regole: ADR 0008, decisioni 4, 5 e 6.

**Perdita realizzata oltre 11 €**  
Un trade del conto con risultato netto conosciuto, swap compreso, peggiore del limite superiore della fascia di rischio. Regole: ADR 0008, decisione 7.

**Confronto appaiato**  
La serie delle differenze di Brier per segnale fra due previsori (A meno B), calcolate sugli stessi segnali, con lo stesso peso per ogni previsione. In validazione sono tre per famiglia (base meno riferimento storico principale, trend meno riferimento, base meno trend); sul test predittivo sono il riferimento storico principale meno ciascun candidato e, per i candidati secondari, base meno trend. Regole di calcolo: ADR 0009, decisione 1; test predittivo: ADR 0016, decisioni 8 e 9; confronti retrospettivi: ADR 0027, decisioni 1 e 2.

**Confronto retrospettivo**  
Un confronto appaiato scelto quando i risultati del test erano già noti, oppure un confronto fissato prima ma letto a una durata dei blocchi non prevista. È esplorativo: non cambia la classifica, le versioni scelte o i criteri economici. Regole: ADR 0027, decisioni 2 e 3.

**Blocco**  
Un tratto di una o più settimane consecutive, dalla domenica 00:00 UTC, dentro un trimestre di validazione, dentro il test predittivo o dentro il test economico; i tratti tagliati dal confine del trimestre restano blocchi parziali, anche vuoti. Per il Brier decide l'istante di emissione della previsione, per i pip netti quello dell'ingresso eseguito. Regole di calcolo: ADR 0009, decisione 2; pip netti: ADR 0015, decisione 3; test predittivo: ADR 0016, decisione 8; test economico: ADR 0019, decisione 9.

**Durata dei blocchi**  
Il numero di settimane per blocco (1, 2 o 4). Le durate sono due, scelte separatamente: quella del Brier, comune ai nove confronti appaiati e fissata prima di scegliere la versione, e quella dei pip netti, comune alle sei simulazioni di validazione. La durata del Brier vale anche per gli intervalli del test predittivo, quella dei pip netti anche per il test economico. Regole di calcolo: ADR 0009, decisione 6; pip netti: ADR 0015, decisione 5; test predittivo: ADR 0016, decisione 8; test economico: ADR 0019, decisione 9.

**Contributo di un blocco**  
La somma, sui segnali del blocco, degli scarti di una serie dalla sua media complessiva; un blocco senza segnali contribuisce zero. Per i pip netti i valori sono i soli trade con risultato conosciuto, nel blocco dell'ingresso. Regole di calcolo: ADR 0009, decisione 3; pip netti: ADR 0015, decisione 4.

**Verifica della dipendenza**  
Il confronto fra il massimo osservato delle correlazioni fra contributi di blocchi consecutivi e la soglia ottenuta rimescolando i blocchi dentro ciascun trimestre. Dice se i blocchi di una durata si possono trattare come indipendenti. Regole di calcolo: ADR 0009, decisioni 4 e 5; pip netti: ADR 0015, decisione 5.

**Controllo indeterminato**  
L'esito della verifica della dipendenza quando il massimo osservato è «non valutabile» o nessun rimescolamento dà un massimo definito. In quel caso gli intervalli si stimano con entrambe le durate in esame. Regole di calcolo: ADR 0009, decisioni 5, 6 e 8; pip netti: ADR 0015, decisione 5.

**Ricampionamento a blocchi**  
L'estrazione con reinserimento di blocchi interi, per stimare l'intervallo al 95% della media di una serie conservando la dipendenza dentro ciascun blocco. Regole di calcolo: ADR 0009, decisione 7; pip netti: ADR 0015, decisione 6; test predittivo: ADR 0016, decisione 8; test economico: ADR 0019, decisione 9.

**Estrazione indefinita**  
Un'estrazione del ricampionamento a blocchi i cui blocchi non contengono nessun valore; per i pip netti, nessun trade con risultato conosciuto. Si conta e si riporta accanto all'intervallo. Regole di calcolo: ADR 0009, decisione 7; pip netti: ADR 0015, decisione 6; test predittivo: ADR 0016, decisione 8.

**Dipendenza residua**  
L'esito della verifica della dipendenza che dà ancora dipendenza alla durata massima dei blocchi. Si riporta accanto alle medie osservate, perché lo storico limita la precisione dell'intervallo. Regole di calcolo: ADR 0009, decisione 6; pip netti: ADR 0015, decisione 5.

**Candidato (della classifica)**  
Per ciascuna famiglia, la versione scelta in validazione con le sue feature, i suoi parametri e la sua libreria: è la sola voce della famiglia nella classifica del test predittivo. Da non confondere con l'istante candidato a segnale (`Candidates` in `candidates.py`). Regole di calcolo: ADR 0009, decisioni 8 e 9. Codice: ADR 0012, decisioni 1 e 2; ADR 0016, decisione 3.

**Candidato secondario**  
La versione con trend di una famiglia, dichiarata prima del test predittivo per misurare sul test l'intervallo di base − trend. Non entra nella classifica e non sostituisce il candidato (della classifica). Per il primo esperimento sono il gradient boosting e la MLP con trend. Regole: ADR 0009, decisione 11; test predittivo: ADR 0016, decisione 9. Codice: ADR 0012, decisioni 1 e 2; ADR 0016, decisione 3.

**Test predittivo**  
Il periodo dopo lo sviluppo, dal 1° agosto 2025 al 31 gennaio 2026, su cui si forma la classifica predittiva. Ammette i segnali emessi nel periodo con scadenza prima della sua fine, decisa all'emissione. Regole di calcolo: ADR 0016, decisione 2.

**Modelli del test predittivo**  
I sei modelli di `config/predictive_models.json`: i tre candidati (della classifica), i due candidati secondari e la logistica con trend, con le feature e i parametri fissati in validazione. Si addestrano una sola volta al confine del test predittivo. Regole di calcolo: ADR 0016, decisioni 3 e 4. Lettura: ADR 0017, decisione 4. Riproduzione al segnale: ADR 0021, decisioni 1 e 2.

**Fetta di sviluppo**  
I segnali della `Pipeline` del test predittivo che la griglia di sviluppo ammette, cioè con scadenza prima del confine del test. Devono coincidere con i segnali di sviluppo, così i Brier trimestrali di sviluppo non cambiano. Regole di calcolo: ADR 0016, decisione 10.

**Classifica predittiva**  
I tre candidati (della classifica) ordinati per Brier medio crescente sui segnali del test predittivo, prima dell'arrotondamento; i pari merito esatti condividono il posto. I due riferimenti stanno accanto, fuori dall'ordine. Regole di calcolo: ADR 0016, decisione 6; test economico (primi classificati): ADR 0019, decisione 9.

**Riferimento per fascia oraria**  
Le frequenze dei tre esiti fra gli esempi di addestramento emessi nella stessa fascia UTC di quattro ore del segnale, usate come probabilità del segnale. È il secondo riferimento accanto al riferimento storico principale. Regole di calcolo: ADR 0002, decisione 5; test predittivo: ADR 0016, decisione 5.

**Classe di distanza**  
Uno dei gruppi in cui si dividono i segnali secondo la distanza delle barriere, con bordi presi dai soli esempi di addestramento disponibili al confine. Regole di calcolo: ADR 0027, decisione 4.

**Riferimento per distanza**  
Le frequenze dei tre esiti fra gli esempi di addestramento della stessa classe di distanza del segnale, usate come probabilità del segnale. Serve ai confronti retrospettivi e non entra nella classifica. Regole di calcolo: ADR 0027, decisioni 4 e 5.

**Riferimento per fascia e distanza**  
Come il riferimento per distanza, ma con gli esempi che condividono sia la classe di distanza sia la fascia UTC di quattro ore del segnale. Regole di calcolo: ADR 0027, decisioni 4 e 5.

**Contributo di un esito**  
La media sui segnali dell'errore quadratico della probabilità di un esito (superiore, inferiore, scadenza). I tre contributi di un modello o di un riferimento sommano al suo Brier medio. Regole di calcolo: ADR 0016, decisione 7.

**Movimento**  
La probabilità, data da una previsione, che il cambio tocchi una delle due soglie prima della scadenza: la somma delle probabilità di superiore e inferiore. Regole di calcolo: docs/research/movement-direction-calibration.md.

**Direzione**  
La quota della soglia superiore dentro il movimento previsto, cioè quale lato la previsione chiama se un tocco avviene. Si valuta sui soli segnali con un tocco. Regole di calcolo: docs/research/movement-direction-calibration.md.

**Confidenza direzionale**  
La quota, dentro il movimento previsto, del lato che la previsione chiama: quanto è sbilanciata la direzione. Regole di calcolo: docs/research/movement-direction-calibration.md.

**Quinto di confidenza**  
Una delle cinque parti in cui i segnali di un periodo si dividono per confidenza direzionale crescente del modello. Regole di calcolo: docs/research/movement-direction-calibration.md.

**Vantaggio sul riferimento principale**  
Il Brier medio del riferimento storico principale meno quello di un modello, positivo se il modello prevede meglio, con il suo intervallo da ricampionamento a blocchi e la sua lettura. Regole di calcolo: ADR 0016, decisione 8.

**Quota del vantaggio netto**  
La parte della somma dei vantaggi di una rete sul riferimento per fascia oraria che viene da un gruppo di segnali. Può essere negativa o superare l'intero, e le quote di gruppi sovrapposti non si sommano. Regole di calcolo: docs/research/validation-test-gap.md.

**Fase di diradamento**  
Uno dei gruppi in cui si dividono i segnali di un campione secondo il quarto d'ora UTC di emissione, in modo che dentro un gruppo le finestre dei segnali non si sovrappongano. Insieme i gruppi ricompongono il campione. Regole di calcolo: docs/research/validation-test-gap.md.

**Test economico**  
Il periodo dal 1° febbraio 2026 all'ultimo tick del 28 luglio 2026, su cui le sei simulazioni ripartono da zero con i modelli del test economico. Ammette i segnali con scadenza entro l'ultimo tick, decisa all'emissione. Regole di calcolo: ADR 0019, decisioni 1 e 5.

**Modelli del test economico**  
I tre candidati (della classifica) riaddestrati una sola volta alle 00:00 UTC del 1° febbraio 2026, con le feature e i parametri di validazione. Regole di calcolo: ADR 0019, decisioni 2 e 3; cache: ADR 0028, decisione 3. Riproduzione al segnale: ADR 0021, decisioni 1 e 2.

**Primo classificato**  
Il candidato al primo posto della classifica predittiva, o ciascuno dei pari merito esatti al primo posto. Il suo lotto fisso è la verifica economica principale. Regole di calcolo: ADR 0019, decisione 9.

**Curva del drawdown**  
I pip netti cumulati del lotto fisso, o il valore del conto in euro, aggiornati a ogni tick con il valore di liquidazione della posizione aperta meno la commissione di chiusura stimata. Regole di calcolo: ADR 0019, decisione 6.

**Drawdown massimo**  
Il calo più ampio della curva del drawdown da un picco a un minimo successivo. Per il conto si misura in euro e in percentuale del picco, ciascuno con il proprio picco. Regole di calcolo: ADR 0019, decisione 7.

**Tempo di recupero**  
Il tempo dal picco del drawdown massimo al primo punto successivo al minimo in cui la curva torna al livello del picco. Se la curva non ci torna entro l'ultimo tick il drawdown è «ancora aperto». Regole di calcolo: ADR 0019, decisione 7.

**Copertura incompleta del drawdown**  
Un tratto di posizione aperta il cui percorso non si ricostruisce: un risultato sconosciuto, o una lacuna fra due tick della posizione. Un tratto scoperto può rendere incerto il recupero. Regole di calcolo: ADR 0019, decisione 8.

**Criteri economici**  
Il limite inferiore dell'intervallo al 95% della media dei pip netti strettamente positivo, e il totale netto positivo dopo aver tolto il 5% dei trade migliori. Si valutano sul lotto fisso di ogni primo classificato. Regole di calcolo: ADR 0019, decisione 9; esito nel resoconto dell'esperimento: ADR 0026, decisione 6.

**Effetto critico**  
Per uno studio simulato con i blocchi del test economico e per un criterio economico, i pip netti medi per trade che un vantaggio deve superare strettamente perché lo studio soddisfi il criterio. È infinito se lo studio non può rispondere. Regole di calcolo: docs/research/economic-power.md.

**Potenza**  
La probabilità che uno studio come il test economico soddisfi un criterio economico quando il vantaggio medio per trade è quello indicato. Si stima come quota di studi simulati con effetto critico minore del vantaggio. Regole di calcolo: docs/research/economic-power.md.

**Effetto minimo rilevabile**  
Il vantaggio medio per trade, in pip netti, oltre il quale la potenza raggiunge l'obiettivo fissato prima dell'analisi. Riguarda il vantaggio vero, non la media osservata: un vantaggio più piccolo può sfuggire al test. Regole di calcolo: docs/research/economic-power.md.

**Blocchi effettivi**  
Il numero di blocchi con lo stesso numero di trade che darebbe la concentrazione osservata dei trade conosciuti: è minore dei blocchi con trade quando pochi blocchi ne contengono la maggior parte. Regole di calcolo: docs/research/economic-power.md.

**Effetto del volume**  
La parte del risultato in euro del conto che dipende dall'aver dato volumi diversi ai trade: il risultato effettivo meno quello degli stessi trade tutti al volume medio. Regole di calcolo: docs/research/economic-robustness.md.

**Percorso dei segnali**  
Il conteggio dei segnali ammessi di una simulazione, passo per passo: posizione occupata o libera, valore atteso netto positivo, motivo del salto, ingresso. Regole di calcolo: docs/research/trade-concentration.md.

**Scomposizione per scambio**  
La divisione, fra i dati che la regola di scelta usa, della variazione della quota di segnali con valore atteso netto positivo fra due periodi: un dato alla volta prende la distribuzione che ha nell'altro periodo. Regole di calcolo: docs/research/trade-concentration.md.

**Pip in unità di distanza**  
I pip netti di un trade divisi per la distanza delle soglie del suo segnale. Regole di calcolo: docs/research/trade-concentration.md.

**Costo extra**  
Un importo ipotetico in pip per ogni trade con risultato conosciuto, andata e ritorno, uguale per long e short e aggiunto ai costi originali. Non allarga lo spread: prezzi, tocchi e uscite restano quelli osservati. Regole di calcolo: docs/research/cost-sensitivity.md.

**Lista di trade fissa**  
Il calcolo che tiene trade, volumi e uscite di una simulazione originale e toglie il costo extra dal risultato di ogni trade. Regole di calcolo: docs/research/cost-sensitivity.md.

**Simulazione rifatta**  
Una simulazione che riparte da posizione libera e saldo iniziale e conta il costo extra già nella decisione d'ingresso: i suoi trade possono essere diversi da quelli originali. Regole di calcolo: docs/research/cost-sensitivity.md.

**Resoconto dell'esperimento**  
La sezione finale del rapporto della riconciliazione: la classifica predittiva, senza un esito, e gli esiti favorevole, sfavorevole o inconcludente del vantaggio predittivo e del rendimento economico dei primi classificati. Regole di calcolo: ADR 0026, decisione 6.

**Esclusione per calendario**  
Un istante candidato a segnale escluso perché il calendario di negoziazione non ne permette la valutazione. Sul test predittivo se ne riportano tre tipi: documentata, non verificabile e per barre vuote in entrambe le fonti. Regole: ADR 0001, decisione 5; divisione in tre: ADR 0016, decisione 11.

**Barre vuote in entrambe le fonti**  
Una barra M15 senza tick e senza barra del broker; se è quella del segnale o la precedente, l'istante si esclude per calendario. Regole: ADR 0001, decisione 9; conteggio sul test predittivo: ADR 0016, decisione 11.

**Storico al segnale**  
I tick con orario strettamente precedente all'istante del segnale e le barre M15 del broker già chiuse a quell'istante. Il tick marcato esattamente all'istante M15 non ne fa parte. Regole: ADR 0012, decisione 3.

**Decisione al segnale**  
Quello che si fissa alla chiusura M15 con il solo storico al segnale: ammissione, mid, soglie, costo stimato, feature, probabilità e, a posizione libera, la scelta fra long, short e nessun ingresso. Non cambia dopo la prima quotazione. Regole: ADR 0012, decisioni 1, 2, 3 e 9; periodi di test: ADR 0021, decisione 3.

**Decisione operativa**  
Quello che una simulazione fa a un segnale: la scelta fra long, short e nessun ingresso, l'ingresso o il motivo del salto e, per il conto da 1.000 €, la decisione del conto. La riproduzione al segnale la confronta a posizione libera. Regole: ADR 0012, decisione 4; ADR 0021, decisione 4; esempio del 5 agosto: ADR 0026, decisione 4.

**Cambio d'ora**  
Il passaggio fra ora solare e ora legale di New York, che cambia lo scarto fra l'orologio del server e UTC. Cade di domenica, a mercato chiuso; la fascia oraria non ne dipende perché si calcola in UTC. Regole: ADR 0001, decisione 3; ADR 0002, decisione 5; campione della riproduzione: ADR 0012, decisione 7.

**Riapertura settimanale**  
La ripresa dei tick dopo la chiusura del fine settimana. Regole: ADR 0001, decisione 8; campione della riproduzione: ADR 0012, decisione 7; ripartizione delle esclusioni: ADR 0026, decisione 2.

**Riproduzione al segnale**  
La ricostruzione di un segnale in due tempi, prima la decisione al segnale e poi la verifica dell'ingresso sulla sola prima quotazione, da confrontare con l'esecuzione completa. Regole: ADR 0012, decisioni 4, 5, 7 e 9; periodi di test: ADR 0021, decisioni 1–6; esempio del 5 agosto: ADR 0026, decisione 4.

**Discrepanza della riproduzione**  
Un valore della riproduzione al segnale diverso da quello dell'esecuzione completa, oltre la tolleranza fissata. Regole: ADR 0012, decisioni 6 e 8.

**Discrepanza accettata**  
Una discrepanza della riproduzione nata da una regola che la specifica ha deciso in modo esplicito pur usando dati successivi al segnale. È elencata per istante, campo e valori, e la riconciliazione la accetta solo se compare esattamente così. Regole: ADR 0012, decisione 8; periodi di test: ADR 0021, decisione 9.

**Esclusione per lacuna**  
Un candidato escluso per prezzi M15 perché la candela M15 che chiude al segnale finisce in una lacuna. Lo si sa solo dal tick successivo al segnale, quindi lo storico al segnale può ammetterlo. Regole: ADR 0001, decisione 9; elenco sui periodi di test: ADR 0021, decisione 7.

**Riferimento completo del periodo**  
L'esecuzione completa di un segnale di un periodo di test con cui si confronta la riproduzione su quel periodo. Tiene gli stessi campi della decisione al segnale (ammissione, mid, soglie, costo stimato, feature, trend giornaliero, probabilità dei modelli del periodo, scelta e valori attesi di long e short) e, per ogni modello che entra, l'ingresso. Regole: ADR 0021, decisione 5.

**Rimando a una decisione**  
Nel glossario, nel codice o in un ADR, l'indicazione «ADR N, decisione M» (o «decisioni M e K») della decisione che fissa una regola. Controllo: ADR 0017, decisione 1; ADR 0025, decisione 2.

**Destinazione di una decisione**  
L'ADR e il numero della decisione in cui finisce una decisione di un piano (DN). Il codice e gli ADR citano la destinazione, non DN. Regole: ADR 0025, decisione 1.

**Confronto del codice spostato**  
La prova che un ticket di solo spostamento non ha cambiato la logica: l'AST di un file a un commit si confronta, per nome, con quello dei file attuali che lo sostituiscono. Regole: ADR 0011, decisione 4; ADR 0017, decisione 2.

**Guardia**  
Un test che controlla una regola su tutto il codice del repository (import fra moduli di test, funzioni copiate, nomi privati importati, righe dei moduli), invece che il comportamento di una funzione. Regole: ADR 0018, decisioni 1 e 3; ADR 0020, decisioni 1 e 2.

**Funzione copiata**  
Una funzione di primo livello che ha gli stessi argomenti e lo stesso corpo di un'altra in un modulo diverso, anche con un altro nome, altri decoratori, un'altra docstring o altri nomi degli argomenti. Regole: ADR 0018, decisione 1; ADR 0020, decisione 1.

**Nome privato**  
Un nome di primo livello con `_` iniziale: si usa solo nel modulo che lo definisce, e se serve altrove diventa pubblico, con una docstring. Regole: ADR 0020, decisione 2.

**Modulo comune dei test**  
Un modulo di `tests/` senza prefisso `test_`, che contiene helper e dati sintetici usati da più moduli di test, che lo importano. Regole: ADR 0018, decisione 2.

**File di configurazione**  
Un file della cartella `config/` che dà ai calcoli i loro dati fissi: eccezioni di calendario, esclusioni dei segnali, festività, copertura delle festività, specifiche dei volumi, modelli del test predittivo. Un file sbagliato dà un `ValueError` con il nome del file, la riga e la colonna. Regole: ADR 0017, decisione 4.

**Verifica di chiusura**  
I controlli che un ticket supera prima di chiudersi, lanciati da `scripts/verifica_chiusura.ps1`: pytest, reconcile e copertura dei rami sulle righe cambiate. È completa o incrementale. Regole: ADR 0022, decisione 4; ADR 0023; ADR 0024; ADR 0028; riepilogo: ADR 0025, decisione 3.

**Verifica incrementale**  
Verifica di chiusura che riusa l'esito di reconcile dell'ultima verifica completa registrata, perché da allora nessun ingresso della riconciliazione è cambiato, e rilancia solo una parte dei test. Regole: ADR 0023; ADR 0024, decisione 3.

**Ingressi della riconciliazione**  
I file e lo stato da cui dipende l'esito di `forex-issue2 reconcile`; se uno cambia, la verifica di chiusura è completa. Regole: ADR 0023.

**Esito registrato**  
Il commit e l'esito dell'ultima verifica completa riuscita su un working tree pulito, salvati fuori da git, contro cui la verifica successiva confronta le modifiche. Regole: ADR 0023; ADR 0024, decisione 3.
