# Primo esperimento su EUR/USD

**Il dataset del primo esperimento si ferma al 28 luglio 2026 alle 20:58:58.886 UTC.** L’ultimo tick EUR/USD riporta 23:58:58.886 nell’orologio del server Pepperstone. L’ultimo segnale con quattro ore di storico davanti a sé cade alle 16:45 UTC.

I tick bid/ask storici di EUR/USD provengono da un conto Pepperstone Razor, come confermato direttamente da chi li ha raccolti. Il manifesto della raccolta identifica un server demo UK del broker. Usiamo gli spread osservati su questo feed. Il conto di riferimento per commissioni, rischio e margine è il Razor MT5 retail in EUR per un cliente residente in Italia.

Nel resoconto del primo esperimento descriviamo i risultati economici come simulazioni sui prezzi bid/ask della demo Razor UK con le commissioni del conto italiano di riferimento. Per il conto da 1.000 € applichiamo anche le regole concordate di rischio e margine. Rimandiamo il confronto diretto tra le quotazioni UK e UE a una verifica successiva.

## Classifica predittiva e test della strategia

Confrontiamo tre famiglie di modelli per capacità predittiva su EUR/USD. Prima del test predittivo fissiamo i candidati, gli input, i parametri e il criterio di classifica. Valutiamo i candidati sugli stessi segnali e li ordiniamo per Brier medio crescente, prima dell’arrotondamento. Nel periodo successivo applichiamo la stessa strategia a tutti e tre. Il primo per Brier è il riferimento per la verifica economica principale. Se più candidati condividono il minimo esatto, restano primi a pari merito e verifichiamo i criteri economici per ciascuno.

Durante la preparazione del codice, prima della validazione, registriamo per ciascuno dei tre modelli il nome e la versione esatta della libreria di addestramento. Usiamo la stessa versione nei quattro trimestri di validazione, nel test predittivo e nel test economico.

L’elenco delle configurazioni di addestramento del primo esperimento è completo per tutte e tre le famiglie, sia con le feature di base sia con il trend. Comprende la regola di prolungamento della MLP fino a un massimo di 400 epoche.

La prima classifica comprende tre famiglie di modelli. Il primo candidato è la regressione logistica multinomiale. A ogni segnale stima le probabilità dei tre esiti della tripla barriera. Il suo Brier permette di confrontare i modelli più complessi con un modello semplice che usa gli indicatori disponibili al segnale.

Il secondo candidato confermato è il gradient boosting ad alberi. Può apprendere soglie e interazioni tra gli indicatori. Lo valutiamo sugli stessi segnali della regressione logistica per verificare se queste relazioni migliorano le probabilità previste.

Prima del primo albero di ogni nuovo addestramento, il gradient boosting assegna ai tre esiti le rispettive frequenze tra i segnali ammessi del periodo di addestramento con esito già osservabile. Questa previsione iniziale coincide con il riferimento storico complessivo calcolato sugli stessi esempi. Gli alberi successivi aggiornano i punteggi dei tre esiti in funzione degli indicatori del segnale.

Per il gradient boosting confrontiamo tre profondità massime per singolo albero (2, 3 e 4). Per ogni profondità valutiamo le previsioni dello stesso addestramento dopo 50, 100 e 200 iterazioni. Proviamo queste nove combinazioni sia nella versione base sia in quella con il trend. Per ciascuna versione scegliamo la configurazione con il Brier medio più basso sui segnali valutabili dei quattro trimestri di validazione.

Per tutte le configurazioni del gradient boosting, sia nella versione base sia in quella con il trend, usiamo l’entropia incrociata multiclasse come funzione di perdita sui tre esiti e fissiamo il tasso di apprendimento a 0,05. La selezione in validazione e la classifica predittiva usano il Brier medio.

A ogni iterazione del gradient boosting usiamo tutti i segnali ammessi del rispettivo periodo di addestramento. La frazione di campionamento è pari a 1 sia nella versione base sia in quella con il trend. A ogni nodo l’albero considera tutti gli indicatori della versione in uso (sette nella base, nove con il trend) per scegliere la divisione migliore.

Ogni foglia deve contenere almeno 20 segnali del periodo di addestramento. Una divisione è ammissibile solo se ciascuno dei due gruppi risultanti contiene almeno 20 segnali. Applichiamo lo stesso minimo a tutte le profondità e a entrambe le versioni del gradient boosting.

All’inizio di ogni nuovo addestramento del gradient boosting fissiamo il seme casuale a 42 in tutte le configurazioni. A parità di dati, parametri e software, questo rende ripetibili gli eventuali spareggi casuali tra divisioni equivalenti. Le valutazioni a 50, 100 e 200 iterazioni osservano lo stesso addestramento in tre momenti.

Il terzo candidato confermato è una rete neurale multistrato (MLP). Per ciascuna delle due versioni, con o senza trend a quattro ore e giornaliero, la rete riceve gli stessi indicatori degli altri candidati. La prima classifica è limitata a queste tre famiglie. Valuteremo eventuali modelli aggiuntivi negli esperimenti successivi.

Usare gli stessi dati permette di misurare quanto cambia la qualità delle probabilità al cambiare del modello. Un candidato può arrivare primo tra i tre anche quando le semplici frequenze storiche ottengono un Brier migliore. Il periodo che assegna il primo posto ha già contribuito alla scelta del modello. Per questo misuriamo l’utilità economica della strategia su un periodo successivo tenuto da parte.

## Decisioni confermate

Vogliamo verificare se la storia di EUR/USD aiuta a prevedere il primo movimento del cambio che raggiunge una delle due soglie. Al momento di ogni previsione fissiamo una soglia superiore, una inferiore e una scadenza. Il modello usa soltanto osservazioni di EUR/USD già disponibili per stimare la probabilità di ciascun esito della tripla barriera.

Ricostruiamo ogni decisione con le informazioni effettivamente disponibili a quell’istante. Alla chiusura della candela da 15 minuti fissiamo indicatori, soglie, probabilità e, a posizione libera, la scelta tra long, short e nessun ingresso. La prima quotazione successiva diventa utilizzabile quando arriva, per verificare la condizione d’ingresso e determinarne il prezzo. Conserviamo la previsione originaria anche se quella quotazione fa scadere il segnale.

Le candele da 15 minuti sono intervalli UTC con inizio incluso e fine esclusa. Per il segnale delle 09:15 usiamo la candela che contiene i tick dalle 09:00 incluse fino a prima delle 09:15. Fissiamo la previsione prima di elaborare i tick delle 09:15:00.000. Questi appartengono alla nuova candela e sono già utilizzabili per verificare l’ingresso e il primo tocco.

Alla chiusura di ogni candela da 15 minuti verifichiamo che Pepperstone preveda la negoziazione di EUR/USD per tutte le quattro ore successive, scadenza inclusa. Usiamo l’orario ordinario documentato per quel periodo e le variazioni comunicate dal broker entro l’istante del segnale. Se è prevista una chiusura, escludiamo il segnale dal Brier e dalle simulazioni, anche se in seguito osserviamo un tocco prima della chiusura. Se l’orario resta incerto, escludiamo solo le finestre interessate e le contiamo a parte come «orario di negoziazione non verificabile». Per ogni previsione ammessa registriamo l’istante di emissione e quello in cui l’esito diventa osservabile.

Le due soglie sono alla stessa distanza dal prezzo mid al momento della previsione. Per il primo esperimento consideriamo le finestre di quattro ore interamente comprese nelle quattro settimane precedenti ciascuna previsione. Una finestra storica inizia alla chiusura di ogni candela da 15 minuti, quindi finestre consecutive si sovrappongono. Per ciascuna finestra misuriamo l’escursione massima, ossia il massimo scostamento assoluto del mid dal suo valore iniziale. La mediana di queste escursioni è la distanza di base per lato.

La scadenza di ciascuna finestra storica deve essere strettamente precedente all’istante del segnale. Nel calcolo dell’escursione includiamo anche i tick all’istante di scadenza. Al segnale delle 09:15 UTC la finestra più recente ammissibile è quindi 05:00–09:00. La finestra 05:15–09:15 diventa ammissibile alle 09:30. Usiamo lo stesso limite temporale per contare le finestre previste e quelle osservabili nel calcolo della copertura.

La mediana descrive un movimento tipico ed è poco sensibile a una singola escursione eccezionale. Le quattro settimane includono più cicli settimanali e scorrono con il segnale. Il passo di 15 minuti allinea l’inizio delle finestre agli orari in cui avremmo potuto emettere una previsione.

Per il primo esperimento fissiamo la distanza minima per lato al doppio del costo totale stimato di apertura e chiusura di un’operazione, espresso in pip. A ogni previsione usiamo la maggiore tra la mediana delle escursioni e questa distanza minima. Entrambe le stime usano le informazioni disponibili al momento della previsione.

Con questo minimo il costo stimato pesa al massimo per metà della distanza di ciascuna soglia dal mid del segnale.

Stimiamo il costo totale in pip sommando lo spread dell’ultima quotazione disponibile al segnale e le eventuali commissioni di apertura e chiusura. Per questa stima assumiamo che lo spread osservato al segnale valga sia all’ingresso sia all’uscita. Mezzo spread per ciascuna esecuzione dà uno spread complessivo. Nel risultato simulato lo spread è già incorporato nei prezzi bid e ask delle due esecuzioni.

Per le commissioni su EUR/USD usiamo come riferimento il conto Pepperstone Razor su MetaTrader 5 (MT5), denominato in EUR, per un cliente residente in Italia. La tabella di Pepperstone EU di dicembre 2024 riporta 2,60 € per lato su 1 lotto standard (5,20 € tra apertura e chiusura) e 0,03 € per lato su 0,01 lotti (0,06 € complessivi). [Tabella delle commissioni Razor di Pepperstone EU](https://eu-assets.contentstack.com/v3/assets/bltaec35894448c7261/blt37d7f8e0207bf840/675c4e780b15ee7821a1cb4d/Pepperstone_EU_Limited_Cost_and_Charges_-_December_2024_%281%29.pdf)

Per i lotti frazionari applichiamo la regola del tariffario valido per il conto e per il periodo. Se indica soltanto una commissione per lotto senza specificare l’arrotondamento, calcoliamo l’importo in proporzione al volume e lo arrotondiamo al centesimo separatamente per l’apertura e per la chiusura. In questo caso documentiamo l’arrotondamento come ipotesi del backtest.

Al segnale usiamo 1 lotto standard convenzionale (100.000 EUR su EUR/USD) per esprimere in pip la commissione di apertura e chiusura e fissare le barriere comuni alle due simulazioni. Moltiplichiamo la commissione complessiva in euro per il mid EUR/USD disponibile al segnale e dividiamo il risultato in dollari per 10 USD per pip. Nel risultato di ciascuna operazione applichiamo la commissione corrispondente al volume simulato.

Per i pip netti di entrambe le simulazioni convertiamo separatamente la commissione di apertura al mid EUR/USD del tick di ingresso e quella di chiusura al mid del tick di uscita. Dividiamo ciascun importo in dollari per il valore in USD di un pip al volume effettivo e sottraiamo entrambi i costi al risultato in pip calcolato sui prezzi bid e ask di esecuzione.

Le soglie restano fisse per quella previsione. La scadenza è quattro ore dopo l’istante della previsione. Il primo tocco di una soglia entro queste quattro ore determina l’esito. Se nessuna soglia viene raggiunta, registriamo la scadenza.

Valuteremo la capacità predittiva e l’utilità per il trading in due periodi successivi e distinti.

- **Capacità predittiva.** Confronteremo le probabilità dei tre esiti stimate da ciascun candidato con due riferimenti sugli stessi istanti di test. Il riferimento principale assegna a ogni previsione le frequenze complessive dei tre esiti nell’addestramento. Il secondo usa le frequenze dei tre esiti tra i segnali di addestramento emessi nella stessa fascia oraria della previsione. Usiamo sei fasce giornaliere fisse di quattro ore a partire dalle 00:00 UTC, con inizio incluso e fine esclusa. Calcoliamo entrambi i riferimenti usando solo esiti già osservabili prima dell’inizio del periodo di valutazione.
- **Utilità per il trading.** Misureremo il risultato di una strategia simulata basata sulle previsioni, tenendo conto dello spread e delle eventuali commissioni.

Studiare una sola coppia permette di attribuire i risultati a EUR/USD. La valutazione predittiva e la simulazione rispondono a domande diverse: un movimento può essere prevedibile e tuttavia troppo piccolo o troppo rapido da negoziare con profitto. La scelta su un eventuale bot dipenderà dai risultati.

## Quotazioni e ricostruzione degli esiti

Usiamo come fonte preferita le singole quotazioni bid e ask in ordine temporale. Dopo il segnale, il primo mid che raggiunge o supera la soglia superiore, oppure raggiunge o scende sotto quella inferiore, determina il primo tocco. Quando una lacuna nei dati rende indeterminabile l’ordine dei tocchi, segnaliamo l’esito come indeterminato e ne riportiamo la frequenza separatamente dai tre esiti osservabili.

La sequenza dei tick serve perché massimo e minimo di una candela possono oltrepassare entrambe le soglie senza rivelare l’ordine dei tocchi. Il mid, media di bid e ask della stessa quotazione, dà un esito comune alle due direzioni. I prezzi bid e ask permettono invece di ricostruire il costo dello spread nell’esecuzione.

Durante la preparazione dei dati EUR/USD verifichiamo se l’archivio conserva l’ordine originale dei tick registrati nello stesso millisecondo UTC. Contiamo una volta ciascun millisecondo in cui resta incerto l’ordine tra almeno due quotazioni diverse nel bid o nell’ask. Le sole ripetizioni di una quotazione identica non contribuiscono al conteggio.

Se i primi tocchi di soglie opposte hanno lo stesso istante UTC al millisecondo, usiamo la sequenza originale solo quando è verificabile, per esempio tramite un numero progressivo o un ordine delle righe documentato dalla fonte. Se la sequenza resta incerta e cambia quale soglia risulta toccata per prima, registriamo l’esito di quel segnale come indeterminato e lo escludiamo dall’addestramento e dal Brier. Un primo tocco già accertato prima di quel millisecondo conserva il suo esito.

Se tutti i possibili tick di primo tocco raggiungono la stessa soglia nello stesso millisecondo, l’esito è osservabile per l’addestramento e il Brier. Per un trade già aperto, se l’ordine resta incerto e i prezzi di uscita differiscono, scegliamo tra quei tick il bid più basso per un long o l’ask più alto per uno short. Registriamo che il prezzo è stato scelto con il criterio prudenziale e includiamo i pip netti del trade nella media dei risultati simulati.

Nel riepilogo finale contiamo una sola volta, per tutti i modelli e i riferimenti, ciascun segnale escluso dal Brier perché l’ordine incerto dei tick impedisce di identificare la prima soglia toccata. Per ciascuna delle sei simulazioni riportiamo anche il numero di ingressi saltati a causa dell’ordine incerto e il numero di trade eseguiti con un prezzo prudenziale per lo stesso motivo. Un trade con prezzo prudenziale sia in ingresso sia in uscita conta una sola volta in quest’ultimo totale.

### Gestione delle lacune per singolo segnale

Se in un intervallo da 15 minuti previsto come negoziabile manca ogni tick EUR/USD, lasciamo mancanti sia la chiusura sia l’ampiezza della candela. Riprendiamo a emettere segnali appena tutti gli indicatori richiesti e le soglie tornano calcolabili. Per esempio, dopo una candela vuota dalle 10:00 alle 10:15 UTC saltiamo anche il segnale delle 10:30, perché manca la chiusura precedente. Se le due candele successive sono osservabili, dalle 10:45 possiamo di nuovo calcolare la variazione tra chiusure consecutive.

Se una lacuna interessa solo l’inizio di una candela da 15 minuti e la copertura riprende fino alla chiusura, conserviamo il mid finale osservato. L’ampiezza dell’intera candela resta indeterminata, quindi saltiamo il segnale a quella chiusura. Usiamo però quel mid come chiusura precedente per la variazione a 15 minuti della candela successiva.

Dopo una lacuna, se nei tick manca il massimo o il minimo bid registrato nella candela M15 del broker, consideriamo indeterminata l’ampiezza del mid e saltiamo il segnale a quella chiusura, salvo recupero delle quotazioni bid/ask verificabili dello stesso feed. Se la chiusura resta osservabile, conserviamo il mid dell’ultima quotazione bid/ask per calcolare la variazione della candela successiva.

Dopo una riapertura anomala, se ci sono tick bid/ask ma manca la candela M15 del broker e le barre vicine mostrano prezzi discordanti, consideriamo indeterminata l’ampiezza del mid fino a una verifica della copertura sullo stesso feed. Il 28 aprile 2024 applichiamo la regola alle tre candele che iniziano alle 22:15, 22:30 e 22:45 UTC. Il conteggio diagnostico delle finestre storiche per il 14 maggio tiene già conto di queste barre mancanti.

Una lacuna interna a una candela da quattro ore consente comunque di usare la variazione tra chiusure se entrambe le chiusure richieste sono ricostruibili. Per una previsione già emessa manteniamo la scadenza originaria. Per una finestra storica prevista la cui escursione massima resta indeterminabile, contiamo la finestra nel denominatore della copertura e la escludiamo dal numeratore e dalla mediana.

Conserviamo le giornate parzialmente coperte. A ogni istante candidato verifichiamo se le quotazioni disponibili permettono di ricostruire le feature e le soglie richieste. Nelle quattro settimane precedenti contiamo le finestre di quattro ore previste a ogni passo di 15 minuti e interamente comprese negli orari di negoziazione di EUR/USD. Le finestre che attraversano una chiusura programmata sono escluse dal conteggio. Se l’orario storico di Pepperstone lascia incerto se una finestra fosse interamente negoziabile, la escludiamo sia dal numeratore sia dal denominatore e riportiamo a parte il numero di finestre con orario non verificabile.

La copertura è il numero di finestre previste con escursione massima osservabile diviso per il numero di finestre previste. Dal 90% incluso calcoliamo la mediana sulle sole escursioni osservabili. Sotto il 90%, o in assenza di finestre previste, la soglia è indeterminabile. Se una feature o una soglia è indeterminabile, escludiamo il segnale per tutti i candidati e i riferimenti, sia dal Brier sia dalle simulazioni.

Per una previsione già emessa, un primo tocco accertato prima dell’interruzione conserva il suo esito. Se durante la lacuna il mid potrebbe aver toccato una soglia ed essere rientrato e l’esito resta incerto, conserviamo la previsione come indeterminata e la escludiamo dall’addestramento e dal Brier. Per periodo riportiamo separatamente gli istanti esclusi per input o soglie incompleti e le previsioni emesse con esito indeterminato. Per un ingresso documentato con uscita indeterminabile contiamo l’operazione e registriamo i pip come sconosciuti.

## Dal segnale all’operazione

Per ciascuno dei tre modelli eseguiamo due simulazioni sulle sue previsioni. Usiamo le stesse barriere e le stesse regole operative. Il riferimento di ricerca usa 1 lotto standard per ogni operazione e applica spread e commissioni indipendentemente dal saldo e dalla fascia di rischio del conto. La simulazione del conto applica anche i vincoli di volume e margine. Ognuna delle sei simulazioni gestisce la propria posizione e conserva tutti i trade che avrebbe effettivamente aperto. Anche a parità di segnale, un ingresso saltato può cambiare le opportunità successive.

Il conto simulato Pepperstone Razor MT5 è retail, denominato in euro, con capitale iniziale di 1.000 € e leva 1:30 su EUR/USD. Il margine richiesto in euro è il valore nominale in euro diviso per 30. Per esempio, 0,01 lotti corrispondono a 1.000 € di esposizione e richiedono circa 33,33 € di margine. Per ogni ingresso puntiamo a una perdita netta stimata di circa 10 € al raggiungimento della soglia avversa, pari all’1% del capitale iniziale. L’obiettivo in euro resta fisso anche dopo guadagni o perdite. Alla prima quotazione utile dimensioniamo la posizione in base alla distanza tra il prezzo di ingresso e l’uscita stimata alla soglia avversa, tenendo conto di spread e commissioni una sola volta. A parità di altre condizioni, una distanza maggiore richiede un volume minore. Per il risultato realizzato usiamo i prezzi di esecuzione simulati.

Per stimare la perdita alla soglia avversa usiamo lo spread del tick di ingresso. Per un long partiamo dall’ask osservato e stimiamo il bid di uscita sottraendo mezzo spread alla soglia inferiore. Per uno short partiamo dal bid osservato e stimiamo l’ask di uscita aggiungendo mezzo spread alla soglia superiore. La differenza tra i due prezzi incorpora già lo spread.

Per ogni volume candidato esprimiamo la perdita stimata in USD come importo positivo e la dividiamo per il mid EUR/USD della soglia avversa. Alla perdita così ottenuta in euro sommiamo le commissioni di apertura e chiusura in euro per quel volume. Su questo totale, comprensivo di spread e commissioni e calcolato prima dell’eventuale swap, verifichiamo la fascia 9–11 € e la distanza dall’obiettivo di 10 €. La perdita realizzata include lo swap applicabile se la posizione attraversa il rollover e può superare 11 €.

Per il conto da 1.000 € ricaviamo il volume minimo, il volume massimo e il passo tra i lotti ammessi dalle specifiche EUR/USD di Pepperstone Razor MT5 per il cliente retail italiano valide alla data dell’ingresso simulato. Se le specifiche disponibili non bastano a stabilire se esiste un volume ammissibile, il conto salta l’ingresso. Il segnale comporta zero operazioni e zero commissioni per quel conto. La simulazione a un lotto segue le proprie regole e la previsione contribuisce al Brier se l’esito è osservabile.

Tra i volumi consentiti e compatibili con il margine disponibile scegliamo quello che porta la perdita netta stimata più vicino a 10 €. Accettiamo valori da 9 € a 11 € inclusi. Per verificare la fascia e confrontare le distanze da 10 € usiamo il totale comprensivo delle commissioni per lato, prima di arrotondarlo per il report. Se due volumi ammissibili sono alla stessa distanza dall’obiettivo, scegliamo il volume minore. Se nessun volume rientra nella fascia, saltiamo l’ingresso e conserviamo la previsione per il Brier quando il suo esito è osservabile.

Se una lacuna lascia incerto il saldo e impedisce di verificare il margine richiesto per l’ingresso, il conto da 1.000 € resta fuori. Il segnale comporta zero operazioni e zero commissioni per quel conto. La previsione contribuisce al Brier se l’esito è osservabile. Un’operazione precedente effettivamente aperta conserva il proprio conteggio anche se il suo risultato resta sconosciuto.

1. Alla chiusura della candela ammessa registriamo le probabilità dei tre esiti. Se c’è già una posizione, conserviamo la previsione per il Brier. Anche un segnale opposto lascia proseguire la posizione con le soglie e la scadenza originarie. Con una sola posizione evitiamo di moltiplicare l’esposizione allo stesso movimento.
2. A posizione libera stimiamo il valore atteso netto in pip per long e short. Al tocco superiore attribuiamo al long la distanza in pip della soglia dal mid del segnale, al tocco inferiore la stessa distanza con segno negativo. Per la scadenza usiamo un’unica media con segno per tutte le sessioni. A ogni addestramento la calcoliamo sui segnali scaduti senza tocchi con ingresso simulabile e uscita osservabile nello storico di addestramento, misurando la variazione del mid tra i tick di ingresso e uscita. Per lo short invertiamo i segni dei tre risultati lordi. Pesiamo i risultati con le rispettive probabilità e sottraiamo una sola volta il costo stimato al segnale, uguale per le due simulazioni del modello (spread osservato e commissioni di andata e ritorno su 1 lotto standard). Scegliamo la direzione con il valore maggiore se è positivo. Se entrambi i valori sono nulli o negativi restiamo fuori. A parità di valori positivi saltiamo l’ingresso e verifichiamo il calcolo.
3. Verifichiamo il mid alla **prima quotazione successiva al segnale**. Se è strettamente tra le soglie e troviamo un volume ammissibile, simuliamo l’ingresso subito su quella quotazione, con ritardo aggiuntivo di invio pari a zero. Se è già sulla soglia o oltre, il **segnale d’ingresso scade**. Il movimento previsto è già avvenuto e sarebbe scorretto attribuirne i pip alla strategia.
4. Se il mid tocca una soglia entro la scadenza inclusa, chiudiamo al tick del primo tocco, anche se il prezzo supera la soglia. Con una finestra interamente osservata senza tocchi, l’esito predittivo è «scadenza» allo scadere delle quattro ore. Per il prezzo di uscita usiamo il primo tick disponibile alla scadenza o dopo, con copertura continua fino al tick. Per il long usiamo ask in entrata e bid in uscita, per lo short bid in entrata e ask in uscita. Questi prezzi incorporano lo spread.
5. Se dopo una lacuna la posizione potrebbe essere ancora aperta, sospendiamo i nuovi ingressi. Possiamo valutare un nuovo segnale appena il mid osservato raggiunge o supera una delle soglie originarie nella rispettiva direzione, oppure alla scadenza originaria, secondo quale evento avviene prima. A quel punto la posizione è certamente chiusa. Se il primo tocco resta indeterminabile, il risultato in pip resta sconosciuto.

### Quali casi contano nelle due valutazioni

Per ogni periodo di addestramento riportiamo, accanto alla media con segno dei pip a scadenza, il numero di scadenze utilizzabili per calcolarla e il totale delle scadenze accertate nello stesso periodo. Il primo conteggio include solo le scadenze con ingresso simulabile e uscita osservabile.

Per verificare la copertura temporale della media a scadenza, assegniamo ogni esempio utilizzabile alla settimana del suo tick di ingresso simulabile. La settimana va dalla domenica alle 00:00 UTC incluse alla domenica successiva alle 00:00 UTC escluse. Se tutte le scadenze utilizzabili del periodo di addestramento provengono da una sola settimana, usiamo comunque la loro media per stimare il valore atteso. La riportiamo nel riepilogo e, accanto ai risultati economici che dipendono da quella stima, indichiamo che le osservazioni provengono tutte dalla stessa settimana.

Se nello storico di addestramento ci sono scadenze accertate ma nessuna ha insieme un ingresso simulabile e un prezzo di uscita osservabile, la media storica dei pip a scadenza è indefinita. Manteniamo la valutazione predittiva sugli esiti osservabili. Per il periodo che usa quell’addestramento indichiamo come «non valutabile» ogni simulazione economica che richiede la media. Il campo della media resta privo di un valore numerico.

| Caso | Brier dei modelli e dei riferimenti | Pip netti per operazione |
| --- | --- | --- |
| La finestra comprende una chiusura programmata | Segnale escluso a priori, anche se poi si osserva un tocco | Nessuna operazione |
| La strategia ha già una posizione, oppure entrambi i valori attesi sono nulli o negativi | Includiamo la previsione se l’esito è osservabile | Nessuna nuova operazione. L’eventuale posizione in corso conta una sola volta alla sua chiusura |
| Long e short hanno lo stesso valore atteso netto positivo | Includiamo la previsione se l’esito è osservabile | Saltiamo l’ingresso e verifichiamo il calcolo. A parità di esiti e probabilità, i risultati lordi delle due direzioni si compensano e i costi riducono entrambi i valori |
| Il primo tocco è osservabile già sulla prima quotazione dopo il segnale | Includiamo la soglia effettivamente toccata e valutiamo le probabilità emesse prima del tocco | Il segnale d’ingresso è scaduto. Nessuna operazione, neppure a zero pip |
| Nel primo millisecondo con quotazioni dopo il segnale l’ordine dei tick è incerto. Almeno un mid è strettamente tra le soglie e almeno uno è su una soglia o oltre | Includiamo la previsione se il primo tocco è determinabile | Saltiamo l’ingresso in entrambe le simulazioni. Zero trade e zero commissioni |
| L’ordine delle possibili prime quotazioni è incerto e la simulazione aprirebbe su ognuna con lo stesso volume | Includiamo la previsione se l’esito è osservabile | Apriamo con quel volume al prezzo meno favorevole tra quelli osservati: ask più alto per il long, bid più basso per lo short |
| Il conto da 1.000 € entrerebbe su tutte le possibili prime quotazioni, ma il volume selezionato cambia a seconda del tick e l’ordine è incerto | Includiamo la previsione se l’esito è osservabile | Scegliamo il tick con l’ask più alto per il long o con il bid più basso per lo short. Usiamo il prezzo, lo spread e il volume calcolato su quello stesso tick |
| Tutti i possibili primi tick hanno il mid strettamente tra le soglie. Solo alcuni consentono un volume compatibile con rischio e margine sul conto da 1.000 € | Includiamo la previsione se l’esito è osservabile | Se l’ordine è verificabile, decide il primo tick effettivo. Se l’ordine resta incerto, il conto salta l’ingresso, con zero trade e zero commissioni. Se la simulazione a un lotto entra secondo le proprie regole, il motivo della differenza è che l’ammissibilità dell’ingresso dipende dall’ordine dei tick |
| Dopo l’ingresso il mid tocca una soglia entro quattro ore | Includiamo l’esito superiore o inferiore | Includiamo i pip netti ai prezzi simulati di entrata e uscita |
| La finestra è osservabile, trascorrono quattro ore senza tocchi e il prezzo d’uscita è osservabile | Includiamo il terzo esito, la scadenza | Se è stata aperta una posizione, includiamo il risultato effettivo simulato all’uscita, anche se negativo |
| Le quattro ore sono osservabili e senza tocchi, poi una lacuna impedisce di conoscere il prezzo di uscita | Includiamo la scadenza nel Brier | Contiamo il trade aperto e registriamo i pip come sconosciuti |
| Un buco nei dati rende indeterminabile il primo tocco | Escludiamo il caso dal Brier e ne riportiamo la frequenza | Se l’ingresso è avvenuto e l’uscita è indeterminabile, contiamo l’ingresso e registriamo il risultato in pip come sconosciuto |

## Metrica della capacità predittiva

Usiamo il punteggio di Brier multiclasse. Per ogni previsione assegniamo 1 all’esito osservato e 0 agli altri due. Sommiamo i quadrati delle differenze tra le tre probabilità previste e questi valori, poi calcoliamo la media sugli stessi istanti di test per ciascun modello e per entrambi i riferimenti. Un punteggio più basso indica previsioni probabilistiche migliori.

Sul test predittivo riportiamo accanto al Brier medio di ciascun candidato e di entrambi i riferimenti i tre contributi medi al punteggio: soglia superiore, soglia inferiore e scadenza. Per ciascun esito calcoliamo la media dell’errore quadratico della sua probabilità su tutti i segnali valutabili, inclusi quelli in cui si è verificato un altro esito. La somma dei tre contributi è il Brier medio usato per la classifica.

Per l’intero test predittivo riportiamo una sola volta il totale dei segnali valutabili e quanti hanno toccato prima la soglia superiore, quanti quella inferiore e quanti sono arrivati a scadenza senza tocchi. I tre conteggi sommano al totale e si riferiscono agli stessi segnali usati per calcolare il Brier di tutti i candidati e dei due riferimenti.

Due modelli possono indicare lo stesso esito come il più probabile e assegnargli probabilità molto diverse. Il Brier tiene conto di questa differenza, che incide anche sulla stima del valore atteso di un’operazione. Il riferimento per fascia oraria ci permette di misurare quanto si riesce già a prevedere conoscendo l’ora di emissione del segnale.

Se il primo tocco è osservabile già alla prima quotazione successiva al segnale, includiamo l’esito nel Brier per tutti i candidati e i due riferimenti, usando le probabilità emesse prima della quotazione. Riportiamo il numero di questi casi e la loro quota sul totale delle previsioni con esito osservabile.

## Metrica economica

Nel risultato economico contano soltanto i movimenti successivi all’ingresso, calcolati a partire dal prezzo di esecuzione simulato.

Per esempio, se il primo di cinque segnali long apre una posizione e gli altri quattro arrivano mentre è ancora aperta, alla chiusura registriamo una sola operazione. Se il risultato netto è positivo, contiamo una sola vincita.

Nel primo esperimento usiamo la media come unica misura di tendenza centrale per i pip netti delle operazioni con risultato conosciuto. È la metrica economica principale. Per ogni operazione chiusa calcoliamo il risultato nella direzione della posizione, includendo una sola volta lo spread e le eventuali commissioni. Per le uscite a scadenza applichiamo la regola del primo tick disponibile descritta sopra.

In entrambe le simulazioni di ciascun modello verifichiamo dagli istanti di ingresso e uscita se la posizione era aperta al rollover previsto dal broker per quella data. In tal caso contabilizziamo una sola volta l’addebito o l’accredito dello swap storico applicabile a EUR/USD sul conto di riferimento, per la direzione e il volume effettivi. L’importo entra nella curva economica dal rollover e nel risultato netto del trade. Per un trade chiuso prima del rollover lo swap è zero.

Nel primo esperimento la scelta tra long, short e nessun ingresso usa il valore atteso calcolato al segnale con le probabilità del modello, lo spread e le commissioni. Lo swap incide sul risultato economico se la posizione attraversa il rollover.

Per i rollover effettivamente attraversati cerchiamo il tasso storico documentato per la data, la direzione e il conto Razor MT5 italiano di riferimento. Se lo troviamo, calcoliamo lo swap per il volume simulato. Solo se lo swap resta indeterminabile dopo la ricerca, contiamo il trade tra le operazioni con risultato netto sconosciuto. Conserviamo i pip prima dello swap quando sono ricostruibili e includiamo nella media netta soltanto i trade con risultato completo.

Per entrambe le simulazioni calcoliamo anche il drawdown massimo sul periodo economico, ossia il calo più ampio da un picco della curva a un minimo successivo. Partiamo dal valore iniziale e aggiorniamo la curva a ogni tick disponibile, includendo il valore di liquidazione della posizione aperta (bid per il long, ask per lo short) e contando i costi una sola volta. Per il riferimento a volume fisso misuriamo il calo della curva dei pip netti cumulati. Per il conto da 1.000 € misuriamo sia il massimo calo in euro sia il massimo calo percentuale rispetto al rispettivo picco. I due massimi possono cadere in momenti diversi. Se una lacuna impedisce di ricostruire il percorso della posizione, segnaliamo la copertura incompleta del drawdown osservato.

Per il conto da 1.000 €, a ogni tick disponibile fino a quello di uscita incluso, dividiamo il risultato della posizione in USD prima delle commissioni per il mid EUR/USD dello stesso tick. Il risultato così ottenuto è in euro e incorpora già lo spread attraverso i prezzi bid e ask. Contabilizziamo le commissioni direttamente in euro.

Per il drawdown di entrambe le simulazioni, mentre la posizione è aperta deduciamo dal valore di liquidazione la commissione di chiusura stimata per il volume effettivo. Ogni tick aggiorna la stima per un’unica uscita. Quando la posizione si chiude, la commissione effettiva sostituisce quella stimata.

Per ciascun drawdown massimo misuriamo il tempo trascorso in UTC dal picco che precede il calo fino al primo tick successivo al minimo in cui la curva torna al livello del picco o lo supera. Se alla fine del test la curva è ancora sotto quel picco e il percorso osservato non mostra alcun recupero, riportiamo «ancora aperto» e il tempo trascorso dal picco fino all’ultima osservazione. Se una lacuna rende incerto il primo recupero, lo segnaliamo.

Per ciascun periodo e nel riepilogo complessivo riportiamo il numero di ingressi eseguiti, il numero di risultati conosciuti e il numero di risultati sconosciuti. Quando ci sono ingressi, riportiamo anche la percentuale di risultati sconosciuti sul totale degli ingressi. Calcoliamo la media dividendo la somma dei pip netti conosciuti per il numero di operazioni con risultato conosciuto. Se manca anche un solo risultato, il totale in pip di tutti gli ingressi resta sconosciuto. Se nessun risultato è conosciuto, la media è indefinita, anche quando gli ingressi sono zero.

Per ciascun modello, nel report del conto da 1.000 € indichiamo quanti trade hanno registrato una perdita netta realizzata strettamente superiore a 11 €, sul totale dei trade di quel modello con risultato netto conosciuto. Nel risultato includiamo lo swap applicabile.

Per confrontare le due simulazioni dello stesso modello abbiniamo gli ingressi al segnale che li ha generati, identificato dal suo istante di emissione in UTC. Per ciascun periodo e nel riepilogo complessivo contiamo una volta ogni segnale con almeno un ingresso eseguito, distinguendo gli ingressi in entrambe le simulazioni, solo nel riferimento a lotto fisso o solo nel conto da 1.000 €. Un ingresso conta anche quando il risultato dell’operazione è sconosciuto.

Solo quando entra una delle due simulazioni registriamo quale simulazione ha saltato il segnale e il motivo che ne ha determinato la decisione. Se aveva già una posizione aperta, registriamo quel motivo. Se il conto era libero e le specifiche storiche erano insufficienti per stabilire se esisteva un volume ammissibile, registriamo «volume non verificabile». Se nessun volume consentito rientrava nella fascia di rischio 9–11 €, registriamo il vincolo di rischio. Se esistevano volumi in fascia ma il margine era insufficiente per tutti, registriamo «margine insufficiente». Se i dati impedivano di stabilire la disponibilità del margine richiesto, registriamo «margine non verificabile». A fine test riepiloghiamo le frequenze per simulazione e motivo.

Per stimare l’incertezza sui pip netti medi assegniamo ogni operazione al blocco temporale dell’ingresso eseguito, usando l’istante UTC. Se l’uscita cade nel blocco successivo, tutti i pip netti dell’operazione restano attribuiti al blocco dell’ingresso. Il risultato diventa utilizzabile solo quando è osservabile.

### Scelta della durata dei blocchi

Per l’analisi principale fissiamo in anticipo il seme casuale a 42 sia per i rimescolamenti che determinano la durata dei blocchi sia per i ricampionamenti che stimano gli intervalli di confidenza. Ciascuna procedura usa un proprio generatore, separato anche da quello della MLP. A parità di dati e procedura possiamo così riprodurre le estrazioni anche eseguendo la sola analisi statistica.

Scegliamo separatamente la durata per i pip e quella per il Brier, usando i quattro trimestri di validazione da agosto 2024 a luglio 2025. In ogni trimestre usiamo previsioni di modelli addestrati sullo storico precedente. Partiamo da una settimana.

- **Pip netti.** Usiamo una durata comune alle sei simulazioni. Per ciascuna, il contributo di una settimana alla media è proporzionale al numero di trade con risultato conosciuto. Per misurare gli scostamenti dalla media complessiva sommiamo, per quei trade, la differenza tra i pip netti di ciascuno e la media della simulazione. Una settimana senza risultati conosciuti contribuisce zero e conserva il suo posto nel calendario.
- **Brier.** Dopo aver selezionato i parametri di ciascuna versione, scegliamo una durata comune a nove confronti appaiati. Per ognuna delle tre famiglie confrontiamo base e riferimento storico complessivo, trend e riferimento storico complessivo, base e trend. Usiamo le differenze di Brier sugli stessi segnali e diamo lo stesso peso a ciascuna previsione. Fissiamo la durata prima di scegliere se includere il trend.

Per ogni serie formiamo coppie di blocchi consecutivi appartenenti allo stesso trimestre di validazione. Su queste coppie calcoliamo la correlazione di Pearson tra il contributo alla media del primo blocco e quello del blocco successivo. Per ciascun gruppo (sei simulazioni o nove confronti) segnaliamo le serie con correlazione indefinita e prendiamo il massimo dei valori assoluti delle sole correlazioni definite. Se tutte le correlazioni del gruppo sono indefinite, registriamo il massimo come «non valutabile». Applichiamo questa regola sia all’ordine osservato sia a ciascun rimescolamento.

Per ciascun gruppo e per ogni durata verificata eseguiamo 10.000 rimescolamenti. Rimescoliamo i blocchi all’interno di ciascun trimestre, mantenendo intatto ogni blocco e usando lo stesso ordine per tutte le serie del gruppo. A ogni rimescolamento ricalcoliamo le correlazioni con la stessa regola e registriamo il massimo in valore assoluto. Se il massimo osservato supera il 95° percentile dei massimi rimescolati, passiamo a due settimane. Ripetiamo la verifica sui blocchi di due per decidere se arrivare a quattro. Quattro settimane sono il massimo. Se la dipendenza persiste anche a quella durata, riportiamo le medie osservate e segnaliamo che lo storico limita la precisione della stima d’incertezza.

Se il massimo osservato è «non valutabile» o nessun rimescolamento produce un massimo definito, il controllo resta indeterminato. Per il gruppo interessato stimiamo e riportiamo gli intervalli di confidenza con entrambe le durate in esame. Per esempio, se la scelta è tra due e quattro settimane, la media osservata è la stessa e calcoliamo un intervallo per ciascuna durata. Sosteniamo una conclusione solo se entrambi gli intervalli la supportano. Se la conclusione cambia, segnaliamo che dipende dalla durata dei blocchi. Se manca un intervallo, indichiamo che il confronto è incompleto.

### Intervalli di confidenza e criteri economici

Per il Brier e per i pip netti, ogni blocco settimanale inizia la domenica alle 00:00 UTC incluse e termina la domenica successiva alle 00:00 UTC escluse. Per il Brier conta l’istante di emissione della previsione, per i pip netti quello dell’ingresso eseguito.

Quando stimiamo un intervallo di confidenza al 95%, eseguiamo 10.000 ricampionamenti a blocchi per ciascun confronto di Brier e 10.000 per la media dei pip netti per operazione.

Usiamo il 2,5° e il 97,5° percentile dei valori definiti nei ricampionamenti come limiti dell’intervallo al 95%. Per ciascun intervallo riportiamo quante delle 10.000 estrazioni hanno prodotto un valore indefinito.

Nel ricampionamento conserviamo anche i blocchi parziali all’inizio e alla fine di ciascun periodo di valutazione. Per il Brier consideriamo le previsioni emesse nella porzione di settimana compresa nel periodo e con esito osservabile secondo le regole del test. Per i pip netti contiamo gli ingressi eseguiti in quella porzione e includiamo nella media i soli risultati conosciuti.

Nel ricampionamento economico manteniamo anche le settimane senza ingressi. In ciascuna estrazione dividiamo la somma dei pip netti conosciuti per il numero di operazioni con risultato conosciuto nei blocchi estratti, contando le ripetizioni. Una settimana senza ingressi contribuisce con zero operazioni. Se il denominatore è zero, la media dell’estrazione è indefinita. Accanto alla media osservata riportiamo il numero di operazioni con risultato conosciuto, il numero di settimane in cui è avvenuto almeno uno di questi ingressi e il totale delle settimane osservate.

Per ciascuna delle sei simulazioni riportiamo fianco a fianco numero di trade, pip netti medi e drawdown massimo, confrontando i modelli sullo stesso periodo e a parità di tipo di conto. La verifica economica principale usa la simulazione a 1 lotto fisso di ogni primo classificato per Brier. Per ciascuno riportiamo se soddisfa entrambi i criteri seguenti. I risultati del conto da 1.000 € e quelli degli altri modelli servono al confronto. Se scegliamo un altro modello in base al rendimento o alla stabilità osservati, la verifica indipendente di quella scelta richiede dati successivi al 28 luglio 2026.

Per ogni simulazione calcoliamo la media sulle sue operazioni con risultato conosciuto. Se provengono da un unico blocco temporale, riportiamo la media e indichiamo che l’evidenza è insufficiente per sostenere un vantaggio economico. Se provengono da più blocchi, stimiamo l’intervallo al 95% ricampionando i blocchi. Applichiamo i seguenti criteri al confronto principale.

1. Il limite inferiore dell’intervallo di confidenza della media completa è maggiore di zero.
2. Il totale netto resta maggiore di zero dopo aver escluso dal conteggio il 5% delle operazioni con il risultato netto in pip più alto. Arrotondiamo per eccesso il numero da escludere. Riportiamo il numero escluso e il totale residuo. Se non restano operazioni, il controllo non può sostenere un vantaggio.

Il primo controllo misura l’incertezza sulla media, che riportiamo anche quando l’intervallo comprende zero. Il secondo verifica se poche operazioni eccezionali sostengono da sole l’intero guadagno. L’esclusione del 5% vale solo per questo controllo.

## Indicatori comuni a 15 minuti

Alla chiusura di ogni candela EUR/USD da 15 minuti calcoliamo la variazione del mid tra le ultime due chiusure consecutive. Sottraiamo il mid della chiusura precedente da quello della chiusura corrente ed esprimiamo la differenza in pip, mantenendo il segno. Per esempio, da 1,0800 a 1,0805 la variazione è +5 pip. Tutti e tre i modelli ricevono questo indicatore in entrambe le versioni.

Dopo una chiusura programmata del mercato EUR/USD, attendiamo due chiusure consecutive da 15 minuti osservabili successive alla riapertura. La prima fornisce il mid di partenza e la seconda permette di calcolare la variazione ed emettere il primo segnale, se sono soddisfatte le altre condizioni di ammissione.

Il secondo indicatore comune è la differenza in pip tra il massimo e il minimo del mid osservati nella candela da 15 minuti appena chiusa. A parità di variazione tra chiusure, questo valore distingue candele in cui il prezzo ha oscillato di più o di meno. Anche questo indicatore entra in entrambe le versioni di ciascun modello.

Il terzo indicatore comune è la distanza effettiva in pip dal mid del segnale a ciascuna soglia. Forniamo a entrambe le versioni dei tre modelli un solo valore, uguale per il lato superiore e quello inferiore. È la distanza usata per fissare le soglie al segnale, dopo aver applicato il minimo legato al costo stimato.

Alla chiusura di ogni candela, entrambe le versioni dei tre modelli ricevono anche quattro indicatori di sessione, uno per Sydney, Tokyo, Londra e New York. Ciascuno vale 1 se la sessione è attiva all’istante del segnale e 0 altrimenti. Durante una sovrapposizione valgono 1 tutti gli indicatori delle sessioni attive. Usiamo l’ora locale di ciascun centro alla data del segnale, tenendo conto dei cambi d’ora. Le sei fasce fisse di quattro ore UTC servono al calcolo delle frequenze storiche del riferimento per fascia oraria.

### Orari delle sessioni

| Centro | Fuso IANA | Inizio incluso (ora locale) | Fine esclusa (ora locale) |
| --- | --- | --- | --- |
| Sydney | `Australia/Sydney` | 07:00 | 16:00 |
| Tokyo | `Asia/Tokyo` | 09:00 | 18:00 |
| Londra | `Europe/London` | 08:00 | 17:00 |
| New York | `America/New_York` | 08:00 | 17:00 |

All’importazione identifichiamo la convenzione temporale dell’archivio. Per usare un tick dobbiamo poterlo ricondurre a un istante UTC univoco, anche quando un’ora locale si ripete al cambio d’ora. Registriamo in UTC gli istanti di tick, segnali e scadenze. Le quattro ore fino alla scadenza sono quattro ore trascorse a partire dal segnale.

Per calcolare ciascun indicatore convertiamo l’istante UTC del segnale nella data e ora locale del centro con le regole storiche del suo fuso. Per esempio, il 16 marzo 2026 alle 12:00 UTC sono le 12:00 a Londra e le 08:00 a New York. Il 30 marzo alla stessa ora UTC sono le 13:00 a Londra e ancora le 08:00 a New York. In entrambi i casi l’indicatore di New York vale 1 già al segnale delle 12:00 UTC, perché l’inizio è incluso.

Se il calendario ufficiale delle festività bancarie applicabile al centro, nella versione disponibile al segnale, indica una festività bancaria per l’intera giornata locale, il suo indicatore vale 0 per quella data. Gli altri centri seguono ciascuno il proprio calendario. Il segnale resta ammissibile se il calendario di EUR/USD prevede che il mercato sia aperto per tutta la finestra fino alla scadenza inclusa.

Se il calendario della sessione valutaria di un centro disponibile al segnale indica una chiusura anticipata, il suo indicatore passa a 0 esattamente all’ora locale prevista e resta a 0 per il resto della giornata. Per esempio, se la chiusura è prevista alle 13:00, la sessione ancora attiva alle 12:45 risulta già chiusa al segnale delle 13:00. In assenza di una fonte specifica per il mercato valutario del centro che documenti l’orario ridotto, manteniamo l’orario ordinario. Un avviso sulla sola chiusura anticipata della Borsa di Londra lascia la fine della sessione valutaria alle 17:00 locali.

## Confronto del trend a 4 ore e giornaliero

Per ogni famiglia di modelli confrontiamo due versioni. La prima usa le candele EUR/USD da 15 minuti. La seconda aggiunge indicatori di trend calcolati sulle candele EUR/USD a 4 ore e giornaliere già chiuse al momento della previsione.

La candela giornaliera va dalla mezzanotte UTC alla mezzanotte UTC successiva. Le candele da quattro ore iniziano alle 00:00, 04:00, 08:00, 12:00, 16:00 e 20:00 UTC. Entrambi gli intervalli includono l’inizio ed escludono la fine. Al segnale delle 08:00 UTC possiamo usare la candela 04:00–08:00 appena chiusa. Un tick delle 08:00:00 UTC appartiene alla candela 08:00–12:00.

Per tutti e tre i modelli, la versione con il trend include la variazione con segno del mid tra le ultime due chiusure consecutive da quattro ore già disponibili al segnale. Sottraiamo il mid della chiusura precedente da quello della chiusura più recente ed esprimiamo la differenza in pip. Per esempio, al segnale delle 09:15 UTC usiamo le chiusure delle 04:00 e delle 08:00 UTC. Se manca una delle due chiusure, l’indicatore torna disponibile alla prima coppia di chiusure osservabili distanti esattamente quattro ore.

Dopo la riapertura del fine settimana, per il primo esperimento richiediamo due chiusure consecutive e osservabili da quattro ore successive alla riapertura. Dalla seconda chiusura la variazione è disponibile. Fino a quel momento escludiamo i segnali dal confronto tra versione base e versione con trend, anche quando la variazione a 15 minuti è già calcolabile.

La versione con il trend include anche la variazione giornaliera con segno, in pip. Alla chiusura di ogni candela da 15 minuti usiamo il mid dell’ultima chiusura giornaliera UTC già disponibile meno il mid della chiusura giornaliera precedente. Il valore si aggiorna alla successiva chiusura giornaliera.

Dopo la pausa del fine settimana conserviamo l’ultima variazione giornaliera valida già calcolata prima della pausa. I segnali del lunedì possono entrare nel confronto appena sono disponibili il trend a quattro ore e gli altri input richiesti. Aggiorniamo il trend giornaliero con la prima variazione completa tra due chiusure giornaliere UTC consecutive e osservabili successive alla riapertura. Per una riapertura la domenica sera, alle 00:00 UTC di martedì usiamo la differenza tra quella chiusura e le 00:00 UTC di lunedì. Il salto di prezzo del fine settimana resta escluso dal calcolo.

Applichiamo la stessa regola dopo una festività infrasettimanale se il calendario storico di Pepperstone conferma la chiusura di EUR/USD per l’intera giornata UTC. Alla riapertura conserviamo il trend precedente fino alla prima variazione completa tra due chiusure giornaliere successive alla riapertura. Se è festivo un singolo centro finanziario e il broker mantiene il normale orario di negoziazione su EUR/USD, aggiorniamo il trend con le chiusure osservate come di consueto.

Se Pepperstone chiude EUR/USD in anticipo e il mercato resta chiuso fino alla fine della giornata UTC, prendiamo come chiusura giornaliera l’ultimo mid osservato prima della chiusura programmata, purché l’orario sia documentato e la copertura dei tick sia verificabile fino a quell’ora. La chiusura diventa disponibile per il calcolo del trend alle 00:00 UTC del giorno successivo.

Se una lacuna impedisce di ricostruire il mid di chiusura e disponiamo soltanto di una candela del broker basata sul bid, usiamo la candela come riscontro della lacuna. Il mid di chiusura resta mancante perché manca l’ask della stessa quotazione.

Per una chiusura giornaliera attesa in una giornata negoziabile cerchiamo prima di recuperare il mid da una quotazione bid/ask verificabile dello stesso feed. Se la chiusura resta mancante, conserviamo temporaneamente l’ultima variazione giornaliera valida, se disponibile. Possiamo usare il segnale se le altre feature e le soglie sono osservabili. La prima chiusura osservata dopo la lacuna fornisce il nuovo punto di partenza. Alla successiva chiusura giornaliera UTC consecutiva e osservabile aggiorniamo il trend.

Se una seconda chiusura attesa manca prima di questo aggiornamento, sospendiamo il confronto da quella chiusura, anche quando tra le due mancanti ne abbiamo osservata una. Riprendiamo quando due chiusure giornaliere UTC consecutive e osservabili permettono di aggiornare il trend. Le giornate di chiusura programmata completa seguono la regola delle pause documentate. Per i segnali che usano il trend precedente a causa della lacuna registriamo l’istante UTC in cui quel trend era stato calcolato e ne riportiamo il conteggio nel riepilogo. Questa informazione serve al report.

Per ciascuno dei quattro trimestri di validazione contiamo i segnali ammessi grazie all’uso temporaneo del trend giornaliero precedente. Riportiamo separatamente quelli conservati dopo una pausa programmata e quelli conservati a causa di una lacuna dell’archivio. Contiamo ogni istante una sola volta per il confronto comune ai modelli e solo se soddisfa tutte le altre condizioni di ammissione.

Per il primo esperimento l’elenco degli input è fissato per tutte e tre le famiglie. La versione base usa sette feature: variazione del mid a 15 minuti, ampiezza dell’ultima candela da 15 minuti, distanza delle soglie e quattro indicatori di sessione. La versione con il trend usa queste sette feature più le variazioni del mid a quattro ore e giornaliera, per un totale di nove. Eventuali aggiunte o modifiche saranno oggetto di esperimenti successivi.

Valutiamo entrambe le versioni sugli stessi istanti, con le stesse soglie e la stessa scadenza. Entrambe possono generare segnali long o short a prescindere dalla direzione del trend.

Durante lo sviluppo confrontiamo le due versioni su periodi di validazione successivi ai rispettivi periodi di addestramento. Sugli stessi segnali calcoliamo il Brier medio del modello a 15 minuti meno quello del modello con il trend. Stimiamo l’intervallo di confidenza al 95% ricampionando a blocchi le differenze appaiate. Scegliamo il modello con il trend solo se il limite inferiore è maggiore di zero. In tutti gli altri casi scegliamo il modello a 15 minuti. Registriamo la scelta prima di aprire il test predittivo.

Ogni famiglia ha una sola voce nella classifica del test predittivo. Il suo punteggio è il Brier medio della versione scelta in validazione. Accanto alla classifica riportiamo anche la differenza di Brier tra le due versioni sul test predittivo, per misurare il contributo degli indicatori di trend. La versione scelta in validazione conserva il posto in classifica anche se l’altra ottiene un Brier più basso sul test.

## Separazione temporale e valutazione delle previsioni sovrapposte

Su EUR/USD il test predittivo va dal 1° agosto 2025 al 31 gennaio 2026 inclusi e determina la classifica dei tre modelli. Il test finale della strategia va dal 1° febbraio al 28 luglio 2026 inclusi. Le date dell’esperimento sono in UTC. Nell’archivio privato le partizioni delle quattro coppie portano date dal 4 aprile 2023 al 28 luglio 2026 inclusi. La verifica dell’orologio riguarda EUR/USD, unica coppia del primo esperimento. Il primo tick della partizione del 4 aprile riporta 00:00:31.896 sul server e corrisponde al **3 aprile 2023 alle 21:00:31.896 UTC**.

Per convertire `time_msc` di EUR/USD in UTC sottraiamo due ore durante l’ora solare di New York e tre durante l’ora legale di New York, anche nelle settimane in cui l’Europa osserva già un altro orario. Ricaviamo la data UTC di ciascun tick prima di costruire candele, sessioni e scadenze. [Convenzione del server Pepperstone](https://pepperstone.com/en-gb/about-us/trading-hours)

Abbiamo confrontato in sola lettura tutte le 860 partizioni giornaliere EUR/USD contenenti tick, da aprile 2023 a luglio 2026. Per ciascuna abbiamo confrontato le variazioni tra chiusure orarie del mid locale con quelle del bid Dukascopy tra le 05:00 e le 19:00 UTC, provando scarti da zero a quattro ore. In 859 giornate tutti e cinque gli scarti avevano almeno otto variazioni confrontabili e lo scarto previsto ha ottenuto la correlazione più alta, almeno 0,90. Il 14 maggio 2024 la lacuna limita gli scarti confrontabili, ma la verifica indipendente al minuto delle 12:00–13:00 UTC conferma le tre ore anche per questa giornata. In totale risultano 264 giornate a UTC+2 e 596 a UTC+3. Il confronto controlla l’allineamento orario e lascia distinta la verifica della continuità dei tick. [Storico Dukascopy](https://www.dukascopy.com/swiss/english/marketwatch/historical/)

Un secondo confronto, sulle variazioni del mid a un minuto con FXCM, conferma lo scarto il venerdì precedente e il lunedì successivo a ciascuno dei sei cambi d’ora statunitensi nello storico, oltre che ai sei cambi europei. Per esempio, nel 2026 lo scarto passa da +2 il 6 marzo a +3 il 9 marzo e resta +3 il 27 e il 30 marzo. Il 28 luglio 2026 il confronto con i tick Dukascopy conferma +3 sia alle 12:00–13:00 UTC (correlazione 0,9871) sia nell’ultima ora, 20:00–21:00 UTC (0,9589 sulle 56 variazioni confrontabili). [Barre FXCM in UTC](https://github.com/fxcm/MarketData#candles) · [Tick Dukascopy dell’ultima ora](https://datafeed.dukascopy.com/datafeed/EURUSD/2026/06/28/20h_ticks.bi5)

Su EUR/USD il buco identificato nella partizione del 14 maggio 2024 va dalle 21:42:11.674 UTC del 13 maggio alle 08:13:05.595 UTC del 14 maggio, applicando lo scarto osservato di tre ore. Il broker conserva 41 barre da 15 minuti interamente prive di tick nell’archivio grezzo. I 15 minuti usati per individuare le pause sono una soglia di verifica della copertura. L’utilizzabilità di ciascun segnale dipende dagli input e dall’esito effettivamente osservabili.

Alla riapertura del 28 aprile 2024 il primo tick archiviato è delle 22:01:00.209 UTC (29 aprile, 01:01:00.209 sul server). La causa del ritardo rispetto all’orario ordinario resta da chiarire. Nei tre quarti d’ora dalle 22:15 alle 23:00 UTC ci sono tick bid/ask ma mancano le corrispondenti barre M15 del broker. Nella barra 23:00–23:15 il massimo bid del broker supera di 3,5 pip quello dei tick. La chiusura bid coincide e il mid finale è osservato. Saltiamo il segnale delle 23:15 e conserviamo quella chiusura. Nella barra 23:15–23:30 tutti e quattro i prezzi bid coincidono. La variazione M15 è quindi +1,40 pip. Per il confronto comune, il primo candidato con due chiusure H4 dopo il weekend è il 29 aprile alle 04:00 UTC. Tra i mid delle 00:00 e delle 04:00 la variazione è di +9,25 pip.

Nella partizione del 5 giugno 2025, la pausa cade il **4 giugno UTC**, dalle 21:15:19.719 alle 21:42:25.633 (27 minuti e 5,914 secondi fra tick). In entrambe le barre M15 interessate il broker registra estremi bid che mancano nei tick. Anche dopo la ripresa, nelle barre 21:45–22:00 e 22:00–22:15 gli estremi bid divergono. Nella seconda la chiusura bid coincide. Nella barra 22:15–22:30 coincidono apertura, massimo, minimo e chiusura bid. Alle 22:30 si può quindi riesaminare il candidato usando il mid osservato alla chiusura delle 22:15 come riferimento per la variazione M15. Il confronto sul bid fornisce un controllo parziale del mid.

Prima di addestrare i tre modelli applichiamo ai dati di sviluppo le regole di ammissione e di ricostruzione degli esiti. Contiamo gli istanti da 15 minuti utilizzabili, con input, soglie ed esito osservabili. Per misurare l’impatto delle lacune documentate distinguiamo gli istanti in cui la lacuna impedisce di emettere il segnale dalle previsioni già emesse per cui rende indeterminabile il primo tocco. Il conteggio è comune ai tre modelli.

Se una lacuna rende indisponibili più elementi richiesti allo stesso istante UTC, contiamo quell’istante una sola volta nel totale delle esclusioni e registriamo tutti gli elementi mancanti. Nei conteggi per motivo lo stesso istante può quindi comparire più volte.

Usiamo il 14 maggio 2024 come primo caso di verifica. Le 12:00–13:00 UTC del feed indipendente Dukascopy corrispondono alle 15:00–16:00 nei valori grezzi di `time_msc`. Sulle 59 variazioni tra 60 chiusure a un minuto la correlazione è 0,9989 con questo allineamento e 0,1751 leggendo il campo direttamente come UTC. Le 41 candele completamente vuote iniziano dalle 21:45 UTC del 13 maggio alle 07:45 UTC del 14 maggio incluse. Dopo la ripresa, i mid di chiusura delle 08:15 e delle 08:30 UTC differiscono di 0,50 pip. [Tick di riferimento Dukascopy, 14 maggio 2024, ore 12 UTC](https://datafeed.dukascopy.com/datafeed/EURUSD/2024/04/14/12h_ticks.bi5)

Il primo candidato per il confronto comune è alle 16:00 UTC del 14 maggio (19:00 nell’archivio). Ricostruendo le candele sui confini UTC, dalle 12:00 alle 16:00 il mid varia di +25,80 pip in quattro ore. La variazione a 15 minuti è +0,60 pip e l’ampiezza è 6,45 pip. La chiusura delle 00:00 UTC del 14 cade nel buco. In base alla regola della singola chiusura mancante, resta in vigore il trend calcolato alle 00:00 UTC di sabato 11 maggio, che contiene il movimento del venerdì prima della pausa: −12,05 pip (chiusure del 10 e dell’11 maggio, entrambe alle 00:00 UTC).

Il 14 maggio 2024, dalle 16:00 alle 20:00 UTC, la finestra del candidato rientra nell’orario ordinario EUR/USD e termina prima della pausa giornaliera delle 20:59 UTC. Nei 16 quarti d’ora dell’intervallo si osservano 15.641 tick bid/ask e i prezzi bid di apertura, massimo, minimo e chiusura coincidono in ciascun quarto con la candela M15 del broker. Questo riscontro a posteriori riguarda la copertura dei prezzi. Per ammettere il segnale occorre anche verificare l’orario di negoziazione conoscibile alle 16:00. [Orario ordinario, condizioni Pepperstone UK, §1.36–1.38](https://files.pepperstone.com/legal/UK_EU/UK_Ts_and_Cs.pdf)

La tabella Pepperstone archiviata il 23 aprile riporta variazioni per il 25 e il 30 aprile su altri strumenti e conserva l’orario ordinario del Forex. La tabella di maggio recuperata nella copia del 18 maggio elenca date dal 15 in avanti. Manca una comunicazione applicabile a EUR/USD che permetta di verificare le eccezioni della prima metà di maggio entro l’istante del segnale. Il candidato delle 16:00 resta escluso con motivo «orario di negoziazione non verificabile». [Calendario Pepperstone di aprile](https://web.archive.org/web/20240423230017/https://pepperstone.com/en-au/trading/trading-hours/) · [Calendario Pepperstone acquisito il 18 maggio](https://web.archive.org/web/20240518123502/https://pepperstone.com/en/trading/trading-hours/)

L’utente ha confermato di non avere conservato l’avviso per la prima metà di maggio 2024.

Per misurare l’effetto delle lacune sulle quattro settimane precedenti, con il solo orario ordinario si contano 1.564 finestre storiche. Escludendo le interruzioni superiori a 15 minuti restano 1.516 finestre, con mediana delle escursioni di 15,175 pip. In un secondo controllo chiediamo anche che la precedente chiusura bid e le quattro quotazioni riepilogative bid di ogni barra M15 della finestra coincidano con quelle del broker. Includiamo il tick alla scadenza quando presente. Restano 1.507 finestre su 1.564 (96,36%), con mediana di 15,10 pip. Le nove esclusioni aggiuntive riguardano la riapertura del 28 aprile UTC e la lacuna del 13–14 maggio. Le escursioni sono calcolate dai mid dei tick bid/ask. Le barre bid forniscono un riscontro parziale della copertura del mid. Questi conteggi sull’orario ordinario restano diagnostici. Per il dataset contiamo a parte le finestre con calendario incerto, come previsto dalla regola di copertura.

### Copertura dei prezzi nell’intero sviluppo

Dal primo tick del 3 aprile 2023 fino alle 00:00 UTC del 1° agosto 2025 escluse, il controllo in sola lettura comprende 62.775.932 tick EUR/USD. Abbiamo ricostruito le barre M15 dai tick bid/ask in UTC e confrontato apertura, massimo, minimo e chiusura del bid con le barre del broker. In 41 quarti d’ora il broker conserva una barra e mancano tutti i tick, nello stesso buco del 13–14 maggio 2024. In tre quarti d’ora della riapertura del 28 aprile 2024 avviene il contrario. Nove barre con tick hanno almeno un estremo bid discordante. Per l’unica chiusura con due mid diversi nell’ultimo millisecondo, l’8 aprile 2024 alle 14:30 UTC, una sola delle due quotazioni ha il bid di chiusura del broker.

Per contare le possibili previsioni partiamo dopo i 28 giorni iniziali, attendiamo due chiusure M15 dopo ciascuna riapertura ordinaria e richiediamo che le quattro ore successive, scadenza inclusa, rientrino nell’orario ordinario e terminino prima del confine di sviluppo. Sulla griglia risultano 45.864 istanti. La tabella assegna ogni istante a una sola riga.

| Esito del controllo sul candidato | Istanti |
| --- | ---: |
| Variazione e ampiezza M15 ricostruibili, senza intervalli vuoti in entrambe le fonti nelle quattro ore successive | 45.468 |
| Input M15 ricostruibili, ma la finestra futura raggiunge un intervallo vuoto in entrambe le fonti con orario da chiarire | 24 |
| Input M15 indeterminati per lacune o discordanze nei prezzi | 52 |
| Almeno una delle due barre M15 richieste cade in un intervallo vuoto in entrambe le fonti, con orario da chiarire | 316 |
| Scadenza incompatibile con la chiusura anticipata del 18 aprile 2025 | 4 |

I 52 istanti si distribuiscono tra la riapertura del 28 aprile 2024 (4), il buco del 13–14 maggio 2024 (44) e la pausa del 4 giugno 2025 (4), in UTC. Per il confronto comune tra modelli, i quattro di aprile ricadono già nell’attesa delle due chiusure H4 dopo il weekend. Restano 48 istanti con input M15 indeterminati, cui si aggiungono 29 istanti del 14 maggio con input M15 disponibili ma trend H4 indeterminato, dalle 08:45 alle 15:45 UTC incluse. Sono 77 istanti distinti con un impedimento di prezzo dopo il filtro settimanale H4. L’ammissione finale richiede anche calendario, altri input, soglie ed esito osservabile.

Per le soglie contiamo ogni finestra di quattro ore una sola volta dal primo giorno di storico, compresi i 28 giorni iniziali. Al prezzo iniziale serve una chiusura osservabile. Controlliamo le sedici barre interne e includiamo le quotazioni presenti esattamente alla scadenza. Come nella verifica di maggio, il confronto completo delle quattro quotazioni riepilogative bid è un controllo diagnostico della copertura del mid. Sulle 48.032 finestre dell’orario ordinario risultano 47.627 con prezzi utilizzabili, 57 con copertura dei prezzi insufficiente, 344 interessate da intervalli vuoti in entrambe le fonti con calendario da chiarire e 4 che attraversano la chiusura anticipata del 18 aprile 2025. Il computo include nella verifica anche l’eventuale inizio di un intervallo vuoto esattamente alla scadenza.

| Periodo di emissione UTC | Candidati con perdita per i soli input M15 | Finestre storiche con prezzi utilizzabili, per data di inizio UTC | Finestre storiche con copertura dei prezzi insufficiente |
| --- | ---: | ---: | ---: |
| Prima della validazione, fino al 31 luglio 2024 | 48 | 27.201 | 53 |
| Agosto–ottobre 2024 | 0 | 5.214 | 0 |
| Novembre 2024–gennaio 2025 | 0 | 5.029 | 0 |
| Febbraio–aprile 2025 | 0 | 4.984 | 0 |
| Maggio–luglio 2025 | 4 | 5.199 | 4 |

Per ogni candidato abbiamo contato di nuovo le finestre comprese nei 28 giorni precedenti con scadenza strettamente anteriore all’emissione. Tenendo a parte le 344 finestre con calendario da chiarire e le quattro che attraversano la chiusura anticipata documentata, il minimo diagnostico è 1.507 su 1.560 (96,60%), il 14 maggio 2024 alle 13:30 UTC. Tutti i candidati controllati superano il 90% sotto queste ipotesi. Se tutte le assenze venissero imputate a perdita di dati sull’orario ordinario, 2.195 istanti scenderebbero sotto il 90%. I due calcoli misurano l’effetto della classificazione del calendario. Per il 14 maggio alle 16:00 resta valida l’esclusione già registrata.

Le assenze comuni alle due fonti interessano Natale e Capodanno delle stagioni 2023–24 e 2024–25, alcune chiusure anticipate apparenti e la riapertura anomala del 28 aprile 2024. Il calendario di aprile 2025 conferma per il Forex la chiusura alle 22:55 server (19:55 UTC) del 18 aprile. La copia recuperata è del 29 aprile: corrobora la chiusura a consuntivo, mentre la disponibilità dell’avviso prima del segnale resta da documentare. I conteggi descrivono la copertura dei prezzi senza attestare il calendario storico di tutte le altre sedute. [Calendario Pepperstone di aprile 2025](https://web.archive.org/web/20250429154007/https://pepperstone.com/en/ways-to-trade/trading-hours/)

#### Verifica delle quattro sedute festive

Ciascuna delle quattro date in tabella è una giornata del server Pepperstone in ora solare (UTC+2). Dalle 22:00 UTC della vigilia alle 22:00 UTC della festività, fine esclusa, l’archivio EUR/USD contiene zero tick e zero barre M15 in tutti e quattro i casi. In ogni festività si osservano nuovamente tick dopo le 22:01 UTC, già nella giornata successiva del server. Ogni giornata server interessa 79 finestre storiche da quattro ore sulla griglia ordinaria.

| Festività sul server | Ultimo tick prima della pausa, UTC | Primo tick dopo la pausa, UTC | Riscontro sul calendario Pepperstone |
| --- | --- | --- | --- |
| 25 dicembre 2023 | 22 dicembre 21:25:59.657 | 25 dicembre 22:01:12.766 | Orario non verificabile con gli avvisi reperiti |
| 1° gennaio 2024 | 29 dicembre 2023 21:25:55.702 | 1° gennaio 22:01:00.391 | Orario non verificabile con gli avvisi reperiti |
| 25 dicembre 2024 | 24 dicembre 19:55:56.151 | 25 dicembre 22:01:00.542 | Orario non verificabile con gli avvisi reperiti |
| 1° gennaio 2025 | 31 dicembre 2024 19:55:58.546 | 1° gennaio 22:01:01.129 | Chiusura Forex confermata a consuntivo |

La tabella Pepperstone di gennaio 2025 indica «Closed» per FX il giorno 1. La prima copia reperita è del 16 gennaio alle 07:57:35 UTC. Questa data attesta che l’informazione era disponibile entro quel momento. La copia inglese del 23 gennaio conferma la stessa riga. Per i segnali del 1° gennaio l’orario resta non verificabile all’emissione. Per i segnali dal 16 gennaio alle 08:00 UTC la chiusura è documentata anche per il calcolo retrospettivo delle soglie. Sulla griglia ordinaria di sviluppo, 742 istanti tra quel momento e il 29 gennaio alle 17:45 UTC comprendono ancora almeno una delle 79 finestre festive nei 28 giorni precedenti. Le finestre interessate restano fuori da entrambi i termini del rapporto di copertura. [Copia Pepperstone del 16 gennaio](https://web.archive.org/web/20250116075735/https://pepperstone.com/en-ae/ways-to-trade/trading-hours/) · [Copia Pepperstone del 23 gennaio](https://web.archive.org/web/20250123071655/https://pepperstone.com/en/ways-to-trade/trading-hours/)

Per le altre tre date, le copie di dicembre 2023 consultate mostrano ancora le festività di novembre e la copia del 4 dicembre 2024 riporta variazioni solo per il 6 e il 16 dicembre. Nel riepilogo a consuntivo passano a chiusura documentata 79 delle 344 finestre da chiarire. Ne restano 265, di cui 237 nelle altre tre festività e 28 in altri intervalli. Sul totale di 48.032 finestre si riconciliano così 47.627 con prezzi utilizzabili, 57 con prezzi insufficienti, 83 incompatibili con chiusure documentate a consuntivo e 265 con calendario da chiarire. Il minimo diagnostico mobile resta 96,60% perché le 79 finestre erano già tenute fuori dal denominatore. [Copia Pepperstone dell’11 dicembre 2023](https://web.archive.org/web/20231211030925/https://pepperstone.com/th-th/trading/trading-hours/) · [Copia Pepperstone del 4 dicembre 2024](https://web.archive.org/web/20241204180312/https://pepperstone.com/th-th/ways-to-trade/trading-hours/)

#### Le 28 finestre con calendario incerto nelle sei sedute parziali

Abbiamo ricostruito le finestre storiche di quattro ore sulla griglia a 15 minuti e confrontato i quarti d’ora in cui mancano sia i tick sia le barre M15 del broker. Gli intervalli in tabella indicano il primo e l’ultimo **inizio** di finestra interessato, estremi inclusi. Tutte le date e le ore sono UTC.

| Data UTC | Inizi delle finestre | Finestre | Riscontro sui tick EUR/USD |
| --- | --- | ---: | --- |
| 22 dicembre 2023 | 17:30–17:45 | 2 | Ultimo tick alle 21:25:59.657 |
| 29 dicembre 2023 | 17:30–17:45 | 2 | Ultimo tick alle 21:25:55.702 |
| 29 marzo 2024 | 16:00–16:45 | 4 | Ultimo tick alle 19:55:58.031 |
| 28 aprile 2024 | 21:15–22:00 | 4 | Primo tick dopo il fine settimana alle 22:01:00.209 |
| 24 dicembre 2024 | 16:00–17:45 | 8 | Ultimo tick alle 19:55:56.151 |
| 31 dicembre 2024 | 16:00–17:45 | 8 | Ultimo tick alle 19:55:58.546 |

In cinque sedute, 24 finestre scadono dopo l’ultimo tick osservato. Per esempio, il 22 dicembre la finestra delle 17:30 scade alle 21:30. Il 28 aprile le quattro finestre iniziano prima del primo tick della riapertura e manca il mid di partenza. Si tratta di finestre per stimare la distanza delle soglie. Il conteggio delle previsioni e quello delle operazioni sono distinti.

Nelle fonti reperite manca un avviso Pepperstone datato che confermi una variazione per EUR/USD in una delle sei sedute. Le copie del 1° e dell’11 dicembre 2023 riportano ancora le festività di novembre. Per il 29 marzo 2024 manca il calendario applicabile al Venerdì Santo di quell’anno. Prima della riapertura del 28 aprile, la copia europea del 13 aprile elenca il 4 e il 25 aprile e quella australiana del 23 aprile riporta variazioni per altri strumenti. L’orario Forex ordinario prevedeva la riapertura alle 21:01 UTC. Il ritardo di un’ora osservato nei prezzi resta senza causa accertata. La copia del 4 dicembre 2024 riporta variazioni per il 6 e il 16 dicembre. [Pepperstone, 1° dicembre 2023](https://web.archive.org/web/20231201093411/https://pepperstone.com/en/trading/trading-hours/) · [11 dicembre 2023](https://web.archive.org/web/20231211030925/https://pepperstone.com/th-th/trading/trading-hours/) · [13 aprile 2024, edizione UE](https://web.archive.org/web/20240413003853/https://pepperstone.com/en-eu/trading/trading-hours/) · [23 aprile 2024](https://web.archive.org/web/20240423230017/https://pepperstone.com/en-au/trading/trading-hours/) · [4 dicembre 2024](https://web.archive.org/web/20241204180312/https://pepperstone.com/th-th/ways-to-trade/trading-hours/)

Le 28 finestre restano classificate «orario di negoziazione non verificabile» e sono escluse da numeratore e denominatore della copertura. Insieme alle 237 delle tre festività intere ancora da chiarire, sono 265. L’orario dell’ultimo o del primo tick documenta il limite delle quotazioni osservate. Per riclassificare una seduta come chiusura o riapertura programmata serve un avviso applicabile con data verificabile.

L’utente ha scaricato lo storico e ha confermato di non avere conservato e-mail o avvisi MT5 di Pepperstone sugli orari di queste sei sedute.

#### Segnali prima delle lacune di maggio 2024 e giugno 2025

Abbiamo verificato quali previsioni EUR/USD avrebbero avuto la scadenza a quattro ore ancora aperta all'inizio delle due lacune. In entrambe le date la pausa giornaliera ordinaria era dalle 20:59 alle 21:01 UTC. Una previsione emessa prima della pausa e ancora aperta all'inizio della lacuna avrebbe attraversato la chiusura programmata. Dopo la riapertura, la seconda chiusura M15 cadeva alle 21:30 UTC.

Il 13 maggio 2024 l'unico candidato precedente alla lacuna era quindi quello delle 21:30 UTC. L'ultimo tick prima del segnale è delle 21:29:52.657 UTC. Sull'orario ordinario, 1.571 delle 1.579 finestre delle quattro settimane precedenti superano il controllo dei prezzi. La mediana diagnostica delle escursioni è 15,35 pip per lato. Nei 158 tick dal segnale fino alle 21:42:11.674 UTC gli scostamenti dal mid iniziale vanno da −0,40 a +1,75 pip. Nessuno raggiunge la distanza di base, che il minimo per i costi può solo aumentare. La scadenza era alle 01:30 UTC del 14 maggio e il primo tick successivo alla lacuna arriva alle 08:13:05.595 UTC. Sui prezzi osservati l'esito ipotetico resta indeterminato. Nel dataset il candidato è già escluso all'emissione per l'orario di negoziazione non verificabile nella prima metà di maggio.

Il 4 giugno 2025 l'ultimo tick prima della lacuna è delle 21:15:19.719 UTC e il successivo è delle 21:42:25.633 UTC. Prima dell'interruzione era disponibile solo la chiusura M15 delle 21:15. Le due lacune insieme producono quindi zero previsioni ammesse prima dell'interruzione con orizzonte ancora aperto, zero primi tocchi da conservare e zero previsioni emesse da conteggiare come indeterminate.

#### Previsioni valutabili nei quattro trimestri

Abbiamo ricostruito gli istanti di emissione a 15 minuti, i requisiti di prezzo comuni alle due versioni dei modelli e gli esiti sui tick EUR/USD. Per la commissione di 5,20 € complessivi su un lotto Razor MT5 in EUR abbiamo riscontrato lo stesso importo anche nel prospetto di Pepperstone EU aggiornato il 5 settembre 2022. [Prospetto UE, tabella MT5 a pagina 7](https://files.pepperstone.com/legal/CYSEC/Costs_and_Charges_Information_Examples.pdf)

Per la validazione dei tre modelli usiamo un unico insieme di 18.844 segnali. Alle sedute prive di un avviso mensile applichiamo l’orario ordinario documentato di Pepperstone. Teniamo conto delle variazioni note all’emissione ed escludiamo le finestre già identificate come incerte o incompatibili. La sola assenza di una copia web per una data non basta a escludere la seduta. Applichiamo lo stesso criterio alle finestre storiche che determinano la soglia.

| Validazione per emissione UTC | Griglia ordinaria | Esclusi per calendario | Esclusi per trend H4 | Esclusi per prezzi M15 | Valutabili | Primo tocco superiore | Primo tocco inferiore | Scadenza senza tocchi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ago–ott 2024 | 5.148 | 0 | 338 | 0 | 4.810 | 1.259 | 1.302 | 2.249 |
| Nov 2024–gen 2025 | 5.138 | 172 | 330 | 0 | 4.636 | 1.292 | 1.363 | 1.981 |
| Feb–apr 2025 | 4.924 | 4 | 318 | 0 | 4.602 | 1.354 | 1.107 | 2.141 |
| Mag–lug 2025 | 5.138 | 0 | 338 | 4 | 4.796 | 1.110 | 1.134 | 2.552 |
| **Totale** | **20.348** | **176** | **1.324** | **4** | **18.844** | **5.015** | **4.906** | **8.923** |

Ogni esclusione conta una sola volta. Dei 1.324 istanti esclusi per il trend H4, 1.280 precedono la seconda chiusura H4 dopo un fine settimana. Gli altri 44 cadono alla ripresa dei tick dopo Natale e Capodanno, 22 ciascuno dalle 22:30 UTC del 25 dicembre 2024 e del 1° gennaio 2025 fino alle 03:45 UTC del giorno seguente. Anche in questi casi manca una coppia di chiusure osservabili distanti esattamente quattro ore. I quattro casi M15 cadono il 4 giugno 2025 UTC. Tutti i 18.844 segnali emissibili hanno un esito osservabile.

Per esempio, lunedì 5 agosto 2024 la prima chiusura H4 dopo il weekend è alle 00:00 UTC. Alle 03:45 è ancora l’unica chiusura H4 disponibile dopo la riapertura. Alle 04:00 la variazione diventa +20,10 pip. Il segnale delle 04:00 usa questa informazione e ha scadenza alle 08:00. La previsione conserva sempre quattro ore future.

Per le soglie richiediamo la scadenza strettamente anteriore al segnale e almeno il 90% di copertura. Il minimo di finestre previste nel denominatore per i segnali ammessi è rispettivamente 1.564, 1.390, 1.560 e 1.560 nei quattro trimestri. La copertura dei prezzi supera sempre il 99,7%. Gli esiti usano il primo tocco del mid fino alla scadenza inclusa.

Per i quattro indicatori di sessione abbiamo applicato i fusi IANA dei centri, i giorni lavorativi e le festività bancarie locali. I conteggi comprendono le sovrapposizioni. [Festività e chiusure bancarie del Nuovo Galles del Sud](https://legislation.nsw.gov.au/view/whole/pdf/inforce/2024-12-10/act-2010-115) · [Bank Holiday di agosto a Sydney](https://legislation.nsw.gov.au/view/whole/pdf/inforce/2024-04-26/act-2008-049) · [Banca del Giappone](https://www.boj.or.jp/en/about/outline/holi.htm) · [Calendario giapponese 2024](https://www.nao.ac.jp/news/topics/2023/20230201-rekiyoko.html) · [Calendario giapponese 2025](https://www.nao.ac.jp/mailnews/data/0249.html) · [Festività in Inghilterra](https://www.gov.uk/bank-holidays) · [Proclamazione britannica di maggio 2024](https://www.thegazette.co.uk/London/issue/64411) · [Federal Reserve di New York](https://www.newyorkfed.org/aboutthefed/holiday_schedule.html)

| Validazione | Sydney | Tokyo | Londra | New York | Trend giornaliero conservato dopo la pausa programmata | Trend conservato per lacuna |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ago–ott 2024 | 1.818 | 2.088 | 2.340 | 1.280 | 806 | 0 |
| Nov 2024–gen 2025 | 1.320 | 1.932 | 2.260 | 1.204 | 806 | 124 |
| Feb–apr 2025 | 1.478 | 1.932 | 2.196 | 1.236 | 806 | 0 |
| Mag–lug 2025 | 1.884 | 2.092 | 2.304 | 1.260 | 806 | 0 |

Copie Pepperstone consultate per verificare le eccezioni all’orario ordinario. L’istante di acquisizione attesta che il documento era disponibile entro quell’ora.

| Tabella | Prima e ultima data elencata sul server | Acquisizione UTC |
| --- | --- | --- |
| Luglio 2024 | 01–17/07 | [19/07/2024 19:17:47](https://web.archive.org/web/20240719191747/https://pepperstone.com/en-gb/ways-to-trade/trading-hours/) |
| Agosto | 01–26/08 | [10/08/2024 20:59:42](https://web.archive.org/web/20240810205942/https://pepperstone.com/th-th/ways-to-trade/trading-hours/) |
| Settembre | 02–24/09 | [07/09/2024 10:34:27](https://web.archive.org/web/20240907103427/https://pepperstone.com/th-th/ways-to-trade/trading-hours/) |
| Ottobre | 01–31/10 | [06/10/2024 07:53:48](https://web.archive.org/web/20241006075348/https://pepperstone.com/en-au/ways-to-trade/trading-hours/) |
| Novembre, prima tabella | 31/10–27/11 | [03/11/2024 06:24:53](https://web.archive.org/web/20241103062453/https://pepperstone.com/en-af/ways-to-trade/trading-hours/) |
| Novembre, aggiornamento | 27–29/11 | [26/11/2024 21:03:44](https://web.archive.org/web/20241126210344/https://pepperstone.com/en-au/ways-to-trade/trading-hours/) |
| Dicembre | 06–16/12 | [04/12/2024 18:03:12](https://web.archive.org/web/20241204180312/https://pepperstone.com/th-th/ways-to-trade/trading-hours/) |
| Gennaio 2025 | 01–31/01 | [16/01/2025 07:57:35](https://web.archive.org/web/20250116075735/https://pepperstone.com/en-ae/ways-to-trade/trading-hours/) |
| Febbraio | 17–28/02 | [06/02/2025 16:13:55](https://web.archive.org/web/20250206161355/https://pepperstone.com/en-gb/ways-to-trade/trading-hours/) |
| Marzo | 14–31/03 | [21/03/2025 07:05:33](https://web.archive.org/web/20250321070533/https://pepperstone.com/en/ways-to-trade/trading-hours/) |
| Aprile | 14–30/04 | [29/04/2025 01:48:54](https://web.archive.org/web/20250429014854/https://pepperstone.com/zh/ways-to-trade/trading-hours/) |
| Maggio | 01–30/05 | [14/05/2025 03:10:54](https://web.archive.org/web/20250514031054/https://pepperstone.com/en-gb/ways-to-trade/trading-hours/) |
| Giugno | 02–30/06 | [04/06/2025 06:38:08](https://web.archive.org/web/20250604063808/https://pepperstone.com/en-au/ways-to-trade/trading-hours/) |
| Luglio | 01–16/07 | [17/07/2025 17:18:58](https://web.archive.org/web/20250717171858/https://pepperstone.com/en-au/ways-to-trade/trading-hours/) |

#### Esempi disponibili per l’addestramento prima di ciascun trimestre

Il primo esempio ammesso è del 1° maggio 2023 alle 21:30 UTC, dopo i 28 giorni iniziali di storico. Per ogni trimestre ripartiamo da quell’esempio e includiamo ogni segnale il cui esito era già osservabile prima delle 00:00 UTC del primo giorno. L’istante che rende noto l’esito è il millisecondo del primo tocco oppure, per una finestra senza tocchi, la scadenza a quattro ore. Il conteggio usa l’orario ordinario con le eccezioni concordate, comprese le due esclusioni già registrate del 13 maggio 2024 alle 21:30 UTC e del 14 maggio 2024 alle 16:00 UTC.

| Inizio validazione alle 00:00 UTC | Esempi utilizzabili per addestrare | Primo tocco superiore | Primo tocco inferiore | Scadenza senza tocchi | Segnali precedenti ancora in attesa di esito al confine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1° agosto 2024 | 23.649 | 5.947 | 6.271 | 11.431 | 10 |
| 1° novembre 2024 | 28.459 | 7.206 | 7.573 | 13.680 | 10 |
| 1° febbraio 2025 | 33.105 | 8.498 | 8.936 | 15.671 | 0 |
| 1° maggio 2025 | 37.697 | 9.852 | 10.043 | 17.802 | 10 |

I totali sono cumulativi e comuni ai tre modelli. Gli esempi della validazione precedente possono entrare nell’addestramento successivo quando l’esito è noto. Per esempio, al 1° febbraio 2025 sono disponibili i 28.459 esempi già utilizzabili a novembre, i 10 che erano in attesa a quel confine e i 4.636 segnali valutabili del trimestre novembre–gennaio. Tutti e tre gli esiti sono presenti in ogni insieme di addestramento.

### Confini di valutazione

Per il test economico ammettiamo solo i segnali la cui scadenza a quattro ore cade entro l’ultimo tick EUR/USD dell’archivio, limite incluso. Applichiamo il criterio all’emissione, prima di osservare eventuali tocchi. Il 28 luglio 2026 l’ultimo candidato sulla griglia a 15 minuti è alle 16:45 UTC, con scadenza alle 20:45 UTC. Il segnale successivo, alle 17:00, scadrebbe alle 21:00 UTC, dopo l’ultimo tick. Per il candidato delle 16:45 valgono anche gli altri criteri di ammissione.

Per la valutazione di sviluppo ammettiamo solo previsioni con scadenza strettamente precedente alle 00:00 UTC del 1° agosto 2025. Per la classifica del test predittivo la scadenza deve precedere le 00:00 UTC del 1° febbraio 2026. In entrambi i casi decidiamo l’ammissione all’emissione del segnale. Un tocco anticipato non rende valutabile una previsione la cui scadenza cade al confine o nella fase successiva.

Usiamo i dati precedenti al test predittivo per addestrare e regolare i modelli. Formiamo la classifica usando soltanto esiti già osservabili prima delle 00:00 UTC del 1° febbraio 2026. A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia, con le feature e i parametri già selezionati, su tutti gli esempi utilizzabili con esito noto prima di quell’istante. Fissiamo le regole operative prima di aprire il test economico. Usiamo i tre modelli così ottenuti fino al 28 luglio 2026 incluso.

Alle 00:00 UTC del 1° febbraio 2026 avviamo il test economico indipendente con un nuovo conto simulato per ciascuno dei tre modelli. Ogni conto parte con un saldo di 1.000 € e nessuna posizione aperta. Per il drawdown del periodo il primo valore della curva è quindi 1.000 €.

Allo stesso istante avviamo la simulazione di riferimento a un lotto fisso di ciascun modello. Ciascuna parte senza posizioni aperte e con zero pip netti cumulati. Questo è il valore iniziale della sua curva per il calcolo del drawdown in pip.

Durante lo sviluppo usiamo una validazione walk-forward trimestrale con finestra di addestramento crescente. Prima di ogni trimestre riaddestriamo i tre modelli a partire dal primo esempio utilizzabile. Come criterio di accettazione, il codice verifica per ogni esempio incluso che l’istante UTC in cui l’esito è diventato osservabile sia strettamente precedente all’inizio del trimestre. Lo stesso controllo vale per gli esempi usati per stimare le frequenze del riferimento storico. I segnali di una validazione precedente possono così entrare nell’addestramento successivo quando il loro esito è noto. Applichiamo lo stesso vincolo temporale durante la selezione del modello e prima del test predittivo.

Ai tre confini interni della validazione, ciascuna previsione contribuisce una sola volta al Brier del trimestre in cui è stata emessa, anche se il suo esito diventa osservabile nel trimestre successivo. Per il riaddestramento al confine usiamo solo esiti osservabili prima di quell’istante. Alla fine del quarto trimestre si applica il limite di scadenza fissato per la fine dello sviluppo.

Se una simulazione ha una posizione aperta al passaggio tra due trimestri di validazione, la mantiene con le soglie e la scadenza fissate al segnale originario. Il modello riaddestrato emette le nuove previsioni e la simulazione può aprire un altro trade solo dopo la chiusura della posizione in corso.

Per ciascun modello il conto simulato parte da 1.000 € all’inizio della validazione e conserva il proprio saldo ai tre passaggi di trimestre. Il margine disponibile riflette i risultati maturati su quel conto. L’obiettivo di rischio per ogni nuovo ingresso resta 10 €, pari all’1% del capitale iniziale.

| Validazione | Primo giorno UTC | Ultimo giorno UTC incluso |
| --- | --- | --- |
| 1 | 1 agosto 2024 | 31 ottobre 2024 |
| 2 | 1 novembre 2024 | 31 gennaio 2025 |
| 3 | 1 febbraio 2025 | 30 aprile 2025 |
| 4 | 1 maggio 2025 | 31 luglio 2025 |

Dal primo tick EUR/USD del 3 aprile 2023 alle 21:00:31.896 UTC lasciamo trascorrere quattro settimane di calendario (28 giorni in UTC). Usiamo i tick di quel periodo per costruire lo storico delle soglie. Il primo segnale ammissibile è la prima chiusura di candela da 15 minuti, a partire dal compimento dei 28 giorni, per cui possiamo ricostruire feature e soglie e verificare l’apertura del mercato fino alla scadenza inclusa. Il primo addestramento parte dai segnali così ammessi. Per le scelte di sviluppo usiamo soltanto esiti osservabili prima delle 00:00 UTC del 1° agosto 2025, quando inizia il test predittivo.

Per ciascuna delle tre famiglie scegliamo i parametri di addestramento separatamente per la versione base e per quella con il trend. Per ogni configurazione calcoliamo un unico Brier medio su tutti i segnali valutabili dei quattro trimestri di validazione, dando lo stesso peso a ogni previsione. Scegliamo la configurazione con il Brier medio più basso per ciascuna versione, poi applichiamo il criterio già fissato per decidere se includere il trend.

Per ciascun trimestre di validazione riportiamo una sola volta il totale dei segnali valutabili e i tre conteggi osservati su quegli stessi segnali: primo tocco della soglia superiore, primo tocco della soglia inferiore e scadenza senza tocchi. I tre conteggi sommano al totale e sono comuni a tutti i modelli e ai riferimenti. Su quegli stessi segnali riportiamo il Brier medio di ciascun modello accanto al Brier medio del riferimento storico principale. Il confronto trimestrale mostra in quali periodi si osserva un vantaggio. Per la selezione usiamo il Brier medio sui 18.844 segnali dei quattro trimestri, con uguale peso per ogni previsione.

In addestramento ogni segnale ha lo stesso peso. Conserviamo le frequenze osservate dei tre esiti. In validazione confrontiamo i Brier prima dell’arrotondamento. A parità esatta tra configurazioni della stessa versione preferiamo il C minore per la regressione logistica, la profondità minore e poi meno iterazioni per il gradient boosting, meno neuroni e poi meno epoche per la MLP.

Prima di ogni addestramento contiamo, tra i segnali ammessi con esito già osservabile, i primi tocchi della soglia superiore, i primi tocchi della soglia inferiore e le scadenze senza tocchi. Se anche uno solo dei tre conteggi è zero, verifichiamo la copertura dei tick, il calcolo delle barriere, la ricostruzione degli esiti e i filtri di ammissione prima di addestrare i modelli su quel periodo.

Se la verifica conferma che un esito manca davvero nello storico di addestramento disponibile prima di un trimestre di validazione, registriamo il confronto a tre esiti come incompleto per quel trimestre. Riesaminiamo il protocollo prima di selezionare i modelli, senza scartare automaticamente il trimestre dal confronto previsto sui quattro periodi.

Per la regressione logistica multinomiale confrontiamo tre valori di C con regolarizzazione L2 in entrambe le versioni. In ciascun addestramento stimiamo le intercette dei tre esiti e applichiamo la penalità L2 soltanto ai pesi delle feature. Proviamo 0,1 (vincolo più forte), 1 (intermedio) e 10 (più debole). La versione base e quella con il trend possono quindi selezionare valori di C diversi.

Per la regressione logistica multinomiale con regolarizzazione L2 usiamo L-BFGS in entrambe le versioni e per tutti i valori di C. La tolleranza sul gradiente è 0,0001 in tutte le configurazioni. Fissiamo un massimo di 200 iterazioni al primo tentativo. Se raggiungiamo quel limite prima della convergenza, ripetiamo l’addestramento con un massimo di 1.000 iterazioni, mantenendo gli stessi dati, lo stesso valore di C e la stessa tolleranza. Se anche il secondo tentativo termina senza convergenza, verifichiamo la causa prima di valutare la configurazione. Per il confronto usiamo il Brier della configurazione dopo la convergenza.

Per la regressione logistica e la rete neurale multistrato (MLP), sia nella versione base sia in quella con il trend, standardizziamo ciascuna feature in pip. A ogni riaddestramento calcoliamo la media e la deviazione standard di ciascuna feature sui soli esempi di addestramento. Sottraiamo la media e dividiamo per la deviazione standard, usando gli stessi valori anche per le previsioni del periodo successivo. I quattro indicatori di sessione entrano nel modello come valori 0 o 1.

Se una feature in pip ha lo stesso valore in tutti gli esempi di addestramento, la sua deviazione standard è zero. Per quella feature forniamo zero alla regressione logistica e alla MLP sia in addestramento sia nelle previsioni, anche se il valore osservato in seguito cambia. Per le regole operative usiamo sempre il valore effettivo in pip. Al riaddestramento successivo ricalcoliamo la deviazione standard e, se è positiva, riprendiamo a standardizzare la feature.

La MLP ha un solo strato nascosto con funzione di attivazione ReLU in tutte le configurazioni. Sia per la versione base sia per quella con il trend proviamo 8 e 16 neuroni. Per ciascuna versione scegliamo la dimensione in base al Brier medio calcolato su tutti i segnali valutabili dei quattro trimestri di validazione.

Per il primo esperimento fissiamo il dropout dello strato nascosto a zero in entrambe le versioni, sia con 8 sia con 16 neuroni. Tutti i neuroni sono disponibili a ogni passo di addestramento.

In tutte le configurazioni della MLP fissiamo a zero sia la penalità L2 sui pesi sia il weight decay di Adam.

A ogni nuovo addestramento inizializziamo i pesi in ingresso allo strato nascosto con l’inizializzazione normale di He e il seme 42. Per entrambe le dimensioni dello strato nascosto estraiamo i pesi da una normale con media zero e varianza pari a 2 diviso il numero di indicatori in ingresso (7 nella versione base, 9 con il trend).

In tutte le configurazioni della MLP, lo strato di uscita usa softmax per trasformare tre punteggi in probabilità che sommano a 1. Le tre probabilità corrispondono al primo tocco della soglia superiore, al primo tocco della soglia inferiore e alla scadenza senza tocchi.

A ogni nuovo addestramento inizializziamo i pesi tra lo strato nascosto e i tre punteggi di uscita con l’inizializzazione uniforme di Glorot. Se lo strato nascosto ha H neuroni (8 o 16), estraiamo ciascun peso dall’intervallo simmetrico da −√(6/(H + 3)) a +√(6/(H + 3)). Usiamo la stessa regola per la versione base e per quella con il trend.

In tutte le configurazioni della MLP inizializziamo a zero i bias dello strato nascosto e dello strato di uscita all’inizio di ogni nuovo addestramento. Usiamo l’entropia incrociata multiclasse come funzione di perdita. Adam aggiorna sia i pesi sia i bias, con un tasso di apprendimento di base pari a 0,001 per tutta la durata dell’addestramento. Per il primo esperimento teniamo fissi β₁ = 0,9, β₂ = 0,999 ed ε = 10⁻⁸ in tutte le configurazioni. La selezione in validazione e la classifica predittiva usano il Brier medio.

Per il primo esperimento, in tutte le configurazioni della MLP mescoliamo a ogni epoca i soli esempi del periodo di addestramento e poi formiamo i gruppi da 64. Adam aggiorna i pesi dopo ogni gruppo, compreso l’eventuale ultimo gruppo più piccolo.

Prima di addestrare i modelli, per ogni periodo riportiamo una volta il totale dei segnali ammessi e quanti di essi hanno attiva ciascuna sessione (Sydney, Tokyo, Londra e New York). Un segnale conta una volta nel totale e una volta per ciascuna sessione attiva, anche durante le sovrapposizioni. Se su un insieme di segnali non vuoto una sessione risulta attiva zero volte oppure su tutti i segnali, trattiamo l’indicatore costante come un’anomalia. Prima dell’addestramento verifichiamo gli istanti UTC, la conversione all’ora locale del centro, il calendario e i filtri di ammissione.

Per il primo esperimento usiamo il seme casuale 42 all’inizio di ogni nuovo addestramento della MLP. Quando prolunghiamo lo stesso addestramento, proseguiamo dai pesi e dallo stato di Adam raggiunti all’epoca precedente.

Per ciascuna combinazione di feature e numero di neuroni valutiamo 10, 25 e 50 epoche. In ciascun trimestre osserviamo la stessa rete in più momenti dello stesso addestramento. A 50, 100 e 200 epoche raddoppiamo la durata solo se il Brier medio sui segnali valutabili dei quattro trimestri è sceso di almeno 0,001 in valore assoluto rispetto al miglior Brier delle durate precedenti per quella combinazione. A 400 epoche ci fermiamo comunque. Tutte le durate valutate restano selezionabili, anche l’ultima se il miglioramento è inferiore alla soglia di raddoppio.

Durante lo sviluppo ripetiamo il calcolo di alcuni segnali di validazione usando solo lo storico disponibile fino all’istante di emissione di ciascuno. Ripartiamo dagli stessi modelli già addestrati e ricalcoliamo gli indicatori a partire da quello storico. Confrontiamo le soglie, le probabilità dei tre esiti e la decisione operativa con quelle registrate nella simulazione completa. Se troviamo una differenza, ne verifichiamo la causa prima del test finale.

Calcoliamo il Brier sui medesimi segnali ammessi con esito osservabile. Un solo rialzo può determinare l’esito di più segnali a 15 minuti. Per stimare l’incertezza del vantaggio sulla regola di riferimento, manteniamo insieme sequenze di previsioni consecutive in blocchi temporali che tengano conto della sovrapposizione e della dipendenza osservata.

Per gli intervalli delle differenze di Brier usiamo la durata fissata in validazione con la procedura dei nove confronti. A ogni estrazione con ripetizione manteniamo insieme tutte le differenze appaiate dei segnali del blocco e ricalcoliamo la media dando lo stesso peso a ogni segnale estratto.

Sul test predittivo calcoliamo per ogni candidato anche il vantaggio rispetto al riferimento principale. Il vantaggio è il Brier medio del riferimento principale (frequenze storiche complessive) meno il Brier medio del modello. Stimiamo un intervallo di confidenza al 95% ricampionando a blocchi le differenze di punteggio osservate sugli stessi istanti. Per il singolo confronto, un intervallo interamente sopra zero supporta un vantaggio del modello. Se comprende zero, il confronto è inconcludente. Un intervallo interamente sotto zero favorisce il riferimento.

## Priorità dopo il primo esperimento

Rimandiamo la raccolta dei tick dal 29 luglio 2026 in poi a una verifica successiva della strategia.

La prima ricerca successiva su EUR/USD verificherà se l’ordine dei movimenti nelle ultime candele da 15 minuti aggiunge capacità predittiva. Due sequenze possono contenere gli stessi movimenti e avere lo stesso saldo in pip, con il rialzo più forte all’inizio della prima sequenza e alla fine della seconda. Vogliamo capire se questa differenza aiuta a stimare le probabilità dei tre esiti della tripla barriera.

Dopo lo studio sull’ordine delle candele, la priorità sarà replicare il primo esperimento separatamente su AUD/USD, GBP/USD e USD/JPY. Per ogni coppia addestreremo i tre modelli sui dati della coppia stessa, con le stesse definizioni delle feature e lo stesso criterio di valutazione. Confronteremo i risultati di ciascuna replica con i riferimenti calcolati sullo storico della rispettiva coppia.

## Proposte aperte e dettagli da definire

- **Variante della strategia: inversione su segnale opposto.** Nel primo esperimento la posizione segue le soglie e la scadenza originarie. Nella variante, una nuova previsione in direzione opposta potrebbe far chiudere la posizione e aprire quella inversa. Il criterio di inversione resta da definire. Un eventuale confronto userebbe le stesse previsioni e misurerebbe i pip netti di spread e commissioni.
- **Idea per la MLP.** A parità di dati e configurazione, si potrebbe osservare quanto varia il Brier partendo da pesi iniziali diversi, ottenuti con più semi casuali fissati in anticipo.
- **Random forest — proposta aperta per una ricerca successiva.** Userebbe gli stessi indicatori del gradient boosting per verificare se aggregare alberi addestrati su campioni e variabili diversi migliora il Brier.
- **Modelli per lo studio dell’ordine delle candele.** Resta da decidere come condurre il confronto. Una proposta è fornire gli stessi movimenti passati, uno per intervallo, a un modello semplice e a una rete per sequenze, per esempio una TCN o una LSTM. Il confronto misurerebbe quanto cambia il Brier al cambiare del modello, a parità di informazioni.
- **Possibili ricerche successive.** Usare altre coppie come informazioni per EUR/USD o imporre un filtro operativo basato sul trend sono estensioni possibili. Per il primo esperimento le informazioni provengono da EUR/USD e il trend è un input della seconda versione del modello.

## Domanda da cui ripartire

Prepariamo il PRD del primo esperimento con i criteri di accettazione walk-forward e il calcolo del Brier del riferimento storico come primo risultato dell’implementazione?
