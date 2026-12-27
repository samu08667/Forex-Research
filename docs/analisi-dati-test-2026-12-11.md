# Analisi dei dati dell'esperimento EUR/USD: cosa può sfuggire a chi legge il resoconto

Data: 2026-12-11. Repository su `main` (`02627a4`), lavoro in sola lettura.

## Fonti e metodo

- Rapporto di riconciliazione `artifacts/issue2_report.md` (citato come «report, riga N»).
- Specifica `docs/primo-esperimento.md` («spec, riga N»), ADR 0007, 0015, 0016 e 0019, `docs/GLOSSARY.md`.
- Analisi mie, con script in `%TEMP%\fx\` (mai nel repository), eseguiti con `uv run python`:
  - `econ.py` ed `econ2.py`: ricostruiscono le sei simulazioni del test economico con `Pipeline(DATASET_DIR, cache_root=CACHE_DIR).economic_simulations`. Gli aggregati coincidono con il report: 6, 271 e 212 trade; medie −7,3694, 1,0549 e 0,0420; totale residuo della MLP −265,4051; saldi 985,80, 1.113,39 e 1.021,11 €. Gli script scompongono poi i trade per mese, settimana, ora, direzione ed esito, calcolano i criteri anche per chi non è primo classificato e i Brier sul periodo economico. Uscite in `%TEMP%\fx\econ.txt`.
  - `pred.py`: rifà `p.predictive_test` e calcola gli intervalli a blocchi di una settimana (stessa `block_interval`, seme 42, 10.000 estrazioni, 27 blocchi) per tutte le coppie di modelli e di riferimenti. Riproduce i Brier del report (0,58344, 0,58292, 0,58059, 0,63017, 0,57609) e gli intervalli del vantaggio (per la MLP 0,03748–0,06180). Uscita in `%TEMP%\fx\pred.txt`.
  - `val.py`: scompone per ora e per direzione i trade delle sei simulazioni di validazione (`p.validation_simulations`). Le medie riproducono il report: −1,0063, −0,2387, −1,4661. Uscita nel file di output del task; i numeri usati sono citati nei rilievi.
  - `gf.py`: controlla nei tick il Venerdì santo 2026 e le lacune del periodo economico.
- Gli script di analisi stavano in una cartella temporanea e non sono nel repository: i numeri «ricalcolati» si rifanno con la `Pipeline` di `main` (`02627a4`), ma non con un comando committato.
- «Verificato» vuol dire che l'ho controllato sui numeri del report o ricalcolato dai dati. «Sospetto» vuol dire che è plausibile ma richiede altre misure.

Effetto collaterale da segnalare: con la cache accesa, `pred.py` e `val.py` hanno trovato invalide le voci di `boosting` e `mlp` in `data/cache/` (impronta diversa dal codice attuale, probabilmente per le modifiche del #46). Le ha riaddestrate e riscritte: ora ci sono `boosting-8b0ed18d….pkl` e `mlp-6263afec….pkl` al posto di `boosting-e8da0694….pkl` e `mlp-8d139a92….pkl`. `data/` è ignorata da git (`.gitignore:2`), quindi il working tree resta pulito, e per l'ADR 0014 la cache è solo un'ottimizzazione. Nessun file tracciato è cambiato.

---

## Rilievi in ordine di gravità

### 1. Il gradient boosting, l'unico con media positiva, non soddisferebbe nessuno dei due criteri economici — ALTA

**Cosa si vede.** Il report applica i criteri solo alla MLP, l'unico primo classificato (report, righe 535–539). Chi legge «boosting +1,05 pip» (riga 466) può pensare che il boosting li avrebbe superati. Non è così:
- Criterio 1: limite inferiore −1,4238 pip (report, riga 524), quindi non soddisfatto.
- Criterio 2, ricalcolato con `trimmed_total` (`econ.txt`): 271 conosciuti, 14 esclusi, totale residuo **−73,21 pip**, quindi non soddisfatto. Nel conto: 266 conosciuti, 14 esclusi, residuo −107,86 pip.
- I 14 trade migliori sommano 285,88 + 73,21 = 359,09 pip, cioè il 126% del totale. Togliendo i 10 migliori restano 25,58 pip; togliendo i 15 migliori, −97,60.

**Perché conta.** Nessuna delle tre famiglie mostra un vantaggio economico secondo i criteri della specifica, non solo il primo classificato. In più, la spec alla riga 224 vieta di promuovere il boosting a posteriori: «Se scegliamo un altro modello in base al rendimento … la verifica indipendente … richiede dati successivi al 28 luglio 2026».

**Stato.** Verificato con `trimmed_total` del codice di progetto sui trade ricostruiti, i cui aggregati coincidono con il report.

**Per chiuderlo.** Riportare nel resoconto, solo a titolo di confronto, la lettura dei due criteri per tutte e sei le serie.

### 2. Il primo posto della MLP non è distinguibile dagli altri due candidati — ALTA

**Cosa si vede.** La classifica (report, righe 367–371) mette la MLP prima con 0,58059, contro 0,58292 del boosting e 0,58344 della logistica. Il report dà gli intervalli solo contro il riferimento storico principale (righe 394–398). Con la stessa procedura (1 settimana, 27 blocchi, seme 42; `pred.txt`):
- boosting − MLP: media 0,00233, intervallo [−0,00291; +0,00846];
- logistica − MLP: media 0,00285, intervallo [−0,00116; +0,00698].

Entrambi gli intervalli comprendono lo zero.

**Perché conta.** La regola della spec (riga 11) è un ordine puro per Brier, senza soglia di significatività. È legittima perché fissata prima, ma la scelta del modello che decide il test economico (la MLP e non il boosting) poggia su una differenza dentro il rumore. Qualunque conclusione del tipo «il modello migliore non è redditizio» va letta come «il modello scelto da una classifica che non separa i candidati».

**Stato.** Verificato (ricalcolo con il codice di progetto).

**Per chiuderlo.** Riportare gli intervalli appaiati fra i candidati nel resoconto.

### 3. Nessun modello batte in modo dimostrabile il riferimento per fascia oraria; il «vantaggio supportato» è solo contro il riferimento storico principale — ALTA

**Cosa si vede.**
- Test predittivo: il riferimento per fascia oraria ha Brier 0,57609, più basso di tutti e sei i modelli (report, riga 384; ADR 0016, Risultati). Intervalli riferimento per fascia − modello (`pred.txt`): logistica [−0,0193; +0,0075], boosting [−0,0171; +0,0050], MLP [−0,0169; +0,0117]. Tutti comprendono lo zero.
- Validazione: il riferimento per fascia valeva 0,58713 contro 0,57974 della MLP (report, righe 79 e 155), quindi lì erano i modelli a fare meglio.
- Periodo economico, Brier non riportato dal report e calcolato da me (`econ.txt`): MLP 0,57962, logistica 0,58078, boosting 0,58322, riferimento per fascia 0,58374, riferimento principale 0,62037. Intervalli riferimento per fascia − modello: MLP [−0,0065; +0,0148], logistica [−0,0067; +0,0129], boosting [−0,0082; +0,0091].
- Nella fascia 16–20 UTC del test predittivo la MLP ha 0,5813 contro 0,5580 del riferimento per fascia (`pred.txt`). È la fascia in cui la MLP apre il 49% dei suoi trade economici (rilievo 4).

**Perché conta.** La lettura «vantaggio supportato» (report, righe 396–398) misura il vantaggio contro le frequenze complessive, che ignorano l'ora. Quasi tutto quel vantaggio si ottiene già sapendo l'ora del segnale: il vantaggio del riferimento per fascia sul riferimento principale è 0,0541 [0,0369; 0,0695], contro 0,0496 della MLP. Sui tre periodi l'ordine fra modelli e riferimento per fascia si inverte, senza che un intervallo escluda lo zero. La spec lo prevede (riga 35: «Un candidato può arrivare primo tra i tre anche quando le semplici frequenze storiche ottengono un Brier migliore») e l'ADR 0016 lo annota, ma nel report non c'è nessuna riga che lo dica accanto al «vantaggio supportato».

**Stato.** Verificato.

**Per chiuderlo.** Nel resoconto, aggiungere accanto al vantaggio sul riferimento principale l'intervallo contro il riferimento per fascia oraria.

### 4. Il risultato della MLP nel test economico è la somma di due blocchi opposti: short alle 16 UTC contro tutto il resto — ALTA

**Cosa si vede** (`econ.txt`, `econ2.txt`):
- Lotto fisso MLP: 212 trade, totale +8,90 pip, risultante da short +272,50 pip (107 trade) e long −263,60 pip (105 trade).
- Gli ingressi fra le 16:00 e le 16:59 UTC sono **83 su 212 (39%)**: 79 short e 4 long, con totale **+254,46 pip**. Gli altri 129 trade sommano −245,56 pip.
- Nel periodo economico gli esiti dei segnali sono 22,95% superiore e 25,91% inferiore. Nell'addestramento al confine sono 25,7% e 26,2% (report, righe 442–447). Il periodo è cioè sbilanciato verso il basso, e questo favorisce gli short indipendentemente dal modello.
- In validazione la MLP ha la media peggiore delle tre famiglie, −1,4661 pip, e il suo intervallo sta tutto sotto zero: [−2,3481; −0,5705] (report, riga 332).

- Lo stesso schema in validazione (`val.py`) perdeva: la MLP aveva 82 short fra le 16:00 e le 16:59 UTC, con **−155,4 pip** (media −1,895). Lì era sbilanciata verso gli short in generale, 1.021 short su 1.404 trade, ed entrambe le direzioni perdevano (short −1.256,0, long −802,4).

**Perché conta.** Il «quasi pareggio» della MLP non è una strategia neutra con poco vantaggio. È una regola quasi deterministica, «short a fine sessione europea», che ha pagato in un semestre ribassista dopo aver perso in validazione, sommata a trade long che hanno perso. Il risultato dipende dalla direzione del mercato nel periodo più che dalla capacità predittiva.

**Stato.** Verificato per la composizione e per il segno opposto in validazione. Il legame con il trend ribassista del periodo è un sospetto: la frequenza degli esiti lo suggerisce, ma non l'ho misurato.

**Per chiuderlo.** Confrontare con una strategia ingenua «short alle 16 UTC», con costi identici, sullo stesso periodo.

### 5. I risultati del test economico dipendono da poche settimane di marzo e aprile 2026 — ALTA

**Cosa si vede** (`econ.txt`, `econ2.txt`):
- Boosting, lotto fisso, per mese: feb −18,79, mar +128,23, apr +179,10, mag −4,78, giu +25,74, lug −23,63. Senza marzo e aprile: 100 trade, −21,45 pip (media −0,214). Quattro settimane (+136,7, +137,0, +169,0, +124,1) sommano 566,8 pip, il doppio del totale. Le settimane positive sono 12, quelle negative 13.
- MLP: marzo da solo vale −305,61 pip (69 trade); senza marzo +314,5 pip (media 2,20). Le due settimane peggiori, −188,3 e −122,4, cadono in marzo. Il drawdown di 376,9 pip va dal 2 al 30 marzo (report, riga 497).
- Il ritmo dei trade del boosting crolla: 223 trade fra febbraio e aprile (media 1,294), 48 fra maggio e luglio (media −0,055); dalla settimana 14 in poi le settimane hanno da 0 a 6 trade.
- Il motivo è la distanza media delle soglie dei segnali ammessi, che cala: 19,8 / 22,3 / 21,6 pip in feb/mar/apr, 15,9 / 15,2 / 15,8 in mag/giu/lug, mentre il costo stimato resta circa 0,76 pip. Con soglie più strette il valore atteso supera raramente il costo.

**Perché conta.** Il test economico è di fatto un esperimento su un regime di alta volatilità, marzo–aprile, più un periodo calmo in cui i modelli quasi non operano. Un lettore che vede «271 trade, +285,9 pip» non vede che in metà del periodo il boosting è piatto o negativo.

**Stato.** Verificato.

**Per chiuderlo.** Riportare nel resoconto la distribuzione mensile o settimanale dei pip, come chiede già la spec per ingressi e conosciuti per periodo (riga 187).

### 6. Il test economico non ha la potenza per vedere un vantaggio dell'ordine osservato — ALTA

**Cosa si vede.** Deviazione standard per trade (`econ.txt`): boosting 17,11 pip, MLP 16,51 pip. Con 271 trade l'errore standard della media del boosting è circa 1,04 pip, quindi la media di 1,05 sta a circa 1 errore standard dallo zero. L'intervallo a blocchi [−1,42; 3,29] (report, riga 524) è coerente. Per avere un limite inferiore > 0 con una media di 1,05 e questa dispersione servirebbero circa (1,96 × 17,1 / 1,05)² ≈ 1.000 trade, circa 4 volte quelli disponibili e cioè circa 2 anni a questo ritmo. In maggio–luglio il ritmo è di circa 16 trade al mese.

Il criterio 2 aggiunge una soglia strutturale. I pip netti sono di fatto limitati dalle soglie: per il boosting il massimo è 27,4 e il minimo −29,8. Togliere il 5% migliore costa circa 0,05 × 25,6 ≈ 1,3 pip per trade. Il boosting toglie 359,09 pip su 271 trade (1,325 per trade), la MLP 274,30 su 212 (1,294). Il criterio 2 chiede quindi in pratica una media superiore a circa 1,3 pip netti per trade.

**Perché conta.** Il «non soddisfatto» della MLP non dimostra che la strategia sia inutile, e un eventuale «soddisfatto» del boosting sarebbe stato improbabile anche con un vantaggio reale di 1 pip. Il resoconto dovrebbe dirlo, per non far passare l'assenza di prova come prova di assenza.

**Stato.** Verificato (calcolo approssimato sulla deviazione standard dei trade; l'intervallo a blocchi del report lo conferma).

**Per chiuderlo.** Una nota di potenza nel resoconto, oppure la media minima rilevabile.

### 7. La logistica non è valutabile nel test economico: il suo valore atteso non supera quasi mai i costi — MEDIA

**Cosa si vede** (`econ.txt`):
- A posizione libera ci sono 9.212 segnali su 9.250. Solo 6 hanno valore atteso > 0, con massimo **0,114 pip** e 99° percentile −0,133 pip.
- |p_superiore − p_inferiore| ha media 0,0089 e massimo 0,0406. Con soglie di circa 18,7 pip il vantaggio direzionale lordo medio è circa 0,17 pip, contro un costo stimato medio di circa 0,6–0,77 pip.
- I 6 trade danno 1 positivo grande (+25,5) e 5 negativi. Quattro su sei cadono fra il 23 marzo e il 2 aprile. L'intervallo [−18,51; 7,70] ha 145 estrazioni indefinite (report, riga 522) e la colonna «Note» è vuota.
- Nel conto, il trade del 3 marzo è saltato per rischio (report, riga 483).
- In validazione la stessa famiglia faceva 854 trade (report, riga 269), con modelli addestrati su meno dati.

**Perché conta.** Con C = 0,1, cioè la regolarizzazione più forte della griglia (rilievo 9), la logistica produce probabilità quasi simmetriche e la regola di ingresso la tiene fuori. I suoi numeri economici (−7,37 pip di media, drawdown di 74,7 pip) descrivono 6 eventi, non una strategia. Il confronto «fianco a fianco» (righe 509–516) li mette sullo stesso piano degli altri senza avvertenze.

**Stato.** Verificato per il test economico. Il perché del crollo da 854 a 6 trade è un sospetto (probabilità più concentrate con più dati, media a scadenza passata da +0,04/+0,07 a −0,0012 pip, soglie più strette): non l'ho misurato in validazione.

**Per chiuderlo.** Riportare la distribuzione del valore atteso per famiglia e periodo. Mettere una nota sulla riga della logistica, «6 trade in 4 settimane, 145 estrazioni indefinite».

### 8. Lotto fisso e conto possono dare segni opposti: la MLP guadagna in euro e perde in pip — MEDIA

**Cosa si vede.**
- MLP conto: media −0,1770 pip, totale −36,46 pip (report, riga 469), ma saldo finale 1.021,11 €, cioè +21,11 € (riga 477).
- Il volume è inversamente proporzionale alla distanza della soglia avversa (spec, riga 112). Il risultato in euro equivale quindi a pip divisi per la distanza, cioè a un risultato in unità di rischio. Nei trade della MLP il volume medio dei vincenti è 6,21 centesimi di lotto contro 5,82 dei perdenti (correlazione volume–pip +0,12; `econ.txt`).
- Lo stesso vale in senso opposto per la logistica: 5 trade, −18,26 pip, −14,20 €.
- Validazione, MLP: il conto concatenato scende a **125,48 €** (report, riga 302). Nel quarto trimestre entra in 43 trade su 284 del lotto fisso, con 203 salti per margine insufficiente (righe 293 e 321). La media in pip del conto in T4 (−2,6793 su 43 trade) misura un sottoinsieme dettato dal saldo, non la strategia.

**Perché conta.** Chi guarda solo il saldo del conto vede tre conti su tre sopra o vicino a 1.000 € e una MLP «in utile». Il criterio usa i pip del lotto fisso (spec, riga 224), e le due misure non sono intercambiabili.

**Stato.** Verificato.

**Per chiuderlo.** Una nota nel resoconto sul diverso peso dei trade nelle due simulazioni.

### 9. Le configurazioni scelte stanno tutte al bordo della griglia, dal lato più semplice — MEDIA

**Cosa si vede.**
- Logistica: C = 0,1, il valore più piccolo della griglia, con Brier quasi identici fra 0,1, 1 e 10 (0,58262 / 0,58270 / 0,58271; report, righe 85–90).
- Boosting: 50 iterazioni, il minimo, in entrambe le versioni. Per ogni profondità il Brier peggiora con le iterazioni, fino a 0,617 a profondità 4 con 200 iterazioni (righe 111–128).
- MLP base: 8 neuroni, il minimo. MLP trend: 10 epoche, il minimo. I prolungamenti a 50 epoche peggiorano sempre (righe 170–173).
- La previsione iniziale del boosting coincide con le frequenze (scarto 5,55e-17, righe 144–145): con un tasso di 0,05 e 50 iterazioni il boosting resta vicino al riferimento.

**Perché conta.** Il segnale negli indicatori è debole: ogni capacità in più va in sovradattamento. Probabilmente l'ottimo sta oltre il bordo, con meno iterazioni o più regolarizzazione. La griglia è fissata dalla spec (righe 15 e 23), quindi non è un errore, ma è un'informazione che il resoconto dovrebbe dare: le differenze fra famiglie misurano soprattutto quanto ciascuna resta vicina alle frequenze per ora e sessione.

**Stato.** Verificato sui numeri. L'interpretazione è un sospetto.

**Per chiuderlo.** Negli esperimenti successivi, estendere la griglia oltre il bordo.

### 10. Il trend sarebbe stato meglio sul test per due famiglie, ma la regola di scelta ha tenuto la base — MEDIA

**Cosa si vede.**
- In validazione la MLP con trend era migliore della base: 0,57537 contro 0,57974; base − trend 0,00437, con intervallo [−0,00037; 0,00988] (report, riga 235). La regola chiede un limite inferiore > 0, quindi la scelta è caduta sulla base.
- Sul test predittivo il boosting con trend è «trend supportato», 0,00298 [0,00056; 0,00535] (riga 412). La MLP con trend ha 0,57913, il Brier più basso fra tutti i modelli (riga 382).

**Perché conta.** La scelta conservativa «base salvo prova contraria» è fissata prima e non è un difetto. Il lettore deve però sapere che i modelli del test economico non sono i migliori del test predittivo. Promuovere il trend adesso richiede dati dopo il 28 luglio 2026 (ADR 0016, Risultati).

**Stato.** Verificato.

**Per chiuderlo.** Niente da correggere nel metodo; serve solo una frase nel resoconto.

### 11. In validazione il ranking per Brier e quello economico sono opposti — MEDIA

**Cosa si vede.** Media dei pip netti a lotto fisso in validazione: boosting −0,2387, logistica −1,0063, MLP −1,4661 (report, righe 269–289). Brier di validazione: MLP 0,57974, logistica 0,58262, boosting 0,58594. Il miglior Brier corrisponde al peggior risultato economico, l'unico con intervallo tutto sotto zero (riga 332). Nel test economico l'ordine economico è boosting, MLP, logistica.

Un costo di riferimento: i long e short forzati su tutti i segnali di validazione danno −0,5151 e −0,8650 pip (riga 217–218), cioè circa −0,69 pip di costi in media. La MLP, con −1,47, fa peggio di un ingresso forzato su tutti i segnali. Lo confermano i pip lordi medi per trade in validazione (`val.py`), cioè prima delle commissioni (circa 0,57 pip per trade): MLP **−0,898**, logistica −0,441, boosting +0,331. Le direzioni scelte dalla MLP e dalla logistica erano in media sbagliate, ancora prima dei costi. Entrambe erano sbilanciate verso gli short: 1.021 su 1.404 la MLP, 698 su 854 la logistica.

**Perché conta.** Usare il primo per Brier come riferimento della verifica economica (spec, riga 11) presuppone che un Brier migliore porti a scelte di direzione migliori. I dati di validazione non lo sostengono, e il valore atteso usa solo p_superiore − p_inferiore, a cui il Brier è poco sensibile.

**Stato.** Verificato sui numeri del report e sui trade ricostruiti, i cui aggregati coincidono con le righe 269–289. Il confronto con i forzati è indicativo: i segnali scelti hanno distanze diverse dalla media (sospetto da normalizzare).

**Per chiuderlo.** Riportare la media per trade in unità di distanza, cioè pip / distanza della soglia, per confrontare a parità di volatilità.

### 12. Costi: le commissioni pesano più della metà del lordo della MLP, lo spread del feed demo è molto stretto e l'ingresso non ha latenza — MEDIA

**Cosa si vede** (`econ.txt`; report, righe 464–469):
- Boosting: lordo 449,90 pip, commissioni 164,02 (36% del lordo), netto 285,88.
- MLP: lordo 136,90, commissioni 128,00 (**93%** del lordo), netto 8,90.
- Commissione per trade circa 0,60 pip. Il costo stimato al segnale sui trade eseguiti vale in media 0,655 pip per il boosting e 0,640 per la MLP: lo spread implicito è dell'ordine di 0,04–0,05 pip.
- La spec fissa ritardo zero all'ingresso (riga 126) e usa lo spread della demo UK, rimandando il confronto con le quotazioni UE (riga 7).

**Perché conta.** Il boosting regge un costo aggiuntivo per trade fino a circa 1,05 pip prima di andare a zero. Mezzo pip di slittamento medio all'ingresso, o uno spread reale più largo, ne dimezzerebbe la media. Una piccola differenza di costo basta ad azzerare la MLP.

**Stato.** Verificato per i costi simulati. Che i costi reali siano più alti è un sospetto: dipende dal confronto UK/UE e dallo slittamento, non misurati.

**Per chiuderlo.** Una sensibilità a +0,2, +0,5 e +1 pip per trade, riportata accanto alle medie.

### 13. «OK» nella riconciliazione delle fasi S22–S26 vuol dire «uguale a quanto registrato alla prima esecuzione», non «giusto» — MEDIA

**Cosa si vede.** Le fasi S22–S26 riportano «69 valori uguali agli attesi su 69» e simili (report, righe 27–31). L'ADR 0019 (Contesto e Risultati) dice: «La specifica non dà conteggi del test economico … I valori di S23–S26 sono prodotti dal codice e registrati alla prima esecuzione sul commit `9c8d538`». Lo stesso vale per il test predittivo (ADR 0016, Risultati).

**Perché conta.** Per le fasi S0–S11 gli attesi vengono dalla specifica e un OK è una verifica indipendente. Per S19–S26 un OK prova la riproducibilità e la coerenza interna, non l'assenza di errori di logica. La correttezza poggia sui test sintetici e sulla riproduzione al segnale. Sui periodi di test la riproduzione non manca più: le fasi S27 e S28 (issue #44, ADR 0021) danno 0 discrepanze e 0 esclusioni per lacuna ammesse in entrambi i periodi. Il resoconto resta provvisorio fino alla chiusura dell'issue #44.

**Stato.** Verificato.

**Per chiuderlo.** Chiudere l'issue #44. Distinguere nel resoconto gli OK «da specifica» dagli OK «da registrazione».

### 14. La verifica di dipendenza del test economico è quella della validazione — BASSA

**Cosa si vede.** La tabella «Verifiche della dipendenza» del test economico (report, righe 531–533: 0,1739 / 0,3566) è identica a quella di validazione (riga 339). L'intestazione lo dichiara (riga 518) e l'ADR 0019, decisione 9, lo motiva. La decisione è nel piano committato alle 20:05 del 10 dicembre (`a5f0784`), prima delle simulazioni economiche (`29cd094`, 20:21), quindi senza aver visto i dati. Una mia diagnostica sui 26 blocchi del test economico (correlazione a ritardo 1 dei contributi settimanali, 10.000 permutazioni; `ac.py`) dà |r| 0,032 per il boosting e 0,035 per la MLP, contro un 95° percentile delle permutazioni di 0,38 e 0,36: nessun segno di dipendenza.

**Perché conta.** Poco: la scelta regge. Va solo evitato che il lettore creda di vedere una verifica fatta sui dati del test.

**Stato.** Verificato.

### 15. Base degli esiti diversa fra addestramento e periodo economico, e probabilità poco calibrate — BASSA

**Cosa si vede.** Frequenze osservate nel periodo economico: 22,95% superiore, 25,91% inferiore, 51,14% scadenza. Probabilità medie previste: MLP 25,06 / 25,45 / 49,49%, boosting 25,46 / 25,68 / 48,86% (`econ.txt`). L'addestramento al confine ha 25,7 / 26,2 / 48,1% (report, righe 443 e 447). Le soglie più strette di maggio–luglio aumentano le scadenze.

**Perché conta.** I modelli non colgono lo spostamento: sovrastimano le soglie superiori di circa 2 punti. È coerente con il rilievo 3, dove il guadagno viene dal profilo orario e non dalla dinamica.

**Stato.** Verificato.

---

## Cose che reggono

- **Coerenza aritmetica delle tabelle.** In validazione i totali dei trimestri tornano: logistica −859,37, boosting −302,48, MLP −2.058,38; ingressi 854 / 1.267 / 1.404 e conto 776 / 1.176 / 1.013. Comuni più solo lotto fisso uguale agli ingressi a lotto fisso, comuni più solo conto uguale agli ingressi del conto, in validazione (righe 308–322) e nel test economico (righe 483–485). I motivi dei salti sommano. Media × trade = totale (righe 464–469). Le perdite oltre 11 € sono 1 per famiglia, con perdite massime ricalcolate di −11,06, −11,10 e −11,17 €.
- **Brier e contributi.** I contributi sommano al Brier (riga 375 sgg.). Il contributo «scadenza» del riferimento principale vale esattamente 0,25000. Sembra sospetto ma torna: q = 20.364 / 42.503 = 0,47912 e f = 4.587 / 9.368 = 0,48964 danno q² − 2qf + f = 0,25000.
- **Catena degli addestramenti.** 42.503 esempi al confine predittivo + 9.368 segnali del test + 10 in attesa = 51.881 al confine economico. Gli esiti tornano: 10.962 + 2.370 = 13.332; 11.177 + 2.411 = 13.588; 20.364 + 4.587 + 10 = 24.961. I 10 in attesa sono tutti scadenze, coerenti con l'ADR 0016, decisione 10. Non trovo fughe dal futuro nella costruzione dell'addestramento.
- **Media a scadenza del test economico.** Base −0,0012 pip su 24.961 scadenze utilizzabili in 144 settimane, trend −0,0005: vicina a zero e senza note di settimana singola.
- **Riproducibilità.** Ricostruendo le sei simulazioni economiche e il test predittivo con il codice attuale ho ottenuto gli stessi numeri del report: medie, totali, residuo di −265,4051, saldi, Brier e intervalli del vantaggio.
- **Calendario del test economico.** Nessuna esclusione per calendario: è coerente con i tick. Il Venerdì santo 2026 (3 aprile) ha l'ultimo tick alle 20:54:59 UTC, la chiusura ordinaria in ora legale, mentre il 2024 (19:55:58) e il 2025 (19:55:57) avevano chiusure anticipate. Dopo il 1° febbraio 2026 tutte le lacune oltre 30 minuti sono i 25 fine settimana (circa 48 h ciascuno). Nessuna eccezione non elencata.
- **Nessun risultato sconosciuto, rollover o tratto scoperto** nel test economico (righe 464–469 e 503). Il drawdown e la copertura non hanno incertezze.
- **Drawdown.** Le date sono coerenti con i trade: il picco della MLP il 2 marzo e il minimo il 30 marzo corrispondono al −305,6 di marzo. Il drawdown «ancora aperto» della MLP a lotto fisso è compatibile con un totale finale di +8,9 pip, perché il picco era sopra. I picchi diversi del boosting in euro (23 marzo) e in percentuale (3 marzo) sono ammessi (spec, riga 179) e plausibili, con un saldo intorno a 1.000 € il 3 marzo.
- **Durata dei blocchi del test economico.** Fissata prima di vedere i risultati (rilievo 14), e senza dipendenza visibile nei dati del test.
- **Il criterio 2 della MLP.** 212 conosciuti, `ceil(5% × 212)` = 11, residuo −265,4051: ricalcolato e uguale. Il risultato dipende davvero da pochissimi trade: togliendo solo il migliore il totale è già −17,01 pip.
