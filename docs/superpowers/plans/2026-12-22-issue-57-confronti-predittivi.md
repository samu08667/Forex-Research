# Issue #57 — Confronti predittivi e riferimenti con la distanza

Piano sintetico, da approvare prima del codice. Il disegno è quello di `docs/research/research-plan.md` (sezioni 3.1 e
4) e del ticket. Tutti i confronti nuovi sono esplorativi e retrospettivi. Specifica, candidati, regole di decisione,
fasi S0–S32 e `tests/expected_issue2.json` non cambiano.

## Decisioni (→ ADR 0027)

- **D1 Segno.** «A meno B» è `Brier_A − Brier_B` per segnale: positivo favorisce B. Coppie sul test predittivo:
  boosting − MLP, logistica − MLP, logistica − boosting; riferimento principale − candidato; riferimento per fascia −
  candidato; riferimento principale − riferimento per fascia.
- **D2 Livelli.** *Primario*: riferimento principale − candidato a 1 settimana, con la lettura del primo classificato
  (specifica, riga 538; ADR 0016, decisione 8). *Secondario fissato prima*: base − trend di boosting e MLP
  (ADR 0009, decisione 11). *Retrospettivo*: tutto il resto, comprese le durate di 2 e 4 settimane.
- **D3 Intervalli.** `paired_comparison` e `block_interval` esistenti: 10.000 estrazioni, seme 42 nuovo per
  intervallo, durate 1, 2 e 4, estrazioni indefinite contate. In validazione i blocchi restano dentro i trimestri e il
  ricampionamento è senza strati (ADR 0009, decisione 7). Nessuna correzione per confronti multipli: lo si dichiara.
- **D4 Classi di distanza.** Quantili `k/n` (interpolazione lineare di numpy) della distanza sui soli esempi con esito
  noto strettamente prima del confine, ricalcolati a ogni confine e uguali per tutte le fasce. Inizio incluso, fine
  esclusa: una distanza uguale a un bordo va nella classe superiore. Le classi estreme sono aperte. Bordi coincidenti
  lasciano vuota la classe fra loro; si riporta il numero di bordi distinti.
- **D5 Celle vuote.** Una classe o una cella con segnali da valutare e senza esempi è un `ValueError`, come per il
  riferimento per fascia (ADR 0016, decisione 5). Nessun ripiego e nessuna lisciatura. Si riporta la cella minima.
- **D6 Periodi.** Validazione, test predittivo e date del test economico: quattro riferimenti con 5 classi, più la
  sensibilità a 3 e 10 classi. Sulle date economiche anche i Brier dei tre candidati, necessari per ricontrollare il
  rilievo 3. Nessun rendimento in queste tabelle.

## File

| File | Contenuto |
| --- | --- |
| `src/forex_prediction/distance_references.py` | Bordi, classi e probabilità dei due riferimenti con la distanza (D4, D5). |
| `src/forex_prediction/predictive_comparisons.py` | Coppie, livelli e segni (D1–D3), tabelle in inglese. |
| `scripts/predictive_comparisons.py` | Comando: legge la `Pipeline`, scrive aggregati in `artifacts/issue57/`. |
| `tests/test_distance_references.py`, `tests/test_predictive_comparisons.py` | Test sintetici. |
| `docs/research/predictive-comparisons.md` | Risultati e limiti in inglese, solo aggregati. |
| `docs/research/research-plan.md` | Rimando ai risultati verificati; correzioni solo se una cifra non torna. |
| `docs/adr/0027-confronti-predittivi-retrospettivi.md`, `docs/GLOSSARY.md` | D1–D6 con le prove; voci nuove. |

I moduli che addestrano non si toccano, così la cache degli addestramenti resta valida.
Voci nuove del glossario: Classe di distanza, Riferimento per distanza, Riferimento per fascia e distanza, Confronto
retrospettivo. Si aggiorna Confronto appaiato.

## Passi

1. Branch `issue-57-confronti-predittivi`, commit del piano.
2. Riferimenti con la distanza, prima i test: pareggi sul bordo, bordi coincidenti, esito noto al confine escluso,
   cella vuota con e senza segnali, probabilità calcolate a mano.
3. Confronti, prima i test: segno, istanti o esiti disallineati (`ValueError`), livelli, blocchi che non attraversano i
   trimestri, estrazioni indefinite.
4. Script; commit di codice e script prima di citare le misure (ADR 0020).
5. Esecuzione. Classifica non arrotondata, Brier e tre contributi degli otto previsori; intervalli base − trend di
   validazione per le tre famiglie, che spiegano la scelta delle versioni base. Controllo di 0,58059, 0,57609 e
   0,63017 e delle cifre dei rilievi 2, 3 e 10, compresa la fascia 16–20 UTC. Ogni scarto si spiega; i test non si
   adattano alle cifre.
6. Resoconto in inglese, ADR 0027, glossario, rimando nel Research Plan.
7. Revisione del diff con `CODING_STANDARDS.md`, correzioni, `scripts/verifica_chiusura.ps1`, bozza del commento di
   chiusura per criterio. Push, PR, merge e chiusura restano all'utente.

## Misure preliminari

Prova del 2026-12-22 su `2f18d94` con uno script temporaneo, da rifare con lo script committato prima di citarla.

| Riferimento | Validazione | Test predittivo | Date economiche |
| --- | ---: | ---: | ---: |
| Fascia oraria | 0,58713 | 0,57609 | 0,58374 |
| Distanza, 5 classi | 0,63861 | 0,63023 | 0,61780 |
| Fascia e distanza, 3 classi | 0,58557 | 0,57819 | 0,58384 |
| Fascia e distanza, 5 classi | 0,58732 | 0,58118 | 0,58631 |
| Fascia e distanza, 10 classi | 0,58929 | 0,58300 | 0,58867 |

- Con D4 tornano a cinque decimali tutte le otto cifre registrate nel Research Plan per la distanza. La variante
  opposta (bordo nella classe inferiore) no: per esempio 0,58668 invece di 0,58732 in validazione con 5 classi.
- Nessuna cella vuota in nessun periodo; la più piccola ha 116 esempi (validazione, 10 classi).
- Le classi si spostano fra i periodi: con 5 classi l'ultimo trimestre di validazione cade tutto nella più alta.
