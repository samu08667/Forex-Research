# Documentazione di dominio

Prima di lavorare su un’area del progetto, leggi `docs/GLOSSARY.md` e le
decisioni architetturali pertinenti in `docs/adr/`, se presenti.

Usa i termini del glossario nei ticket, nel codice e nei test. Se manca
un termine necessario, segnalalo durante il lavoro di modellazione del
dominio. Crea il glossario quando viene concordata la prima definizione.

Una voce del glossario dice che cos'è il termine in una o due frasi. Se un
ADR ne fissa le regole di calcolo, la voce finisce con il rimando, per
esempio «Regole di calcolo: ADR 0002, decisione 3.». Le regole di calcolo, le
soglie, gli esempi numerici e le varianti scartate restano solo nell'ADR.

Se una proposta entra in conflitto con una decisione già registrata,
cita il documento e spiega perché proponi di riesaminare la decisione.
Registra in `docs/adr/` le decisioni che cambiano o fissano una regola valida
anche fuori dal ticket; quelle di una singola analisi stanno nel suo resoconto
in `docs/research/` (ADR 0029).
