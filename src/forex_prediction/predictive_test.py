"""Test predittivo: i modelli con feature e parametri fissati in validazione (issue #12).

Il test predittivo addestra al 1° agosto 2025 sei modelli: i tre candidati (della classifica), i due
candidati secondari e la logistica con trend (ADR 0009, decisioni 10 e 11). Il criterio 1 del ticket
chiede di «usare le feature e i parametri fissati in validazione»: li elenca `config/predictive_models.json`
e `model_spec_problems` li confronta con la scelta di validazione, una differenza per messaggio.

`fit_predictive_model` addestra un modello una sola volta al 1° agosto 2025, con la funzione per trimestre
della sua famiglia e i soli esempi con esito noto strettamente prima del confine (ADR 0001, decisione 12);
nella `Pipeline` i modelli passano dalla cache degli addestramenti (ADR 0028, decisione 3).
"""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from forex_prediction.blocks import BlockInterval, assign_blocks, block_interval, block_layout, interval_cells
from forex_prediction.boosting import fit_quarter as fit_boosting_quarter
from forex_prediction.brier import (
    TEST_BOUNDARIES,
    TrainingSet,
    band_reference_probabilities,
    reference_probabilities,
    signal_errors,
    subset_outcomes,
)
from forex_prediction.candidate_models import (
    SECONDARY_CANDIDATES,
    QuarterModel,
    boosting_predictor,
    logistic_predictor,
    mlp_predictor,
    model_key,
)
from forex_prediction.features import FeatureTable
from forex_prediction.logistic import walk_forward
from forex_prediction.mlp import fit_quarter as fit_mlp_quarter
from forex_prediction.outcomes import Outcome, SignalOutcomes, first_quote_touch_count
from forex_prediction.parallel import Mapper
from forex_prediction.paths import PREDICTIVE_MODELS
from forex_prediction.version_choice import FAMILIES, TrendChoice, selected_run
from forex_prediction.walkforward import (
    VERSIONS,
    check_library_versions,
    check_same_validation_signals,
    markdown_table,
    validation_mask,
)

REFERENCE_KEYS = ("reference", "band reference")  # riferimento storico principale, riferimento per fascia oraria
ROLES = ("candidate", "secondary", "trend_difference")  # candidato, candidato secondario, logistica con trend
ROLE_LABELS = {  # i ruoli e i riferimenti come li stampa `ranking_table`
    "candidate": "candidato",
    "secondary": "candidato secondario",
    "trend_difference": "differenza base − trend",
    "reference": "riferimento",
}
# Letture di un intervallo: limite inferiore sopra zero, intervallo che comprende lo zero, limite superiore sotto zero.
ADVANTAGE_READINGS = ("vantaggio supportato", "inconcludente", "favorisce il riferimento")
TREND_READINGS = ("trend supportato", "inconcludente", "favorisce la base")
INCOMPLETE = "confronto incompleto"  # nessuna estrazione definita: l'intervallo manca
DURATION_DEPENDENT = "dipende dalla durata"  # le letture definite cambiano con la durata dei blocchi


@dataclass(frozen=True)
class ModelSpec:
    """Un modello del test predittivo: chiave, famiglia, versione, ruolo, feature e parametri fissati."""

    key: str
    family: str
    version: str
    role: str
    features: tuple[str, ...]
    parameters: dict[str, int | float]


FIELDS = ("key", "family", "version", "role", "features", "parameters")  # campi di una riga del file dei modelli


def _spec(row: dict, position: int, file_name: str) -> ModelSpec:
    """Il modello della riga `position` (da 1) del file `file_name`; `ValueError` se un campo manca o stona.

    Ogni messaggio comincia con il file, la posizione e la chiave del modello; un campo mancante ne dà il nome.
    """
    where = f"{file_name}, modello {position} ({row.get('key', 'senza chiave')})"
    missing = [field for field in FIELDS if field not in row]
    if missing:
        raise ValueError(f"{where}: manca la chiave {missing[0]!r}")
    spec = ModelSpec(
        row["key"], row["family"], row["version"], row["role"], tuple(row["features"]), dict(row["parameters"])
    )
    if spec.role not in ROLES:
        raise ValueError(f"{where}: ruolo {spec.role!r} sconosciuto, attesi {list(ROLES)}")
    if spec.family not in FAMILIES:
        raise ValueError(f"{where}: famiglia {spec.family!r} sconosciuta, attese {list(FAMILIES)}")
    if spec.version not in VERSIONS:
        raise ValueError(f"{where}: versione {spec.version!r} sconosciuta, attese {sorted(VERSIONS)}")
    if spec.features != VERSIONS[spec.version]:
        raise ValueError(f"{where}: feature {list(spec.features)} diverse da quelle della versione {spec.version}")
    return spec


def load_model_specs(path: Path = PREDICTIVE_MODELS) -> tuple[ModelSpec, ...]:
    """I modelli del test predittivo, nell'ordine del file.

    `ValueError` con il nome del file se manca `"models"`, se non è un elenco o se una riga non è coerente.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if "models" not in data:
        raise ValueError(f"{path.name}: manca la chiave 'models'")
    if not isinstance(data["models"], list):
        raise ValueError(f"{path.name}: 'models' non è un elenco")
    return tuple(_spec(row, position, path.name) for position, row in enumerate(data["models"], start=1))


def _spec_problems(spec: ModelSpec, choice: TrendChoice, validation: dict[str, int | float]) -> list[str]:
    """Le differenze di un modello dalla scelta di validazione: chiave, ruolo e parametri."""
    found = []
    if spec.role == "candidate":
        candidate = choice.candidates[spec.family]
        if candidate.version != spec.version:
            found.append(f"{spec.key}: versione {spec.version} invece di {candidate.version}, scelta in validazione")
        elif candidate.parameters != spec.parameters:
            found.append(f"{spec.key}: parametri {spec.parameters} invece di {candidate.parameters} del candidato")
    if spec.role == "secondary" and (spec.family, spec.version) not in SECONDARY_CANDIDATES:
        found.append(f"{spec.key}: ruolo secondary ma {spec.family} {spec.version} non è un candidato secondario")
    if validation != spec.parameters:
        found.append(f"{spec.key}: parametri {spec.parameters} invece di {validation}")
    expected_key = model_key(spec.family, spec.version, choice)
    if spec.key != expected_key:
        found.append(f"{spec.key}: la chiave del modello dovrebbe essere {expected_key}")
    return found


def model_spec_problems(
    specs: tuple[ModelSpec, ...], choice: TrendChoice, logistic: dict, boosting: dict, mlp
) -> list[str]:
    """Le differenze fra i modelli del file e la validazione, un messaggio per differenza (vuota se coincidono).

    Il candidato di ogni famiglia deve avere la versione e i parametri di `choice.candidates`; i candidati
    secondari sono quelli di `SECONDARY_CANDIDATES`; i parametri di ogni modello sono quelli della run
    selezionata della sua versione (`selected_run`, come in `paired_scores`); la chiave è `model_key`.
    """
    found = []
    for spec in specs:
        validation = selected_run(spec.family, spec.version, logistic, boosting, mlp).parameters
        found += _spec_problems(spec, choice, validation)
    for family in FAMILIES:
        if not any(s.role == "candidate" and s.family == family for s in specs):
            found.append(f"{family}: candidato mancante")
    for family, version in SECONDARY_CANDIDATES:
        if not any(s.role == "secondary" and (s.family, s.version) == (family, version) for s in specs):
            found.append(f"{family} {version}: candidato secondario mancante")
    return found


@dataclass(frozen=True)
class PredictiveFit:
    """Un modello addestrato al confine del test predittivo, le sue previsioni sui segnali del test e il previsore.

    `model` è valido in `[boundaries[0], boundaries[1])` (`model_at`) e ridà `probabilities` sulle feature
    grezze degli stessi segnali: serve a riprodurre i segnali del test senza riaddestrare (issue #44).
    """

    spec: ModelSpec
    training: TrainingSet  # esempi della versione con esito noto strettamente prima del confine
    signal_ms: np.ndarray
    labels: np.ndarray
    probabilities: np.ndarray  # (n, 3): superiore, inferiore, scadenza
    model: QuarterModel


def fit_predictive_model(
    spec: ModelSpec, features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int] = TEST_BOUNDARIES
) -> PredictiveFit:
    """Addestra `spec` al primo confine e prevede i segnali emessi fra i due confini, con esito determinato.

    Controlla per prime le versioni delle librerie e che base e trend vedano gli stessi segnali di test
    (`ValueError` se un segnale di test non ha il trend, anche per un modello in versione base: non si
    filtra). Poi un solo addestramento con la funzione per trimestre della famiglia: la logistica con
    `walk_forward` sui due confini, il boosting con `fit_quarter` letto a `n_estimators` iterazioni, la MLP
    con `fit_quarter` portata in un passo a `epochs` epoche (stesse probabilità della sequenza di validazione).
    Il previsore di `PredictiveFit.model` è quello di `candidate_models` (`logistic_predictor`, `boosting_predictor`,
    `mlp_predictor`), valido fra i due confini.
    """
    check_library_versions()
    check_same_validation_signals(features, outcomes, boundaries)
    start_ms, end_ms = boundaries
    parameters = spec.parameters
    if spec.family == "logistic":
        quarter = walk_forward(features, outcomes, spec.version, parameters["c"], boundaries).quarters[0]
        probabilities = quarter.probabilities
        predict = logistic_predictor(quarter)
    elif spec.family == "boosting":
        quarter = fit_boosting_quarter(features, outcomes, spec.version, parameters["depth"], start_ms, end_ms)
        probabilities = quarter.probabilities[parameters["n_estimators"]]
        predict = boosting_predictor(quarter, parameters["n_estimators"])
    elif spec.family == "mlp":
        quarter = fit_mlp_quarter(features, outcomes, spec.version, parameters["hidden"], start_ms, end_ms)
        quarter.advance_to(parameters["epochs"])
        probabilities = quarter.probabilities[parameters["epochs"]]
        predict = mlp_predictor(quarter, parameters["epochs"])
    else:
        raise ValueError(f"{spec.key}: famiglia {spec.family!r} sconosciuta, attese {list(FAMILIES)}")
    model = QuarterModel(spec.family, spec.version, start_ms, end_ms, predict)
    return PredictiveFit(spec, quarter.training, quarter.signal_ms, quarter.labels, probabilities, model)


def _fit_job(features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int], spec: ModelSpec) -> PredictiveFit:
    """`fit_predictive_model` con il modello per ultimo, da applicare a una lista di modelli."""
    return fit_predictive_model(spec, features, outcomes, boundaries)


def fit_models(
    specs: Iterable[ModelSpec],
    features: FeatureTable,
    outcomes: SignalOutcomes,
    boundaries: list[int],
    mapper: Mapper = map,
) -> list[PredictiveFit]:
    """`fit_predictive_model` di ogni modello di `specs`, nell'ordine dato, distribuiti da `mapper`."""
    return list(mapper(partial(_fit_job, features, outcomes, boundaries), specs))


def outcome_contributions(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """I tre contributi `(3,)` di un modello o di un riferimento, nell'ordine di `Outcome`.

    Il contributo di un esito è la media sui segnali dell'errore quadratico della sua probabilità rispetto
    all'indicatore dell'esito (superiore, inferiore, scadenza); i tre sommano al Brier
    medio (`signal_errors(...).mean()`).
    """
    return ((probabilities - np.eye(3)[labels]) ** 2).mean(axis=0)


def ranking(briers: dict[str, float]) -> list[tuple[int, str, float]]:
    """Classifica per Brier medio crescente, non arrotondato: `(posto, chiave, Brier)`.

    Due Brier esattamente uguali (`==`) condividono il posto e il successivo salta (1, 1, 3); a parità
    restano nell'ordine di `briers`. Due Brier che differiscono solo oltre il quinto decimale hanno
    posti distinti (ADR 0016, decisione 6).
    """
    ordered = sorted(briers.items(), key=lambda item: item[1])
    places: list[tuple[int, str, float]] = []
    for position, (key, brier) in enumerate(ordered, start=1):
        tied = bool(places) and places[-1][2] == brier
        places.append((places[-1][0] if tied else position, key, brier))
    return places


@dataclass(frozen=True)
class PredictiveCounts:
    """Conteggi del test predittivo, calcolati una volta per tutti i modelli (ADR 0016, decisione 7)."""

    evaluable: int  # segnali emessi nel periodo con esito determinato
    outcomes: tuple[int, int, int]  # superiore, inferiore, scadenza: sommano a `evaluable`
    indeterminate: int  # segnali emessi nel periodo con esito indeterminato, esclusi dalla classifica
    first_quote: int  # valutabili con il primo tocco alla prima quotazione (ADR 0007, decisione 2)
    first_quote_share: float  # `first_quote / evaluable`, `nan` senza valutabili


def predictive_counts(outcomes: SignalOutcomes, boundaries: list[int] = TEST_BOUNDARIES) -> PredictiveCounts:
    """Conteggi dei segnali emessi fra i due confini: valutabili, esiti, indeterminati, primi tocchi.

    Valutabili sono quelli di `validation_mask` (emessi nel periodo, esito determinato); i segnali fuori
    dal periodo non entrano in nessun conteggio. Il primo tocco alla prima quotazione si conta con
    `first_quote_touch_count` sui soli valutabili.
    """
    start_ms, end_ms = boundaries
    mask = validation_mask(outcomes, start_ms, end_ms)
    evaluable = int(mask.sum())
    in_period = int(((outcomes.signal_ms >= start_ms) & (outcomes.signal_ms < end_ms)).sum())
    labels = outcomes.outcome[mask]
    counts = tuple(int((labels == o).sum()) for o in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY))
    first_quote = first_quote_touch_count(subset_outcomes(outcomes, mask))
    share = first_quote / evaluable if evaluable else float("nan")
    return PredictiveCounts(evaluable, counts, in_period - evaluable, first_quote, share)


def advantage_series(
    reference_probabilities: np.ndarray, model_probabilities: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Il vantaggio di un modello segnale per segnale: errore del riferimento principale meno errore del modello.

    La media della serie è il vantaggio, positivo se il modello è migliore.
    riga 538: «meno il Brier medio del modello»
    Con la versione base al posto del riferimento e la versione con trend al posto del modello dà la serie
    base − trend dei candidati secondari, positiva se il trend prevede meglio (ADR 0009, decisione 11).
    """
    return signal_errors(reference_probabilities, labels) - signal_errors(model_probabilities, labels)


def interval_reading(interval: BlockInterval, readings: tuple[str, str, str]) -> str:
    """La lettura di un intervallo: `readings` è (supportata, inconcludente, sfavorevole).

    Limite inferiore strettamente sopra zero: la prima. Limite superiore strettamente sotto zero: la terza.
    Un intervallo che comprende lo zero, anche con un estremo esattamente 0, è inconcludente.
    riga 538: «Se comprende zero, il confronto è inconcludente.»
    Limiti `nan` (nessuna estrazione definita): il confronto è incompleto.
    riga 210: «Se manca un intervallo, indichiamo che il confronto è incompleto.»
    """
    if math.isnan(interval.lower) or math.isnan(interval.upper):
        return INCOMPLETE
    if interval.lower > 0:
        return readings[0]
    if interval.upper < 0:
        return readings[2]
    return readings[1]


@dataclass(frozen=True)
class PairedComparison:
    """Un confronto appaiato sul test predittivo: un intervallo e una lettura per ogni durata dei blocchi."""

    name: str
    intervals: tuple[BlockInterval, ...]
    readings: tuple[str, ...]
    duration_dependent: bool  # le letture definite non concordano fra le durate


def paired_comparison(
    name: str,
    values: np.ndarray,
    signal_ms: np.ndarray,
    durations: tuple[int, ...],
    readings: tuple[str, str, str],
    boundaries: list[int] = TEST_BOUNDARIES,
) -> PairedComparison:
    """Intervallo al 95% della media di `values` per ogni durata in `durations`, e le letture (ADR 0016, D8).

    Il test predittivo è un solo periodo: `block_layout(boundaries, weeks)` ne fa una disposizione sola, con
    i blocchi parziali agli estremi conservati anche se vuoti.
    riga 220: «Nel ricampionamento conserviamo anche i blocchi parziali»
    Ricampionamento senza strati, un `default_rng(42)` nuovo per intervallo (`block_interval`). Con più
    durate, le letture definite che differiscono segnalano «dipende dalla durata».
    riga 210: «Se la conclusione cambia, segnaliamo che dipende dalla durata dei blocchi.»
    Un intervallo mancante non è una lettura diversa. `ValueError` se un segnale è fuori dal periodo.
    """
    intervals = []
    for weeks in durations:
        layout = block_layout(boundaries, weeks)
        intervals.append(block_interval(values, assign_blocks(layout, signal_ms), layout))
    found = tuple(interval_reading(i, readings) for i in intervals)
    return PairedComparison(name, tuple(intervals), found, len({r for r in found if r != INCOMPLETE}) > 1)


def conclusion(comparison: PairedComparison) -> str:
    """La conclusione di un confronto su tutte le durate: la lettura comune, se tutte la sostengono.

    riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano.»
    Letture definite diverse fra le durate: «dipende dalla durata»; un intervallo mancante, o nessuna durata:
    «confronto incompleto»; le due note insieme se valgono entrambe.
    """
    notes = []
    if comparison.duration_dependent:
        notes.append(DURATION_DEPENDENT)
    if not comparison.readings or INCOMPLETE in comparison.readings:
        notes.append(INCOMPLETE)
    return "; ".join(notes) or comparison.readings[0]


@dataclass(frozen=True)
class PredictiveTest:
    """Il test predittivo: modelli addestrati, riferimenti, Brier, contributi, classifica e confronti appaiati.

    `brier` e `contributions` hanno una chiave per modello (`ModelSpec.key`) e per riferimento (`REFERENCE_KEYS`);
    `advantages` una per candidato, `secondary` una per candidato secondario, `trend_differences` una per famiglia.
    """

    signal_ms: np.ndarray
    labels: np.ndarray
    counts: PredictiveCounts
    fits: dict[str, PredictiveFit]
    references: dict[str, np.ndarray]  # probabilità `(n, 3)` dei due riferimenti
    brier: dict[str, float]  # Brier medio, non arrotondato
    contributions: dict[str, np.ndarray]  # `(3,)`, nell'ordine di `Outcome`
    ranking: list[tuple[int, str, float]]  # solo i candidati
    advantages: dict[str, PairedComparison]  # riferimento principale − candidato
    secondary: dict[str, PairedComparison]  # base − trend della famiglia del candidato secondario
    trend_differences: dict[str, float]  # Brier medio della base meno quello del trend


def _family_versions(specs: tuple[ModelSpec, ...], family: str) -> tuple[str, str]:
    """Le chiavi della versione base e della versione con trend di `family`; `ValueError` se una manca."""
    keys = []
    for version in ("base", "trend"):
        found = [s.key for s in specs if (s.family, s.version) == (family, version)]
        if len(found) != 1:
            raise ValueError(f"{family}: versione {version} mancante o ripetuta fra i modelli del test predittivo")
        keys.append(found[0])
    return keys[0], keys[1]


def predictive_test(
    features: FeatureTable,
    outcomes: SignalOutcomes,
    specs: tuple[ModelSpec, ...],
    durations: tuple[int, ...],
    boundaries: list[int] = TEST_BOUNDARIES,
    trained: list[PredictiveFit] | None = None,
) -> PredictiveTest:
    """Addestra i modelli di `specs` al primo confine e forma la classifica sui segnali fra i due confini.

    Brier medio e contributi per ogni modello e per i due riferimenti (ADR 0016, decisioni 5 e 7). La classifica
    ha i soli candidati (ruolo `candidate`); i riferimenti stanno accanto, fuori dall'ordine. Per ogni candidato
    l'intervallo del vantaggio sul riferimento principale, per ogni durata di `durations` (decisione 8).
    Per ogni famiglia la differenza dei Brier medi base − trend; per i candidati secondari anche l'intervallo e
    la lettura della serie base − trend (ADR 0009, decisione 11). Nessun confronto base/trend cambia la classifica.
    riga 294: «conserva il posto in classifica anche se l’altra ottiene un Brier più basso sul test»
    `trained` sono i modelli di `specs` già addestrati sugli stessi dati e confini (`fit_models`); senza, si
    addestrano qui.
    `ValueError` se una famiglia non ha entrambe le versioni o se due modelli vedono segnali o esiti diversi.
    """
    versions = {family: _family_versions(specs, family) for family in FAMILIES}
    if trained is None:
        trained = fit_models(specs, features, outcomes, boundaries)
    if [fit.spec for fit in trained] != list(specs):
        raise ValueError("i modelli addestrati non sono quelli del test predittivo")
    fits = {fit.spec.key: fit for fit in trained}
    first = next(iter(fits.values()))
    signal_ms, labels = first.signal_ms, first.labels
    for key, fit in fits.items():
        if not (np.array_equal(fit.signal_ms, signal_ms) and np.array_equal(fit.labels, labels)):
            raise ValueError(f"{key}: segnali o esiti del test diversi da quelli di {first.spec.key}")
    references = dict(
        zip(
            REFERENCE_KEYS,
            (
                reference_probabilities(outcomes, boundaries[0], signal_ms),
                band_reference_probabilities(outcomes, boundaries[0], signal_ms),
            ),
        )
    )
    probabilities = {**{key: fit.probabilities for key, fit in fits.items()}, **references}
    brier = {key: float(signal_errors(p, labels).mean()) for key, p in probabilities.items()}
    contributions = {key: outcome_contributions(p, labels) for key, p in probabilities.items()}
    candidates = [s.key for s in specs if s.role == "candidate"]

    def compare(name: str, left: np.ndarray, right: np.ndarray, readings: tuple[str, str, str]) -> PairedComparison:
        values = advantage_series(left, right, labels)  # errore di `left` meno errore di `right`, segnale per segnale
        return paired_comparison(name, values, signal_ms, durations, readings, boundaries)

    main = references[REFERENCE_KEYS[0]]
    advantages = {k: compare(f"riferimento − {k}", main, fits[k].probabilities, ADVANTAGE_READINGS) for k in candidates}
    secondary = {}
    for s in specs:
        if s.role == "secondary":
            base, trend = versions[s.family]
            secondary[s.key] = compare(
                f"{base} − {trend}", fits[base].probabilities, fits[trend].probabilities, TREND_READINGS
            )
    return PredictiveTest(
        signal_ms,
        labels,
        predictive_counts(outcomes, boundaries),
        fits,
        references,
        brier,
        contributions,
        ranking({key: brier[key] for key in candidates}),
        advantages,
        secondary,
        {family: brier[base] - brier[trend] for family, (base, trend) in versions.items()},
    )


def _comparison_rows(comparisons: dict[str, PairedComparison]) -> list[list[str]]:
    """Una riga per confronto e durata: intervallo a 5 decimali, estrazioni indefinite, lettura e conclusione."""
    return [
        [key, str(i.weeks), *interval_cells(i, 5), str(i.undefined), reading, conclusion(c)]
        for key, c in comparisons.items()
        for i, reading in zip(c.intervals, c.readings)
    ]


def ranking_table(result: PredictiveTest) -> str:
    """Tabelle markdown del test predittivo, numeri a 5 decimali e ogni lettura riportata, anche sfavorevole.

    Classifica dei candidati; Brier medio e contributi dei modelli e dei due riferimenti; conteggi; intervalli
    del vantaggio sul riferimento principale; differenze base − trend delle tre famiglie e intervalli dei
    candidati secondari. Per ogni confronto una riga per durata con la sua lettura e la conclusione comune.
    """
    roles = {key: ROLE_LABELS[fit.spec.role] for key, fit in result.fits.items()}
    roles |= {key: ROLE_LABELS["reference"] for key in REFERENCE_KEYS}
    c = result.counts
    interval_header = [
        "Modello",
        "Settimane",
        "Media",
        "Limite inferiore",
        "Limite superiore",
        "Estrazioni indefinite",
        "Lettura",
        "Conclusione",
    ]
    sections = [
        (
            "Classifica (Brier medio crescente, prima dell'arrotondamento):",
            ["Posto", "Modello", "Brier medio"],
            [[str(place), key, f"{brier:.5f}"] for place, key, brier in result.ranking],
        ),
        (
            "Brier medio e contributi dei tre esiti (modelli e riferimenti):",
            ["Modello", "Ruolo", "Brier medio", "Superiore", "Inferiore", "Scadenza"],
            [
                [key, roles[key], f"{brier:.5f}", *(f"{v:.5f}" for v in result.contributions[key])]
                for key, brier in result.brier.items()
            ],
        ),
        (
            "Conteggi dei segnali del test:",
            ["Valutabili", "Superiore", "Inferiore", "Scadenza", "Indeterminati esclusi", "Prima quotazione", "Quota"],
            [[*map(str, (c.evaluable, *c.outcomes, c.indeterminate, c.first_quote)), f"{c.first_quote_share:.5f}"]],
        ),
        (
            "Vantaggio sul riferimento principale (riferimento − modello):",
            interval_header,
            _comparison_rows(result.advantages),
        ),
        (
            "Differenza dei Brier medi base − trend, solo da riportare (non cambia la classifica):",
            ["Famiglia", "Base − trend"],
            [[family, f"{d:.5f}"] for family, d in result.trend_differences.items()],
        ),
        ("Candidati secondari, base − trend:", interval_header, _comparison_rows(result.secondary)),
    ]
    lines: list[str] = []
    for title, header, rows in sections:
        lines += [title, "", *markdown_table(header, rows), ""]
    return "\n".join(lines[:-1])
