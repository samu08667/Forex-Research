"""Percorsi predefiniti del progetto.

È l'unico punto del codice che conosce la cartella del progetto: tutti i percorsi predefiniti
partono da qui, qualunque sia la cartella da cui si lancia il comando. I percorsi passati
dall'utente con le opzioni restano relativi alla cartella corrente.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "config"
CALENDAR_EXCEPTIONS = CONFIG_DIR / "calendar_exceptions.csv"
SIGNAL_EXCLUSIONS = CONFIG_DIR / "signal_exclusions.csv"
SESSION_HOLIDAYS = CONFIG_DIR / "session_holidays.csv"
SESSION_COVERAGE = CONFIG_DIR / "session_holidays_coverage.csv"
VOLUME_SPECS = CONFIG_DIR / "volume_specs.csv"
PREDICTIVE_MODELS = CONFIG_DIR / "predictive_models.json"

DATASET_DIR = PROJECT_ROOT / "data" / "eurusd"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
EXPECTED_ISSUE2 = PROJECT_ROOT / "tests" / "expected_issue2.json"
REPORT_ISSUE2 = PROJECT_ROOT / "artifacts" / "issue2_report.md"
PREDICTIONS_LOGISTIC = PROJECT_ROOT / "artifacts" / "issue4_logistic_predictions.parquet"
PREDICTIONS_BOOSTING = PROJECT_ROOT / "artifacts" / "issue5_boosting_predictions.parquet"
PREDICTIONS_MLP = PROJECT_ROOT / "artifacts" / "issue6_mlp_predictions.parquet"
