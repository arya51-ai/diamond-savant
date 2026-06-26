from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Frontend
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_HTML_DIR = FRONTEND_DIR / "html"
FRONTEND_STATIC_DIR = FRONTEND_DIR / "static"
FRONTEND_EXPORT_DIR = FRONTEND_DIR / "exports"

# Storage / runtime state
STORAGE_DIR = PROJECT_ROOT / "storage"
DB_DIR = STORAGE_DIR / "db"
BACKUP_DIR = STORAGE_DIR / "backups"
LOG_DIR = STORAGE_DIR / "logs"
MANUAL_ODDS_DIR = STORAGE_DIR / "manual_odds"

# Models
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_DIR = MODELS_DIR / "artifacts"
MODEL_DATASET_DIR = MODELS_DIR / "datasets"
MODEL_REPORT_DIR = MODELS_DIR / "reports"

# Existing top-level directories we keep
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "docs"
MIGRATIONS_DIR = PROJECT_ROOT / "migrations"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
SKILLS_DIR = PROJECT_ROOT / "skills"

# Key files
DB_PATH = DB_DIR / "ds_predictions.db"
LEGACY_DB_PATH = DB_DIR / "your_database.db"
PLAYER_DATA_JS_PATH = FRONTEND_EXPORT_DIR / "ds_player_data.js"
EXPORT_JSON_PATH = FRONTEND_EXPORT_DIR / "ds_value_signals.json"

ULTIMATE_HTML_PATH = FRONTEND_HTML_DIR / "DiamondSavant_Ultimate.html"
V2_HTML_PATH = FRONTEND_HTML_DIR / "DiamondSavant_v2.html"
LIVE_HTML_PATH = FRONTEND_HTML_DIR / "DiamondSavant_Live.html"
DASHBOARD_HTML_PATH = FRONTEND_HTML_DIR / "dashboard.html"
DS_DASHBOARD_HTML_PATH = FRONTEND_HTML_DIR / "ds_dashboard.html"

MANUAL_PROP_ODDS_PATH = MANUAL_ODDS_DIR / "prop_odds_manual.json"
HR_PROP_ODDS_PATH = MANUAL_ODDS_DIR / "hr_prop_odds.json"
HR_PROP_ODDS_TEMPLATE_PATH = MANUAL_ODDS_DIR / "hr_prop_odds.template.json"

RUN_ALL_LOG_PATH = LOG_DIR / "run_all.log"
PREDICT_LOG_PATH = LOG_DIR / "predict.log"
RETRAIN_LOG_PATH = LOG_DIR / "retrain.log"

MODEL_REPORT_PATH = MODEL_REPORT_DIR / "model_report.txt"
NO_HR_CALIBRATION_PLOT_PATH = MODEL_REPORT_DIR / "no_hr_calibration.png"
HR_SOURCE_DEBUG_PATH = MODEL_REPORT_DIR / "hr_source_debug.json"


def ensure_project_dirs() -> None:
    for path in (
        FRONTEND_DIR,
        FRONTEND_HTML_DIR,
        FRONTEND_STATIC_DIR,
        FRONTEND_EXPORT_DIR,
        STORAGE_DIR,
        DB_DIR,
        BACKUP_DIR,
        LOG_DIR,
        MANUAL_ODDS_DIR,
        MODELS_DIR,
        MODEL_ARTIFACT_DIR,
        MODEL_DATASET_DIR,
        MODEL_REPORT_DIR,
        SKILLS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


ensure_project_dirs()
