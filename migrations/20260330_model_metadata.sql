CREATE TABLE IF NOT EXISTS model_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    training_rows INTEGER,
    accuracy REAL,
    auc REAL,
    log_loss REAL,
    validation_metric TEXT,
    feature_importance TEXT,
    metrics_json TEXT,
    file_path TEXT,
    is_active INTEGER DEFAULT 0,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_model_metadata_name_active
ON model_metadata(model_name, is_active);
