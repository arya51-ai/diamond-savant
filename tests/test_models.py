from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import ds_server
import features
import make_predictions
from migrate_db import apply_migrations


def test_feature_vector_defaults_and_shape() -> None:
    row = features.coerce_feature_row({}, features.ML_FEATURE_COLUMNS, features.ML_NEUTRAL_DEFAULTS)
    assert set(row.keys()) == set(features.ML_FEATURE_COLUMNS)
    assert row["umpire_rating"] == 0.5


def test_no_hr_feature_vector_defaults_and_shape() -> None:
    row = features.coerce_feature_row({}, features.NO_HR_FEATURE_COLUMNS, features.NO_HR_NEUTRAL_DEFAULTS)
    assert set(row.keys()) == set(features.NO_HR_FEATURE_COLUMNS)
    assert row["umpire_hr_rate"] == 0.5
    # humidity is a 0-100 percentage in features.py (clamped 0..100), so its
    # neutral default is the 50.0 midpoint — not 0.5 like the unit-scaled features.
    assert row["humidity"] == 50.0


def test_model_path_resolution_and_loading(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "test_model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump({"model": "sentinel", "feature_names": ["a"]}, handle)
    monkeypatch.setenv("DS_ML_MODEL_PATH", str(model_path))
    loaded = make_predictions.load_trained_model()
    assert loaded is not None
    assert loaded["feature_names"] == ["a"]


def test_health_endpoint(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(ds_server, "DB_PATH", db_path)
    ds_server.init_db()
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE IF NOT EXISTS historical_games (id INTEGER PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS bets (id INTEGER PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS hr_bets (id INTEGER PRIMARY KEY)")
    con.commit()
    con.close()
    client = TestClient(ds_server.app)
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert "version" in payload
    assert "row_counts" in payload


def test_apply_migrations(tmp_path: Path) -> None:
    db_path = tmp_path / "migrate.db"
    applied = apply_migrations(db_path=db_path)
    assert "001_create_model_metadata.sql" in applied or applied == []


def test_trained_model_loads_as_real_estimator() -> None:
    """Regression guard for the critical 2026-05 bug: load_trained_model used pickle.load,
    which fails on joblib artifacts → the server silently fell back to the naive
    0.5+0.02*starter formula for weeks. If the latest model exists, it MUST load via the
    joblib-first _load_pkl path as a usable estimator (predict_proba/predict present)."""
    model_path = make_predictions.resolve_artifact_path(
        make_predictions.MODEL_PATH, "DS_ML_MODEL_PATH"
    )
    if not model_path.exists():
        import pytest

        pytest.skip("no trained ml_model_latest.pkl present in this environment")
    artifact = make_predictions.load_trained_model()
    assert artifact is not None, (
        "load_trained_model returned None despite the artifact existing — "
        "this is the silent joblib/pickle regression; serving would use the naive fallback"
    )
    model = artifact.get("model")
    assert model is not None, "artifact loaded but has no 'model' key"
    assert hasattr(model, "predict_proba") or hasattr(model, "predict"), (
        "loaded 'model' is not a usable estimator"
    )


def test_fractional_kelly_is_capped() -> None:
    """Safety rail: fractional Kelly must never exceed its cap, even on a huge apparent edge.
    At this model's honest AUC a large 'edge' is more likely noise than signal, so an
    uncapped stake would be reckless. Default cap is 5% of bankroll."""
    # A 0.90 win prob at +400 would size enormously under raw Kelly — must clamp to 0.05.
    assert make_predictions.fractional_kelly(0.90, 400, 0.25) == 0.05
    # Custom cap is respected.
    assert make_predictions.fractional_kelly(0.90, 400, 0.25, cap=0.02) == 0.02
    # Modest edge stays below the cap (uncapped value passes through).
    modest = make_predictions.fractional_kelly(0.55, -110, 0.25)
    assert 0.0 < modest < 0.05
    # Negative edge → no stake.
    assert make_predictions.fractional_kelly(0.40, -110, 0.25) == 0.0
