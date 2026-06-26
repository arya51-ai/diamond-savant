from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import ds_server
import hr_props_engine
import make_predictions


def setup_temp_db(tmp_path: Path, monkeypatch) -> Path:
    db_path = tmp_path / "api.db"
    monkeypatch.setattr(ds_server, "DB_PATH", db_path)
    monkeypatch.setattr(ds_server, "EXPORT_JSON", tmp_path / "ds_value_signals.json")
    monkeypatch.setattr(ds_server, "MANUAL_PROP_ODDS_FILE", tmp_path / "prop_odds_manual.json")
    monkeypatch.setattr(ds_server, "DATA_JS", tmp_path / "ds_player_data.js")
    ds_server._cache.clear()
    ds_server.init_db()
    return db_path


def test_register_login_and_manual_odds(tmp_path: Path, monkeypatch) -> None:
    setup_temp_db(tmp_path, monkeypatch)
    client = TestClient(ds_server.app)

    register = client.post("/auth/register", json={"username": "arya", "password": "supersecret"})
    assert register.status_code == 200
    token = register.json()["token"]

    save = client.post(
        "/api/manual-odds",
        json={"raw_text": "Aaron Judge | HITS | -135 | -130"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert save.status_code == 200
    assert save.json()["entries"] == 1

    fetch = client.get("/api/manual-odds", headers={"Authorization": f"Bearer {token}"})
    assert fetch.status_code == 200
    assert fetch.json()["entries"][0]["player"] == "Aaron Judge"


def test_dashboard_and_health(tmp_path: Path, monkeypatch) -> None:
    db_path = setup_temp_db(tmp_path, monkeypatch)
    payload = {
        "date": "2026-03-30",
        "games": [],
        "value_signals": [],
        "hr_props": [],
        "hit_props": [],
        "rbi_props": [],
        "prop_calibration": {},
    }
    ds_server.EXPORT_JSON.write_text(json.dumps(payload), encoding="utf-8")
    ds_server.DATA_JS.write_text("window.DS_PLAYER_DATA = {\"games\": [], \"players\": [], \"teams\": {}, \"standings\": {}};", encoding="utf-8")
    con = sqlite3.connect(db_path)
    # Create the real (empty) decision-grade tables the dashboard queries join against.
    # id-only stub tables pass the existence checks but lack the columns the value-bet,
    # performance, and HR-prop queries select — which is what broke this test.
    make_predictions.ensure_schema(con)   # bets, historical_games, bankroll_history, clv_summary, ...
    hr_props_engine.ensure_schema(con)     # hr_bets
    con.commit()
    con.close()

    client = TestClient(ds_server.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    dashboard = client.get("/api/dashboard")
    assert dashboard.status_code == 200
    body = dashboard.json()
    assert "games" in body
    assert "performance" in body
