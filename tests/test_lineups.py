"""tests/test_lineups.py — Unit tests for confirmed lineup fetching and parsing."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_live_feed_payload(state: str = "Live", include_batting_order: bool = True) -> dict:
    """Build a minimal MLB live-feed API response."""
    batting_order = [123456, 234567, 345678] if include_batting_order else []
    return {
        "gameData": {
            "status": {"abstractGameState": state},
            "teams": {
                "home": {"teamName": "Braves"},
                "away": {"teamName": "Mets"},
            },
        },
        "liveData": {
            "boxscore": {
                "teams": {
                    "home": {
                        "battingOrder": batting_order,
                        "players": {
                            "ID123456": {
                                "person": {"fullName": "Ronald Acuna Jr.", "id": 123456},
                                "allPositions": [{"abbreviation": "RF"}],
                            },
                            "ID234567": {
                                "person": {"fullName": "Matt Olson", "id": 234567},
                                "allPositions": [{"abbreviation": "1B"}],
                            },
                            "ID345678": {
                                "person": {"fullName": "Marcell Ozuna", "id": 345678},
                                "allPositions": [{"abbreviation": "DH"}],
                            },
                        },
                    },
                    "away": {
                        "battingOrder": batting_order if include_batting_order else [],
                        "players": {
                            "ID123456": {
                                "person": {"fullName": "Francisco Lindor", "id": 123456},
                                "allPositions": [{"abbreviation": "SS"}],
                            },
                        },
                    },
                }
            }
        },
    }


# ---------------------------------------------------------------------------
# fetch_confirmed_lineups
# ---------------------------------------------------------------------------

def _import_fetch_confirmed_lineups():
    """
    fetch_mlb_data.py calls parse_args() at module level when run as a script.
    Patch sys.argv so argparse doesn't see pytest's arguments on import.
    """
    import importlib
    import sys as _sys
    orig = _sys.argv[:]
    _sys.argv = ["fetch_mlb_data.py"]
    try:
        mod = importlib.import_module("fetch_mlb_data")
    finally:
        _sys.argv = orig
    return mod.fetch_confirmed_lineups


class TestFetchConfirmedLineups:
    def _call(self, payload: dict, game_pk: int = 748534):
        import json

        fetch_confirmed_lineups = _import_fetch_confirmed_lineups()

        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps(payload).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_response):
            return fetch_confirmed_lineups(game_pk)

    def test_live_game_is_confirmed(self):
        payload = _make_live_feed_payload(state="Live")
        result = self._call(payload)
        assert result["confirmed"] is True
        assert result["state"] == "Live"

    def test_final_game_is_confirmed(self):
        payload = _make_live_feed_payload(state="Final")
        result = self._call(payload)
        assert result["confirmed"] is True

    def test_preview_game_not_confirmed(self):
        payload = _make_live_feed_payload(state="Preview")
        result = self._call(payload)
        assert result["confirmed"] is False

    def test_lineup_players_parsed(self):
        payload = _make_live_feed_payload(state="Live", include_batting_order=True)
        result = self._call(payload)
        home = result["home"]
        assert len(home) == 3
        assert home[0]["batting_order"] == 1
        assert home[0]["name"] == "Ronald Acuna Jr."
        assert home[0]["position"] == "RF"

    def test_empty_batting_order(self):
        payload = _make_live_feed_payload(state="Preview", include_batting_order=False)
        result = self._call(payload)
        assert result["home"] == []
        assert result["away"] == []

    def test_team_names_returned(self):
        payload = _make_live_feed_payload()
        result = self._call(payload)
        assert result["home_name"] == "Braves"
        assert result["away_name"] == "Mets"

    def test_network_error_returns_safe_dict(self):
        fetch_confirmed_lineups = _import_fetch_confirmed_lineups()
        with patch("urllib.request.urlopen", side_effect=OSError("timeout")):
            result = fetch_confirmed_lineups(999999)

        assert result["confirmed"] is False
        assert "error" in result
        assert result["home"] == []
        assert result["away"] == []

    def test_game_pk_in_result(self):
        payload = _make_live_feed_payload()
        result = self._call(payload, game_pk=748534)
        assert result["game_pk"] == 748534


# ---------------------------------------------------------------------------
# Lineup source tracking in dashboard state (frontend logic mirror)
# ---------------------------------------------------------------------------

class TestLineupSourceTracking:
    """
    Mirror of the JS knownLineupSources detection logic.
    Verifies the Python-side detection of projected→confirmed transitions.
    """

    def _detect_transitions(
        self, prev_sources: dict, games: list[dict]
    ) -> list[str]:
        """
        Returns list of game labels that transitioned from projected → confirmed.
        Mirrors the JS loadCompleteDashboard lineup detection loop.
        """
        confirmed_games = []
        for game in games:
            pk = game.get("gamePk") or game.get("game_pk")
            if not pk:
                continue
            prev = prev_sources.get(pk)
            curr = game.get("lineupSource", "projected")
            if prev and prev != "confirmed" and curr == "confirmed":
                away = game.get("away", "")
                home = game.get("home", "")
                confirmed_games.append(f"{away}@{home}")
            prev_sources[pk] = curr
        return confirmed_games

    def test_transition_detected(self):
        state = {748534: "projected"}
        games = [{"gamePk": 748534, "away": "NYM", "home": "ATL", "lineupSource": "confirmed"}]
        transitions = self._detect_transitions(state, games)
        assert transitions == ["NYM@ATL"]

    def test_no_transition_when_already_confirmed(self):
        state = {748534: "confirmed"}
        games = [{"gamePk": 748534, "away": "NYM", "home": "ATL", "lineupSource": "confirmed"}]
        transitions = self._detect_transitions(state, games)
        assert transitions == []

    def test_no_transition_on_first_load(self):
        # prev is None (first load) → no transition toast
        state = {}
        games = [{"gamePk": 748534, "away": "NYM", "home": "ATL", "lineupSource": "confirmed"}]
        transitions = self._detect_transitions(state, games)
        assert transitions == []

    def test_state_updated_after_detection(self):
        state = {748534: "projected"}
        games = [{"gamePk": 748534, "away": "NYM", "home": "ATL", "lineupSource": "confirmed"}]
        self._detect_transitions(state, games)
        assert state[748534] == "confirmed"

    def test_multiple_games_only_transitions_fire(self):
        state = {
            111: "projected",
            222: "confirmed",
            333: "projected",
        }
        games = [
            {"gamePk": 111, "away": "BOS", "home": "NYY", "lineupSource": "confirmed"},  # fires
            {"gamePk": 222, "away": "LAD", "home": "SF",  "lineupSource": "confirmed"},  # no
            {"gamePk": 333, "away": "CHC", "home": "STL", "lineupSource": "projected"},  # no
        ]
        transitions = self._detect_transitions(state, games)
        assert transitions == ["BOS@NYY"]
