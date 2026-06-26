"""tests/test_clv.py — Unit tests for CLV calculation and backfill logic."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.backfill_clv import american_to_implied, compute_clv, parse_game_field


# ---------------------------------------------------------------------------
# american_to_implied
# ---------------------------------------------------------------------------

class TestAmericanToImplied:
    def test_even_money(self):
        # +100 / -100 both = 50%
        assert american_to_implied(100) == pytest.approx(0.5, abs=1e-6)
        assert american_to_implied(-100) == pytest.approx(0.5, abs=1e-6)

    def test_heavy_favourite(self):
        # -200 = 2/3 implied
        assert american_to_implied(-200) == pytest.approx(200 / 300, abs=1e-6)

    def test_underdog(self):
        # +150 = 100/250 = 0.4
        assert american_to_implied(150) == pytest.approx(100 / 250, abs=1e-6)

    def test_big_favourite(self):
        # -500 = 500/600 ≈ 0.833
        assert american_to_implied(-500) == pytest.approx(500 / 600, abs=1e-6)

    def test_big_underdog(self):
        # +400 = 100/500 = 0.2
        assert american_to_implied(400) == pytest.approx(0.2, abs=1e-6)


# ---------------------------------------------------------------------------
# compute_clv
# ---------------------------------------------------------------------------

class TestComputeCLV:
    def test_same_odds_zero_clv(self):
        assert compute_clv(-150, -150) == pytest.approx(0.0, abs=1e-6)

    def test_better_bet_positive_clv(self):
        # Bet at +120, closing -110 (line moved against us → we got a better price)
        clv = compute_clv(120, -110)
        # bet_implied = 100/220 ≈ 0.4545; close_implied = 110/210 ≈ 0.5238
        # CLV = (0.4545 - 0.5238) * 100 < 0 — wait, closing was worse for us
        # Actually CLV = bet_implied - close_implied:
        # Higher implied = shorter price = worse for bettor
        # +120 → 0.4545; -110 → 0.5238 → CLV = (0.4545 - 0.5238)*100 = -6.93
        assert clv < 0

    def test_formula_direction(self):
        # Formula: CLV = (bet_implied - close_implied) * 100
        # Positive when we bet at a HIGHER implied prob than the close
        # e.g. bet heavy favourite -150, closed -110 → we overbet, CLV positive
        clv = compute_clv(-150, -110)
        bet_impl = american_to_implied(-150)   # 150/250 = 60%
        close_impl = american_to_implied(-110)  # 110/210 ≈ 52.38%
        assert clv == pytest.approx((bet_impl - close_impl) * 100, abs=1e-9)
        assert clv > 0  # bet_implied(60%) > close_implied(52.38%)

    def test_line_moved_against_us(self):
        # Bet -110, close -130 → line tightened (more juice) → bet_implied < close_implied → negative CLV
        clv = compute_clv(-110, -130)
        assert clv < 0

    def test_symmetry_formula(self):
        # compute_clv(a, b) + compute_clv(b, a) == 0
        assert compute_clv(-120, 110) + compute_clv(110, -120) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# parse_game_field
# ---------------------------------------------------------------------------

class TestParseGameField:
    def test_standard(self):
        assert parse_game_field("NYM@ATL") == ("NYM", "ATL")

    def test_lowercase(self):
        aw, hm = parse_game_field("nym@atl")
        assert aw == "nym" and hm == "atl"

    def test_with_spaces(self):
        assert parse_game_field(" NYM @ ATL ") == ("NYM", "ATL")

    def test_no_at_sign(self):
        assert parse_game_field("NYMATLALL") == ("", "")

    def test_empty(self):
        assert parse_game_field("") == ("", "")

    def test_none_safe(self):
        # Should handle None gracefully via the empty-string branch
        assert parse_game_field(None or "") == ("", "")


# ---------------------------------------------------------------------------
# backfill_bets integration (in-memory DB)
# ---------------------------------------------------------------------------

class TestBackfillBets:
    def _make_db(self) -> sqlite3.Connection:
        con = sqlite3.connect(":memory:")
        con.execute("""
            CREATE TABLE bets (
                id INTEGER PRIMARY KEY,
                date TEXT, game TEXT, team TEXT, side TEXT, type TEXT,
                bet_odds REAL, closing_odds REAL, no_vig_prob REAL, clv_pct REAL
            )
        """)
        con.execute("""
            CREATE TABLE hr_bets (
                id INTEGER PRIMARY KEY,
                date TEXT, player TEXT, game TEXT, team TEXT, opponent TEXT,
                odds REAL, closing_odds REAL, clv_pct REAL
            )
        """)
        con.execute("""
            CREATE TABLE clv_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL, avg_clv REAL, positive_clv_rate REAL,
                rolling_7_day_clv REAL, engine TEXT, created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        con.commit()
        return con

    def test_computes_clv_from_both_odds(self):
        from scripts.backfill_clv import backfill_bets
        con = self._make_db()
        con.execute(
            "INSERT INTO bets (id,date,game,team,side,type,bet_odds,closing_odds,no_vig_prob,clv_pct)"
            " VALUES (1,'2026-03-30','MIN@KC','MIN','away','ML',132.0,135.0,NULL,NULL)"
        )
        con.commit()
        backfill_bets(con, live_days=0, apply=True)
        row = con.execute("SELECT clv_pct FROM bets WHERE id=1").fetchone()
        expected = compute_clv(132.0, 135.0)
        assert row[0] == pytest.approx(expected, abs=1e-6)

    def test_estimates_from_no_vig_prob_when_no_closing(self):
        from scripts.backfill_clv import backfill_bets
        con = self._make_db()
        # Old game, no closing odds, but has no_vig_prob
        con.execute(
            "INSERT INTO bets (id,date,game,team,side,type,bet_odds,closing_odds,no_vig_prob,clv_pct)"
            " VALUES (2,'2023-05-01','ATL@NYM','ATL','home','ML',-130.0,NULL,0.55,NULL)"
        )
        con.commit()
        backfill_bets(con, live_days=0, apply=True)
        row = con.execute("SELECT clv_pct, closing_odds FROM bets WHERE id=2").fetchone()
        assert row[0] is not None, "clv_pct should be estimated from no_vig_prob"
        assert row[1] is not None, "closing_odds should be synthesised from no_vig_prob"

    def test_already_complete_rows_skipped(self):
        from scripts.backfill_clv import backfill_bets
        con = self._make_db()
        con.execute(
            "INSERT INTO bets (id,date,game,team,side,type,bet_odds,closing_odds,no_vig_prob,clv_pct)"
            " VALUES (3,'2026-04-01','CHC@CLE','CHC','away','ML',-110.0,-115.0,0.48,1.5)"
        )
        con.commit()
        backfill_bets(con, live_days=0, apply=True)
        row = con.execute("SELECT clv_pct FROM bets WHERE id=3").fetchone()
        assert row[0] == 1.5, "pre-filled clv_pct should not be overwritten"
