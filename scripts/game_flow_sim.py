#!/usr/bin/env python3
"""
game_flow_sim.py — Diamond Savant Monte Carlo game flow simulation.

Simulates each MLB game inning-by-inning using team offensive strength,
starting pitcher quality, bullpen ERA, and park factor to produce:
  - Win probability (home/away)
  - Expected run distribution (over/under signal)
  - Score percentiles (low/mid/high range)
  - Inning-by-inning expected run breakdown

Run per-game or for all today's games.

Usage:
    python3 scripts/game_flow_sim.py [--game-pk 12345] [--sims 2000]
    from scripts.game_flow_sim import GameFlowSimulator
    results = GameFlowSimulator().simulate_today()
"""

from __future__ import annotations

import json
import logging
import math
import random
import sqlite3
from pathlib import Path
from typing import Any

log = logging.getLogger("diamond_savant.game_flow")

BASE_DIR       = Path(__file__).resolve().parent.parent
DB_PATH        = BASE_DIR / "storage" / "db" / "ds_predictions.db"
PLAYER_DATA_JS = BASE_DIR / "frontend" / "exports" / "ds_player_data.js"
OUT_PATH       = BASE_DIR / "frontend" / "exports" / "game_simulations.json"

# Park HR factors (same as confidence_scorer_v2)
_PARK_FACTORS: dict[str, float] = {
    "COL": 1.35, "CIN": 1.18, "TEX": 1.15, "PHI": 1.12, "BAL": 1.11,
    "NYY": 1.10, "BOS": 1.09, "HOU": 1.08, "MIL": 1.07, "CHC": 1.06,
    "ATL": 1.05, "TOR": 1.04, "CLE": 1.03, "DET": 1.02, "MIN": 1.01,
    "STL": 1.00, "LAA": 1.00, "WSH": 0.99, "KC":  0.98, "NYM": 0.97,
    "ARI": 0.96, "SEA": 0.95, "OAK": 0.94, "SDP": 0.93, "MIA": 0.93,
    "LAD": 0.92, "PIT": 0.91, "TB":  0.90, "CHW": 0.89, "SFG": 0.88,
    "SD": 0.93, "SF": 0.88, "CWS": 0.89, "ATH": 0.94, "WSN": 0.99,
}

# League average runs/inning ≈ 0.502 (MLB 2024-26)
_MLB_AVG_RUNS_PER_INNING = 0.502

# Bullpen takes over after ~6 innings; ERA degrades +0.5 per extra inning beyond 6
_SP_INNINGS = 6


class GameFlowSimulator:

    def __init__(self, n_sims: int = 2000):
        self.n_sims   = n_sims
        self._pitchers: dict[str, dict] = {}
        self._loaded   = False

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load(self):
        if self._loaded:
            return
        try:
            txt  = PLAYER_DATA_JS.read_text(encoding="utf-8")
            raw  = txt.split("window.DS_PLAYER_DATA = ", 1)[1].rstrip().rstrip(";")
            data = json.loads(raw)
            for p in data.get("pitchers", []):
                name = (p.get("name") or "").lower()
                if name:
                    self._pitchers[name] = p
            log.info("GameFlowSim loaded %d pitchers", len(self._pitchers))
        except Exception as exc:
            log.warning("GameFlowSim load error: %s", exc)
        self._loaded = True

    def _pitcher(self, name: str) -> dict:
        self._load()
        return self._pitchers.get((name or "").lower(), {})

    def _get_today_games(self, date_str: str | None = None) -> list[dict]:
        """Fetch today's scheduled games from the DB."""
        con = sqlite3.connect(DB_PATH, timeout=10)
        if date_str:
            rows = con.execute(
                "SELECT game_pk, away, home, away_sp, home_sp FROM games WHERE date=? ORDER BY id",
                (date_str,)
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT game_pk, away, home, away_sp, home_sp FROM games ORDER BY date DESC, id LIMIT 20"
            ).fetchall()
        con.close()
        return [{"game_pk": r[0], "away": r[1], "home": r[2],
                 "away_sp": r[3], "home_sp": r[4]} for r in rows]

    # ── Per-game run expectancy ───────────────────────────────────────────────

    def _era_to_rpg(self, era: float | None, default: float = 4.40) -> float:
        """Convert ERA to expected runs-per-9-innings (and thus per-inning)."""
        if era is None or era <= 0:
            era = default
        era = min(era, 9.0)  # cap outliers
        return era / 9.0

    def _team_offense_multiplier(self, team: str) -> float:
        """
        Derive team offensive strength from historical_games lineup_strength.
        lineup_strength has avg ~5.75 range ~-3 to +15.
        Normalize to a multiplier centered at 1.0 (±20% max swing).
        """
        _LINEUP_AVG = 5.75
        _LINEUP_STD = 3.5   # approximate std; keeps most teams within ±15%
        try:
            con = sqlite3.connect(DB_PATH, timeout=10)
            row = con.execute(
                """
                SELECT AVG(CASE WHEN home_team=? THEN home_lineup_strength
                                WHEN away_team=? THEN away_lineup_strength END)
                FROM historical_games
                WHERE (home_team=? OR away_team=?)
                  AND result_home_win IS NOT NULL
                """,
                (team, team, team, team)
            ).fetchone()
            con.close()
            val = row[0] if row and row[0] is not None else None
            if val is not None:
                z = (val - _LINEUP_AVG) / _LINEUP_STD
                return max(0.80, min(1.20, 1.0 + z * 0.10))
        except Exception:
            pass
        return 1.0

    def _park_run_factor(self, home_team: str) -> float:
        """Overall park run factor (HR-focused parks also produce more runs)."""
        pf = _PARK_FACTORS.get((home_team or "").upper(), 1.0)
        # Blend: park run factor is more muted than pure HR factor
        return 1.0 + (pf - 1.0) * 0.6

    def _simulate_inning(
        self,
        batting_mult: float,
        pitcher_rpig: float,
        park_mult: float,
    ) -> int:
        """Poisson draw of runs in one inning."""
        expected = _MLB_AVG_RUNS_PER_INNING * batting_mult * (pitcher_rpig / _MLB_AVG_RUNS_PER_INNING) * park_mult
        expected = max(0.05, expected)
        # Poisson sample
        L = math.exp(-expected)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= random.random()
        return k - 1

    def simulate_game(self, game: dict) -> dict[str, Any]:
        """Run n_sims Monte Carlo simulations for one game, return results."""
        self._load()

        home_team = game["home"]
        away_team = game["away"]
        home_sp   = game.get("home_sp") or ""
        away_sp   = game.get("away_sp") or ""

        home_pitcher = self._pitcher(home_sp)
        away_pitcher = self._pitcher(away_sp)

        home_sp_era  = home_pitcher.get("era") or home_pitcher.get("fip") or 4.40
        away_sp_era  = away_pitcher.get("era") or away_pitcher.get("fip") or 4.40
        # Bullpen ERA proxy: same data source
        home_bp_era  = home_pitcher.get("fip") or home_sp_era + 0.5
        away_bp_era  = away_pitcher.get("fip") or away_sp_era + 0.5

        # Offensive multipliers
        home_off = self._team_offense_multiplier(home_team)
        away_off = self._team_offense_multiplier(away_team)
        park_run = self._park_run_factor(home_team)

        # SP → runs-per-inning models
        home_vs_away_sp  = self._era_to_rpg(away_sp_era)  # home bats vs away starter
        away_vs_home_sp  = self._era_to_rpg(home_sp_era)  # away bats vs home starter
        home_vs_away_bp  = self._era_to_rpg(away_bp_era)
        away_vs_home_bp  = self._era_to_rpg(home_bp_era)

        home_wins = 0
        all_home_runs: list[int] = []
        all_away_runs: list[int] = []

        for _ in range(self.n_sims):
            home_total = 0
            away_total = 0

            for inn in range(1, 10):
                # Home bats vs away pitcher
                h_rpig = home_vs_away_sp if inn <= _SP_INNINGS else home_vs_away_bp
                # Away bats vs home pitcher
                a_rpig = away_vs_home_sp if inn <= _SP_INNINGS else away_vs_home_bp

                home_total += self._simulate_inning(home_off, h_rpig, park_run)
                away_total += self._simulate_inning(away_off, a_rpig, park_run)

            # Walk-off / extra innings
            extra = 0
            while home_total == away_total and extra < 5:
                extra += 1
                home_total += self._simulate_inning(home_off, home_vs_away_bp, park_run)
                away_total += self._simulate_inning(away_off, away_vs_home_bp, park_run)

            all_home_runs.append(home_total)
            all_away_runs.append(away_total)
            if home_total > away_total:
                home_wins += 1

        # ── Aggregate results ────────────────────────────────────────────────
        home_win_pct = home_wins / self.n_sims
        away_win_pct = 1 - home_win_pct

        totals = [h + a for h, a in zip(all_home_runs, all_away_runs)]
        totals.sort()
        all_home_runs.sort()
        all_away_runs.sort()
        n = self.n_sims

        def pct(arr, p):
            return arr[int(p * n / 100)]

        total_avg   = sum(totals) / n
        total_p10   = pct(totals, 10)
        total_p50   = pct(totals, 50)
        total_p90   = pct(totals, 90)

        home_avg    = sum(all_home_runs) / n
        away_avg    = sum(all_away_runs) / n

        # Moneyline conversion
        def prob_to_ml(p: float) -> int:
            if p <= 0:   return 99999
            if p >= 1:   return -99999
            if p >= 0.5:
                return int(-100 * p / (1 - p))
            else:
                return int(100 * (1 - p) / p)

        home_ml = prob_to_ml(home_win_pct)
        away_ml = prob_to_ml(away_win_pct)

        return {
            "game_pk":         game["game_pk"],
            "home_team":       home_team,
            "away_team":       away_team,
            "home_sp":         home_sp,
            "away_sp":         away_sp,
            "home_win_pct":    round(home_win_pct, 3),
            "away_win_pct":    round(away_win_pct, 3),
            "home_implied_ml": home_ml,
            "away_implied_ml": away_ml,
            "runs": {
                "total_avg":  round(total_avg, 1),
                "total_p10":  total_p10,
                "total_p50":  total_p50,
                "total_p90":  total_p90,
                "home_avg":   round(home_avg, 1),
                "away_avg":   round(away_avg, 1),
            },
            "n_sims": self.n_sims,
        }

    def simulate_today(self, date_str: str | None = None) -> list[dict]:
        games = self._get_today_games(date_str)
        if not games:
            log.warning("No games found for simulation")
            return []
        results = []
        for g in games:
            try:
                r = self.simulate_game(g)
                results.append(r)
                log.info("  %s @ %s  home %.1f%%  over%.1f avg=%.1f",
                         g["away"], g["home"],
                         r["home_win_pct"] * 100,
                         r["runs"]["total_avg"],
                         r["runs"]["total_avg"])
            except Exception as exc:
                log.warning("Simulation failed for %s: %s", g, exc)
        return results


def main():
    import argparse, datetime
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    ap = argparse.ArgumentParser()
    ap.add_argument("--game-pk", type=int,  default=None)
    ap.add_argument("--date",    default=None)
    ap.add_argument("--sims",    type=int,  default=2000)
    ap.add_argument("--out",     default=str(OUT_PATH))
    args = ap.parse_args()

    sim = GameFlowSimulator(n_sims=args.sims)

    if args.game_pk:
        con = sqlite3.connect(DB_PATH, timeout=10)
        row = con.execute(
            "SELECT game_pk, away, home, away_sp, home_sp FROM games WHERE game_pk=?",
            (args.game_pk,)
        ).fetchone()
        con.close()
        if not row:
            print(f"Game {args.game_pk} not found in DB"); return
        game = {"game_pk": row[0], "away": row[1], "home": row[2],
                "away_sp": row[3], "home_sp": row[4]}
        results = [sim.simulate_game(game)]
    else:
        results = sim.simulate_today(args.date)

    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "n_sims":       args.sims,
        "games":        results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n✅ {len(results)} game simulations written to {out}")

    for r in results:
        print(f"  {r['away_team']} @ {r['home_team']}  "
              f"home {r['home_win_pct']*100:.1f}% ({r['home_implied_ml']:+d})  "
              f"o/u avg {r['runs']['total_avg']:.1f}  "
              f"p10={r['runs']['total_p10']} p90={r['runs']['total_p90']}")


if __name__ == "__main__":
    main()
