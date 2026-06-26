#!/usr/bin/env python3
"""
confidence_scorer_v2.py — Diamond Savant enhanced 9-factor prop confidence scorer.

Replaces the basic L10/L5 DS Score with a transparent, explainable 0-100 rating:

  Factor                 Weight   Source
  ─────────────────────────────────────────────────────────
  Exit velocity           20%     ds_player_data players.avgEV (position-adjusted)
  Barrel rate             15%     ds_player_data players.barrel
  Recent form (L5)        15%     MLB StatsAPI game log (props_lab)
  Handedness matchup      12%     player.bats × pitcher k9/hr9 vs hand
  Season average          10%     player.avg (or prop-specific stat)
  Trend direction          8%     ops_7d vs ops_30d
  Park factor              8%     storage/config/park_factors.json (season config)
  Pitcher form             7%     pitcher.era / pitcher.fip
  H2H history              5%     season hit-rate vs line (proxy for H2H)
  ─────────────────────────────────────────────────────────
  Total                  100%

Park factors are loaded from storage/config/park_factors.json — update that file
each season without touching this code.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("diamond_savant.confidence_v2")

BASE_DIR       = Path(__file__).resolve().parent.parent
PLAYER_DATA_JS = BASE_DIR / "frontend" / "exports" / "ds_player_data.js"
PARK_CONFIG    = BASE_DIR / "storage" / "config" / "park_factors.json"

# ── Park factors: loaded from config file, fallback to inline defaults ─────────

def _load_park_factors() -> dict[str, float]:
    try:
        if PARK_CONFIG.exists():
            data = json.loads(PARK_CONFIG.read_text(encoding="utf-8"))
            factors = data.get("factors", {})
            if factors:
                return {k.upper(): float(v) for k, v in factors.items()}
    except Exception as exc:
        log.warning("park_factors.json load error: %s — using inline defaults", exc)
    return {
        "COL": 1.35, "CIN": 1.18, "TEX": 1.15, "PHI": 1.12, "BAL": 1.11,
        "NYY": 1.10, "BOS": 1.09, "HOU": 1.08, "MIL": 1.07, "CHC": 1.06,
        "ATL": 1.05, "TOR": 1.04, "CLE": 1.03, "DET": 1.02, "MIN": 1.01,
        "STL": 1.00, "LAA": 1.00, "WSH": 0.99, "KC":  0.98, "NYM": 0.97,
        "ARI": 0.96, "SEA": 0.95, "OAK": 0.94, "SDP": 0.93, "MIA": 0.93,
        "LAD": 0.92, "PIT": 0.91, "TB":  0.90, "CHW": 0.89, "SFG": 0.88,
        "SD": 0.93, "SF": 0.88, "CWS": 0.89, "ATH": 0.94, "WSN": 0.99,
    }


# ── Position-specific EV baselines ─────────────────────────────────────────────
# Power positions (1B/DH/LF/RF/3B) have higher avg EV; adjust thresholds.
# Source: Savant positional splits 2024-26 avg EV
_POS_EV_BASELINE: dict[str, float] = {
    "C":   85.5,   # catchers: lowest avg EV
    "1B":  89.5,   "DH": 89.0,
    "3B":  88.5,   "RF": 88.0,
    "LF":  87.5,   "CF": 87.0,
    "2B":  86.5,   "SS": 86.0,
    "OF":  87.5,   "IF": 87.5,
}
_DEFAULT_EV_BASELINE = 87.5   # league average


# Prop type → which player stat to emphasize for season-avg factor
_STAT_FOR_PROP = {
    "player_hits_over":        "avg",
    "player_home_run_over":    "hrPA",
    "player_total_bases_over": "slg",
    "player_rbi_over":         "rbi_pa",
    "player_strikeouts_over":  "kPct",
    "player_walks_over":       "bbPct",
}


class ConfidenceScorer:
    """Loads ds_player_data.js once and scores props on demand."""

    def __init__(self):
        self._players: dict[str, dict]  = {}
        self._pitchers: dict[str, dict] = {}
        self._park_factors: dict[str, float] = {}
        self._loaded = False

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load(self):
        if self._loaded:
            return
        self._park_factors = _load_park_factors()
        if not PLAYER_DATA_JS.exists():
            log.warning("ds_player_data.js not found — scorer will be data-limited")
            self._loaded = True
            return
        try:
            txt = PLAYER_DATA_JS.read_text(encoding="utf-8")
            raw_json = txt.split("window.DS_PLAYER_DATA = ", 1)[1].rstrip().rstrip(";")
            data = json.loads(raw_json)
            for p in data.get("players", []):
                name = p.get("name", "")
                if name:
                    self._players[name.lower()] = p
            for p in data.get("pitchers", []):
                name = p.get("name", "")
                if name:
                    self._pitchers[name.lower()] = p
            log.info("ConfidenceScorer loaded %d batters, %d pitchers",
                     len(self._players), len(self._pitchers))
        except Exception as exc:
            log.warning("ConfidenceScorer load error: %s", exc)
        self._loaded = True

    def _player(self, name: str) -> dict:
        self._load()
        return self._players.get(name.lower(), {})

    def _pitcher(self, name: str) -> dict:
        self._load()
        return self._pitchers.get(name.lower(), {})

    # ── Individual factor scorers (each returns (score 0-100, label str)) ─────

    def _f_exit_velocity(self, p: dict) -> tuple[float, str]:
        ev  = p.get("avgEV")
        pos = (p.get("pos") or "").upper()
        if ev is None:
            return 50.0, "no data"
        # Position-adjusted baseline: score relative to peers at same position
        baseline = _POS_EV_BASELINE.get(pos, _DEFAULT_EV_BASELINE)
        # 7 mph above baseline = 100, 7 mph below = 0
        score = max(0.0, min(100.0, 50.0 + (ev - baseline) * (50 / 7)))
        label = "elite" if score >= 78 else "above avg" if score >= 58 else "avg" if score >= 42 else "below avg"
        return round(score, 1), f"{ev:.1f} mph ({label} for {pos or 'pos?'})"

    def _f_barrel_rate(self, p: dict) -> tuple[float, str]:
        barrel = p.get("barrel")
        if barrel is None:
            return 50.0, "no data"
        # 10%+ = elite. League avg ~7%.
        # 14% → 100, 0% → 0, 7% → 50
        score = max(0.0, min(100.0, barrel * (100 / 14)))
        label = "elite" if barrel >= 12 else "solid" if barrel >= 8 else "avg" if barrel >= 5 else "low"
        return round(score, 1), f"{barrel:.1f}% ({label})"

    def _f_recent_form(self, l5_rate: float | None) -> tuple[float, str]:
        if l5_rate is None:
            return 50.0, "no data"
        score = l5_rate * 100.0
        label = ("on fire" if l5_rate >= 0.8 else "hot" if l5_rate >= 0.6
                 else "neutral" if l5_rate >= 0.4 else "cold")
        return round(score, 1), f"L5: {round(l5_rate*100)}% ({label})"

    def _f_handedness(self, p: dict, pitcher: dict, prop_type: str) -> tuple[float, str]:
        bats = p.get("bats", "")
        if not pitcher or not bats:
            return 50.0, "no matchup data"

        throws = pitcher.get("throws") or ""
        if not throws:
            return 50.0, "pitcher hand unknown"

        if prop_type in ("player_hits_over", "player_total_bases_over"):
            k9 = (pitcher.get("k9_vs_lhb") if bats in ("L", "S") else pitcher.get("k9_vs_rhb")) \
                 or pitcher.get("k9", 9.0)
            # Lower pitcher K rate vs this handedness = batter advantage
            score = max(0.0, min(100.0, 100 - (k9 - 5) * (100 / 11)))
            label = f"pitcher k9={k9:.1f} vs {bats}HB"
        elif prop_type == "player_home_run_over":
            hr9 = (pitcher.get("hr9_vs_lhb") if bats in ("L", "S") else pitcher.get("hr9_vs_rhb")) \
                  or pitcher.get("hr9", 1.2)
            score = max(0.0, min(100.0, (hr9 / 2.0) * 100))
            label = f"pitcher hr9={hr9:.2f} vs {bats}HB"
        else:
            return 50.0, f"{bats} vs {throws}"

        return round(score, 1), label

    def _f_season_avg(self, p: dict, prop_type: str) -> tuple[float, str]:
        stat_key = _STAT_FOR_PROP.get(prop_type, "avg")
        val = p.get(stat_key) if p.get(stat_key) is not None else p.get("avg")
        if val is None:
            return 50.0, "no data"

        if prop_type == "player_hits_over":
            score = max(0.0, min(100.0, (val - 0.200) * (100 / 0.140)))
            label = f"BA {val:.3f}"
        elif prop_type == "player_home_run_over":
            score = max(0.0, min(100.0, (val - 0.01) * (100 / 0.065)))
            label = f"HR/PA {val:.3f}"
        elif prop_type == "player_total_bases_over":
            score = max(0.0, min(100.0, (val - 0.300) * (100 / 0.350)))
            label = f"SLG {val:.3f}"
        elif prop_type == "player_rbi_over":
            score = max(0.0, min(100.0, val * 400))
            label = f"RBI/PA {val:.3f}"
        elif prop_type == "player_strikeouts_over":
            score = max(0.0, min(100.0, (val - 10) * (100 / 20)))
            label = f"K% {val:.1f}"
        else:
            score = max(0.0, min(100.0, (val - 0.200) * (100 / 0.140)))
            label = f"{stat_key} {val}"

        return round(score, 1), label

    def _f_trend(self, p: dict) -> tuple[float, str]:
        ops_7  = p.get("ops_7d")
        ops_30 = p.get("ops_30d")
        if ops_7 is None or ops_30 is None:
            return 50.0, "no trend data"
        ratio = ops_7 / max(ops_30, 0.001)
        if ratio >= 1.15:   return 85.0, f"heating up (7d {ops_7:.3f} vs 30d {ops_30:.3f})"
        elif ratio >= 1.05: return 65.0, f"slightly hot ({ops_7:.3f} vs {ops_30:.3f})"
        elif ratio >= 0.95: return 50.0, f"stable ({ops_7:.3f} vs {ops_30:.3f})"
        elif ratio >= 0.85: return 35.0, f"slightly cold ({ops_7:.3f} vs {ops_30:.3f})"
        else:               return 15.0, f"cold streak (7d {ops_7:.3f} vs 30d {ops_30:.3f})"

    def _f_park_factor(self, home_team: str, prop_type: str) -> tuple[float, str]:
        self._load()
        pf = self._park_factors.get((home_team or "").upper(), 1.0)
        if prop_type not in ("player_home_run_over", "player_total_bases_over"):
            pf = 1.0 + (pf - 1.0) * 0.4
        score = max(0.0, min(100.0, (pf - 0.70) * (100 / 0.75)))
        label = f"park={pf:.2f} ({'hitter-friendly' if pf > 1.05 else 'pitcher-friendly' if pf < 0.95 else 'neutral'})"
        return round(score, 1), label

    def _f_pitcher_form(self, pitcher: dict) -> tuple[float, str]:
        fip = pitcher.get("fip")
        era = pitcher.get("era")
        val = fip if fip and fip > 0 else era
        if val is None:
            return 50.0, "no pitcher data"
        # Cap extreme outliers (injured pitchers with tiny samples)
        val = min(val, 9.0)
        score = max(0.0, min(100.0, (val - 1.5) * (100 / 3.5)))
        metric = "FIP" if fip and fip > 0 else "ERA"
        label = f"{metric}={val:.2f} ({'weak' if val > 4.5 else 'avg' if val > 3.5 else 'strong'})"
        return round(score, 1), label

    def _f_h2h(self, recent_vals: list[float], line: float) -> tuple[float, str]:
        if not recent_vals or len(recent_vals) < 3:
            return 50.0, "insufficient data"
        rate = sum(1 for v in recent_vals if v > line) / len(recent_vals)
        score = rate * 100.0
        label = f"{round(rate*100)}% in {len(recent_vals)} games"
        return round(score, 1), label

    # ── Main scoring method ───────────────────────────────────────────────────

    def score(
        self,
        player_name: str,
        prop_type: str,
        line: float = 0.5,
        pitcher_name: str | None = None,
        home_team: str | None = None,
        l5_rate: float | None = None,
        l10_rate: float | None = None,
        recent_vals: list[float] | None = None,
    ) -> dict[str, Any]:
        """
        Returns dict with:
          ds_score_v2     int 0-100
          breakdown       list of {factor, weight, raw_score, label, direction}
          data_coverage   int 0-9 (factors with real vs default data)
          recommendation  str
          signals         str
          concerns        list[str]
        """
        p       = self._player(player_name)
        pitcher = self._pitcher(pitcher_name) if pitcher_name else {}

        ev_s,   ev_l   = self._f_exit_velocity(p)
        bar_s,  bar_l  = self._f_barrel_rate(p)
        rec_s,  rec_l  = self._f_recent_form(l5_rate)
        hand_s, hand_l = self._f_handedness(p, pitcher, prop_type)
        sea_s,  sea_l  = self._f_season_avg(p, prop_type)
        trd_s,  trd_l  = self._f_trend(p)
        park_s, park_l = self._f_park_factor(home_team or "", prop_type)
        pit_s,  pit_l  = self._f_pitcher_form(pitcher)
        h2h_s,  h2h_l  = self._f_h2h(recent_vals or [], line)

        weights = [
            ("Exit Velocity",  0.20, ev_s,   ev_l,   p.get("avgEV") is not None),
            ("Barrel Rate",    0.15, bar_s,  bar_l,  p.get("barrel") is not None),
            ("Recent Form",    0.15, rec_s,  rec_l,  l5_rate is not None),
            ("Matchup",        0.12, hand_s, hand_l, bool(pitcher) and hand_l != "no matchup data"),
            ("Season Average", 0.10, sea_s,  sea_l,  bool(p)),
            ("Trend",          0.08, trd_s,  trd_l,  p.get("ops_7d") is not None),
            ("Park Factor",    0.08, park_s, park_l, bool(home_team)),
            ("Pitcher Form",   0.07, pit_s,  pit_l,  bool(pitcher)),
            ("H2H History",    0.05, h2h_s,  h2h_l,  bool(recent_vals)),
        ]

        composite    = sum(w * s for _, w, s, _, _ in weights)
        ds_score     = max(0, min(100, round(composite)))
        data_coverage = sum(1 for *_, has_data in weights if has_data)

        breakdown = [
            {
                "factor":    name,
                "weight":    round(w * 100),
                "raw_score": s,
                "label":     label,
                "direction": "▲" if s > 57 else "▼" if s < 43 else "→",
                "has_data":  has_data,
            }
            for name, w, s, label, has_data in weights
        ]

        scores = [s for _, _, s, _, _ in weights]
        above  = sum(1 for s in scores if s > 60)
        below  = sum(1 for s in scores if s < 40)
        if above >= 6:   signals = "all agree"
        elif below >= 6: signals = "all agree (bearish)"
        elif above >= 4 and below <= 2: signals = "mostly aligned"
        elif below >= 4 and above <= 2: signals = "mostly bearish"
        else:            signals = "mixed"

        # Concerns — moderate thresholds (not just extreme cases)
        concerns: list[str] = []
        if ev_s  < 42 and p.get("avgEV") is not None:  concerns.append("below-avg exit velocity")
        if bar_s < 40 and p.get("barrel") is not None: concerns.append("weak barrel rate")
        if trd_s < 35: concerns.append("on a cold streak")
        if pit_s < 28 and pitcher: concerns.append("facing an elite pitcher")
        if rec_s < 35 and l5_rate is not None: concerns.append("poor recent form (L5)")
        if hand_s < 38 and hand_l not in ("no matchup data", "pitcher hand unknown"):
            concerns.append("tough handedness matchup")

        if ds_score >= 75:   recommendation = "Strong lean OVER"
        elif ds_score >= 62: recommendation = "Slight lean OVER"
        elif ds_score >= 45: recommendation = "Neutral / skip"
        elif ds_score >= 32: recommendation = "Slight lean UNDER"
        else:                recommendation = "Lean UNDER"

        return {
            "ds_score_v2":    ds_score,
            "breakdown":      breakdown,
            "data_coverage":  data_coverage,   # X of 9 factors have real data
            "recommendation": recommendation,
            "signals":        signals,
            "concerns":       concerns,
            "player":         player_name,
            "pitcher":        pitcher_name,
            "prop_type":      prop_type,
            "line":           line,
        }


_scorer: ConfidenceScorer | None = None

def get_scorer() -> ConfidenceScorer:
    global _scorer
    if _scorer is None:
        _scorer = ConfidenceScorer()
    return _scorer


def score_prop(
    player_name: str,
    prop_type: str,
    line: float = 0.5,
    pitcher_name: str | None = None,
    home_team: str | None = None,
    l5_rate: float | None = None,
    l10_rate: float | None = None,
    recent_vals: list[float] | None = None,
) -> dict[str, Any]:
    return get_scorer().score(
        player_name, prop_type, line,
        pitcher_name=pitcher_name,
        home_team=home_team,
        l5_rate=l5_rate,
        l10_rate=l10_rate,
        recent_vals=recent_vals,
    )
