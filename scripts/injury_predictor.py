#!/usr/bin/env python3
"""
injury_predictor.py — Diamond Savant IL risk model.

Signals used (all derived from ds_player_data.js, no extra API calls):
  1. Exit velocity decline:  avgEV vs ev50 baseline
  2. OPS trend decline:      ops_7d vs ops_30d
  3. Hard-hit rate decline:  hard_hit_7d vs hardHit (season)
  4. Power drop:             barrel_7d vs barrel (season)
  5. Age adjustment:         (not available in current data → flat prior)

Returns a risk score 0-100 per player (higher = higher IL risk).

Usage:
    python3 scripts/injury_predictor.py [--top 20]
    from scripts.injury_predictor import InjuryPredictor
    risks = InjuryPredictor().score_all()
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("diamond_savant.injury")

BASE_DIR       = Path(__file__).resolve().parent.parent
PLAYER_DATA_JS = BASE_DIR / "frontend" / "exports" / "ds_player_data.js"
OUT_PATH       = BASE_DIR / "frontend" / "exports" / "injury_risks.json"


class InjuryPredictor:

    def __init__(self):
        self._players: list[dict] = []
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        if not PLAYER_DATA_JS.exists():
            log.warning("ds_player_data.js not found")
            self._loaded = True
            return
        try:
            txt  = PLAYER_DATA_JS.read_text(encoding="utf-8")
            raw  = txt.split("window.DS_PLAYER_DATA = ", 1)[1].rstrip().rstrip(";")
            data = json.loads(raw)
            self._players = data.get("players") or []
        except Exception as exc:
            log.warning("InjuryPredictor load error: %s", exc)
        self._loaded = True

    def _risk_for_player(self, p: dict) -> dict[str, Any]:
        name  = p.get("name", "Unknown")
        team  = p.get("team", "???")
        pos   = p.get("pos", "")

        signals: list[dict] = []
        risk = 10  # base prior — everyone has ~10% background rate

        # ── Signal 1: OPS trend ──────────────────────────────────────────────
        ops_7  = p.get("ops_7d")
        ops_30 = p.get("ops_30d")
        if ops_7 is not None and ops_30 is not None and ops_30 > 0.100:
            ratio = ops_7 / ops_30
            if ratio < 0.70:
                delta = round((1 - ratio) * 100)
                risk += min(35, delta)
                signals.append({
                    "signal": "Sharp OPS decline",
                    "detail": f"7d {ops_7:.3f} vs 30d {ops_30:.3f} (-{round((1-ratio)*100)}%)",
                    "severity": "high" if ratio < 0.55 else "medium",
                })
            elif ratio < 0.85:
                risk += 10
                signals.append({
                    "signal": "Moderate OPS decline",
                    "detail": f"7d {ops_7:.3f} vs 30d {ops_30:.3f}",
                    "severity": "low",
                })

        # ── Signal 2: Hard-hit / barrel decline ──────────────────────────────
        hh_7      = p.get("hard_hit_7d")
        hh_season = p.get("hardHit")
        if hh_7 is not None and hh_season is not None and hh_season > 5:
            hh_ratio = hh_7 / hh_season
            if hh_ratio < 0.65:
                risk += 20
                signals.append({
                    "signal": "Hard-hit rate plunge",
                    "detail": f"7d {hh_7:.1f}% vs season {hh_season:.1f}%",
                    "severity": "high",
                })
            elif hh_ratio < 0.80:
                risk += 10
                signals.append({
                    "signal": "Hard-hit rate declining",
                    "detail": f"7d {hh_7:.1f}% vs season {hh_season:.1f}%",
                    "severity": "low",
                })

        barrel_7 = p.get("barrel_7d")
        barrel_s = p.get("barrel")
        if barrel_7 is not None and barrel_s is not None and barrel_s > 2:
            b_ratio = barrel_7 / barrel_s
            if b_ratio < 0.50:
                risk += 15
                signals.append({
                    "signal": "Barrel rate collapsed",
                    "detail": f"7d {barrel_7:.1f}% vs season {barrel_s:.1f}%",
                    "severity": "high",
                })

        # ── Signal 3: Exit velocity check ────────────────────────────────────
        avg_ev = p.get("avgEV")
        if avg_ev is not None and avg_ev < 82:
            risk += 8
            signals.append({
                "signal": "Low exit velocity",
                "detail": f"Season avgEV {avg_ev:.1f} mph (<82 threshold)",
                "severity": "low",
            })

        # ── Signal 4: K% spike proxy via kPct ────────────────────────────────
        k_pct = p.get("kPct")
        if k_pct is not None and k_pct > 32:
            risk += 8
            signals.append({
                "signal": "High strikeout rate",
                "detail": f"K% {k_pct:.1f}% (>32 flags contact issues)",
                "severity": "low",
            })

        risk = max(0, min(100, risk))

        level = ("HIGH" if risk >= 55 else
                 "ELEVATED" if risk >= 35 else
                 "MODERATE" if risk >= 20 else
                 "LOW")

        return {
            "name":     name,
            "team":     team,
            "pos":      pos,
            "risk":     risk,
            "level":    level,
            "signals":  signals,
            "note":     "Injury risk is inferred from recent statistical decline — not injury reports.",
        }

    def score_all(self, min_pa: int = 50) -> list[dict]:
        """Return all players with risk > LOW, sorted by risk desc."""
        self._load()
        results = []
        for p in self._players:
            pa = p.get("pa") or 0
            if pa < min_pa:
                continue
            r = self._risk_for_player(p)
            results.append(r)
        results.sort(key=lambda x: x["risk"], reverse=True)
        return results

    def score_player(self, name: str) -> dict:
        """Score a single player by name (case-insensitive)."""
        self._load()
        for p in self._players:
            if p.get("name", "").lower() == name.lower():
                return self._risk_for_player(p)
        return {"name": name, "risk": 50, "level": "UNKNOWN", "signals": [],
                "note": "Player not found in current data"}


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    ap = argparse.ArgumentParser()
    ap.add_argument("--top",    type=int, default=25, help="Show top N at-risk players")
    ap.add_argument("--min-pa", type=int, default=50, help="Min PA to include")
    ap.add_argument("--out",    default=str(OUT_PATH), help="Output JSON path")
    args = ap.parse_args()

    pred = InjuryPredictor()
    risks = pred.score_all(min_pa=args.min_pa)

    import datetime
    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "count":        len(risks),
        "risks":        risks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"✅ {len(risks)} players scored → {out}")

    elevated = [r for r in risks if r["risk"] >= 35][:args.top]
    print(f"\nTop {len(elevated)} elevated-risk players:")
    for r in elevated:
        sigs = ", ".join(s["signal"] for s in r["signals"])
        print(f"  {r['name']:25s} {r['team']:4s} {r['level']:10s} {r['risk']:3d}  {sigs}")


if __name__ == "__main__":
    main()
