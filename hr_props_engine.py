#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import math
import pickle
try:
    import joblib as _joblib
except ImportError:
    _joblib = None  # type: ignore
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from odds_ingest import (
    DEFAULT_MARKET_SPREAD_THRESHOLD,
    collect_normalized_odds,
    filter_valid_bettable_props,
    is_valid_bettable_prop,
    normalize_player_name,
    scan_hr_prop_market,
)
from features import HR_PROP_FEATURE_COLUMNS, coerce_feature_row
from paths import HR_PROP_ODDS_PATH


HR_ENGINE_NAME = "hr_props_engine_v1"
DEFAULT_HR_ODDS_PATH = HR_PROP_ODDS_PATH
HR_PROP_MODEL_PATH = Path(__file__).resolve().parent / "hr_prop_model.pkl"
MIN_REPUTABLE_BOOK_COUNT = 1
logger = logging.getLogger("diamond_savant.hr_props_engine")

VENUE_HR_FACTORS = {
    "Yankee Stadium": 1.18,
    "Great American Ball Park": 1.17,
    "Citizens Bank Park": 1.12,
    "Dodger Stadium": 1.05,
    "Coors Field": 1.28,
    "Camden Yards": 1.02,
    "Oriole Park at Camden Yards": 1.02,
    "Rogers Centre": 1.06,
    "loanDepot park": 0.92,
    "T-Mobile Park": 0.93,
    "Petco Park": 0.90,
    "Wrigley Field": 1.03,
    "Minute Maid Park": 1.08,
    "Daikin Park": 1.08,
    "Truist Park": 1.07,
}

TEAM_ALIASES = {
    "WSH": "WSN",
    "WAS": "WSN",
    "CWS": "CHW",
    "CHI": "CHW",
    "SDP": "SD",
    "SFG": "SF",
    "KCR": "KC",
    "TBR": "TB",
}


def safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "n/a", "na", "--", "-"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def normalize_team_code(value: Any) -> str:
    team = str(value or "").strip().upper()
    return TEAM_ALIASES.get(team, team)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def american_to_implied(odds: float | int | None) -> float | None:
    n = safe_float(odds)
    if n is None or n == 0:
        return None
    if n > 0:
        return 100.0 / (n + 100.0)
    return abs(n) / (abs(n) + 100.0)


def american_to_decimal(odds: float | int | None) -> float | None:
    n = safe_float(odds)
    if n is None or n == 0:
        return None
    if n > 0:
        return 1.0 + n / 100.0
    return 1.0 + 100.0 / abs(n)


def expected_value(probability: float, odds: float | int | None) -> float | None:
    dec = american_to_decimal(odds)
    if dec is None:
        return None
    return (probability * dec) - 1.0


def fractional_kelly(probability: float, odds: float | int | None, fraction: float) -> float:
    dec = american_to_decimal(odds)
    if dec is None or dec <= 1:
        return 0.0
    b = dec - 1.0
    q = 1.0 - probability
    raw = ((b * probability) - q) / b
    if raw <= 0:
        return 0.0
    return raw * fraction


def profit_for_stake(stake: float, odds: float | int | None, won: bool) -> float:
    n = safe_float(odds)
    if stake <= 0 or n is None:
        return 0.0
    if not won:
        return -stake
    if n > 0:
        return stake * n / 100.0
    return stake * 100.0 / abs(n)


def bucket_for_prob(probability: float, width: float = 0.05) -> str:
    low = math.floor(probability / width) * width
    high = min(1.0, low + width)
    return f"{low:.2f}-{high:.2f}"


def _load_pkl(path: Path) -> Any:
    if _joblib is not None:
        try:
            return _joblib.load(str(path))
        except Exception:
            pass
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_hr_prop_model(path: Path = HR_PROP_MODEL_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        artifact = _load_pkl(path)
        if isinstance(artifact, dict) and artifact.get("model") is not None:
            return artifact
    except Exception:
        return None
    return None


def predict_hr_prop_probability(features: dict[str, Any], fallback_prob: float, artifact: dict[str, Any] | None) -> float:
    if not artifact:
        return fallback_prob
    try:
        feature_names = artifact.get("feature_names") or HR_PROP_FEATURE_COLUMNS
        row = coerce_feature_row(features, feature_names)
        vector = [[row[name] for name in feature_names]]
        raw_prob = float(artifact["model"].predict_proba(vector)[0][1])
        calibrator = artifact.get("calibrator")
        if calibrator is not None:
            raw_prob = float(calibrator.predict([raw_prob])[0])
        return clamp(raw_prob, 0.01, 0.50)
    except Exception:
        return fallback_prob


def load_hr_market(sources: list[Any] | None = None) -> list[dict[str, Any]]:
    odds_inputs = [source for source in (sources or [DEFAULT_HR_ODDS_PATH]) if source]
    market = filter_valid_bettable_props(collect_normalized_odds(odds_inputs), context="load_hr_market")
    normalized = []
    for row in market:
        player = str(row.get("player") or "").strip()
        if not player:
            continue
        if not is_valid_bettable_prop(row):
            continue
        normalized.append({
            "player": player,
            "player_key": normalize_player_name(player),
            "team": str(row.get("team") or "").strip(),
            "opponent": str(row.get("opponent") or "").strip(),
            "game_pk": row.get("game_pk"),
            "prop_type": str(row.get("prop_type") or "player_home_run_over").strip(),
            "line": safe_float(row.get("line"), 0.5),
            "odds": int(round(safe_float(row.get("odds"), 0.0) or 0.0)),
            "book": str(row.get("sportsbook") or "").strip(),
            "sportsbook": str(row.get("sportsbook") or "").strip(),
            "timestamp": row.get("timestamp"),
            "source": row.get("source"),
        })
    return normalized


def group_props_by_player(market: list[dict[str, Any]]) -> dict[tuple[str, int | None], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for row in market:
        grouped[(str(row.get("player_key") or ""), row.get("game_pk"))].append(row)
    return grouped


def get_best_line(player_props: list[dict[str, Any]]) -> dict[str, Any]:
    if not player_props:
        return {"best_odds": None, "best_book": None}
    best = max(player_props, key=lambda item: safe_float(item.get("odds"), -999999.0) or -999999.0)
    return {
        "best_odds": int(round(safe_float(best.get("odds"), 0.0) or 0.0)),
        "best_book": best.get("book") or best.get("sportsbook"),
    }


def detect_disagreement(
    player_props: list[dict[str, Any]],
    threshold: float = DEFAULT_MARKET_SPREAD_THRESHOLD,
) -> dict[str, Any]:
    odds = [safe_float(prop.get("odds")) for prop in player_props]
    odds_values = [float(value) for value in odds if value is not None]
    if not odds_values:
        return {"disagreement": False, "range": 0}
    spread = max(odds_values) - min(odds_values)
    return {
        "disagreement": spread >= threshold,
        "range": int(round(spread)),
    }


def build_hr_market_view(
    sources: list[Any] | None = None,
    threshold: float = DEFAULT_MARKET_SPREAD_THRESHOLD,
) -> list[dict[str, Any]]:
    market = load_hr_market(sources)
    grouped = group_props_by_player(market)
    market_view = []
    for (_, game_pk), props in grouped.items():
        if not props:
            continue
        best = get_best_line(props)
        disagreement = detect_disagreement(props, threshold=threshold)
        odds_values = [safe_float(prop.get("odds")) for prop in props if safe_float(prop.get("odds")) is not None]
        base = props[0]
        market_view.append({
            "player": base.get("player"),
            "team": base.get("team"),
            "opponent": base.get("opponent"),
            "game_pk": game_pk,
            "prop_type": base.get("prop_type") or "player_home_run_over",
            "line": safe_float(base.get("line"), 0.5),
            "best_odds": best["best_odds"],
            "best_book": best["best_book"],
            "books": [
                {
                    "book": prop.get("book") or prop.get("sportsbook"),
                    "prop_type": prop.get("prop_type") or "player_home_run_over",
                    "line": safe_float(prop.get("line"), 0.5),
                    "odds": int(round(safe_float(prop.get("odds"), 0.0) or 0.0)),
                }
                for prop in props
            ],
            "disagreement": disagreement["disagreement"],
            "range": disagreement["range"],
            "min_odds": int(round(min(odds_values))) if odds_values else None,
            "max_odds": int(round(max(odds_values))) if odds_values else None,
            "avg_odds": round(sum(odds_values) / len(odds_values), 2) if odds_values else None,
            "books_checked": len(props),
        })
    market_view.sort(key=lambda item: (item.get("player") or "", str(item.get("game_pk") or "")))
    return market_view


def ensure_schema(connection: sqlite3.Connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hr_bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player TEXT NOT NULL,
            team TEXT,
            opponent TEXT,
            game_pk INTEGER,
            game TEXT,
            pitcher TEXT,
            odds REAL,
            sportsbook TEXT,
            implied_prob REAL,
            raw_prob REAL,
            model_prob REAL,
            edge REAL,
            stake REAL,
            stake_pct REAL,
            result TEXT,
            payout REAL,
            roi REAL,
            date TEXT NOT NULL,
            rank INTEGER,
            selected INTEGER DEFAULT 0,
            settled INTEGER DEFAULT 0,
            park_factor REAL,
            avg_odds REAL,
            worst_odds REAL,
            market_spread REAL,
            edge_vs_best REAL,
            edge_vs_avg REAL,
            edge_vs_worst REAL,
            is_disagreement_opportunity INTEGER DEFAULT 0,
            is_outlier_value INTEGER DEFAULT 0,
            detail TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            engine TEXT,
            UNIQUE(date, player, game_pk, engine)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hr_model_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prob_bucket TEXT,
            expected_rate REAL,
            actual_rate REAL,
            sample_size INTEGER,
            roi REAL,
            created_at TEXT DEFAULT (datetime('now')),
            engine TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hr_market_odds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player TEXT NOT NULL,
            team TEXT,
            opponent TEXT,
            game_pk INTEGER,
            sportsbook TEXT,
            odds REAL,
            timestamp TEXT,
            source TEXT,
            date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hr_market_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player TEXT NOT NULL,
            team TEXT,
            opponent TEXT,
            game_pk INTEGER,
            book TEXT,
            odds INTEGER,
            timestamp TEXT,
            source TEXT,
            date TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    add_columns_if_missing(connection, "hr_bets", {
        "avg_odds": "REAL",
        "worst_odds": "REAL",
        "market_spread": "REAL",
        "edge_vs_best": "REAL",
        "edge_vs_avg": "REAL",
        "edge_vs_worst": "REAL",
        "is_disagreement_opportunity": "INTEGER DEFAULT 0",
        "is_outlier_value": "INTEGER DEFAULT 0",
    })
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_bets_date ON hr_bets(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_bets_player ON hr_bets(player)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_model_perf_bucket ON hr_model_performance(prob_bucket)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_market_odds_date ON hr_market_odds(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_market_odds_player ON hr_market_odds(player)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_market_snapshots_date ON hr_market_snapshots(date)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_hr_market_snapshots_player ON hr_market_snapshots(player)")
    connection.commit()


def add_columns_if_missing(connection: sqlite3.Connection, table: str, columns: dict[str, str]):
    existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    for name, sql_type in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def build_indexes(data: dict[str, Any]) -> dict[str, Any]:
    players = data.get("players") or []
    pitchers = data.get("pitchers") or []
    teams = data.get("teams") or {}

    players_by_name = {}
    players_by_team = defaultdict(list)
    pitchers_by_name = {}
    for player in players:
        name = str(player.get("name") or "").strip()
        if name:
            players_by_name[name.lower()] = player
        team = normalize_team_code(player.get("team"))
        if team:
            players_by_team[team].append(player)

    for pitcher in pitchers:
        name = str(pitcher.get("name") or "").strip()
        if name:
            pitchers_by_name[name.lower()] = pitcher

    return {
        "players_by_name": players_by_name,
        "players_by_team": players_by_team,
        "pitchers_by_name": pitchers_by_name,
        "teams": teams,
    }


def norm(value: float | None, low: float, high: float, default: float) -> float:
    current = safe_float(value, default) or default
    if high == low:
        return 0.5
    return clamp((current - low) / (high - low), 0.0, 1.0)


def ops_windows(player: dict[str, Any]) -> dict[str, float]:
    season_ops = safe_float(player.get("ops25"), safe_float(player.get("ops"), 0.720)) or 0.720
    ops7 = safe_float(
        player.get("ops7"),
        safe_float(player.get("rollingOPS"), safe_float(player.get("recentOps7"), season_ops)),
    ) or season_ops
    ops15 = safe_float(
        player.get("ops15"),
        safe_float(player.get("rollingOPS15"), (ops7 * 0.65) + (season_ops * 0.35)),
    ) or ((ops7 * 0.65) + (season_ops * 0.35))
    ops30 = safe_float(player.get("ops30"), season_ops) or season_ops
    weighted = (ops7 * 0.50) + (ops15 * 0.30) + (season_ops * 0.20)
    return {
        "season_ops": season_ops,
        "ops7": ops7,
        "ops15": ops15,
        "ops30": ops30,
        "weighted_ops": weighted,
    }


def ops_trend(player: dict[str, Any]) -> dict[str, Any]:
    windows = ops_windows(player)
    trend_15_to_7 = windows["ops7"] - windows["ops15"]
    trend_30_to_15 = windows["ops15"] - windows["ops30"]
    accelerating = trend_15_to_7 > trend_30_to_15 and trend_15_to_7 > 0
    market_edge = 0.03 if accelerating else 0.0
    return {
        **windows,
        "trend_15_to_7": round(trend_15_to_7, 4),
        "trend_30_to_15": round(trend_30_to_15, 4),
        "accelerating": accelerating,
        "market_edge": market_edge,
        "ops_percentile": round(clamp((windows["weighted_ops"] - 0.650) / 0.350, 0.0, 1.0), 4),
    }


def platoon_adjusted_ops(player: dict[str, Any], pitcher_hand: str | None) -> dict[str, Any]:
    analysis = ops_trend(player)
    hand = (pitcher_hand or "").upper()
    split_ops = None
    if hand == "L":
        split_ops = safe_float(player.get("opsVsLHP"), safe_float(player.get("ops_vs_lhp")))
    elif hand == "R":
        split_ops = safe_float(player.get("opsVsRHP"), safe_float(player.get("ops_vs_rhp")))
    if split_ops is None:
        split_ops = analysis["weighted_ops"]

    batter_hand = str(player.get("bats") or "").upper()
    platoon_bonus = 0.0
    if batter_hand == "L" and hand == "R":
        platoon_bonus = 0.12
    elif batter_hand == "R" and hand == "L":
        platoon_bonus = 0.08
    elif batter_hand in {"L", "R"} and hand in {"L", "R"} and batter_hand == hand:
        platoon_bonus = -0.05

    adjusted_ops = split_ops * (1.0 + platoon_bonus)
    ops_score = clamp((adjusted_ops - 0.650) / 0.350, 0.0, 1.0)
    return {
        **analysis,
        "split_ops": round(split_ops, 4),
        "adjusted_ops": round(adjusted_ops, 4),
        "platoon_bonus": round(platoon_bonus, 4),
        "ops_score": round(ops_score, 4),
    }


def player_hr_components(player: dict[str, Any], pitcher_hand: str | None = None) -> dict[str, Any]:
    ops_analysis = platoon_adjusted_ops(player, pitcher_hand)
    barrel_n = norm(player.get("barrelPct") or player.get("barrel"), 0.0, 25.0, 7.0)
    ev_n = norm(player.get("avgEVLive") or player.get("avgEV"), 85.0, 98.0, 88.0)
    xwoba_n = norm(player.get("xwOBA_live") or player.get("xwOBA"), 0.280, 0.460, 0.300)
    hr_pa_n = norm(player.get("hrPA"), 0.0, 0.120, 0.025)

    weighted_sum = (
        (ops_analysis["ops_score"] * 0.35)
        + (barrel_n * 0.20)
        + (ev_n * 0.12)
        + (xwoba_n * 0.15)
        + (hr_pa_n * 0.18)
    )
    centered_score = ((weighted_sum - 0.50) * 3.6) + ops_analysis["market_edge"]
    return {
        "score": centered_score,
        "ops_analysis": ops_analysis,
        "components": {
            "ops": round(ops_analysis["ops_score"], 4),
            "barrel": round(barrel_n, 4),
            "ev": round(ev_n, 4),
            "xwoba": round(xwoba_n, 4),
            "hrpa": round(hr_pa_n, 4),
        },
    }


def player_hr_score(player: dict[str, Any], pitcher_hand: str | None = None) -> float:
    return player_hr_components(player, pitcher_hand)["score"]


def pitcher_hr_vulnerability(pitcher: dict[str, Any]) -> float:
    hr9 = safe_float(pitcher.get("hr9"), 1.10)
    barrel_allowed = safe_float(pitcher.get("barrel_allowed"), safe_float(pitcher.get("barrel"), 0.08))
    hardhit_allowed = safe_float(pitcher.get("hardhit_allowed"), safe_float(pitcher.get("hardHit"), 0.39))
    gb_pct = safe_float(pitcher.get("gbPct"), 0.43)
    flyball_pct = 1.0 - gb_pct if gb_pct is not None else 0.35

    score = 0.0
    score += (hr9 - 1.10) * 0.85
    score += (barrel_allowed - 0.08) * 3.2
    score += (hardhit_allowed - 0.39) * 1.5
    score += (flyball_pct - 0.35) * 0.9
    return score


def environment_score(game: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    venue = str(game.get("venue") or "")
    park_factor = safe_float(game.get("parkFactor"), VENUE_HR_FACTORS.get(venue, 1.0)) or 1.0
    wind = safe_float(game.get("windMph"), 0.0) or 0.0
    temp = safe_float(game.get("tempF"), 72.0) or 72.0
    roof = bool(game.get("roof"))

    score = 0.0
    score += (park_factor - 1.0) * 1.4
    if not roof:
        score += clamp((temp - 72.0) / 25.0, -0.3, 0.3)
        score += clamp(wind / 30.0, -0.25, 0.25)

    return score, {
        "venue": venue,
        "park_factor": park_factor,
        "wind_mph": wind,
        "temp_f": temp,
        "roof": roof,
    }


def hr_probability(batter: dict[str, Any], pitcher: dict[str, Any], environment: dict[str, Any]) -> float:
    hitter = player_hr_score(batter, str(pitcher.get("hand") or "").upper())
    pitcher_weakness = pitcher_hr_vulnerability(pitcher)
    env = environment["score"]
    handedness = 0.0
    bat_hand = str(batter.get("bats") or "").upper()
    pitch_hand = str(pitcher.get("hand") or "").upper()
    if bat_hand in {"L", "R"} and pitch_hand in {"L", "R"}:
        handedness = 0.18 if bat_hand != pitch_hand else -0.05

    logit = -3.18 + hitter + pitcher_weakness + env + handedness
    return clamp(sigmoid(logit), 0.01, 0.45)


def projected_batters(
    game: dict[str, Any],
    team_key: str,
    team: str,
    indexes: dict[str, Any],
    pitcher_hand: str | None = None,
) -> list[dict[str, Any]]:
    team = normalize_team_code(team)
    lineup = game.get(f"{team_key}Lineup") or []
    players = []
    for entry in lineup:
        name = str(entry.get("name") or "").strip().lower()
        player = indexes["players_by_name"].get(name)
        if player and normalize_team_code(player.get("team")) == team:
            players.append(player)
    if players:
        return players

    team_players = list(indexes["players_by_team"].get(team, []))
    team_players.sort(key=lambda player: player_hr_score(player, pitcher_hand), reverse=True)
    return team_players[:6]


def calibrate_probability(raw_prob: float, connection: sqlite3.Connection) -> float:
    bucket = bucket_for_prob(raw_prob)
    row = connection.execute(
        """
        SELECT actual_rate, sample_size
        FROM hr_model_performance
        WHERE prob_bucket = ? AND engine = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (bucket, HR_ENGINE_NAME),
    ).fetchone()
    if not row:
        return raw_prob
    actual_rate = safe_float(row[0])
    sample_size = int(row[1] or 0)
    if actual_rate is None or sample_size < 5:
        return raw_prob
    blend = min(0.6, sample_size / 50.0)
    return clamp(((1 - blend) * raw_prob) + (blend * actual_rate), 0.01, 0.50)


def settle_hr_bets(connection: sqlite3.Connection):
    rows = connection.execute(
        """
        SELECT id, odds, stake, result, settled
        FROM hr_bets
        WHERE engine = ? AND result IN ('WIN', 'LOSS') AND settled = 0
        """,
        (HR_ENGINE_NAME,),
    ).fetchall()
    for bet_id, odds, stake, result, _ in rows:
        won = result == "WIN"
        payout = profit_for_stake(safe_float(stake, 0.0) or 0.0, odds, won)
        roi = (payout / stake) if stake else None
        connection.execute(
            """
            UPDATE hr_bets
            SET payout = ?, roi = ?, settled = 1
            WHERE id = ?
            """,
            (payout, roi, bet_id),
        )


def update_hr_model_performance(connection: sqlite3.Connection):
    rows = connection.execute(
        """
        SELECT model_prob, payout, stake, result
        FROM hr_bets
        WHERE engine = ? AND settled = 1 AND selected = 1
        """,
        (HR_ENGINE_NAME,),
    ).fetchall()
    buckets = defaultdict(list)
    for model_prob, payout, stake, result in rows:
        prob = safe_float(model_prob)
        if prob is None:
            continue
        bucket = bucket_for_prob(prob)
        buckets[bucket].append({
            "prob": prob,
            "won": 1 if result == "WIN" else 0,
            "payout": safe_float(payout, 0.0) or 0.0,
            "stake": safe_float(stake, 0.0) or 0.0,
        })

    connection.execute("DELETE FROM hr_model_performance WHERE engine = ?", (HR_ENGINE_NAME,))
    for bucket, items in buckets.items():
        sample = len(items)
        expected_rate = sum(item["prob"] for item in items) / sample
        actual_rate = sum(item["won"] for item in items) / sample
        total_payout = sum(item["payout"] for item in items)
        total_stake = sum(item["stake"] for item in items)
        roi = (total_payout / total_stake) if total_stake else None
        connection.execute(
            """
            INSERT INTO hr_model_performance (prob_bucket, expected_rate, actual_rate, sample_size, roi, engine)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (bucket, expected_rate, actual_rate, sample, roi, HR_ENGINE_NAME),
        )


def hr_performance_summary(connection: sqlite3.Connection) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT player, edge, odds, payout, stake, result
        FROM hr_bets
        WHERE engine = ? AND settled = 1 AND selected = 1
        """,
        (HR_ENGINE_NAME,),
    ).fetchall()

    total_staked = sum(safe_float(row[4], 0.0) or 0.0 for row in rows)
    total_profit = sum(safe_float(row[3], 0.0) or 0.0 for row in rows)
    roi = (total_profit / total_staked) if total_staked else None

    by_player = defaultdict(lambda: {"stake": 0.0, "profit": 0.0, "bets": 0})
    edge_buckets = defaultdict(lambda: {"stake": 0.0, "profit": 0.0, "bets": 0})
    odds_buckets = defaultdict(lambda: {"stake": 0.0, "profit": 0.0, "bets": 0})

    for player, edge, odds, payout, stake, _ in rows:
        stake_value = safe_float(stake, 0.0) or 0.0
        profit = safe_float(payout, 0.0) or 0.0
        by_player[player]["stake"] += stake_value
        by_player[player]["profit"] += profit
        by_player[player]["bets"] += 1

        edge_value = safe_float(edge, 0.0) or 0.0
        edge_key = "2-5%" if edge_value < 0.05 else "5-8%" if edge_value < 0.08 else "8%+"
        odds_value = safe_float(odds, 0.0) or 0.0
        odds_key = "+300_to_499" if odds_value < 500 else "+500_plus"

        for bucket_dict, key in ((edge_buckets, edge_key), (odds_buckets, odds_key)):
            bucket_dict[key]["stake"] += stake_value
            bucket_dict[key]["profit"] += profit
            bucket_dict[key]["bets"] += 1

    def finalize(data):
        return {
            key: {
                "bets": value["bets"],
                "roi": (value["profit"] / value["stake"]) if value["stake"] else None,
            }
            for key, value in data.items()
        }

    return {
        "roi": roi,
        "total_staked": total_staked,
        "total_profit": total_profit,
        "by_player": finalize(by_player),
        "by_edge_bucket": finalize(edge_buckets),
        "by_odds_range": finalize(odds_buckets),
    }


def run_hr_props_engine(
    connection: sqlite3.Connection,
    data: dict[str, Any],
    bankroll: float,
    odds_sources: list[Any] | None = None,
    edge_threshold: float = 0.025,
    top_n: int = 5,
    kelly_fraction: float = 0.125,
    max_bet_pct: float = 0.02,
    disagreement_threshold: float = 40.0,
) -> dict[str, Any]:
    ensure_schema(connection)
    indexes = build_indexes(data)
    games = data.get("games") or []
    date_str = data.get("scheduleDate") or data.get("fetchDate")
    odds_inputs = [source for source in (odds_sources or [DEFAULT_HR_ODDS_PATH]) if source]
    normalized_rows, market_map = scan_hr_prop_market(odds_inputs, spread_threshold=disagreement_threshold)
    market_view = build_hr_market_view(odds_inputs, threshold=disagreement_threshold)
    hr_model_artifact = load_hr_prop_model()
    logger.info(
        "HR market loaded with %s valid rows across %s player/game markets",
        len(normalized_rows),
        len(market_map),
    )

    connection.execute("DELETE FROM hr_market_odds WHERE date = ?", (date_str,))
    connection.execute("DELETE FROM hr_market_snapshots WHERE date = ?", (date_str,))
    for row in normalized_rows:
        connection.execute(
            """
            INSERT INTO hr_market_odds (
                player, team, opponent, game_pk, sportsbook, odds, timestamp, source, date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("player"),
                row.get("team"),
                row.get("opponent"),
                row.get("game_pk"),
                row.get("sportsbook"),
                row.get("odds"),
                row.get("timestamp"),
                row.get("source"),
                date_str,
            ),
        )
        connection.execute(
            """
            INSERT INTO hr_market_snapshots (
                player, team, opponent, game_pk, book, odds, timestamp, source, date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("player"),
                row.get("team"),
                row.get("opponent"),
                row.get("game_pk"),
                row.get("sportsbook"),
                int(round(safe_float(row.get("odds"), 0.0) or 0.0)),
                row.get("timestamp"),
                row.get("source"),
                date_str,
            ),
        )

    candidates = []
    skipped_missing_market = 0
    skipped_missing_books = 0
    for game in games:
        game_pk = game.get("gamePk")
        away = normalize_team_code(game.get("away"))
        home = normalize_team_code(game.get("home"))
        home_pitcher = indexes["pitchers_by_name"].get(str(game.get("homeSP") or "").lower(), {})
        away_pitcher = indexes["pitchers_by_name"].get(str(game.get("awaySP") or "").lower(), {})
        env_score, env_detail = environment_score(game)

        for team_key, team, opp, pitcher in (
            ("away", away, home, home_pitcher),
            ("home", home, away, away_pitcher),
        ):
            pitcher_hand = str((pitcher or {}).get("hand") or "").upper()
            batters = projected_batters(game, team_key, team, indexes, pitcher_hand=pitcher_hand)
            for batter in batters:
                player_name = str(batter.get("name") or "").strip()
                if not player_name:
                    continue

                hitter_components = player_hr_components(batter, pitcher_hand)
                raw_prob = hr_probability(batter, pitcher or {}, {"score": env_score})
                feature_snapshot = {
                    "batter_power_score": round(hitter_components["score"], 6),
                    "ops_score": safe_float(hitter_components["ops_analysis"].get("ops_score"), 0.0),
                    "split_ops": safe_float(hitter_components["ops_analysis"].get("split_ops"), 0.710),
                    "adjusted_ops": safe_float(hitter_components["ops_analysis"].get("adjusted_ops"), 0.710),
                    "platoon_bonus": safe_float(hitter_components["ops_analysis"].get("platoon_bonus"), 0.0),
                    "component_barrel": safe_float(hitter_components["components"].get("barrel"), 0.0),
                    "component_ev": safe_float(hitter_components["components"].get("ev"), 0.0),
                    "component_xwoba": safe_float(hitter_components["components"].get("xwoba"), 0.0),
                    "component_hrpa": safe_float(hitter_components["components"].get("hrpa"), 0.0),
                    "pitcher_vulnerability": round(pitcher_hr_vulnerability(pitcher or {}), 6),
                    "park_factor": safe_float(env_detail["park_factor"], 1.0),
                    "wind_mph": safe_float(env_detail["wind_mph"], 0.0),
                    "temp_f": safe_float(env_detail["temp_f"], 72.0),
                    "roof_open": 0.0 if env_detail.get("roof") else 1.0,
                }
                model_prob = predict_hr_prop_probability(feature_snapshot, raw_prob, hr_model_artifact)
                if hr_model_artifact is None:
                    model_prob = calibrate_probability(model_prob, connection)
                detail = {
                    "raw_prob": raw_prob,
                    "batter_power_score": round(hitter_components["score"], 4),
                    "ops_analysis": hitter_components["ops_analysis"],
                    "scoring_components": hitter_components["components"],
                    "pitcher_vulnerability": round(pitcher_hr_vulnerability(pitcher or {}), 4),
                    "environment": env_detail,
                    "model_features": feature_snapshot,
                    "model_source": "ml" if hr_model_artifact is not None else "heuristic",
                    "market": {},
                }
                candidate = {
                    "player": player_name,
                    "team": team,
                    "opponent": opp,
                    "game_pk": game_pk,
                    "game": f"{away}@{home}",
                    "pitcher": (pitcher or {}).get("name"),
                    "prop_type": "player_home_run_over",
                    "line": 0.5,
                    "sportsbook": None,
                    "odds": None,
                    "best_odds": None,
                    "avg_odds": None,
                    "worst_odds": None,
                    "implied_prob": None,
                    "raw_prob": raw_prob,
                    "model_prob": model_prob,
                    "edge": None,
                    "edge_vs_best": None,
                    "edge_vs_avg": None,
                    "edge_vs_worst": None,
                    "ev_pct": None,
                    "stake_pct": 0.0,
                    "stake": 0.0,
                    "date": date_str,
                    "park_factor": env_detail["park_factor"],
                    "books": [],
                    "market_spread": None,
                    "ops_analysis": hitter_components["ops_analysis"],
                    "outlier_value": None,
                    "is_disagreement_opportunity": False,
                    "is_outlier_value": False,
                    "detail": detail,
                }
                candidates.append(candidate)
                market = market_map.get((player_name.lower(), game_pk)) or market_map.get((player_name.lower(), None))
                reputable_books = [book for book in (market or {}).get("best_books", []) if book]
                if not market:
                    skipped_missing_market += 1
                    continue
                if len(reputable_books) < MIN_REPUTABLE_BOOK_COUNT:
                    skipped_missing_books += 1
                    continue
                offered_odds = safe_float((market or {}).get("best_odds"))
                avg_odds = safe_float((market or {}).get("avg_odds"))
                worst_odds = safe_float((market or {}).get("min_odds"))
                implied_prob = american_to_implied(offered_odds)
                avg_implied = american_to_implied(avg_odds)
                worst_implied = american_to_implied(worst_odds)
                edge = (model_prob - implied_prob) if implied_prob is not None else None
                edge_vs_avg = (model_prob - avg_implied) if avg_implied is not None else None
                edge_vs_worst = (model_prob - worst_implied) if worst_implied is not None else None
                if edge is not None and (market or {}).get("is_disagreement_opportunity"):
                    edge += 0.01
                if edge_vs_avg is not None and (market or {}).get("is_disagreement_opportunity"):
                    edge_vs_avg += 0.01
                if edge_vs_worst is not None and (market or {}).get("is_disagreement_opportunity"):
                    edge_vs_worst += 0.01
                ev_pct = expected_value(model_prob, offered_odds)
                kelly_pct = fractional_kelly(model_prob, offered_odds, kelly_fraction) if offered_odds is not None else 0.0

                detail["market"] = market or {}
                candidate.update({
                    "prop_type": (market or {}).get("prop_type") or "player_home_run_over",
                    "line": safe_float((market or {}).get("line"), 0.5),
                    "sportsbook": ", ".join((market or {}).get("best_books", [])) if market else None,
                    "odds": offered_odds,
                    "best_odds": offered_odds,
                    "avg_odds": avg_odds,
                    "worst_odds": worst_odds,
                    "implied_prob": implied_prob,
                    "edge": edge,
                    "edge_vs_best": edge,
                    "edge_vs_avg": edge_vs_avg,
                    "edge_vs_worst": edge_vs_worst,
                    "ev_pct": ev_pct,
                    "stake_pct": clamp(kelly_pct, 0.0, max_bet_pct),
                    "stake": bankroll * clamp(kelly_pct, 0.0, max_bet_pct),
                    "books": (market or {}).get("books", []),
                    "market_spread": (market or {}).get("market_spread"),
                    "outlier_value": (market or {}).get("outlier_value"),
                    "is_disagreement_opportunity": (market or {}).get("is_disagreement_opportunity"),
                    "is_outlier_value": (market or {}).get("is_outlier_value"),
                })

    eligible = [
        c for c in candidates
        if c["odds"] is not None
        and c["edge"] is not None
        and c["ev_pct"] is not None
        and c["edge"] >= edge_threshold
        and c.get("sportsbook")
    ]
    eligible.sort(key=lambda item: (item["edge"], item["model_prob"], item["ev_pct"]), reverse=True)
    selected = eligible[:top_n]
    display_props = selected if selected else sorted(
        [
            {
                **candidate,
                "sportsbook": candidate.get("sportsbook") or "Model only",
                "best_odds": candidate.get("best_odds"),
                "odds": candidate.get("odds"),
                "implied_prob": candidate.get("implied_prob"),
                "edge": candidate.get("edge"),
                "stake": candidate.get("stake", 0.0),
                "stake_pct": candidate.get("stake_pct", 0.0),
                "detail": {
                    **(candidate.get("detail") or {}),
                    "market_status": "model_only_fallback",
                },
            }
            for candidate in candidates
        ],
        key=lambda item: (safe_float(item.get("model_prob"), 0.0) or 0.0, safe_float(item.get("raw_prob"), 0.0) or 0.0),
        reverse=True,
    )[:top_n]
    for rank, prop in enumerate(display_props, start=1):
        prop["rank"] = rank
    logger.info(
        "HR props candidates=%s eligible=%s selected=%s skipped_missing_market=%s skipped_missing_books=%s",
        len(candidates),
        len(eligible),
        len(selected),
        skipped_missing_market,
        skipped_missing_books,
    )

    connection.execute("UPDATE hr_bets SET selected = 0 WHERE date = ? AND engine = ?", (date_str, HR_ENGINE_NAME))
    for rank, prop in enumerate(selected, start=1):
        connection.execute(
            """
            INSERT INTO hr_bets (
                player, team, opponent, game_pk, game, pitcher, odds, sportsbook,
                implied_prob, raw_prob, model_prob, edge, stake, stake_pct,
                date, rank, selected, park_factor, avg_odds, worst_odds, market_spread,
                edge_vs_best, edge_vs_avg, edge_vs_worst, is_disagreement_opportunity,
                is_outlier_value, detail, engine
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, player, game_pk, engine) DO UPDATE SET
                odds = excluded.odds,
                sportsbook = excluded.sportsbook,
                implied_prob = excluded.implied_prob,
                raw_prob = excluded.raw_prob,
                model_prob = excluded.model_prob,
                edge = excluded.edge,
                stake = excluded.stake,
                stake_pct = excluded.stake_pct,
                rank = excluded.rank,
                selected = 1,
                park_factor = excluded.park_factor,
                avg_odds = excluded.avg_odds,
                worst_odds = excluded.worst_odds,
                market_spread = excluded.market_spread,
                edge_vs_best = excluded.edge_vs_best,
                edge_vs_avg = excluded.edge_vs_avg,
                edge_vs_worst = excluded.edge_vs_worst,
                is_disagreement_opportunity = excluded.is_disagreement_opportunity,
                is_outlier_value = excluded.is_outlier_value,
                detail = excluded.detail
            """,
            (
                prop["player"], prop["team"], prop["opponent"], prop["game_pk"], prop["game"], prop["pitcher"],
                prop["odds"], prop["sportsbook"], prop["implied_prob"], prop["raw_prob"], prop["model_prob"],
                prop["edge"], prop["stake"], prop["stake_pct"], date_str, rank, prop["park_factor"],
                prop["avg_odds"], prop["worst_odds"], prop["market_spread"], prop["edge_vs_best"],
                prop["edge_vs_avg"], prop["edge_vs_worst"],
                1 if prop.get("is_disagreement_opportunity") else 0,
                1 if prop.get("is_outlier_value") else 0,
                json.dumps(prop["detail"], ensure_ascii=True), HR_ENGINE_NAME,
            ),
        )
        prop["rank"] = rank
        prop["selected"] = True

    settle_hr_bets(connection)
    update_hr_model_performance(connection)
    performance = hr_performance_summary(connection)
    connection.commit()

    return {
        "date": date_str,
        "candidates": candidates,
        "selected_props": selected,
        "display_props": display_props,
        "performance": performance,
        "market_rows": normalized_rows,
        "market_view": market_view,
        "market_debug": {
            "normalized_rows": len(normalized_rows),
            "market_count": len(market_map),
            "candidate_count": len(candidates),
            "eligible_count": len(eligible),
            "selected_count": len(selected),
            "skipped_missing_market": skipped_missing_market,
            "skipped_missing_books": skipped_missing_books,
        },
    }
