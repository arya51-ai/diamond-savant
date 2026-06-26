#!/usr/bin/env python3
"""
free_odds_ingest.py — Zero-cost live odds integration for Diamond Savant.

Sources (all free, no API key required):
  1. ESPN Core API       — game moneylines + totals for all MLB games (most reliable)
  2. ActionNetwork       — consensus lines + per-book odds (best for CLV calculation)
  3. Bovada              — full coverage: ML + totals + live props (no geo-block needed)
  4. DraftKings public   — player props: HR, Hits, RBI, Strikeouts (best prop source)
  5. FanDuel public      — player props backup (NY API endpoint, public)

All sources normalise to the same dict format:
  {
    "player":     str  | None,   # player name (props only)
    "team":       str,            # 3-letter team abbrev
    "opponent":   str,            # 3-letter team abbrev
    "game_pk":    int  | None,
    "prop_type":  str,            # "ml_home" | "ml_away" | "total_over" |
                                  # "player_home_run_over" | "player_hits_over" |
                                  # "player_rbi_over" | "player_strikeouts_over"
    "line":       float,          # point spread / total / prop line
    "sportsbook": str,
    "odds":       int,            # American odds
    "timestamp":  str,            # ISO-8601 UTC
    "source":     str,            # "espn" | "actionnetwork" | "bovada" | "draftkings" | "fanduel"
  }

Usage:
    from free_odds_ingest import get_all_free_odds, get_free_game_lines, get_free_props

    # All-in-one (recommended):
    data = get_all_free_odds("2026-04-02")
    game_lines = data["game_lines"]   # list of moneyline + total rows
    props      = data["props"]        # list of player prop rows
    summary    = data["summary"]      # source health report

    # Individual sources:
    lines = get_free_game_lines("2026-04-02")
    props = get_free_props("2026-04-02")
"""
from __future__ import annotations

import json
import logging
import re
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, parse, request
from urllib.request import Request

try:
    import certifi
    _CERTIFI_PATH = certifi.where()
except ImportError:
    certifi = None
    _CERTIFI_PATH = None

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("diamond_savant.free_odds")

# ── Cache ────────────────────────────────────────────────────────────────────
_CACHE: dict[str, tuple[float, Any]] = {}
CACHE_TTL = 300  # seconds (5 minutes)


def _cache_get(key: str) -> Any | None:
    if key in _CACHE:
        ts, val = _CACHE[key]
        if time.monotonic() - ts < CACHE_TTL:
            return val
    return None


def _cache_set(key: str, val: Any) -> None:
    _CACHE[key] = (time.monotonic(), val)


# ── HTTP helpers ─────────────────────────────────────────────────────────────
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_DEFAULT_HEADERS = {
    "User-Agent": _BROWSER_UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

def _ssl_context() -> ssl.SSLContext:
    if _CERTIFI_PATH:
        return ssl.create_default_context(cafile=_CERTIFI_PATH)
    return ssl.create_default_context()


def _fetch_json(url: str, headers: dict | None = None, timeout: int = 18) -> Any:
    hdrs = {**_DEFAULT_HEADERS, **(headers or {})}
    req = Request(url, headers=hdrs)
    ctx = _ssl_ctx = _ssl_context()
    try:
        with request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except ssl.SSLCertVerificationError:
        unverified = ssl._create_unverified_context()
        with request.urlopen(req, timeout=timeout, context=unverified) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise exc


def _safe_fetch(url: str, headers: dict | None = None, timeout: int = 18) -> Any | None:
    """Fetch JSON, return None on any error (safe for cascading sources)."""
    try:
        return _fetch_json(url, headers=headers, timeout=timeout)
    except Exception as exc:
        logger.debug("fetch failed %s: %s", url, exc)
        return None


# ── Normalisation helpers ─────────────────────────────────────────────────────
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _date_compact(date_str: str) -> str:
    """'2026-04-02' → '20260402'"""
    return date_str.replace("-", "")


TEAM_MAP: dict[str, str] = {
    "arizona diamondbacks": "ARI", "diamondbacks": "ARI", "ari": "ARI",
    "atlanta braves": "ATL", "braves": "ATL", "atl": "ATL",
    "athletics": "OAK", "oakland athletics": "OAK", "oak": "OAK", "ath": "OAK",
    "baltimore orioles": "BAL", "orioles": "BAL", "bal": "BAL",
    "boston red sox": "BOS", "red sox": "BOS", "bos": "BOS",
    "chicago cubs": "CHC", "cubs": "CHC", "chc": "CHC",
    "chicago white sox": "CWS", "white sox": "CWS", "cws": "CWS",
    "cincinnati reds": "CIN", "reds": "CIN", "cin": "CIN",
    "cleveland guardians": "CLE", "guardians": "CLE", "cle": "CLE",
    "colorado rockies": "COL", "rockies": "COL", "col": "COL",
    "detroit tigers": "DET", "tigers": "DET", "det": "DET",
    "houston astros": "HOU", "astros": "HOU", "hou": "HOU",
    "kansas city royals": "KC", "royals": "KC", "kc": "KC",
    "los angeles angels": "LAA", "angels": "LAA", "laa": "LAA",
    "los angeles dodgers": "LAD", "dodgers": "LAD", "lad": "LAD",
    "miami marlins": "MIA", "marlins": "MIA", "mia": "MIA",
    "milwaukee brewers": "MIL", "brewers": "MIL", "mil": "MIL",
    "minnesota twins": "MIN", "twins": "MIN", "min": "MIN",
    "new york mets": "NYM", "mets": "NYM", "nym": "NYM",
    "new york yankees": "NYY", "yankees": "NYY", "nyy": "NYY",
    "philadelphia phillies": "PHI", "phillies": "PHI", "phi": "PHI",
    "pittsburgh pirates": "PIT", "pirates": "PIT", "pit": "PIT",
    "san diego padres": "SD", "padres": "SD", "sd": "SD",
    "san francisco giants": "SF", "giants": "SF", "sf": "SF",
    "seattle mariners": "SEA", "mariners": "SEA", "sea": "SEA",
    "st. louis cardinals": "STL", "cardinals": "STL", "stl": "STL",
    "tampa bay rays": "TB", "rays": "TB", "tb": "TB",
    "texas rangers": "TEX", "rangers": "TEX", "tex": "TEX",
    "toronto blue jays": "TOR", "blue jays": "TOR", "tor": "TOR",
    "washington nationals": "WSH", "nationals": "WSH", "wsh": "WSH",
}


def _abbr(name: str | None) -> str:
    if not name:
        return ""
    key = str(name).strip().lower()
    return TEAM_MAP.get(key, key.upper()[:3])


def _american(val: Any) -> int | None:
    if val is None:
        return None
    try:
        f = float(str(val).replace("+", "").strip())
        if f == 0 or abs(f) >= 100_000:
            return None
        return int(f)
    except (ValueError, TypeError):
        return None


# ── 1. ESPN Core API ─────────────────────────────────────────────────────────
_ESPN_EVENTS_URL = (
    "https://sports.core.api.espn.com/v2/sports/baseball"
    "/leagues/mlb/events?limit=50&dates={date}"
)
_ESPN_ODDS_URL = (
    "https://sports.core.api.espn.com/v2/sports/baseball"
    "/leagues/mlb/events/{eid}/competitions/{eid}/odds"
)
_ESPN_EVENT_URL = (
    "https://sports.core.api.espn.com/v2/sports/baseball"
    "/leagues/mlb/events/{eid}"
)


def _espn_team_abbr(competitor: dict) -> str:
    """Extract team abbreviation from ESPN competitor dict."""
    abbr = (
        competitor.get("team", {}).get("abbreviation")
        or competitor.get("abbreviation")
        or ""
    )
    if abbr:
        return abbr.upper()
    name = (
        competitor.get("team", {}).get("displayName")
        or competitor.get("team", {}).get("name")
        or competitor.get("displayName")
        or ""
    )
    return _abbr(name)


def fetch_espn_game_lines(date_str: str) -> list[dict]:
    """
    Fetch all MLB game moneylines + totals from ESPN Core API.
    Free, no authentication, very reliable.
    """
    cache_key = f"espn_lines_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    compact = _date_compact(date_str)
    events_payload = _safe_fetch(_ESPN_EVENTS_URL.format(date=compact))
    if not events_payload:
        logger.warning("ESPN events fetch returned nothing for %s", date_str)
        return []

    rows: list[dict] = []
    event_refs: list[str] = []

    # Collect event $ref URLs
    for item in events_payload.get("items", []):
        ref = item.get("$ref", "")
        if ref:
            # Extract event ID from ref URL
            m = re.search(r"/events/(\d+)", ref)
            if m:
                event_refs.append(m.group(1))

    ts = _utc_now()

    for eid in event_refs:
        # Get event metadata (teams)
        event = _safe_fetch(_ESPN_EVENT_URL.format(eid=eid))
        if not event:
            continue

        # Parse home/away teams from competitions
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors", [])

        home_abbr, away_abbr = "", ""
        for c in competitors:
            is_home = str(c.get("homeAway", "")).lower() == "home"
            abbr = _espn_team_abbr(c)
            if is_home:
                home_abbr = abbr
            else:
                away_abbr = abbr

        if not home_abbr or not away_abbr:
            continue

        # Get odds
        odds_payload = _safe_fetch(_ESPN_ODDS_URL.format(eid=eid))
        if not odds_payload:
            continue

        for item in odds_payload.get("items", []):
            provider = item.get("provider", {}).get("name", "espn")
            book = str(provider).lower().replace(" ", "_")

            # Moneyline
            away_ml = _american(
                item.get("awayTeamOdds", {}).get("moneyLine")
                or item.get("awayTeamOdds", {}).get("value")
            )
            home_ml = _american(
                item.get("homeTeamOdds", {}).get("moneyLine")
                or item.get("homeTeamOdds", {}).get("value")
            )

            if away_ml is not None:
                rows.append({
                    "player": None, "team": away_abbr, "opponent": home_abbr,
                    "game_pk": int(eid), "prop_type": "ml_away", "line": 0.0,
                    "sportsbook": book, "odds": away_ml, "timestamp": ts, "source": "espn",
                })
            if home_ml is not None:
                rows.append({
                    "player": None, "team": home_abbr, "opponent": away_abbr,
                    "game_pk": int(eid), "prop_type": "ml_home", "line": 0.0,
                    "sportsbook": book, "odds": home_ml, "timestamp": ts, "source": "espn",
                })

            # Total
            total = item.get("overUnder")
            if total is not None:
                over_odds = _american(item.get("overOdds", -110))
                under_odds = _american(item.get("underOdds", -110))
                if over_odds:
                    rows.append({
                        "player": None, "team": away_abbr, "opponent": home_abbr,
                        "game_pk": int(eid), "prop_type": "total_over",
                        "line": float(total), "sportsbook": book,
                        "odds": over_odds, "timestamp": ts, "source": "espn",
                    })
                if under_odds:
                    rows.append({
                        "player": None, "team": home_abbr, "opponent": away_abbr,
                        "game_pk": int(eid), "prop_type": "total_under",
                        "line": float(total), "sportsbook": book,
                        "odds": under_odds, "timestamp": ts, "source": "espn",
                    })

    logger.info("ESPN: %d line rows from %d events for %s", len(rows), len(event_refs), date_str)
    _cache_set(cache_key, rows)
    return rows


# ── 2. ActionNetwork ─────────────────────────────────────────────────────────
_AN_GAMES_URL = (
    "https://api.actionnetwork.com/web/v1/games"
    "?sport=mlb&date={date}&include=odds&league=28"
)
_AN_HEADERS = {
    "Accept": "application/json",
    "Origin": "https://www.actionnetwork.com",
    "Referer": "https://www.actionnetwork.com/",
}

# ActionNetwork book IDs → names (most common)
_AN_BOOKS: dict[int, str] = {
    15: "fanduel", 16: "draftkings", 3: "betmgm", 2: "caesars",
    69: "pointsbet", 30: "barstool", 76: "bet365", 123: "espnbet",
    6: "pinnacle", 7: "bodog", 1: "betcris",
}


def fetch_actionnetwork_lines(date_str: str) -> list[dict]:
    """
    Fetch MLB game lines from ActionNetwork.
    Returns consensus + per-book moneylines, spreads, totals.
    Best source for CLV calculation (shows opening + current).
    """
    cache_key = f"an_lines_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    url = _AN_GAMES_URL.format(date=_date_compact(date_str))
    payload = _safe_fetch(url, headers=_AN_HEADERS)
    if not payload:
        logger.warning("ActionNetwork returned nothing for %s", date_str)
        return []

    rows: list[dict] = []
    ts = _utc_now()

    for game in payload.get("games", []):
        home_team = game.get("home_team", {})
        away_team = game.get("away_team", {})
        home_abbr = _abbr(home_team.get("alias") or home_team.get("abbr") or home_team.get("full_name", ""))
        away_abbr = _abbr(away_team.get("alias") or away_team.get("abbr") or away_team.get("full_name", ""))
        game_id = game.get("id")

        for odds in game.get("odds", []):
            book_id = int(odds.get("book_id", 0))
            book = _AN_BOOKS.get(book_id, f"book_{book_id}")

            # Moneyline
            ml_home = _american(odds.get("ml_home"))
            ml_away = _american(odds.get("ml_away"))
            if ml_away is not None:
                rows.append({
                    "player": None, "team": away_abbr, "opponent": home_abbr,
                    "game_pk": game_id, "prop_type": "ml_away", "line": 0.0,
                    "sportsbook": book, "odds": ml_away, "timestamp": ts, "source": "actionnetwork",
                })
            if ml_home is not None:
                rows.append({
                    "player": None, "team": home_abbr, "opponent": away_abbr,
                    "game_pk": game_id, "prop_type": "ml_home", "line": 0.0,
                    "sportsbook": book, "odds": ml_home, "timestamp": ts, "source": "actionnetwork",
                })

            # Total
            total = odds.get("total")
            over_odds = _american(odds.get("over_odds", -110))
            under_odds = _american(odds.get("under_odds", -110))
            if total is not None:
                if over_odds:
                    rows.append({
                        "player": None, "team": away_abbr, "opponent": home_abbr,
                        "game_pk": game_id, "prop_type": "total_over",
                        "line": float(total), "sportsbook": book,
                        "odds": over_odds, "timestamp": ts, "source": "actionnetwork",
                    })
                if under_odds:
                    rows.append({
                        "player": None, "team": home_abbr, "opponent": away_abbr,
                        "game_pk": game_id, "prop_type": "total_under",
                        "line": float(total), "sportsbook": book,
                        "odds": under_odds, "timestamp": ts, "source": "actionnetwork",
                    })

            # Opening line (valuable for CLV tracking)
            open_ml_home = _american(odds.get("open_ml_home"))
            open_ml_away = _american(odds.get("open_ml_away"))
            if open_ml_away is not None:
                rows.append({
                    "player": None, "team": away_abbr, "opponent": home_abbr,
                    "game_pk": game_id, "prop_type": "ml_away_open", "line": 0.0,
                    "sportsbook": f"{book}_open", "odds": open_ml_away,
                    "timestamp": ts, "source": "actionnetwork",
                })
            if open_ml_home is not None:
                rows.append({
                    "player": None, "team": home_abbr, "opponent": away_abbr,
                    "game_pk": game_id, "prop_type": "ml_home_open", "line": 0.0,
                    "sportsbook": f"{book}_open", "odds": open_ml_home,
                    "timestamp": ts, "source": "actionnetwork",
                })

    logger.info("ActionNetwork: %d rows for %s", len(rows), date_str)
    _cache_set(cache_key, rows)
    return rows


# ── 3. Bovada ────────────────────────────────────────────────────────────────
_BOVADA_MLB_URL = (
    "https://www.bovada.lv/services/sports/event/coupon/events/A"
    "/description/baseball/mlb"
    "?lang=en&eventsLimit=50&marketFilterId=def"
    "&preMatchOnly=true&activeOnly=true&betGroupId=1001"
)
_BOVADA_HEADERS = {
    "Accept": "application/json",
    "Referer": "https://www.bovada.lv/sports/baseball/mlb",
    "sec-fetch-site": "same-origin",
}

# Bovada prop market descriptions → normalised prop_type
_BOVADA_PROP_MAP = {
    "home run": "player_home_run_over",
    "to hit a home run": "player_home_run_over",
    "hits": "player_hits_over",
    "total hits": "player_hits_over",
    "rbis": "player_rbi_over",
    "total rbis": "player_rbi_over",
    "runs batted in": "player_rbi_over",
    "strikeouts": "player_strikeouts_over",
    "pitcher strikeouts": "player_strikeouts_over",
    "total strikeouts": "player_strikeouts_over",
}


# Market-name fragments that mark a FUTURES / COMBO / DERIVATIVE market — never a
# single-player per-game prop. Greedy substring matching on the maps above would
# otherwise pull e.g. "Regular Season Home Runs Leader 2026" (a +3300 season future)
# or "Players To Combine For 2+ Home Runs" into player_home_run_over, where
# best_prop_odds would then surface the longshot as the player's "anytime HR" price.
# NOTE: quantity fragments like "2+" are intentionally NOT here — a single-player
# "To Record 2+ Total Bases" is a legit market (the over-1.5 line) and is lined
# correctly via _fd_line_from_market(). Only true futures / multi-player COMBINE
# markets are excluded.
_PROP_EXCLUDE: tuple[str, ...] = (
    "leader", "combine", "combined", "first to", "race to",
    "season", "in each", "milestone", "to win",
)


def _is_derivative_market(name: str) -> bool:
    """True for futures/combo/derivative markets that must not map to a player prop."""
    n = name.lower()
    return any(bad in n for bad in _PROP_EXCLUDE)


def _bovada_prop_type(description: str) -> str | None:
    d = str(description).lower().strip()
    if _is_derivative_market(d):
        return None
    for key, val in _BOVADA_PROP_MAP.items():
        if key in d:
            return val
    return None


def fetch_bovada_odds(date_str: str) -> list[dict]:
    """
    Fetch MLB odds from Bovada.
    Returns moneylines, totals, and player props.
    No API key required. May be geo-blocked in NJ/NY — fallback gracefully.
    """
    cache_key = f"bovada_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    payload = _safe_fetch(_BOVADA_MLB_URL, headers=_BOVADA_HEADERS, timeout=20)
    if not payload:
        logger.info("Bovada: not reachable (geo-block or down) — skipping")
        return []

    rows: list[dict] = []
    ts = _utc_now()
    book = "bovada"

    # Bovada returns a list of event groups
    event_list = payload if isinstance(payload, list) else []
    for group in event_list:
        for event in group.get("events", []):
            # Parse teams from description e.g. "New York Yankees @ Boston Red Sox"
            desc = event.get("description", "")
            if "@" in desc:
                parts = desc.split("@")
                away_abbr = _abbr(parts[0].strip())
                home_abbr = _abbr(parts[1].strip())
            else:
                continue

            game_id_str = str(event.get("id", ""))

            for display_group in event.get("displayGroups", []):
                group_desc = display_group.get("description", "").lower()

                for market in display_group.get("markets", []):
                    market_desc = market.get("description", "").lower()

                    # Game lines: moneyline
                    if "moneyline" in market_desc or "money line" in market_desc:
                        for outcome in market.get("outcomes", []):
                            outcome_desc = outcome.get("description", "").lower()
                            price = outcome.get("price", {})
                            odds = _american(price.get("american"))
                            if odds is None:
                                continue
                            # Determine home/away from outcome description
                            team_abbr = _abbr(outcome.get("description", ""))
                            is_home = team_abbr == home_abbr
                            prop_t = "ml_home" if is_home else "ml_away"
                            opp = away_abbr if is_home else home_abbr
                            rows.append({
                                "player": None, "team": team_abbr, "opponent": opp,
                                "game_pk": None, "prop_type": prop_t, "line": 0.0,
                                "sportsbook": book, "odds": odds, "timestamp": ts, "source": "bovada",
                            })

                    # Totals
                    elif "total" in market_desc and "runs" in market_desc:
                        line_val = market.get("notes", "")
                        try:
                            line_f = float(line_val)
                        except (ValueError, TypeError):
                            line_f = 0.0
                        for outcome in market.get("outcomes", []):
                            side = outcome.get("description", "").lower()
                            odds = _american(outcome.get("price", {}).get("american"))
                            if odds is None:
                                continue
                            prop_t = "total_over" if "over" in side else "total_under"
                            rows.append({
                                "player": None, "team": away_abbr, "opponent": home_abbr,
                                "game_pk": None, "prop_type": prop_t, "line": line_f,
                                "sportsbook": book, "odds": odds, "timestamp": ts, "source": "bovada",
                            })

                    # Player props
                    else:
                        prop_type = _bovada_prop_type(market_desc)
                        if not prop_type:
                            continue
                        for outcome in market.get("outcomes", []):
                            # Outcome description is usually "Player Name (Team)"
                            outcome_desc = outcome.get("description", "")
                            player_name = re.sub(r"\s*\(.*?\)\s*", "", outcome_desc).strip()
                            if not player_name:
                                continue
                            side = outcome.get("type", {}).get("name", "").lower()
                            if side not in ("over", "yes", "o"):
                                continue
                            odds = _american(outcome.get("price", {}).get("american"))
                            line_val = outcome.get("price", {}).get("handicap", 0.5)
                            if odds is None:
                                continue
                            rows.append({
                                "player": player_name, "team": away_abbr, "opponent": home_abbr,
                                "game_pk": None, "prop_type": prop_type,
                                "line": float(line_val or 0.5),
                                "sportsbook": book, "odds": odds, "timestamp": ts, "source": "bovada",
                            })

    logger.info("Bovada: %d rows for %s", len(rows), date_str)
    _cache_set(cache_key, rows)
    return rows


# ── 4. DraftKings (public sportsbook API) ────────────────────────────────────
_DK_EVENTGROUP_URL = (
    "https://sportsbook.draftkings.com//sites/US-SB/api/v5"
    "/eventgroups/84240?format=json"
)
_DK_CATEGORY_URL = (
    "https://sportsbook.draftkings.com//sites/US-SB/api/v5"
    "/eventgroups/84240/categories/{cat_id}?format=json"
)
_DK_HEADERS = {
    "Accept": "application/json",
    "Origin": "https://sportsbook.draftkings.com",
    "Referer": "https://sportsbook.draftkings.com/leagues/baseball/mlb",
}

# DraftKings offer category IDs for MLB
# These are stable but can shift at season start — we probe all likely ones
_DK_GAME_LINE_CATS = [583, 1000, 588]          # game lines / moneylines
_DK_BATTER_PROP_CATS = [1074, 1000, 1071, 743]  # batter props: HR, hits, RBIs
_DK_PITCHER_PROP_CATS = [1075, 1072, 743]        # pitcher props: strikeouts

# DraftKings prop name → normalised type
_DK_PROP_MAP = {
    "home runs": "player_home_run_over",
    "home run": "player_home_run_over",
    "hits": "player_hits_over",
    "total bases": "player_total_bases_over",
    "runs batted in": "player_rbi_over",
    "rbis": "player_rbi_over",
    "strikeouts": "player_strikeouts_over",
    "pitcher strikeouts": "player_strikeouts_over",
    "earned runs allowed": "player_era_over",
}


def _dk_prop_type(name: str) -> str | None:
    n = name.lower().strip()
    for key, val in _DK_PROP_MAP.items():
        if key in n:
            return val
    return None


def _parse_dk_event(event: dict, ts: str) -> list[dict]:
    """Parse a DraftKings event node into normalised rows."""
    rows: list[dict] = []

    # Build team context from event name e.g. "NYY @ BOS"
    name = event.get("name", "") or event.get("eventName", "")
    teams = re.findall(r"([A-Z]{2,4})\s*[@vs]+\s*([A-Z]{2,4})", name.upper())
    if teams:
        away_abbr = _abbr(teams[0][0])
        home_abbr = _abbr(teams[0][1])
    else:
        away_abbr, home_abbr = "", ""

    event_id = event.get("eventId") or event.get("id")

    for offer_cat in event.get("offerCategories", []):
        cat_name = (offer_cat.get("name") or "").lower()
        for subcat in offer_cat.get("offerSubcategoryDescriptors", []):
            subcat_name = (subcat.get("name") or subcat.get("offerSubcategory", {}).get("name") or "").lower()
            for offer in (subcat.get("offerSubcategory") or {}).get("offers", []) or []:
                for outcome in offer if isinstance(offer, list) else [offer]:
                    for side in (outcome if isinstance(outcome, list) else [outcome]):
                        label = (side.get("label") or side.get("outcomeType") or "").lower()
                        criterion = (side.get("criterionName") or "").lower()
                        player_name = (side.get("playerName") or side.get("participant") or "").strip()
                        odds_val = _american(side.get("oddsAmerican") or side.get("odds"))
                        line_val = side.get("line") or side.get("points") or 0.5

                        if odds_val is None:
                            continue

                        # Game moneyline
                        if any(t in label for t in ("moneyline",)) or "money line" in subcat_name:
                            is_home = "home" in (side.get("outcome") or "").lower()
                            team_a = home_abbr if is_home else away_abbr
                            opp_a = away_abbr if is_home else home_abbr
                            if team_a:
                                rows.append({
                                    "player": None, "team": team_a, "opponent": opp_a,
                                    "game_pk": event_id, "prop_type": "ml_home" if is_home else "ml_away",
                                    "line": 0.0, "sportsbook": "draftkings",
                                    "odds": odds_val, "timestamp": ts, "source": "draftkings",
                                })

                        # Player props
                        elif player_name and ("over" in label or "over" in subcat_name):
                            prop_t = _dk_prop_type(criterion or subcat_name or cat_name)
                            if prop_t:
                                rows.append({
                                    "player": player_name, "team": away_abbr, "opponent": home_abbr,
                                    "game_pk": event_id, "prop_type": prop_t,
                                    "line": float(line_val or 0.5),
                                    "sportsbook": "draftkings",
                                    "odds": odds_val, "timestamp": ts, "source": "draftkings",
                                })
    return rows


def fetch_draftkings_props(date_str: str) -> list[dict]:
    """
    Fetch DraftKings player props for MLB.
    Uses DraftKings' public (unauthenticated) sportsbook API.
    Best source for HR, Hits, RBI, K props.
    """
    cache_key = f"dk_props_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    rows: list[dict] = []
    ts = _utc_now()

    # Try the main eventgroup endpoint first
    payload = _safe_fetch(_DK_EVENTGROUP_URL, headers=_DK_HEADERS)
    if payload:
        eg = payload.get("eventGroup", {})
        for event in eg.get("events", []):
            rows.extend(_parse_dk_event(event, ts))

    # Also probe specific player prop categories
    for cat_id in _DK_BATTER_PROP_CATS + _DK_PITCHER_PROP_CATS:
        cat_payload = _safe_fetch(
            _DK_CATEGORY_URL.format(cat_id=cat_id),
            headers=_DK_HEADERS
        )
        if not cat_payload:
            continue
        eg = cat_payload.get("eventGroup", {})
        for event in eg.get("events", []):
            rows.extend(_parse_dk_event(event, ts))

    # Deduplicate (same player + prop + book)
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for r in rows:
        key = (
            (r.get("player") or "").lower(),
            r.get("prop_type", ""),
            r.get("sportsbook", ""),
            r.get("game_pk"),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    logger.info("DraftKings: %d rows for %s", len(deduped), date_str)
    _cache_set(cache_key, deduped)
    return deduped


# ── 5. FanDuel (public NY API) ───────────────────────────────────────────────
_FD_MLB_URL = (
    "https://sbapi.ny.sportsbook.fanduel.com/api/content-managed-page"
    "?page=CUSTOM&customPageId=mlb"
    "&_ak=FhMFpcPWXMeyZxOx&timezone=America%2FNew_York"
)
_FD_EVENTS_URL = (
    "https://sbapi.ny.sportsbook.fanduel.com/api/sports/baseball"
    "?_ak=FhMFpcPWXMeyZxOx"
)
_FD_HEADERS = {
    "Accept": "application/json",
    "Origin": "https://sportsbook.fanduel.com",
    "Referer": "https://sportsbook.fanduel.com/baseball/mlb",
}

_FD_PROP_MAP = {
    "home runs": "player_home_run_over",
    "to hit a home run": "player_home_run_over",
    "hits recorded": "player_hits_over",
    "total hits": "player_hits_over",
    "rbi": "player_rbi_over",
    "rbis": "player_rbi_over",
    "runs batted in": "player_rbi_over",
    "strikeouts": "player_strikeouts_over",
    "pitcher strikeouts": "player_strikeouts_over",
    "total bases": "player_total_bases_over",
}


def _fd_prop_type(name: str) -> str | None:
    n = name.lower().strip()
    if _is_derivative_market(n):
        return None
    for key, val in _FD_PROP_MAP.items():
        if key in n:
            return val
    return None


_NPLUS_RE = re.compile(r"(\d+)\s*\+")


def _fd_line_from_market(market_name: str, runner_handicap: Any = None) -> float:
    """
    Derive the over/under line for a FanDuel 'to record' prop.

    These markets carry the threshold in the NAME, not the runner handicap
    (which is 0/None): 'To Record 2+ Total Bases' is the over-1.5 line,
    'To Hit A Home Run' / 'To Record An RBI' are over-0.5. A real numeric
    handicap (genuine alt line) takes precedence when present and non-zero.
    """
    try:
        h = float(runner_handicap)
        if h:  # non-zero alt line
            return h
    except (TypeError, ValueError):
        pass
    m = _NPLUS_RE.search(market_name or "")
    if m:  # "2+ total bases" → 2 or more → over 1.5
        return int(m.group(1)) - 0.5
    return 0.5  # "a home run" / "an rbi" → 1 or more → over 0.5


def fetch_fanduel_props(date_str: str) -> list[dict]:
    """
    Fetch FanDuel MLB player props via FanDuel's public NY sportsbook API.
    No API key required. Returns HR, Hits, RBI, K over lines.
    """
    cache_key = f"fd_props_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    rows: list[dict] = []
    ts = _utc_now()

    payload = _safe_fetch(_FD_MLB_URL, headers=_FD_HEADERS, timeout=22)
    if not payload:
        logger.info("FanDuel public API not reachable — skipping")
        return []

    # FanDuel response structure: {"attachments": {"events": {...}, "markets": {...}}}
    attachments = payload.get("attachments", {})
    markets = attachments.get("markets", {})
    events = attachments.get("events", {})

    # Build event context map: eventId → {away, home}
    event_teams: dict[str, tuple[str, str]] = {}
    for eid, ev in events.items():
        runners = ev.get("runners", [])
        if len(runners) >= 2:
            away = _abbr(runners[0].get("name", ""))
            home = _abbr(runners[1].get("name", ""))
            event_teams[str(eid)] = (away, home)

    for market_id, market in markets.items():
        market_name = market.get("marketName", "").lower()
        prop_type = _fd_prop_type(market_name)
        if not prop_type:
            continue

        event_id = str(market.get("eventId", ""))
        away_abbr, home_abbr = event_teams.get(event_id, ("", ""))

        for runner in market.get("runners", []):
            # FanDuel runner: {"runnerName": "Aaron Judge", "winRunnerOdds": {...}}
            player_name = runner.get("runnerName", "").strip()
            # Only Over side
            side_name = (runner.get("side") or runner.get("runnerName") or "").lower()
            if side_name and "under" in side_name:
                continue

            odds_data = runner.get("winRunnerOdds", {})
            # FanDuel uses fractional or american
            american = _american(
                odds_data.get("americanDisplayOdds", {}).get("americanOdds")
                or odds_data.get("trueOdds")
            )
            if american is None:
                # Try fractional → american conversion
                num = odds_data.get("numerator")
                den = odds_data.get("denominator")
                if num is not None and den and int(den) > 0:
                    decimal = float(num) / float(den) + 1
                    if decimal >= 2.0:
                        american = int((decimal - 1) * 100)
                    else:
                        american = int(-100 / (decimal - 1))

            if american is None or not player_name:
                continue

            line = _fd_line_from_market(market_name, runner.get("handicap"))

            rows.append({
                "player": player_name,
                "team": away_abbr or "",
                "opponent": home_abbr or "",
                "game_pk": int(event_id) if event_id.isdigit() else None,
                "prop_type": prop_type,
                "line": line,
                "sportsbook": "fanduel",
                "odds": american,
                "timestamp": ts,
                "source": "fanduel",
            })

    logger.info("FanDuel: %d prop rows for %s", len(rows), date_str)
    _cache_set(cache_key, rows)
    return rows


# ── Consensus line calculator ─────────────────────────────────────────────────
def build_consensus(rows: list[dict]) -> dict[str, dict]:
    """
    From a list of normalised rows, build consensus moneyline per game.
    Returns: { "NYY_BOS": {"away_ml": -115, "home_ml": +105, "total": 8.5,
                            "away_no_vig": 0.535, "home_no_vig": 0.465,
                            "books": ["espn", "draftkings", ...]} }
    """
    from collections import defaultdict

    buckets: dict[str, dict] = defaultdict(lambda: {
        "away_mls": [], "home_mls": [], "totals": [], "books": []
    })

    for r in rows:
        if r.get("prop_type") not in ("ml_home", "ml_away", "total_over"):
            continue
        away = r.get("team", "") if r.get("prop_type") == "ml_away" else r.get("opponent", "")
        home = r.get("team", "") if r.get("prop_type") == "ml_home" else r.get("opponent", "")
        if not away or not home:
            continue
        key = f"{away}_{home}"
        b = buckets[key]
        if r["source"] not in b["books"]:
            b["books"].append(r["source"])
        if r["prop_type"] == "ml_away":
            b["away_mls"].append(r["odds"])
        elif r["prop_type"] == "ml_home":
            b["home_mls"].append(r["odds"])
        elif r["prop_type"] == "total_over":
            b["totals"].append(r["line"])

    result: dict[str, dict] = {}
    for key, b in buckets.items():
        if not b["away_mls"] or not b["home_mls"]:
            continue

        def avg_implied(odds_list: list[int]) -> float:
            implieds = []
            for o in odds_list:
                if o > 0:
                    implieds.append(100 / (o + 100))
                else:
                    implieds.append(abs(o) / (abs(o) + 100))
            return sum(implieds) / len(implieds) if implieds else 0.5

        away_imp = avg_implied(b["away_mls"])
        home_imp = avg_implied(b["home_mls"])
        total_imp = away_imp + home_imp
        away_no_vig = away_imp / total_imp if total_imp > 0 else 0.5
        home_no_vig = home_imp / total_imp if total_imp > 0 else 0.5

        # Convert consensus no-vig back to American
        def to_american(p: float) -> int:
            if p <= 0 or p >= 1:
                return 0
            if p >= 0.5:
                return int(-(p / (1 - p)) * 100)
            return int(((1 - p) / p) * 100)

        result[key] = {
            "away_ml": to_american(away_no_vig),
            "home_ml": to_american(home_no_vig),
            "total": round(sum(b["totals"]) / len(b["totals"]), 1) if b["totals"] else None,
            "away_no_vig": round(away_no_vig, 4),
            "home_no_vig": round(home_no_vig, 4),
            "books": b["books"],
            "sample_size": min(len(b["away_mls"]), len(b["home_mls"])),
        }

    return result


# ── Best-odds selector for props ──────────────────────────────────────────────
def best_prop_odds(rows: list[dict], prop_type: str) -> list[dict]:
    """
    For each player + prop_type combination, return the best (highest) odds
    across all sources. This is the line-shopping result.
    """
    from collections import defaultdict
    best: dict[str, dict] = {}

    for r in rows:
        if r.get("prop_type") != prop_type:
            continue
        player = (r.get("player") or "").strip().lower()
        if not player:
            continue
        # Include line so alt lines (e.g. HR 0.5 vs 1.5) never collide into one
        # group; highest-odds selection below is then true line-shopping on an
        # identical market rather than mixing a harder line in as "best odds".
        key = f"{player}_{r.get('team', '')}_{prop_type}_{r.get('line', 0.5)}"
        existing = best.get(key)
        if existing is None:
            best[key] = dict(r)
            best[key]["all_books"] = [{
                "sportsbook": r.get("sportsbook"),
                "odds": r.get("odds"),
                "source": r.get("source"),
            }]
        else:
            # Track all books
            existing["all_books"].append({
                "sportsbook": r.get("sportsbook"),
                "odds": r.get("odds"),
                "source": r.get("source"),
            })
            # Keep best (highest) odds
            if (r.get("odds") or -9999) > (existing.get("odds") or -9999):
                existing["odds"] = r["odds"]
                existing["sportsbook"] = r.get("sportsbook")
                existing["source"] = r.get("source")

    return sorted(best.values(), key=lambda x: x.get("odds", -9999), reverse=True)


# ── Main public API ──────────────────────────────────────────────────────────
def get_free_game_lines(date_str: str) -> list[dict]:
    """
    Fetch game moneylines + totals from all free sources.
    Returns combined, deduplicated list.
    """
    all_rows: list[dict] = []
    sources = [
        ("espn", lambda: fetch_espn_game_lines(date_str)),
        ("actionnetwork", lambda: fetch_actionnetwork_lines(date_str)),
        ("bovada", lambda: fetch_bovada_odds(date_str)),
    ]
    for name, fn in sources:
        try:
            rows = fn()
            game_lines = [r for r in rows if r.get("prop_type", "").startswith("ml_") or r.get("prop_type", "").startswith("total_")]
            all_rows.extend(game_lines)
            logger.debug("%s: %d game line rows", name, len(game_lines))
        except Exception as exc:
            logger.warning("Source %s failed for game lines: %s", name, exc)

    return all_rows


def get_free_props(date_str: str) -> list[dict]:
    """
    Fetch all player props (HR, Hits, RBI, K) from all free sources.
    Returns best-odds consolidated list.
    """
    all_rows: list[dict] = []
    sources = [
        ("draftkings", lambda: fetch_draftkings_props(date_str)),
        ("fanduel", lambda: fetch_fanduel_props(date_str)),
        ("bovada", lambda: fetch_bovada_odds(date_str)),
    ]
    for name, fn in sources:
        try:
            rows = fn()
            prop_rows = [r for r in rows if r.get("prop_type", "").startswith("player_")]
            all_rows.extend(prop_rows)
            logger.debug("%s: %d prop rows", name, len(prop_rows))
        except Exception as exc:
            logger.warning("Source %s failed for props: %s", name, exc)

    return all_rows


def get_all_free_odds(date_str: str | None = None) -> dict:
    """
    Master function — fetch everything from all free sources.

    Returns:
    {
        "game_lines":  list[dict],      # moneylines + totals
        "props":       list[dict],      # all player props (raw, all books)
        "hr_props":    list[dict],      # best HR odds per player
        "hits_props":  list[dict],      # best Hits odds per player
        "rbi_props":   list[dict],      # best RBI odds per player
        "k_props":     list[dict],      # best K odds per player
        "consensus":   dict,            # consensus no-vig lines per game
        "summary":     dict,            # source health report
        "timestamp":   str,
    }
    """
    if date_str is None:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    cache_key = f"all_odds_{date_str}"
    cached = _cache_get(cache_key)
    if cached is not None:
        logger.debug("Returning cached all_odds for %s", date_str)
        return cached

    ts_start = time.monotonic()
    summary: dict[str, Any] = {}

    # Gather from all sources
    all_rows: list[dict] = []
    source_fns = {
        "espn": lambda: fetch_espn_game_lines(date_str),
        "actionnetwork": lambda: fetch_actionnetwork_lines(date_str),
        "bovada": lambda: fetch_bovada_odds(date_str),
        "draftkings": lambda: fetch_draftkings_props(date_str),
        "fanduel": lambda: fetch_fanduel_props(date_str),
    }

    for source_name, fn in source_fns.items():
        try:
            rows = fn()
            all_rows.extend(rows)
            summary[source_name] = {"status": "ok", "rows": len(rows)}
        except Exception as exc:
            logger.warning("Free odds source '%s' failed: %s", source_name, exc)
            summary[source_name] = {"status": "error", "error": str(exc), "rows": 0}

    game_lines = [r for r in all_rows if r.get("prop_type", "").startswith("ml_") or "total_" in r.get("prop_type", "")]
    prop_rows = [r for r in all_rows if r.get("prop_type", "").startswith("player_")]

    result = {
        "game_lines": game_lines,
        "props": prop_rows,
        "hr_props": best_prop_odds(prop_rows, "player_home_run_over"),
        "hits_props": best_prop_odds(prop_rows, "player_hits_over"),
        "rbi_props": best_prop_odds(prop_rows, "player_rbi_over"),
        "k_props": best_prop_odds(prop_rows, "player_strikeouts_over"),
        "total_bases_props": best_prop_odds(prop_rows, "player_total_bases_over"),
        "consensus": build_consensus(game_lines),
        "summary": summary,
        "timestamp": _utc_now(),
        "fetch_time_s": round(time.monotonic() - ts_start, 2),
        "total_rows": len(all_rows),
        "date": date_str,
    }

    logger.info(
        "Free odds complete for %s: %d game_lines, %d props, %d HR, %d K — %.1fs",
        date_str, len(game_lines), len(prop_rows),
        len(result["hr_props"]), len(result["k_props"]),
        result["fetch_time_s"],
    )

    _cache_set(cache_key, result)
    return result


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [free_odds] %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    parser = argparse.ArgumentParser(description="Fetch free live MLB odds")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    parser.add_argument("--source", default="all",
                        help="espn|actionnetwork|bovada|draftkings|fanduel|all")
    parser.add_argument("--type", default="all",
                        help="lines|props|hr|k|all")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    date_str = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    data = get_all_free_odds(date_str)

    if args.json:
        print(json.dumps(data, indent=2, default=str))
        sys.exit(0)

    print(f"\n{'='*60}")
    print(f"  Diamond Savant — Free Live Odds  [{date_str}]")
    print(f"{'='*60}")

    print(f"\n📡 Source Health:")
    for src, info in data["summary"].items():
        status = "✅" if info["status"] == "ok" else "❌"
        print(f"   {status} {src:<16} {info.get('rows', 0):>4} rows  {info.get('error', '')}")

    print(f"\n📈 Game Lines: {len(data['game_lines'])} rows")
    consensus = data.get("consensus", {})
    for matchup, c in list(consensus.items())[:10]:
        away, home = matchup.split("_")
        total_str = f"  O/U: {c['total']}" if c.get("total") else ""
        print(f"   {away} {c['away_ml']:+d}  @  {home} {c['home_ml']:+d}{total_str}  [{', '.join(c['books'])}]")

    print(f"\n💣 HR Props: {len(data['hr_props'])} players")
    for p in data["hr_props"][:10]:
        all_b = ", ".join(f"{b['sportsbook']}:{b['odds']:+d}" for b in p.get("all_books", []))
        print(f"   {p.get('player', '?'):<22} BEST: {p['odds']:+d} ({p['sportsbook']})  |  {all_b}")

    print(f"\n🔥 K Props: {len(data['k_props'])} pitchers")
    for p in data["k_props"][:8]:
        print(f"   {p.get('player', '?'):<22} O{p.get('line', 5.5)} @ {p['odds']:+d} ({p['sportsbook']})")

    print(f"\n🎯 Hits Props: {len(data['hits_props'])} players")
    print(f"💥 RBI Props:  {len(data['rbi_props'])} players")
    print(f"\n⏱️  Fetched in {data['fetch_time_s']}s  |  Total rows: {data['total_rows']}")
    print()
