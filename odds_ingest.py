#!/usr/bin/env python3
from __future__ import annotations

import os
import json
import logging
import re
import ssl
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
from urllib import error, parse, request

from paths import HR_PROP_ODDS_PATH

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

try:
    import certifi
except ImportError:
    certifi = None


DEFAULT_MARKET_SPREAD_THRESHOLD = 40
ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports/baseball_mlb"
SPORTSGAMEODDS_EVENTS_URL = "https://api.sportsgameodds.com/v2/events"
DEFAULT_HR_PROP_MARKET = "batter_home_runs"
DEFAULT_HR_BOOKS = ("draftkings", "fanduel")
DEFAULT_HTTP_TIMEOUT = 20
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_HR_ODDS_PATH = HR_PROP_ODDS_PATH
DEFAULT_FANDUEL_CRAWL_LIMIT = 24
INVALID_AMERICAN_ODDS = {-100000, -100000.0}
INVALID_ODDS_MARKERS = {"", "-", "--", "na", "n/a", "nan", "none", "null", "inactive", "suspended", "unavailable"}

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("diamond_savant.odds_ingest")

TEAM_ALIASES = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Athletics": "OAK",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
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


def _extract_prop_odds_value(odds_dict: dict[str, Any]) -> Any:
    return coalesce(
        odds_dict.get("odds"),
        odds_dict.get("price"),
        odds_dict.get("closeOdds"),
        odds_dict.get("americanOdds"),
        odds_dict.get("best_odds"),
    )


def is_valid_bettable_prop(odds_dict: dict) -> bool:
    if not isinstance(odds_dict, dict):
        return False
    if odds_dict.get("available") is False:
        return False

    raw_value = _extract_prop_odds_value(odds_dict)
    if raw_value is None:
        return False

    raw_text = str(raw_value).strip().lower()
    if raw_text in INVALID_ODDS_MARKERS:
        return False

    odds_value = safe_float(raw_value)
    if odds_value is None:
        return False

    if odds_value in INVALID_AMERICAN_ODDS:
        return False

    return True


def filter_valid_bettable_props(props: list[dict[str, Any]], context: str = "props") -> list[dict[str, Any]]:
    if not props:
        return []
    filtered = [prop for prop in props if is_valid_bettable_prop(prop)]
    removed = len(props) - len(filtered)
    if removed:
        logger.info("Filtered %s invalid/inactive HR props from %s", removed, context)
    return filtered


def now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def normalize_player_name(name: str | None) -> str:
    if not name:
        return ""
    cleaned = " ".join(str(name).strip().replace(".", "").split())
    return cleaned.lower()


def normalize_team(team: str | None) -> str:
    if not team:
        return ""
    text = str(team).strip()
    if text in TEAM_ALIASES:
        return TEAM_ALIASES[text]
    upper = text.upper()
    if upper in TEAM_ALIASES.values():
        return upper
    if upper.endswith("_MLB"):
        base = upper[:-4]
        for full_name, abbr in TEAM_ALIASES.items():
            normalized_name = re.sub(r"[^A-Z]", "_", full_name.upper()).strip("_")
            if normalized_name == base:
                return abbr
        parts = [part for part in base.split("_") if part]
        if parts:
            if parts[0] == "KANSAS" and "CITY" in parts:
                return "KC"
            if parts[0] == "SAN" and len(parts) >= 2:
                return "SD" if parts[1] == "DIEGO" else "SF"
            if parts[0] == "TAMPA":
                return "TB"
            if parts[0] == "ST" and len(parts) >= 2:
                return "STL"
            if parts[0] == "CHI" or parts[0] == "CHICAGO":
                return "CHC" if "CUBS" in parts else "CWS"
            if parts[0] == "NEW" and len(parts) >= 2:
                return "NYY" if "YANKEES" in parts else "NYM"
            return "".join(part[0] for part in parts[:3])
    return upper[:3]


def load_source_payload(source: Any) -> Any:
    if isinstance(source, Path):
        if not source.exists():
            return None
        return json.loads(source.read_text(encoding="utf-8"))
    if isinstance(source, str):
        path = Path(source)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            return json.loads(source)
        except json.JSONDecodeError:
            return None
    return source


def allow_insecure_ssl() -> bool:
    return str(os.getenv("HR_ALLOW_INSECURE_SSL", "")).strip().lower() in {"1", "true", "yes", "on"}


def build_ssl_context(verify: bool = True) -> ssl.SSLContext:
    if not verify:
        return ssl._create_unverified_context()
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def urlopen_with_ssl(req: request.Request, timeout: int = DEFAULT_HTTP_TIMEOUT):
    try:
        return request.urlopen(req, timeout=timeout, context=build_ssl_context(verify=True))
    except ssl.SSLCertVerificationError:
        if allow_insecure_ssl():
            return request.urlopen(req, timeout=timeout, context=build_ssl_context(verify=False))
        raise
    except error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLCertVerificationError) and allow_insecure_ssl():
            return request.urlopen(req, timeout=timeout, context=build_ssl_context(verify=False))
        raise


def fetch_json(url: str, headers: dict[str, str] | None = None, timeout: int = DEFAULT_HTTP_TIMEOUT) -> Any:
    req = request.Request(url, headers=headers or {})
    with urlopen_with_ssl(req, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
    return json.loads(payload)


def fetch_text(url: str, headers: dict[str, str] | None = None, timeout: int = DEFAULT_HTTP_TIMEOUT) -> str:
    req = request.Request(url, headers=headers or {})
    with urlopen_with_ssl(req, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def fetch_text_browser(url: str, timeout: int = DEFAULT_HTTP_TIMEOUT) -> str:
    if sync_playwright is None:
        raise RuntimeError("Playwright is not installed")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
        page.wait_for_timeout(2500)
        content = page.content()
        browser.close()
        return content


def should_use_browser() -> bool:
    return str(os.getenv("HR_USE_BROWSER", "")).strip().lower() in {"1", "true", "yes", "on"}


def split_source_urls(value: str | None) -> list[str]:
    if not value:
        return []
    parts = re.split(r"[\n,\s]+", value)
    return [part.strip() for part in parts if part.strip()]


def coalesce(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def normalize_entry(item: dict[str, Any], source_name: str) -> dict[str, Any] | None:
    if not is_valid_bettable_prop(item):
        return None
    player = str(item.get("player") or item.get("description") or "").strip()
    if not player:
        return None
    team = normalize_team(item.get("team"))
    opponent = normalize_team(item.get("opponent"))
    game_pk = item.get("game_pk")
    sportsbook = item.get("sportsbook") or item.get("book") or item.get("bookmaker") or source_name
    odds = safe_float(item.get("odds") or item.get("price"))
    if odds is None:
        return None

    return {
        "player": player,
        "team": team,
        "opponent": opponent,
        "game_pk": game_pk,
        "prop_type": str(item.get("prop_type") or item.get("market") or "player_home_run_over").strip(),
        "line": safe_float(item.get("line") or item.get("point") or item.get("closeOverUnder"), 0.5),
        "sportsbook": str(sportsbook),
        "odds": odds,
        "timestamp": item.get("timestamp") or item.get("captured_at") or now_iso(),
        "source": source_name,
    }


def parse_stat_entity_name(stat_entity_id: str | None) -> str:
    if not stat_entity_id:
        return ""
    text = str(stat_entity_id).strip().strip("-")
    text = re.sub(r"_[0-9]+_[A-Z]+$", "", text)
    text = text.replace("_", " ").strip()
    return text.title()


def dedupe_book_props(props: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, str, str, int | None], dict[str, Any]] = {}
    for prop in filter_valid_bettable_props(props, context="dedupe_book_props"):
        player = str(prop.get("player") or "").strip()
        odds = safe_float(prop.get("odds"))
        if not player or odds is None:
            continue
        normalized = {
            "player": player,
            "team": normalize_team(prop.get("team")),
            "opponent": normalize_team(prop.get("opponent")),
            "game_pk": prop.get("game_pk"),
            "prop_type": str(prop.get("prop_type") or "player_home_run_over").strip(),
            "line": safe_float(prop.get("line"), 0.5),
            "odds": int(round(odds)),
        }
        key = (
            normalize_player_name(player),
            normalized["team"],
            normalized["opponent"],
            normalized["game_pk"],
        )
        existing = deduped.get(key)
        if existing is None or normalized["odds"] > int(existing["odds"]):
            deduped[key] = normalized
    output = list(deduped.values())
    output.sort(key=lambda item: (item["team"], item["player"]))
    return output


def parse_manual_payload(payload: Any, source_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("books"), list):
        results = []
        for book_entry in payload.get("books") or []:
            book_name = book_entry.get("book") or source_name
            for prop in filter_valid_bettable_props(book_entry.get("props") or [], context=f"{book_name}_manual_payload"):
                item = dict(prop)
                item["sportsbook"] = book_name
                normalized = normalize_entry(item, source_name)
                if normalized:
                    results.append(normalized)
        return results
    if isinstance(payload, dict):
        items = payload.get("hr_props") or payload.get("data") or payload.get("items") or []
    else:
        items = payload if isinstance(payload, list) else []
    results = []
    for item in filter_valid_bettable_props([item for item in items if isinstance(item, dict)], context=f"{source_name}_manual_items"):
        if isinstance(item, dict):
            normalized = normalize_entry(item, source_name)
            if normalized:
                results.append(normalized)
    return results


def parse_oddsapi_payload(payload: Any, source_name: str) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []

    rows: list[dict[str, Any]] = []
    for event in payload:
        if not isinstance(event, dict):
            continue
        away = normalize_team(event.get("away_team"))
        home = normalize_team(event.get("home_team"))
        game_pk = event.get("game_pk") or event.get("id")
        timestamp = event.get("last_update") or now_iso()
        for bookmaker in event.get("bookmakers") or []:
            book = bookmaker.get("title") or bookmaker.get("key") or source_name
            for market in bookmaker.get("markets") or []:
                key = str(market.get("key") or "").lower()
                if "home_run" not in key and "batter_home_runs" not in key and key not in {"player_home_runs", "batter_home_run"}:
                    continue
                for outcome in market.get("outcomes") or []:
                    player = outcome.get("description") or outcome.get("name")
                    odds = safe_float(outcome.get("price"))
                    if not player or odds is None:
                        continue
                    rows.append({
                        "player": str(player).strip(),
                        "team": normalize_team(outcome.get("team")),
                        "opponent": home if normalize_team(outcome.get("team")) == away else away,
                        "game_pk": game_pk,
                        "prop_type": "player_home_run_over",
                        "line": point if point is not None else 0.5,
                        "sportsbook": str(book),
                        "odds": odds,
                        "timestamp": timestamp,
                        "source": source_name,
                    })
    return filter_valid_bettable_props(rows, context=f"{source_name}_oddsapi_payload")


def parse_source_payload(payload: Any, source_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and payload.get("format") == "oddsapi":
        return parse_oddsapi_payload(payload.get("data"), source_name)
    if isinstance(payload, dict) and payload.get("source_format") == "oddsapi":
        return parse_oddsapi_payload(payload.get("data"), source_name)
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and "bookmakers" in payload[0]:
        return parse_oddsapi_payload(payload, source_name)
    return parse_manual_payload(payload, source_name)


def parse_embedded_json_props(raw_text: str, book: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not raw_text:
        return results

    manual_pattern = re.compile(
        r'"player"\s*:\s*"(?P<player>[^"]+)"[\s\S]*?"team"\s*:\s*"(?P<team>[^"]*)"[\s\S]*?"odds"\s*:\s*(?P<odds>[+-]?\d+)',
        re.IGNORECASE,
    )
    for match in manual_pattern.finditer(raw_text):
        results.append({
            "player": match.group("player"),
            "team": match.group("team"),
            "odds": int(match.group("odds")),
            "book": book,
        })

    oddsapi_pattern = re.compile(
        r'"name"\s*:\s*"Over"[\s\S]*?"description"\s*:\s*"(?P<player>[^"]+)"[\s\S]*?"price"\s*:\s*(?P<odds>[+-]?\d+)[\s\S]*?"point"\s*:\s*0\.5',
        re.IGNORECASE,
    )
    for match in oddsapi_pattern.finditer(raw_text):
        results.append({
            "player": match.group("player"),
            "odds": int(match.group("odds")),
            "book": book,
        })

    return dedupe_book_props(results)


def parse_fanduel_text_props(raw_text: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not raw_text:
        return results

    player_prompt_pattern = re.compile(
        r"Will\s+(?P<player>[A-Z][A-Za-z' .-]+?)\s*\.\.\.[\s\S]{0,120}?hit\s+(?:a\s+)?home\s+run\??[\s\S]{0,80}?(?P<yes>[+-]\d{2,4})",
        re.IGNORECASE,
    )
    for match in player_prompt_pattern.finditer(raw_text):
        results.append({
            "player": match.group("player").strip(),
            "odds": int(match.group("yes")),
            "book": "fanduel",
        })

    title_pattern = re.compile(
        r"(?P<player>[A-Z][A-Za-z' .-]+?)\s*-\s*MLB\s+Player\s+Props[\s\S]{0,240}?hit\s+(?:a\s+)?home\s+run\??[\s\S]{0,80}?(?P<yes>[+-]\d{2,4})",
        re.IGNORECASE,
    )
    for match in title_pattern.finditer(raw_text):
        results.append({
            "player": match.group("player").strip(),
            "odds": int(match.group("yes")),
            "book": "fanduel",
        })

    return dedupe_book_props(results)


def extract_candidate_links(raw_text: str, base_url: str, include_tokens: tuple[str, ...]) -> list[str]:
    links: set[str] = set()
    patterns = [
        re.compile(r'href="(?P<link>[^"]+)"', re.IGNORECASE),
        re.compile(r'"url"\s*:\s*"(?P<link>[^"]+)"', re.IGNORECASE),
        re.compile(r'"pathname"\s*:\s*"(?P<link>[^"]+)"', re.IGNORECASE),
    ]
    for pattern in patterns:
        for match in pattern.finditer(raw_text):
            link = match.group("link")
            absolute = parse.urljoin(base_url, link)
            lower = absolute.lower()
            if "sportsbook.fanduel.com" not in lower:
                continue
            if any(token in lower for token in include_tokens):
                links.add(absolute)
    return sorted(links)


def crawl_fanduel_prop_pages(source_urls: list[str]) -> list[str]:
    headers = {"User-Agent": "Mozilla/5.0 DiamondSavant/1.0"}
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(url, 0) for url in source_urls]
    discovered_pages: list[str] = []
    browser_mode = should_use_browser()

    while queue and len(visited) < DEFAULT_FANDUEL_CRAWL_LIMIT:
        current_url, depth = queue.pop(0)
        if current_url in visited:
            continue
        visited.add(current_url)
        try:
            raw_text = fetch_text_browser(current_url) if browser_mode else fetch_text(current_url, headers=headers)
        except (error.URLError, TimeoutError, ValueError, RuntimeError):
            continue

        discovered_pages.append(raw_text)
        if depth >= 2:
            continue

        for link in extract_candidate_links(
            raw_text,
            current_url,
            include_tokens=("mlb", "baseball", "player-props", "home-run", "home-runs", "navigation"),
        ):
            if link not in visited:
                queue.append((link, depth + 1))

    return discovered_pages


def collect_normalized_odds(sources: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, source in enumerate(sources):
        payload = load_source_payload(source)
        if payload is None:
            continue
        source_name = f"source_{idx + 1}"
        if isinstance(source, Path):
            source_name = source.stem
        elif isinstance(source, dict):
            source_name = str(source.get("source_name") or source.get("source") or source_name)
        normalized.extend(parse_source_payload(payload, source_name))
    return normalized


def fetch_mlb_events(api_key: str) -> list[dict[str, Any]]:
    query = parse.urlencode({"apiKey": api_key})
    url = f"{ODDS_API_BASE}/events?{query}"
    payload = fetch_json(url)
    return payload if isinstance(payload, list) else []


def fetch_event_prop_odds(
    api_key: str,
    event_id: str,
    bookmakers: list[str] | tuple[str, ...],
    market: str = DEFAULT_HR_PROP_MARKET,
) -> dict[str, Any]:
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": market,
        "oddsFormat": "american",
        "bookmakers": ",".join(bookmakers),
    }
    url = f"{ODDS_API_BASE}/events/{event_id}/odds?{parse.urlencode(params)}"
    payload = fetch_json(url)
    return payload if isinstance(payload, dict) else {}


def extract_hr_props_from_event(event_payload: dict[str, Any], book_filter: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(event_payload, dict):
        return rows
    away = normalize_team(event_payload.get("away_team"))
    home = normalize_team(event_payload.get("home_team"))
    game_pk = event_payload.get("game_pk") or event_payload.get("id")
    for bookmaker in event_payload.get("bookmakers") or []:
        book_key = str(bookmaker.get("key") or bookmaker.get("title") or "").lower()
        if book_filter and book_key not in book_filter:
            continue
        book_name = bookmaker.get("key") or bookmaker.get("title")
        for market in bookmaker.get("markets") or []:
            if str(market.get("key") or "").lower() != DEFAULT_HR_PROP_MARKET:
                continue
            timestamp = market.get("last_update") or bookmaker.get("last_update") or now_iso()
            for outcome in market.get("outcomes") or []:
                if str(outcome.get("name") or "").lower() != "over":
                    continue
                point = safe_float(outcome.get("point"))
                if point is not None and abs(point - 0.5) > 0.001:
                    continue
                team = normalize_team(outcome.get("team"))
                opponent = home if team == away else away
                odds = safe_float(outcome.get("price"))
                player = str(outcome.get("description") or outcome.get("name") or "").strip()
                if not player or odds is None:
                    continue
                rows.append({
                    "player": player,
                    "team": team,
                    "opponent": opponent,
                    "game_pk": game_pk,
                    "prop_type": "player_home_run_over",
                    "line": 0.5,
                    "sportsbook": str(book_name),
                    "odds": int(round(odds)),
                    "timestamp": timestamp,
                    "source": "odds_api",
                })
    return filter_valid_bettable_props(rows, context="odds_api_event")


def sgo_home_run_signal(*values: Any) -> bool:
    text = " ".join(str(value or "") for value in values).lower()
    return any(token in text for token in ("home run", "home_runs", "homerun", "homer", "batting_home_runs", "batting_homeruns"))


def sgo_yes_side(*values: Any) -> bool:
    text = " ".join(str(value or "") for value in values).lower()
    return any(token in text for token in ("-yes", " yes", "over", "ou-over", "yn-yes"))


def extract_sgo_offers(node: Any) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if any(key in node for key in ("bookmakerID", "bookmaker", "sportsbook")) and any(
            key in node for key in ("closeOdds", "odds", "price", "americanOdds")
        ):
            offers.append(node)
        for value in node.values():
            offers.extend(extract_sgo_offers(value))
    elif isinstance(node, list):
        for item in node:
            offers.extend(extract_sgo_offers(item))
    return offers


def iter_sgo_offer_contexts(node: Any, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    context = dict(context or {})
    contexts: list[dict[str, Any]] = []

    if isinstance(node, dict):
        merged = dict(context)
        for key in (
            "oddID", "id", "marketName", "name", "description", "label",
            "statID", "statEntityID", "statEntityName", "playerName",
            "participantName", "team", "teamID", "sideID", "side",
            "betTypeID", "betType", "closeOverUnder", "line", "point",
            "lastUpdatedAt", "bookmakerID", "bookmaker", "sportsbook",
            "closeOdds", "odds", "price", "americanOdds",
        ):
            if key in node and node.get(key) not in (None, "", [], {}):
                merged[key] = node.get(key)

        if any(key in merged for key in ("bookmakerID", "bookmaker", "sportsbook")) and any(
            key in merged for key in ("closeOdds", "odds", "price", "americanOdds")
        ):
            contexts.append(merged)

        for key, value in node.items():
            child_context = merged
            if key == "byBookmaker" and isinstance(value, dict):
                for bookmaker_key, bookmaker_value in value.items():
                    bookmaker_context = dict(merged)
                    bookmaker_context["bookmakerID"] = bookmaker_key
                    bookmaker_context["sportsbook"] = bookmaker_key
                    contexts.extend(iter_sgo_offer_contexts(bookmaker_value, bookmaker_context))
                continue
            if key.lower() in DEFAULT_HR_BOOKS:
                child_context = dict(merged)
                child_context["bookmakerID"] = key.lower()
                child_context["sportsbook"] = key.lower()
            contexts.extend(iter_sgo_offer_contexts(value, child_context))
    elif isinstance(node, list):
        for item in node:
            contexts.extend(iter_sgo_offer_contexts(item, context))

    return contexts


def fetch_sportsgameodds_events(api_key: str, bookmakers: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    params = {
        "leagueID": "MLB",
        "oddsAvailable": "true",
        "bookmakerID": ",".join(bookmakers),
        "limit": 50,
    }
    headers = {
        "X-Api-Key": api_key,
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 DiamondSavant/1.0",
    }
    events: list[dict[str, Any]] = []
    cursor: str | None = None

    while True:
        query = dict(params)
        if cursor:
            query["cursor"] = cursor
        payload = fetch_json(f"{SPORTSGAMEODDS_EVENTS_URL}?{parse.urlencode(query)}", headers=headers)
        batch = payload.get("data") or payload.get("events") or []
        if isinstance(batch, list):
            events.extend(batch)
        cursor = payload.get("nextCursor")
        if not cursor:
            break
    return events


def extract_hr_props_from_sgo_event(
    event_payload: dict[str, Any],
    book_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(event_payload, dict):
        return rows

    teams = event_payload.get("teams") or {}
    away = normalize_team(coalesce(
        event_payload.get("awayTeamID"),
        event_payload.get("awayTeam"),
        event_payload.get("awayTeamName"),
        teams.get("away", {}).get("teamID") if isinstance(teams, dict) else None,
        teams.get("away", {}).get("names", {}).get("long") if isinstance(teams, dict) else None,
    ))
    home = normalize_team(coalesce(
        event_payload.get("homeTeamID"),
        event_payload.get("homeTeam"),
        event_payload.get("homeTeamName"),
        teams.get("home", {}).get("teamID") if isinstance(teams, dict) else None,
        teams.get("home", {}).get("names", {}).get("long") if isinstance(teams, dict) else None,
    ))
    game_pk = coalesce(event_payload.get("gamePk"), event_payload.get("gameID"), event_payload.get("eventID"), event_payload.get("id"))
    for offer in iter_sgo_offer_contexts(event_payload):
        odd_id = str(offer.get("oddID") or offer.get("id") or "")
        market_name = coalesce(offer.get("marketName"), offer.get("name"), offer.get("description"), offer.get("label"))
        stat_id = offer.get("statID")
        if not sgo_home_run_signal(odd_id, market_name, stat_id, json.dumps(offer, ensure_ascii=True)):
            continue

        side_id = coalesce(offer.get("sideID"), offer.get("side"), offer.get("betSide"), offer.get("name"))
        bet_type = coalesce(offer.get("betTypeID"), offer.get("betType"))
        over_under = coalesce(offer.get("closeOverUnder"), offer.get("line"), offer.get("point"))
        if not sgo_yes_side(odd_id, side_id, bet_type, market_name):
            continue
        if over_under is not None and safe_float(over_under) not in (None, 0.0, 0.5):
            continue
        if offer.get("available") is False:
            continue

        bookmaker = str(
            coalesce(
                offer.get("bookmakerID"),
                offer.get("bookmaker"),
                offer.get("sportsbook"),
            ) or ""
        ).lower()
        if book_filter and bookmaker not in book_filter:
            continue

        odds = safe_float(
            coalesce(
                offer.get("closeOdds"),
                offer.get("odds"),
                offer.get("price"),
                offer.get("americanOdds"),
            )
        )
        if odds is None:
            continue

        player = coalesce(
            offer.get("playerName"),
            offer.get("participantName"),
            offer.get("statEntityName"),
            parse_stat_entity_name(offer.get("statEntityID")),
        )
        if not player:
            continue

        team = normalize_team(coalesce(
            offer.get("team"),
            offer.get("teamID"),
        ))
        if not team:
            player_team_id = coalesce(
                event_payload.get("players", {}).get(offer.get("playerID"), {}).get("teamID") if isinstance(event_payload.get("players"), dict) else None,
                event_payload.get("players", {}).get(offer.get("statEntityID"), {}).get("teamID") if isinstance(event_payload.get("players"), dict) else None,
            )
            team = normalize_team(player_team_id)
        opponent = home if team == away else away
        rows.append({
            "player": str(player).strip(),
            "team": team,
            "opponent": opponent,
            "game_pk": game_pk,
            "prop_type": "player_home_run_over",
            "line": 0.5 if over_under is None else safe_float(over_under, 0.5),
            "sportsbook": bookmaker,
            "odds": int(round(odds)),
            "timestamp": coalesce(offer.get("lastUpdatedAt"), now_iso()),
            "source": "sportsgameodds",
        })
    return filter_valid_bettable_props(rows, context="sportsgameodds_event")


def fetch_books_via_sportsgameodds(
    bookmakers: list[str] | tuple[str, ...] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    key = api_key or os.getenv("SPORTSGAMEODDS_API_KEY", "").strip()
    if not key:
        return {"timestamp": now_iso(), "books": []}

    books = tuple(bookmakers or DEFAULT_HR_BOOKS)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    try:
        events = fetch_sportsgameodds_events(key, books)
    except Exception:
        return {"timestamp": now_iso(), "books": []}

    for event in events:
        for row in extract_hr_props_from_sgo_event(event, set(books)):
            grouped[str(row.get("sportsbook") or "").lower()].append({
                "player": row.get("player"),
                "team": row.get("team"),
                "opponent": row.get("opponent"),
                "game_pk": row.get("game_pk"),
                "prop_type": row.get("prop_type"),
                "line": row.get("line"),
                "odds": row.get("odds"),
            })

    payload_books = []
    for book in books:
        payload_books.append({
            "book": book,
            "props": dedupe_book_props(grouped.get(book, [])),
        })
    return {"timestamp": now_iso(), "books": payload_books, "source": "sportsgameodds"}


def fetch_books_via_odds_api(
    bookmakers: list[str] | tuple[str, ...] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    key = api_key or os.getenv("ODDS_API_KEY", "").strip()
    if not key:
        return {"timestamp": now_iso(), "books": []}

    books = tuple(bookmakers or DEFAULT_HR_BOOKS)
    events = fetch_mlb_events(key)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        event_id = event.get("id")
        if not event_id:
            continue
        event_odds = fetch_event_prop_odds(key, str(event_id), books)
        for row in extract_hr_props_from_event(event_odds, set(books)):
            grouped[str(row.get("sportsbook") or "").lower()].append({
                "player": row.get("player"),
                "team": row.get("team"),
                "opponent": row.get("opponent"),
                "game_pk": row.get("game_pk"),
                "prop_type": row.get("prop_type"),
                "line": row.get("line"),
                "odds": row.get("odds"),
            })

    payload_books = []
    for book in books:
        payload_books.append({
            "book": book,
            "props": dedupe_book_props(grouped.get(book, [])),
        })
    return {"timestamp": now_iso(), "books": payload_books, "source": "odds_api"}


def parse_moneyline_oddsapi_payload(
    events: list[dict[str, Any]],
    target_date: str | None = None,
    bookmakers: list[str] | tuple[str, ...] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    allowed_books = {str(book).lower() for book in (bookmakers or DEFAULT_HR_BOOKS)}
    parsed: dict[tuple[str, str], dict[str, Any]] = {}

    for event in events:
        if not isinstance(event, dict):
            continue

        commence_time = str(event.get("commence_time") or "")
        if target_date and commence_time:
            try:
                when_utc = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
                eastern_offset = timedelta(hours=-4)  # EDT; night games cross midnight UTC
                when_et = when_utc.astimezone(timezone(eastern_offset))
                if when_et.strftime("%Y-%m-%d") != target_date:
                    continue
            except ValueError:
                pass

        away = normalize_team(event.get("away_team"))
        home = normalize_team(event.get("home_team"))
        if not away or not home:
            continue

        books: dict[str, dict[str, Any]] = {}
        for bookmaker in event.get("bookmakers") or []:
            book_key = str(bookmaker.get("key") or bookmaker.get("title") or "").lower()
            if book_key not in allowed_books:
                continue

            h2h_market = next(
                (market for market in bookmaker.get("markets") or [] if str(market.get("key") or "").lower() == "h2h"),
                None,
            )
            if not h2h_market:
                continue

            away_odds = None
            home_odds = None
            for outcome in h2h_market.get("outcomes") or []:
                outcome_team = normalize_team(outcome.get("name"))
                price = safe_float(outcome.get("price"))
                if outcome_team == away:
                    away_odds = price
                elif outcome_team == home:
                    home_odds = price

            if away_odds is None or home_odds is None:
                continue

            vig_free = {
                "away_implied": (100.0 / (away_odds + 100.0)) if away_odds > 0 else abs(away_odds) / (abs(away_odds) + 100.0),
                "home_implied": (100.0 / (home_odds + 100.0)) if home_odds > 0 else abs(home_odds) / (abs(home_odds) + 100.0),
            }
            total = (vig_free["away_implied"] or 0.0) + (vig_free["home_implied"] or 0.0)
            vig_free["away_no_vig"] = (vig_free["away_implied"] / total) if total else None
            vig_free["home_no_vig"] = (vig_free["home_implied"] / total) if total else None
            vig_free["hold"] = (total - 1.0) if total else None

            books[book_key] = {
                "away_odds": away_odds,
                "home_odds": home_odds,
                **vig_free,
            }

        if not books:
            continue

        parsed[(away, home)] = {
            "away": away,
            "home": home,
            "commence_time": commence_time,
            "books": books,
            "away_best_odds": max((safe_float(book.get("away_odds"), -999999.0) or -999999.0) for book in books.values()),
            "home_best_odds": max((safe_float(book.get("home_odds"), -999999.0) or -999999.0) for book in books.values()),
            "raw": event,
        }
    return parsed


def parse_moneyline_sgo_payload(
    events: list[dict[str, Any]],
    target_date: str | None = None,
    bookmakers: list[str] | tuple[str, ...] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    allowed_books = {str(book).lower() for book in (bookmakers or DEFAULT_HR_BOOKS)}
    parsed: dict[tuple[str, str], dict[str, Any]] = {}

    for event in events:
        if not isinstance(event, dict):
            continue

        teams = event.get("teams") or {}
        status = event.get("status") or {}
        commence_time = str(status.get("startsAt") or "")
        if target_date and commence_time:
            try:
                when_utc = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
                eastern_offset = timedelta(hours=-4)  # EDT; night games cross midnight UTC
                when_et = when_utc.astimezone(timezone(eastern_offset))
                if when_et.strftime("%Y-%m-%d") != target_date:
                    continue
            except ValueError:
                pass

        away = normalize_team(coalesce(
            event.get("awayTeamID"),
            event.get("awayTeam"),
            event.get("awayTeamName"),
            teams.get("away", {}).get("teamID") if isinstance(teams, dict) else None,
            teams.get("away", {}).get("names", {}).get("long") if isinstance(teams, dict) else None,
        ))
        home = normalize_team(coalesce(
            event.get("homeTeamID"),
            event.get("homeTeam"),
            event.get("homeTeamName"),
            teams.get("home", {}).get("teamID") if isinstance(teams, dict) else None,
            teams.get("home", {}).get("names", {}).get("long") if isinstance(teams, dict) else None,
        ))
        if not away or not home:
            continue

        books: dict[str, dict[str, Any]] = defaultdict(dict)
        for odd in (event.get("odds") or {}).values():
            if not isinstance(odd, dict):
                continue
            if str(odd.get("marketName") or "").lower() != "moneyline":
                continue
            if str(odd.get("betTypeID") or "").lower() != "ml":
                continue
            if str(odd.get("periodID") or "").lower() != "game":
                continue

            side = str(odd.get("sideID") or odd.get("statEntityID") or "").lower()
            if side not in {"away", "home"}:
                continue

            for book_key, book_data in (odd.get("byBookmaker") or {}).items():
                book_name = str(book_key or "").lower()
                if book_name not in allowed_books:
                    continue
                price = safe_float(book_data.get("odds"))
                if price is None:
                    continue
                books[book_name][f"{side}_odds"] = price

        normalized_books: dict[str, dict[str, Any]] = {}
        for book_name, book_data in books.items():
            away_odds = safe_float(book_data.get("away_odds"))
            home_odds = safe_float(book_data.get("home_odds"))
            if away_odds is None or home_odds is None:
                continue
            away_implied = (100.0 / (away_odds + 100.0)) if away_odds > 0 else abs(away_odds) / (abs(away_odds) + 100.0)
            home_implied = (100.0 / (home_odds + 100.0)) if home_odds > 0 else abs(home_odds) / (abs(home_odds) + 100.0)
            total = away_implied + home_implied
            normalized_books[book_name] = {
                "away_odds": away_odds,
                "home_odds": home_odds,
                "away_implied": away_implied,
                "home_implied": home_implied,
                "away_no_vig": (away_implied / total) if total else None,
                "home_no_vig": (home_implied / total) if total else None,
                "hold": (total - 1.0) if total else None,
            }

        if not normalized_books:
            continue

        parsed[(away, home)] = {
            "away": away,
            "home": home,
            "commence_time": commence_time,
            "books": normalized_books,
            "away_best_odds": max((safe_float(book.get("away_odds"), -999999.0) or -999999.0) for book in normalized_books.values()),
            "home_best_odds": max((safe_float(book.get("home_odds"), -999999.0) or -999999.0) for book in normalized_books.values()),
            "raw": event,
        }
    return parsed


def fetch_game_moneyline_odds(
    target_date: str | None = None,
    bookmakers: list[str] | tuple[str, ...] | None = None,
    odds_api_key: str | None = None,
    sportsgameodds_key: str | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    books = tuple(bookmakers or DEFAULT_HR_BOOKS)

    # ── Tier 1: SportsGameOdds (1,000 req/hour — primary source) ─────────────
    sgo_key = sportsgameodds_key or os.getenv("SPORTSGAMEODDS_API_KEY", "").strip()
    if sgo_key:
        try:
            events = fetch_sportsgameodds_events(sgo_key, books)
            parsed = parse_moneyline_sgo_payload(events, target_date=target_date, bookmakers=books)
            if parsed:
                return parsed, "sportsgameodds"
        except Exception as exc:
            logger.warning("SportsGameOdds moneyline fetch failed: %s", exc)

    # ── Tier 2: The Odds API (500 req/month — preserve quota, use as fallback) ─
    odds_key = odds_api_key or os.getenv("ODDS_API_KEY", "").strip()
    if odds_key:
        try:
            params = {
                "apiKey": odds_key,
                "regions": "us",
                "markets": "h2h",
                "oddsFormat": "american",
                "bookmakers": ",".join(books),
            }
            payload = fetch_json(f"{ODDS_API_BASE}/odds?{parse.urlencode(params)}")
            if isinstance(payload, list):
                parsed = parse_moneyline_oddsapi_payload(payload, target_date=target_date, bookmakers=books)
                if parsed:
                    return parsed, "odds_api"
        except Exception as exc:
            logger.warning("Odds API moneyline fetch failed: %s", exc)

    # ── Tier 3: Free public sources (ESPN, ActionNetwork, Bovada) ────────────
    # Zero-cost fallback when both paid APIs are unavailable or quota-exhausted.
    try:
        from free_odds_ingest import get_free_game_lines, build_consensus
        date_str = target_date or datetime.utcnow().strftime("%Y-%m-%d")
        free_rows = get_free_game_lines(date_str)
        if free_rows:
            consensus = build_consensus(free_rows)
            lookup: dict[tuple[str, str], dict[str, Any]] = {}
            for matchup_key, c in consensus.items():
                parts = matchup_key.split("_", 1)
                if len(parts) != 2:
                    continue
                away_t, home_t = parts[0], parts[1]
                lookup[(away_t, home_t)] = {
                    "away_odds": c.get("away_ml"),
                    "home_odds": c.get("home_ml"),
                    "away_implied": c.get("away_no_vig"),
                    "home_implied": c.get("home_no_vig"),
                    "away_no_vig": c.get("away_no_vig"),
                    "home_no_vig": c.get("home_no_vig"),
                    "total": c.get("total"),
                    "books": c.get("books", []),
                    "fd_odds": c.get("away_ml"),  # best available
                    "dk_odds": c.get("away_ml"),
                }
            if lookup:
                logger.info("Free odds fallback: %d game lines from %s", len(lookup), date_str)
                return lookup, "free_public"
    except Exception as exc:
        logger.warning("Free odds fallback failed: %s", exc)

    return {}, "none"


def fetch_closing_odds(
    away_team: str,
    home_team: str,
    bookmakers: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    """
    Fetch the current (closing) moneyline odds for a specific matchup.
    Called ~5 minutes before game start to capture true closing lines for CLV.

    Returns a dict with keys:
        away_ml, home_ml, away_implied, home_implied,
        away_no_vig, home_no_vig, source, timestamp
    Or None if odds cannot be fetched.
    """
    books = tuple(bookmakers or DEFAULT_HR_BOOKS)
    target_away = normalize_team(away_team)
    target_home = normalize_team(home_team)
    if not target_away or not target_home:
        return None

    # Try SGO first (primary — generous quota)
    sgo_key = os.getenv("SPORTSGAMEODDS_API_KEY", "").strip()
    if sgo_key:
        try:
            events = fetch_sportsgameodds_events(sgo_key, books)
            parsed = parse_moneyline_sgo_payload(events, bookmakers=books)
            match = parsed.get((target_away, target_home))
            if match and match.get("books"):
                # Best odds across books
                best_away = match.get("away_best_odds")
                best_home = match.get("home_best_odds")
                if best_away is not None and best_home is not None:
                    vig_free = {
                        "away_implied": (100.0 / (best_away + 100.0)) if best_away > 0
                                        else abs(best_away) / (abs(best_away) + 100.0),
                        "home_implied": (100.0 / (best_home + 100.0)) if best_home > 0
                                        else abs(best_home) / (abs(best_home) + 100.0),
                    }
                    total = vig_free["away_implied"] + vig_free["home_implied"]
                    return {
                        "away_ml": best_away,
                        "home_ml": best_home,
                        "away_implied": vig_free["away_implied"],
                        "home_implied": vig_free["home_implied"],
                        "away_no_vig": vig_free["away_implied"] / total if total else None,
                        "home_no_vig": vig_free["home_implied"] / total if total else None,
                        "source": "sportsgameodds",
                        "timestamp": now_iso(),
                    }
        except Exception as exc:
            logger.warning("fetch_closing_odds SGO failed for %s@%s: %s", away_team, home_team, exc)

    # Fallback to The Odds API
    odds_key = os.getenv("ODDS_API_KEY", "").strip()
    if odds_key:
        try:
            params = {
                "apiKey": odds_key, "regions": "us", "markets": "h2h",
                "oddsFormat": "american", "bookmakers": ",".join(books),
            }
            payload = fetch_json(f"{ODDS_API_BASE}/odds?{parse.urlencode(params)}")
            if isinstance(payload, list):
                parsed = parse_moneyline_oddsapi_payload(payload, bookmakers=books)
                match = parsed.get((target_away, target_home))
                if match and match.get("books"):
                    best_away = match.get("away_best_odds")
                    best_home = match.get("home_best_odds")
                    if best_away is not None and best_home is not None:
                        a_impl = (100.0 / (best_away + 100.0)) if best_away > 0 else abs(best_away) / (abs(best_away) + 100.0)
                        h_impl = (100.0 / (best_home + 100.0)) if best_home > 0 else abs(best_home) / (abs(best_home) + 100.0)
                        total = a_impl + h_impl
                        return {
                            "away_ml": best_away, "home_ml": best_home,
                            "away_implied": a_impl, "home_implied": h_impl,
                            "away_no_vig": a_impl / total if total else None,
                            "home_no_vig": h_impl / total if total else None,
                            "source": "odds_api", "timestamp": now_iso(),
                        }
        except Exception as exc:
            logger.warning("fetch_closing_odds Odds API failed for %s@%s: %s", away_team, home_team, exc)

    return None


def fetch_book_from_source(book: str, source_url: str | None) -> dict[str, Any]:
    source_urls = split_source_urls(source_url)
    if not source_urls:
        return {"book": book, "props": []}
    headers = {"User-Agent": "Mozilla/5.0 DiamondSavant/1.0"}
    props: list[dict[str, Any]] = []
    browser_mode = should_use_browser()

    for source in source_urls:
        try:
            raw_text = fetch_text_browser(source) if browser_mode else fetch_text(source, headers=headers)
        except (error.URLError, TimeoutError, json.JSONDecodeError, ValueError, RuntimeError):
            continue

        try:
            payload = json.loads(raw_text)
            source_name = Path(parse.urlparse(source).path).stem or book
            rows = parse_source_payload(payload, source_name)
            props.extend([
                {
                    "player": row.get("player"),
                    "team": row.get("team"),
                    "opponent": row.get("opponent"),
                    "game_pk": row.get("game_pk"),
                    "prop_type": row.get("prop_type"),
                    "line": row.get("line"),
                    "odds": int(round(safe_float(row.get("odds"), 0.0) or 0.0)),
                }
                for row in rows
                if str(row.get("sportsbook") or "").lower() in {book.lower(), source_name.lower()}
            ])
        except json.JSONDecodeError:
            props.extend(parse_embedded_json_props(raw_text, book))

    return {"book": book, "props": dedupe_book_props(props)}


def fetch_draftkings() -> dict[str, Any]:
    return fetch_book_from_source("draftkings", os.getenv("DK_HR_SOURCE_URL"))


def fetch_fanduel() -> dict[str, Any]:
    source_urls = split_source_urls(os.getenv("FD_HR_SOURCE_URL"))
    if not source_urls:
        return {"book": "fanduel", "props": []}

    props: list[dict[str, Any]] = []
    for page in crawl_fanduel_prop_pages(source_urls):
        props.extend(parse_embedded_json_props(page, "fanduel"))
        props.extend(parse_fanduel_text_props(page))

    if not props:
        return fetch_book_from_source("fanduel", os.getenv("FD_HR_SOURCE_URL"))
    return {"book": "fanduel", "props": dedupe_book_props(props)}


def fetch_all_books(
    bookmakers: list[str] | tuple[str, ...] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    books = tuple(bookmakers or DEFAULT_HR_BOOKS)
    collected: list[dict[str, Any]] = []
    source = None

    # ── Tier 1: SportsGameOdds (1,000 req/hour — primary source) ─────────────
    try:
        sgo_payload = fetch_books_via_sportsgameodds(books)
        collected = [book for book in sgo_payload.get("books", []) if book.get("props")]
        if collected:
            source = sgo_payload.get("source")
    except Exception:
        collected = []

    # ── Tier 2: The Odds API (500 req/month — quota-preserving fallback) ──────
    if not collected:
        try:
            api_payload = fetch_books_via_odds_api(books, api_key=api_key)
            collected = [book for book in api_payload.get("books", []) if book.get("props")]
            if collected:
                source = api_payload.get("source")
        except Exception:
            collected = []

    if not collected:
        fallback_map = {
            "draftkings": fetch_draftkings,
            "fanduel": fetch_fanduel,
        }
        for book in books:
            fetcher = fallback_map.get(book.lower())
            if not fetcher:
                continue
            try:
                result = fetcher()
            except Exception:
                result = {"book": book, "props": []}
            if result.get("props"):
                source = source or "sportsbook_scrape"
                collected.append({
                    "book": result.get("book") or book,
                    "props": dedupe_book_props(result.get("props") or []),
                })

    cleaned_books = []
    for book_payload in collected:
        book_name = str(book_payload.get("book") or "").lower() or "unknown"
        cleaned_props = dedupe_book_props(book_payload.get("props") or [])
        if not cleaned_props:
            continue
        cleaned_books.append({
            "book": book_payload.get("book"),
            "props": cleaned_props,
        })

    if collected and not cleaned_books:
        logger.warning("All fetched HR props were filtered out as inactive/invalid")

    return {
        "timestamp": now_iso(),
        "books": cleaned_books,
        "source": source or "none",
    }


def scan_hr_prop_market(
    sources: list[Any],
    spread_threshold: float = DEFAULT_MARKET_SPREAD_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int | None], dict[str, Any]]]:
    entries = filter_valid_bettable_props(collect_normalized_odds(sources), context="scan_hr_prop_market")

    deduped: dict[tuple[str, int | None, str], dict[str, Any]] = {}
    for entry in entries:
        key = (
            normalize_player_name(entry.get("player")),
            entry.get("game_pk"),
            str(entry.get("sportsbook") or "").lower(),
        )
        existing = deduped.get(key)
        if existing is None or safe_float(entry.get("odds"), -9999) > safe_float(existing.get("odds"), -9999):
            deduped[key] = entry

    grouped: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for entry in deduped.values():
        grouped[(normalize_player_name(entry.get("player")), entry.get("game_pk"))].append(entry)

    market = {}
    normalized_rows = []
    for key, books in grouped.items():
        odds_list = [safe_float(book.get("odds")) for book in books if safe_float(book.get("odds")) is not None]
        if not odds_list:
            continue
        odds_values = [float(o) for o in odds_list]
        max_odds = max(odds_values)
        min_odds = min(odds_values)
        avg_odds = sum(odds_values) / len(odds_values)
        best_books = [book.get("sportsbook") for book in books if safe_float(book.get("odds")) == max_odds]
        spread = max_odds - min_odds
        outlier_value = max_odds - avg_odds
        disagreement = spread >= spread_threshold

        base = books[0]
        market[key] = {
            "player": base.get("player"),
            "team": base.get("team"),
            "opponent": base.get("opponent"),
            "game_pk": base.get("game_pk"),
            "prop_type": base.get("prop_type") or "player_home_run_over",
            "line": safe_float(base.get("line"), 0.5),
            "best_odds": max_odds,
            "best_books": best_books,
            "books": [book.get("sportsbook") for book in books],
            "min_odds": min_odds,
            "max_odds": max_odds,
            "avg_odds": round(avg_odds, 2),
            "market_spread": spread,
            "outlier_value": round(outlier_value, 2),
            "is_disagreement_opportunity": disagreement,
            "is_outlier_value": outlier_value >= (spread_threshold / 2.0),
            "entries": books,
        }
        normalized_rows.extend(books)

    return normalized_rows, market
