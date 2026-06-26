# Diamond Savant — Codebase Knowledge (Brain Dump)

> Master onboarding document for engineers and LLMs. Self-contained: you can
> understand and safely change this system from this file alone. Every claim
> ties to a real file/function. Produced via the 6-phase deep-analysis protocol.
>
> **Generated:** 2026-05-30 · **Repo root:** `/Users/arya/Desktop/DIAMOND SAVANT`
> **Heads-up:** §4 "Gotchas" is mandatory reading before touching model or prediction code.

---

## 1) High-Level Overview

**What it is.** Diamond Savant is a single-machine **MLB betting decision-support system**. Each day it pulls the live MLB slate + odds + Statcast/weather, runs a set of trained models, and renders a dark "live board" dashboard with: **moneyline value signals** (model probability vs market, with edge/EV/Kelly), **home-run / hits / RBI / strikeout player props**, **NRFI** (no-run-first-inning), bankroll/CLV performance tracking, and supporting player/pitcher/lineup/weather context.

**Domain / users.** Sports betting analytics; a single power-user (the owner) plus an investor-demo audience. Not multi-tenant in practice (one `users` row, optional JWT auth).

**Tech stack.**
- **Backend:** Python 3.14, **FastAPI** (`ds_server.py`) served by **uvicorn** on port 8000.
- **ML:** scikit-learn `CalibratedClassifierCV` wrapping a **`VotingClassifier`** ensemble of **XGBoost + LightGBM**; **Optuna** HPO; a custom **simulated-annealing feature selector** (`SAFeatureSelector`); persisted as **joblib** `.pkl`.
- **Data:** **SQLite** (`storage/db/ds_predictions.db`, 24 tables). Pandas for transforms.
- **Frontend:** ONE self-contained file `frontend/html/DiamondSavant_Ultimate.html` (~4.8k lines) — vanilla JS (ES2020+), inline CSS, Chart.js + Google Fonts via CDN. No build step, no framework.
- **External APIs:** MLB StatsAPI, the-odds-api, SportsGameOdds, open-meteo/wttr (weather), Baseball Savant (Statcast CSV), FanGraphs (currently 403).

**Architecture type.** A **batch ML pipeline** (fetch → predict → persist → export JSON) + a **read-mostly API/serving layer** (FastAPI reads the SQLite DB and the JSON export) + a **fat client** (the HTML hydrates from one `/api/dashboard` call, with cached-export and local-data fallbacks). State lives in SQLite + two generated artifacts in `frontend/exports/`.

**Top-level modules (lines):**
| File | Lines | Role |
|---|---|---|
| `make_predictions.py` | 5905 | **The engine.** Builds features, runs models, computes edges/Kelly, writes export + DB. |
| `fetch_mlb_data.py` | 3126 | Daily data fetcher → writes `ds_player_data.js` + populates DB tables. |
| `ds_server.py` | 2629 | FastAPI app: serves dashboard + ~35 API routes. |
| `odds_ingest.py` / `free_odds_ingest.py` | 1393 / 1159 | Paid + free odds normalization/ingest. |
| `hr_props_engine.py` | 1064 | Home-run prop model + market matching. |
| `retrain_models_v2.py` | 987 | Trains all 7 models (Optuna + SA + calibration). |
| `features.py` | 589 | Feature-column definitions + feature-vector builders. |
| `grade_and_learn.py` | 455 | Grades completed games, appends to `historical_games`. |
| `run_all.py` | 201 | Orchestrator: migrate → fetch → retrain → predict. |
| `paths.py` | 80 | Centralized path constants. |

**Main features & business purpose** (detail in §3):
1. **Moneyline value signals** — find sides where model win-prob > market implied (edge), size with fractional Kelly. *Core product.*
2. **Player props** (HR / hits / RBI / K) — per-player over/under probabilities vs prop odds.
3. **NRFI** — no-run-first-inning market.
4. **Performance / CLV tracking** — bankroll sim, closing-line-value, ROI vs -110.
5. **Context surfaces** — probable pitchers, projected lineups, weather, park, umpire, bullpen fatigue, player DB.
6. **Calibration report** — honest model-quality eval (`/calibration_report.html`).

---

## 2) System Architecture

### Data flow (daily pipeline → serving)

```mermaid
flowchart LR
  subgraph External
    MLB[MLB StatsAPI]
    ODDS[the-odds-api / SportsGameOdds]
    WX[open-meteo / wttr]
    SC[Baseball Savant Statcast]
  end
  MLB & SC & WX --> FETCH[fetch_mlb_data.py]
  FETCH -->|writes| PJS[(frontend/exports/ds_player_data.js)]
  FETCH -->|upserts| DB[(storage/db/ds_predictions.db)]
  PJS --> PRED[make_predictions.py]
  ODDS --> PRED
  MODELS[(storage/models/*_latest.pkl)] --> PRED
  PRED -->|writes| EXPORT[(frontend/exports/ds_value_signals.json)]
  PRED -->|persists predictions/bets/odds| DB
  GRADE[grade_and_learn.py] -->|append completed games| DB
  DB --> RETRAIN[retrain_models_v2.py]
  RETRAIN -->|joblib dump + repoint *_latest symlink| MODELS
  RETRAIN -->|honest metrics| DB
  EXPORT & DB --> SERVER[ds_server.py FastAPI :8000]
  SERVER -->|/api/dashboard| UI[DiamondSavant_Ultimate.html]
```

### Canonical daily run (`run_all.py`, `start.command`, `retrain.command`)
```
1. grade_and_learn.py --date <yesterday>   # grade results, append to historical_games
2. fetch_mlb_data.py  --date <today>        # schedule/pitchers/lineups/statcast → ds_player_data.js + DB
3. retrain_models_v2.py --all               # ~7-9 min; retrains 7 models, repoints *_latest symlinks
4. make_predictions.py --date <today>       # live odds + models → ds_value_signals.json + DB
# server serves the dashboard the whole time; user refreshes
```

### Serving request flow
```mermaid
sequenceDiagram
  participant B as Browser (HTML)
  participant S as ds_server.py
  participant D as SQLite + ds_value_signals.json
  B->>S: GET /  (single HTML file)
  B->>S: GET /api/dashboard
  S->>D: read predictions, value_signals, props, games, players, performance
  S-->>B: 1 JSON payload (~1.3MB)
  B->>B: render tabs/cards; if fetch fails → buildFallbackDashboard() from cached export/local data
```

### Cross-cutting concerns
- **Config/secrets:** `.env` (loaded via `paths.py`/dotenv). Keys: `ODDS_API_KEY`, `SPORTSGAMEODDS_API_KEY`, `WEATHER_API_KEY`, `JWT_SECRET`, `DS_REQUIRE_AUTH`, `DISCORD_WEBHOOK_URL`, `DATA_DIR`.
- **Auth:** optional JWT (`/auth/register`, `/auth/login`); gated by `DS_REQUIRE_AUTH`. Single `users` row in practice.
- **Logging:** `setup_logging()` (make_predictions), `storage/logs/*`. `run_all.py` posts a Discord summary if `DISCORD_WEBHOOK_URL` set.
- **Caching:** free-odds cache (`free_odds_ingest`), boxscore disk cache (`storage/cache/boxscores/`), sessionStorage on the client. SQLite `PRAGMA journal_mode=WAL`, `busy_timeout` used by long writers.
- **Resilience:** every external fetch has a fallback tier; the UI degrades to cached export → local player DB.

---

## 3) Feature-by-Feature

### 3.1 Moneyline value signals (core)
- **Entry:** `/api/value-signals`, `/api/dashboard` (`value_signals`, `all_ml_signals`); UI "Moneyline Signals" section.
- **How:** `make_predictions.build_model()` builds a 35-feature vector per game (`features.ML_FEATURE_COLUMNS`) from live data via the rating functions (`team_strength`, `starter_rating`, `bullpen_rating`, `recent_form_rating`, lineup/pitch-matchup scorers). The trained, calibrated `ml_model_latest.pkl` (loaded by `load_trained_model()` → `_load_pkl()`) produces `home_win_prob`. `evaluate_games()` compares to no-vig market (`remove_vig`, `american_to_implied`), computes `edge`, `expected_value`, `fractional_kelly`; `select_top_bets()` filters by `--min-edge`/`--min-prob` and sizes stakes.
- **Interactions:** feeds bankroll/CLV (`bets`, `bankroll_history`), persisted via `persist_predictions`/`upsert_bets`; consumed by the UI confidence badges.

### 3.2 Player props — HR / hits / RBI / K
- **Entry:** `/api/hr-props`, `/api/hit-props`, `/api/rbi-props`; UI prop sections.
- **How:** `hr_props_engine.py` (`load_hr_prop_model`, `predict_hr_prop_probability`) + `make_predictions.generate_batter_props()` / `predict_prop_model_probability()` build per-player feature rows (`HR/HITS/RBI/K_PROP_FEATURE_COLUMNS`), score via the prop `.pkl`s, then **calibrate** (`calibrate_prop_probability` blends model prob with observed base rate by sample size) and match to prop odds.
- **⚠️ Reliability:** prop models are trained on **tiny datasets** (12–80 graded rows). Treat outputs as experimental (see §4).

### 3.3 NRFI
- **Entry:** part of predictions/props payload. `nrfi_model_latest.pkl`, features `NRFI_PROP_FEATURE_COLUMNS`. Honest AUC ≈ 0.53.

### 3.4 Performance / CLV / bankroll
- **Entry:** `/api/performance`, `/api/performance/history`, `/api/streak`.
- **How:** `settle_bets_and_bankroll()`, `update_closing_lines()` (CLV), `confidence_multiplier()`. Tables: `bets`, `bankroll_history`, `clv_summary`, `market_odds_snapshots`.

### 3.5 Context surfaces (games, lineups, weather, players)
- **Entry:** `/api/games`, `/api/live-all`, `/api/weather`, `/api/player-data`, `/api/core-data`.
- **How:** `fetch_mlb_data.py` builds the player/pitcher/team/lineup/weather objects → `ds_player_data.js`; UI renders game cards, projected lineups (`buildProjectedLineup`), scout cards, weather pills.

### 3.6 Calibration report (model honesty)
- **Entry:** `/calibration_report.html` (route in `ds_server.py`), generated by `scripts/calibration_report.py`.
- **How:** evaluates `ml_model_latest.pkl` on the most-recent 20% holdout; reliability diagram, ECE/MCE, Brier decomposition, calibration slope/intercept, stability segments.

### Cross-feature map
`fetch_mlb_data` → `ds_player_data.js` → (`make_predictions` ⇄ models ⇄ odds) → `ds_value_signals.json` + DB → `ds_server` → UI. `grade_and_learn` closes the loop into `historical_games` → `retrain_models_v2` → models.

---

## 4) Nuances, Subtleties & Gotchas — READ BEFORE CHANGING CODE

1. **Model artifacts are joblib, not pickle.** All `.pkl` are `joblib.dump({"model","feature_names","calibrator"})`. **Always load via `_load_pkl()` (joblib-first), never bare `pickle.load`.** A bare `pickle.load` in `load_trained_model()` silently failed for weeks → the moneyline ran a naive `0.5 + 0.02*(starter_diff)` fallback and the trained model was never used (fixed 2026-05-30). If predictions look suspiciously flat, check this first.

2. **The model is honest but has no market edge.** Game-winner AUC ≈ **0.54** (large holdout), **well-calibrated** (ECE ~3%, slope ~0.88) but **near-zero resolution** (Brier resolution ~0.002) — it reproduces the market, edge vs real odds ≈ 0.04–0.1%. **Do not present >55% accuracy or "guaranteed" edge.** The `-110 ROI proxy` looks positive only because it ignores that favorites cost -140/-190.

3. **`historical_games` feature history is the spine — and was mostly empty.** 9,635 rows (2023→present, 125 cols), but pitcher/bullpen/odds columns were ~1% filled until backfilled (`scripts/backfill_pitcher_features.py`, point-in-time from box scores, with empirical-Bayes shrinkage + clamp to live scale). Backfilling them did **not** move AUC — the ceiling is inherent, not a data gap.

4. **Live Statcast gap.** The 4 `*_sc_barrel_pct/_sc_ev95_pct` features default neutral at predict time because **0/30 of current probable SPs match `statcast_pitcher_stats`** (stale/name-mismatch for the current season). Training match is 97.7%; live is ~0%.

5. **`retrain_models_v2.py` now auto-writes `model_metadata`** (via `_write_db_metadata`). Before, the table showed a **fake AUC=1.0**; `/health` and the UI read this table, so keep the auto-write intact or the dashboard regresses to vanity metrics.

6. **`ML_NEUTRAL_DEFAULTS` is a `set`, not a dict** (intentional — `coerce_feature_row` defaults set-members to 0.5, others to 0.0). `NO_HR_NEUTRAL_DEFAULTS` *is* a dict. Don't "fix" the set.

7. **Calibration is isotonic** (`CalibratedClassifierCV(method="isotonic", cv=3)`) → predictions land on **plateaus** (many games share an identical prob). That's expected, not a bug.

8. **Prop datasets are tiny** (`storage/datasets/*`: hits 64, k 56, rbi 78, hr 210 rows). AUCs like hits 0.94 are noise on n=13 test. Grade more before trusting.

9. **Browser-only frontend contract.** Single file, vanilla JS, CDN libs only. NO npm/build/framework, NO `localStorage` (use `sessionStorage`). Every `fetch()` must keep a fallback (`buildFallbackDashboard`). The design system is a token-override layer near the end of `<style>` ("Refined Sportsbook Terminal" — amber accent, Bricolage Grotesque / JetBrains Mono).

10. **FanGraphs 403.** `fetch_mlb_data` FanGraphs leaderboard calls return 403; bat speed / season OPS / SP WHIP fall back. Not fatal, but those features are weak/empty live.

11. **Two prediction "modes".** `build_model()` uses the trained model when loaded, else a deterministic fallback. `--skip-odds` runs model-only. The deterministic `matchup_score` is computed for the UI breakdown even when the trained model drives the probability.

---

## 5) Technical Reference & Glossary

### Glossary
- **CLV** — Closing Line Value: did you beat the closing odds (proxy for skill). **Edge** — model prob − no-vig implied. **EV** — expected value of a unit bet. **Fractional Kelly** — stake = fraction × full-Kelly. **No-vig / remove_vig** — strip the bookmaker margin to get fair prob. **NRFI** — No Runs First Inning. **Brier / reliability / resolution / ECE** — calibration metrics. **Resolution** — how much the model separates outcomes from the base rate (this model's weak point).

### Key models (`storage/models/*_latest.pkl`, symlinks → timestamped files)
`ml` (game winner), `no_hr`, `nrfi`, `hr_prop`, `hits_prop`, `k_prop`, `rbi_prop`. Each: `{model: CalibratedClassifierCV(VotingClassifier[xgb,lgbm]), feature_names, calibrator}`.

### The 35 game-winner features (`features.ML_FEATURE_COLUMNS`)
team/starter/lineup/bullpen strength (home+away), pitcher contact-quality, pitch-matchup, bullpen fatigue, recent form, platoon split, pitcher barrel/hard-hit/avg-EV/HR-per-PA/whiff allowed, home-field advantage, umpire rating, catcher ABS score, + 4 Statcast `sc_barrel_pct`/`sc_ev95_pct` (joined from `statcast_pitcher_stats`).

### Database schema (24 tables — core relationships)
```mermaid
erDiagram
  historical_games ||--o{ predictions : "by game_pk/date"
  games ||--o{ predictions : "current slate"
  predictions ||--o{ bets : "selected value signals"
  bets ||--o{ bankroll_history : "settles into"
  games ||--o{ market_odds : "lines"
  market_odds ||--o{ market_odds_snapshots : "movement/CLV"
  players ||--o{ statcast_batter_stats : "by name"
  statcast_pitcher_stats }o--|| historical_games : "enrich at train"
  model_metadata { string model_name int version real auc int training_rows int is_active }
  historical_games { int game_pk string date int result_home_win real home_starter_strength "...125 cols" }
  predictions { string date string team real model_prob real edge_pct string confidence }
  bets { string date real stake real odds string result real pnl }
```
Key tables: **`historical_games`** (training spine, 9,635×125), `games`/`predictions`/`market_odds` (operational), `statcast_pitcher_stats`/`statcast_batter_stats`, `hr_market_odds`/`hr_market_snapshots`, `bets`/`bankroll_history`/`clv_summary`, `model_metadata` (honest metrics, read by `/health`), `teams`/`players`/`standings`/`umpire_stats`.

### Internal API (FastAPI, `ds_server.py`) — 35 routes
Serving: `/`, `/dashboard`, `/ds_value_signals.json`, `/ds_player_data.js`, `/calibration_report.html`, `/admin`, `/legacy`, `/app`.
Data: `/api/dashboard` (the big one), `/api/value-signals`, `/api/predictions` (GET/POST), `/api/games`, `/api/live/{game_pk}`, `/api/live-all`, `/api/odds`, `/api/weather`, `/api/player-data`, `/api/core-data`, `/api/hr-props`, `/api/hit-props`, `/api/rbi-props`, `/api/prop-calibration`, `/api/dual-output`, `/api/performance(+/history)`, `/api/model-info`, `/api/streak`, `/api/manual-odds` (GET/POST), `/api/grade` (POST). Health: `/health`, `/api/health`. Auth: `/auth/register`, `/auth/login`.

### Key external integrations
- **MLB StatsAPI** (`statsapi` pkg + raw): schedule, boxscores, rosters, standings, decisions.
- **the-odds-api** (`ODDS_API_KEY`) + **SportsGameOdds** (`SPORTSGAMEODDS_API_KEY`): moneylines, totals, prop odds. Both verified live.
- **Weather:** open-meteo / wttr (`fetch_weather_context`).
- **Statcast:** Baseball Savant CSVs (expected stats, sprint speed, bat tracking, catcher framing, ABS).

### Run / verify
```bash
cd "/Users/arya/Desktop/DIAMOND SAVANT"
.venv/bin/python3 -m uvicorn ds_server:app --port 8000      # serve (or ./start.command)
.venv/bin/python3 fetch_mlb_data.py --date $(date +%F)       # refresh data
.venv/bin/python3 make_predictions.py --date $(date +%F)     # regenerate signals
.venv/bin/python3 scripts/backtest_model.py                  # honest eval
.venv/bin/python3 scripts/calibration_report.py              # calibration → /calibration_report.html
```

---

## 6) STATE BLOCK

```
INDEX_VERSION: 1  (2026-05-30)
FILE_MAP_SUMMARY (highest-value):
  make_predictions.py(5905) engine/features/edges/export
  fetch_mlb_data.py(3126) daily fetch → ds_player_data.js
  ds_server.py(2629) FastAPI 35 routes
  features.py(589) ML_FEATURE_COLUMNS + builders
  retrain_models_v2.py(987) train 7 models (Optuna+SA+isotonic) + _write_db_metadata
  grade_and_learn.py(455) grade → historical_games
  hr_props_engine.py(1064) HR prop model+market
  scripts/{backfill_pitcher_features,backtest_model,calibration_report,backfill_historical_features}.py
  frontend/html/DiamondSavant_Ultimate.html(~4844) single-file UI
  storage/db/ds_predictions.db (24 tables; historical_games 9635×125)
OPEN_QUESTIONS:
  - Source of historical closing odds (none free) → blocks real CLV backtest.
  - Fix current-season statcast_pitcher_stats name-match (live 0/30).
KNOWN_RISKS:
  - Prop models data-starved (n=12-80); game model ~0.54 AUC, no market edge.
  - Preview/dev server idles out in this env; use bash uvicorn for stability.
GLOSSARY_DELTA: CLV, edge, EV, fractional Kelly, no-vig, NRFI, resolution, ECE.
NEXT_STEPS: refresh today's (May 30) signals via fetch → predict; verify dashboard.
```

**Decisions/Findings:** system is well-engineered and now honest; the ceiling is the market's efficiency, not the code. **Next:** regenerate today's slate.
