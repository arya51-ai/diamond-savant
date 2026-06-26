# Diamond Savant

Diamond Savant is a production-oriented MLB sports analysis platform with:

- daily MLB snapshot generation and player enrichment
- ML, HR, Hits, RBI, K, NRFI, and No-HR model surfaces
- retraining, calibration, migration, backup, and rollback tooling
- a FastAPI backend with health/admin visibility
- a modular static frontend at `/` and the richer legacy dashboard at `/legacy`

Current version: `3.0.0`

## Project Layout

The repo is now organized to be easier for both developers and LLMs to navigate:

- `frontend/html/`: primary dashboard HTML files and legacy UI variants
- `frontend/static/`: modular frontend assets
- `frontend/exports/`: generated `ds_player_data.js` and `ds_value_signals.json`
- `storage/db/`: SQLite databases
- `storage/logs/`: runtime logs
- `storage/backups/`: automatic DB backups
- `storage/manual_odds/`: manual odds inputs and HR odds snapshots
- `models/artifacts/`: versioned trained models
- `models/datasets/`: training datasets
- `models/reports/`: calibration plots and model reports
- `docs/`: project documentation and release notes
- `skills/`: local workflow skills

## Setup

```bash
git clone https://github.com/yourusername/diamond-savant.git
cd diamond-savant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_ds.txt
cp .env.example .env
python3 migrate_db.py
```

Important environment variables:

- `ODDS_API_KEY`
- `SPORTSGAMEODDS_API_KEY`
- `WEATHER_API_KEY`
- `JWT_SECRET`
- `DS_REQUIRE_AUTH`
- `DISCORD_WEBHOOK_URL`
- `DS_LOG_LEVEL`
- `DATA_DIR`

## Running The Pipeline

```bash
python3 run_all.py
```

Useful variants:

- `python3 run_all.py --dry-run`
- `python3 run_all.py --skip-fetch`
- `python3 run_all.py --skip-retrain`
- `python3 run_all.py --skip-predict`
- `python3 run_all.py --serve`
- `python3 run_all.py --test`

What `run_all.py` does:

1. applies pending migrations
2. fetches MLB data and regenerates `ds_player_data.js`
3. creates a timestamped database backup before retraining
4. retrains/calibrates models when enabled
5. builds `ds_value_signals.json`
6. optionally starts the FastAPI server

## Running The App

```bash
python3 ds_server.py
```

Open:

- Dashboard: [http://localhost:8000](http://localhost:8000)
- Legacy dashboard: [http://localhost:8000/legacy](http://localhost:8000/legacy)
- Admin: [http://localhost:8000/admin](http://localhost:8000/admin)
- OpenAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Authentication

Authentication is controlled by `DS_REQUIRE_AUTH`.

- `false`: local development can access protected endpoints without a token
- `true`: API endpoints require a bearer token from `/auth/login` or `/auth/register`

Example:

```bash
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","password":"supersecret"}'
```

## Main API Endpoints

- `GET /health`: health + version + model metadata + warnings
- `GET /api/dashboard`: unified dashboard payload
- `GET /api/performance/history`: 7-day performance metrics and model accuracy
- `GET /api/weather?lat=...&lon=...`: live weather with fallback
- `GET /api/manual-odds`
- `POST /api/manual-odds`
- `GET /api/value-signals`
- `GET /api/hr-props`
- `GET /api/hit-props`
- `GET /api/rbi-props`
- `GET /api/model-info`

## Static Frontend

The modular frontend lives in:

- [index.html](frontend/static/index.html)
- [styles.css](frontend/static/styles.css)
- [app.js](frontend/static/app.js)

It focuses on:

- value signals
- HR props
- hit/RBI boards
- 7-day performance chart
- health/warnings
- optional auth

The legacy full-detail UI remains at [DiamondSavant_Ultimate.html](frontend/html/DiamondSavant_Ultimate.html).

## Data Generation

Generate the player snapshot directly:

```bash
python3 fetch_mlb_data.py
```

Or through the wrapper:

```bash
python3 generate_player_data.py
```

Generate predictions:

```bash
python3 make_predictions.py
```

Retrain:

```bash
python3 retrain_models.py
```

Backfill advanced No-HR features for older history and retrain only that model:

```bash
python3 scripts/backfill_no_hr_features.py
python3 retrain_models.py --force --model no_hr
```

Rollback:

```bash
python3 rollback_model.py ml 3
```

## Docker

Build and run:

```bash
docker build -t diamond-savant .
docker run --env-file .env -p 8000:8000 diamond-savant
```

Development compose stack:

```bash
docker compose up --build
```

`docker-compose.yml` includes an app service and a PostgreSQL service for future DB migration work, while the current code still defaults to SQLite for local simplicity.

## Tests

```bash
python3 -m pytest tests/
```

Current coverage includes:

- feature defaults
- model artifact resolution
- migrations
- auth/manual-odds flow
- health/dashboard endpoint shape
- No-HR feature backfill and training smoke coverage

## Troubleshooting

- Missing CSVs: `fetch_mlb_data.py` logs a warning and continues with defaults.
- Missing tables: run `python3 migrate_db.py`.
- Empty odds: save manual Hit/RBI odds through the dashboard or `POST /api/manual-odds`.
- Blank front page panels: `ds_value_signals.json` and `/api/dashboard` now fall back to model-only ML and HR surfaces when no bettable rows exist.
- Weather unavailable: the backend returns a static fallback payload when the weather provider or network is unavailable.

## Advanced No-HR Model

The No-HR model now uses a wider game-context feature set than the original prototype. In addition to pitcher HR suppression and lineup power, it includes:

- pitcher flyball rate, K%, recent HR/9, and contact-quality suppression
- team K%, team HR/PA, and team HR-allowed/PA context
- rolling lineup power
- umpire HR tendency and catcher HR suppression
- wind out, temperature, humidity, precipitation, dome/night flags, and playoff context

Training notes:

- `historical_games` stores these features for both live prediction and retraining
- missing values fall back to neutral defaults so older rows remain usable
- retraining applies isotonic calibration and writes metrics plus top features to [model_report.txt](model_report.txt)
- the No-HR calibration curve is saved as [no_hr_calibration.png](no_hr_calibration.png)

Prediction/export notes:

- every game payload in [ds_value_signals.json](ds_value_signals.json) now includes `no_hr_prob`
- if live HR or ML odds are unavailable, exports still include model-ranked fallback rows so the frontend remains actionable instead of blank

## Important Paths

- [run_all.py](run_all.py)
- [ds_server.py](ds_server.py)
- [fetch_mlb_data.py](fetch_mlb_data.py)
- [make_predictions.py](make_predictions.py)
- [retrain_models.py](retrain_models.py)
- [migrate_db.py](migrate_db.py)
- [utils.py](utils.py)
- [migrations](migrations)
- [tests](tests)
- [logs](logs)
- [backups](backups)
