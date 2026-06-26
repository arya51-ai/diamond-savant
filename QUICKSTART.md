# Quick Start Guide

Get Diamond Savant running in 5 minutes.

## Prerequisites

- Python 3.8 or higher
- pip
- 500MB free disk space (for database and models)

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/diamond-savant.git
   cd diamond-savant
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements_ds.txt
   ```

4. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

5. **Initialize the database:**
   ```bash
   python3 migrate_db.py
   ```

## Running the Application

### Start the API Server

```bash
python3 ds_server.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

- **Dashboard:** [http://localhost:8000](http://localhost:8000)
- **Legacy Dashboard:** [http://localhost:8000/legacy](http://localhost:8000/legacy)
- **Admin Panel:** [http://localhost:8000/admin](http://localhost:8000/admin)
- **API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

### Run the Full Pipeline

Generate predictions for today's games:

```bash
python3 run_all.py
```

### Fetch Data

Update player data without running predictions:

```bash
python3 fetch_mlb_data.py
```

## API Keys

Diamond Savant requires API keys to fetch live data. Get them from:

1. **Odds Data**: [The Odds API](https://theoddsapi.com/)
2. **Game Odds**: [SportsGameOdds](https://sportsgameodds.com/)
3. **Weather**: [OpenWeatherMap](https://openweathermap.org/) or similar

Add them to your `.env` file:

```
ODDS_API_KEY=your_key_here
SPORTSGAMEODDS_API_KEY=your_key_here
WEATHER_API_KEY=your_key_here
```

## Common Tasks

### Update Models

Retrain all models on historical data:

```bash
python3 retrain_models.py
```

### Check Model Performance

View calibration reports:

```bash
open models/reports/model_report.txt  # macOS
xdg-open models/reports/model_report.txt  # Linux
# Or browse to http://localhost:8000/calibration_report.html
```

### Reset Database

Clear all data and start fresh:

```bash
rm storage/db/ds_predictions.db
python3 migrate_db.py
```

### Run Tests

Verify everything is working:

```bash
python3 -m pytest tests/
```

## Troubleshooting

### "Module not found" errors
Make sure your virtual environment is activated:
```bash
source .venv/bin/activate
```

### "API key invalid" errors
Check your `.env` file has valid API keys from the providers listed above.

### Empty predictions
Wait for `fetch_mlb_data.py` to complete. MLB doesn't have games every day.

### Database locked
Try restarting the server:
```bash
# Stop the current process (Ctrl+C)
python3 ds_server.py
```

## Next Steps

1. Read [README.md](README.md) for comprehensive documentation
2. Check [CONTRIBUTING.md](CONTRIBUTING.md) to contribute
3. Review [docs/](docs/) for technical deep dives
4. Explore API endpoints at [http://localhost:8000/docs](http://localhost:8000/docs)

## Getting Help

- Check [docs/](docs/) for technical documentation
- Open an [issue](../../issues) for bugs or feature requests
- See [SECURITY.md](.github/SECURITY.md) for security vulnerabilities

Happy analyzing! 🎯
