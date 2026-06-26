# Data CSV Inputs

Diamond Savant will look for these optional CSVs in this folder and merge them into the daily snapshot during `fetch_mlb_data.py`.

## Currently supported

### `expected_stats.csv`
Used mainly for pitcher expected-against context.

Expected columns:
- `last_name, first_name`
- `player_id`
- `pa`
- `est_ba`
- `est_slg`
- `est_woba`
- `xera`
- `era_minus_xera_diff`

### `homeruns_pitchers.csv`
Pitcher home-run allowed / expected home-run context.

Expected columns:
- `player`
- `player_id`
- `hr_total`
- `xhr`
- `xhr_diff`
- `avg_hr_trot`
- `no_doubter_per`
- `doubters`
- `mostly_gone`
- `no_doubters`

### `homeruns_batters.csv`
Batter home-run power / expected home-run context.

Expected columns:
- `player`
- `player_id`
- `hr_total`
- `xhr`
- `xhr_diff`
- `avg_hr_trot`
- `no_doubter_per`
- `doubters`
- `mostly_gone`
- `no_doubters`

## Optional future CSVs

### `pitcher_statcast_against.csv`
If present, Diamond Savant will merge these fields into pitcher records and build an `allowed_stats` dictionary in the daily snapshot.

Suggested columns:
- `player` or `pitcher`
- `player_id` or `pitcher_id`
- `season` or `year`
- `barrel_allowed`
- `hard_hit_allowed`
- `avg_ev_allowed`
- `launch_angle_allowed`
- `hr_per_pa_allowed`
- optional pitch-usage columns:
  - `fastball_usage`
  - `sinker_usage`
  - `slider_usage`
  - `changeup_usage`
  - `curveball_usage`
  - `cutter_usage`
  - or `primary_pitch`

### `batter_pitch_type_splits.csv`
If present, Diamond Savant will merge pitch-type matchup fields into player records and build a `pitch_type_splits` dictionary in the daily snapshot.

Suggested columns:
- `player` or `batter`
- `player_id` or `batter_id`
- `season` or `year`
- `pitch_type`
- `avg`
- `xwoba`
- `woba`
- `ops`
- `whiff`

Supported pitch types:
- `FF`
- `SI`
- `SL`
- `CH`
- `CU`
- `FC`

## Seasonal refresh

At the start of a new season:
1. Replace the CSVs with fresh exports using the same filenames.
2. Keep the newest season in the file, or include multiple seasons with a `season`/`year` column. Diamond Savant will use the most recent season and average duplicate rows from that season.
3. Run:

```bash
cd "/Users/arya/Desktop/DIAMOND SAVANT"
python3 fetch_mlb_data.py
python3 make_predictions.py
```

If a file is missing, the loader skips it and keeps running.
