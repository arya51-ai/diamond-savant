# Advanced No-HR Model

Diamond Savant's No-HR model predicts whether a game will finish with zero home runs by either team.

## Feature Groups

- Pitcher suppression:
  - `away_pitcher_hr_per_pa`, `home_pitcher_hr_per_pa`
  - `away_pitcher_barrel_allowed`, `home_pitcher_barrel_allowed`
  - `away_pitcher_hard_hit_allowed`, `home_pitcher_hard_hit_allowed`
  - `away_pitcher_avg_ev_allowed`, `home_pitcher_avg_ev_allowed`
  - `away_pitcher_whiff_rate_allowed`, `home_pitcher_whiff_rate_allowed`
  - `away_pitcher_flyball_rate`, `home_pitcher_flyball_rate`
  - `away_pitcher_kpct`, `home_pitcher_kpct`
  - `away_pitcher_recent_hr9`, `home_pitcher_recent_hr9`

- Lineup power and contact:
  - `away_lineup_power`, `home_lineup_power`
  - `away_lineup_power_rolling`, `home_lineup_power_rolling`
  - `away_pitch_type_avg`, `home_pitch_type_avg`
  - `away_pitch_type_xwoba`, `home_pitch_type_xwoba`
  - `away_pitch_matchup`, `home_pitch_matchup`
  - `away_team_kpct`, `home_team_kpct`
  - `away_team_hr_per_pa`, `home_team_hr_per_pa`

- Opponent and run environment:
  - `away_team_hr_allowed_per_pa`, `home_team_hr_allowed_per_pa`
  - `park_factor_hand`
  - `weather_boost`
  - `wind_speed_out`
  - `temperature_f`
  - `humidity`
  - `precipitation`
  - `game_temperature`
  - `total_runs_line`
  - `home_win_prob`

- Context and control:
  - `bullpen_fatigue_away`, `bullpen_fatigue_home`
  - `umpire_rating`
  - `umpire_hr_rate`
  - `catcher_abs_score`
  - `catcher_hr_suppression`
  - `is_night_game`
  - `is_dome`
  - `is_playoff`
  - `is_abs`

## Data Sources

- MLB StatsAPI schedule, lineups, starters, rosters, and boxscores
- pybaseball / Statcast expected stats
- FanGraphs batter and pitcher leaderboards
- Local CSV enrichments:
  - expected pitching
  - pitcher HR context
  - batter HR context
  - catcher framing
  - ABS challenge data
  - umpire scorecards

## Training Notes

- The model uses a time-ordered holdout split.
- Class imbalance is handled with `scale_pos_weight`.
- Validation probabilities are isotonic-calibrated before metrics are recorded.
- Retraining writes feature importance, a SHAP-style contribution summary, and a calibration curve into model metadata and the model report.

## Backfill

For older rows created before the richer feature set existed:

```bash
python3 scripts/backfill_no_hr_features.py
```

This script fills missing advanced No-HR features from existing historical columns using conservative derived estimates so retraining can start immediately while future daily runs populate the full fields directly.
