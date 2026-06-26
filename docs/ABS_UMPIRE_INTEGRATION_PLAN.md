# ABS + Umpire Integration — Implementation Plan

> **Status:** PLAN ONLY (no code changes yet). Two chapters, separate but fluid — they
> share one data foundation (pitch-level Statcast) and one interaction (ABS *modulates*
> how much umpires matter). Designed to backfill the full 2026 season point-in-time and
> auto-apply to every future game.
> **Generated:** 2026-05-30.

---

## Grounding — what exists today (verified)
| Asset | State | Implication |
|---|---|---|
| `is_abs` (feature in `NO_HR_FEATURE_COLUMNS`) | constant `1.0`, 1% fill | placeholder — no real signal |
| `catcher_abs_score` (ML + no_hr feature) | constant `0.5`, 1% fill | placeholder |
| `umpire_rating` / `umpire_hr_rate` (historical_games) | **92% filled**, 61/50 distinct | real-ish foundation to build on |
| `umpire_stats` table | exists but `payload_json = '{}'` (empty cache) | scaffold; tendency engine never built |
| Assignment fetch | `fetch_mlb_data` phase-3 reads boxscore `officials` (home-plate ump) | works — reuse it |
| Pitch-level Statcast | **does not exist** (only season aggregates in `statcast_*`) | **the missing shared foundation** |

**Key consequence:** both chapters need the same new thing — a pitch-level ingest — so we build it **once** (Phase 0) and both features draw from it.

---

## SHARED FOUNDATION (Phase 0) — pitch-level ingest + point-in-time discipline

1. **New ingest `scripts/ingest_pitches.py`** — pull Baseball Savant pitch-level data by date
   (same CSV-search mechanism `fetch_mlb_data` already uses). Fields we need per pitch:
   `game_pk, game_date, pitcher, batter, stand, p_throws, balls, strikes, plate_x, plate_z,
   sz_top, sz_bot, description (called_strike/ball/…), type, zone, delta_run_exp`, and the
   **ABS challenge fields** (challenged flag, challenger, overturned, pre/post call).
2. **Storage strategy (volume-aware):** a full season ≈ 700 games × ~290 pitches ≈ **200k+ rows**.
   - Land raw pitches in a `pitch_events` table **with a retention window** (e.g. rolling 45 days), and
   - **immediately roll up** into durable per-game aggregates so we never depend on keeping all raw pitches:
     `umpire_game_calls`, `abs_game_summary`, `pitcher_framing_game` (defined below).
   This keeps the DB lean while preserving everything the models need.
3. **Point-in-time rule (non-negotiable — same discipline as the pitcher backfill):** every
   per-entity metric used for game *G* must aggregate only pitches **before** *G*'s first pitch.
   Process chronologically; snapshot-before-update. No leakage.
4. **Cache to disk** (`storage/cache/pitches/{date}.parquet`) so re-runs/backfills are instant.
5. **Daily automation hook:** add a step in the `run_all.py` / `start.command` pipeline:
   `grade → ingest_pitches(yesterday) → fetch → retrain → predict`. Going forward this runs
   automatically; the season simply accumulates.

---

# CHAPTER 1 — ABS (Automated Ball-Strike) Integration

### 1.1 What ABS is in 2026 & why it matters for betting
MLB's 2026 regular season uses the **ABS challenge system**: the home-plate umpire calls
every pitch, but each team has a limited number of challenges; challenged pitches are
re-judged instantly by the automated zone and overturned if the ump missed. So:
- Umpires **still matter** (they call ~99% of pitches) — but **egregious misses get erased**,
  which **compresses umpire variance** and slightly shrinks the value of **catcher framing**.
- Betting-relevant effects flow mostly through the **run/strikeout environment**, not directly
  through win/loss: **K%**, **BB%**, **NRFI**, and **totals** are where ABS moves the needle.

### 1.2 Data → metrics (built from Phase-0 pitch data)
Per game, compute & store in **`abs_game_summary`**:
- `abs_challenges`, `abs_overturn_rate`, `abs_net_called_strikes_shifted` (how many ball/strike
  flips the challenges produced) and the resulting `abs_run_exp_shift`.
- `abs_framing_neutralized` — share of a battery's *borderline* called strikes that ABS would/did
  reverse (the framing value ABS removes).
Per pitcher (rolling, point-in-time) in **`pitcher_framing_game`**:
- `framing_runs_at_risk` — run value the pitcher gains from borderline calls (what ABS threatens).

### 1.3 Feature engineering (wire into the existing slots + new ones)
- Replace the constant **`catcher_abs_score`** with a real value = neutralized framing impact
  (0 = framing fully preserved, 1 = fully neutralized).
- Make **`is_abs`** real per-game (regime: 1 challenge-system, 2 full-ABS if a park/series uses it,
  0 none) — **detect from data, do not hardcode** (post-cutoff; the regime must be read from the
  pitch feed, not assumed).
- New: `pitcher_framing_value_at_risk`, `team_abs_challenge_skill` (challenge win-rate),
  `expected_k_shift_abs`, `expected_bb_shift_abs`.

### 1.4 ML integration (where it actually helps — honest)
Add ABS features to, in priority order of expected payoff:
1. **K-prop model** & **NRFI model** & **totals** — strikeout/run environment is where ABS lives.
2. **no_hr model** (already has the `is_abs` slot) — minor.
3. **Game-winner (ml)** — *last*; ABS is a few runs at the margin → small win/loss effect.
Retrain via `retrain_models_v2.py --all` after backfill (honest AUC auto-recorded by `_write_db_metadata`).

### 1.5 Backfill (all 2026 so far) & automation
- Run Phase-0 ingest for 2026-03-01 → today; populate `abs_game_summary` + the features on every
  2026 `historical_games` row, point-in-time.
- Going forward: the daily `ingest_pitches(yesterday)` step makes it self-maintaining.

---

# CHAPTER 2 — Umpire Database

### 2.1 What we're building & why
A real per-umpire **tendency database** (today's `umpire_rating` is filled but the engine behind it
is empty). Umpire effects are a well-documented, *real* edge source for **totals/props/NRFI** (less
so moneyline). Tendencies to quantify:
- **CSAE** (Called-Strikes-Above-Expected) → zone size/strictness.
- **K boost / BB boost** (vs league, per game).
- **Run environment** (`runs/9` relative to league) → the existing `umpire_rating`, made rigorous.
- **HR rate** (`umpire_hr_rate`, already a slot) and **consistency** (call variance).
- **Home-team bias** (small but real).

### 2.2 Data → metrics
- **Assignment:** reuse `fetch_mlb_data` phase-3 (`officials` → home-plate ump) — already works.
- **Tendencies:** compute from Phase-0 pitch data. For each called pitch, score it against the
  rulebook zone (`plate_x/z`, `sz_top/bot`) → expected strike prob → CSAE; aggregate per ump.
- Store rolling, point-in-time per-ump metrics in a proper **`umpires`** table (and finally
  populate the `umpire_stats` cache with real `payload_json`).

### 2.3 Feature engineering
Make these real (rolling season-to-date as of each game), replacing the imported defaults:
- `umpire_rating` (run-env percentile), `umpire_hr_rate`, `umpire_k_boost`, `umpire_bb_boost`,
  `umpire_consistency`, `umpire_csae`, `umpire_home_bias`.

### 2.4 ML integration & backfill
- Feed into K-prop / NRFI / totals / no_hr first, then ml. Retrain.
- Backfill: each ump's season-to-date tendencies as of every 2026 game (point-in-time), written to
  `historical_games`. Min-sample shrinkage toward league average (same empirical-Bayes approach as
  the pitcher backfill) so early-season/low-sample umps don't produce extreme values.
- Automation: daily assignment + rolling tendency update from the same pitch ingest.

---

# SYNTHESIS — how ABS × Umpires interlock (the "fluid" part)

1. **The interaction feature (the whole point):**
   `effective_umpire_impact = umpire_tendency × (1 − abs_neutralization_factor)`
   Under the challenge system, `abs_neutralization_factor` is *partial* (only challenged pitches get
   reversed, ~limited challenges/game at ~50% success) → umpires still matter, but less. Under any
   full-ABS regime it → ~1 (umpire ball/strike effect ≈ 0). **The model should learn the umpire's K/BB/run
   effect scaled down by how much ABS erases it that game.**
2. **Catcher framing is the shared casualty:** `catcher_abs_score` (ABS) and `umpire_csae` (umpire)
   both describe the borderline-call economy — ABS neutralization should also down-weight framing in
   the pitcher/lineup scores.
3. **One pipeline, two outputs:** a single Phase-0 pitch ingest feeds *both* the umpire tendency engine
   and the ABS metrics; one daily job; one point-in-time backfill pass over 2026.

---

# COMBINED PHASED ROLLOUT
| Phase | Work | Output | Risk |
|---|---|---|---|
| **0** | `ingest_pitches.py` + `pitch_events` + per-game rollups + disk cache | shared pitch data | volume/perf |
| **1** | Umpire tendency engine → `umpires` table + real features (build on existing 92% foundation = fastest win) | real `umpire_*` | name-matching |
| **2** | ABS metrics → `abs_game_summary` + real `is_abs`/`catcher_abs_score` + new ABS features | real ABS signal | regime detection |
| **3** | Interaction feature + framing down-weight; backfill all 2026 point-in-time | enriched `historical_games` | leakage |
| **4** | `retrain_models_v2.py --all`; **backtest + calibration** to measure honest lift; wire daily automation | retrained models + auto-pipeline | — |

# HONEST EXPECTATIONS & RISKS
- **Where the lift is:** K props, NRFI, totals, run-environment markets — **not** primarily the
  moneyline. A realistic gain is sharper *calibration* on those markets, not a leap in game-winner AUC
  (still bounded ~0.54). Say so; don't oversell.
- **Leakage** is the #1 technical risk → strict point-in-time aggregation (chronological, snapshot-before-update).
- **Regime detection:** 2026 ABS rules are post-training-cutoff — derive the per-game regime from the
  pitch feed, never hardcode an assumption.
- **Volume:** 200k+ pitches/season → roll up to per-game aggregates, retain raw pitches on a window.
- **Sample size:** early-season umpires need shrinkage toward league average (reuse the empirical-Bayes
  pattern from `scripts/backfill_pitcher_features.py`).
- **Sources:** all browser/CSV-fetchable from Baseball Savant + MLB StatsAPI (consistent with the
  project's no-paid-feed constraint).
