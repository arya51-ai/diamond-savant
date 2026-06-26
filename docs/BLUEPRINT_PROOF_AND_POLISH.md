# Diamond Savant — "Proof & Polish" Update Blueprint

**Authored:** 2026-05-31 · 

## Thesis (honest, non-negotiable)
The game-winner model sits at AUC ~0.54 — well-calibrated but near-zero resolution. That ceiling is
real and squeezing the estimator is low-ROI. **The win is not a bigger model — it's proving and
disciplining the edge we have.** This update turns an honest analyzer into a *self-proving* betting
framework via: market-blended probabilities, closing-line-value (CLV) proof, disciplined bet
selection, and per-pick explainability. No step promises >55% or "profit." Every number ships with
its caveat.

Priority order = **what most improves real output quality**, not what's flashiest.

---

## PHASE 0 — Runnable & Regression-Guarded  *(foundation — nothing else verifiable without it)*
- **0.1** Create `.claude/launch.json` → `uvicorn ds_server:app :8000` via `.venv/bin/python3`. (Memory's "diamond-savant" preview config never existed.)
- **0.2** Boot server; assert routes 200: `/`, `/api/dashboard`, `/homer_alignment.json`, `/pitcher_arsenal.json`, `/batter_zones.json`, `/calibration_report.html`.
- **0.3** **Verify P2 live** (this session's work): Homer board click → Lab header shows batter name (`.pz-selbatter`), each card shows the matchup-leans read (`.pz-lean`), and the dropdown/text-card sync to the clicked batter (no desync). Screenshot for the record.
- **0.4** **Pipeline integrity** (P3, finish it): `bash -n start.command`; confirm every entry point resolves; **actually run** `scripts/homer_grade.py --grade` and `--log-today` — they're newly wired and have never executed end-to-end. `hr_model_performance` = 0 rows confirms the track record hasn't started.
- **0.5** **Regression guard**: assert the trained model loads via `_load_pkl` (joblib) and is the served model — the critical "pickle.load fallback to naive 0.5+0.02·starter" bug from memory must never silently return. Add a startup self-check + a tiny test.

## PHASE 1 — Honest Probability Layer  *(biggest real model-quality lever)*
- **1.1** De-vig market odds → implied probabilities (tables: `market_odds`, `market_odds_snapshots`, `hr_market_odds`). Two-way overround removal.
- **1.2** **Model × Market blend**: `p_final = w·p_model + (1−w)·p_market_devig`. Tune `w` on the time-split holdout to minimize log-loss/Brier. At 0.54 AUC this reliably beats raw model and is a standard, honest technique. Persist `w` per market.
- **1.3** Recalibrate blended output (isotonic, guard monotonic) → regenerate `calibration_report.html` with before/after Brier + ECE.
- **1.4** Edge = `p_final − p_market_devig`; thresholded, this is the only number that should drive a "bet."

### Phase 1 OUTCOME (2026-05-31) — honest negative result, documented not faked
Investigated against the actual data and **declined to ship both sub-parts** because the
evidence doesn't support them:
- **Market blend (1.1–1.2):** only **1** `historical_games` row has model_prob + closing_implied + result;
  only **24** graded `ML` predictions carry a stored no-vig market prob (and those model probs sit at the
  ~0.50 calibration plateau). Fitting a blend weight on ≤24 noisy points = false precision. **Scoped out.**
- **Recalibration (1.3):** built `scripts/recalibrate_winner.py` (Platt scaling on a time-ordered split,
  frozen base estimators, ships **iff** it improves test Brier AND log-loss). Across 60/40, 70/30, 80/20
  splits the raw model is already well-calibrated (ECE ~3%) and Platt **always worsened** test Brier/logloss
  → the script **refused to apply** it. The model doesn't need recalibration today.
- **Value delivered:** a permanent, reusable recalibration guard that will auto-apply a calibrator IF the
  model ever drifts into real miscalibration — and proves, rather than assumes, the model's honesty.
- **Reallocation:** Phase 1's budget moves to Phases 2–3 (Kelly discipline + CLV proof), which the data
  *does* support (1,149 graded results, CLV infra present).

## PHASE 2 — Bet Selection & Staking Discipline  *(better outputs)*  ✅ DONE 2026-05-31
- **2.1** ✅ Fractional Kelly now **hard-capped at the source** (`fractional_kelly(..., cap=0.05)`).
  Previously the cap existed only in the bankroll-sim path; the **live `select_best_book` path was
  uncapped** — a real safety gap where a high apparent edge × big price could size a reckless stake.
  Now every caller is protected; sim path passes its own `max_bet_pct`. Pinned by `test_fractional_kelly_is_capped`.
- **2.2** ✅ Conservative gating: `--min-edge` default 0.04 → **0.05** (5% edge floor vs no-vig market);
  gate remains `edge>thr AND prob>thr AND EV>0`. Display string made dynamic (was hardcoded "4%" — fixed a
  latent NameError bug in `print_summary` along the way).
- **2.3** ✅ Confidence tiers now **demote** (never promote) based on observed hit-rate, but **only** when a
  bucket has n≥30 graded bets — otherwise the threshold prior holds. Today's 24 graded ML preds correctly
  fall back to the prior (no small-sample mirage); the machinery auto-activates as the track record grows.

## PHASE 3 — CLV: The North-Star Proof  *(trust / investor credibility)*  ✅ DONE 2026-05-31
- **3.1–3.3** ✅ Added `clv_from_bets()` → live CLV computed from the `bets` table (avg CLV%, % beat-close, best/worst,
  sample n, small-sample flag). Surfaced via `/api/performance.live_clv` and `dashboard.performance.value_engine.clv_proof`.
  UI: amber "Closing Line Value — the north-star proof" banner in the CLV Engine card showing **+0.042% avg CLV across
  n=11** with explicit caveat *"CLV needs ~30+ bets before it proves an edge — directional, not conclusive."*
  Screenshot-verified, zero console errors. (Stale `clv_summary` table left as fallback.)

## PHASE 4 — Explainability ("Why this pick")  *(output quality + sell-ability)*
- **4.1** Per-prediction feature contributions (models carry `feature_names`; use weight×(feat−mean) proxy, or SHAP if available in `.venv`).
- **4.2** UI "Why" expander per pick: top-3 drivers in plain English (e.g. "Bullpen fatigue +, platoon edge +, park −").
- **4.3** **Homer Alignment track-record surface** (now that it logs): live hit-rate vs base HR rate from `hr_model_performance`, with explicit "small sample" caveat until N is meaningful.

## PHASE 4 — Explainability ("Why this pick")  ✅ DONE 2026-05-31
- **4.1–4.2** ✅ `build_pick_drivers()` ranks the model's own per-component differentials (picked − opponent across
  starter/bullpen/lineup/pitch-matchup/contact/recent/split/team) → top-3 with +/− direction, exported on
  `all_ml_signals[].drivers`. UI `renderReasoning(text, drivers)` shows color-coded ▲/▼ chips in the bet modal's
  "Why This Pick" block. Honest — straight from the scores the model's reasoning is built on, not a post-hoc story.
- **4.3** ✅ `/homer_track_record.json` route → amber strip above the Homer board (`renderHomerRecord()`): shows the
  validated **backtest 2.13× / 22% (n=290)** benchmark + the LIVE settled record. Currently "accumulating — 30 logged,
  0 graded yet" (no fabricated live rate; auto-grades as pitch data lands; small-sample flag at n<30). Screenshot-verified.

## PHASE 5 — Pipeline Hardening & Autonomy  ✅ DONE 2026-05-31
- **5.1** ✅ Rewrote `start.command` with `run_step()` — every step's exit code is captured, logged ✅/❌ with timing,
  and **named in a final failure summary**. A crash mid-chain can no longer hide (before: it logged and the chain
  silently continued, shipping stale data). Failure-path verified (catches `false` + `sys.exit(3)`, exits with fail count).
- **5.2** ✅ `--smoke` flag: import-checks all 10 pipeline entry points, runs the fast side-effect-light steps + the
  pytest suite, exits non-zero on any failure. Verified 5/5 OK. Plus `--no-serve` for headless pipeline runs.
- **5.3** ✅ Memory doc refreshed (Phases 0–5 + gotchas).

## PHASE 6 — Stretch *(only if budget/time remains; touches artifacts + heavy fetches)*
- **6.1** Retrain base estimators with the blended-calibration target; keep timestamped backups.
- **6.2** Props data backfill (the data-starved unlock) — network-heavy, uncertain; do last.

---

## Token / time budget discipline
Phases **0–3 are must-do** (foundation + the real model-quality + the proof). **4–5 are high-value**
and expected to land. **6 is stretch.** If budget tightens, I stop at a clean checkpoint, leave the
app runnable, and document what's left — never a half-applied edit.

## Decisions batched to the user (answered before idle)
1. Scope/depth ceiling · 2. Model-artifact mutation (retrain/recalibrate) · 3. Live-API usage ·
4. Pick-gating strictness. See the AskUserQuestion in-session for the chosen settings.
