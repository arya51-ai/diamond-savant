#!/bin/bash
# Diamond Savant — One-click launcher
# Double-click in Finder to open the dashboard instantly.
# Pipeline (grading, fetch, retrain, predictions) runs in background.
#
# Flags:
#   --smoke      Validate the whole pipeline chain WITHOUT the heavy steps: checks every
#                script's entry point imports/parses and runs the fast, side-effect-light
#                steps. Use before trusting an unattended daily run. Exits non-zero on any failure.
#   --no-serve   Run the pipeline in the foreground without starting the server/opening a browser.

cd "$(dirname "$0")"

PYTHON=".venv/bin/python3"
LOG="storage/logs/start.log"
mkdir -p storage/logs

TODAY=$(date '+%Y-%m-%d')
YESTERDAY=$(date -v-1d '+%Y-%m-%d')

SMOKE=0
SERVE=1
for arg in "$@"; do
    case "$arg" in
        --smoke) SMOKE=1; SERVE=0 ;;
        --no-serve) SERVE=0 ;;
    esac
done

# ── Step runner: time each step, capture its exit code, log ✅/❌, and remember failures ──
# A failed step no longer vanishes into the log — it is counted and named in the final summary,
# so an unattended run can never silently ship stale data while appearing to succeed.
STEP_FAILURES=""
STEP_FAIL_COUNT=0
STEP_OK_COUNT=0
run_step() {
    local label="$1"; shift
    local start_ts=$(date +%s)
    echo "" >> "$LOG"
    echo "▶ $label" >> "$LOG"
    if "$@" >> "$LOG" 2>&1; then
        local dur=$(( $(date +%s) - start_ts ))
        echo "  ✅ $label (${dur}s)" | tee -a "$LOG"
        STEP_OK_COUNT=$((STEP_OK_COUNT + 1))
        return 0
    else
        local code=$?
        local dur=$(( $(date +%s) - start_ts ))
        echo "  ❌ FAILED: $label (exit $code, ${dur}s) — see $LOG" | tee -a "$LOG"
        STEP_FAILURES="${STEP_FAILURES}\n  • ${label} (exit ${code})"
        STEP_FAIL_COUNT=$((STEP_FAIL_COUNT + 1))
        return $code
    fi
}

print_summary() {
    echo "" | tee -a "$LOG"
    echo "────────────────────────────────────────────" | tee -a "$LOG"
    if [ "$STEP_FAIL_COUNT" -eq 0 ]; then
        echo "✅ Pipeline complete — ${STEP_OK_COUNT} steps OK, 0 failures ($(date '+%H:%M'))" | tee -a "$LOG"
    else
        echo "⚠ Pipeline finished with ${STEP_FAIL_COUNT} FAILURE(S) (${STEP_OK_COUNT} OK) ($(date '+%H:%M')):" | tee -a "$LOG"
        echo -e "$STEP_FAILURES" | tee -a "$LOG"
        echo "  → dashboard may show stale data for the failed steps. Check $LOG." | tee -a "$LOG"
    fi
    echo "────────────────────────────────────────────" | tee -a "$LOG"
}

echo "============================================"
echo " Diamond Savant — $(date '+%Y-%m-%d %H:%M')"
[ "$SMOKE" -eq 1 ] && echo " MODE: SMOKE TEST (no heavy steps)"
echo "============================================"

# ════════════════════════════════════════════════════════════════
#  SMOKE TEST — validate the chain is wired correctly, fast, no heavy work
# ════════════════════════════════════════════════════════════════
if [ "$SMOKE" -eq 1 ]; then
    echo "" > "$LOG"
    echo "=== SMOKE TEST $(date '+%Y-%m-%d %H:%M') ===" >> "$LOG"

    # 1. Every pipeline script must import/parse cleanly (catches a broken edit before the daily run).
    run_step "Import-check all pipeline entry points" $PYTHON - <<'PYEOF'
import importlib.util, sys, pathlib
mods = ["grade_and_learn", "fetch_mlb_data", "make_predictions", "retrain_models_v2",
        "scripts/ingest_pitches", "scripts/homer_grade", "scripts/homer_alignment",
        "scripts/fill_player_stats", "scripts/recalibrate_winner", "scripts/props_lab",
        "scripts/confidence_scorer_v2", "scripts/injury_predictor", "scripts/game_flow_sim",
        "ds_server"]
bad = []
for m in mods:
    p = pathlib.Path(m + ".py")
    if not p.exists():
        bad.append(f"MISSING {p}"); continue
    try:
        compile(p.read_text(), str(p), "exec")
    except SyntaxError as e:
        bad.append(f"SYNTAX {p}: {e}")
if bad:
    print("\n".join(bad)); sys.exit(1)
print(f"all {len(mods)} entry points parse OK")
PYEOF

    # 2. Fast, side-effect-light steps that prove the data plumbing works.
    run_step "Homer grade (settles any ready picks)" $PYTHON scripts/homer_grade.py --grade
    run_step "Homer log-today (append today's board)" $PYTHON scripts/homer_grade.py --log-today
    run_step "Make predictions (reads cache, writes export)" $PYTHON make_predictions.py

    # 3. The unit/integration test suite.
    run_step "Pytest suite" $PYTHON -m pytest tests/ -q

    print_summary
    exit $STEP_FAIL_COUNT
fi

# ── 1. Kill any existing server on port 8000 ─────────────────────
lsof -ti:8000 | xargs kill -9 2>/dev/null
sleep 0.5

# ── 2. Start server (background if serving) ──────────────────────
SERVER_PID=""
if [ "$SERVE" -eq 1 ]; then
    echo ""
    echo "▶ Starting server..."
    $PYTHON -m uvicorn ds_server:app --port 8000 >> "$LOG" 2>&1 &
    SERVER_PID=$!

    # ── 3. Wait until server is ready (up to 20s) ────────────────
    echo "  Waiting for server to bind..."
    for i in $(seq 1 20); do
        curl -s http://localhost:8000/health > /dev/null 2>&1 && echo "  ✅ Server ready (${i}s)" && break
        sleep 1
    done

    # ── 4. Open browser ──────────────────────────────────────────
    open "http://localhost:8000"
    echo ""
    echo "  Dashboard open. Pipeline running in background..."
    echo "  (tail -f $LOG to watch progress)"
fi

# ── 5. Run pipeline (grade → fetch → retrain → predict), each step checked ──
run_pipeline() {
    echo "" >> "$LOG"
    echo "=== Pipeline start $(date '+%Y-%m-%d %H:%M') ===" >> "$LOG"

    run_step "Grade $YESTERDAY games" $PYTHON grade_and_learn.py --date "$YESTERDAY" --no-retrain
    run_step "Fetch $TODAY schedule & player data" $PYTHON fetch_mlb_data.py --date "$TODAY"
    run_step "Ingest $YESTERDAY pitch data + umpire tendencies" $PYTHON scripts/ingest_pitches.py --ingest --start "$YESTERDAY" --end "$YESTERDAY" --features
    run_step "Grade yesterday's Homer Alignment picks vs actual HRs" $PYTHON scripts/homer_grade.py --grade
    run_step "Fill player season stats" $PYTHON scripts/fill_player_stats.py
    run_step "Rebuild arsenals & batter hot-zones" $PYTHON scripts/ingest_pitches.py --arsenal --batterzones
    run_step "Rebuild Homer Alignment board" $PYTHON scripts/homer_alignment.py --today
    run_step "Log today's Homer picks" $PYTHON scripts/homer_grade.py --log-today
    run_step "Retrain models" $PYTHON retrain_models_v2.py --all

    # Cold-start guard: if no model weights exist after retrain, skip predictions
    # rather than silently falling back to naive 0.5 probs for every game.
    if [ ! -f "ds_trained_model.pkl" ]; then
        echo "  ⚠️  COLD START: ds_trained_model.pkl not found after retrain." | tee -a "$LOG"
        echo "     You may not have enough historical data to train yet." | tee -a "$LOG"
        echo "     Run: python retrain_models_v2.py --all  manually and check for errors." | tee -a "$LOG"
        echo "     Skipping make_predictions.py to avoid misleading outputs." | tee -a "$LOG"
        STEP_FAIL_COUNT=$((STEP_FAIL_COUNT + 1))
        STEP_FAILURES="${STEP_FAILURES}\n  • make_predictions.py (skipped — no model weights)"
    else
        run_step "Generate predictions for $TODAY" $PYTHON make_predictions.py
    fi
    run_step "Enrich Props Lab v2 (9-factor confidence + breakdown)" $PYTHON scripts/props_lab.py --date "$TODAY"
    run_step "Score injury risks" $PYTHON scripts/injury_predictor.py
    run_step "Run game flow simulations" $PYTHON scripts/game_flow_sim.py --date "$TODAY"

    print_summary
}

if [ "$SERVE" -eq 1 ]; then
    run_pipeline &
else
    run_pipeline
fi

# ── 6. Keep window open — closing it stops the server ────────────
if [ "$SERVE" -eq 1 ]; then
    echo ""
    echo "Dashboard: http://localhost:8000"
    echo "Close this window to stop the server."
    wait $SERVER_PID
fi
