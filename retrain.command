#!/bin/bash
# Diamond Savant — Grade, fetch, retrain all models, regenerate predictions

cd "$(dirname "$0")"
PYTHON=".venv/bin/python3"
TODAY=$(date '+%Y-%m-%d')
YESTERDAY=$(date -v-1d '+%Y-%m-%d')

echo ""
echo "  ⚾  Diamond Savant — Retrain Pipeline"
echo "  ────────────────────────────────────────"

echo ""
echo "  [1/4] Grading $YESTERDAY games..."
$PYTHON grade_and_learn.py --date "$YESTERDAY" --no-retrain 2>&1 | grep -E "INFO|ERROR" | sed 's/^/  /'

echo ""
echo "  [2/4] Fetching $TODAY schedule & player data..."
$PYTHON fetch_mlb_data.py --date "$TODAY" 2>&1 | grep -E "Games today|Written|ERROR" | sed 's/^/  /'

echo ""
echo "  [3/4] Retraining all models (~8 min)..."
$PYTHON retrain_models_v2.py --all 2>&1 | grep -E "Saved|AUC=|time:|ERROR" | sed 's/^/  /'

echo ""
echo "  [4/4] Generating predictions for $TODAY..."
$PYTHON make_predictions.py 2>&1 | grep -E "value bet|qualifying|Evaluated|ERROR" | sed 's/^/  /'

echo ""
echo "  ✅  Done — refresh the dashboard to see updated predictions."
echo ""
read -p "  Press any key to close..."
