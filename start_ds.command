#!/bin/bash
# Diamond Savant — Start server & open dashboard

cd "$(dirname "$0")"
PYTHON=".venv/bin/python3"

echo ""
echo "  ⚾  Diamond Savant — $(date '+%Y-%m-%d %H:%M')"
echo "  ────────────────────────────────────────"

# Kill any old server on port 8000
lsof -ti:8000 | xargs kill -9 2>/dev/null
sleep 1

# Start server
echo "  🚀  Starting server..."
$PYTHON -m uvicorn ds_server:app --host 127.0.0.1 --port 8000 --log-level warning &
SERVER_PID=$!

# Wait until server responds, then open browser
for i in $(seq 1 30); do
    if curl -s http://localhost:8000 > /dev/null 2>&1; then
        echo "  ✅  Opening http://localhost:8000"
        open "http://localhost:8000"
        break
    fi
    sleep 1
done

echo "  Close this window to stop the server."
echo ""
wait $SERVER_PID
