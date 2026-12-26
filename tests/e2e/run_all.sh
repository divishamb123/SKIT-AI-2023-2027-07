#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Starting E2E Test Suite from $ROOT_DIR..."

cd "$ROOT_DIR"

# 1. Start Services using Docker Compose
echo "Starting docker-compose full stack..."
docker compose down || true
docker compose build
docker compose up -d

echo "Waiting for services to become healthy..."
sleep 15

# 2. Run Verification Scripts
echo "Running the live checks (phase D also needs the website on port 3000)..."
export PYTHONPATH="$ROOT_DIR"
python3 "$SCRIPT_DIR/verify_phase_b.py"
python3 "$SCRIPT_DIR/verify_phase_c.py"
python3 "$SCRIPT_DIR/verify_audio_pipeline.py"
python3 "$SCRIPT_DIR/verify_phase_d.py"

echo "All E2E tests completed successfully!"

# 3. Teardown
echo "Tearing down docker-compose stack..."
docker compose down
