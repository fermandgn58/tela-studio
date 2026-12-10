#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

HOST="${TELA_HOST:-127.0.0.1}"
PORT="${TELA_PORT:-8788}"

echo "Starting Tela Studio at http://${HOST}:${PORT}"
exec python3 "$DIR/server.py"
