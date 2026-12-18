#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"

if [[ -x "$DIR/.venv/bin/python" ]]; then
    PY="$DIR/.venv/bin/python"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/reference/ESP32雷达/.venv-ds/bin/python" ]]; then
    PY="$ROOT/reference/ESP32雷达/.venv-ds/bin/python"
elif [[ -x "$ROOT/../ESP32雷达/.venv-ds/bin/python" ]]; then
    PY="$ROOT/../ESP32雷达/.venv-ds/bin/python"
else
    PY="$(command -v python3)"
fi

exec "$PY" "$DIR/studio.py" "$@"
