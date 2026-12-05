#!/bin/sh
# Start Ollama on the loopback address (the only network that exists with --network none), then run pasearch.
set -eu
ollama serve >/tmp/ollama.log 2>&1 &
tries=0
until ollama list >/dev/null 2>&1; do
  tries=$((tries + 1))
  if [ "$tries" -gt 60 ]; then echo "Ollama did not start" >&2; cat /tmp/ollama.log >&2; exit 1; fi
  sleep 1
done
cd /app
exec /opt/venv/bin/python -m pasearch "$@"
