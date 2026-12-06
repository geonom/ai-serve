#!/bin/sh
# Start the Playground. Port from PLAYGROUND_PORT (default 8037; the old SPIELWIESE_* names still work).
# It needs Python 3.9+ (standard library only); an installation's own additions (playground/private, when present)
# may need more -- the first Python that can load them is used: PLAYGROUND_PYTHON if set, else ai-serve's own
# environment when the Playground lives in ai-serve/apps/, else ./.venv, else python3.
cd "$(dirname "$0")" || exit 1
check='import importlib, importlib.util; importlib.util.find_spec("playground.private") and importlib.import_module("playground.private")'
for py in "${PLAYGROUND_PYTHON:-$SPIELWIESE_PYTHON}" ../../venv/bin/python ./.venv/bin/python python3; do
    [ -n "$py" ] || continue
    if command -v "$py" >/dev/null 2>&1 && "$py" -c "$check" >/dev/null 2>&1; then
        exec "$py" -m playground.server
    fi
done
echo "Playground: no Python found that can load it (3.9+, plus what playground/private needs, if present)." >&2
echo "Set PLAYGROUND_PYTHON to a Python that has it." >&2
exit 1
