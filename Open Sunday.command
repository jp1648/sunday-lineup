#!/bin/zsh
set -eu
cd "${0:A:h}"
export SIM_DATA="${SIM_DATA:-${PWD:h:h}/Data/${PWD:t}}"
[[ -f "$SIM_DATA/teams.csv" ]] || { echo 'Mount the project drive with its simulation data first.'; exit 1; }
url='http://127.0.0.1:8764'
if ! curl -fsS --max-time 2 "$url/meta" 2>/dev/null | grep -q '"opponent"'; then
  .venv/bin/python - <<'PY'
import os,subprocess,sys
from pathlib import Path
with (Path(os.environ['SIM_DATA'])/'applet.log').open('a') as log:
    subprocess.Popen([sys.executable,'app.py'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
PY
fi
for attempt in {1..50}; do
  if curl -fsS --max-time 2 "$url/meta" 2>/dev/null | grep -q '"opponent"'; then
    if [[ "${1:-}" != "--check" ]]; then open "$url"; fi
    echo "Sunday is ready at $url"
    exit 0
  fi
  sleep 0.3
done
echo "Could not start Sunday. Check applet.log in the simulation data directory."
exit 1
