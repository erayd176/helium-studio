#!/bin/bash
# Double-click to start Helium Studio on a Mac. The first start sets it up.
cd "$(dirname "$0")" || exit 1
url="http://${HOST:-127.0.0.1}:${PORT:-8000}"
if curl -fs -m 2 "$url/api/health" >/dev/null 2>&1; then
  echo "Helium Studio is already running: $url"
  [ -n "${HELIUM_NO_BROWSER:-}" ] || open "$url"
  exit 0
fi
bash ./run.sh
code=$?
if [ "$code" -ne 0 ] && [ "$code" -ne 130 ] && [ -t 0 ]; then
  read -r -n 1 -p "Helium Studio stopped. Press any key to close." _
fi
exit "$code"
