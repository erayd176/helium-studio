#!/usr/bin/env bash
# Helium Studio hotkeys that work from anywhere on the desktop (the studio must be running).
#
#   scripts/hotkeys.sh talk      tap to talk: speak, it sends itself when you pause (tap again = send now)
#   scripts/hotkeys.sh hum [n]     count-in, then hum n bars (default 2) -> notes on a new hummed track
#   scripts/hotkeys.sh beatbox [n] count-in, then beatbox n bars (default 2) -> a drum track
#   scripts/hotkeys.sh sample      count-in, then sing one long note -> a playable voice instrument
#   scripts/hotkeys.sh vocal [n]   count-in, then sing an n bar loop (default 4)
#   scripts/hotkeys.sh vocal loop  the same, as many bars as the loop that is playing
#   scripts/hotkeys.sh play      play / stop
#   scripts/hotkeys.sh undo | redo | cancel
#
#   scripts/hotkeys.sh install   bind them as GNOME shortcuts (Ctrl+Alt+Space / H / V / P / Z / X)
#   scripts/hotkeys.sh uninstall remove those shortcuts again
#   scripts/hotkeys.sh list      show the bindings
set -euo pipefail
PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}/api/hotkey"
SELF="$(readlink -f "$0")"
SCHEMA="org.gnome.settings-daemon.plugins.media-keys"
ROOT="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"

#        id      key                     action   label
BINDINGS=(
  "talk|<Control><Alt>space|talk|Helium: talk"
  "hum|<Control><Alt>h|hum|Helium: hum a melody"
  "beatbox|<Control><Alt>b|beatbox|Helium: beatbox a beat"
  "vocal|<Control><Alt>v|vocal|Helium: sing a loop"
  "play|<Control><Alt>p|toggle|Helium: play / stop"
  "undo|<Control><Alt>z|undo|Helium: undo"
  "cancel|<Control><Alt>x|cancel|Helium: cancel"
)

post() {
  local url="$BASE/$1"
  [ -n "${2:-}" ] && url="$url?bars=$2"
  if ! curl -fsS -m 3 -X POST "$url" >/dev/null 2>&1; then
    command -v notify-send >/dev/null && notify-send -t 2500 "Helium Studio" "Not running. Start it with ./run.sh" || true
    exit 1
  fi
}

current_list() { gsettings get "$SCHEMA" custom-keybindings; }

set_list() {  # $1 = add|remove
  python3 - "$1" "$ROOT" "$(current_list)" "${BINDINGS[@]}" <<'PY'
import ast, subprocess, sys
mode, root, cur, binds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cur = cur.replace("@as ", "").strip()
paths = list(ast.literal_eval(cur)) if cur else []
ours = [f"{root}/helium-{b.split('|')[0]}/" for b in binds]
paths = [p for p in paths if p not in ours]
if mode == "add":
    paths += ours
subprocess.run(["gsettings", "set", "org.gnome.settings-daemon.plugins.media-keys", "custom-keybindings", str(paths)], check=True)
PY
}

case "${1:-help}" in
  talk|cancel|undo|redo|play|stop|toggle) post "$([ "$1" = play ] && echo toggle || echo "$1")" ;;
  hum|vocal|beatbox|sample) post "$1" "${2:-}" ;;
  install)
    command -v gsettings >/dev/null || { echo "gsettings not found: bind '$SELF talk' to a key in your desktop's shortcut settings."; exit 1; }
    for b in "${BINDINGS[@]}"; do
      IFS='|' read -r id key action label <<<"$b"
      path="$SCHEMA.custom-keybinding:$ROOT/helium-$id/"
      gsettings set "$path" name "$label"
      gsettings set "$path" command "$SELF $action"
      gsettings set "$path" binding "$key"
    done
    set_list add
    echo "Installed. Ctrl+Alt+Space talk, Ctrl+Alt+H hum, Ctrl+Alt+B beatbox, Ctrl+Alt+V sing a loop, Ctrl+Alt+P play/stop, Ctrl+Alt+Z undo, Ctrl+Alt+X cancel."
    echo "Change keys in Settings > Keyboard > View and Customise Shortcuts > Custom Shortcuts."
    ;;
  uninstall)
    for b in "${BINDINGS[@]}"; do
      IFS='|' read -r id _ _ _ <<<"$b"
      for k in name command binding; do gsettings reset "$SCHEMA.custom-keybinding:$ROOT/helium-$id/" "$k" || true; done
    done
    set_list remove
    echo "Removed the Helium shortcuts."
    ;;
  list)
    for b in "${BINDINGS[@]}"; do IFS='|' read -r id key action label <<<"$b"; printf '  %-24s %-22s -> %s %s\n' "$label" "$key" "$(basename "$SELF")" "$action"; done ;;
  *) sed -n '2,16p' "$SELF" | sed 's/^# \{0,1\}//' ;;
esac
