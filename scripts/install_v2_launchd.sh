#!/bin/bash
# Install the v2 schedule (cycle 07/12/17, Chrome applier 07:20/09:30/12:20/14:30/17:20,
# website) and retire the v1 daily run.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LA="$HOME/Library/LaunchAgents"
mkdir -p "$LA" "$REPO/data/logs"
for name in v2 chrome web; do
  dst="$LA/com.example.lazyapply.$name.plist"
  launchctl unload "$dst" 2>/dev/null || true
  sed "s#__REPO__#$REPO#g" "$REPO/scripts/com.example.lazyapply.$name.plist" > "$dst"
  plutil -lint "$dst" >/dev/null
  launchctl load -w "$dst"
  echo "loaded $name"
done
old="$LA/com.example.lazyapply.run.plist"
if [ -e "$old" ]; then launchctl unload -w "$old" 2>/dev/null || true; mv "$old" "$old.retired"; echo "retired v1 run"; fi
