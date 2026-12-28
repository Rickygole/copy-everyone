#!/usr/bin/env bash
# Install the two launchd agents (daily run + 8AM digest) with the repo path
# substituted in. Idempotent: reloads if already installed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENTS_DIR="$HOME/Library/LaunchAgents"
mkdir -p "$AGENTS_DIR" "$REPO_ROOT/data/logs"

# Ollama server (keeps the local model reachable for scheduled runs).
ollama_src="$REPO_ROOT/scripts/com.example.ollama.plist"
ollama_dst="$AGENTS_DIR/com.example.ollama.plist"
if [ -f "$ollama_src" ]; then
  echo "Installing com.example.ollama ..."
  sed "s|__HOME__|$HOME|g" "$ollama_src" > "$ollama_dst"
  launchctl unload "$ollama_dst" 2>/dev/null || true
  launchctl load -w "$ollama_dst"
fi

# careerops daily run (07:00, dry-run) + digest (08:00).
for name in run digest; do
  src="$REPO_ROOT/scripts/com.example.lazyapply.$name.plist"
  dst="$AGENTS_DIR/com.example.lazyapply.$name.plist"
  label="com.example.lazyapply.$name"
  echo "Installing $label ..."
  sed "s|__REPO__|$REPO_ROOT|g" "$src" > "$dst"
  launchctl unload "$dst" 2>/dev/null || true
  launchctl load -w "$dst"
done

echo "Installed. Verify with:  launchctl list | grep -E 'lazyapply|ollama'"
echo "Ollama: always on.  Daily run: 07:00 (DRY-RUN).  Digest: 08:00."
echo "To uninstall:  launchctl unload -w ~/Library/LaunchAgents/com.example.{lazyapply.run,lazyapply.digest,ollama}.plist"
