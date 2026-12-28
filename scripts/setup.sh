#!/usr/bin/env bash
# careerops / lazy-apply setup — idempotent toolchain bootstrap.
#
# Installs a USER-LEVEL toolchain (no sudo, no Homebrew required):
#   1. uv (Python package/venv manager) via the official installer
#   2. Python 3.12 (via uv)
#   3. Project dependencies (core + optional extras) into a uv venv
#   4. Playwright Chromium browser (optional; large download)
#   5. Ollama + a small local model (optional; skipped if unavailable/blocked)
#
# Re-running is safe: every step checks before installing.
#
# Usage:
#   bash scripts/setup.sh              # core install
#   SKIP_BROWSER=1 SKIP_OLLAMA=1 bash scripts/setup.sh   # minimal install
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

log()  { printf '\033[1;34m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup:warn]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. uv
# ---------------------------------------------------------------------------
if command -v uv >/dev/null 2>&1; then
  log "uv already installed: $(uv --version)"
else
  log "Installing uv (user-level, no sudo)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# ---------------------------------------------------------------------------
# 2. Python 3.12
# ---------------------------------------------------------------------------
log "Ensuring Python 3.12 is available via uv..."
uv python install 3.12

# ---------------------------------------------------------------------------
# 3. Project dependencies
# ---------------------------------------------------------------------------
log "Syncing core dependencies into .venv (uv sync)..."
uv sync --extra parse

# WeasyPrint needs native libs (pango, cairo, gdk-pixbuf). Without Homebrew
# these may be missing; try to install the wheel but do not fail the whole run.
log "Attempting WeasyPrint (render extra)... native libs may be required."
if uv pip install 'weasyprint>=62' >/dev/null 2>&1; then
  if uv run python -c 'import weasyprint' >/dev/null 2>&1; then
    log "WeasyPrint import OK."
  else
    warn "WeasyPrint installed but failed to import (missing pango/cairo)."
    warn "Install native libs, e.g. with Homebrew: brew install pango gdk-pixbuf libffi"
    warn "The renderer will fall back to writing HTML if WeasyPrint is unavailable."
  fi
else
  warn "WeasyPrint install failed — skipping. Renderer falls back to HTML output."
fi

# ---------------------------------------------------------------------------
# 4. Playwright Chromium (optional, large)
# ---------------------------------------------------------------------------
if [ "${SKIP_BROWSER:-0}" = "1" ]; then
  warn "SKIP_BROWSER=1 set — skipping Playwright browser install."
else
  log "Installing Playwright + Chromium (this is a large download)..."
  if uv pip install 'playwright>=1.45' >/dev/null 2>&1; then
    if uv run playwright install chromium; then
      log "Playwright Chromium installed."
    else
      warn "playwright install chromium failed (network?). Form-fill will be unavailable until fixed."
    fi
  else
    warn "playwright pip install failed — skipping."
  fi
fi

# ---------------------------------------------------------------------------
# 5. Ollama + small local model (optional)
# ---------------------------------------------------------------------------
if [ "${SKIP_OLLAMA:-0}" = "1" ]; then
  warn "SKIP_OLLAMA=1 set — skipping Ollama install and model pull."
else
  if command -v ollama >/dev/null 2>&1; then
    log "ollama already installed: $(ollama --version 2>/dev/null || echo present)"
  else
    warn "ollama not installed."
    warn "No sudo/Homebrew here, so we do NOT auto-install the Ollama app."
    warn "To enable local-LLM scoring/tailoring, install Ollama manually:"
    warn "  - Download the macOS app from https://ollama.com/download , OR"
    warn "  - brew install ollama   (if you later add Homebrew)"
    warn "Then run:  ollama serve &   and   ollama pull llama3.2:3b"
  fi

  # Only try to pull a model if the server is actually reachable.
  MODEL="${CAREEROPS_MODEL:-llama3.2:3b}"
  if command -v ollama >/dev/null 2>&1 && curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    if ollama list 2>/dev/null | grep -q "${MODEL%%:*}"; then
      log "Model $MODEL already pulled."
    else
      log "Pulling small local model: $MODEL (override with CAREEROPS_MODEL)..."
      ollama pull "$MODEL" || warn "Model pull failed/blocked — LLM steps will use graceful fallback."
    fi
  else
    warn "Ollama server not reachable at localhost:11434 — skipping model pull."
    warn "The pipeline degrades gracefully: scoring falls back to keyword heuristics,"
    warn "and tailoring falls back to deterministic content selection."
  fi
fi

# ---------------------------------------------------------------------------
# 6. Enforce restrictive permissions on .env
#
# .env holds live secrets (IMAP app password, SMTP creds, API keys). 600 =
# owner read/write only, so no other local user/process can read it.
# ---------------------------------------------------------------------------
if [ -f .env ]; then
  chmod 600 .env
  log ".env permissions set to 600 (owner read/write only)."
else
  warn ".env not found. Create one from .env.example, then re-run setup.sh "
  warn "(it will chmod 600 it), or run:  cp .env.example .env && chmod 600 .env"
fi

log "Setup complete. Verify with:  uv run careerops doctor"
