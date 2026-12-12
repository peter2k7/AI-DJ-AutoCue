#!/usr/bin/env bash
set -e

echo "============================================"
echo "  AI DJ Auto-Cue - macOS Setup"
echo "============================================"
echo ""

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] Python 3 is not installed!"
    echo "Install Python 3.10 - 3.13 from python.org or via Homebrew: brew install python"
    exit 1
fi

echo "[1/4] Checking FFmpeg..."
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -f "/opt/homebrew/bin/ffmpeg" ] && [ ! -f "/usr/local/bin/ffmpeg" ]; then
    if command -v brew >/dev/null 2>&1; then
        echo "  -> Installing FFmpeg via Homebrew..."
        brew install ffmpeg mpv
    else
        echo "[WARNING] Homebrew not found. Please install FFmpeg manually: brew install ffmpeg"
    fi
else
    echo "  -> FFmpeg found."
fi

echo ""
echo "[2/4] Creating virtual environment at ~/vdj-ai..."
python3 -m venv "$HOME/vdj-ai"

echo ""
echo "[3/4] Installing PyTorch, AI Structure Analyzer, and Mutagen..."
"$HOME/vdj-ai/bin/python" -m pip install --upgrade pip
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"$HOME/vdj-ai/bin/python" -m pip install -r "$SCRIPT_DIR/requirements-release-macos.txt"

echo ""
echo "[4/4] Copying app files to ~/vdj-ai..."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp -f "$SCRIPT_DIR/gui_autocue.py" "$HOME/vdj-ai/gui_autocue.py"
cp -f "$SCRIPT_DIR/run.command" "$HOME/vdj-ai/run.command"
[ -f "$SCRIPT_DIR/train_turbo_model.py" ] && cp -f "$SCRIPT_DIR/train_turbo_model.py" "$HOME/vdj-ai/train_turbo_model.py"
[ -f "$SCRIPT_DIR/turbo_cuenet.pt" ] && cp -f "$SCRIPT_DIR/turbo_cuenet.pt" "$HOME/vdj-ai/turbo_cuenet.pt"
chmod +x "$HOME/vdj-ai/run.command" "$SCRIPT_DIR/run.command"

echo ""
echo "============================================"
echo "  Installation Complete!"
echo "  Double-click run.command anytime to launch."
echo "============================================"
