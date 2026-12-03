#!/usr/bin/env bash
if [ ! -f "$HOME/vdj-ai/bin/python" ]; then
    echo "Please run install.sh first!"
    read -n 1 -s -r -p "Press any key to exit..."
    exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"$HOME/vdj-ai/bin/python" "$SCRIPT_DIR/gui_autocue.py" &
