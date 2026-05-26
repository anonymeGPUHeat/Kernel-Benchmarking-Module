#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN_DIR="$SCRIPT_DIR/../bin"
PREPROCESS_DIR="$SCRIPT_DIR"

mkdir -p "$BIN_DIR"

echo "[BUILD] Compiling green_enemy kernel..."
echo "[BUILD] Source: $PREPROCESS_DIR/green_enemy.cu"
echo "[BUILD] Output: $BIN_DIR/green_enemy"

nvcc -arch=sm_87 -O3 \
    -o "$BIN_DIR/green_enemy" \
    "$PREPROCESS_DIR/green_enemy.cu" \
    -lcuda

if [ -f "$BIN_DIR/green_enemy" ]; then
    echo "[SUCCESS] Green enemy kernel compiled successfully"
    ls -lh "$BIN_DIR/green_enemy"
else
    echo "[ERROR] Compilation failed"
    exit 1
fi

echo ""
echo "[BUILD] Build complete. Green enemy binary ready at: $BIN_DIR/green_enemy"
