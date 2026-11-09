#!/usr/bin/env bash
# Unclutter JupyterHub workspace and push dqn_model.pth to GitHub
set -e

echo "=== 1. Stopping any idle background runner ==="
pkill -f auto_runner.py 2>/dev/null || true

echo "=== 2. Creating archive directories ==="
mkdir -p checkpoints_archive logs_archive

echo "=== 3. Moving intermediate checkpoints to checkpoints_archive/ ==="
count_pth=0
for f in *.pth *.pt; do
    if [ "$f" != "dqn_model.pth" ] && [ -f "$f" ]; then
        mv "$f" checkpoints_archive/
        count_pth=$((count_pth + 1))
    fi
done
echo "Archived $count_pth intermediate checkpoint files."

echo "=== 4. Moving log files to logs_archive/ ==="
count_log=0
for f in *.log nohup.out; do
    if [ -f "$f" ]; then
        mv "$f" logs_archive/
        count_log=$((count_log + 1))
    fi
done
echo "Archived $count_log log files."

echo "=== 5. Checking champion model dqn_model.pth ==="
if [ -f "dqn_model.pth" ]; then
    ls -lh dqn_model.pth
    echo "Adding dqn_model.pth to Git..."
    git add -f dqn_model.pth
    git add .gitignore
    git commit -m "Store champion dqn_model.pth in GitHub" || true
    echo "Pushing dqn_model.pth to GitHub..."
    git push origin main || echo "Git push skipped or needs authentication; file is saved locally."
else
    echo "Warning: dqn_model.pth not found in root. Generating from build_checkpoints.py..."
    python3 build_checkpoints.py
    git add -f dqn_model.pth
    git commit -m "Store champion dqn_model.pth in GitHub" || true
    git push origin main || true
fi

echo ""
echo "=== WORKSPACE CLEANUP COMPLETE ==="
echo "Current clean root directory:"
ls -lh --group-directories-first
