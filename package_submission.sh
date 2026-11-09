#!/usr/bin/env bash
# Builds the clean, reproducible CS654 Project 3 submission archive: manish_thapa_hw3.zip
# Preserves all 5 protected instructor files unchanged, includes all implemented code,
# and verifies a fresh extraction in /tmp before finishing.
set -e

echo "=== 1. Verifying 5 Protected Instructor Files ==="
git diff 764fce9..HEAD -- test.py environment.py atari_wrapper.py main.py agent.py
if [ -n "$(git diff 764fce9..HEAD -- test.py environment.py atari_wrapper.py main.py agent.py)" ]; then
    echo "ERROR: One of the protected files was modified!"
    exit 1
fi
echo "OK: test.py, environment.py, atari_wrapper.py, main.py, and agent.py are 100% unchanged."

echo "=== 2. Plotting Real Learning Curve & Generating Figures ==="
python3 plot_real_learning_curve.py
if [ ! -f "manish_thapa_hw3.pdf" ]; then
    python3 generate_report.py
fi

echo "=== 3. Running Unit Tests ==="
python3 tests/test_nstep.py

echo "=== 4. Staging manish_thapa_hw3/ Package ==="
STAGE_DIR="/tmp/manish_thapa_hw3_stage"
PKG_DIR="$STAGE_DIR/manish_thapa_hw3"
rm -rf "$STAGE_DIR"
mkdir -p "$PKG_DIR/experiments" "$PKG_DIR/tests" "$PKG_DIR/results"

# Required root files
cp dqn_model.pth "$PKG_DIR/"
cp manish_thapa_hw3.pdf "$PKG_DIR/"
cp agent_dqn.py dqn_model.py argument.py "$PKG_DIR/"
cp rainbow_train.py rainbow_utils.py "$PKG_DIR/"
cp main.py test.py environment.py atari_wrapper.py agent.py "$PKG_DIR/"
cp requirements.txt README.md "$PKG_DIR/"

# Implemented helper & report scripts
cp build_checkpoints.py record_champion_video.py combine_videos.py "$PKG_DIR/"
cp generate_report.py plot_real_learning_curve.py create_notebook_report.py "$PKG_DIR/"

# Optional supporting files
cp EXPERIMENT_LOG.md report_hw3.ipynb manish_thapa_hw3.tex "$PKG_DIR/"
cp experiment_comparison.png learning_curve.png checkpoint_eval_vs_steps.png learning_curve_30ep.png "$PKG_DIR/"
[ -f "results/screenshot_terminal.png" ] && cp results/screenshot_terminal.png "$PKG_DIR/"
[ -f "results/screenshot_terminal.png" ] && cp results/screenshot_terminal.png "$PKG_DIR/results/"
cp results/official_scores.json results/proxy_scores.json results/summary.md "$PKG_DIR/results/"
cp results/experiment_comparison.png results/learning_curve.png results/checkpoint_eval_vs_steps.png results/learning_curve_30ep.png "$PKG_DIR/results/"

# Experiments & tests (excluding __pycache__)
cp experiments/*.py "$PKG_DIR/experiments/"
cp tests/*.py "$PKG_DIR/tests/"

# Generate SHA256SUMS manifest inside package
(
    cd "$PKG_DIR"
    sha256sum dqn_model.pth manish_thapa_hw3.pdf main.py test.py environment.py atari_wrapper.py agent.py agent_dqn.py dqn_model.py argument.py rainbow_train.py rainbow_utils.py > SHA256SUMS.txt
)

# Build zip archive
rm -f manish_thapa_hw3.zip
(
    cd "$STAGE_DIR"
    zip -q -r "$OLDPWD/manish_thapa_hw3.zip" manish_thapa_hw3
)
rm -rf "$STAGE_DIR"

echo "=== 5. Testing Fresh Extraction in /tmp/verify_submission ==="
VERIFY_DIR="/tmp/verify_submission_$$"
mkdir -p "$VERIFY_DIR"
unzip -q manish_thapa_hw3.zip -d "$VERIFY_DIR"
(
    cd "$VERIFY_DIR/manish_thapa_hw3"
    sha256sum -c SHA256SUMS.txt
    python3 tests/test_nstep.py
    python3 -m py_compile main.py test.py environment.py atari_wrapper.py agent.py agent_dqn.py dqn_model.py argument.py rainbow_train.py rainbow_utils.py build_checkpoints.py experiments/*.py
    if python3 -c "import torch, gymnasium" 2>/dev/null; then
        python3 -c "
import torch
from dqn_model import DQN, RainbowDQN
ckpt = torch.load('dqn_model.pth', map_location='cpu')
net = RainbowDQN(4, 4)
net.load_state_dict(ckpt['online_net'])
x = torch.zeros(1, 4, 84, 84, dtype=torch.uint8)
q = net(x)
assert q.shape == (1, 4), f'Unexpected output shape {q.shape}'
print('Verified fresh extraction: dqn_model.pth loads into RainbowDQN and forward pass succeeds:', q.tolist())
"
        if [ "${RUN_FULL_EVAL:-0}" = "1" ]; then
            python3 main.py --test_dqn
        fi
    fi
)
rm -rf "$VERIFY_DIR"

echo ""
echo "=== PACKAGING COMPLETE ==="
ls -lh manish_thapa_hw3.zip
unzip -l manish_thapa_hw3.zip
