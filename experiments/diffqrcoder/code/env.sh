#!/usr/bin/env bash
# Set the shared paths for the B0 runs. Source this file; do not run it.
#
# WORK holds the environment, the weights, and the outputs (about 15 GB).
# Set B0_WORK to choose it. Without B0_WORK, nano4 uses /work, because /home
# there has a 100 GB quota and the manual forbids data in /tmp. Other
# machines use ~/b0-work.

if [[ -n "${B0_WORK:-}" ]]; then
    export WORK="$B0_WORK"
elif [[ "$(hostname)" == 25a-* ]]; then
    export WORK="/work/$USER/diffqrcoder"
else
    export WORK="$HOME/b0-work"
fi
# Set B0_VENV to use an environment of your own.
export VENV="${B0_VENV:-$WORK/.venv}"
export HF_HOME="$WORK/hf-cache"
export TORCH_HOME="$WORK/torch-cache"
# Weights that do not come from the Hugging Face Hub
export MODELS="$WORK/models"
# Generated images and module maps, too large for git
export OUTPUTS="$WORK/outputs"
export LOGS="$WORK/logs"
