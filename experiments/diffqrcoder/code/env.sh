#!/usr/bin/env bash
# Set the shared paths for the B0 runs. Source this file; do not run it.
#
# Every large file lives under /work, because /home has a 100 GB quota
# and the nano4 manual forbids data in /tmp.

export WORK=/work/b12705048/diffqrcoder
export VENV="$WORK/.venv"
export HF_HOME="$WORK/hf-cache"
export TORCH_HOME="$WORK/torch-cache"
# Weights that do not come from the Hugging Face Hub
export MODELS="$WORK/models"
# Generated images and module maps, too large for git
export OUTPUTS="$WORK/outputs"
export LOGS="$WORK/logs"
