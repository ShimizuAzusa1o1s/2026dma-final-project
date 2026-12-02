#!/usr/bin/env bash
# Download every weight file that the B0 runs need into $WORK (code/env.sh).
#
# Usage, from experiments/diffqrcoder/:
#   code/prefetch.sh
#
# Run it once before the first run. On nano4, run it on the login node,
# because jobs run with HF_HUB_OFFLINE=1. The total is about 8 GB.
# A second run skips files that are already present.
set -euo pipefail

source code/env.sh
mkdir -p "$HF_HOME" "$TORCH_HOME/hub/checkpoints" "$MODELS/wechat" "$LOGS"

hf_cli="$VENV/bin/huggingface-cli"

# Stable Diffusion checkpoint (Cetus-Mix Whalefall2, fp16), as in the paper
"$hf_cli" download fp16-guy/Cetus-Mix_Whalefall_fp16_cleaned \
    cetusMix_Whalefall2_fp16.safetensors

# QR Code Monster ControlNet: v2 for the baseline (decision D3), and the v1
# weights at the repository root for the calibration run b0-cal-cn-v1
"$hf_cli" download monster-labs/control_v1p_sd15_qrcode_monster \
    --include "v2/*" config.json diffusion_pytorch_model.safetensors

# SD 1.5 component configs, which from_single_file reads to build the pipeline
"$hf_cli" download stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --include "*.json" "*.txt"

# fetch <url> <path>: download one file unless it already exists
fetch() {
    if [[ ! -s "$2" ]]; then
        curl --location --fail --silent --show-error --output "$2" "$1"
    fi
}

# VGG16 for the repo's perceptual loss (torchvision default weights)
fetch https://download.pytorch.org/models/vgg16-397923af.pth \
    "$TORCH_HOME/hub/checkpoints/vgg16-397923af.pth"

# LAION aesthetic head on CLIP ViT-L/14, as in the paper's CLIP-aes metric
fetch "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth" \
    "$MODELS/aesthetic-l14-linearMSE.pth"

# WeChat QR decoder models (detector and super-resolution), decision D7
wechat_url=https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode
for name in detect.prototxt detect.caffemodel sr.prototxt sr.caffemodel; do
    fetch "$wechat_url/$name" "$MODELS/wechat/$name"
done

# CLIP ViT-L/14 (OpenAI weights) through open_clip, so its own cache layout is used
"$VENV/bin/python" -c "
import open_clip
open_clip.create_model_and_transforms('ViT-L-14-quickgelu', pretrained='openai')
print('CLIP ViT-L-14 cached')
"

du -sh "$HF_HOME" "$TORCH_HOME" "$MODELS"
