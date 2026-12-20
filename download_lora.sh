#!/bin/bash
# Downloads only the cond_safe distilled LoRA (~487MB), kept in its own
# Docker layer AFTER the ~42GB model layer so adding/updating the LoRA
# does not invalidate the model layer cache (a full re-download plus
# layer export exceeded RunPod's 30-minute build limit on 2026-12-21).
# Also runnable at worker startup as a fallback if the file is missing.
# TenStrip cond_safe distilled LoRA (ceil52): 10Eros v1 is fuzzy without
# a distilled LoRA; the large official rank-384 LoRA harms the fine-tune,
# so use this small cond_safe variant at strength 1.0.
set -e

M=/comfyui/models
mkdir -p "$M/loras"

DEST="$M/loras/ltx-2.3-22b-distilled-lora-1.1_fro90_ceil52_condsafe.safetensors"
if [ ! -f "$DEST" ]; then
  echo "Downloading $DEST"
  wget -q -O "$DEST.part" \
    "https://huggingface.co/TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments/resolve/main/ltx-2.3-22b-distilled-lora-1.1_fro90_ceil52_condsafe.safetensors" \
    && mv "$DEST.part" "$DEST"
else
  echo "Already present: $DEST"
fi

echo "LoRA ready."
