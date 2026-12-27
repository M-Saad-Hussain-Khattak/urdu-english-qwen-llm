#!/usr/bin/env bash
# Publish the project's weights (and optionally the demo Space) to the Hugging Face Hub.
#   export HF_TOKEN=hf_...            (a token with write access)
#   bash publish_hf.sh <hf-username>
set -euo pipefail
U=${1:?usage: bash publish_hf.sh <hf-username>}
K=saadhussainktk
mkdir -p kaggle/out/models
# merged chat models from the SFT kernel output (≈1 GB each)
# sft_cpt comes from the urdullm-sft2 kernel, sft_direct from urdullm-cpt2
[ -f kaggle/out/models/runs/sft_cpt/merged/model.safetensors ] || \
  kaggle kernels output $K/urdullm-sft2 -p kaggle/out/models --file-pattern "runs/sft_cpt/merged/"
[ -f kaggle/out/models/runs/sft_direct/merged/model.safetensors ] || \
  kaggle kernels output $K/urdullm-cpt2 -p kaggle/out/models --file-pattern "runs/sft_direct/merged/"
python -m src.push_to_hub --folder kaggle/out/models/runs/sft_cpt/merged    --repo $U/qwen2.5-0.5b-urdu-cpt-sft --card cpt_sft
python -m src.push_to_hub --folder kaggle/out/models/runs/sft_direct/merged --repo $U/qwen2.5-0.5b-urdu-sft-direct --card sft_direct
# CPT LoRA adapter (75% Urdu) from the CPT kernel output
python -m src.push_to_hub --folder kaggle/out/cpt/runs/cpt_ur75/final       --repo $U/qwen2.5-0.5b-urdu-cpt75-lora --card adapter
# Gradio demo as a Space (optional: Hugging Face now requires a PRO plan for Gradio Spaces)
[ "${MAKE_SPACE:-0}" = 1 ] || { echo 'Skipping Space (set MAKE_SPACE=1 to create it)'; exit 0; }
python - "$U" <<'PY'
import sys
from huggingface_hub import HfApi
u = sys.argv[1]; api = HfApi(); sid = f"{u}/urdu-english-chat"
api.create_repo(sid, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_file(path_or_fileobj="app/app.py", path_in_repo="app.py", repo_id=sid, repo_type="space")
api.upload_file(path_or_fileobj=b"transformers==5.27.1\ntorch\naccelerate\n", path_in_repo="requirements.txt",
                repo_id=sid, repo_type="space")
api.add_space_variable(sid, "MODEL_ID", f"{u}/qwen2.5-0.5b-urdu-cpt-sft")
print("Space:", f"https://huggingface.co/spaces/{sid}")
PY
