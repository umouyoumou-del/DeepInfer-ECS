#!/usr/bin/env bash
# One-shot pipeline tuned specifically for the 36-vCPU / 19 GiB RAM / NVIDIA A2 (15 GiB VRAM) host:
#   1. Syncs & builds AURA v2.1.0 (36-thread SIMD in-situ INT4 MoE forward/backward)
#   2. Syncs DeepInfer-ECS & curates the balanced 120B Sandwich Loop dataset from Hugging Face
#   3. Trains the 120B weight-tied Sandwich Loop + LoRA within 17 GiB host RAM & 10.6 GiB free VRAM
#   4. Exports the ready-to-serve adapter directory to /opt/mimicat/adapters/mimicat-v1-loop
set -euo pipefail

AURA_DIR="${AURA_DIR:-/root/aura_repo}"
DI_DIR="${DI_DIR:-/root/di_prod}"
MODEL_DIR="${MODEL_DIR:-/opt/mimicat/models/mimicat-v1-int4}"
DATA_OUT="${DATA_OUT:-/opt/mimicat/adapters/mimicat_v1_loop_train.jsonl}"
CKPT_OUT="${CKPT_OUT:-/opt/mimicat/adapters/mimicat-v1-loop.pt}"
ADAPTER_DIR="${ADAPTER_DIR:-/opt/mimicat/adapters/mimicat-v1-loop}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-3000}"
STEPS="${STEPS:-150}"

echo "=== [1/4] Updating & compiling AURA v2.1.0 in ${AURA_DIR} ==="
if [ -d "${AURA_DIR}/.git" ]; then
  git -C "${AURA_DIR}" fetch origin main
  git -C "${AURA_DIR}" reset --hard origin/main
else
  git clone https://github.com/umouyoumou-del/AURA.git "${AURA_DIR}"
fi
make -C "${AURA_DIR}" -j"$(nproc)" libaura.so

echo "=== [2/4] Updating DeepInfer-ECS in ${DI_DIR} ==="
if [ -d "${DI_DIR}/.git" ]; then
  git -C "${DI_DIR}" fetch origin main
  git -C "${DI_DIR}" reset --hard origin/main
else
  git clone https://github.com/umouyoumou-del/DeepInfer-ECS.git "${DI_DIR}"
fi

export AURA_DIR="${AURA_DIR}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-36}"
cd "${DI_DIR}"

echo "=== [3/4] Building MimiCat V1 (120B) Sandwich Loop dataset (${TOTAL_SAMPLES} samples) ==="
if [ ! -s "${DATA_OUT}" ]; then
  python3 -c "import datasets" 2>/dev/null || pip install -q datasets
  python3 -m deepinfer.ling3.build_mimicat_loop_dataset \
    --mode hf \
    --out "${DATA_OUT}" \
    --total "${TOTAL_SAMPLES}" \
    --max-chars 5000 \
    --implicit-ratio 0.20
else
  echo "Reusing existing dataset at ${DATA_OUT}"
fi

echo "=== [4/4] Training 120B Weight-Tied Sandwich Loop + LoRA on NVIDIA A2 + 36-core AURA ==="
python3 -m deepinfer.ling3.train_mimicat_v1_loop_cot \
  --model "${MODEL_DIR}" \
  --data "${DATA_OUT}" \
  --out "${CKPT_OUT}" \
  --adapter-dir "${ADAPTER_DIR}" \
  --active-experts 0 \
  --rank 16 --alpha 32 \
  --first-trained-layer 20 --loop-start 20 --loop-end 32 --loop-max-r 2 \
  --seq-len 1024 --ce-chunk 512 --grad-accum 4 \
  --lr 2e-4 --steps "${STEPS}" \
  --device cuda:0

echo "=== DONE! Adapter ready at ${ADAPTER_DIR} (strictly 120B base preserved) ==="
