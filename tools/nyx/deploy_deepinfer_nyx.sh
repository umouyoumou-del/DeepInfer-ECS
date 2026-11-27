#!/bin/sh
# Switch the Nyx-RP-9B service on the A2 host from llama.cpp to DeepInfer-ECS (fast Qwen3.5 path).
#
#   sh deploy_deepinfer_nyx.sh            # install unit, stop llama-server, start DeepInfer on :8448
#   sh rollback_llamacpp_nyx.sh           # back to llama.cpp
#
# Same port (8448), same API key, same model alias, so nyx-gate / nginx / MaiBot need no change.
# llama.cpp stays installed; its unit file is saved to /opt/llama/llamacpp-nyx.service.saved and the
# unit is masked (only after DeepInfer is healthy), so nyx-gate cannot start it next to DeepInfer.
set -eu
SRC=${SRC:-/opt/diq/src}
VENV=${VENV:-/opt/diq/venv}
MODEL=${MODEL:-/opt/diq/models/Nyx-RP-9B-Instruct-2608-v1.Q4_K_M.gguf}
META=${META:-/opt/diq/meta/nyx-rp-9b}
KEYFILE=${KEYFILE:-/opt/diq/nyx_api_key}
CTX=${CTX:-32768}
PORT=${PORT:-8448}
UNIT_LLAMA=/etc/systemd/system/llamacpp-nyx.service
SAVED_LLAMA=/opt/llama/llamacpp-nyx.service.saved

test -f "$MODEL" && test -f "$META/tokenizer.json" && test -f "$SRC/deepinfer/qwen35/server.py"

# 1. reuse llama-server's API key (root-only file; never printed)
if [ ! -s "$KEYFILE" ]; then
  ( umask 077; systemctl cat llamacpp-nyx | grep -o -- '--api-key [^ ]*' | cut -d' ' -f2 | tr -d '\n' > "$KEYFILE" )
fi
test -s "$KEYFILE"

# 2. systemd unit
cat > /etc/systemd/system/deepinfer-nyx.service <<UNIT
[Unit]
Description=DeepInfer-ECS fast Qwen3.5 server (Nyx-RP-9B Q4_K_M, CUDA graphs + MTP)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/diq
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH=$SRC
ExecStart=$VENV/bin/python -m deepinfer.qwen35.server -m $MODEL --meta $META --host :: --port $PORT --api-key-file $KEYFILE --alias nyx-rp-9b -c $CTX
Restart=always
RestartSec=5
TimeoutStartSec=600
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload

# 3. switch: free the port, start DeepInfer, and only then fence llama.cpp off
systemctl stop llamacpp-nyx 2>/dev/null || true
systemctl disable llamacpp-nyx 2>/dev/null || true
systemctl enable deepinfer-nyx
systemctl restart deepinfer-nyx
ok=0
for i in $(seq 1 150); do
  sleep 2
  if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then
    echo "deepinfer-nyx healthy after $((i * 2)) s"
    ok=1
    break
  fi
done
if [ "$ok" != 1 ]; then
  echo "deepinfer-nyx did not become healthy (journalctl -u deepinfer-nyx); llama.cpp left unmasked" >&2
  exit 1
fi
if [ -f "$UNIT_LLAMA" ] && [ ! -L "$UNIT_LLAMA" ]; then
  cp -p "$UNIT_LLAMA" "$SAVED_LLAMA"
  rm "$UNIT_LLAMA"
  systemctl daemon-reload
fi
systemctl mask llamacpp-nyx
systemctl daemon-reload
echo "llamacpp-nyx masked (unit file saved as $SAVED_LLAMA)"
