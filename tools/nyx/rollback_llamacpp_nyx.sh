#!/bin/sh
# Undo deploy_deepinfer_nyx.sh: stop DeepInfer and give port 8448 back to llama-server.
set -eu
SAVED_LLAMA=/opt/llama/llamacpp-nyx.service.saved
systemctl disable --now deepinfer-nyx || true
systemctl unmask llamacpp-nyx || true
if [ -f "$SAVED_LLAMA" ] && [ ! -f /etc/systemd/system/llamacpp-nyx.service ]; then
  cp -p "$SAVED_LLAMA" /etc/systemd/system/llamacpp-nyx.service
fi
systemctl daemon-reload
systemctl enable llamacpp-nyx 2>/dev/null || true
systemctl start llamacpp-nyx
for i in $(seq 1 60); do
  sleep 2
  if curl -s -m 3 http://127.0.0.1:8448/health | grep -q '"ok"'; then
    echo "llamacpp-nyx healthy after $((i * 2)) s"
    exit 0
  fi
done
echo "llamacpp-nyx did not become healthy; see: journalctl -u llamacpp-nyx" >&2
exit 1
