#!/bin/bash
set -e

IMAGE_NAME="pomdp64-cpu"
HASH_FILE=".docker_build_hash"

CURRENT_HASH=$(cat Dockerfile requirements.txt 2>/dev/null | sha256sum | awk '{print $1}')
STORED_HASH=""

if [ -f "$HASH_FILE" ]; then
  STORED_HASH=$(cat "$HASH_FILE")
fi

IMAGE_EXISTS=$(docker images -q "$IMAGE_NAME" 2> /dev/null)

if [[ -z "$IMAGE_EXISTS" ]] || [[ "$CURRENT_HASH" != "$STORED_HASH" ]]; then
  echo "[INFO] Dependencies or Dockerfile updated. Building ($IMAGE_NAME)..."
  docker build -t "$IMAGE_NAME" .
  echo "$CURRENT_HASH" > "$HASH_FILE"
else
  echo "[INFO] Image $IMAGE_NAME is up-to-date. Skipping build."
fi

# Ensure host-owned persistence folders exist before bind-mounting so SQLite WAL never hits root ownership
mkdir -p database Official_games/replays

ADMIN_SECRET_KEY="${ADMIN_SECRET_KEY:-$(python3 -c 'import secrets; print(secrets.token_hex(32))')}"
ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-}"
ALLOW_TRYCLOUDFLARE="${ALLOW_TRYCLOUDFLARE:-1}"
ALLOW_SAME_IP_MATCH="${ALLOW_SAME_IP_MATCH:-0}"

echo "[INFO] Launching Hardened Container (loopback 127.0.0.1:8000)..."
docker run -it --rm \
  --user $(id -u):$(id -g) \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  -e HOME=/tmp \
  -e ADMIN_SECRET_KEY="$ADMIN_SECRET_KEY" \
  -e ALLOWED_ORIGINS="$ALLOWED_ORIGINS" \
  -e ALLOW_TRYCLOUDFLARE="$ALLOW_TRYCLOUDFLARE" \
  -e ALLOW_SAME_IP_MATCH="$ALLOW_SAME_IP_MATCH" \
  --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v "$(pwd)":/app \
  "$IMAGE_NAME"