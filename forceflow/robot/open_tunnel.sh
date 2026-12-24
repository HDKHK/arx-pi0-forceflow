#!/usr/bin/env bash
# 机器人上执行；只转发网络，不接触ROS。密码由SSH交互输入，不保存密码。
set -e
: "${INFERENCE_SSH_TARGET:?Set INFERENCE_SSH_TARGET to user@server}"
INFERENCE_SSH_PORT="${INFERENCE_SSH_PORT:-22}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/runtime"
SOCKET="$SCRIPT_DIR/runtime/tunnel.sock"
if ssh -S "$SOCKET" -O check -p "$INFERENCE_SSH_PORT" "$INFERENCE_SSH_TARGET" 2>/dev/null; then
    echo "ForceFlow SSH隧道已在运行。"
    exit 0
fi
exec ssh -M -S "$SOCKET" -fNT -p "$INFERENCE_SSH_PORT" \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$SCRIPT_DIR/runtime/known_hosts" \
    -L 127.0.0.1:10094:127.0.0.1:10094 "$INFERENCE_SSH_TARGET"
