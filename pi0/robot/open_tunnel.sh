#!/usr/bin/env bash
# 在机器人执行。交互输入服务器SSH密码，不在文件中保存密码。
# 后台转发本机10093到GPU服务器127.0.0.1:10093；不会接触ROS。
set -e
: "${INFERENCE_SSH_TARGET:?Set INFERENCE_SSH_TARGET to user@server}"
INFERENCE_SSH_PORT="${INFERENCE_SSH_PORT:-22}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/runtime"
SOCKET="$SCRIPT_DIR/runtime/tunnel.sock"
if ssh -S "$SOCKET" -O check -p "$INFERENCE_SSH_PORT" "$INFERENCE_SSH_TARGET" 2>/dev/null; then
    echo "推理SSH隧道已在运行。"
    exit 0
fi
exec ssh -M -S "$SOCKET" -fNT -p "$INFERENCE_SSH_PORT" \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$SCRIPT_DIR/runtime/known_hosts" \
    -L 127.0.0.1:10093:127.0.0.1:10093 "$INFERENCE_SSH_TARGET"
