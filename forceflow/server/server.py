"""ForceFlow GPU推理服务；输入两步观测，返回完整64步动作，不连接机器人。

bash run_server.sh --checkpoint .../step_044000.pt --weights raw
默认127.0.0.1:10094，机器人端通过SSH隧道访问。--backend echo仅供无模型通信测试。
"""
import argparse
import asyncio
import importlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from transport import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, pack, unpack
from policy_backend import EchoPolicy, ForceFlowPolicy


async def run_server(args, policy):
    active = False

    async def handle(ws):
        nonlocal active
        if active:
            await ws.send(pack({"status": "error", "error": "已有推理会话，请先断开"}))
            await ws.close()
            return
        active = True
        sequence = 0
        try:
            await ws.send(pack({"status": "ok", "data": {"protocol_version": PROTOCOL_VERSION,
                **policy.metadata, "default_seed": args.seed, "default_noise_mode": args.noise_mode}}))
            async for raw in ws:
                try:
                    begin = time.perf_counter()
                    message = unpack(raw)
                    if message.get("type") != "predict":
                        raise ValueError("仅支持predict消息")
                    mode = message.get("noise_mode", args.noise_mode)
                    seed = int(message.get("seed", args.seed))
                    if mode not in ("fixed", "random") or not 0 <= seed < 2**63:
                        raise ValueError("无效噪声模式或种子")
                    effective = seed if mode == "fixed" else int(np.random.SeedSequence(
                        [seed, sequence]).generate_state(1, dtype=np.uint64)[0] % np.uint64(2**63))
                    sequence += 1
                    actions, timing = await asyncio.to_thread(policy.predict_timed, message["observation"], effective)
                    if actions.shape != (policy.metadata["horizon"], 7) or not np.isfinite(actions).all():
                        raise ValueError("模型输出必须为[H,7]有限绝对目标")
                    timing["request_to_response"] = time.perf_counter()-begin
                    await ws.send(pack({"status": "ok", "data": {
                        "request_id": message["request_id"], "actions": actions,
                        "effective_seed": effective, "noise_mode": mode,
                        "server_timing_s": timing, "server_inference_s": timing.get("backend_total", 0.0)}}))
                    print(json.dumps({"request": message["request_id"], "seed": effective,
                        "noise_mode": mode, "weights": policy.metadata.get("weights"),
                        "timing_ms": {k: round(v*1000, 2) for k,v in timing.items()}}), flush=True)
                except ConnectionClosed:
                    return
                except Exception as error:
                    traceback.print_exc()
                    await ws.send(pack({"status": "error", "error": f"{type(error).__name__}: {error}"}))
        except ConnectionClosed:
            pass
        finally:
            active = False

    async with serve(handle, args.host, args.port, compression=None,
                     max_size=MAX_MESSAGE_BYTES, ping_timeout=60):
        print(f"服务就绪：ws://{args.host}:{args.port}；"+json.dumps(policy.metadata, ensure_ascii=False), flush=True)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", choices=["raw", "ema"], default="raw")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--inference-steps", type=int, default=None, help="默认读取检查点评估设置，目前Euler20步")
    parser.add_argument("--backend", default="forceflow", help="forceflow、echo或module:Class")
    args = parser.parse_args()
    if args.backend != "echo" and args.checkpoint is None:
        parser.error("--checkpoint is required")
    if args.backend in ("forceflow", "echo"):
        factory = ForceFlowPolicy if args.backend == "forceflow" else EchoPolicy
    else:
        module, name = args.backend.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
    policy = factory(args)
    if hasattr(policy, "warmup"):
        policy.warmup()
    try:
        asyncio.run(run_server(args, policy))
    except KeyboardInterrupt:
        print("推理服务已停止。", flush=True)


if __name__ == "__main__":
    main()
