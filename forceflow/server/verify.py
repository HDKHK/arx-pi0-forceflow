"""只读验证入口，不导入ROS、不创建控制发布者。

查看服务：python verify.py --info-only
网络预测：python verify.py --repeat 3 --noise-mode fixed --seed 42
服务器离线一致性：python verify.py --self-check --weights raw --device cuda:0
"""
import os
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from transport import PolicyClient


def make_png(rgb):
    """复用机器人实际的RGB→BGR→OpenCV PNG路径，解码后检查RGB逐像素一致。"""
    import cv2
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG编码失败")
    payload = encoded.tobytes()
    with Image.open(io.BytesIO(payload)) as decoded:
        np.testing.assert_array_equal(np.asarray(decoded), rgb)
    return payload


def self_check(args):
    """用真实验证观测比较线上预处理和训练Dataset，再比较相同噪声下的采样。"""
    import sys
    sys.path.insert(0, str(Path(os.environ.get("FORCEFLOW_PROJECT_ROOT", "/home/wjb/ForceFlow_Project/code")).resolve()))
    import torch
    from policy_backend import ForceFlowPolicy
    from dataset.arx_dataset import ARXDataset, unnormalize
    from pipeline.model import sample_actions, to_device

    policy = ForceFlowPolicy(args)
    config = policy.config
    dataset = ARXDataset(config, "val", policy.normalizer)
    row = dataset[args.index]
    episode, t = dataset.windows[args.index]
    _, start, _ = dataset.episodes[episode]
    indices = np.maximum(start, np.arange(t-config["To"]+1, t+1))
    observation = {"qpos": dataset.root["data/qpos"].oindex[indices], "images": {}}
    if count := policy.metadata.get("force_history"):
        for name in policy.metadata["force_fields"]:
            observation[name] = dataset.root[f"data/{name}"][t-count+1:t+1]
    for name in config["camera_names"]:
        frames = dataset.root["data/"+name].oindex[indices]
        observation["images"][name] = [make_png(frame) for frame in frames]
    # 不用自然图像外观猜颜色，额外用已知RGB色块检查编码链路。
    color = np.broadcast_to(np.array([250, 7, 33], np.uint8), (240, 320, 3)).copy()
    make_png(color)
    prepared = policy.prepare_observation(observation)
    differences = {}
    for name, expected in row["condition_cfg"].items():
        differences[name] = float((prepared[name][0]-expected).abs().max())
        torch.testing.assert_close(prepared[name][0], expected, rtol=0, atol=0)
    expected_conditions = to_device({k:v[None] for k,v in row["condition_cfg"].items()}, policy.device)
    generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(1, config["horizon"], 7, generator=generator).to(policy.device)
    with torch.inference_mode(), torch.autocast(policy.device.type, dtype=torch.bfloat16, enabled=policy.autocast):
        normalized = sample_actions(policy.policy, expected_conditions, noise, policy.steps, args.weights == "ema")
    expected_actions = unnormalize(normalized.cpu().numpy()[0], policy.normalizer["fields"]["action"])
    actual, timing = policy.predict_timed(observation, args.seed)
    np.testing.assert_allclose(actual, expected_actions, rtol=1e-5, atol=1e-5)
    print(json.dumps({"weights":args.weights, "checkpoint_step":policy.metadata["checkpoint_step"],
        "observation_source":"processed validation dataset, not live feedback", "index":args.index,
        "preprocess_max_difference":differences,
        "prediction_max_difference_raw":float(np.abs(actual-expected_actions).max()),
        "shape":list(actual.shape), "timing_ms":{k:v*1000 for k,v in timing.items()}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:10094")
    parser.add_argument("--info-only", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--noise-mode", choices=["fixed","random"], default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-check", action="store_true", help="仅在服务器检查真实数据/模型一致性")
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("FORCEFLOW_PROJECT_ROOT", "/home/wjb/ForceFlow_Project/code")).resolve()/"runs/arx_no_force/checkpoints/step_044000.pt")
    parser.add_argument("--weights", choices=["raw","ema"], default="raw")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--index", type=int, default=100)
    args = parser.parse_args()
    if args.self_check:
        self_check(args)
        return
    client = PolicyClient(args.url)
    try:
        print(json.dumps(client.metadata, ensure_ascii=False, indent=2))
        if args.info_only:
            return
        steps = client.metadata["n_obs_steps"]
        names = client.metadata["camera_names"]
        rgb = np.broadcast_to(np.array([250,7,33],np.uint8), (240,320,3)).copy()
        payload = make_png(rgb)
        observation = {"qpos":np.zeros((steps,7),np.float32),
                       "images":{name:[payload]*steps for name in names}}
        for name in client.metadata.get("force_fields", []):
            observation[name] = np.zeros((client.metadata["force_history"], 6), np.float32)
        predictions, seeds = [], []
        for index in range(args.repeat):
            result = client.predict(observation, index+1, args.seed, args.noise_mode)
            assert result["actions"].shape == (client.metadata["horizon"],7)
            assert np.isfinite(result["actions"]).all()
            predictions.append(result["actions"])
            seeds.append(result["effective_seed"])
            print(json.dumps({"request":index+1,"effective_seed":seeds[-1],
                "round_trip_ms":result["round_trip_s"]*1000,
                "first_action":predictions[-1][0].tolist()}, ensure_ascii=False))
        if args.noise_mode == "fixed" and predictions:
            for value in predictions[1:]:
                np.testing.assert_allclose(value,predictions[0],rtol=1e-5,atol=1e-5)
        if args.noise_mode == "random" and len(seeds)>1:
            assert len(set(seeds))==len(seeds)
        print("协议/预测检查通过；全部为合成输入，未订阅或控制机器人。")
    finally:
        client.close()


if __name__ == "__main__":
    main()
