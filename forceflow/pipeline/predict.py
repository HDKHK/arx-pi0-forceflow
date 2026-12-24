"""离线预测一个验证样本，不接机器人。输出64×7原始单位绝对目标NPZ。

python -m pipeline.predict --checkpoint runs/arx_no_force/last.pt --index 0 --weights ema --seed 42
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from dataset.arx_dataset import ARXDataset, unnormalize
from pipeline.model import build_policy, sample_actions, to_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--weights", choices=["raw", "ema"], default="ema")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config, normalizer = checkpoint["config"], checkpoint["normalizer"]
    row = ARXDataset(config, "val", normalizer)[args.index]
    inputs = to_device({key: value[None] for key,value in row["condition_cfg"].items()}, device)
    model = build_policy(config).to(device).eval()
    model.load_state_dict(checkpoint["policy"], strict=True)
    generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(1, config["horizon"], 7, generator=generator).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = sample_actions(model, inputs, noise, config["evaluation"]["sample_steps"], args.weights == "ema")
    actions = unnormalize(result.cpu().numpy()[0], normalizer["fields"][config["action_field"]])
    output = args.output or args.checkpoint.parent/"prediction.npz"
    np.savez_compressed(output, actions=actions, labels=row["raw_action"].numpy(),
                        valid_steps=row["valid_steps"], state=row["raw_state"].numpy(), seed=args.seed,
                        checkpoint_step=checkpoint["step"], weights=args.weights)
    print(f"已保存：{output}；shape={actions.shape}，前6维rad，第7维夹爪原始单位。")


if __name__ == "__main__":
    main()
