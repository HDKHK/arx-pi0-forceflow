"""离线动作评估：真实单位、逐预测步、固定逐帧噪声，比较原网络/EMA及保持状态基线。

训练中调用evaluate；独立运行示例：python -m pipeline.evaluate --checkpoint runs/正式运行/last.pt。
结果JSON和最近一次完整预测NPZ写入指定运行目录，不连接机器人。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset.arx_dataset import ARXDataset, unnormalize, worker_init
from pipeline.model import build_policy, sample_actions, to_device


def action_metrics(prediction, target, identities, seed):
    error = np.rad2deg(np.abs(prediction[..., :6] - target[..., :6]))
    grip = np.abs(prediction[..., 6] - target[..., 6])
    worst = np.unravel_index(np.argmax(error), error.shape)
    return {"seed": seed, "windows": len(error), "steps": error.shape[1],
            "joint_mae_deg": float(error.mean()), "joint_p95_deg": float(np.quantile(error, .95)),
            "joint_max_deg": float(error.max()), "joint_fraction_above_2deg": float((error > 2).mean()),
            "window_fraction_above_2deg": float((error.max(axis=(1, 2)) > 2).mean()),
            "per_step_joint_mae_deg": error.mean(axis=(0, 2)).tolist(),
            "per_step_joint_max_deg": error.max(axis=(0, 2)).tolist(),
            "per_joint_mae_deg": error.mean(axis=(0, 1)).tolist(),
            "gripper_mae_raw": float(grip.mean()), "gripper_max_raw": float(grip.max()),
            "worst_source_frame_index": int(identities[worst[0]]),
            "worst_prediction_step": int(worst[1]), "worst_joint_index": int(worst[2])}


def evaluate(policy, config, normalizer, output, step, device, limit=0):
    start = time.monotonic()
    was_training = policy.training
    policy.eval()
    dataset = ARXDataset(config, "val", normalizer)
    episode_names = [name for name, _, _ in dataset.episodes]
    if limit:
        indices = np.linspace(0, len(dataset)-1, min(limit, len(dataset)), dtype=int).tolist()
        dataset = Subset(dataset, indices)
    e = config["evaluation"]
    loader = DataLoader(dataset, batch_size=e["batch_size"], shuffle=False,
                        num_workers=e["num_workers"], worker_init_fn=worker_init)
    versions = ["raw", "ema"] if e["compare_raw_and_ema"] else ["ema"]
    with_force = bool(config.get("force_history"))
    model = "ForceFlow_dual_coinft_absolute_joints" if with_force else "ForceFlow_no_force_absolute_joints"
    report = {"step": step, "model": model,
              "observation_steps": config["To"], "prediction_steps": config["horizon"],
              "windows": len(dataset), "limited_check": bool(limit),
              "metrics": {v: {str(h): [] for h in e["horizons"]} for v in versions}, "hold_baseline": {}}
    if with_force:
        report["force_history"] = config["force_history"]
    targets, identities, valid_lengths, episode_ids = [], [], [], []
    hold_predictions, saved_predictions = [], {}
    # DataLoader初始化等也不推进训练CPU/CUDA随机数状态。
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode():
        for seed in e["seeds"]:
            all_predictions = {v: [] for v in versions}
            sums = {v: [0.0, 0] for v in versions}
            for batch_number, batch in enumerate(loader):
                ids = batch["source_frame_index"].tolist()
                noises, times = [], []
                for identity in ids:
                    generator = torch.Generator().manual_seed(seed * 1_000_003 + identity)
                    noises.append(torch.randn(config["horizon"], 7, generator=generator))
                    times.append(torch.rand((), generator=generator))
                noise = torch.stack(noises).to(device)
                t = torch.stack(times).to(device)
                inputs = to_device(batch["condition_cfg"], device)
                x0 = batch["x0"].to(device)
                mask = torch.arange(config["horizon"], device=device)[None] < batch["valid_steps"].to(device)[:, None]
                for version in versions:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        normalized = sample_actions(policy, inputs, noise, e["sample_steps"], version == "ema")
                        network = policy.model_ema if version == "ema" else policy.model
                        xt, _, _ = policy.add_noise(x0, t=t, eps=noise)
                        velocity = network["diffusion"](xt, t, network["condition"](inputs))
                        loss = (velocity.float() - (x0 - noise)).square()
                    sums[version][0] += float((loss * mask[..., None]).sum())
                    sums[version][1] += int(mask.sum()) * 7
                    actions = unnormalize(normalized.cpu().numpy(), normalizer["fields"][config["action_field"]])
                    all_predictions[version].append(actions)
                if seed == e["seeds"][0]:
                    targets.append(batch["raw_action"].numpy())
                    identities.extend(ids)
                    episode_ids.extend(batch["episode_index"].tolist())
                    valid_lengths.extend(batch["valid_steps"].tolist())
                    hold_predictions.append(np.repeat(batch["raw_state"].numpy()[:, None], config["horizon"], axis=1))
                if batch_number % 25 == 0:
                    print(f"评估step={step}, seed={seed}, batch={batch_number+1}/{len(loader)}", flush=True)
            target = np.concatenate(targets)
            ids = np.asarray(identities)
            valid = np.asarray(valid_lengths)
            segments = np.asarray(episode_ids)
            for version in versions:
                prediction = np.concatenate(all_predictions[version])
                saved_predictions[f"{version}_seed_{seed}"] = prediction
                for horizon in e["horizons"]:
                    keep = valid >= horizon
                    if keep.any():
                        row = action_metrics(prediction[keep, :horizon], target[keep, :horizon], ids[keep], seed)
                        if with_force:
                            row["per_segment"] = {
                                name: action_metrics(prediction[selected, :horizon], target[selected, :horizon],
                                                     ids[selected], seed)
                                for i, name in enumerate(episode_names)
                                if (selected := keep & (segments == i)).any()
                            }
                        row["flow_validation_mse"] = sums[version][0] / sums[version][1]
                        report["metrics"][version][str(horizon)].append(row)
        hold = np.concatenate(hold_predictions)
        for horizon in e["horizons"]:
            keep = valid >= horizon
            if keep.any():
                report["hold_baseline"][str(horizon)] = action_metrics(hold[keep, :horizon], target[keep, :horizon], ids[keep], 0)
    policy.train(was_training)
    policy.model_ema.eval()
    report["elapsed_s"] = time.monotonic() - start
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"step_{step:06d}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    np.savez_compressed(output / "latest_predictions.npz", targets=target, source_frame_indices=ids,
                        valid_steps=valid, **saved_predictions)
    print("动作评估",json.dumps({v: {h: {"mae": float(np.mean([r["joint_mae_deg"] for r in rows])),
                   "max": max(r["joint_max_deg"] for r in rows)} for h,rows in values.items() if rows}
                   for v,values in report["metrics"].items()}),flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="仅诊断时限制验证窗口；正式评估不指定")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = build_policy(saved["config"]).to(device)
    policy.load_state_dict(saved["policy"], strict=True)
    evaluate(policy, saved["config"], saved["normalizer"], args.checkpoint.parent / "evaluation",
             saved["step"], device, args.limit)


if __name__ == "__main__":
    main()
