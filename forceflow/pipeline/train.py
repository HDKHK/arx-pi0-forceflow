"""三卡ForceFlow训练入口；训练/评估/权重均保存在code/runs。

运行：bash start_training.sh --run-name arx_no_force
续训：bash start_training.sh --resume runs/arx_no_force/last.pt
检查：.venv/bin/python -m pipeline.train --check-only
batch_size是每卡批量；step表示一次优化器更新，无梯度累积。
"""
import argparse
import copy
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataset.arx_dataset import ARXDataset, fit_normalizer, normalize, unnormalize, worker_init
from pipeline.model import ROOT, build_policy, sample_actions, to_device
from pipeline.evaluate import evaluate


def rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def check(config, normalizer, device):
    train = ARXDataset(config, "train", normalizer)
    val = ARXDataset(config, "val", normalizer)
    batch = next(iter(DataLoader(train, batch_size=2)))
    spec = normalizer["fields"][config["action_field"]]
    roundtrip = unnormalize(normalize(batch["raw_action"].numpy(), spec), spec)
    assert np.max(np.abs(roundtrip - batch["raw_action"].numpy())) < 1e-5
    for dataset in [train, val]:
        for episode, (_, start, stop) in enumerate(dataset.episodes):
            assert stop > start
        for index in [0, len(dataset)-1]:
            row = dataset[index]
            assert row["x0"].shape == (config["horizon"], 7)
            assert row["condition_cfg"]["lowdim"].shape == (config["To"], 7)
            if history := config.get("force_history"):
                assert row["condition_cfg"]["force"].shape == (history, 12)
                assert row["valid_steps"] == config["horizon"]
    policy = build_policy(config).to(device)
    batch = to_device(batch, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = policy(batch["x0"], batch["condition_cfg"])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.model.parameters())
    policy.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = sample_actions(policy, batch["condition_cfg"], torch.randn_like(batch["x0"]), 20, False)
    assert output.shape == (2, config["horizon"], 7) and torch.isfinite(output).all()
    print(json.dumps({"train_windows": len(train), "val_anchors": len(val),
                      "train_episodes": len(train.episodes), "val_episodes": len(val.episodes),
                      "trainable_parameters": sum(p.numel() for p in policy.model.parameters()),
                      "loss": float(loss.detach()), "sample_shape": list(output.shape),
                      "normalization_roundtrip_max": float(np.max(np.abs(roundtrip-batch["raw_action"].cpu().numpy())))}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/arx_whiteboard_force.yaml")
    parser.add_argument("--run-name", help="运行目录名称，默认读配置")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--overfit-windows", type=int, default=0, help="诊断专用：固定少量训练窗口")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    saved = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if saved:
        config = copy.deepcopy(saved["config"])
    for name, value in [("max_steps", args.max_steps), ("batch_size_per_gpu", args.batch_size), ("evaluate_every", args.eval_every)]:
        if value is not None:
            config["training"][name] = value
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    normalizer = saved["normalizer"] if saved else fit_normalizer(config)
    if args.check_only:
        check(config, normalizer, device)
        return
    run_name = args.run_name or config.get("run_name", "arx_no_force")
    output = args.resume.parent if saved else ROOT/"runs"/run_name
    output.mkdir(parents=True, exist_ok=True)
    if not saved and (output/"last.pt").exists():
        raise FileExistsError("已有权重，请使用--resume续训，或更换--run-name。")
    train = ARXDataset(config, "train", normalizer)
    if args.overfit_windows:
        train = Subset(train, np.linspace(0, len(train)-1, args.overfit_windows, dtype=int).tolist())
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=config["seed"], shuffle=True)
    settings = config["training"]
    generator = torch.Generator().manual_seed(config["seed"]+rank)
    loader = DataLoader(train, batch_size=settings["batch_size_per_gpu"], sampler=sampler,
                        num_workers=settings["num_workers"], pin_memory=True, drop_last=False,
                        persistent_workers=True, worker_init_fn=worker_init, generator=generator)
    policy = build_policy(config).to(device)
    if saved:
        policy.load_state_dict(saved["policy"], strict=True)
    model = DistributedDataParallel(policy, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else policy
    optimizer = torch.optim.Adam(policy.model.parameters(), lr=settings["lr"])
    if saved:
        assert saved["world_size"] == world, "保持卡数可恢复对应的随机数与采样位置。"
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng_states"][rank], device)
    else:
        torch.manual_seed(config["seed"]+rank)
    step = saved["step"] if saved else 0
    epoch = saved["epoch"] if saved else 0
    skip = saved["batch_in_epoch"] if saved else 0
    best = saved.get("best", {}) if saved else {}
    policy.train()
    policy.model_ema.eval()
    if rank == 0:
        (output/"config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        (output/"normalizer.json").write_text(json.dumps(normalizer, indent=2))
        print(f"训练启动：{world}卡，每卡batch={settings['batch_size_per_gpu']}，更新{step}→{settings['max_steps']}，窗口数={len(train)}", flush=True)
    start = last_log = time.monotonic()
    last_step = step
    while step < settings["max_steps"]:
        sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(loader):
            if batch_index < skip:
                continue
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=settings["precision"] == "bf16"):
                loss = model(batch["x0"], batch["condition_cfg"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"rank={rank} step={step}: non-finite loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            policy.ema_update()
            policy.model_ema.eval()
            step += 1
            if step % settings["log_every"] == 0:
                average = loss.detach().clone()
                if world > 1:
                    dist.all_reduce(average)
                if rank == 0:
                    now = time.monotonic()
                    record = {"step": step, "epoch": epoch, "loss": float(average)/world,
                              "gradient_norm": float(gradient_norm), "updates_per_s": (step-last_step)/(now-last_log),
                              "peak_gpu_gb": torch.cuda.max_memory_allocated(device)/1024**3,
                              "elapsed_s": now-start}
                    print(json.dumps(record), flush=True)
                    with (output/"train.jsonl").open("a") as file:
                        file.write(json.dumps(record)+"\n")
                    last_log, last_step = now, step
            final = step == settings["max_steps"]
            do_eval = settings["evaluate_every"] > 0 and (step % settings["evaluate_every"] == 0 or final)
            if step % settings["save_every"] == 0 or do_eval or final:
                local_rng = rng_state(device)
                states = [None]*world
                if world > 1:
                    dist.all_gather_object(states, local_rng)
                else:
                    states = [local_rng]
                failure = [None]
                if rank == 0:
                    try:
                        report = evaluate(policy, config, normalizer, output/"evaluation", step, device, args.eval_limit) if do_eval else None
                        improvements = []
                        if report:
                            for label, horizon, metric in [("best8_mae", "8", "joint_mae_deg"), ("best8_max", "8", "joint_max_deg"), ("best64_max", "64", "joint_max_deg")]:
                                for version, metrics in report["metrics"].items():
                                    rows = metrics[horizon]
                                    score = float(np.mean([r[metric] for r in rows])) if metric == "joint_mae_deg" else max(r[metric] for r in rows)
                                    if score < best.get(label, {}).get("score", float("inf")):
                                        best[label] = {"score": score, "step": step, "weights": version}
                                        if label not in improvements:
                                            improvements.append(label)
                        payload = {"config": config, "normalizer": normalizer, "policy": policy.state_dict(),
                                   "optimizer": optimizer.state_dict(), "step": step, "epoch": epoch,
                                   "batch_in_epoch": batch_index+1, "best": best,
                                   "rng_states": states, "world_size": world}
                        save_checkpoint(output/"last.pt", payload)
                        if do_eval:
                            # 每个评估点保留原网络与EMA的FP32权重；优化器仅放在最新续训文件中。
                            archive = output/"checkpoints"
                            archive.mkdir(exist_ok=True)
                            weights = {key: payload[key] for key in ["config", "normalizer", "policy", "step"]}
                            weights["checkpoint_type"] = "inference_weights_raw_and_ema_fp32"
                            save_checkpoint(archive/f"step_{step:06d}.pt", weights)
                        for label in improvements:
                            shutil.copyfile(output/"last.pt", output/f"{label}.pt")
                        (output/"best.json").write_text(json.dumps(best, indent=2))
                        print(f"已保存step={step}；best={best}", flush=True)
                    except Exception as error:
                        failure[0] = repr(error)
                if world > 1:
                    dist.broadcast_object_list(failure, src=0)
                if failure[0]:
                    raise RuntimeError(failure[0])
                restore_rng(local_rng, device)
                last_log, last_step = time.monotonic(), step
            if final:
                break
        epoch += 1
        skip = 0
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
