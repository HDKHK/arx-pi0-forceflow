import argparse
from collections import Counter
import json
import math
from pathlib import Path


def candidates(run_dir, model, weights):
    checkpoints = run_dir / "checkpoints"
    if model == "pi0":
        path = run_dir / "validation.jsonl"
        losses = {row["step"]: row["loss"] for line in path.read_text().splitlines()
                  if line.strip() for row in [json.loads(line)]}
        paths = {int(p.name): p / "pretrained_model" for p in checkpoints.iterdir()
                 if p.name.isdecimal() and (p / "pretrained_model/model.safetensors").is_file()}
    else:
        paths = {int(p.stem.removeprefix("step_")): p for p in checkpoints.glob("step_*.pt")}
        losses = {}
        for path in (run_dir / "evaluation").glob("step_*.json"):
            report = json.loads(path.read_text())
            if report["limited_check"]:
                continue
            rows = report["metrics"][weights]["64"]
            if rows:
                losses[report["step"]] = sum(row["flow_validation_mse"] for row in rows) / len(rows)
    return [(step, losses[step], str(paths[step].resolve()))
            for step in sorted(paths.keys() & losses.keys()) if math.isfinite(losses[step])]


def select(run_dir, model, weights):
    rows = candidates(run_dir, model, weights)
    if not rows:
        raise ValueError("没有同时包含有限验证 loss 和已保存权重的检查点。")
    best = min(range(len(rows)), key=lambda index: rows[index][1])
    return {
        "model": model, "weights": weights if model == "forceflow" else None,
        "best_step": rows[best][0], "trials_per_checkpoint": 10,
        "checkpoints": [dict(step=step, validation_loss=loss, checkpoint=path)
                        for step, loss, path in rows[max(0, best - 5):best + 6]],
    }


def record_trial(path, selection, step, trial, success):
    if step not in {row["step"] for row in selection["checkpoints"]}:
        raise ValueError("检查点不在选定列表。")
    if not 1 <= trial <= selection["trials_per_checkpoint"]:
        raise ValueError("试验编号超出范围。")
    rows = json.loads(path.read_text()) if path.exists() else []
    if any((row["step"], row["trial"]) == (step, trial) for row in rows):
        raise ValueError("该检查点的试验编号已记录。")
    rows.append(dict(step=step, trial=trial, success=success))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, indent=2) + "\n")
    temporary.replace(path)
    total = Counter(row["step"] for row in rows)
    passed = Counter(row["step"] for row in rows if row["success"])
    return {step: {"successes": passed[step], "trials": count, "success_rate": passed[step] / count}
            for step, count in sorted(total.items())}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("--run-dir", type=Path, required=True)
    choose.add_argument("--model", choices=("pi0", "forceflow"), required=True)
    choose.add_argument("--weights", choices=("raw", "ema"), default="ema")
    choose.add_argument("--output", type=Path, required=True)
    record = commands.add_parser("record")
    record.add_argument("--selection", type=Path, required=True)
    record.add_argument("--results", type=Path, required=True)
    record.add_argument("--step", type=int, required=True)
    record.add_argument("--trial", type=int, required=True)
    record.add_argument("--outcome", choices=("success", "failure"), required=True)
    args = parser.parse_args()
    if args.command == "select":
        result = select(args.run_dir, args.model, args.weights)
        with args.output.open("x") as file:
            file.write(json.dumps(result, indent=2) + "\n")
    else:
        result = record_trial(args.results, json.loads(args.selection.read_text()),
                              args.step, args.trial, args.outcome == "success")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
