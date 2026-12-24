"""将带力白板原始轨迹转换为按时间分段的 ForceFlow Zarr。

在项目根目录执行：
  .venv/bin/python -m dataset.prepare_whiteboard_force --plan-only
  .venv/bin/python -m dataset.prepare_whiteboard_force

--plan-only 只统计裁剪、划分和窗口，不写入数据。
"""
import argparse
import importlib.util
import json
from math import ceil
from pathlib import Path
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
import zarr

from dataset.arx_dataset import COINFT_FIELDS


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_episode(path, fps):
    manifest = json.loads((path / "episode.json").read_text())
    if (manifest["side"], manifest["action_kind"], manifest["frame_rate"]) != ("right", "joint", fps):
        raise ValueError(f"{path.name} 的机械臂、动作类型或采样频率与配置不符。")

    files = manifest["files"]
    frames = manifest["frames"]
    count = manifest["frame_count"]
    timestamps = np.asarray([frame["timestamp"] for frame in frames], dtype=np.float64)
    if (timestamps.shape != (count,) or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
            or [frame["frame_idx"] for frame in frames] != list(range(count))):
        raise ValueError(f"{path.name} 的帧号或时间戳不连续。")

    with np.load(path / files["low_dim"], allow_pickle=False) as archive:
        low_dim = {name: archive[name] for name in ("qpos", "action")}
    with np.load(path / files["force"], allow_pickle=False) as archive:
        force = {name: archive[name] for name in (*COINFT_FIELDS, "timestamp", "sync_offset_s", "sequence")}
        warnings = int(archive["zero_check_warning"].sum())

    if any(values.shape != (count, width) or not np.isfinite(values).all()
           for arrays, width in ((low_dim, 7), ({n: force[n] for n in COINFT_FIELDS}, 6))
           for values in arrays.values()):
        raise ValueError(f"{path.name} 的关节或 CoinFT 数组形状、数值异常。")

    right_stamps = np.asarray([frame["topic_stamps"]["arm_status_right"] for frame in frames])
    offsets = force["sync_offset_s"]
    if (any(force[name].shape != (count,) for name in ("timestamp", "sync_offset_s", "sequence"))
            or not np.allclose(force["timestamp"] - right_stamps, offsets, rtol=0, atol=1e-6)
            or np.any(np.abs(offsets) > manifest["force"]["sync_limit_s"])):
        raise ValueError(f"{path.name} 的 CoinFT 与右臂状态对齐校验失败。")
    if manifest["force"]["axes"] != ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]:
        raise ValueError(f"{path.name} 的六轴力通道顺序与配置不符。")
    differences = np.diff(force["sequence"].astype(np.int64))
    # Teensy 的 uint32 序号允许回绕。连续重复的观测保留并计数。
    if np.any((differences < 0) & (differences > -(2**31))) or warnings:
        raise ValueError(f"{path.name} 存在 CoinFT 序号倒退或零点警告，需先复核。")
    quality = {"repeated_force_sequences": int(np.count_nonzero(differences == 0)),
               "max_force_sync_ms": float(np.max(np.abs(offsets)) * 1000)}
    return manifest, timestamps, low_dim | {n: force[n] for n in COINFT_FIELDS}, quality


def plan_episodes(config):
    options = config["preparation"]
    scripts = Path(options.get("scripts_dir", Path(__file__).resolve().parents[2] / "data_preprocess"))
    smooth = load_script(scripts / "data_smooth.py")
    cutter = load_script(scripts / "data_cut.py")
    smooth_args = SimpleNamespace(
        joint_filter="gaussian", joint_windows=[options["gaussian_window"]] * 6,
        spike_window=11, smooth_window=11, jitter_window=15, jitter_threshold_scale=0.15,
        sigma=6.0, joint_threshold=0.08, position_threshold=0.01, angle_threshold=0.08,
        gripper_threshold=0.5, other_threshold=0.5, no_smooth=False,
        no_jitter_filter=False, smooth_gripper=False,
    )
    cut_args = SimpleNamespace(
        window_frames=15, joint_tolerance_deg=0.5, gripper_tolerance=0.05,
        min_static_frames=30, head_search_seconds=5.0, trim_ratio=options["trim_ratio"],
    )
    history = max(config["To"], config["force_history"])
    min_frames = history + config["horizon"] - 1
    episodes = []
    source_start = 0
    ratio = options["val_ratio"]
    if not 0 < ratio < 1:
        raise ValueError("val_ratio 必须在 0 和 1 之间。")

    paths = sorted(Path(options["raw_root"]).glob("episode_*/"))
    if not paths:
        raise ValueError("没有找到带力原始轨迹。")
    if (expected := options.get("expected_episodes")) is not None and len(paths) != expected:
        raise ValueError(f"实际轨迹 {len(paths)} 条，配置要求 {expected} 条。")
    split_mode = options.get("split_mode", "frame")
    if split_mode not in ("episode", "frame"):
        raise ValueError(f"未知的划分模式：{split_mode}")
    train_episodes = len(paths) - ceil(len(paths) * ratio)
    if split_mode == "episode" and train_episodes < 1:
        raise ValueError("按整条轨迹划分后没有训练集。")

    for episode_index, path in enumerate(paths):
        manifest, times, raw, quality = read_episode(path, config["fps"])
        joint_fields = ("qpos", "action")
        # 整轨迹平滑仅用于定位首尾静止段，正式数据在划分后从原值重算。
        rough = {n: smooth.process_field(n, raw[n], times - times[0], "joint", smooth_args)[0]
                 for n in joint_fields}
        cut = cutter.plan_episode(path.name, rough["qpos"], rough["action"], times, cut_args)
        start, stop = cut["keep_start"], cut["keep_stop"]
        boundary = stop - round((stop - start) * ratio)
        segments = []
        if split_mode == "episode":
            intervals = (("train" if episode_index < train_episodes else "val", start, stop),)
        else:
            intervals = (("train", start, boundary), ("val", boundary, stop))
        for split, lo, hi in intervals:
            if hi - lo < min_frames:
                raise ValueError(f"{path.name} 的 {split} 段仅 {hi-lo} 帧，至少需要 {min_frames} 帧。")
            part = slice(lo, hi)
            data = {n: raw[n][part] for n in COINFT_FIELDS}
            data["timestamp"] = times[part]
            for name in joint_fields:
                data[name] = smooth.process_field(
                    name, raw[name][part], times[part] - times[lo], "joint", smooth_args
                )[0]
                np.testing.assert_array_equal(data[name][:, 6], raw[name][part, 6])
            segments.append({"name": f"{path.name}__{split}", "split": split,
                             "start": lo, "stop": hi, "windows": hi-lo-min_frames+1, "data": data})
        episodes.append({"path": path, "manifest": manifest, "cut": cut, "quality": quality,
                         "source_start": source_start, "segments": segments})
        source_start += len(times)
    return episodes


def write_cache(config, episodes, target, report):
    height, width = config["preparation"]["cache_image_hw"]
    segments = [part for episode in episodes for part in episode["segments"]]
    ends = np.cumsum([part["stop"] - part["start"] for part in segments], dtype=np.int64)
    frames = int(ends[-1])
    split_path = Path(config["split_path"])
    if split_path.parent != target.parent:
        raise ValueError("Zarr 与划分文件必须放在同一输出目录。")
    target.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".whiteboard_force_", dir=target.parent.parent) as temp:
        staging = Path(temp) / target.parent.name
        staging.mkdir()
        cache = zarr.open_group(str(staging / target.name), mode="w")
        cache.attrs["settings"] = {"episodes": [part["name"] for part in segments]}
        cache.attrs["ready"] = False
        meta = cache.create_group("meta")
        meta.create_dataset("episode_ends", data=ends)
        source_ids = meta.create_dataset("source_frame_indices", shape=(frames,), dtype="i8")
        data = cache.create_group("data")
        for name, array in segments[0]["data"].items():
            data.create_dataset(name, shape=(frames, *array.shape[1:]), dtype=array.dtype)
        for name in config["camera_names"]:
            data.create_dataset(name, shape=(frames, height, width, 3), chunks=(16, height, width, 3), dtype="u1")

        cursor = 0
        memberships = {"train": [], "val": []}
        for episode in episodes:
            ranges = []
            for part in episode["segments"]:
                lo, hi = part["start"], part["stop"]
                dest = slice(cursor, cursor + hi-lo)
                ranges.append((slice(lo, hi), dest))
                for name, values in part["data"].items():
                    data[name][dest] = values
                    np.testing.assert_array_equal(data[name][dest], values)
                source_ids[dest] = np.arange(episode["source_start"] + lo, episode["source_start"] + hi)
                memberships[part["split"]].append(part["name"])
                cursor = dest.stop
            for name in config["camera_names"]:
                with np.load(episode["path"] / episode["manifest"]["files"]["images"][name], allow_pickle=False) as archive:
                    images = archive["frames"]
                if (images.ndim != 4 or images.shape[0] != episode["manifest"]["frame_count"]
                        or images.shape[-1] != 3 or images.dtype != np.uint8):
                    raise ValueError(f"{episode['path'].name} 的 {name} 图像形状或类型异常。")
                interpolation = cv2.INTER_AREA if height <= images.shape[1] and width <= images.shape[2] else cv2.INTER_LINEAR
                for original, dest in ranges:
                    for offset in range(0, original.stop - original.start, 16):
                        stop = min(original.start + offset + 16, original.stop)
                        resized = np.stack([cv2.resize(frame, (width, height), interpolation=interpolation)
                                            for frame in images[original.start + offset:stop]])
                        output = slice(dest.start + offset, dest.start + offset + len(resized))
                        data[name][output] = resized
                        np.testing.assert_array_equal(data[name][output], resized)
                del images
        (staging / split_path.name).write_text(json.dumps(memberships, indent=2))
        (staging / "processing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        cache.attrs["ready"] = True
        if target.parent.exists():
            raise FileExistsError(f"输出目录已存在：{target.parent}")
        staging.rename(target.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/arx_whiteboard_force.yaml"))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    target = Path(config["dataset_path"])
    if not args.plan_only and target.parent.exists():
        raise FileExistsError(f"输出目录已存在：{target.parent}")
    episodes = plan_episodes(config)
    report = [{"episode": episode["path"].name, "cut": episode["cut"], "quality": episode["quality"],
               "segments": [{k: v for k, v in part.items() if k != "data"} for part in episode["segments"]]}
              for episode in episodes]
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not args.plan_only:
        write_cache(config, episodes, target, report)
        print(f"写入并核对完成：{target}", flush=True)


if __name__ == "__main__":
    main()
