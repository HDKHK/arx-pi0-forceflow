"""只读加载处理后Zarr，按轨迹生成窗口；不重写图像或低维数据。

输入：配置、训练/验证划分、仅训练集计算的MinMax参数。
输出：两步图像/实际关节状态，64步关节绝对目标，以及真实标签长度与来源索引。
训练只保留完整动作窗口；验证尾部按末帧补齐，但评估严格排除补齐标签。
"""
import json
from pathlib import Path

import numpy as np
import torch
import yaml
import zarr
from torchvision.transforms.v2 import Resize


COINFT_FIELDS = ("coinft_left", "coinft_right")


def episode_bounds(config):
    dataset_path = Path(config["dataset_path"])
    split_path = Path(config["split_path"])
    legacy_dir = Path("/home/wjb/PI_Project/data/combined_smooth_cut")
    # 迁移前的权重内嵌旧路径；仅对这一对已知路径读取当前项目配置。
    if (dataset_path == legacy_dir / "dataset.zarr"
            and split_path == legacy_dir / "episode_split.json"
            and not dataset_path.exists()):
        current = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/arx_no_force.yaml").read_text())
        dataset_path = Path(current["dataset_path"])
        split_path = Path(current["split_path"])
    root = zarr.open_group(str(dataset_path), mode="r")
    names = root.attrs["settings"]["episodes"]
    ends = root["meta/episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    split = json.loads(split_path.read_text())
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(names) == set(split["train"] + split["val"])
    return root, dict(zip(names, zip(starts, ends))), split


def fit_normalizer(config):
    """只拟合唯一训练帧；状态、动作及连续夹爪均映射至[-1,1]，不裁剪验证值。"""
    root, bounds, split = episode_bounds(config)
    result = {"method": "training_only_minmax", "fields": {}}
    fields = [config["state_field"], config["action_field"]]
    if config.get("force_history"):
        fields.extend(COINFT_FIELDS)
    for key in fields:
        values = np.concatenate([root["data/" + key][int(bounds[n][0]):int(bounds[n][1])]
                                 for n in split["train"]]).astype(np.float64)
        minimum, maximum = values.min(0), values.max(0)
        span = maximum - minimum
        constant = span < 1e-6
        scale = np.where(constant, 1.0, 2.0 / np.maximum(span, 1e-6))
        offset = np.where(constant, -values.mean(0), -1.0 - minimum * scale)
        result["fields"][key] = {"min": minimum.tolist(), "max": maximum.tolist(),
                                 "scale": scale.tolist(), "offset": offset.tolist(),
                                 "count": len(values), "constant": constant.tolist()}
    return result


def normalize(values, spec):
    return (values * np.asarray(spec["scale"], np.float32)
            + np.asarray(spec["offset"], np.float32)).astype(np.float32)


def unnormalize(values, spec):
    return ((values - np.asarray(spec["offset"], np.float32))
            / np.asarray(spec["scale"], np.float32)).astype(np.float32)


class ARXDataset(torch.utils.data.Dataset):
    """obs[t-To+1:t+1] → action[t:t+horizon]；首部历史不足重复首帧，不跨轨迹。"""
    def __init__(self, config, split, normalizer):
        self.config, self.normalizer = config, normalizer
        self.root, bounds, memberships = episode_bounds(config)
        self.episodes = [(name, int(bounds[name][0]), int(bounds[name][1])) for name in memberships[split]]
        self.windows = []
        force_history = config.get("force_history", 0)
        for episode, (_, start, stop) in enumerate(self.episodes):
            # 带力实验在各连续分段内取完整窗口，历史和标签均不跨边界。
            first = start + max(config["To"], force_history) - 1 if force_history else start
            end = stop - config["horizon"] + 1 if split == "train" or force_history else stop
            self.windows.extend((episode, t) for t in range(first, end))
        if not self.windows:
            raise ValueError(f"{split} 没有可用窗口，请检查分段长度与配置。")
        self.resize = Resize((config["image_size"], config["image_size"]))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, t = self.windows[index]
        _, start, stop = self.episodes[episode]
        lo = max(start, t - self.config["To"] + 1)
        padding = self.config["To"] - (t - lo + 1)
        raw_state = self.root["data/" + self.config["state_field"]][lo:t+1]
        if padding:
            raw_state = np.concatenate([np.repeat(raw_state[:1], padding, axis=0), raw_state])
        condition = {"lowdim": torch.from_numpy(normalize(
            raw_state, self.normalizer["fields"][self.config["state_field"]]))}
        if force_history := self.config.get("force_history"):
            force_window = slice(t - force_history + 1, t + 1)
            # 两侧的六轴独立拟合，输入顺序固定为左侧、右侧。
            left, right = (
                normalize(self.root[f"data/{name}"][force_window], self.normalizer["fields"][name])
                for name in COINFT_FIELDS
            )
            condition["force"] = torch.from_numpy(np.concatenate((left, right), axis=-1))
        for name in self.config["camera_names"]:
            rgb = self.root["data/" + name][lo:t+1]
            if padding:
                rgb = np.concatenate([np.repeat(rgb[:1], padding, axis=0), rgb])
            # RGB HWC→CHW只换维度，不交换颜色。与原版一样缩放后映射至[-1,1]。
            tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).float() / 255.0
            condition[name] = self.resize(tensor).sub(0.5).div(0.5)
        valid = min(self.config["horizon"], stop - t)
        raw_action = self.root["data/" + self.config["action_field"]][t:t+valid]
        if valid < self.config["horizon"]:
            raw_action = np.concatenate([raw_action, np.repeat(raw_action[-1:], self.config["horizon"]-valid, axis=0)])
        return {"x0": torch.from_numpy(normalize(raw_action, self.normalizer["fields"][self.config["action_field"]])),
                "condition_cfg": condition, "raw_action": torch.from_numpy(raw_action),
                "raw_state": torch.from_numpy(raw_state[-1].copy()), "valid_steps": valid,
                "source_frame_index": int(self.root["meta/source_frame_indices"][t]),
                "global_index": t, "episode_index": episode}


def worker_init(_):
    # 避免多个DataLoader进程各自再启动Blosc解压线程。
    from numcodecs import blosc
    blosc.set_nthreads(1)
