"""ForceFlow服务端适配：两步RGB PNG/原始qpos及可选双CoinFT历史 → 64步原始单位绝对动作。

严格加载训练检查点中的模型、MinMax参数和窗口配置；不访问ROS或机器人。
增加其他模型时，实现metadata和predict_timed(observation, seed)接口即可。
"""
import os
import io
import json
import hashlib
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(os.environ.get("FORCEFLOW_PROJECT_ROOT", "/home/wjb/ForceFlow_Project/code")).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class EchoPolicy:
    """只验证协议；复制当前反馈，不是模型预测，客户端禁止用它execute。"""
    def __init__(self, args):
        self.metadata = {"backend": "echo_test_only", "n_obs_steps": 2, "horizon": 64,
                         "fps": 30, "camera_names": ["camera_h", "camera_r"],
                         "transport_image_hw": [240, 320],
                         "action_format": "absolute_joint_rad_and_raw_gripper"}

    def predict_timed(self, observation, seed):
        actions = np.repeat(np.asarray(observation["qpos"], np.float32)[-1:], 64, axis=0)
        return actions, {}


class ForceFlowPolicy:
    """复用训练时build_policy/sample_actions；weights决定使用原网络还是EMA。"""
    def __init__(self, args):
        import torch
        from torchvision.transforms.v2 import Resize
        from pipeline.model import build_policy
        from dataset.arx_dataset import COINFT_FIELDS

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.torch = torch
        self.device = torch.device(args.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.lock = threading.Lock()
        self.use_ema = args.weights == "ema"
        checkpoint = Path(args.checkpoint).resolve()
        print(f"构建ForceFlow，严格加载：{checkpoint}；weights={args.weights}", flush=True)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        self.config, self.normalizer = saved["config"], saved["normalizer"]
        self.steps = (self.config["evaluation"]["sample_steps"]
                      if args.inference_steps is None else args.inference_steps)
        if self.steps < 1:
            raise ValueError("推理采样步数必须为正整数")
        if self.config["state_field"] != "qpos" or self.config["action_field"] != "action":
            raise ValueError("要求本项目qpos/绝对关节action检查点")
        if self.normalizer["method"] != "training_only_minmax":
            raise ValueError("检查点的归一化定义与当前适配器不符")
        force_history = self.config.get("force_history", 0)
        self.force_fields = COINFT_FIELDS if force_history else ()
        for name in self.force_fields:
            spec = self.normalizer["fields"][name]
            scale, offset = (np.asarray(spec[key]) for key in ("scale", "offset"))
            if (scale.shape != (6,) or offset.shape != (6,) or not np.isfinite(scale).all()
                    or not np.isfinite(offset).all() or np.any(scale <= 0)):
                raise ValueError(f"{name} 缺少有效的六轴归一化参数")
        self.policy = build_policy(self.config).to(self.device)
        self.policy.load_state_dict(saved["policy"], strict=True)
        self.policy.eval()
        self.policy.model_ema.eval()
        self.resize = Resize((self.config["image_size"], self.config["image_size"]))
        self.autocast = self.device.type == "cuda" and self.config["training"]["precision"] == "bf16"
        self.metadata = {
            "backend": "forceflow_dual_coinft" if force_history else "forceflow_no_force",
            "checkpoint": str(checkpoint),
            "checkpoint_step": int(saved["step"]), "weights": args.weights, "device": str(self.device),
            "n_obs_steps": self.config["To"], "horizon": self.config["horizon"],
            "fps": self.config["fps"], "camera_names": self.config["camera_names"],
            "transport_image_hw": [240, 320], "model_image_hw": [self.config["image_size"]]*2,
            "color_order": "RGB", "action_format": "absolute_joint_rad_and_raw_gripper",
            "normalization": "checkpoint training_only_minmax, all 7 state/action dimensions",
            "normalizer_sha256": hashlib.sha256(json.dumps(self.normalizer, sort_keys=True).encode()).hexdigest(),
            "solver": "euler", "inference_steps": self.steps, "dtype": "bf16_autocast" if self.autocast else "fp32",
            "training_qpos": "offline_two_sided_gaussian59", "live_qpos": "raw_feedback",
            "observation_order": "oldest_to_latest", "action_index_0": "current_observation_row",
            "noise_rule": "direct CPU seed; evaluation uses seed*1000003+source_frame_index",
            "model": self.config["model"], "tf32": True,
        }
        if force_history:
            self.metadata.update(force_history=force_history, force_fields=list(self.force_fields),
                                 force_axes=["Fx", "Fy", "Fz", "Mx", "My", "Mz"],
                                 force_sync_limit_s=0.02)
        del saved
        print(f"严格加载通过；输出7维绝对目标，力历史={force_history}步。", flush=True)

    def prepare_observation(self, observation):
        """与ARXDataset相同：原始qpos归一化，RGB→CHW→/255→Resize224→[-1,1]。"""
        from PIL import Image
        from dataset.arx_dataset import normalize

        torch = self.torch
        steps = self.config["To"]
        qpos = np.asarray(observation["qpos"], dtype=np.float32)
        if qpos.shape != (steps, 7) or not np.isfinite(qpos).all():
            raise ValueError(f"要求qpos形状({steps},7)，单位必须与采集数据一致")
        normalized = normalize(qpos, self.normalizer["fields"]["qpos"])
        conditions = {"lowdim": torch.from_numpy(normalized)[None]}
        if self.force_fields:
            shape = (self.metadata["force_history"], 6)
            histories = []
            for name in self.force_fields:
                raw = np.asarray(observation.get(name), dtype=np.float32)
                if raw.shape != shape or not np.isfinite(raw).all():
                    raise ValueError(f"{name} 要求原始读数，形状为 {shape}，按旧到新排列")
                histories.append(normalize(raw, self.normalizer["fields"][name]))
            conditions["force"] = torch.from_numpy(np.concatenate(histories, axis=-1))[None]
        for name in self.config["camera_names"]:
            payloads = observation["images"][name]
            if len(payloads) != steps:
                raise ValueError(f"{name}要求{steps}步RGB PNG，按旧→新排列")
            frames = []
            for payload in payloads:
                with Image.open(io.BytesIO(payload)) as image:
                    if image.format != "PNG" or image.mode != "RGB" or image.size != (320, 240):
                        raise ValueError("传输图像必须为240×320 RGB无损PNG")
                    frames.append(np.asarray(image).copy())
            rgb = np.stack(frames)
            tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).float()/255.0
            conditions[name] = self.resize(tensor).sub(0.5).div(0.5)[None]
        return conditions

    def predict_timed(self, observation, seed):
        """返回(actions[H,7], timing_s)。CUDA事件与同步墙钟分别记录，不相加。"""
        from pipeline.model import sample_actions, to_device
        from dataset.arx_dataset import unnormalize

        torch = self.torch
        with self.lock, torch.inference_mode():
            begin = time.perf_counter()
            conditions = self.prepare_observation(observation)
            prepared_cpu = time.perf_counter()
            # fixed每次创建同一噪声；random由server生成不同的有效seed。
            generator = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(1, self.config["horizon"], 7, generator=generator).to(self.device)
            conditions = to_device(conditions, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                gpu_start.record()
            model_begin = time.perf_counter()
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                normalized = sample_actions(self.policy, conditions, noise, self.steps, self.use_ema)
            if self.device.type == "cuda":
                gpu_end.record()
                gpu_end.synchronize()
            model_end = time.perf_counter()
            actions = unnormalize(normalized.cpu().numpy()[0], self.normalizer["fields"]["action"])
            finished = time.perf_counter()
            timing = {"image_and_state_preprocess": prepared_cpu-begin,
                      "noise_and_device_transfer": model_begin-prepared_cpu,
                      "model_wall": model_end-model_begin,
                      "postprocess_and_to_cpu": finished-model_end, "backend_total": finished-begin}
            if self.device.type == "cuda":
                timing["model_gpu_event"] = gpu_start.elapsed_time(gpu_end)/1000.0
            return actions, timing

    def warmup(self):
        """合成两步输入预热；不订阅机器人，输出直接丢弃。"""
        from PIL import Image
        image = io.BytesIO()
        Image.fromarray(np.zeros((240, 320, 3), np.uint8)).save(image, format="PNG")
        observation = {"qpos": np.zeros((self.config["To"], 7), np.float32),
                       "images": {name: [image.getvalue()]*self.config["To"] for name in self.config["camera_names"]}}
        for name in self.force_fields:
            observation[name] = np.zeros((self.metadata["force_history"], 6), np.float32)
        begin = time.perf_counter()
        self.predict_timed(observation, 42)
        print(f"预热完成：{time.perf_counter()-begin:.3f}s，输出已丢弃。", flush=True)
