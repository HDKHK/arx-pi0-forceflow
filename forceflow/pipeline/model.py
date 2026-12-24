"""复用ForceFlow双ResNet18、DiT和ContinuousRectifiedFlow，支持可选的双 CoinFT 历史条件。

构造build_policy(config)；输入图像、关节与可选力历史，输出归一化64×7绝对动作。
不导入任何机器人控制接口，也不使用PI模型或其归一化器。
"""
import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
dependency = Path(os.environ.get("FORCEFLOW_PROJECT_ROOT", ROOT)) / "CleanDiffuser"
sys.path.insert(0, str(dependency))
from cleandiffuser.nn_condition import IdentityCondition
from cleandiffuser.nn_condition.resnets import ResNet18
from cleandiffuser.nn_diffusion import DiT1d
from cleandiffuser.diffusion import ContinuousRectifiedFlow


class VisualStateCondition(IdentityCondition):
    def __init__(self, config):
        super().__init__(0.0)
        m = config["model"]
        self.camera_names = config["camera_names"]
        self.force_mlp = None
        if history := config.get("force_history"):
            width = m["force_emb_dim"]
            self.force_mlp = nn.Sequential(nn.Linear(history * 12, width), nn.SiLU(), nn.Linear(width, width))
        self.encoders = nn.ModuleDict({name: ResNet18(image_sz=config["image_size"], in_channel=3,
                                                     emb_dim=m["image_emb_dim"])
                                       for name in self.camera_names})
        self.lowdim_mlp = nn.Sequential(nn.Linear(7, m["lowdim_emb_dim"]), nn.SiLU(),
                                        nn.Linear(m["lowdim_emb_dim"], m["lowdim_emb_dim"]))

    def forward(self, condition, mask=None):
        b, steps = condition["lowdim"].shape[:2]
        features = []
        for name in self.camera_names:
            images = condition[name]
            encoded = self.encoders[name](images.reshape(b * steps, *images.shape[-3:]))
            features.append(encoded.reshape(b, steps, -1))
        vector = self.lowdim_mlp(condition["lowdim"]).reshape(b, -1)
        if self.force_mlp is not None:
            force = self.force_mlp(condition["force"].flatten(1))
            vector = torch.cat((vector, force), dim=-1)
        return {"vec_condition": vector,
                "seq_condition": torch.cat(features, dim=-1), "seq_condition_mask": None}


class JointFlow(ContinuousRectifiedFlow):
    def forward(self, x0, condition_cfg):
        # 调用原版连续Rectified Flow损失，供PyTorch DDP正常跟踪前向/反向。
        return self.loss(x0, condition_cfg)


def build_policy(config):
    m = config["model"]
    vec_width = config["To"] * m["lowdim_emb_dim"]
    if config.get("force_history"):
        vec_width += m["force_emb_dim"]
    backbone = DiT1d(x_dim=7, x_seq_len=config["horizon"],
                    vec_emb_dim=vec_width,
                    seq_emb_dim=len(config["camera_names"]) * m["image_emb_dim"],
                    d_model=m["d_model"], n_heads=m["n_heads"], depth=m["depth"],
                    head_type="mlp", use_cross_attn=True, adaLN_on_cross_attn=True,
                    timestep_emb_type="untrainable_fourier", timestep_emb_params={"scale": 0.2})
    return JointFlow(backbone, VisualStateCondition(config), ema_rate=config["training"]["ema_rate"],
                     optimizer_params={"diffusion": {"optimizer": "adam", "lr": config["training"]["lr"]}})


def to_device(batch, device):
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch.to(device, non_blocking=True) if torch.is_tensor(batch) else batch


def sample_actions(policy, conditions, noise, steps, use_ema):
    actions, _ = policy.sample(prior=torch.zeros_like(noise), x1=noise,
                               condition_cfg=conditions, sample_steps=steps,
                               solver="euler", use_ema=use_ema, w_cfg=1.0)
    return actions.float()
