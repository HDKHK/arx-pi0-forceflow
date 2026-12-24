本项目在方舟机器人右臂上训练和部署 LeRobot π0 与双 CoinFT ForceFlow，覆盖草莓抓放、鸡蛋抓放和擦白板三项任务。流程包括示教数据准备、模型训练、离线验证和真机推理。

## 实验目的

在同一机器人平台和任务设置下，对比视觉与关节状态输入的 π0 基线，以及额外使用力觉历史的 ForceFlow。两种模型都输出六个绝对关节目标和一个夹爪目标。用验证损失筛选检查点，再通过独立实机试验统计任务成功率。

## 代码说明

| 路径 | 用途 |
| --- | --- |
| `data_preprocess/` | 处理示教轨迹，提供关节平滑、首尾裁剪和 Zarr 准备工具。 |
| `pi0/` | 将 Zarr 转为 LeRobotDataset，使用 `pi0_base` 微调动作专家。模型根据单步双路 RGB 和右臂状态预测 50 步动作。 |
| `forceflow/` | 准备带力 Zarr、训练模型并评估动作误差。模型读取两步图像和关节状态，以及 10 步双 CoinFT 历史，预测 64 步动作。 |
| `pi0/server/`、`forceflow/server/` | 在 GPU 服务器加载各自的检查点，为机器人提供推理服务。 |
| `pi0/robot/`、`forceflow/robot/` | 在方舟电脑读取观测、请求推理并按 `first` 模式执行前几步动作。带力客户端额外读取双 CoinFT。 |
| `evaluate_checkpoints.py` | 按验证损失筛选检查点，记录实机试验结果与成功率。 |

## 操作流程

### 1. 准备运行环境和任务配置

在 GPU 服务器的仓库根目录设置现有项目路径。π0 环境需要 LeRobot 和本地 `pi0_base`，ForceFlow 环境需要 CleanDiffuser。

```bash
export PI_PROJECT_ROOT=/path/to/PI_Project
export FORCEFLOW_PROJECT_ROOT=/path/to/ForceFlow_Project/code
PI_PY="$PI_PROJECT_ROOT/.venv/bin/python"
FF_PY="$FORCEFLOW_PROJECT_ROOT/.venv/bin/python"
```

| 任务 | π0 配置 | ForceFlow 配置 |
| --- | --- | --- |
| 草莓抓放 | `pi0/config.yaml` | `forceflow/configs/arx_strawberry_force.yaml` |
| 鸡蛋抓放 | `pi0/configs/egg.yaml` | `forceflow/configs/arx_egg_force.yaml` |
| 擦白板 | `pi0/configs/whiteboard.yaml` | `forceflow/configs/arx_whiteboard_force.yaml` |

将 ForceFlow 配置的 `preparation.raw_root` 指向该任务的原始示教目录，并设置 `dataset_path`、`split_path`。在 π0 配置中将 `source_zarr` 指向同一份 Zarr，设置 `dataset_root` 和 `base_model`。以下以擦白板为例。

### 2. 准备训练数据

先生成带力 Zarr 及划分文件，然后转换为 π0 使用的 LeRobotDataset。两个模型沿用同一份轨迹划分。

```bash
(cd forceflow && "$FF_PY" -m dataset.prepare_whiteboard_force --config configs/arx_whiteboard_force.yaml)
"$PI_PY" pi0/run.py convert --config pi0/configs/whiteboard.yaml
```

### 3. 训练和选择检查点

选择要训练的模型执行对应命令。配置默认使用三卡 BF16，每卡 batch size 32，每 500 步验证并保存。

```bash
"$PI_PY" pi0/run.py train --config pi0/configs/whiteboard.yaml

(cd forceflow && "$FF_PY" -m torch.distributed.run --standalone --nproc_per_node=3 \
  -m pipeline.train --config configs/arx_whiteboard_force.yaml)
```

训练完成后，按验证 loss 选择最低点及其前后各 5 个已保存的检查点。将 `--run-dir` 指向实际训练输出目录。

```bash
python3 evaluate_checkpoints.py select --model pi0 \
  --run-dir runs/arx_whiteboard_pi0 --output pi0_checkpoints.json

python3 evaluate_checkpoints.py select --model forceflow --weights ema \
  --run-dir forceflow/runs/arx_whiteboard_force --output forceflow_checkpoints.json
```

### 4. 启动推理服务和机器人端预览

在 GPU 服务器使用筛选出的权重启动相应服务。π0 的任务文本须与训练配置一致，ForceFlow 的权重类型须与筛选时一致。

```bash
bash pi0/server/run_server.sh --checkpoint /path/to/pretrained_model \
  --task "Pick up the whiteboard eraser and wipe the writing off the whiteboard."

bash forceflow/server/run_server.sh --checkpoint /path/to/checkpoint.pt --weights ema
```

在方舟电脑上进入对应的 `robot/`。确认 ROS2、ARX 驱动和两路相机已启动，并按现场配置 `ROBOT_PYTHON`、`X5_WORKSPACE` 和 `ROS_DOMAIN_ID`。

```bash
export INFERENCE_SSH_TARGET=user@server
export INFERENCE_SSH_PORT=22
bash open_tunnel.sh
bash run_robot.sh preview --strategy first --action-steps 8 --max-chunks 3
```

带力 ForceFlow 预览时，在两路 CoinFT 空载且静止的情况下追加 `--coinft-tare`。预览只读取观测和检查预测；`execute` 会向右臂和夹爪发令。

### 5. 记录实机试验

每个选定检查点进行 10 次独立试验。每次恢复机器人和任务场景到初始状态，按实际结果记录 `success` 或 `failure`。下面以 π0 的一次试验为例，`--step` 使用筛选文件中列出的对应步数。

```bash
python3 evaluate_checkpoints.py record --selection pi0_checkpoints.json \
  --results pi0_trials.json --step 5000 --trial 1 --outcome success
```
