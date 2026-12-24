# 方舟机器人 π0 与 ForceFlow

本项目在方舟机器人右臂上训练和部署 LeRobot π0 与双 CoinFT ForceFlow，包含数据准备、训练、离线评估和真机推理入口。

## 操作流程

以下命令从仓库根目录执行。GPU 服务器需要已有 π0 与 ForceFlow 的 Python 环境，机器人端需要 ROS2、ARX 驱动、相机和 CoinFT 采集环境。

```bash
export PI_PROJECT_ROOT=/path/to/PI_Project
export FORCEFLOW_PROJECT_ROOT=/path/to/ForceFlow_Project/code
PI_PY="$PI_PROJECT_ROOT/.venv/bin/python"
FF_PY="$FORCEFLOW_PROJECT_ROOT/.venv/bin/python"
```

1. **准备数据。** 将对应 YAML 中的数据路径、输出路径和 π0 基础模型路径改为本机路径。每个任务分别配置。
   ```bash
   "$PI_PY" pi0/run.py convert --config pi0/config.yaml
   (cd forceflow && "$FF_PY" -m dataset.prepare_whiteboard_force --config configs/arx_whiteboard_force.yaml)
   ```
2. **训练与验证。** ForceFlow 的 CleanDiffuser 使用服务器现有安装。π0 使用本地 `pi0_base`。
   ```bash
   "$PI_PY" pi0/run.py train --config pi0/config.yaml
   (cd forceflow && "$FF_PY" -m torch.distributed.run --standalone --nproc_per_node=3 \
      -m pipeline.train --config configs/arx_whiteboard_force.yaml)
   ```
3. **启动推理。** 按模型分别执行，在 GPU 服务器指定对应检查点。
   ```bash
   bash pi0/server/run_server.sh --checkpoint /path/to/pretrained_model --task "任务描述"
   bash forceflow/server/run_server.sh --checkpoint /path/to/checkpoint.pt --weights ema
   ```
4. **机器人端预览。** 将对应的 `robot/` 目录放在机器人电脑上。进入该目录，按机器配置 `ROBOT_PYTHON`、`X5_WORKSPACE` 和 `ROS_DOMAIN_ID`，再运行：
   ```bash
   export INFERENCE_SSH_TARGET=user@server
   export INFERENCE_SSH_PORT=22
   bash open_tunnel.sh
   bash run_robot.sh preview --strategy first --action-steps 8 --max-chunks 3
   ```
   带力 ForceFlow 在两路 CoinFT 空载且静止时追加 `--coinft-tare`。预览确认后，在现场使用 `execute` 模式执行独立实机试验；每次开始前恢复任务初始状态，再记录实际结果。
