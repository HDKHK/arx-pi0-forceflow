"""ARX ForceFlow客户端：两步ROS观测→服务器推理→同步执行预测前N步。

bash run_robot.sh preview --strategy first --action-steps 8
execute才创建控制发布者；可对六关节和夹爪逐段五次插值，不等待实际到位。
退出只关闭通信；不调用ARXRobotEnv，不归位、不升降，不发送自动失能。
"""
import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import threading
import time

import numpy as np
from transport import PolicyClient
from coinft_observation import FIELDS, PORT, build_force_history, open_coinft

HERE = Path(__file__).resolve().parent
CAMERA_TOPICS = {
    "camera_h": "/camera_h_namespace/camera_h/color/image_rect_raw",
    "camera_r": "/camera_r_namespace/camera_r/color/image_rect_raw",
}
STATE_TOPIC = "/arm_status_r"
COMMAND_TOPIC = "/arm_cmd_r"


class ActionJumpError(ValueError):
    """完整目标跳变超限：execute停止，preview只记录。"""


def select_history(histories, steps, fps):
    """用相机最新接收时间建立目标时间轴，每路取不晚于目标的最后一条。

    只比较同一主机monotonic接收时刻；不混用相机、驱动、服务器时钟。
    历史不足时等待，不把只有一帧的数据偷偷复制成两步输入。
    """
    if not all(histories.values()):
        raise TimeoutError("等待双相机和右臂状态")
    anchor = max(histories[name][-1][0] for name in CAMERA_TOPICS)
    targets = [anchor-(steps-1-index)/fps for index in range(steps)]
    selected = {}
    for key, rows in histories.items():
        selected[key] = []
        for target in targets:
            eligible = [row for row in rows if row[0] <= target]
            if not eligible:
                raise TimeoutError(f"{key}历史不足，等待两步观测")
            selected[key].append(eligible[-1])
    return anchor, targets, selected


class ARXObservation:
    """仅订阅两路RGB与右臂状态；所有缓存使用本机回调接收单调时钟。

    参考点取两相机最新接收时间的较大值；按30Hz选旧→新的两步历史。
    消息头时间只记日志，不假定相机、驱动和服务器时钟已同步。
    """
    def __init__(self, execute=False, steps=2, fps=30, force=None, force_steps=0):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image
        from arx5_arm_msg.msg import RobotStatus, RobotCmd
        from cv_bridge import CvBridge

        self.steps, self.fps = steps, fps
        self.force, self.force_steps = force, force_steps
        self.rclpy = rclpy
        # Ctrl+C由主线程统一处理，避免executor线程先关闭ROS而破坏日志收尾。
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("forceflow_remote_right_arm")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.history = {name: deque(maxlen=100) for name in [*CAMERA_TOPICS, "right_status"]}
        self.subscriptions = []
        for name, topic in CAMERA_TOPICS.items():
            self.subscriptions.append(self.node.create_subscription(
                Image, topic, lambda msg, key=name: self.store(key, msg), qos_profile_sensor_data))
        self.subscriptions.append(self.node.create_subscription(
            RobotStatus, STATE_TOPIC, lambda msg: self.store("right_status", msg), qos_profile_sensor_data))
        self.command_type = RobotCmd
        self.publisher = self.node.create_publisher(RobotCmd, COMMAND_TOPIC, 5) if execute else None
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def store(self, name, message):
        now = time.monotonic()
        with self.lock:
            self.history[name].append((now, message))

    def feedback(self, max_age):
        with self.lock:
            record = self.history["right_status"][-1] if self.history["right_status"] else None
        if record is None or (max_age is not None and time.monotonic() - record[0] > max_age):
            raise TimeoutError("右臂反馈尚未收到或已过旧")
        return np.asarray(record[1].joint_pos, dtype=np.float32)

    def observe(self, max_age=None):
        """按接收时间选历史；返回原始两步qpos和每路两张RGB PNG，不归一化。"""
        import cv2
        begin = time.perf_counter()
        with self.lock:
            histories = {key: list(values) for key, values in self.history.items()}
        anchor, targets, selected = select_history(histories, self.steps, self.fps)
        if max_age is not None and max(time.monotonic()-r[0] for rows in selected.values() for r in rows) > max_age:
            raise TimeoutError("模型输入数据过旧")
        selected_at = time.perf_counter()
        decode_resize_s = encode_s = 0.0
        images = {}
        diagnostics = {"target_times_mono": targets}
        for name in CAMERA_TOPICS:
            images[name] = []
            for _, message in selected[name]:
                started = time.perf_counter()
                # 明确转换为RGB；相机原消息为rgb8或bgr8都由CvBridge处理。
                rgb = self.bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
                height, width = rgb.shape[:2]
                interpolation = cv2.INTER_LINEAR if width < 320 or height < 240 else cv2.INTER_AREA
                rgb = cv2.resize(rgb, (320, 240), interpolation=interpolation)
                resized_at = time.perf_counter()
                # OpenCV编码输入为BGR；Pillow解码PNG后还原成原RGB数值。
                ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                          [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise RuntimeError("PNG编码失败")
                images[name].append(encoded.tobytes())
                decode_resize_s += resized_at-started
                encode_s += time.perf_counter()-resized_at
        for key, rows in selected.items():
            diagnostics[key] = [{"receive_mono": received,
                "header_ns": message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec,
                **({"encoding": message.encoding} if key in CAMERA_TOPICS else {})}
                for received, message in rows]
        force_values = {}
        if self.force_steps:
            # 当前帧与原客户端一致；力历史末两帧也是两步 qpos 的状态帧。
            states, force_values, diagnostics["coinft"] = build_force_history(
                self.force, histories["right_status"], selected["right_status"][-1], self.force_steps, self.fps
            )
            selected["right_status"] = states[-self.steps:]
            diagnostics["right_status"] = [
                {"receive_mono": received, "header_ns": sample["arm_header_ns"]}
                for (received, _), sample in zip(selected["right_status"], diagnostics["coinft"][-self.steps:])
            ]
        qpos = np.stack([np.asarray(message.joint_pos, np.float32)
                         for _, message in selected["right_status"]])
        observation = {"images": images, "qpos": qpos, **force_values}
        self.observation_timing = {"observation_select": selected_at-begin,
            "image_decode_resize": decode_resize_s, "image_png_encode": encode_s,
            "client_preprocess_total": time.perf_counter()-begin}
        return observation, anchor, diagnostics

    def publish(self, target):
        if self.publisher is None:
            raise RuntimeError("preview不允许发布控制消息")
        if self.publisher.get_subscription_count() == 0:
            raise RuntimeError("/arm_cmd_r没有接收端，命令未发送")
        message = self.command_type()
        message.mode = 5
        message.joint_pos = [float(x) for x in target[:6]]
        message.gripper = float(target[6])
        self.publisher.publish(message)

    def close(self):
        # 不调用ARXRobotEnv.close()，它可能产生归位和底座动作。
        self.executor.shutdown(timeout_sec=2)
        self.thread.join(timeout=2)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def validate_target(target, previous, args):
    """动作是绝对值，不累加；越过关节单步阈值即停止，不伪造通过。"""
    target = np.asarray(target, dtype=np.float32).copy()
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("无效7维动作")
    unclamped_gripper = float(target[6])
    target[6] = np.clip(target[6], *args.gripper_range)
    joint_change = np.abs(np.rad2deg(target[:6] - previous[:6]))
    if joint_change.max() > args.max_joint_step_deg:
        raise ActionJumpError(f"关节单步目标变化超限：{joint_change.round(3).tolist()}度；"
                              f"阈值{args.max_joint_step_deg}度，停止输出")
    if abs(float(target[6] - previous[6])) > args.max_gripper_step:
        raise ActionJumpError("夹爪单步目标变化超限，停止输出")
    return target, unclamped_gripper != float(target[6])



def interpolate_first_target(start, target, duration, hz, deadline):
    """按实际经过时间生成7维绝对目标；yield (进度, 目标数组)。

    start/target：6个关节rad＋夹爪原始单位；duration：过渡秒数；hz：名义发送频率。
    deadline：本机monotonic总运行截止时间。只等待发送时刻，不等待机器人实际到达。
    五次曲线s=10u³−15u⁴＋6u⁵，两端速度、加速度为零；目标始终位于起终点之间。
    """
    started = time.monotonic()
    finished = started + duration
    while time.monotonic() < deadline:
        now = time.monotonic()
        fraction = 1.0 if now >= finished else (now - started) / duration
        blend = fraction ** 3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
        command = (start + blend * (target - start)).astype(np.float32)
        if fraction >= 1.0:
            command = target.copy()  # 终点精确等于模型目标，不积累浮点误差。
        yield fraction, command
        if fraction >= 1.0:
            return
        # 使用当前时间计算曲线进度；调度落后时不突发补发错过的中间点。
        remaining = min(finished, deadline) - time.monotonic()
        if remaining <= 0:
            continue
        time.sleep(min(1.0 / hz, remaining))


def run_first_step(node, client, args, summary, record):
    """同步策略：取观测→推理→依次执行前N行，默认只执行第0行。

    无动作队列、延迟补偿或陈旧观测拒绝。所选N步发完才开始下一次推理。
    ROS线程仍持续接收数据，但不发控制；插值只等待发送时刻，不等待实际到位。
    网络超时直接交由main停止本程序，绝不自动重试或续发旧动作。
    """
    start = time.monotonic()
    deadline = start + args.max_seconds
    previous = None
    timing_samples = []
    while time.monotonic() < deadline:
        cycle_start = time.perf_counter()
        # 带力版本检查当前相机和状态新鲜度；10步历史本身约300ms。
        observation, anchor, stamps = node.observe(max_age=0.15 if node.force_steps else None)
        observation_timing = node.observation_timing.copy()
        chunk = summary["chunks"] + 1
        result = client.predict(observation, chunk, args.seed, args.noise_mode)
        summary["chunks"] += 1
        actions = result["actions"]
        age_at_result = time.monotonic() - anchor
        timing = {**observation_timing, **result["client_timing_s"],
                  **{"server_" + key: value for key, value in result.get("server_timing_s", {}).items()},
                  "round_trip": result["round_trip_s"],
                  "observation_to_result": time.perf_counter() - cycle_start}
        timing_samples.append(timing)
        record("prediction", strategy="first", chunk=chunk, observation_anchor=anchor,
               timing_s=timing,
               qpos=observation["qpos"].tolist(), source_stamps=stamps,
               actions=actions.tolist(), selected_index=0 if args.action_steps == 1 else None,
               selected_indices=list(range(args.action_steps)), time_alignment="none",
               observation_age_at_result_s=age_at_result,
               effective_seed=result["effective_seed"], round_trip_s=result["round_trip_s"],
               server_inference_s=result["server_inference_s"])

        completed_indices = []
        next_action_time = time.monotonic()
        for index, action in enumerate(actions[:args.action_steps]):
            # 从结果返回后重新开始发送；这里不按旧观测时刻丢弃前几步。
            # 非插值模式相邻目标至少间隔约1/30秒，不等实际到位。
            if not args.interpolate and index > 0:
                wait = min(next_action_time, deadline) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            if time.monotonic() >= deadline:
                break
            # 本检查点的标签从最新观测行t开始；两步输入仍选择actions[0]起。
            # 不因推理耗时改选第k行；也不调用等待关节到位的接口。
            feedback = node.feedback(max_age=None)
            try:
                target, clamped = validate_target(action, feedback if previous is None else previous, args)
            except ActionJumpError as error:
                if args.mode == "execute":
                    raise
                summary["unsafe_preview_targets"] += 1
                record("unsafe_preview_target", chunk=chunk, index=index, reason=str(error))
                print("预览检查未通过（execute会停止）：" + str(error), flush=True)
                target = action.copy()
                before_clamp = float(target[6])
                target[6] = np.clip(target[6], *args.gripper_range)
                clamped = before_clamp != float(target[6])

            # 先检查完整目标，再插值；不能用很多小步绕过模型目标跳变检查。
            if args.interpolate:
                origin = feedback.copy() if previous is None else previous.copy()
                record("interpolation_segment", chunk=chunk, index=index,
                       origin=origin.tolist(), target=target.tolist(),
                       origin_source="feedback" if previous is None else "previous_command",
                       duration_s=args.interpolation_duration, hz=args.interpolation_hz)
                commands = interpolate_first_target(
                    origin, target, args.interpolation_duration, args.interpolation_hz, deadline)
            else:
                commands = [(1.0, target)]

            sent = 0
            last_fraction = None
            for fraction, command in commands:
                if args.mode == "execute":
                    node.publish(command)
                    summary["right_commands"] += 1
                else:
                    summary["simulated_commands"] += 1
                record("command" if args.mode == "execute" else "simulate", strategy="first",
                       chunk=chunk, index=index, target=command.tolist(),
                       feedback=(node.feedback(None) if args.interpolate else feedback).tolist(),
                       interpolated=args.interpolate, interpolation_fraction=fraction)
                previous = command.copy()
                sent += 1
                last_fraction = fraction
            summary["gripper_clamps"] += int(clamped)
            if args.interpolate:
                record("interpolation_end", chunk=chunk, commands=sent,
                       endpoint_generated=last_fraction == 1.0)
                endpoint_text = "终点已发送" if args.mode == "execute" else "预览终点已生成"
                print(f"下标{index}插值：{sent}个目标，名义{args.interpolation_hz:g}Hz，"
                      f"过渡{args.interpolation_duration:g}s，{endpoint_text}={last_fraction == 1.0}。", flush=True)
            if last_fraction == 1.0:
                completed_indices.append(index)
            next_action_time = time.monotonic() + 1.0 / 30.0
        record("action_block_end", chunk=chunk,
               requested_indices=list(range(args.action_steps)), completed_indices=completed_indices)
        action_text = "实际发送" if args.mode == "execute" else "预览模拟"
        print(f"chunk={chunk}，完整目标{action_text}下标={completed_indices}，"
              f"往返含推理={result['round_trip_s']*1000:.1f}ms，"
              f"结果返回时观测年龄={age_at_result*1000:.1f}ms（仅记录，不拒绝）。", flush=True)
        print("分段(ms)：预处理={:.1f}，往返={:.1f}，服务端处理={:.1f}，"
              "模型GPU={:.1f}，传输等剩余={:.1f}".format(
                  timing["client_preprocess_total"] * 1000,
                  timing["round_trip"] * 1000,
                  timing.get("server_request_to_response", float("nan")) * 1000,
                  timing.get("server_model_gpu_event", float("nan")) * 1000,
                  timing.get("transport_residual", float("nan")) * 1000), flush=True)
        if args.max_chunks and summary["chunks"] >= args.max_chunks:
            break

    # 前3次单独保留在events中；汇总只用后续样本，避免启动开销影响判断。
    measured = timing_samples[3:]
    summary["timing"] = {"unit": "ms", "excluded_initial": min(3, len(timing_samples)),
                         "samples": len(measured), "metrics": {}}
    if measured:
        for key in measured[0]:
            values = np.asarray([sample[key] for sample in measured]) * 1000
            summary["timing"]["metrics"][key] = {
                "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preview", "execute"], nargs="?", default="preview")
    parser.add_argument("--strategy", choices=["first"], default="first")
    parser.add_argument("--action-steps", type=int, default=1, help="依次发送预测前N行，默认第0行")
    parser.add_argument("--interpolate", action="store_true", help="对每个所选目标逐段五次插值，含夹爪")
    parser.add_argument("--interpolation-duration", type=float, default=0.3, help="每个目标的过渡秒数")
    parser.add_argument("--interpolation-hz", type=float, default=30.0)
    parser.add_argument("--url", default="ws://127.0.0.1:10094")
    parser.add_argument("--noise-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=30)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=15)
    parser.add_argument("--network-timeout", type=float, default=15)
    parser.add_argument("--max-joint-step-deg", type=float, default=3.0)
    parser.add_argument("--max-gripper-step", type=float, default=0.3)
    parser.add_argument("--gripper-range", type=float, nargs=2, default=[-3.4, 0.0])
    parser.add_argument("--output-dir", type=Path, default=HERE/"runs")
    parser.add_argument("--coinft-port", default=PORT, help="双 CoinFT 板的串口")
    parser.add_argument("--coinft-tare", action="store_true", help="确认夹爪空载且静止，启动时执行板端归零")
    args = parser.parse_args()
    if args.action_steps < 1 or args.max_chunks < 0:
        parser.error("action-steps必须为正，max-chunks不能为负")
    positive = [args.max_seconds, args.interpolation_duration, args.interpolation_hz,
                args.startup_timeout, args.network_timeout, args.max_joint_step_deg, args.max_gripper_step]
    if not np.isfinite(positive).all() or min(positive) <= 0:
        parser.error("时长、频率和变化阈值必须为有限正数")
    if not 0 <= args.seed < 2**63:
        parser.error("seed必须在[0,2**63)内")
    if not np.isfinite(args.gripper_range).all() or args.gripper_range[0] >= args.gripper_range[1]:
        parser.error("gripper-range必须为递增的两个有限数")

    output = args.output_dir/datetime.now().strftime("deploy_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    events = (output/"events.jsonl").open("w", buffering=1)
    def record(kind, **values):
        events.write(json.dumps({"event": kind, "monotonic": time.monotonic(), **values})+"\n")

    client = node = None
    resources = ExitStack()
    summary = {"mode": args.mode, "strategy": "first", "interpolate": args.interpolate,
               "action_steps": args.action_steps, "right_commands": 0, "simulated_commands": 0,
               "chunks": 0, "gripper_clamps": 0, "unsafe_preview_targets": 0,
               "expired_actions": 0, "stop_reason": "completed"}
    try:
        client = PolicyClient(args.url, args.network_timeout)
        metadata = client.metadata
        if (metadata["action_format"] != "absolute_joint_rad_and_raw_gripper"
                or metadata["n_obs_steps"] != 2 or metadata["fps"] != 30
                or metadata["camera_names"] != list(CAMERA_TOPICS)):
            raise ValueError("服务器策略与本客户端两步观测/关节/相机约定不一致")
        if args.action_steps > metadata["horizon"]:
            raise ValueError("action-steps超过模型完整输出长度")
        if args.mode == "execute" and metadata["backend"] == "echo_test_only":
            raise ValueError("echo测试后端不能用于execute")
        force_steps = metadata.get("force_history", 0)
        force = None
        if force_steps or metadata["backend"] == "forceflow_dual_coinft":
            if force_steps < metadata["n_obs_steps"] or metadata.get("force_fields") != list(FIELDS):
                raise ValueError("服务器的双 CoinFT 历史或通道顺序不匹配")
            if not args.coinft_tare:
                raise ValueError("双 CoinFT 需先确认夹爪空载且静止，再指定 --coinft-tare")
            force = resources.enter_context(open_coinft(args.coinft_port))
            print(f"双 CoinFT 已接入；每次输入 {force_steps} 步原始六轴读数。", flush=True)
        record("start", metadata=metadata, arguments={k: str(v) if isinstance(v, Path) else v
                                                    for k,v in vars(args).items()})
        print(f"模型：{metadata.get('backend')}，step={metadata.get('checkpoint_step')}，"
              f"weights={metadata.get('weights')}，Euler采样={metadata.get('inference_steps')}步。", flush=True)
        print(f"{args.mode}：两步RGB＋原始右臂qpos；同步推理后依次发送前{args.action_steps}步；"
              f"{args.noise_mode}噪声，seed={args.seed}。", flush=True)
        print(f"日志：{output}；退出仅关闭通信，不自动归位或升降。", flush=True)
        if metadata["backend"].startswith("forceflow_"):
            print("输入差异：训练qpos经过离线双向平滑；当前输入原始反馈，未添加近似滤波。", flush=True)
        if args.interpolate:
            print(f"逐目标五次插值：{args.interpolation_duration:g}s，名义{args.interpolation_hz:g}Hz，"
                  "六关节和夹爪一起插值。", flush=True)
        node = ARXObservation(execute=args.mode == "execute", steps=metadata["n_obs_steps"],
                              fps=metadata["fps"], force=force, force_steps=force_steps)
        ready_deadline = time.monotonic()+args.startup_timeout
        while True:
            try:
                node.observe(0.15 if force_steps else None)
                if args.mode == "execute" and node.publisher.get_subscription_count() == 0:
                    raise TimeoutError("等待右臂控制订阅者")
                break
            except TimeoutError:
                if time.monotonic() >= ready_deadline:
                    raise
                time.sleep(0.02)
        run_first_step(node, client, args, summary, record)
    except KeyboardInterrupt:
        summary["stop_reason"] = "user_interrupt"
    except Exception as error:
        summary["stop_reason"] = f"{type(error).__name__}: {error}"
        print("停止："+summary["stop_reason"], flush=True)
    finally:
        # 清理不发布控制指令；不调用可能归位/降底座的ARXRobotEnv.close。
        try:
            if client is not None:
                client.close()
        finally:
            try:
                if node is not None:
                    node.close()
            finally:
                resources.close()
            (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            record("stop", **summary)
            events.close()
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print("仅关闭通信；停止发布不等于硬件急停。", flush=True)
    return 0 if summary["stop_reason"] in ("completed", "user_interrupt") else 1


if __name__ == "__main__":
    raise SystemExit(main())
