"""复用采集端串口、归零和同步逻辑，返回旧到新的双 CoinFT 历史。"""
from contextlib import contextmanager
from functools import partial
import importlib.util
from pathlib import Path
import sys

import numpy as np

FIELDS = ("coinft_left", "coinft_right")
PORT = "/dev/serial/by-id/usb-Teensyduino_USB_Serial_16454680-if00"
WORKSPACE = Path("/home/arx/wjb")


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


@contextmanager
def open_coinft(port):
    # 沿用设备上已有的 pyserial；部署虚拟环境中没有时，使用系统的纯 Python 包。
    try:
        import serial
    except ModuleNotFoundError as error:
        if error.name != "serial":
            raise
        sys.path.append("/usr/lib/python3/dist-packages")
        try:
            import serial
        finally:
            sys.path.pop()
    sys.path.insert(0, str(WORKSPACE / "coinft/teensy_mlp_workspace"))
    from host.coinft_interface import CoinFTInterface

    source = WORKSPACE / "Collect/general/collect_gravity_no_auto_lower_force_version.py"
    spec = importlib.util.spec_from_file_location("force_collection", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with CoinFTInterface(port=port, start_stream=False,
                         serial_factory=partial(serial.Serial, exclusive=True)) as device:
        force = module.GripperForce(device)
        try:
            force.zero()
            yield force
        finally:
            force.stop_reader()


def build_force_history(force, status_history, current, steps, fps):
    """以当前右臂消息头为末帧，为每个历史状态匹配采集同款 CoinFT 帧。"""
    anchor = stamp_ns(current[1])
    interval = round(1e9 / fps)
    statuses = {stamp_ns(row[1]): row for row in status_history if 0 < stamp_ns(row[1]) <= anchor}
    selected, values, diagnostics = [], [], []
    previous = 0
    if not statuses:
        raise TimeoutError("等待有效的右臂状态时间戳")
    for i in reversed(range(steps)):
        target = anchor - i * interval
        nearest = min(statuses, key=lambda stamp: abs(stamp - target))
        if abs(nearest - target) > interval / 2 or nearest <= previous:
            raise TimeoutError("等待完整的 30 Hz 右臂历史")
        row = force.match(nearest * 1e-9)
        if row is None:
            raise TimeoutError("CoinFT 与右臂状态同步偏差超过 20 ms，等待数据")
        wrench, timestamp, offset, teensy_time, sequence, warning = row
        if warning:
            raise RuntimeError("CoinFT 零点检查有警告，请在夹爪空载且静止时重新归零")
        selected.append(statuses[nearest])
        values.append(wrench)
        diagnostics.append({"arm_header_ns": nearest, "sensor_timestamp": timestamp,
                            "sync_offset_s": offset, "teensy_time_us": teensy_time, "sequence": sequence})
        previous = nearest
    history = np.asarray(values, dtype=np.float32)
    return selected, {name: history[:, side, :].copy() for side, name in enumerate(FIELDS)}, diagnostics
