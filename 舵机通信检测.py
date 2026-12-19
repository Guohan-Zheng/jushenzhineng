"""独立的舵机只读扫描工具，整理自 D:/移动机械臂 的诊断与串口接收代码。

只发送 PING (0x01) 和 READ (0x02)，不写寄存器，不控制运动。
默认：COM3、1 Mbps、编号 1~6。依赖：pyserial。
"""

from __future__ import annotations

import argparse
import sys
import time

import serial
from serial.tools import list_ports


class Bus:
    def __init__(self, port: str, baud: int, timeout: float = 0.08):
        self.ser = serial.Serial(port, baud, timeout=0.005, write_timeout=1)
        self.timeout = timeout
        self.last_raw = b""

    def close(self):
        self.ser.close()

    def query(self, sid: int, instruction: int, params=(), size: int = 0):
        if instruction not in (0x01, 0x02):
            raise ValueError("此工具仅允许 PING 和 READ")
        body = [sid, len(params) + 2, instruction, *params]
        self.ser.reset_input_buffer()
        self.ser.write(bytes([255, 255, *body, (~sum(body)) & 255]))
        deadline = time.monotonic() + self.timeout
        buf = bytearray()
        raw = bytearray()
        want = size + 6
        while time.monotonic() < deadline:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            raw.extend(chunk)
            buf.extend(chunk)
            while len(buf) >= 2:
                start = buf.find(b"\xff\xff")
                if start < 0:
                    buf[:] = b"\xff" if buf.endswith(b"\xff") else b""
                    break
                del buf[:start]
                if len(buf) < 4:
                    break
                if buf[2] != sid or buf[3] != size + 2:
                    del buf[0]
                    continue
                if len(buf) < want:
                    break
                frame = bytes(buf[:want])
                if sum(frame[2:]) & 255 == 255:
                    self.last_raw = bytes(raw)
                    return frame
                del buf[0]
        self.last_raw = bytes(raw)
        return None

    def read_register(self, sid: int, address: int, size: int):
        frame = self.query(sid, 0x02, (address, size), size)
        if frame is None:
            return None
        return int.from_bytes(frame[5:5 + size], "big"), frame[4]


def parse_ids(value: str):
    try:
        ids = list(dict.fromkeys(int(v.strip()) for v in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("编号用逗号分隔，例如 1,2,3,4,5,6") from exc
    if not ids or any(i < 0 or i > 253 for i in ids):
        raise argparse.ArgumentTypeError("编号必须在 0~253 之间")
    return ids


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--ids", type=parse_ids, default=parse_ids("1,2,3,4,5,6"))
    parser.add_argument("--scan", action="store_true", help="扫描全部 0~253 编号")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--raw", action="store_true", help="显示查询失败时的原始回包")
    parser.add_argument("--list-ports", action="store_true", help="只列出串口")
    args = parser.parse_args()
    if args.list_ports:
        for port in list_ports.comports():
            print(f"{port.device}: {port.description}")
        return 0
    if args.baud <= 0 or args.retries < 1:
        parser.error("波特率和重试次数必须为正数")
    ids = list(range(254)) if args.scan else args.ids
    print(f"只读查询 {args.port} @ {args.baud}，共 {len(ids)} 个编号", flush=True)
    try:
        bus = Bus(args.port, args.baud)
    except serial.SerialException as exc:
        print(f"无法打开串口：{exc}")
        return 2
    found = []
    try:
        time.sleep(0.15)
        print(" ID   寄存器ID   位置原始值   电压V   温度C   报警字节")
        for sid in ids:
            ping = None
            identity = None
            failed_raw = b""
            for _ in range(args.retries):
                ping = bus.query(sid, 0x01)
                failed_raw = bus.last_raw or failed_raw
                identity = bus.read_register(sid, 0x05, 1)
                failed_raw = bus.last_raw or failed_raw
                if ping is not None or identity is not None:
                    break
            if ping is None and identity is None:
                if not args.scan or (args.raw and failed_raw):
                    print(f"{sid:3}   未收到有效应答", flush=True)
                    if args.raw:
                        print("      原始回包：", failed_raw.hex(" ") or "(空)")
                continue
            found.append(sid)
            alarms = {ping[4]} if ping else set()
            if identity is not None:
                alarms.add(identity[1])
            values = []
            for address, size in ((0x38, 2), (0x3E, 1), (0x3F, 1)):
                result = bus.read_register(sid, address, size)
                values.append(result[0] if result else None)
                if result:
                    alarms.add(result[1])
            pos, volt, temp = values
            reg_id = identity[0] if identity else "-"
            alarm_text = "/".join(f"0x{v:02X}" for v in sorted(alarms))
            print(f"{sid:3}   {str(reg_id):>8}   {str(pos):>10}   "
                  f"{str(volt / 10 if volt is not None else '-'):>5}   "
                  f"{str(temp):>5}   {alarm_text}", flush=True)
            if identity and identity[0] != sid:
                print("      注意：寄存器 ID 与查询 ID 不一致。")
        print(f"确认收到有效应答的编号：{found}，共 {len(found)} 个。")
        if not found:
            print("异常字节不能证明重号；请检查供电、接线和通信参数。")
        return 0 if found else 1
    finally:
        bus.close()


if __name__ == "__main__":
    raise SystemExit(main())
