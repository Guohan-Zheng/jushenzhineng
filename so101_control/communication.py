import time
import serial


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
