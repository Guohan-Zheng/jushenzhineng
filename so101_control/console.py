import sys


class StopMeasurement(Exception):
    pass


class Keys:
    """Windows 终端单键输入；不启动后台读取线程。"""
    def __init__(self):
        if sys.platform != "win32" or not sys.stdin.isatty():
            raise ValueError("请在本机 PowerShell/Windows终端交互运行，不要通过管道输入")
        import msvcrt
        self.keyboard = msvcrt

    def poll(self):
        if not self.keyboard.kbhit():
            return None
        key = self.keyboard.getwch()
        if key in ("\x00", "\xe0"):
            self.keyboard.getwch()
            return None
        if key == "\x03":
            raise StopMeasurement()
        return key.lower()
