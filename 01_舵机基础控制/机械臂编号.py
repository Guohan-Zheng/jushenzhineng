"""机械臂编号：检查 / 分配 6 个关节的舵机编号（1~6）。

============================ 原理 ============================
舵机只认自己的 ID，不认"第几个"或接线顺序（总线是并联的）。
所以：
  · 编号互不相同时 —— 可以一个一个点名，一次程序改完好几个；
  · 编号相同时（出厂默认都是 1）—— 它们会同时执行同一条命令、同时应答，
    软件上分不出谁是谁，**只能拔掉多余的、一次只接一个来改**。

============================ 三个用法 ============================
1) 体检（最常用）
       python 01_舵机基础控制/机械臂编号.py --check
   扫描全部 0~253 号，报告：六个关节是否都在、位置是多少、有没有重号、
   有没有"有字节回来但回包不成帧"的号（那是两个舵机同号抢答的特征）。

2) 逐个编号（新机械臂，或者编号被弄乱之后 —— 不用拆机械臂）
       python 01_舵机基础控制/机械臂编号.py --one-by-one
   规则只有一条：**总线上永远只能有一个 1 号舵机**（出厂舵机都是 1 号）。
   所以每接上一个新的，就立刻把它改成别的号，再接下一个。
   推荐从离适配器最远的关节开始，往基座方向接，编号 = 它在链上的位置：
       断电 → 只接最末端那个 → 上电 → 改成 6
       断电 → 再接上一个    → 上电 → 改成 5
       ……
       断电 → 最后接基座那个 → 上电 → 它本来就是 1 号，回车跳过
   这样链上第 1 个就是 1 号、第 2 个是 2 号……正好和关节号对上。

3) 批量改号（编号互不相同，想整体换一套号）
       python 01_舵机基础控制/机械臂编号.py 1:11 2:12 3:13
       python 01_舵机基础控制/机械臂编号.py                # 不加参数只检查
   会自动排好顺序，避免中途出现重号（必要时用临时号 240 过渡）。
"""

import sys
import time

import serial

try:        # 有的终端默认 GBK 编码，打印 ✓ 会直接崩，统一成 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PORT = "COM3"
BAUDRATE = 1_000_000
JOINT_IDS = [1, 2, 3, 4, 5, 6]

SCAN_TIMEOUT = 0.01         # 扫描时每个号最多等 10 毫秒（实测应答只要 0.5 毫秒）
PING_TIMEOUT = 0.05
TEMP_ID_START = 240         # 交换编号时用的临时号

ADDRESS_ID = 0x05
ADDRESS_MIN_POSITION_LIMIT = 0x09
ADDRESS_MAX_POSITION_LIMIT = 0x0B
ADDRESS_TORQUE_ENABLE = 0x28
ADDRESS_PRESENT_POSITION = 0x38


# ---------------------------------------------------------------- 通信底层
def build_frame(servo_id, instruction, params=()):
    body = [servo_id, len(params) + 2, instruction, *params]
    return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])


def checksum_ok(reply, size):
    return (len(reply) == size and reply[0] == 0xFF and reply[1] == 0xFF
            and reply[-1] == (~sum(reply[2:-1])) & 0xFF)


def valid_replies(data):
    frames = []
    i = 0
    while i + 6 <= len(data):
        if data[i] == 0xFF and data[i + 1] == 0xFF:
            frame_len = data[i + 3] + 4
            end = i + frame_len
            if 6 <= frame_len <= 32 and end <= len(data):
                body = data[i + 2:end - 1]
                if data[end - 1] == (~sum(body)) & 0xFF:
                    frames.append(data[i:end])
                    i = end
                    continue
        i += 1
    return frames


def read_register(ser, servo_id, address, size, retries=4):
    for _ in range(retries):
        ser.reset_input_buffer()
        ser.write(build_frame(servo_id, 0x02, (address, size)))
        reply = ser.read(size + 6)
        if checksum_ok(reply, size + 6):
            return int.from_bytes(reply[5:5 + size], "big")
        time.sleep(0.02)
    return None


def write_register(ser, servo_id, address, value, size=1, retries=4):
    command = build_frame(servo_id, 0x03, [address, *value.to_bytes(size, "big")])
    for _ in range(retries):
        ser.reset_input_buffer()
        ser.write(command)
        if checksum_ok(ser.read(6), 6):
            return True
        time.sleep(0.03)
    return False


def probe_raw(ser, servo_id, timeout=SCAN_TIMEOUT):
    """问一次「在不在」，把收到的字节原样返回（不校验）"""
    old_timeout = ser.timeout
    ser.timeout = timeout
    try:
        ser.reset_input_buffer()
        ser.write(build_frame(servo_id, 0x01))
        raw = ser.read(6)
        if ser.in_waiting:                  # 同号抢答时会多出一截字节
            raw += ser.read(ser.in_waiting)
        return raw
    finally:
        ser.timeout = old_timeout


def is_clean_reply(raw, servo_id):
    return (len(raw) == 6 and raw[0] == 0xFF and raw[1] == 0xFF
            and raw[2] == servo_id and valid_replies(raw) != [])


def scan_bus(ser, confirm=4):
    """逐个号问一遍 0~253，返回 (找到的舵机, 可疑的号)

    逐个问一次只有一个舵机可能回话，最可靠；每号约 15 毫秒，全盘约 4 秒。

    判定"可疑"要求**至少两次**都收到字节却凑不成一帧 —— 只收到一两个杂散
    字节（上一个舵机的迟到回包、刚上电的干扰）不算，避免误报。
    """
    time.sleep(0.15)                    # 先静置，别把上一轮/上电时的残留算进来
    ser.reset_input_buffer()
    time.sleep(0.05)
    ser.reset_input_buffer()

    found, suspicious = {}, []
    for servo_id in range(0, 254):
        clean = noisy = 0
        sample = ""
        for _ in range(confirm):
            raw = probe_raw(ser, servo_id)
            if not raw:
                continue
            if is_clean_reply(raw, servo_id):
                clean += 1
            else:
                noisy += 1
                if not sample:
                    sample = raw.hex(" ").upper()
        if clean >= 2 and noisy == 0:
            found[servo_id] = 1
        elif noisy >= 2:                # 至少两次有数据却不成帧 -> 真的可疑
            suspicious.append((servo_id, sample))
    return found, suspicious


# ---------------------------------------------------------------- 改号
def set_id(ser, old_id, new_id):
    """把 old_id 改成 new_id：关扭矩 → 写 0x05 → ping 新号在、旧号不在"""
    print(f"\n[{old_id} 号 -> {new_id} 号]")
    write_register(ser, old_id, ADDRESS_TORQUE_ENABLE, 0)
    if not write_register(ser, old_id, ADDRESS_ID, new_id):
        print(f"  ✗ 写 ID 失败，{old_id} 号没改动")
        return False
    time.sleep(0.2)
    new_here = is_clean_reply(probe_raw(ser, new_id, timeout=PING_TIMEOUT), new_id)
    old_here = is_clean_reply(probe_raw(ser, old_id, timeout=PING_TIMEOUT), old_id)
    if new_here and not old_here:
        print(f"  ✓ 已确认：{old_id} 号现在是 {new_id} 号")
        return True
    print(f"  ✗ 验证失败：{new_id} 号{'在' if new_here else '不在'}，"
          f"{old_id} 号{'还在' if old_here else '已不存在'}")
    return False


def plan_order(rename, present):
    """排一个不会中途重号的顺序；遇到环（如 1<->2 互换）先用临时号过渡"""
    occupied, remaining, order = set(present), dict(rename), []
    while remaining:
        ready = [old for old, new in remaining.items() if new not in occupied]
        if ready:
            old = ready[0]
            new = remaining.pop(old)
            order.append((old, new, ""))
            occupied.discard(old)
            occupied.add(new)
            continue
        old = next(iter(remaining))
        try:
            temp = next(t for t in range(TEMP_ID_START, 254) if t not in occupied)
        except StopIteration:
            raise RuntimeError("临时编号不够用了，请分批改")
        order.append((old, temp, "（临时过渡号）"))
        occupied.discard(old)
        occupied.add(temp)
        remaining[temp] = remaining.pop(old)
    return order


# ---------------------------------------------------------------- 体检
def check(ser):
    """扫描并报告六个关节的状况，返回 (present, suspicious)"""
    print("扫描总线（0~253 全扫，逐个确认，约 4 秒）……")
    hits, suspicious = scan_bus(ser)
    present = sorted(hits)
    print(f"总线上现在有：{present}")
    for servo_id in present:
        position = read_register(ser, servo_id, ADDRESS_PRESENT_POSITION, 2)
        low = read_register(ser, servo_id, ADDRESS_MIN_POSITION_LIMIT, 2)
        high = read_register(ser, servo_id, ADDRESS_MAX_POSITION_LIMIT, 2)
        print(f"  {servo_id} 号：位置 {position}，限位 [{low}, {high}]")

    if suspicious:
        print("\n⚠ 这些号上有字节回来、但回包一直不成帧：")
        for servo_id, detail in suspicious:
            print(f"    ID {servo_id}：原始字节 {detail}")
        print("  这几乎肯定是『多个舵机用了同一个 ID』—— 它们同时回话，数据撞坏了。")
        print("  办法：拔掉多余的舵机，只留一个接上，用 --one-by-one 逐个编号。")

    missing = [i for i in JOINT_IDS if i not in present]
    extra = [i for i in present if i not in JOINT_IDS]
    if not missing and not extra:
        print(f"\n✓ 六个关节 1~6 都在，编号互不相同 —— 可以直接去校准了：")
        print("    python 03_机械臂标定/舵机角度标定.py inspect")
    else:
        if missing:
            print(f"\n✗ 缺这些编号：{missing}")
        if extra:
            print(f"✗ 多出这些编号：{extra}（不在 1~6 里）")
        print("  新舵机出厂都是 1 号，需要逐个编号：python 01_舵机基础控制/机械臂编号.py --one-by-one")
    return present, suspicious


# ---------------------------------------------------------------- 逐个编号
def one_by_one(ser):
    """逐个编号：既支持"一次只接一个"，也支持"顺着总线一段一段往上加"

    规则只有一条：**总线上永远只能有一个 1 号舵机**。
    出厂舵机都是 1 号，所以每接上一个新的，就立刻把它改成别的号（别改成 1），
    再接下一个。这样任何时刻"1 号"都是刚接上来的那一个，点它就对了。

    推荐接法（不用拆机械臂）：从离适配器最远的那个关节开始，一个一个往基座
    方向接，编号就写它在链上的位置：
        先接最末端那个 → 改成 6
        再接上一个   → 改成 5
        …
        最后接基座那个 → 它本来就是 1 号，回车跳过，保持 1
    最后结果：链上第 1 个是 1 号、第 2 个是 2 号……正好和机械臂的关节号对上。
    """
    print("逐个编号模式。规则只有一条：总线上永远只能有一个 1 号舵机。")
    print("  · 出厂舵机都是 1 号，每接上一个就立刻改成别的号，再接下一个；")
    print("  · 推荐从离适配器最远的关节开始，往基座方向接，编号 = 它在链上的位置；")
    print("  · 最后接基座那个时，它本来就是 1 号，直接回车跳过即可；")
    print("  · 插拔之前先断电（拔掉 USB 适配器），插好再上电，别带电插拔。")
    print("  输入 q 结束。\n")
    assigned = {}                    # 这次会话里已经编好的号，用来核对有没有"掉电丢号"
    while True:
        try:
            answer = input("接好（或接下一个）舵机后按回车（q 结束）：").strip().lower()
        except EOFError:
            return
        if answer in ("q", "quit", "exit"):
            return
        hits, suspicious = scan_bus(ser)
        present = sorted(hits)

        # —— 核对：上一轮编好的号还在不在？——
        lost = [i for i in assigned if i not in present and i not in
                [sid for sid, _ in suspicious]]
        if lost and not suspicious:
            print(f"  ⚠ 注意：你刚才编好的 {lost} 号现在不在总线上了。")
            print(f"    · 如果你把它拔掉了 / 没接上 → 正常，忽略这条；")
            print(f"    · 如果它还接着 → 说明那次改号**没有保留下来**（掉电又变回旧号了）。")
            print(f"      这几乎都是供电问题：写 EEPROM 的瞬间欠压会让写入失败。")
            print(f"      对策：① 先换掉现在的弱供电；② 改完号一定断电再上电确认一次。")
            print(f"      现在总线上是 {present}，其中 {[i for i in present if i not in assigned]}"
                  f" 就是刚接上来 / 丢了号的那个。")

        if suspicious:
            bad = suspicious[0][0]
            print(f"  ✗ {bad} 号上有多个舵机在抢答（有数据回来、但凑不成一帧）。")
            print(f"    两种可能：① 两个舵机同号；② 刚接上来那个的编号被写坏了")
            print(f"    —— EEPROM 出错后回落的号不一定是出厂默认 1，也可能是 0 之类的怪号。")
            print(f"    最稳的办法：把总线上其他舵机**全部拔掉**，只留一个，再按回车；")
            print(f"    这样它一定能被单独认出来（哪怕它是 0 号），到时候再告诉我改几号。")
            continue
        if not present:
            print("  一个舵机都没应答：检查插头插到底没有、有没有供电")
            continue

        if 1 in present:
            old_id = 1
            others = [i for i in present if i != 1]
            if others:
                print(f"  总线上还有 {others} 号（已经编好的），这次只改 1 号这一个。")
        else:
            print(f"  总线上有 {present}，但没有 1 号舵机 —— 看起来没有新接上来的舵机。")
            try:
                pick = input("  要改哪个号？（直接回车取消） ").strip()
            except EOFError:
                return
            if not pick:
                continue
            try:
                old_id = int(pick)
            except ValueError:
                print("  请输入一个数字")
                continue
            if old_id not in present:
                print(f"  {old_id} 号不在总线上")
                continue

        try:
            answer = input(f"  当前这个是 {old_id} 号，把它改成几号？"
                           f"（回车跳过 / q 结束） ").strip().lower()
        except EOFError:
            return
        if answer in ("q", "quit", "exit"):
            return
        if not answer:
            continue
        try:
            new_id = int(answer)
        except ValueError:
            print("  请输入一个数字")
            continue
        if not 1 <= new_id <= 253:
            print("  编号要在 1~253 之间（254 是广播地址）")
            continue
        if new_id == old_id:
            print("  和现在一样，跳过")
            continue
        if set_id(ser, old_id, new_id):
            assigned[new_id] = assigned.get(new_id, 0) + 1
            print("  改好了。接下来：断电 → 上电 → 按回车，我核对一下这个号有没有保留下来。")
            print("  （断电是不会骗人的：EEPROM 没写进去的话，上电就变回旧号了）")


def main():
    with serial.Serial(PORT, BAUDRATE, timeout=0.3) as ser:
        if "--one-by-one" in sys.argv:
            one_by_one(ser)
            return 0

        if "--check" in sys.argv or len(sys.argv) == 1:
            present, suspicious = check(ser)
            if len(sys.argv) == 1:
                print("（想改编号：python 01_舵机基础控制/机械臂编号.py 1:11 2:12，"
                      "或 --one-by-one 逐个编号）")
            return 0

        # 批量改号：命令行参数 或 逐个询问
        pairs = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
        dry_run = "--dry-run" in sys.argv
        rename = {}
        for arg in pairs:
            old, new = arg.replace("：", ":").split(":")
            rename[int(old)] = int(new)

        present, suspicious = check(ser)
        suspicious_ids = [sid for sid, _ in suspicious]

        if not pairs:
            print("\n给它们分别指定新编号（回车 = 不改，q = 放弃）：")
            for servo_id in present:
                try:
                    answer = input(f"  {servo_id} 号改成几号？ ").strip().lower()
                except EOFError:
                    return 0
                if answer in ("q", "quit", "exit"):
                    print("已放弃")
                    return 0
                if not answer:
                    continue
                rename[servo_id] = int(answer)

        blocked = sorted(set(rename) & set(suspicious_ids))
        if blocked:
            print(f"\n✗ 中止：{blocked} 号上有多个舵机在抢答，改号会被它们一起执行。"
                  f"先用 --one-by-one 单独编号")
            return 1
        missing = [old for old in rename if old not in present]
        if missing:
            print(f"✗ 总线上找不到这些编号：{missing}")
            return 1
        if len(set(rename.values())) != len(rename):
            print("✗ 新编号里有重复的")
            return 1
        conflict = [new for new in rename.values()
                    if new in present and new not in rename]
        if conflict:
            print(f"✗ 目标编号 {conflict} 被这次不动的舵机占着，换个号或一起改")
            return 1
        if not rename:
            print("没有要改的编号")
            return 0

        order = plan_order(rename, present)
        print("\n修改顺序（自动排的，避免中途重号）：")
        for old, new, note in order:
            print(f"  {old} 号 -> {new} 号 {note}")
        if dry_run:
            print("\n--dry-run：只看了计划，没有写任何东西")
            return 0
        for old, new, _ in order:
            if not set_id(ser, old, new):
                print("\n中止：检查供电和接线后重试")
                return 1
        print("\n改完后再确认一遍：")
        check(ser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
