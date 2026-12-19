# SO-101 视觉伺服接触程序

这套代码让机械臂摄像头搜索 **ArUco 0 号标记**，先慢速对中，再逐步向前接近纸面；
在每个运动步走完并停稳后，如果负责接触的腕臂关节出现“负载明显升高 + 未到位 +
受阻停滞”，就停止发送新目标并保持当前姿态。

本文件夹是从工作区实际试跑代码整理出来的独立上传版。运行时只依赖本文件夹中的
源码、标定数据和 `requirements.txt` 中的第三方库，不依赖工作区外的私人路径。

## 目录

| 路径 | 内容 |
|---|---|
| `visual_servo.py` | 正式入口：摄像/规划/慢速执行/负载保护/日志 |
| `run_visual_servo.cmd` | Windows 下的简单启动器，等价于 `python visual_servo.py %*` |
| `requirements.txt` | numpy、pyserial、opencv-python-headless |
| `so101_control/` | 复用的标定、通信、运动学和共享平滑位置控制器 |
| `06_视觉控制/visual_servo_plan.py` | 下载仓库原有的只读 ArUco 规划器（被入口程序调用） |
| `03_机械臂标定/标定数据/` | 当前机械臂零位、方向和范围标定 |
| `04_相机标定/camera_calibration.npz` | 相机内参/畸变数据 |
| `05_手眼标定/标定数据/handeye_fixed/handeye_result.json` | 手眼变换 `E_T_C_m` |
| `models/so101_new_calib.urdf` | 运动学模型 |
| `tests/` | 不连接硬件的离线测试 |
| `logs/visual_servo/` | 运行后生成的时间戳记录（已加入 `.gitignore`，不提交） |

## 安装（Windows PowerShell）

建议用 Python 3.12 新建虚拟环境后安装依赖：

```powershell
cd 'C:\你的路径\visual_servo_package'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`opencv-python-headless` 足够本程序在 Windows DirectShow 下读取普通 USB 摄像头；
无需 GUI。实机验证环境为 Windows、Python 3.12、numpy 2.3.5、pyserial 3.5、
opencv-python-headless 5.1.0。

## 运行

```powershell
# 只读预览：读取摄像头、ArUco 和当前姿态，打印回退后的下一步规划
.\.venv\Scripts\python.exe -B .\visual_servo.py --preview

# 正式运行：会驱动机械臂，直到保护条件触发
.\.venv\Scripts\python.exe -B .\visual_servo.py
```

安装环境后也可运行 `.\run_visual_servo.cmd`；它会使用 `python` 所指向的已安装环境。

没有参数时程序会真实运动。默认硬件配置是 **COM5 @ 1 Mbps、摄像头 1** 和
**ArUco DICT_4X4_50 ID 0**；标定数据是针对当前这台实体机械臂/相机采集的，
换设备时必须重新标定并确认串口号。

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--port` | `COM5` | 舵机串口 |
| `--camera` | `1` | 摄像头索引（DirectShow） |
| `--marker-id` | `0` | 目标 ArUco 编号 |
| `--min-step-seconds` | `10` | 每步最短参考时长（秒） |
| `--align-tol` | `0.04` | 归一化图像中心误差死区 |
| `--max-steps` | `20` | 单次运行最多视觉步数 |
| `--max-total-path-mm` | `200` | 累计规划路径上限 |
| `--preview` | 关闭 | 只读预检，只发读取指令，不运动 |

## 轨迹与安全逻辑

1. **每步先视觉重定位**：检测独立 ArUco，计算中心归一化误差
   `(u/w-0.5, v/h-0.5)`；偏差超过 `--align-tol` 时先对中，居中后执行向前接近。
2. **平滑约束**：每次只执行一个短步，各运动关节共享一条五次时间曲线；每 0.1 秒
   周期中指令最多变化 1 个原始刻度，每步参考时长至少 10 秒（大角度自动加长）。
3. **方向/步长回退**：主方向无局部解时，先按误差大小尝试其他能减小误差的方向；
   都无解则把步长依次降为 5/3/2/1 mm。若对中方向全部不可达但归一化误差≤0.15，
   最后回退到可行的向前小步。
4. **接触确认**：只有“向前接近”步且参考轨迹走完（进入停稳阶段）后，才检查
   2、3、4 号腕臂关节的负载；同一关节同时满足以下条件才判定接触：
   - 绝对负载 ≥400，且比本步开始前的基线升高 ≥120，连续 3 次采样；
   - 距本步规划终点仍 >3 个原始刻度（未到位）；
   - 已至少 0.6 秒没有向目标前进（受阻停滞）。
5. **停止与保持**：触发接触、跟踪超差、超时、视觉丢失、扭矩丢失、电压/温度异常
   时停止后续轨迹，并尝试把当前实际位置加原保持偏置写回。
6. **为什么不直接用绝对负载阈值**：这台 SCS215 的 `Present_Load` 是驱动电流/
   力矩寄存器，不是标定过的牛顿力。正常底座转动约 1000、腕部正常抬升可达约
   1084；仅凭绝对值或相对基线都会误判。因此必须同时有“未到位 + 停滞”。
7. **6 号夹爪**不参与运动/接触判断；其读数量程下界 683 附近会自然跳到 682，
   校验时仅容忍 ±5 刻度的抖动，不会修改硬件读数或放宽 1–5 号控制轴限位。
8. **总预算**：最多 20 步或累计规划路径 200 mm；结束不会自动卸力，机械臂继续
   保持。要手动摆位需先托稳，并按设备流程卸力。

## 日志

每次运行在 `logs/visual_servo/<YYYYMMDD_HHMMSS>/` 生成：

- `record.json`：状态、参数、每步规划尝试、每周期 raw/负载/指令、停止原因；
- `step_XX_before.png`、`preview.png`、`contact_stop.png`：标注后的相机画面。

这些运行产物默认被 `.gitignore` 忽略，上传 GitHub 时只提交源码、标定数据和说明即可。

## 离线自测

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`tests/test_servo.py` 用模拟反馈测试共享平滑控制器；`tests/test_visual_servo.py`
测试本程序的方向回退、小步回退和夹爪边界校验。测试不打开串口或摄像头。

## 安全声明

程序不检查环境碰撞、自碰撞或纸张位置；ArUco 仅用于视觉引导，最终接触判断是
基于舵机负载寄存器的保守启发式。首次上机请清空运动范围、固定纸张和线缆，
由操作者控制电源，出现异常直接断电，不要依赖软件作为急停。
