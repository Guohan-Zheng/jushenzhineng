# 手眼标定

`solve.py` 使用 `标定数据/姿态数据/` 离线求解，结果打印到终端。

`handeye.py capture` 读取相机及机械臂，默认保存到 `原始采集数据/`。`handeye.py solve` 读取同一目录，写入该目录的 `handeye_result.json`。可用 `--folder` 指定其他数据目录，注意同名结果会被覆盖。

`标定结果/` 和 `标定报告/` 保留历史结果。视觉规划仍读取 `标定数据/handeye_fixed/` 下的结果及姿态。

在项目根目录运行示例

```powershell
python 05_手眼标定/solve.py
```
