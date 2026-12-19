# 相机标定

运行示例会打开相机 1 的 640×480 预览，按 Esc 或 Q 退出。需要支持窗口的 OpenCV 和 Windows DirectShow。

`camera_calibration.npz` 为手眼标定使用的内参，`camera_intrinsics.json` 为可读记录。详见[相机标定说明](../docs/相机标定说明.md)。

在项目根目录运行示例

```powershell
python 04_相机标定/camera_preview.py
```

现有 `lerobot_env` 使用无窗口版 OpenCV。若需预览，建议在独立环境安装根目录 `requirements.txt` 中的桌面版，避免与 headless 版共用同一环境。
