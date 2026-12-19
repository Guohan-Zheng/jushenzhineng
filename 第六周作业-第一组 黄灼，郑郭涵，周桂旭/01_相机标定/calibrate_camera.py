"""用 camera_images 中的 8x6 棋盘格内角点进行相机标定。"""

from pathlib import Path

import cv2
import numpy as np


PATTERN_SIZE = (8, 6)  # 9x7 个方格 -> 8x6 个内角点
SQUARE_SIZE = 0.025    # 25 mm = 0.025 m
IMAGE_DIR = Path("camera_images")
OUTPUT = Path("camera_calibration.npz")


def main() -> int:
    obj_template = np.zeros(
        (PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), dtype=np.float32
    )
    obj_template[:, :2] = np.mgrid[
        0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]
    ].T.reshape(-1, 2)
    obj_template *= SQUARE_SIZE

    object_points = []
    image_points = []
    successful_names = []
    image_size = None
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    files = sorted(IMAGE_DIR.glob("*.jpg"))
    if not files:
        print(f"没有找到图片：{IMAGE_DIR.resolve()}")
        return 1

    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            print("读取失败:", path.name)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(
            gray,
            PATTERN_SIZE,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        if not found:
            print("角点检测失败:", path.name)
            continue

        refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )
        object_points.append(obj_template.copy())
        image_points.append(refined)
        successful_names.append(path.name)
        print("角点检测成功:", path.name)

    print(f"\n有效图片：{len(object_points)} / {len(files)}")
    if len(object_points) < 10:
        print("有效图片太少，无法可靠标定；建议至少 15 张。")
        return 1

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )

    total_error = 0.0
    total_squared_error = 0.0
    total_points = 0
    per_image = []
    for obj, observed, rvec, tvec, filename in zip(
        object_points, image_points, rvecs, tvecs, successful_names
    ):
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, camera_matrix, dist_coeffs
        )
        # cornerSubPix 返回 float32，projectPoints 在部分 OpenCV 版本
        # 返回 float64；先统一成二维 float64 再计算欧氏误差。
        observed_xy = observed.reshape(-1, 2).astype(np.float64)
        projected_xy = projected.reshape(-1, 2).astype(np.float64)
        point_errors = np.linalg.norm(observed_xy - projected_xy, axis=1)
        error = float(point_errors.sum())
        total_squared_error += float((point_errors ** 2).sum())
        count = len(obj)
        mean = error / count
        total_error += error
        total_points += count
        per_image.append((mean, filename))

    mean_error = total_error / total_points
    manual_rms = float(np.sqrt(total_squared_error / total_points))

    np.savez(
        OUTPUT,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_width=image_size[0],
        image_height=image_size[1],
        square_size=SQUARE_SIZE,
        pattern_size=np.array(PATTERN_SIZE),
    )

    print("\n相机内参矩阵 K：")
    print(camera_matrix)
    print("\n畸变参数：")
    print(dist_coeffs)
    print(f"\nOpenCV RMS 重投影误差：{rms:.4f} 像素")
    print(f"逐点平均重投影误差：{mean_error:.4f} 像素")
    print(f"逐点 RMS 重投影误差：{manual_rms:.4f} 像素")
    worst = sorted(per_image, reverse=True)[:5]
    print(f"最大单张图片平均误差：{worst[0][0]:.4f} 像素")
    print("误差最大的图片：")
    for value, filename in worst:
        print(f"  {filename}: {value:.4f} 像素")
    print(f"\n标定结果已保存到：{OUTPUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
