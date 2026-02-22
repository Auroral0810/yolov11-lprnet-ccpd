"""
YOLO-Pose 标签可视化：透视矫正、图像增强、原图标注叠加。

支持单图单标签或自动关联 images/labels 目录下的配对文件。
"""

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

TARGET_WIDTH = 440
TARGET_HEIGHT = 140
UPSCALE = 3
JPEG_QUALITY = 100
DEFAULT_OUTPUT_DIR = "./output"

# 角点标签与颜色 (左上, 右上, 右下, 左下)
CORNER_LABELS = ["TL", "TR", "BR", "BL"]
CORNER_COLORS = [(0, 255, 0), (0, 255, 255), (255, 0, 255), (255, 128, 0)]


def sort_corners(pts: np.ndarray) -> np.ndarray:
    """将 4 个点按 [左上, 右上, 右下, 左下] 排序。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.float32([top[0], top[1], bottom[1], bottom[0]])


def enhance_plate(img: np.ndarray) -> np.ndarray:
    """车牌增强：去噪 → CLAHE → 非锐化掩模。"""
    denoised = cv2.fastNlMeansDenoisingColored(
        img, None, 6, 6, 7, 21,
    )
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a, b])
    enhanced = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)


def parse_label_line(line: str) -> Tuple[int, float, float, float, float, list]:
    """解析 YOLO-Pose 行：class cx cy bw bh + kpt1 kpt2 kpt3 kpt4。"""
    vals = [float(x) for x in line.strip().split()]
    if len(vals) < 5 + 12:  # bbox + 4*(x,y,v)
        raise ValueError("标注格式不完整")
    cls_id = int(vals[0])
    xc, yc, bw, bh = vals[1:5]
    kpts = []
    for i in range(0, 12, 3):
        kpts.append((vals[5 + i], vals[5 + i + 1], vals[5 + i + 2]))
    return cls_id, xc, yc, bw, bh, kpts


def rectify_plate(
    image: np.ndarray,
    src_pts: np.ndarray,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    upscale: int = UPSCALE,
) -> np.ndarray:
    """透视矫正：先放大再变换，最后缩小到目标尺寸。"""
    h, w = image.shape[:2]
    img_up = cv2.resize(image, (w * upscale, h * upscale), interpolation=cv2.INTER_LANCZOS4)
    h_up, w_up = img_up.shape[:2]

    src_pts_up = src_pts * upscale
    src_sorted = sort_corners(src_pts_up)

    tw, th = target_w * upscale, target_h * upscale
    dst_pts = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])

    M = cv2.getPerspectiveTransform(src_sorted, dst_pts)
    warped = cv2.warpPerspective(
        img_up, M, (tw, th),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )
    enhanced = enhance_plate(warped)
    return cv2.resize(enhanced, (target_w, target_h), interpolation=cv2.INTER_AREA)


def draw_annotations(
    vis: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    corners_xy: np.ndarray,
) -> None:
    """在原图上绘制 bbox 与四角点。"""
    x1, y1, x2, y2 = bbox_xyxy
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    pts = corners_xy.astype(np.int32)
    cv2.polylines(vis, [pts], isClosed=True, color=(255, 255, 0), thickness=3)
    for i, (pt, lbl) in enumerate(zip(pts, CORNER_LABELS)):
        cv2.circle(vis, tuple(pt), 8, CORNER_COLORS[i], -1)
        cv2.putText(vis, lbl, (pt[0] + 12, pt[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, CORNER_COLORS[i], 2)


def process_image(
    image_path: Path,
    label_path: Path,
    output_dir: Path,
    target_w: int,
    target_h: int,
    upscale: int,
) -> int:
    """处理单张图片与对应标签，返回成功处理的标注条数。"""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[SKIP] 无法读取: {image_path}")
        return 0

    h, w = image.shape[:2]
    vis = image.copy()
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    count = 0

    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            cls_id, xc, yc, bw, bh, kpts = parse_label_line(line)
        except ValueError as e:
            print(f"[SKIP] 第 {idx} 行解析失败: {e}")
            continue

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        bbox = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))

        src_pts = []
        for xn, yn, v in kpts:
            if v > 0:
                src_pts.append([xn * w, yn * h])
        if len(src_pts) != 4:
            print(f"[SKIP] 第 {idx} 行非 4 个可见角点")
            continue

        src_pts = np.float32(src_pts)
        corners_sorted = sort_corners(src_pts)
        rectified = rectify_plate(image, src_pts, target_w, target_h, upscale)

        out_path = output_dir / f"rectified_{idx:03d}.jpg"
        cv2.imwrite(str(out_path), rectified, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        print(f"  保存: {out_path.name}")

        draw_annotations(vis, bbox, corners_sorted)
        count += 1

    vis_path = output_dir / "original_with_points.jpg"
    cv2.imwrite(str(vis_path), vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    print(f"  保存: {vis_path.name}")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="YOLO-Pose 标签可视化：透视矫正、原图标注"
    )
    parser.add_argument(
        "--image", "-i",
        type=Path,
        help="输入图片路径",
    )
    parser.add_argument(
        "--label", "-l",
        type=Path,
        help="输入标签路径（不指定时根据图片名自动查找）",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=TARGET_WIDTH,
        help="矫正后车牌宽度",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=TARGET_HEIGHT,
        help="矫正后车牌高度",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=UPSCALE,
        help="透视变换前放大倍数",
    )
    args = parser.parse_args()

    if not args.image or not args.image.exists():
        print("请指定存在的图片路径: --image /path/to/image.jpg")
        return

    label_path = args.label
    if label_path is None:
        label_path = args.image.parent.parent / "labels" / f"{args.image.stem}.txt"
    if not label_path.exists():
        print(f"标签文件不存在: {label_path}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    n = process_image(
        args.image,
        label_path,
        args.output,
        args.width,
        args.height,
        args.upscale,
    )
    print(f"完成，处理 {n} 条标注")


if __name__ == "__main__":
    main()


'''
# 指定图片与标签
python visualize_labels.py -i /path/to/image.jpg -l /path/to/label.txt -o ./output

# 仅指定图片（自动查找 labels 目录下的同名 .txt）
python visualize_labels.py -i /path/to/images/xxx.jpg -o ./output

# 自定义矫正尺寸
python visualize_labels.py -i image.jpg --width 440 --height 140 --upscale 3
'''