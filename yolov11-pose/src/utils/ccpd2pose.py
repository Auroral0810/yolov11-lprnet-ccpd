"""
CCPD 数据集 → YOLOv11-Pose 标签转换

将 CCPD 文件名中的 bbox 与四角点解析为 YOLO-Pose 格式。
文件名格式: xxx-xxx-x1&y1_x2&y2-x1&y1_x2&y2_x3&y3_x4&y4-xxx.jpg
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
from tqdm import tqdm

# 默认数据集根目录（可通过 CLI 覆盖）
DEFAULT_BASE_DIR = "path/to/datasets/CCPD" # 示例："/root/autodl-tmp/license_plate/datasets/CCPD"
DEFAULT_SPLITS = ["train", "val", "test"]
YOLO_CLASS_ID = 0
KEYPOINT_VISIBILITY = 2.0

def parse_from_filename(filename: str) -> Tuple[Tuple[int, int, int, int], List[Tuple[int, int]]]:
    """从 CCPD 文件名解析 bbox 和四个角点。

    Returns:
        bbox: (x_min, y_min, x_max, y_max)
        points: [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
    """
    parts = filename.split("-")
    if len(parts) < 4:
        raise ValueError(f"Invalid filename format: {filename}")

    bbox_part = parts[2].split("_")
    if len(bbox_part) != 2:
        raise ValueError(f"Invalid bbox part: {parts[2]}")
    x_min, y_min = map(int, bbox_part[0].split("&"))
    x_max, y_max = map(int, bbox_part[1].split("&"))

    points_raw = parts[3].split("_")
    if len(points_raw) != 4:
        raise ValueError(f"Invalid points part: {parts[3]}")
    points = [tuple(map(int, p.split("&"))) for p in points_raw]

    return (x_min, y_min, x_max, y_max), points


def sort_corners(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """将四个角点按 左上 → 右上 → 右下 → 左下 排序。"""
    by_y = sorted(points, key=lambda p: p[1])
    top = sorted(by_y[:2], key=lambda p: p[0])
    bottom = sorted(by_y[2:], key=lambda p: p[0])
    return [top[0], top[1], bottom[1], bottom[0]]


def bbox_to_yolo(
    x_min: int, y_min: int, x_max: int, y_max: int,
    img_w: int, img_h: int
) -> Tuple[float, float, float, float]:
    """将像素 bbox 转为 YOLO 归一化格式 (cx, cy, w, h)。"""
    cx = (x_min + x_max) / 2 / img_w
    cy = (y_min + y_max) / 2 / img_h
    bw = (x_max - x_min) / img_w
    bh = (y_max - y_min) / img_h
    return cx, cy, bw, bh


def normalize_keypoints(
    points: List[Tuple[int, int]], img_w: int, img_h: int
) -> List[float]:
    """将角点归一化到 [0, 1]，输出格式为 [x1, y1, v1, x2, y2, v2, ...]。"""
    result = []
    for x, y in points:
        x_n = max(0.0, min(1.0, float(x) / img_w))
        y_n = max(0.0, min(1.0, float(y) / img_h))
        result.extend([x_n, y_n, KEYPOINT_VISIBILITY])
    return result


def process_image(
    image_path: str,
    filename: str,
    labels_dir: Path,
) -> bool:
    """处理单张图片，生成 YOLO-Pose 标签文件。成功返回 True，跳过返回 False。"""
    try:
        bbox, points = parse_from_filename(filename)
    except ValueError:
        return False

    img = cv2.imread(image_path)
    if img is None:
        return False

    h, w = img.shape[:2]
    x_min, y_min, x_max, y_max = bbox

    x_min = max(0, min(x_min, w - 1))
    y_min = max(0, min(y_min, h - 1))
    x_max = max(0, min(x_max, w - 1))
    y_max = max(0, min(y_max, h - 1))

    sorted_pts = sort_corners(points)
    cx, cy, bw, bh = bbox_to_yolo(x_min, y_min, x_max, y_max, w, h)
    kpts = normalize_keypoints(sorted_pts, w, h)

    label_data = [YOLO_CLASS_ID, cx, cy, bw, bh] + kpts
    label_path = labels_dir / f"{Path(filename).stem}.txt"
    label_path.write_text(" ".join(f"{v:.6f}" for v in label_data) + "\n")
    return True


def convert_split(
    base_dir: str,
    split: str,
    clear_labels: bool = True,
) -> int:
    """转换指定 split 的标签，返回成功处理的图片数量。"""
    images_dir = Path(base_dir) / split / "images"
    labels_dir = Path(base_dir) / split / "labels"

    if not images_dir.exists():
        print(f"[SKIP] Images dir not found: {images_dir}")
        return 0

    if clear_labels and labels_dir.exists():
        shutil.rmtree(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    image_files = [
        f for f in images_dir.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg")
    ]
    if not image_files:
        print(f"[SKIP] No images in {images_dir}")
        return 0

    success = 0
    for img_path in tqdm(image_files, desc=split):
        if process_image(str(img_path), img_path.name, labels_dir):
            success += 1

    return success


def main():
    parser = argparse.ArgumentParser(
        description="CCPD → YOLOv11-Pose 标签转换"
    )
    parser.add_argument(
        "--base-dir", "-b",
        default=DEFAULT_BASE_DIR,
        help="CCPD 数据集根目录",
    )
    parser.add_argument(
        "--splits", "-s",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="要转换的 split 列表",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="不清空已有标签目录",
    )
    args = parser.parse_args()

    print("CCPD → YOLOv11-Pose 标签转换")
    print("-" * 50)

    total = 0
    for split in args.splits:
        n = convert_split(args.base_dir, split, clear_labels=not args.no_clear)
        total += n
        print(f"  {split}: {n} 张")

    print("-" * 50)
    print(f"完成，共 {total} 张图片")


if __name__ == "__main__":
    main()

