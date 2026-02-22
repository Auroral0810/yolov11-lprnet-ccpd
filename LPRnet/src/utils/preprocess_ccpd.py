"""
CCPD → LPRNet 数据预处理：透视矫正生成 94×24 车牌图像。

从 YOLO-Pose 格式的 CCPD 数据（images + labels）中，读取四角点标注，
对原图进行透视变换，输出 LPRNet 所需的 94×24 矫正车牌图像。

输入：CCPD 数据集根目录（含 train/val/test/images、labels）
输出：LPRNet 数据集根目录（含 images/{train,val,test}）
功能：限制各 split 处理数量、随机抽样、前 N 张可视化
"""

import argparse
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# 默认路径（可通过 CLI 覆盖）
DEFAULT_YOLO_ROOT = "path/to/datasets/CCPD" # 示例："/root/autodl-tmp/license_plate/datasets/CCPD"
DEFAULT_LPR_ROOT = "path/to/datasets/CCPD_LPRNet" # 示例："/root/autodl-tmp/license_plate_lprnet/datasets/CCPD_LPRNet"
DEFAULT_VIS_DIR = "path/to/static/preprocess_vis" # 示例："/root/autodl-tmp/license_plate/static/preprocess_vis"

# 输出尺寸（LPRNet 标准输入）
TARGET_WIDTH = 94
TARGET_HEIGHT = 24
UPSCALE = 3
JPEG_QUALITY = 95

# 各 split 最大处理数量
DEFAULT_MAX_TRAIN = 80000
DEFAULT_MAX_VAL = 10000
DEFAULT_MAX_TEST = 20000
SPLITS = ["train", "val", "test"]
VIS_SAMPLE_COUNT = 10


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


def process_one_image(
    img_path: Path,
    label_path: Path,
    output_path: Path,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    upscale: int = UPSCALE,
) -> Tuple[bool, Optional[str]]:
    """处理单张图片：透视矫正 + 增强，保存为 94×24。成功返回 (True, None)，失败返回 (False, 错误信息)。"""
    if not img_path.is_file() or not label_path.is_file():
        return False, "文件不存在"

    img_orig = cv2.imread(str(img_path))
    if img_orig is None:
        return False, "无法读取图像"

    h, w = img_orig.shape[:2]
    img_up = cv2.resize(
        img_orig,
        (w * upscale, h * upscale),
        interpolation=cv2.INTER_LANCZOS4,
    )
    h_up, w_up = img_up.shape[:2]

    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return False, "label 文件为空"

    values = list(map(float, lines[0].split()))
    if len(values) < 5 + 4 * 3:
        return False, "标注格式不正确"

    kpts = values[5:]
    src_pts_raw = []
    for i in range(0, 12, 3):
        x_norm, y_norm, vis = kpts[i], kpts[i + 1], kpts[i + 2]
        if vis > 0:
            src_pts_raw.append([x_norm * w_up, y_norm * h_up])

    if len(src_pts_raw) != 4:
        return False, f"只有 {len(src_pts_raw)} 个可见关键点"

    src_pts = np.float32(src_pts_raw)
    tw = target_w * upscale
    th = target_h * upscale
    dst_pts = np.float32([
        [0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1],
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_up = cv2.warpPerspective(
        img_up, M, (tw, th),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )

    enhanced = enhance_plate(warped_up)
    rectified = cv2.resize(
        enhanced, (target_w, target_h),
        interpolation=cv2.INTER_AREA,
    )

    if not cv2.imwrite(str(output_path), rectified, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        return False, "保存失败"

    return True, None


def visualize_samples(
    split: str,
    samples: List[Tuple[Path, Path]],
    vis_dir: Path,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> None:
    """生成原图 vs 矫正图对比可视化。"""
    if not samples:
        return

    n = len(samples)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.5 * n))
    if n == 1:
        axes = [axes]

    for i, (orig_p, rect_p) in enumerate(samples):
        orig = cv2.imread(str(orig_p))
        rect = cv2.imread(str(rect_p))
        if orig is None or rect is None:
            axes[i][0].text(0.5, 0.5, "读取失败", ha="center", va="center")
            axes[i][1].text(0.5, 0.5, "读取失败", ha="center", va="center")
            continue
        orig_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        rect_rgb = cv2.cvtColor(rect, cv2.COLOR_BGR2RGB)
        axes[i][0].imshow(orig_rgb)
        axes[i][0].set_title(f"Original\n{orig_p.name[:25]}...", fontsize=10)
        axes[i][0].axis("off")
        axes[i][1].imshow(rect_rgb)
        axes[i][1].set_title(f"Rectified ({target_w}×{target_h})", fontsize=10)
        axes[i][1].axis("off")

    plt.suptitle(f"{split} - First {n} Successful Rectifications", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    vis_path = vis_dir / f"vis_{split}_first{n}.jpg"
    plt.savefig(vis_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已生成可视化: {vis_path}")


def run(
    yolo_root: Path,
    lpr_root: Path,
    max_per_split: dict[str, int],
    vis_dir: Optional[Path] = None,
    vis_count: int = VIS_SAMPLE_COUNT,
    seed: Optional[int] = None,
) -> dict[str, int]:
    """执行预处理流程，返回各 split 成功数量。"""
    if seed is not None:
        random.seed(seed)

    stats = {s: 0 for s in SPLITS}
    vis_dir = vis_dir or Path(DEFAULT_VIS_DIR)
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        print(f"\n处理 {split}...")
        img_dir = yolo_root / split / "images"
        label_dir = yolo_root / split / "labels"
        out_dir = lpr_root / "images" / split
        out_dir.mkdir(parents=True, exist_ok=True)

        if not img_dir.exists():
            print(f"  跳过: {img_dir} 不存在")
            continue

        image_files = sorted(img_dir.glob("*.jpg"))
        random.shuffle(image_files)
        max_count = max_per_split.get(split, len(image_files))
        image_files = image_files[:max_count]

        vis_samples: List[Tuple[Path, Path]] = []
        processed = 0

        for img_path in tqdm(image_files, desc=split, unit="img"):
            label_path = label_dir / f"{img_path.stem}.txt"
            out_path = out_dir / img_path.name

            success, _ = process_one_image(img_path, label_path, out_path)

            if success:
                processed += 1
                stats[split] += 1
                if len(vis_samples) < vis_count:
                    vis_samples.append((img_path, out_path))

        if vis_dir and vis_samples:
            visualize_samples(split, vis_samples, vis_dir)

        print(f"  {split}: {processed} 张")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="CCPD → LPRNet 预处理：透视矫正生成 94×24 车牌图"
    )
    parser.add_argument(
        "--yolo-root",
        type=Path,
        default=DEFAULT_YOLO_ROOT,
        help="CCPD 数据集根目录",
    )
    parser.add_argument(
        "--lpr-root",
        type=Path,
        default=DEFAULT_LPR_ROOT,
        help="LPRNet 输出根目录",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=DEFAULT_MAX_TRAIN,
        help="train 最大处理数量",
    )
    parser.add_argument(
        "--max-val",
        type=int,
        default=DEFAULT_MAX_VAL,
        help="val 最大处理数量",
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=DEFAULT_MAX_TEST,
        help="test 最大处理数量",
    )
    parser.add_argument(
        "--vis-dir",
        type=Path,
        default=None,
        help="可视化保存目录（不指定则用默认路径）",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="不生成可视化",
    )
    parser.add_argument(
        "--vis-count",
        type=int,
        default=VIS_SAMPLE_COUNT,
        help="每个 split 可视化样本数量",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子",
    )
    args = parser.parse_args()

    if not args.yolo_root.is_dir():
        print(f"输入目录不存在: {args.yolo_root}")
        return

    max_per_split = {
        "train": args.max_train,
        "val": args.max_val,
        "test": args.max_test,
    }
    vis_dir = None if args.no_vis else (args.vis_dir or Path(DEFAULT_VIS_DIR))

    stats = run(
        args.yolo_root,
        args.lpr_root,
        max_per_split,
        vis_dir=vis_dir,
        vis_count=args.vis_count,
        seed=args.seed,
    )

    print("\n" + "=" * 60)
    print("统计:")
    for s in SPLITS:
        print(f"  {s:6}: {stats[s]:>8,} 张")
    print(f"  总计 : {sum(stats.values()):>8,} 张")
    print("=" * 60)


if __name__ == "__main__":
    main()
