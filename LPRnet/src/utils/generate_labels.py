"""
从 CCPD 矫正图像文件名中解析车牌号码，生成 LPRNet 标签文件。

输入：CCPD_LPRNet/images/{train,val,test}/ 下的 .jpg（文件名含车牌编码）
输出：CCPD_LPRNet/labels/{train,val,test}/xxx.txt（内容：皖AY339S）
      CCPD_LPRNet/characters_list.txt（空格分隔字符集）

支持 7 位普通车牌、8 位新能源车牌。解析失败的图片可配置删除。
"""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

DEFAULT_LPR_ROOT = "/root/autodl-tmp/license_plate_lprnet/datasets/CCPD_LPRNet"
DEFAULT_VIS_DIR = "/root/autodl-tmp/license_plate/static/label_vis"
SPLITS = ["train", "val", "test"]
VIS_SAMPLE_COUNT = 10
CHARS_FILE = "characters_list.txt"

# CCPD 文件名编码：省份 + 地市/字母/数字
PROVINCE_CHARS = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "西", "陕", "甘", "青", "宁", "新",
]
ALPHABET_CHARS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5",
    "6", "7", "8", "9",
]


def parse_plate_from_filename(filename: str) -> Optional[str]:
    """从 CCPD 风格文件名解析车牌号码。支持 7 位 / 8 位。失败返回 None。"""
    try:
        base = filename.rsplit(".", 1)[0]
        parts = base.split("-")
        if len(parts) < 4:
            return None

        plate_code = None
        for part in reversed(parts):
            sub = part.split("_")
            if len(sub) in (7, 8) and all(x.isdigit() for x in sub):
                plate_code = [int(x) for x in sub]
                break

        if plate_code is None:
            return None

        province_idx = plate_code[0]
        if not (0 <= province_idx < len(PROVINCE_CHARS)):
            return None
        province = PROVINCE_CHARS[province_idx]

        chars = []
        for code in plate_code[1:]:
            if not (0 <= code < len(ALPHABET_CHARS)):
                return None
            chars.append(ALPHABET_CHARS[code])

        return province + "".join(chars)
    except Exception:
        return None


def write_characters_list(lpr_root: Path) -> int:
    """生成 characters_list.txt，返回字符数。"""
    chars = PROVINCE_CHARS + ALPHABET_CHARS
    unique = sorted(set(chars))
    path = lpr_root / CHARS_FILE
    path.write_text(" ".join(unique) + "\n", encoding="utf-8")
    return len(unique)


def visualize_samples(
    split: str,
    samples: List[Tuple[Path, str]],
    vis_dir: Path,
) -> None:
    """保存样本可视化（图片 + 标签）。"""
    if not samples:
        return

    n = len(samples)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n))
    if n == 1:
        axes = [axes]

    for i, (img_path, plate) in enumerate(samples):
        img = cv2.imread(str(img_path))
        if img is None:
            axes[i].text(0.5, 0.5, "无法读取", ha="center", va="center")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img_rgb)
        font = "SimHei" if any("\u4e00" <= c <= "\u9fff" for c in plate) else "DejaVu Sans"
        axes[i].set_title(plate, fontsize=14, fontfamily=font)
        axes[i].axis("off")

    plt.suptitle(f"{split.capitalize()} - Random Samples with Labels", fontsize=16, y=1.02)
    plt.tight_layout()
    save_path = vis_dir / f"vis_{split}.jpg"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  已保存可视化: {save_path}")


def run(
    lpr_root: Path,
    vis_dir: Optional[Path] = None,
    clear_labels: bool = True,
    delete_failed: bool = True,
    do_visualize: bool = True,
    vis_count: int = VIS_SAMPLE_COUNT,
    seed: Optional[int] = None,
) -> Dict[str, int]:
    """执行标签生成流程，返回各 split 有效数量。"""
    if seed is not None:
        random.seed(seed)

    stats = {s: 0 for s in SPLITS}
    failed_names: List[str] = []
    failed_paths: List[Path] = []
    vis_samples: Dict[str, List[Tuple[Path, str]]] = {s: [] for s in SPLITS}

    if clear_labels:
        deleted = 0
        for split in SPLITS:
            label_dir = lpr_root / "labels" / split
            if label_dir.exists():
                for p in label_dir.glob("*.txt"):
                    p.unlink()
                    deleted += 1
        print(f"已清除旧标签: {deleted} 个")

    for split in SPLITS:
        img_dir = lpr_root / "images" / split
        label_dir = lpr_root / "labels" / split
        label_dir.mkdir(parents=True, exist_ok=True)

        if not img_dir.is_dir():
            print(f"[SKIP] {img_dir} 不存在")
            continue

        jpg_files = list(img_dir.glob("*.jpg"))
        print(f"{split}: {len(jpg_files)} 张")
        random.shuffle(jpg_files)

        valid = 0
        for p in tqdm(jpg_files, desc=split):
            plate = parse_plate_from_filename(p.name)
            if plate is None:
                if len(failed_names) < 5:
                    failed_names.append(p.name)
                failed_paths.append(p)
                continue

            (label_dir / f"{p.stem}.txt").write_text(plate + "\n", encoding="utf-8")
            valid += 1
            if len(vis_samples[split]) < vis_count:
                vis_samples[split].append((p, plate))

        stats[split] = valid
        pct = valid / len(jpg_files) * 100 if jpg_files else 0
        print(f"  {split} 有效: {valid:,} / {len(jpg_files):,} ({pct:.1f}%)")

    if delete_failed and failed_paths:
        deleted = 0
        for p in failed_paths:
            try:
                p.unlink()
                deleted += 1
            except OSError as e:
                print(f"删除失败 {p.name}: {e}")
        print(f"已删除无效图片: {deleted} 张")

    if do_visualize and vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            visualize_samples(split, vis_samples[split], vis_dir)

    n_chars = write_characters_list(lpr_root)
    print(f"已生成 {CHARS_FILE}: {n_chars} 个字符")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="CCPD 矫正图 → LPRNet 标签生成"
    )
    parser.add_argument(
        "--lpr-root",
        type=Path,
        default=DEFAULT_LPR_ROOT,
        help="LPRNet 数据集根目录",
    )
    parser.add_argument(
        "--vis-dir",
        type=Path,
        default=None,
        help="可视化保存目录（不指定则用默认路径）",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="不清除旧标签",
    )
    parser.add_argument(
        "--no-delete-failed",
        action="store_true",
        help="不删除解析失败的图片",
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
        help="每 split 可视化样本数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子",
    )
    args = parser.parse_args()

    vis_dir = None
    if not args.no_vis:
        vis_dir = args.vis_dir or Path(DEFAULT_VIS_DIR)

    stats = run(
        args.lpr_root,
        vis_dir=vis_dir,
        clear_labels=not args.no_clear,
        delete_failed=not args.no_delete_failed,
        do_visualize=not args.no_vis,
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


