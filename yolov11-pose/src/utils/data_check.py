"""
数据集检查与清理：images/labels 对应检查、MD5 去重、删除无标签图片。

目录结构: base_dir/{train,val,test}/images, base_dir/{train,val,test}/labels,示例：/root/autodl-tmp/license_plate/datasets/CCPD/train/images, /root/autodl-tmp/license_plate/datasets/CCPD/train/labels
"""

import argparse
import hashlib
from pathlib import Path
from typing import Set, Tuple

from tqdm import tqdm

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LABEL_EXT = ".txt"
MISSING_LABELS_FILE = "missing_labels.txt"
MISSING_IMAGES_FILE = "missing_images.txt"
DEFAULT_BASE_DIR = "path/to/datasets/CCPD" # 示例："/root/autodl-tmp/license_plate/datasets/CCPD"
DEFAULT_SPLITS = ["train", "val", "test"]


def file_md5(path: Path) -> str:
    """计算文件 MD5 十六进制字符串。"""
    return hashlib.md5(path.read_bytes()).hexdigest()


def _collect_stem_names(dir_path: Path, suffixes: tuple) -> Set[str]:
    """收集目录下文件名（去掉后缀）的集合。"""
    if not dir_path.exists():
        return set()
    return {
        f.stem for f in dir_path.iterdir()
        if f.suffix.lower() in suffixes
    }


def check_split(split_path: Path) -> Tuple[int, int, int, int]:
    """检查 images 与 labels 是否一一对应，不匹配时写入 missing_*.txt。

    Returns:
        (image_count, label_count, missing_labels_count, missing_images_count)
    """
    images_dir = split_path / "images"
    labels_dir = split_path / "labels"

    if not images_dir.exists():
        print(f"[SKIP] 无 images 目录: {images_dir}")
        return 0, 0, 0, 0
    if not labels_dir.exists():
        print(f"[SKIP] 无 labels 目录: {labels_dir}")
        return 0, 0, 0, 0

    image_stems = _collect_stem_names(images_dir, IMAGE_EXTS)
    label_stems = _collect_stem_names(labels_dir, (LABEL_EXT,))

    no_label = image_stems - label_stems
    no_image = label_stems - image_stems

    print(f"  图片: {len(image_stems)}, 标签: {len(label_stems)}")
    print(f"  无标签图片: {len(no_label)}, 无图片标签: {len(no_image)}")

    if no_label or no_image:
        (split_path / MISSING_LABELS_FILE).write_text(
            "\n".join(sorted(no_label)) + ("\n" if no_label else ""),
            encoding="utf-8",
        )
        (split_path / MISSING_IMAGES_FILE).write_text(
            "\n".join(sorted(no_image)) + ("\n" if no_image else ""),
            encoding="utf-8",
        )
        print("  已写入 missing_labels.txt, missing_images.txt")
    else:
        print("  images 与 labels 一一对应")

    return len(image_stems), len(label_stems), len(no_label), len(no_image)


def deduplicate_by_md5(split_path: Path) -> int:
    """按 MD5 去重图片，并删除对应标签。返回删除的重复数量。"""
    images_dir = split_path / "images"
    labels_dir = split_path / "labels"

    if not images_dir.exists():
        print(f"[SKIP] 无 images 目录: {images_dir}")
        return 0

    seen: dict[str, str] = {}
    removed = 0

    image_files = [
        f for f in images_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTS
    ]

    for img_path in tqdm(image_files, desc="MD5 去重"):
        try:
            h = file_md5(img_path)
            if h in seen:
                img_path.unlink()
                label_path = labels_dir / f"{img_path.stem}{LABEL_EXT}"
                if label_path.exists():
                    label_path.unlink()
                removed += 1
            else:
                seen[h] = img_path.name
        except OSError as e:
            print(f"  处理失败 {img_path.name}: {e}")

    if removed:
        print(f"  删除重复: {removed} 个")
    return removed


def remove_images_without_labels(split_path: Path) -> int:
    """根据 missing_labels.txt 删除无标签图片。返回删除数量。"""
    images_dir = split_path / "images"
    missing_file = split_path / MISSING_LABELS_FILE

    if not missing_file.exists():
        print(f"[SKIP] 无 {MISSING_LABELS_FILE}")
        return 0

    names = [line.strip() for line in missing_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    removed = 0

    for name in names:
        for ext in IMAGE_EXTS:
            p = images_dir / f"{name}{ext}"
            if p.exists():
                try:
                    p.unlink()
                    removed += 1
                except OSError as e:
                    print(f"  删除失败 {p}: {e}")
                break
        else:
            print(f"  未找到图片: {name}")

    if removed:
        print(f"  已删除无标签图片: {removed} 个")
    return removed


def run_pipeline(base_dir: Path, splits: list[str]) -> None:
    """完整流程：MD5 去重 → 检查对应 → 删除无标签图片。"""
    print("CCPD 数据检查与清理")
    print("-" * 50)

    for split in splits:
        split_path = base_dir / split
        if not split_path.is_dir():
            print(f"[SKIP] 无目录: {split_path}")
            continue

        print(f"\n[{split}]")
        deduplicate_by_md5(split_path)
        check_split(split_path)
        remove_images_without_labels(split_path)

    print("-" * 50)
    print("完成")


def main():
    parser = argparse.ArgumentParser(
        description="数据集检查与清理：对应检查、MD5 去重、删除无标签图片"
    )
    parser.add_argument(
        "--base-dir", "-b",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="数据集根目录",
    )
    parser.add_argument(
        "--splits", "-s",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="要处理的 split 列表",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="仅检查对应并生成 missing_*.txt",
    )
    parser.add_argument(
        "--dedup-only",
        action="store_true",
        help="仅执行 MD5 去重",
    )
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="仅根据 missing_labels.txt 删除无标签图片",
    )
    args = parser.parse_args()

    base = Path(args.base_dir)
    if not base.is_dir():
        print(f"目录不存在: {base}")
        return

    if args.check_only:
        for split in args.splits:
            split_path = base / split
            if split_path.is_dir():
                print(f"\n[{split}]")
                check_split(split_path)
        return

    if args.dedup_only:
        for split in args.splits:
            split_path = base / split
            if split_path.is_dir():
                print(f"\n[{split}]")
                deduplicate_by_md5(split_path)
        return

    if args.clean_only:
        for split in args.splits:
            split_path = base / split
            if split_path.is_dir():
                print(f"\n[{split}]")
                remove_images_without_labels(split_path)
        return

    run_pipeline(base, args.splits)


if __name__ == "__main__":
    main()
