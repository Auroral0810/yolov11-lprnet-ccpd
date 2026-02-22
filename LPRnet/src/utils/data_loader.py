"""
LPRNet 数据加载：94×24 车牌图像 + 字符序列标签。

目录结构: root/images/{train,val,test}/*.jpg, root/labels/{train,val,test}/*.txt
字符集: root/characters_list.txt（空格分隔）
"""

import random
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import torch
import torchvision.transforms.functional as TF
from PIL import ImageFilter
from torch.utils.data import DataLoader, Dataset


DEFAULT_CHARS_FILE = "characters_list.txt"
IMAGE_SHAPE = (3, 24, 94)  # C, H, W
JITTER_PROB = 0.3
GAUSSIAN_BLUR_RADIUS = 1


class LPRDataset(Dataset):
    """LPRNet 数据集：94×24 图像 + 序列标签（用于 CTC）。"""

    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        chars_file: str = DEFAULT_CHARS_FILE,
    ):
        self.root = Path(root_dir)
        self.split = split
        self.img_dir = self.root / "images" / split
        self.label_dir = self.root / "labels" / split

        self.images = sorted([
            p for p in self.img_dir.glob("*.jpg")
            if p.is_file()
        ])
        print(f"[{split}] {len(self.images)} 张图像")

        chars = (self.root / chars_file).read_text(encoding="utf-8").strip().split()
        self.chars = chars
        self.char2idx = {c: i for i, c in enumerate(chars)}
        self.blank_idx = len(chars)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path = self.images[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                raise ValueError("无法读取")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.split == "train":
                img = TF.to_pil_image(img)
                img = TF.color_jitter(
                    img,
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.2,
                    hue=0.05,
                )
                if random.random() < JITTER_PROB:
                    img = img.filter(ImageFilter.GaussianBlur(radius=GAUSSIAN_BLUR_RADIUS))
                img = TF.to_tensor(img)
            else:
                img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        except Exception as e:
            print(f"图像失败: {img_path}, {e}")
            img = torch.zeros(*IMAGE_SHAPE)

        try:
            label_str = label_path.read_text(encoding="utf-8").strip()
            label_idx = [
                self.char2idx[c] for c in label_str
                if c in self.char2idx
            ]
            if not label_idx:
                label_idx = [0]
                label_len = 1
            else:
                label_len = len(label_idx)
        except Exception as e:
            print(f"标签失败: {label_path}, {e}")
            label_idx = [0]
            label_len = 1

        return img, torch.tensor(label_idx, dtype=torch.long), label_len


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, int]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 batch 打包为 imgs, labels_flat, lengths。"""
    valid = [x for x in batch if x[0] is not None]
    if not valid:
        raise ValueError("批次全部无效")

    imgs, labels, lengths = zip(*valid)
    imgs = torch.stack(imgs, dim=0)
    labels_flat = torch.cat(labels) if labels else torch.tensor([], dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)

    if lengths.numel() != imgs.size(0):
        raise ValueError(
            f"collate_fn 维度不匹配: imgs batch={imgs.size(0)}, lengths={lengths.numel()}"
        )

    return imgs, labels_flat, lengths


def get_dataloader(
    root_dir: Union[str, Path],
    split: str = "train",
    batch_size: int = 128,
    num_workers: int = 4,
    chars_file: str = DEFAULT_CHARS_FILE,
) -> DataLoader:
    """创建 DataLoader。"""
    dataset = LPRDataset(root_dir, split, chars_file)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
