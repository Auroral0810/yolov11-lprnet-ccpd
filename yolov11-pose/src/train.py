#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11-Pose 车牌检测 + 关键点训练。

支持 --fraction 控制训练集使用比例。
"""

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

# 路径默认值
DEFAULT_DATA = "configs/data.yaml"
DEFAULT_PRETRAINED = "weights/yolo11s-pose.pt"
DEFAULT_PROJECT = "runs/pose"
DEFAULT_NAME = "license_plate_pose"

# 训练默认值
DEFAULT_EPOCHS = 30
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 64
DEFAULT_FRACTION = 0.7
DEFAULT_LR0 = 0.003
DEFAULT_LRF = 0.01
DEFAULT_WARMUP_EPOCHS = 3.0
DEFAULT_WEIGHT_DECAY = 0.0005
DEFAULT_PATIENCE = 5
DEFAULT_WORKERS = 8
DEFAULT_CACHE = "false"

# 损失权重
POSE_WEIGHT = 12.0
BOX_WEIGHT = 7.5
CLS_WEIGHT = 0.5
DFL_WEIGHT = 1.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv11-Pose 车牌训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--data", type=str, default=DEFAULT_DATA)
    parser.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED)
    parser.add_argument("--project", type=str, default=DEFAULT_PROJECT)
    parser.add_argument("--name", type=str, default=DEFAULT_NAME)
    parser.add_argument(
        "--fraction", type=float, default=DEFAULT_FRACTION,
        help="训练集使用比例 (0.1~1.0)",
    )
    parser.add_argument("--lr0", type=float, default=DEFAULT_LR0)
    parser.add_argument("--lrf", type=float, default=DEFAULT_LRF)
    parser.add_argument("--warmup_epochs", type=float, default=DEFAULT_WARMUP_EPOCHS)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--cache", type=str, default=DEFAULT_CACHE,
        choices=["ram", "disk", "false"],
    )
    return parser.parse_args()


def get_device() -> str:
    if torch.cuda.is_available():
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        return "0"
    return "cpu"


def train(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    data_yaml = (root / args.data).resolve()
    pretrained = (root / args.pretrained).resolve()
    project_dir = (root / args.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if args.device else get_device()

    if not (0.0 < args.fraction <= 1.0):
        raise ValueError("fraction 必须在 (0,1] 范围内")

    print("=" * 60)
    print("训练参数：")
    print(f"  epochs   : {args.epochs}")
    print(f"  imgsz    : {args.imgsz}")
    print(f"  batch    : {args.batch}")
    print(f"  fraction : {args.fraction:.2%} (训练集)")
    print(f"  device   : {device}")
    print("=" * 60)

    model = YOLO(str(pretrained), task="pose")
    cache_val = False if args.cache == "false" else args.cache

    model.train(
        task="pose",
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(project_dir),
        name=args.name,
        fraction=args.fraction,

        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,

        pose=POSE_WEIGHT,
        box=BOX_WEIGHT,
        cls=CLS_WEIGHT,
        dfl=DFL_WEIGHT,

        workers=args.workers,
        cache=cache_val,
        amp=True,
        patience=args.patience,
        save_period=10,
        plots=True,
        val=True,
        exist_ok=True,
    )

    print("\n训练完成")
    print(f"权重路径: {project_dir / args.name / 'weights/best.pt'}")

    if torch.cuda.is_available():
        used = torch.cuda.max_memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"峰值显存: {used:.1f}/{total:.1f} GB")


if __name__ == "__main__":
    train(parse_args())
