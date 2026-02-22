"""
LPRNet 测试脚本：整板准确率、字符级准确率、按长度统计。
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

import torch
from torch.amp import autocast
from tqdm import tqdm

from model import build_lprnet
from utils.data_loader import get_dataloader
from utils.decoder import CTCDecoder, decode_labels

DEFAULT_DATA_ROOT = "/root/autodl-tmp/license_plate_lprnet/datasets/CCPD_LPRNet"
DEFAULT_CHARS_FILE = "characters_list.txt"
DEFAULT_WEIGHTS = "weights/best.pt"
DEFAULT_OUTPUT_DIR = "runs/test"
DEFAULT_BATCH_SIZE = 512
DEFAULT_WORKERS = 8
DEFAULT_DROPOUT = 0.25


def char_accuracy(preds: List[str], trues: List[str]) -> float:
    """字符级准确率：逐字符对齐比较，长度不一致部分算错。"""
    total = correct = 0
    for p, t in zip(preds, trues):
        min_len = min(len(p), len(t))
        correct += sum(p[i] == t[i] for i in range(min_len))
        total += max(len(p), len(t))
    return correct / total if total > 0 else 0.0


def _load_weights(model: torch.nn.Module, path: Path, device: torch.device) -> Tuple[object, object, Set[str]]:
    """加载权重，返回 (saved_acc, saved_epoch)。"""
    if not path.exists():
        raise FileNotFoundError(f"权重不存在: {path}")

    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    saved_acc = ckpt.get("val_acc", "N/A") if isinstance(ckpt, dict) else "N/A"
    saved_epoch = ckpt.get("epoch", "N/A") if isinstance(ckpt, dict) else "N/A"

    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in model_state and v.shape == model_state[k].shape}
    model_state.update(filtered)
    model.load_state_dict(model_state)

    skipped = set(state.keys()) - set(filtered.keys())
    return saved_acc, saved_epoch, skipped


def run(
    data_root: Path,
    weights_path: Path,
    output_dir: Path,
    chars_file: str = DEFAULT_CHARS_FILE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_WORKERS,
    dropout_rate: float = DEFAULT_DROPOUT,
    device: Optional[str] = None,
    save_details: bool = True,
) -> Tuple[float, float]:
    """执行测试，返回 (plate_acc, char_acc)。"""
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    chars_path = data_root / chars_file
    chars_list = chars_path.read_text(encoding="utf-8").strip().split()
    num_classes = len(chars_list) + 1
    blank_idx = num_classes - 1
    print(f"字符集: {len(chars_list)} + blank = {num_classes} 类")

    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_lprnet(
        class_num=num_classes,
        dropout_rate=dropout_rate,
        phase="test",
    ).to(device)

    saved_acc, saved_epoch, skipped = _load_weights(model, weights_path, device)
    print(f"权重加载: {weights_path.name} (epoch {saved_epoch}, val_acc {saved_acc})")
    if skipped:
        print(f"  跳过层: {skipped}")

    model.eval()

    decoder = CTCDecoder(chars_list, blank_idx, mode="greedy")
    test_loader = get_dataloader(
        str(data_root),
        split="test",
        batch_size=batch_size,
        num_workers=num_workers,
        chars_file=chars_file,
    )
    print(f"测试集: {len(test_loader.dataset)} 张, {len(test_loader)} batch")

    all_preds: List[str] = []
    all_trues: List[str] = []
    t0 = time.time()

    with torch.no_grad():
        for imgs, labels, label_lengths in tqdm(test_loader, desc="测试"):
            imgs = imgs.to(device, non_blocking=True)
            with autocast("cuda"):
                logits = model(imgs)
            preds = decoder.decode(logits)
            trues = decode_labels(labels, label_lengths, chars_list)
            all_preds.extend(preds)
            all_trues.extend(trues)

    elapsed = time.time() - t0
    total = len(all_trues)
    plate_correct = sum(p == t for p, t in zip(all_preds, all_trues))
    plate_acc = plate_correct / total if total > 0 else 0.0
    char_acc = char_accuracy(all_preds, all_trues)

    length_stats: dict[int, dict] = {}
    for p, t in zip(all_preds, all_trues):
        llen = len(t)
        if llen not in length_stats:
            length_stats[llen] = {"total": 0, "correct": 0}
        length_stats[llen]["total"] += 1
        length_stats[llen]["correct"] += int(p == t)

    print("\n" + "=" * 50)
    print("测试结果")
    print("=" * 50)
    print(f"  样本数   : {total:,}")
    print(f"  耗时     : {elapsed:.2f}s  ({total/elapsed:.0f} 张/s)")
    print(f"  整板准确率: {plate_acc:.4f}  ({plate_correct:,}/{total:,})")
    print(f"  字符准确率: {char_acc:.4f}")
    print("-" * 50)
    for llen in sorted(length_stats.keys()):
        st = length_stats[llen]
        acc = st["correct"] / st["total"]
        print(f"  长度 {llen}: {acc:.4f}  ({st['correct']}/{st['total']})")
    print("=" * 50)

    summary = {
        "weights": str(weights_path),
        "total_samples": total,
        "plate_accuracy": round(plate_acc, 6),
        "char_accuracy": round(char_acc, 6),
        "correct_count": plate_correct,
        "elapsed_s": round(elapsed, 2),
        "throughput_img_s": round(total / elapsed, 1),
        "saved_val_acc": saved_acc,
        "saved_epoch": saved_epoch,
        "length_stats": {
            str(k): {"acc": round(v["correct"] / v["total"], 6), "correct": v["correct"], "total": v["total"]}
            for k, v in length_stats.items()
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n汇总: {output_dir}/summary.json")

    if save_details:
        details_path = output_dir / "details.csv"
        with details_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["index", "true", "pred", "correct"])
            for i, (t, p) in enumerate(zip(all_trues, all_preds)):
                w.writerow([i, t, p, int(p == t)])
        print(f"详情: {details_path}")

    return plate_acc, char_acc


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="LPRNet 测试")
    parser.add_argument("--weights", "-w", type=Path, required=True, help="权重路径")
    parser.add_argument("--data-root", type=Path, default=root / DEFAULT_DATA_ROOT)
    parser.add_argument("--output", "-o", type=Path, default=root / DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chars-file", type=str, default=DEFAULT_CHARS_FILE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-details", action="store_true", help="不保存 details.csv")
    args = parser.parse_args()

    data_root = args.data_root if args.data_root.is_absolute() else root / args.data_root
    output_dir = args.output if args.output.is_absolute() else root / args.output

    run(
        data_root=data_root,
        weights_path=args.weights,
        output_dir=output_dir,
        chars_file=args.chars_file,
        batch_size=args.batch_size,
        num_workers=args.workers,
        dropout_rate=args.dropout,
        device=args.device,
        save_details=not args.no_details,
    )


if __name__ == "__main__":
    main()
