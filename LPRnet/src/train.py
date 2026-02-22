"""
LPRNet 训练脚本：CTC 损失、OneCycleLR、AMP、早停。
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from model import build_lprnet
from utils.data_loader import get_dataloader
from utils.decoder import CTCDecoder, decode_labels

DEFAULT_DATA_ROOT = "path/to/datasets/CCPD_LPRNet"  # 数据集根目录，需根据实际路径修改，示例：/root/autodl-tmp/license_plate_lprnet/datasets/CCPD_LPRNet
DEFAULT_CHARS_FILE = "characters_list.txt"         # 字符列表文件，决定输出类别
DEFAULT_EPOCHS = 150                               # 训练轮数
DEFAULT_BATCH_SIZE = 1024                          # 批大小（建议根据显存调整）
DEFAULT_LR = 9e-3                                  # 初始学习率
DEFAULT_WEIGHT_DECAY = 1e-4                        # 权重衰减，防止过拟合
DEFAULT_DROPOUT = 0.5                              # Dropout 比例，提高泛化能力
DEFAULT_PATIENCE = 20                              # 早停耐心，连续多少 epoch 无提升则停止训练
DEFAULT_GRAD_CLIP = 5.0                            # 梯度裁剪阈值，避免梯度爆炸
DEFAULT_PCT_START = 0.06                           # OneCycle 学习率 warmup 阶段的比例
DEFAULT_BEAM_WIDTH = 10                            # CTC 解码时 beam search 的宽度


class EarlyStopping:
    """早停：连续 patience 个 epoch 无提升则停止。"""

    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        self.min_delta = min_delta
        self.best_acc = 0.0
        self.counter = 0
        self.should_stop = False

    def step(self, val_acc: float) -> bool:
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.counter = 0
            return True
        self.counter += 1
        print(f"  早停计数: {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LPRNet 训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--chars-file", type=str, default=DEFAULT_CHARS_FILE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--pct-start", type=float, default=DEFAULT_PCT_START)
    parser.add_argument("--beam-width", type=int, default=DEFAULT_BEAM_WIDTH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--pretrain", type=str, default=None, help="预训练权重路径")
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--runs-dir", type=str, default="runs")
    return parser.parse_args()


def _make_run_dir(runs_root: Path) -> Path:
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _load_pretrain(model: nn.Module, path: Path, device: torch.device) -> None:
    if not path.exists():
        print(f"预训练路径不存在: {path}")
        return

    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in model_state and v.shape == model_state[k].shape}
    model_state.update(filtered)
    model.load_state_dict(model_state)
    print(f"预训练加载: {len(filtered)}/{len(state)} 层")
    skipped = set(state.keys()) - set(filtered.keys())
    if skipped:
        print(f"  跳过: {skipped}")


def train(args: argparse.Namespace) -> None:
    device = torch.device(
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    root = Path(__file__).resolve().parents[1]
    data_root = root / args.data_root if not Path(args.data_root).is_absolute() else Path(args.data_root)

    chars_path = data_root / args.chars_file
    chars_list = chars_path.read_text(encoding="utf-8").strip().split()
    num_classes = len(chars_list) + 1
    blank_idx = num_classes - 1
    print(f"字符集: {len(chars_list)} + blank = {num_classes} 类")

    train_decoder = CTCDecoder(chars_list, blank_idx, mode="greedy")
    val_decoder = CTCDecoder(chars_list, blank_idx, mode="beam", beam_width=args.beam_width)

    run_dir = _make_run_dir(root / args.runs_dir)
    print(f"运行日志: {run_dir}")

    cfg = {**vars(args), "num_classes": num_classes}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = run_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_acc", "lr", "epoch_time_s"])

    model = build_lprnet(
        class_num=num_classes,
        dropout_rate=args.dropout,
        phase="train",
    ).to(device)

    if args.pretrain:
        _load_pretrain(model, Path(args.pretrain), device)

    try:
        model = torch.compile(model)
        print("torch.compile 已启用")
    except Exception:
        print("torch.compile 不可用，跳过")

    train_loader = get_dataloader(
        str(data_root),
        split="train",
        batch_size=args.batch_size,
        num_workers=args.workers,
        chars_file=args.chars_file,
    )
    val_loader = get_dataloader(
        str(data_root),
        split="val",
        batch_size=args.batch_size,
        num_workers=args.workers,
        chars_file=args.chars_file,
    )

    criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=True,
    )
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=args.pct_start,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1e4,
    )
    scaler = GradScaler("cuda")
    early_stop = EarlyStopping(patience=args.patience)

    weights_dir = root / args.weights_dir
    weights_dir.mkdir(exist_ok=True)
    best_pt = weights_dir / "best.pt"

    print(f"batch={args.batch_size} | lr={args.lr} | dropout={args.dropout} | patience={args.patience}")

    best_val_acc = 0.0
    history = []
    total_start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        train_loss = train_correct = train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for imgs, labels, label_lengths in pbar:
            B = imgs.size(0)
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda"):
                logits = model(imgs)
                log_probs = torch.log_softmax(logits, dim=2).permute(1, 0, 2)
                input_lengths = torch.full((B,), logits.size(1), dtype=torch.long)
                loss = criterion(log_probs, labels, input_lengths, label_lengths)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()
            with torch.no_grad():
                preds = train_decoder.decode(logits.detach())
                trues = decode_labels(labels.cpu(), label_lengths, chars_list)
                train_correct += sum(p == t for p, t in zip(preds, trues))
                train_total += B

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{train_correct/train_total:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        avg_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total
        cur_lr = scheduler.get_last_lr()[0]

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for imgs, labels, label_lengths in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with autocast("cuda"):
                    logits = model(imgs)
                preds = val_decoder.decode(logits)
                trues = decode_labels(labels, label_lengths, chars_list)
                val_correct += sum(p == t for p, t in zip(preds, trues))
                val_total += len(preds)

        val_acc = val_correct / val_total if val_total > 0 else 0.0
        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
            f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | "
            f"LR: {cur_lr:.2e} | {epoch_time:.1f}s"
        )

        row = [epoch + 1, round(avg_loss, 6), round(train_acc, 6), round(val_acc, 6), round(cur_lr, 8), round(epoch_time, 2)]
        history.append(dict(zip(["epoch", "train_loss", "train_acc", "val_acc", "lr", "epoch_time_s"], row)))
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        improved = early_stop.step(val_acc)
        if improved:
            best_val_acc = val_acc
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "val_acc": val_acc},
                best_pt,
            )
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_acc": val_acc}, run_dir / "best.pt")
            print(f"  最佳模型已保存 (val_acc: {val_acc:.4f})")

        if early_stop.should_stop:
            print(f"\n早停，连续 {args.patience} epoch 无提升")
            break

    total_time = time.time() - total_start
    summary = {
        "best_val_acc": round(best_val_acc, 6),
        "total_epochs": len(history),
        "total_time_s": round(total_time, 1),
        "total_time_min": round(total_time / 60, 2),
        "cfg": vars(args),
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n训练完成 | 最佳 val_acc: {best_val_acc:.4f} | 耗时: {total_time/60:.1f} min")
    print(f"日志: {run_dir}")


if __name__ == "__main__":
    train(parse_args())
