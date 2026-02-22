"""
LPRNet：车牌字符序列识别模型，多尺度特征融合 + CTC 输出。

输入：94×24 RGB 图像
输出：(B, T, C) logits，C = 字符数 + 1（blank）
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CLASS_NUM = 66 # 字符数 + 1（blank）
DEFAULT_DROPOUT = 0.25 # Dropout 比例，提高泛化能力
DEFAULT_LPR_MAX_LEN = 8 # 车牌最大长度

# backbone 中用于多尺度融合的层索引
FEATURE_INDICES = (2, 6, 10, 22)


class SmallBasicBlock(nn.Module):
    """轻量残差块：1×1 → 3×1 → 1×3 → 1×1，带残差连接。"""

    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        mid = ch_out // 4
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch_out, kernel_size=1),
        )
        self.shortcut = nn.Conv2d(ch_in, ch_out, kernel_size=1) if ch_in != ch_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class LPRNet(nn.Module):
    """LPRNet：多尺度特征融合，输出 CTC 序列。"""

    def __init__(
        self,
        class_num: int = DEFAULT_CLASS_NUM,
        dropout_rate: float = DEFAULT_DROPOUT,
        lpr_max_len: int = DEFAULT_LPR_MAX_LEN,
        phase: Literal["train", "test"] = "train",
    ):
        super().__init__()
        self.class_num = class_num

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            SmallBasicBlock(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            SmallBasicBlock(128, 384),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            SmallBasicBlock(384, 384),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(4, 2), stride=(4, 2)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(384, 384, kernel_size=(1, 4), stride=1, padding=(0, 0)),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Conv2d(384, class_num, kernel_size=(3, 1), stride=1, padding=(0, 0)),
            nn.BatchNorm2d(class_num),
            nn.ReLU(inplace=True),
        )
        self.container = nn.Conv2d(64 + 128 + 384 + class_num, class_num, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keep_features = []
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in FEATURE_INDICES:
                keep_features.append(x)

        global_context = [F.adaptive_avg_pool2d(f, (1, 23)) for f in keep_features]
        x = torch.cat(global_context, dim=1)
        x = self.container(x)
        logits = x.squeeze(2).permute(0, 2, 1)
        return logits


def build_lprnet(
    class_num: int = DEFAULT_CLASS_NUM,
    dropout_rate: float = DEFAULT_DROPOUT,
    lpr_max_len: int = DEFAULT_LPR_MAX_LEN,
    phase: Literal["train", "test"] = "train",
) -> LPRNet:
    """构建 LPRNet 并设置为 train/eval 模式。"""
    net = LPRNet(
        class_num=class_num,
        dropout_rate=dropout_rate,
        lpr_max_len=lpr_max_len,
        phase=phase,
    )
    return net.train() if phase == "train" else net.eval()
