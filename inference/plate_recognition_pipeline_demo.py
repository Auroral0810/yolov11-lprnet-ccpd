"""
车牌识别 Pipeline：YOLOv11-pose + LPRNet
流程：
1.yolo11-pose检测车牌框与四角点
2.根据角点裁剪车牌区域
3.对车牌区域进行投射变换
4.LPRNet识别
5.保存结果
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

import torch
import torch.nn as nn
import torch.nn.functional as F

# ──────────────────────────────────────────────────
# 字符集（65 类 + 1 blank = 66，blank_idx = 65）
# ──────────────────────────────────────────────────
CHARS = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','J','K',
    'L','M','N','P','Q','R','S','T','U','V',
    'W','X','Y','Z',
    '云','京','冀','吉','宁','川','新','晋','桂',
    '沪','津','浙','渝','湘','琼','甘','皖','粤',
    '苏','蒙','西','豫','贵','赣','辽','鄂','闽',
    '陕','青','鲁','黑',
]
NUM_CLASSES = len(CHARS) + 1   # 66（65 字符 + 1 blank）
BLANK_IDX   = NUM_CLASSES - 1  # 65

# ──────────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────────
CODE_ROOT        = Path(__file__).resolve().parent
YOLO_MODEL_PATH  = str(CODE_ROOT / 'yolov11-pose.pt')
LPR_MODEL_PATH   = str(CODE_ROOT / 'LPRnet.pt')

# 透视矫正输出尺寸 & 超分倍率
RECTIFY_W, RECTIFY_H = 440, 140
UPSCALE = 3

# LPRNet 输入尺寸（宽, 高）
LPR_INPUT_SIZE = (94, 24)


# ══════════════════════════════════════════════════
# LPRNet 模型定义
# ══════════════════════════════════════════════════

class SmallBasicBlock(nn.Module):
    """轻量残差块：1×1 → 3×1 → 1×3 → 1×1，带残差连接"""
    def __init__(self, ch_in, ch_out):
        super().__init__()
        mid = ch_out // 4
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch_out, 1),
        )
        self.shortcut = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        return self.block(x) + self.shortcut(x)


class LPRNet(nn.Module):
    """
    LPRNet：多尺度特征融合的车牌字符识别网络。
    从 backbone 中间层提取 4 路特征，自适应池化后拼接，
    再用 1×1 卷积映射到字符类别数，输出 CTC 序列。
    """
    def __init__(self, class_num=NUM_CLASSES, dropout_rate=0.25):
        super().__init__()
        self.backbone = nn.Sequential(
            # layer 0-2: 64 通道
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),                          # ← 特征分支 0
            nn.MaxPool2d(3, stride=1, padding=1),
            # layer 4-6: 128 通道
            SmallBasicBlock(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),                          # ← 特征分支 1
            nn.MaxPool2d(3, stride=2, padding=1),
            # layer 8-10: 384 通道
            SmallBasicBlock(128, 384),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),                          # ← 特征分支 2
            SmallBasicBlock(384, 384),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((4, 2), stride=(4, 2)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(384, 384, (1, 4)),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Conv2d(384, class_num, (3, 1)),
            nn.BatchNorm2d(class_num),
            nn.ReLU(inplace=True),                          # ← 特征分支 3 (layer 22)
        )
        # 拼接 4 路特征 → 映射到类别数
        # ⚠️ 必须用 nn.Sequential 包裹，保持 state dict 键名为
        # container.0.weight / container.0.bias，与训练时一致
        fuse_in = 64 + 128 + 384 + class_num
        self.container = nn.Sequential(
            nn.Conv2d(fuse_in, class_num, 1),
        )

    def forward(self, x):
        branch_layers = {2, 6, 10, 22}
        branches = []
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in branch_layers:
                branches.append(x)

        # 自适应平均池化到统一宽度，再拼接
        fused = torch.cat([F.adaptive_avg_pool2d(f, (1, 23)) for f in branches], dim=1)
        out = self.container(fused)              # (B, class_num, 1, 23)
        return out.squeeze(2).permute(0, 2, 1)  # (B, 23, class_num)


# ══════════════════════════════════════════════════
# 图像处理工具函数
# ══════════════════════════════════════════════════

def sort_corners(pts: np.ndarray) -> np.ndarray:
    """将 4 个角点排列为 [左上, 右上, 右下, 左下]"""
    pts = np.array(pts).reshape(4, 2).astype(np.float32)
    top, bottom = pts[np.argsort(pts[:, 1])][:2], pts[np.argsort(pts[:, 1])][2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.float32([tl, tr, br, bl])


def enhance_plate(img: np.ndarray) -> np.ndarray:
    """车牌增强：去噪 → CLAHE → 非锐化掩模"""
    denoised = cv2.fastNlMeansDenoisingColored(img, None, h=6, hColor=6,
                                               templateWindowSize=7, searchWindowSize=21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)


def rectify_plate(image: np.ndarray, src_pts: np.ndarray,
                  target_w=RECTIFY_W, target_h=RECTIFY_H,
                  upscale=UPSCALE, enhance=True) -> np.ndarray:
    """
    对车牌区域进行透视矫正。
    先超分放大原图，在高分辨率下透视变换，再缩回目标尺寸，减少插值损失。
    """
    src_pts = sort_corners(src_pts)
    h, w = image.shape[:2]

    # 放大原图 & 对应角点
    image_up = cv2.resize(image, (w * upscale, h * upscale), interpolation=cv2.INTER_LANCZOS4)
    src_up = src_pts * upscale

    tw, th = target_w * upscale, target_h * upscale
    dst = np.float32([[0, 0], [tw-1, 0], [tw-1, th-1], [0, th-1]])
    M = cv2.getPerspectiveTransform(src_up, dst)
    warped = cv2.warpPerspective(image_up, M, (tw, th),
                                 flags=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_REPLICATE)

    if enhance:
        warped = enhance_plate(warped)

    return cv2.resize(warped, (target_w, target_h), interpolation=cv2.INTER_AREA)


def preprocess_for_lprnet(img: np.ndarray,
                          input_size=LPR_INPUT_SIZE) -> torch.Tensor:
    """BGR 图像 → LPRNet 输入 Tensor [1, 3, H, W]，值域 [0, 1]"""
    img = cv2.resize(img, input_size).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)  # CHW → BCHW
    return tensor


# ══════════════════════════════════════════════════
# 模型加载
# ══════════════════════════════════════════════════

def load_yolo(model_path: str) -> YOLO:
    return YOLO(model_path)


def load_lprnet(model_path: str, device: torch.device) -> LPRNet:
    """加载 LPRNet 权重，兼容 torch.compile 的 _orig_mod. 前缀"""
    model = LPRNet(class_num=NUM_CLASSES).to(device).eval()

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt))
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    model_dict = model.state_dict()
    matched = {k: v for k, v in state.items()
               if k in model_dict and v.shape == model_dict[k].shape}
    model_dict.update(matched)
    model.load_state_dict(model_dict, strict=False)
    return model


# ══════════════════════════════════════════════════
# 推理函数
# ══════════════════════════════════════════════════

def detect_plate(yolo: YOLO, image: np.ndarray):
    """YOLOv11-pose 推理，返回 results[0]"""
    return yolo(image)[0]


def decode_ctc(logits: torch.Tensor) -> str:
    """CTC 贪心解码：去重 + 去 blank，返回车牌字符串"""
    pred = logits.argmax(dim=-1).cpu().numpy()  # [seq_len]
    text, last = [], -1
    for idx in pred:
        if idx != last and idx != BLANK_IDX:
            text.append(CHARS[idx])
        last = idx
    return ''.join(text)


def recognize_plate(lprnet: LPRNet, plate_img: np.ndarray,
                    device: torch.device) -> str:
    """对矫正后的车牌图像运行 LPRNet，返回识别字符串"""
    tensor = preprocess_for_lprnet(plate_img).to(device)
    with torch.no_grad():
        logits = lprnet(tensor)[0]  # (seq_len, class_num)
    return decode_ctc(logits)


# ══════════════════════════════════════════════════
# 保存 Pipeline 各阶段图片
# ══════════════════════════════════════════════════

def save_pipeline_images(
    image:      np.ndarray,
    results,
    records:    list[dict],
    output_dir: str,
    prefix:     str = "",
    quality:    int = 95,
) -> dict[str, list[str]]:
    """
    将 Pipeline 各阶段结果分别保存为独立图片。

    保存内容：
        {prefix}original.jpg          — 原始图像
        {prefix}yolo_annotated.jpg    — YOLO 检测标注图
        {prefix}cropped_{i:02d}.jpg   — 第 i 块车牌裁剪图（每块一张）
        {prefix}rectified_{i:02d}.jpg — 第 i 块车牌透视矫正图（每块一张）

    Args:
        image:      原始 BGR 图像（cv2.imread 结果）
        results:    YOLO 推理结果 results[0]
        records:    run_pipeline 返回的记录列表
        output_dir: 保存目录（不存在则自动创建）
        prefix:     文件名前缀，默认空字符串
        quality:    JPEG 质量，0–100

    Returns:
        dict，键为阶段名，值为该阶段所有已保存文件路径列表：
            {
                "original":  [str],
                "annotated": [str],
                "cropped":   [str, ...],
                "rectified": [str, ...],
            }
    """
    os.makedirs(output_dir, exist_ok=True)
    saved: dict[str, list[str]] = {
        "original":  [],
        "annotated": [],
        "cropped":   [],
        "rectified": [],
    }
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    # ── 1. 原始图像 ────────────────────────────────────
    p = os.path.join(output_dir, f"{prefix}original.jpg")
    cv2.imwrite(p, image, jpeg_params)
    saved["original"].append(p)
    print(f"[原图]    已保存: {p}")

    # ── 2. YOLO 标注图 ─────────────────────────────────
    CORNER_COLORS = [
        ( 50,  50, 220),   # TL - 红 (BGR)
        ( 30, 160,  30),   # TR - 绿
        (220,  80,  30),   # BR - 蓝
        (  0, 130, 200),   # BL - 橙
    ]
    CORNER_NAMES = ["TL", "TR", "BR", "BL"]

    annotated = image.copy()

    # 检测框（灰色细框）
    if results.boxes is not None and len(results.boxes):
        for box in results.boxes.xyxy:
            x1, y1, x2, y2 = box.cpu().numpy().astype(int)
            cv2.rectangle(annotated, (x1, y1), (x2, y2),
                          (80, 80, 80), 2, cv2.LINE_AA)

    # 关键点 + 四边形
    if results.keypoints is not None:
        for kpts in results.keypoints.xy:
            if kpts.shape[0] < 4:
                continue
            pts = kpts[:4].cpu().numpy().astype(int)
            cv2.polylines(annotated, [pts.reshape(-1, 1, 2)],
                          isClosed=True, color=(0, 120, 255),
                          thickness=2, lineType=cv2.LINE_AA)
            for pt, col, name in zip(pts, CORNER_COLORS, CORNER_NAMES):
                cv2.circle(annotated, tuple(pt), 5, col, -1, cv2.LINE_AA)
                cv2.circle(annotated, tuple(pt), 6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(annotated, name,
                            (int(pt[0]) + 6, int(pt[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            col, 1, cv2.LINE_AA)

    p = os.path.join(output_dir, f"{prefix}yolo_annotated.jpg")
    cv2.imwrite(p, annotated, jpeg_params)
    saved["annotated"].append(p)
    print(f"[标注图]  已保存: {p}")

    # ── 3. 裁剪图（每块车牌各一张）─────────────────────
    if results.keypoints is not None:
        for i, kpts in enumerate(results.keypoints.xy):
            if kpts.shape[0] < 4:
                continue
            pts = kpts[:4].cpu().numpy()
            h, w = image.shape[:2]
            pad = 10
            x1 = max(0, int(pts[:, 0].min()) - pad)
            y1 = max(0, int(pts[:, 1].min()) - pad)
            x2 = min(w, int(pts[:, 0].max()) + pad)
            y2 = min(h, int(pts[:, 1].max()) + pad)
            crop = image[y1:y2, x1:x2]

            p = os.path.join(output_dir, f"{prefix}cropped_{i:02d}.jpg")
            cv2.imwrite(p, crop, jpeg_params)
            saved["cropped"].append(p)
            print(f"[裁剪#{i}] 已保存: {p}")

    # ── 4. 透视矫正图（每块车牌各一张）─────────────────
    for i, rec in enumerate(records):
        p = os.path.join(output_dir, f"{prefix}rectified_{i:02d}.jpg")
        cv2.imwrite(p, rec["rectified_img"], jpeg_params)
        saved["rectified"].append(p)
        print(f"[矫正#{i}] 已保存: {p}  识别结果: {rec['plate_text']}")

    print(f"\n全部图片已保存至: {output_dir}")
    return saved

# ══════════════════════════════════════════════════
# 完整 Pipeline
# ══════════════════════════════════════════════════

def run_pipeline(image_path: str,
                 yolo_path: str = YOLO_MODEL_PATH,
                 lpr_path: str  = LPR_MODEL_PATH,
                 output_dir: str | None = None) -> list[dict]:
    """
    端到端车牌识别 Pipeline。

    Args:
        image_path: 输入图片路径
        yolo_path:  YOLOv11-pose 模型路径
        lpr_path:   LPRNet 模型路径
        output_dir: 若指定，将矫正后车牌保存至该目录

    Returns:
        list of dict，每个车牌一条记录：
            {
                "plate_text": str,         # 识别结果
                "rectified_img": np.ndarray,  # 矫正后车牌图像
                "saved_path": str | None,  # 保存路径（未指定则 None）
            }
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    yolo   = load_yolo(yolo_path)
    lprnet = load_lprnet(lpr_path, device)

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    # YOLO 检测
    results = detect_plate(yolo, image)

    if results.keypoints is None or len(results.keypoints.xy) == 0:
        print("未检测到车牌")
        return []

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    records = []
    for i, kpts in enumerate(results.keypoints.xy):
        if kpts.shape[0] < 4:
            continue

        # 透视矫正
        pts = kpts[:4].cpu().numpy()
        rectified = rectify_plate(image, pts)

        # 保存矫正图像（可选）
        saved_path = None
        if output_dir:
            saved_path = os.path.join(output_dir, f"plate_{i:03d}.jpg")
            cv2.imwrite(saved_path, rectified, [cv2.IMWRITE_JPEG_QUALITY, 100])

        # LPRNet 识别
        plate_text = recognize_plate(lprnet, rectified, device)

        records.append({
            "plate_text":    plate_text,
            "rectified_img": rectified,
            "saved_path":    saved_path,
        })

        print(f"[车牌 {i}] 识别结果: {plate_text}"
              + (f"  已保存: {saved_path}" if saved_path else ""))
    save_pipeline_images(image, results, records, output_dir)
    return records


# ══════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════

if __name__ == "__main__":
    # 输入图片路径,示例：/Users/code/datasets/final_dataset/test/images/03-104_60-198&411_424&546-440&563_222&492_193&406_411&477-0_0_25_25_13_30_27-60-34.jpg
    IMAGE_PATH = (
        "path/to/image.jpg"
    )
    # 输出目录,示例：/Users/code/results/rectified_plates
    OUTPUT_DIR = (
        "path/to/output_dir"
    )

    records = run_pipeline(IMAGE_PATH, output_dir=OUTPUT_DIR)

    print("\n" + "═" * 50)
    for r in records:
        print(f"车牌号码：{r['plate_text']}")
    print("═" * 50)