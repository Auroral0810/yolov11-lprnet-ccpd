# YOLOv11-Pose 车牌检测与关键点训练

## 介绍

该项目基于 **YOLOv11-pose**，实现车牌区域的**检测**与**四角点关键点预测**。模型输出：

- 车牌的 bounding box
- 四个角点坐标（左上、右上、右下、左下）

用于后续透视变换，将倾斜车牌矫正为规则矩形，再送入 LPRNet 进行字符识别。

```
输入图像 → YOLOv11-Pose（bbox + 4 keypoints）
        → 透视变换
        → 矫正后车牌 → LPRNet 识别
```

---

## 目录结构

```
yolov11-pose/
│
├── README.md                    # 本说明文件
├── configs/
│   └── data.yaml               # 数据集路径、类别名、关键点配置
│
├── datasets/
│   └── CCPD/                   # CCPD 数据集根目录
│       ├── train/              # 训练集
│       │   ├── images/         # 训练图片
│       │   └── labels/         # YOLO-Pose 格式标签（.txt）
│       ├── val/                # 验证集
│       │   ├── images/
│       │   └── labels/
│       └── test/               # 测试集
│           ├── images/
│           └── labels/
│
├── weights/                    # 预训练权重目录
│   └── yolo11s-pose.pt         # YOLOv11-pose 预训练模型
│
├── runs/                       # 训练输出（自动生成）
│   └── pose/
│       └── license_plate_pose/ # 本次训练名称
│           ├── weights/        # best.pt, last.pt
│           ├── results.png     # 训练曲线
│           └── ...
│
├── src/
│   ├── train.py                # 训练入口脚本
│   └── utils/
│       ├── ccpd2pose.py        # CCPD 文件名 → YOLO-Pose 标签 转换
│       ├── data_check.py       # 数据检查：对应关系、MD5 去重、清理
│       └── visualize_labels.py # 标签可视化、透视矫正预览
```

| 文件/目录 | 说明 |
|----------|------|
| `configs/data.yaml` | 数据集 path、train/val/test 子路径、类别名、`kpt_shape`、`flip_idx` |
| `datasets/CCPD/{split}/images` | 图片文件 |
| `datasets/CCPD/{split}/labels` | 与图片同名的 `.txt` 标签，格式：`class cx cy bw bh x1 y1 v1 ... x4 y4 v4` |
| `weights/` | 预训练权重，如 `yolo11s-pose.pt` |
| `runs/` | 训练日志、权重、曲线等 |
| `ccpd2pose.py` | 从 CCPD 文件名解析 bbox 和四角点，生成 YOLO-Pose 标签 |
| `data_check.py` | 检查 images/labels 是否一一对应，MD5 去重，删除无标签图片 |
| `visualize_labels.py` | 可视化 bbox、角点，并做透视矫正预览 |

---

## 训练步骤

### 1. 数据准备

**CCPD 数据集简介**

CCPD（Chinese City Parking Dataset）是 ECCV 2018 公开的大型中文车牌数据集，包含超过 30 万张真实停车场图像，涵盖模糊、倾斜、旋转、暗光、雨雪、新能源绿牌等多种场景。每张图仅包含一个车牌，标注（边界框、四顶点、车牌号等）编码在**文件名**中，便于解析。

子集划分：

- **CCPD-Base**：用于训练与验证
- **CCPD-DB / Blur / FN / Rotate / Tilt / Challenge**：用于测试泛化能力
- **CCPD-Green**：新能源绿牌（8 位）

下载：<https://github.com/detectRecog/CCPD>

**准备流程**

1. 解压 CCPD 到 `datasets/CCPD`，并按 train/val/test 组织到 `images` 子目录
2. 运行 `ccpd2pose.py`，从文件名生成 YOLO-Pose 标签：

   ```bash
   cd src/utils
   # 使用默认路径
   python ccpd2pose.py

   # 指定数据集路径
   python ccpd2pose.py --base-dir /path/to/CCPD

   # 只转换 train
   python ccpd2pose.py --splits train

   # 不清空已有标签
   python ccpd2pose.py --no-clear
   ```

3. 运行 `data_check.py`，检查并清理数据：

   ```bash
   cd src/utils
   # 完整流程（默认）
   python data_check.py

   # 指定目录与 splits
   python data_check.py --base-dir /path/to/CCPD --splits train val

   # 只检查对应关系
   python data_check.py --check-only

   # 只做 MD5 去重
   python data_check.py --dedup-only

   # 只删除无标签图片（需先运行过 --check-only 生成 missing_labels.txt）
   python data_check.py --clean-only
   ```



### 2. 配置

- 修改 `configs/data.yaml` 中的 `path`，指向你的 CCPD 根目录
- 将预训练权重 `yolo11s-pose.pt` 放入 `weights/` 目录

### 3. 训练

```bash
cd src
python train.py --data ../configs/data.yaml --epochs 30 --batch 64
```

常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--epochs` | 30 | 训练轮数 |
| `--imgsz` | 640 | 输入尺寸 |
| `--batch` | 64 | 批大小（显存不足可减小） |
| `--fraction` | 0.7 | 训练集使用比例 (0.1~1.0) |
| `--device` | auto | 设备，如 `0` 或 `cpu` |

---

## 训练结果

训练过程中生成的日志、权重、曲线等保存在 `runs/pose/license_plate_pose/` 下，包括：

- `weights/best.pt`：最佳权重
- `weights/last.pt`：最后一轮权重
- `results.png`：loss 与 mAP 曲线
