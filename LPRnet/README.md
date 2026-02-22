# LPRNet 车牌字符识别

## 介绍

本项目基于 **LPRNet**，实现车牌**字符序列识别**。输入为 94×24 的矫正车牌图像，输出为车牌号码字符串（如 皖AY339S）。采用 CTC 损失，支持 7 位普通车牌与 8 位新能源绿牌。

```
矫正后车牌图像（94×24）→ LPRNet → CTC 解码 → 车牌号码
```

训练数据来自 **yolov11-pose** 阶段的 CCPD 数据：先经 `preprocess_ccpd.py` 透视矫正得到 94×24 图像，再经 `generate_labels.py` 从文件名解析车牌号生成标签。

---

## 目录结构

```
LPRnet/
│
├── README.md                    # 本说明文件
├── configs/
│   └── train.yaml               # 数据路径等配置
│
├── datasets/
│   └── CCPD_LPRNet/             # LPRNet 数据集根目录
│       ├── characters_list.txt  # 字符集（空格分隔）
│       ├── images/              # 矫正后 94×24 车牌图
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/              # 与图片同名的 .txt（内容：皖AY339S）
│           ├── train/
│           ├── val/
│           └── test/
│
├── weights/                     # 训练输出权重
│   └── best.pt
│
├── runs/                        # 训练日志（自动生成）
│   └── run_YYYYMMDD_HHMMSS/     # 每次训练一个目录
│       ├── config.json
│       ├── metrics.csv
│       ├── summary.json
│       └── best.pt
│
└── src/
    ├── model.py                 # LPRNet 模型定义
    ├── train.py                 # 训练入口
    ├── test.py                  # 测试入口
    └── utils/
        ├── preprocess_ccpd.py   # CCPD + YOLO-Pose 标签 → 94×24 矫正图
        ├── generate_labels.py   # 文件名 → 车牌号标签 + characters_list.txt
        ├── data_loader.py       # 数据加载
        └── decoder.py           # CTC 解码
```

| 文件/目录 | 说明 |
|----------|------|
| `datasets/CCPD_LPRNet/images/{split}` | 94×24 矫正车牌图，与 yolov11-pose 输出对应 |
| `datasets/CCPD_LPRNet/labels/{split}` | 与图片同名的 `.txt`，内容为车牌号（如 皖AY339S） |
| `characters_list.txt` | 字符集（省份汉字 + 字母数字），空格分隔 |
| `preprocess_ccpd.py` | 从 CCPD + YOLO-Pose 标签做透视矫正，输出 94×24 |
| `generate_labels.py` | 从 CCPD 文件名解析车牌号，生成 labels 和 characters_list.txt |

---

## 训练步骤

### 1. 数据准备

**数据来源**：训练数据由 **yolov11-pose** 阶段的 CCPD 数据生成。需先完成 yolov11-pose 的数据准备（ccpd2pose、data_check 等），得到 `CCPD/{train,val,test}/images` 和 `labels`。

**准备流程**：

1. **透视矫正**：从 YOLO-Pose 格式的 CCPD 数据生成 94×24 矫正车牌图

   ```bash
   cd src/utils
   # 基本用法
   python preprocess_ccpd.py --yolo-root /path/to/CCPD --lpr-root /path/to/CCPD_LPRNet

   # 指定各 split 最大数量
   python preprocess_ccpd.py --yolo-root /path/to/CCPD --lpr-root /path/to/CCPD_LPRNet \
       --max-train 80000 --max-val 10000 --max-test 20000

   # 不生成可视化
   python preprocess_ccpd.py --yolo-root /path/to/CCPD --lpr-root /path/to/CCPD_LPRNet --no-vis
   ```

2. **生成标签**：从矫正图文件名解析车牌号，生成 labels 与 `characters_list.txt`

   ```bash
   cd src/utils
   # 基本用法
   python generate_labels.py --lpr-root /path/to/CCPD_LPRNet

   # 不生成可视化
   python generate_labels.py --lpr-root /path/to/CCPD_LPRNet --no-vis

   # 不清除旧标签、不删除解析失败图片
   python generate_labels.py --lpr-root /path/to/CCPD_LPRNet --no-clear --no-delete-failed
   ```

### 2. 配置

- 将 `--data-root` 指向你的 `CCPD_LPRNet` 根目录
- 训练脚本默认使用 `datasets/CCPD_LPRNet`，可通过 `--data-root` 覆盖

### 3. 训练

```bash
cd src
python train.py --data-root /path/to/CCPD_LPRNet --epochs 150 --batch-size 1024
```

常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--data-root` | 见脚本 | 数据集根目录 |
| `--epochs` | 150 | 训练轮数 |
| `--batch-size` | 1024 | 批大小（显存不足可减小） |
| `--lr` | 9e-3 | 学习率 |
| `--dropout` | 0.5 | Dropout 比例 |
| `--patience` | 20 | 早停 patience |
| `--pretrain` | None | 预训练权重路径 |
| `--device` | auto | 设备，如 `0` 或 `cpu` |

### 4. 测试

```bash
cd src
python test.py --weights weights/best.pt --data-root /path/to/CCPD_LPRNet -o runs/test
```

| 参数 | 说明 |
|------|------|
| `--weights` / `-w` | 必需，权重路径 |
| `--data-root` | 数据集根目录 |
| `--output` / `-o` | 结果输出目录 |
| `--no-details` | 不保存 details.csv |

---

## 训练结果

- 每次训练在 `runs/` 下生成 `run_YYYYMMDD_HHMMSS/`，内含 `config.json`、`metrics.csv`、`summary.json`、`best.pt`
- 最佳权重同时保存到 `weights/best.pt`
- 测试结果保存到指定 `output_dir`：`summary.json`（整板/字符准确率、按长度统计）、`details.csv`（每条预测详情）
