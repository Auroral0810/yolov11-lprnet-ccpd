# 贡献指南

感谢你对 YOLOv11-LPRNet 项目的关注！欢迎通过 Issue、Pull Request 等方式参与贡献。

## 目录

- [行为准则](#行为准则)
- [如何贡献](#如何贡献)
- [开发环境](#开发环境)
- [代码风格](#代码风格)
- [提交规范](#提交规范)
- [Pull Request 流程](#pull-request-流程)

## 行为准则

- 保持友善与尊重
- 欢迎不同背景与经验水平的贡献者
- 对他人提出的问题与建议持开放态度

## 如何贡献

### 报告问题 (Bug Report)

在提交 Issue 前，请确认：

1. 该问题尚未被报告（搜索已有 Issue）
2. 提供清晰的复现步骤
3. 注明环境信息（Python 版本、PyTorch 版本、操作系统等）
4. 如有可能，附上相关日志或截图

### 功能建议 (Feature Request)

1. 在 Issue 中描述功能动机与预期行为
2. 说明该功能如何与现有流程/架构配合
3. 如有替代方案，可一并列出

### 代码贡献 (Pull Request)

1. Fork 本仓库
2. 基于 `main` 或 `master` 创建新分支
3. 修改代码并添加/更新测试（如有）
4. 遵循 [代码风格](#代码风格) 与 [提交规范](#提交规范)
5. 提交 Pull Request 并关联相关 Issue

## 开发环境

建议使用 Python 3.8+ 和虚拟环境：

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
# 或 venv\Scripts\activate  # Windows

pip install -r LPRnet/requirements.txt
pip install -r yolov11-pose/requirements.txt
```

主要依赖：

- PyTorch ≥2.0
- Ultralytics 8.4.14
- OpenCV
- NumPy, PyYAML

## 代码风格

- 使用 4 空格缩进
- 遵循 PEP 8 规范
- 函数与类添加 docstring，说明参数、返回值与用途
- 关键逻辑添加必要注释

## 提交规范

提交信息建议使用清晰、简洁的中文或英文，例如：

- `fix: 修复透视变换在特定角度下的偏差`
- `feat: 增加批量图片推理接口`
- `docs: 更新 README 安装说明`

## Pull Request 流程

1. **分支命名**：如 `fix/xxx`、`feat/xxx`、`docs/xxx`
2. **PR 描述**：简要说明改动内容、动机及测试情况
3. **关联 Issue**：在 PR 描述中使用 `Closes #123` 关联相关 Issue
4. **审查**：维护者会在合适时间进行代码审查与反馈

## 项目结构说明

- `plate_recognition_pipeline.py`：端到端 Pipeline
- `yolov11-pose/`：YOLOv11-pose 检测与关键点
- `LPRnet/`：LPRNet 字符识别

修改时请注意：

- 保持子模块职责清晰
- 新增功能尽量不破坏现有 Pipeline 接口
- 配置通过 YAML 或可注入参数管理，避免硬编码路径

---

再次感谢你的贡献！
