# CatDetector-YOLO

> 基于 Ultralytics YOLOv8 的猫头部检测系统：集成 SimAM 无参注意力机制，支持单图、批量图片、视频文件与摄像头实时推理。

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%208.3.216-orange.svg)](https://github.com/ultralytics/ultralytics)

---

## 项目简介

这是一个面向**猫头部检测**的计算机视觉应用项目。以 Ultralytics YOLOv8n 为基线模型，在 backbone 的 SPPF 层后引入 **SimAM（Simple, Parameter-Free Attention Module）无参注意力机制**，在自建的 12,480 张猫头图像数据集上完成 200 轮训练与多组对比实验，并封装了可直接使用的推理工具 `CatDetector`。

<div align="center">
  <img src="assets/detection_demo.jpg" width="720" alt="猫头部检测效果示例">
  <p><em>检测效果示例（边界框 + 置信度）</em></p>
</div>

### 核心特性

- **模型改进**：在 YOLOv8n 的 SPPF 之后插入 SimAM 注意力模块，不引入额外可学习参数，增强关键区域特征响应。
- **数据规模**：12,480 张图像（train 8,736 / val 1,248 / test 2,496），单类别 `头部`，YOLO 格式标注。
- **多场景推理**：`CatDetector` 类封装了单图、批量文件夹、视频文件、摄像头四种检测模式，支持自定义置信度阈值。
- **完整实验记录**：4 组 200 轮训练对比，保留 PR 曲线、F1 曲线、混淆矩阵与逐轮指标。

<div align="center">
  <img src="assets/results_curve.png" width="720" alt="训练曲线">
  <p><em>训练过程：损失下降与 mAP 收敛</em></p>
</div>

---

## 项目结构

```
CatDetector-YOLO/
├── detect_cats.py                      # 猫检测应用：CatDetector 类 + 交互式命令行
├── train.py                            # 训练入口：加载 SimAM 模型配置，200 轮训练
├── demo.py                             # 跨平台推理示例（相对路径，可直接运行）
├── requirements.txt                    # 依赖清单
├── data.yaml.example                   # 数据集配置模板（复制为 dataset/data.yaml 使用）
├── assets/                             # README 展示用效果图与曲线图
├── ultralytics/                        # Ultralytics YOLOv8 8.3.216 框架源码
│   ├── nn/SimAM.py                     # ★ 自定义：SimAM 注意力模块实现
│   └── cfg/models/v8/yolov8-SimAM.yaml # ★ 自定义：集成 SimAM 的模型结构配置
├── dataset/                            # 数据集目录（未随仓库发布，见下文说明）
├── runs/                               # 训练日志（未随仓库发布）
└── UPSTREAM_README.md                  # 上游 Ultralytics 原始 README（保留版权）
```

> 标注 ★ 的文件为本项目在官方框架基础上的自定义改动。

---

## 环境配置

```bash
# Python 3.8+（推荐 3.10）
pip install -r requirements.txt
```

主要依赖：`ultralytics==8.3.216`、`torch>=2.0`、`opencv-python>=4.8`、`numpy`、`pyyaml`、`matplotlib`、`pandas`、`tqdm`、`pillow`、`requests`、`seaborn`。

如需 GPU 训练，请按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装与 CUDA 版本匹配的 torch。

---

## 数据集

数据集共 **12,480 张**猫头部图像，按 8,736 / 1,248 / 2,496 划分为 train / val / test，标注格式为 YOLO `.txt`：

```
# dataset/labels/train/cat.10000_1.txt
0 0.47258 0.32885 0.33226 0.31923
```

类别定义（`dataset/data.yaml`）：

```yaml
nc: 1
names: ["头部"]
```

**数据未随仓库发布**（原数据集约 2.2 GB，超出 GitHub 单仓库实用体积）。如需复现：

1. 将自己的猫头部图像按 `images/{train,val,test}` 与 `labels/{train,val,test}` 组织；
2. 复制 `data.yaml.example` 为 `dataset/data.yaml`，按实际路径修改 `train` / `val` / `test`；
3. 也可使用公开猫检测数据集（如 COCO 的 cat 类别）按同样格式整理。

---

## 快速开始

### 1. 训练

`train.py` 中的数据集路径为本地绝对路径，运行前请改为你的实际路径：

```python
model = YOLO("ultralytics/cfg/models/v8/yolov8-SimAM.yaml")
model.load("yolov8n.pt")  # 加载官方预训练权重
results = model.train(
    data="dataset/data.yaml",  # ← 改成你的路径
    epochs=200,
    batch=16,
    imgsz=640,
    device=0,
    optimizer="SGD",
    amp=True,
)
```

```bash
python train.py
```

训练配置：200 epochs · batch 16 · 640×640 · SGD · AMP 自动混合精度 · GPU。

### 2. 推理

**方式 A：交互式命令行**（功能最全）

```bash
python detect_cats.py
# 菜单：1 单图 / 2 批量文件夹 / 3 摄像头 / 4 视频文件 / 5 退出
```

**方式 B：代码调用**

```python
from detect_cats import CatDetector

detector = CatDetector("runs/detect/train14/weights/best.pt")

detector.detect_image("val_cat_image/1.jpg", conf=0.5)  # 单图
detector.detect_folder("val_cat_image", conf=0.5)  # 批量
detector.detect_video(0)  # 摄像头实时
detector.detect_video("val_cat_image/5.mp4")  # 视频文件
```

**方式 C：跨平台命令行示例**（推荐给非 Windows 环境）

```bash
python demo.py --weights runs/detect/train14/weights/best.pt \
  --source path/to/image.jpg --mode image --conf 0.5
```

> 模型权重 `best.pt` 未随仓库发布（约 6 MB）。训练后会自动生成于 `runs/detect/train*/weights/`。

---

## 实验结果

在自建数据集上完成 4 组 200 轮对比实验，最终轮指标如下：

| 实验        | Precision  | Recall     | mAP50      | mAP50-95   |
| ----------- | ---------- | ---------- | ---------- | ---------- |
| train11     | 0.9975     | 1.0000     | 0.9950     | 0.9436     |
| train12     | 0.9995     | 0.9979     | 0.9950     | 0.9363     |
| train13     | 0.9894     | 0.9927     | 0.9939     | 0.8429     |
| **train14** | **0.9987** | **0.9996** | **0.9949** | **0.9476** |

<div align="center">
  <img src="assets/BoxPR_curve.png" width="480" alt="PR曲线">
</div>

> 注：指标来自单类别猫头部数据集，类别数少、目标尺寸较大，数值偏高属正常现象。

---

## 技术栈

`Python` · `PyTorch` · `Ultralytics YOLOv8` · `OpenCV` · `SimAM 注意力机制` · `CUDA` · `AMP 混合精度`

---

## 致谢与许可

- 本项目基于 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（v8.3.216）构建，遵循其 **AGPL-3.0** 开源协议。框架的原始 README 保留在 `UPSTREAM_README.md`，版权归 Ultralytics 所有。
- SimAM 模块参考自论文 [_SimAM: A Simple, Parameter-Free Attention Module for Convolutional Neural Networks_](https://proceedings.mlr.press/v139/yang21o.html)（ICML 2021）。
- 本项目中自定义代码（应用层脚本、模型配置、实验记录）同样以 AGPL-3.0 协议开源。
