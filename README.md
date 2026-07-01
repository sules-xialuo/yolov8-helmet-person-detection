# YOLOv8 Helmet and Person Detection

基于 Ultralytics YOLOv8 的安全帽与人员目标检测项目，支持模型训练、视频/摄像头推理和 PyQt5 可视化检测。

## 项目简介

本项目面向施工现场、厂区巡检等场景，构建 `hat` 与 `person` 双类别目标检测任务。项目使用 YOLOv8n 预训练权重进行迁移学习，完成数据集配置、模型训练、结果评估和本地推理展示。

## 功能特点

- 支持安全帽与人员两类目标检测。
- 支持图片、视频、摄像头推理。
- 支持 PyQt5 图形界面选择视频或打开摄像头检测。
- 保留训练指标、PR/F1 曲线、混淆矩阵等评估产物。
- 提供可复现的训练配置和推理脚本。

## 项目结构

```text
yolov8-helmet-person-detection/
├── configs/
│   └── hat_person.yaml          # 数据集配置
├── src/
│   ├── train.py                 # 模型训练脚本
│   ├── detect_video.py          # 视频/摄像头命令行检测
│   └── gui_app.py               # PyQt5 可视化检测界面
├── weights/
│   └── best.pt                  # 训练得到的最佳模型权重
├── assets/
│   ├── metrics/                 # 训练指标图表
│   └── samples/                 # 检测示例图
├── requirements.txt
└── README.md
```

## 环境安装

建议使用 Python 3.8+。

```bash
pip install -r requirements.txt
```

如需使用 GPU，请先安装与本机 CUDA 匹配的 PyTorch 版本。

## 数据集格式

数据集采用 YOLO 检测格式：

```text
datasets/hat_person/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

类别定义：

```yaml
names:
  0: hat
  1: person
```

## 模型训练

```bash
python src/train.py --model yolov8n.pt --data configs/hat_person.yaml --epochs 100 --batch 8 --imgsz 640
```

也可以直接使用 Ultralytics CLI：

```bash
yolo detect train model=yolov8n.pt data=configs/hat_person.yaml epochs=100 batch=8 imgsz=640
```

## 推理检测

检测本地视频：

```bash
python src/detect_video.py --weights weights/best.pt --source path/to/video.mp4
```

打开摄像头：

```bash
python src/detect_video.py --weights weights/best.pt --source 0
```

启动 PyQt5 图形界面：

```bash
python src/gui_app.py
```

## 训练结果

本项目训练 100 epoch，核心指标如下：

| 指标 | 结果 |
|---|---:|
| Precision | 0.9269 |
| Recall | 0.8766 |
| mAP50 | 0.9344 |
| mAP50-95 | 0.6028 |

部分训练结果图位于 `assets/metrics/`：

- `results.png`
- `confusion_matrix.png`
- `PR_curve.png`
- `F1_curve.png`

## 说明

本仓库仅整理项目核心代码、配置、训练结果和最佳权重。原始训练数据、视频素材和完整训练缓存未上传，以控制仓库体积并避免数据泄露。

