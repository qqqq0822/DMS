# 模型权重

## cigdet_aug_best.pt

- 模型：YOLO11s
- 数据：CigDet（557 张，单类 cigarette，CC BY 4.0）
- 训练：强数据增强，640 输入，50 epochs
- 指标：mAP50 0.8113，mAP50-95 0.3737
- 用途：DMS 香烟检测分支，配合人脸+手部 ROI 放大推理

训练命令示例：

```bash
python tools/train_smoke.py \
  --data data/datasets/cigdet/data.yaml \
  --prefix cigdet --mode aug \
  --epochs 50 --imgsz 640 --batch 8 --device 0
```

Ultralytics YOLO11 使用 AGPL-3.0 许可，详见仓库根目录的 `LICENSE` 和 `NOTICE`。
