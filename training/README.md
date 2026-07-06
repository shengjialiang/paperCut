# PaperCut Training Pipeline

## 1. 准备数据集

```
dataset/
├── images/
│   ├── train/   # 80% 原始图
│   └── val/     # 20% 原始图
├── labels/
│   ├── train/   # YOLO txt（LabelImg 输出）
│   └── val/
└── data.yaml
```

复制 `data.yaml.example` 为 `data.yaml`。

## 2. 训练

```bash
pip install -r requirements.txt
python train.py --epochs 80 --batch 16
```

推荐在 Colab 免费 T4 上跑 1-2 小时。产物：
`runs/question/v1/weights/best.pt`

## 3. 导出 ONNX

```bash
python export_onnx.py \
  --weights runs/question/v1/weights/best.pt \
  --version v1.0.0
```

产物：
- `models/v1.0.0/model.onnx`
- `models/v1.0.0/metadata.json`

## 4. 一致性校验

```bash
python verify_onnx.py \
  --weights runs/question/v1/weights/best.pt \
  --onnx ../models/v1.0.0/model.onnx \
  --images ../dataset/images/val \
  --max-images 10
```

应输出 `OK`，且 `max_diff < 0.01`。

## 5. 部署到生产

```bash
scp -r ../models/v1.0.0 user@server:/app/paperCut/models/
ssh user@server "cd /app/paperCut && docker compose restart papercut"
```
