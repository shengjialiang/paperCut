# PaperCut Training Pipeline

K12 试卷题目识别模型的训练、导出、校验、部署全流程。

---

## 1. 准备数据集

### 1.1 收集图片

- 至少 **100 张 K12 真实试卷**（推荐 200-300 张效果更好）
- 格式：JPG 或 PNG
- 分辨率：1500×2000 像素以上
- 多样性：不同科目、不同年级、不同排版（单栏/双栏）

存到任意位置，例如 `D:\paperCut_训练\原始图片\`，文件名建议 `paper_001.jpg`、`paper_002.jpg` ...

### 1.2 用 LabelImg 标注

**安装**：[下载 labelImg.exe](https://github.com/HumanSignal/labelImg/releases)。Windows 上双击即用，缺 dll 的话装 [VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)。

**首次打开**：
1. 菜单栏 `PascalVOC` → 切换为 **`YOLO`** 格式（重要！）
2. `Open Dir` 选择图片目录

**对每张图**：
1. 按 `W` 画框
2. 框住**整个题目区域**（含题号、题干、留白），但**不要**框住多个题目
3. 类别输入 **`question`**（小写、拼对这个单词）
4. `Ctrl+S` 保存 → `D` 切到下一张

**常见错误**：
- 框没贴边 → AI 学不会精确位置
- 把多个题框一起 → AI 把它们当成一个大题
- 漏标末尾题目 → AI 不会处理半张卷子

### 1.3 组织目录结构

```
D:\paperCut_训练\dataset\
├── images\
│   ├── train\      # 80% 的图片
│   └── val\        # 20% 的图片
├── labels\
│   ├── train\      # 对应 train 图片的 .txt 标注
│   └── val\
└── data.yaml
```

`data.yaml` 内容：

```yaml
path: D:/paperCut_训练/dataset
train: images/train
val: images/val

names:
  0: question
```

> Windows 路径 `\` 要换成 `/`。

---

## 2. 在 Colab 上训练（推荐）

> Google Colab 免费 T4 GPU 16GB 显存，足够训练 100-200 张图，1-2 小时跑完。

### 2.1 上传数据到 Google Drive

1. 打开 https://drive.google.com
2. 新建文件夹 `paperCut_dataset`
3. 把上面的 `dataset/` 文件夹整个上传进去

### 2.2 创建 Colab 笔记本

1. 打开 https://colab.research.google.com
2. 文件 → 新建笔记本
3. **运行时 → 更改运行时类型 → 硬件加速器 → T4 GPU**（必选）

### 2.3 依次运行以下代码格

**格子 1 — 挂载 Drive**：
```python
from google.colab import drive
drive.mount('/content/drive')
```

**格子 2 — 克隆训练代码**：
```python
!git clone https://github.com/shengjialiang/paperCut.git
%cd paperCut/training
```

**格子 3 — 装依赖**：
```python
!pip install -r requirements.txt -q
```

**格子 4 — 下载基座模型**：
```python
!wget -q https://github.com/opendatalab/DocLayout-YOLO/releases/download/v0.1.0/doclayout_yolo_base.pt
```

**格子 5 — 开始训练（1-2 小时）**：
```python
!python train.py \
  --data /content/drive/MyDrive/paperCut_dataset/dataset/data.yaml \
  --base-model doclayout_yolo_base.pt \
  --epochs 80 \
  --batch 16 \
  --imgsz 640 \
  --name v1
```

训练时可以看到进度：
```
Epoch  GPU_mem  box_loss  cls_loss  Instances  Size
 1/80    3.2G    1.234    2.345       45      640
 ...
 80/80   3.2G    0.456    0.234       45      640
```

**目标指标**：`metrics/mAP50(B)` ≥ **0.85**

---

## 3. 导出 ONNX

训练完成后在 Colab 继续运行：

```python
!python export_onnx.py \
  --weights /content/runs/question/v1/weights/best.pt \
  --version v1.0.0 \
  --models-root /content/drive/MyDrive/paperCut_dataset/models
```

产物在 Google Drive `paperCut_dataset/models/v1.0.0/`：
- `model.onnx` ← 下载这个
- `metadata.json`

把 `model.onnx` 放到本地项目的 `models/v1.0.0/model.onnx`。

---

## 4. 一致性校验（确保 ONNX 和 PyTorch 一致）

需要 PyTorch 环境（本地或 Colab 都行）：

```python
!python verify_onnx.py \
  --weights /content/runs/question/v1/weights/best.pt \
  --onnx /content/drive/MyDrive/paperCut_dataset/models/v1.0.0/model.onnx \
  --images /content/drive/MyDrive/paperCut_dataset/dataset/images/val \
  --max-images 10
```

应输出 `OK`，且 `max_diff < 0.01`。

---

## 5. 部署到生产

### 5.1 本地测试

```bash
# 在 paperCut 项目根目录
cd server
# 编辑 .env：MODELS_DIR=../models  （用相对路径指向上级 models/）
# 启动
.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

打开 http://127.0.0.1:8000/docs 测试 API。

### 5.2 云服务器部署

把模型上传到服务器：
```bash
scp -r models/v1.0.0 user@server:/path/to/paperCut/models/
```

服务器上：
```bash
cd /path/to/paperCut
docker compose up -d
```

---

## 6. 常见问题

### Q: mAP50 不到 0.85 怎么办？
按顺序排查：
1. **标注质量差** → 抽查 20 张图，看框是否贴边
2. **数据太少** → 加到 200-300 张
3. **训练不够** → 把 `--epochs` 改成 120

### Q: Colab 训练中断了
- 浏览器关了 → 重连后从断点继续
- 超时 → 改用 Colab Pro（$10/月，12 小时连续）
- 完全断了 → 加 `--resume` 参数（需修改 `train.py`）

### Q: 显存不够（CUDA out of memory）
```bash
# 减小 batch
!python train.py ... --batch 8
# 或减小图片尺寸
!python train.py ... --imgsz 416
```

### Q: LabelImg 闪退
替代品：
- [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)（更现代）
- [Roboflow](https://roboflow.com)（在线，免费额度 1000 张）
- 微软 [VoTT](https://github.com/microsoft/VoTT)

### Q: 不用 Colab，本地有 GPU 行吗？
行。装好 NVIDIA 驱动 + CUDA + Python 3.11，然后：
```bash
pip install -r requirements.txt
python train.py --data dataset/data.yaml --epochs 80
```
RTX 3060 12GB 大概 30-60 分钟。

### Q: 数据有隐私问题怎么办？
K12 试卷可能含学生信息。处理建议：
- 用样本试卷（不含个人信息）
- 标注时遮盖姓名、学号
- 模型只用于识别**位置**，不识别**内容**，相对安全
- 训练数据**不要**上传到公共云，用本地 GPU 训练

---

## 7. 时间预算参考

| 阶段 | 首次 | 之后迭代 |
|---|---|---|
| 收集图片 | 1-2 小时 | 半小时（补数据）|
| 标注（100 张）| 4-6 小时 | 1-2 小时 |
| 数据上传 | 10 分钟 | 5 分钟 |
| 训练 | 1-2 小时 | 同上 |
| 导出 + 校验 | 10 分钟 | 同上 |
| **总计** | **半天到 1 天** | 2-4 小时 |
