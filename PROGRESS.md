# paperCut 项目进度

> **最后更新**：2026-07-07
> **目标**：K12 试卷题目识别与切题框可视化服务
> **当前阶段**：数据准备完成 / 模型训练待开始

---

## 🎯 一句话总览

代码 100% 完成（含 50 个单元测试），数据集已扩展到 500 张图片（440 train + 60 val），本地已完成 13 张手工标注。下一步是继续本地标注（或在 Colab 跑预标注），达到 100+ 张后再上 Colab 训练 1-2 小时。

---

## ✅ 已完成（无需再动）

| 阶段 | 状态 | 说明 |
|---|---|---|
| 设计文档 | ✅ | `docs/superpowers/specs/2026-07-06-papercut-design.md` |
| 实施计划 | ✅ | `docs/superpowers/plans/2026-07-06-papercut-impl.md` |
| 代码实现 | ✅ 20/20 | 全部任务完成，已提交到 `main` 分支 |
| 单元测试 | ✅ 50/50 | `cd server && pytest tests/ -v` 全绿 |
| 端到端冒烟 | ✅ | `/v1/health` `/v1/version` `/v1/detect` 全部验证通过 |
| Docker 镜像 | ✅ | `server/Dockerfile` 多阶段构建，非 root 用户 |
| Docker Compose | ✅ | papercut + nginx 一键启动 |
| 训练流水线脚本 | ✅ | `training/{train,export_onnx,verify_onnx}.py` |
| 辅助工具脚本 | ✅ | `training/{check_images,prepare_dataset,prelabel}.py` |
| 数据准备 | ✅ | 从 `trainA/` 413 张中筛 200 张高质量，已合并到 `dataset/` |

**数据集当前状态**（`D:\CC_project\paperCut\dataset\`）：

```
dataset/
├── data.yaml                    # YOLO 配置（path / train / val / names: question）
├── images/
│   ├── train/   440 张  paper_001.jpg ~ paper_440.jpg
│   └── val/      60 张  paper_241.jpg ~ paper_300.jpg
└── labels/
    ├── train/    13 个已标注  paper_001.txt ~ paper_013.txt
    └── val/       0 个
```

**已推送到 GitHub**：HEAD = `1683e6a`（data）→ 本次推送将新增训练脚本和数据集状态文档。

---

## ⏳ 待完成（按顺序）

- [ ] **补空标签文件**：未标注的图片需要创建空的 `.txt`（YOLO 合法格式）
- [ ] **继续本地标注**：至少补到 100-150 张 train + 全标 60 张 val
- [ ] **（可选）跑预标注**：在 Colab GPU 上用 PaddleOCR 加速
- [ ] **上传数据到 Google Drive**：`paperCut_dataset/dataset/`
- [ ] **训练模型**：Google Colab T4 GPU，1-2 小时
- [ ] **导出 ONNX**：转成 paperCut 服务能用的格式
- [ ] **部署到服务器**：用 Docker Compose 上线
- [ ] **(可选) 训练 v1.1**：积累更多数据后迭代

---

## 🚀 在新电脑上继续（5 分钟上手）

**场景**：你换了一台电脑，从 GitHub 拉下这个仓库，要接着训练。

### Step 1：拉代码
```bash
git clone https://github.com/shengjialiang/paperCut.git
cd paperCut
```

> ⚠️ 注意：`trainA/`、`trainA_200/`、`testA/`、`data/`、`dataset/` 都不在 Git 里（太大），需要从旧电脑**手动拷贝**，详见 Step 4。

### Step 2：装依赖并跑通测试（确认环境 OK）
```bash
cd server
python -m venv .venv
# Windows:
.venv\Scripts\pip install -r requirements-dev.txt
# macOS / Linux:
.venv/bin/pip install -r requirements-dev.txt

.venv\Scripts\pytest tests/ -v
# 期望输出：50 passed
```

### Step 3：装标注环境（如果新电脑要继续标注）
```bash
cd ../training
pip install labelImg paddleocr paddlepaddle
# labelImg.exe 装到 training/Scripts/
```

### Step 4：恢复训练数据（关键，仓库里没有！）

从旧电脑（用 U 盘 / 网盘 / scp 任一方式）拷贝以下目录到新电脑**相同位置**：

| 旧电脑路径 | 新电脑路径 | 大小 | 说明 |
|---|---|---|---|
| `D:\CC_project\paperCut\trainA\` | `D:\CC_project\paperCut\trainA\` | ~2.8 GB | 413 张原始图片 |
| `D:\CC_project\paperCut\testA\` | `D:\CC_project\paperCut\testA\` | ~274 MB | 测试集原图 |
| `D:\CC_project\paperCut\dataset\` | `D:\CC_project\paperCut\dataset\` | ~1.5 GB | **包含已完成的 13 个标注** |

如果 `dataset/` 丢失了但有 `trainA/`：
```bash
cd training
py -3 prepare_dataset.py --source ../trainA --output ../dataset --strict
```
再用 LabelImg 从头标注。

### Step 5：项目结构速查
```
paperCut/
├── PROGRESS.md              ← 你正在看的文件
├── README.md                ← 项目对外介绍
├── Makefile                 ← make install / test / run / build / up
├── docker-compose.yml       ← 一键起 papercut + nginx
├── nginx/papercut.conf      ← 反向代理配置
├── .gitignore               ← 已排除 trainA/testA/data/dataset（太大）
├── server/                  ← 推理服务（已完成）
│   ├── app/                 ← main.py + 各模块
│   ├── tests/               ← 50 个测试
│   └── Dockerfile
├── training/                ← 训练流水线
│   ├── README.md            ← ⭐ 详细训练指南
│   ├── train.py
│   ├── export_onnx.py
│   ├── verify_onnx.py
│   ├── prepare_dataset.py   ← 数据集准备
│   ├── check_images.py      ← 图片质量检查
│   └── prelabel.py          ← OCR 预标注
├── docs/                    ← 设计 + 计划文档
└── models/                  ← (空，训练后放 model.onnx)
```

### Step 6：继续训练任务
去 [`training/README.md`](training/README.md) 看**完整训练指南**（含 Colab、LabelImg、常见问题）。

推荐路径：
1. 先继续本地标注（补到 100+ 张有真实框的 train）
2. 上传 `dataset/` 到 Google Drive `paperCut_dataset/dataset/`
3. 在 Colab 跑训练脚本（详见 `training/README.md` 第 2 节）

---

## 📋 训练前自检清单

- [ ] train/ 至少有 100 张有真实框的 `.txt` 标注
- [ ] val/ 至少 30 张有真实框的 `.txt` 标注
- [ ] 你有 Google 账号（用 Colab）
- [ ] 你装了 LabelImg（`pip install labelImg` 已自动装好）
- [ ] 你看了 [training/README.md](training/README.md) 里的"在 Colab 上训练"部分

---

## 🔑 关键约定（保持一致）

- **模型版本号**：用 `v1.0.0` 这种语义化版本，第一个数字改 = 大改不兼容
- **目录布局**：`models/<版本号>/model.onnx` + `metadata.json`
- **环境变量**：参考 `server/.env.example`，特别是 `API_KEY`（必填）、`MODEL_VERSION`（默认 v1.0.0）、`MODELS_DIR`（默认 /app/models）
- **数据流转**：`trainA/`（原图，git 忽略）→ `prepare_dataset.py` → `dataset/`（训练用，git 忽略）→ Colab 训练 → `models/vN.n.n/model.onnx`
- **提交约定**：保持现有风格 `<type>(<scope>): <subject>`，如 `feat(training): add OCR prelabeling script`

---

## 📞 卡住了怎么办

1. 看 [`training/README.md`](training/README.md) 的"常见问题"部分
2. 看 `docs/superpowers/specs/2026-07-06-papercut-design.md` 了解设计
3. 跑测试看错误：`cd server && pytest tests/ -v`
4. 看 Docker 启动日志：`docker compose logs -f papercut`

---

## 📝 更新本文件

每完成一个训练里程碑（数据收集完、训练完、部署完），更新本文档顶部"待完成"清单。