# paperCut 项目进度

> **最后更新**：2026-07-06
> **目标**：K12 试卷题目识别与切题框可视化服务
> **当前阶段**：代码完成 / 模型训练待开始

---

## 🎯 一句话总览

代码 100% 完成（含 50 个单元测试），模型还没训练。下一步是准备 100+ 张标注好的 K12 试卷，在 Google Colab 上跑 1-2 小时训练出 ONNX 模型，然后部署。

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

**已推送到 GitHub**：`github.com/shengjialiang/paperCut`（21 个 commits，HEAD = `111a869`）

---

## ⏳ 待完成（按顺序）

- [ ] **收集数据**：100-200 张 K12 真实试卷图片（拍照/扫描）
- [ ] **标注数据**：用 LabelImg 画框（每张图 5-10 分钟）
- [ ] **训练模型**：在 Google Colab 免费 T4 上跑 1-2 小时
- [ ] **导出 ONNX**：转成 paperCut 服务能用的格式
- [ ] **部署到服务器**：用 Docker Compose 上线（云服务器）
- [ ] **(可选) 训练 v1.1**：积累更多数据后迭代

---

## 🚀 在新电脑上继续（5 分钟上手）

**场景**：你换了一台电脑，从 GitHub 拉下这个仓库，要接着训练。

### Step 1：拉代码
```bash
git clone https://github.com/shengjialiang/paperCut.git
cd paperCut
```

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

### Step 3：理解项目结构
```
paperCut/
├── PROGRESS.md              ← 你正在看的文件
├── README.md                ← 项目对外介绍
├── Makefile                 ← make install / test / run / build / up
├── docker-compose.yml       ← 一键起 papercut + nginx
├── nginx/papercut.conf      ← 反向代理配置
├── server/                  ← 推理服务（已完成）
│   ├── app/                 ← main.py + 各模块
│   ├── tests/               ← 50 个测试
│   └── Dockerfile
├── training/                ← 训练流水线（待运行）
│   ├── README.md            ← ⭐ 详细训练指南
│   ├── train.py
│   ├── export_onnx.py
│   └── verify_onnx.py
├── docs/                    ← 设计 + 计划文档
└── models/                  ← (空，训练后放 model.onnx)
```

### Step 4：开始训练任务
去 [`training/README.md`](training/README.md) 看**完整训练指南**（含 Colab、LabelImg、常见问题）。

简短版：
1. 准备 100+ 张 K12 试卷图片 + LabelImg 标注 → `D:\paperCut_训练\dataset\`
2. 上传到 Google Drive
3. 打开 Google Colab → 选 T4 GPU → 跑训练脚本
4. 训练完导出 ONNX → 下载到本地
5. 放到 `models/v1.0.0/model.onnx`
6. `cd server && uvicorn app.main:app` 测试

---

## 📋 训练前自检清单

在开始训练前，确保每项都打勾：

- [ ] 你有 Google 账号（用 Colab）
- [ ] 你有 100-200 张清晰 K12 试卷图（JPG/PNG，1500×2000+）
- [ ] 你装了 LabelImg（[下载](https://github.com/HumanSignal/labelImg/releases)）
- [ ] 你有至少 4-6 小时空闲时间（标注最累）
- [ ] 你看了 [training/README.md](training/README.md) 里的"完整训练指南"部分

---

## 🔑 关键约定（保持一致）

- **模型版本号**：用 `v1.0.0` 这种语义化版本，第一个数字改 = 大改不兼容
- **目录布局**：`models/<版本号>/model.onnx` + `metadata.json`
- **环境变量**：参考 `server/.env.example`，特别是 `API_KEY`（必填）、`MODEL_VERSION`（默认 v1.0.0）、`MODELS_DIR`（默认 /app/models）
- **提交约定**：保持现有风格 `<type>(<scope>): <subject>`，如 `feat(training): add YOLO fine-tune wrapper script`

---

## 📞 卡住了怎么办

1. 看 [`training/README.md`](training/README.md) 的"常见问题"部分
2. 看 `docs/superpowers/specs/2026-07-06-papercut-design.md` 了解设计
3. 跑测试看错误：`cd server && pytest tests/ -v`
4. 看 Docker 启动日志：`docker compose logs -f papercut`

---

## 📝 更新本文件

每完成一个训练里程碑（数据收集完、训练完、部署完），更新本文档顶部"待完成"清单。
