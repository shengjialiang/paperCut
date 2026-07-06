# PaperCut 设计文档

> K12 试卷题目识别与切题框可视化服务

| 项目 | 值 |
|---|---|
| 创建日期 | 2026-07-06 |
| 状态 | 已批准，待实施 |
| 作者 | brainstorming 对话生成 |
| 关联项目目录 | `paperCut/` |

## 1. 概述

PaperCut 是一个面向 K12 阶段试卷的轻量级 HTTP 服务。它接收一张试卷图片，识别其中每道题的位置（bounding box），并在原图上绘制可视化标注后返回。

**核心定位**：不做 OCR、不做题目分类、不做答案识别——只定位、不解读。是一种"看得见"的辅助工具。

## 2. 目标与非目标

### 2.1 目标（In-Scope）
- 单张试卷图片中的每道题返回 1 个 bounding box
- 双栏试卷支持（次要场景）
- 框位置精度：mAP50 ≥ 0.85（基于 100 张标注验证集）
- 单页推理耗时 < 5 秒（CPU, A4 300dpi）
- HTTP API 形态，支持公开调用 + API Key 鉴权
- 部署成本可控（个人开发者承担得起）

### 2.2 非目标（Out-of-Scope）
- OCR / 文字内容提取
- 题目分类（选择题/填空题/解答题等）
- 答案识别与批改
- 学生答题内容识别
- PDF 输入（v1 不支持）
- 多页试卷（v1 单页一张图）

## 3. 架构

### 3.1 总体拓扑

```
┌─────────────────────────────────────────────────────────┐
│                     客户端 (你)                            │
│              curl / 任何 HTTP 客户端                         │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTPS (Nginx 反代)
                       ▼
┌─────────────────────────────────────────────────────────┐
│              paperCut Inference Service                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │  FastAPI (异步)                                     │ │
│  │   ├─ POST /v1/detect  → JSON 坐标 + base64 标注图    │ │
│  │   ├─ GET  /v1/health                              │ │
│  │   └─ GET  /v1/version                             │ │
│  ├────────────────────────────────────────────────────┤ │
│  │  API Key 鉴权中间件 (Header: X-API-Key)              │ │
│  ├────────────────────────────────────────────────────┤ │
│  │  ONNX Runtime (CPU, 推理进程池)                       │ │
│  │   └─ DocLayout-YOLO fine-tuned                      │ │
│  └────────────────────────────────────────────────────┘ │
└──────────────────────┬──────────────────────────────────┘
                       │ 模型文件分发 (低频)
                       ▼
┌─────────────────────────────────────────────────────────┐
│         Training Pipeline (本地/Colab)                    │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐               │
│  │ 标注     │ → │ 训练     │ → │ 导出     │               │
│  │ LabelImg │   │ultralytics│   │  ONNX    │               │
│  └──────────┘   └──────────┘   └──────────┘               │
└─────────────────────────────────────────────────────────┘
```

### 3.2 关键隔离原则

- **训练与推理解耦**：生产服务器不跑训练，只消费 ONNX 模型文件
- **无状态服务**：不存储上传图片、不存储检测结果，便于水平扩展
- **模型文件只读挂载**：服务进程不修改模型，部署时通过文件替换 + 重启完成更新

## 4. 模型与检测输出

### 4.1 模型选型

| 维度 | 选型 |
|---|---|
| 主模型 | DocLayout-YOLO（≈10MB） |
| 框架 | ultralytics (YOLOv8/YOLO11 兼容) |
| 推理后端 | ONNX Runtime (CPU) |
| 推理速度 | 单页 A4 @ 300dpi 约 2-4 秒 |
| 微调数据量 | 80-100 张标注试卷 |

### 4.2 检测类别

**单类别：`question`**

- 一个 bounding box = 一道完整的题
- 跨过题号、题干、选项、可能的子问
- 不含答案区、解析区

类别粒度保持最小，未来要细粒度只需重新标注+重新训练，架构无需改动。

### 4.3 输入预处理

- 自动 letterbox 缩放到 640×640
- 保持原图长宽比，灰边填充
- 像素值归一化到 [0, 1]

### 4.4 后处理

- NMS（IoU 阈值 0.5，可通过 API 调整）
- 坐标反变换回原图绝对像素
- 按题号顺序排序（从上到下、从左到右）

### 4.5 输出 Schema

```json
{
  "request_id": "uuid-v4",
  "model_version": "v1.0.0",
  "image": { "width": 2480, "height": 3508 },
  "questions": [
    {
      "id": 1,
      "bbox": [180, 220, 2300, 380],
      "score": 0.94,
      "category": "question"
    }
  ],
  "elapsed_ms": 2841
}
```

`bbox` 格式：`[x_min, y_min, x_max, y_max]`，单位为像素，原图坐标系。

### 4.6 可视化

- 在原图上画矩形 + 题号标签
- 10 种颜色循环
- 框线宽 3-5px（按图大小自适应）
- 输出 PNG/JPEG，可选 base64 内嵌在 JSON 中

## 5. HTTP API

### 5.1 基础信息

- 基础路径：`/v1`
- 鉴权：除 `/v1/health` 外所有端点需 `X-API-Key` Header
- 限流：每 Key 60 req/min（应用层）
- 请求体上限：20MB
- 支持格式：multipart/form-data

### 5.2 端点

| Method | Path | 用途 |
|---|---|---|
| POST | `/v1/detect` | 主检测接口 |
| GET | `/v1/health` | 健康检查 |
| GET | `/v1/version` | 模型/服务版本 |

### 5.3 `POST /v1/detect`

**请求参数**：

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `file` | File | 是 | - | jpg/png/webp |
| `format` | string | 否 | `both` | `json` / `image` / `both` |
| `conf_threshold` | float | 否 | 0.25 | 置信度阈值 0-1 |
| `iou_threshold` | float | 否 | 0.5 | NMS IoU 阈值 0-1 |

**响应（`format=both`，默认）**：

```json
{
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "model_version": "v1.0.0",
  "image": { "width": 2480, "height": 3508 },
  "questions": [
    { "id": 1, "bbox": [180, 220, 2300, 380], "score": 0.94 }
  ],
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQ...",
  "elapsed_ms": 2841
}
```

**响应（`format=image`）**：`Content-Type: image/jpeg`，纯标注后图像二进制。

**响应（`format=json`）**：不包含 `annotated_image` 字段。

### 5.4 错误响应

统一 schema：
```json
{
  "error": {
    "code": "INVALID_IMAGE",
    "message": "图像解码失败，请检查文件格式",
    "request_id": "..."
  }
}
```

错误码：

| HTTP | code | 触发条件 |
|---|---|---|
| 400 | `INVALID_IMAGE` | 解码失败 / 格式不支持 |
| 401 | `UNAUTHORIZED` | 缺/错 API Key |
| 413 | `FILE_TOO_LARGE` | 超过 20MB |
| 422 | `IMAGE_TOO_SMALL` | 宽/高 < 200px |
| 429 | `RATE_LIMITED` | 触发限流 |
| 500 | `INFERENCE_FAILED` | 模型推理异常 |
| 503 | `MODEL_NOT_LOADED` | 模型未就绪 |

### 5.5 调用示例

```bash
curl -X POST https://api.yourdomain.com/v1/detect \
  -H "X-API-Key: $PAPERCUT_API_KEY" \
  -F "file=@paper.jpg" \
  -F "format=both"
```

## 6. 训练流水线

### 6.1 数据收集

**目标数量**：80-100 张标注试卷（单栏 70% + 双栏 20% + 模糊 10%）

**数据来源**：
1. 用户自己的真实试卷（最相关）
2. 公开 K12 真题（学科网、21cnjy、试卷库等）
3. 扫描/拍照生成不同质量样本

**多样性要求**：
- 单栏 vs 双栏
- 有图 vs 无图
- 浅色纸张 vs 浅黄旧纸
- 手机翻拍 vs 扫描仪

### 6.2 标注

- **工具**：LabelImg（本地、免费、YOLO 格式直接导出）
- **类别**：1 个，`question`
- **规范**：一道完整题一个框；双栏分开标；遮挡模糊题宁可标错不要漏

目录结构：
```
dataset/
├── images/
│   ├── train/  # 80% 原始图
│   └── val/    # 20% 原始图
├── labels/
│   ├── train/  # YOLO txt
│   └── val/
└── data.yaml
```

`data.yaml`：
```yaml
path: ./dataset
train: images/train
val: images/val
names:
  0: question
```

### 6.3 训练

```bash
yolo detect train \
  model=doclayout-yolo-base.pt \
  data=dataset/data.yaml \
  epochs=80 \
  imgsz=640 \
  batch=16 \
  patience=15 \
  project=runs/question \
  name=v1
```

**环境**：
- 推荐：Google Colab 免费 T4 GPU（1-2 小时）
- 备选：本地 GPU（3060 起步）
- 不推荐：纯 CPU 训练（10x 慢且不稳定）

### 6.4 导出与验证

```bash
yolo export model=runs/question/v1/weights/best.pt format=onnx imgsz=640
```

`verify_onnx.py` 校验 PyTorch 与 ONNX 输出差异 < 0.01。

**产物**：
```
models/v1.0.0/
├── model.onnx
└── metadata.json   # {version, mAP50, trained_date, dataset_hash}
```

### 6.5 部署新模型

```
本地训练 → scp → 服务器 models/v1.1.0/
修改 .env: MODEL_VERSION=v1.1.0
docker compose restart papercut
监控 /v1/health 确认 model_loaded=true
```

**回滚**：保留最近 3 个版本，修改 `.env` 一行切回。

### 6.6 迭代节奏

| 触发 | 行动 |
|---|---|
| 新增一类试卷样式 | 标注 20-30 张 → 微调 → 验证 |
| 翻车样本积累到 30+ | 一起加进训练集再训 |
| 模型上线 3 个月 | 重新评估，必要时全量重训 |

## 7. 部署与运维

### 7.1 服务器配置

| 维度 | 起步配置 | 高并发配置 |
|---|---|---|
| CPU | 4 核 | 8 核 |
| 内存 | 8 GB | 16 GB |
| 系统盘 | 40 GB SSD | 40 GB SSD |
| 带宽 | 5 Mbps | 10 Mbps |
| 月费 (中国云) | ~200 元 | ~500 元 |
| 适用 | 100-300 张/天 | 1000+ 张/天 |

**OS**：Ubuntu 22.04 LTS

### 7.2 项目结构

```
paperCut/
├── server/                       # 推理服务
│   ├── app/
│   │   ├── main.py
│   │   ├── inference.py
│   │   ├── auth.py
│   │   ├── viz.py
│   │   ├── preprocessing.py
│   │   ├── schemas.py
│   │   └── config.py
│   ├── tests/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── training/                     # 训练流水线
│   ├── train.py
│   ├── export_onnx.py
│   ├── verify_onnx.py
│   ├── augment.py
│   └── data.yaml
├── models/
│   ├── v1.0.0/
│   │   ├── model.onnx
│   │   └── metadata.json
│   └── current -> v1.0.0
├── docs/
│   └── superpowers/
│       └── specs/
├── nginx/
│   └── papercut.conf
├── docker-compose.yml
├── .gitignore
├── README.md
└── Makefile
```

### 7.3 Docker 部署

**多阶段构建**，目标镜像 < 800MB。

`docker-compose.yml`：
```yaml
services:
  papercut:
    build: ./server
    restart: unless-stopped
    env_file: .env
    volumes:
      - ./models:/app/models:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/v1/health"]
      interval: 30s
    deploy:
      resources:
        limits:
          cpus: "4"
          memory: 6G
  nginx:
    image: nginx:alpine
    ports: ["443:443", "80:80"]
    volumes:
      - ./nginx/papercut.conf:/etc/nginx/conf.d/default.conf
      - ./certs:/etc/nginx/certs:ro
    depends_on: [papercut]
```

**部署命令**：
```bash
scp -r models/v1.0.0 user@server:/app/paperCut/models/
ssh user@server "cd /app/paperCut && docker compose up -d"
```

### 7.4 HTTPS / Nginx

- Let's Encrypt + certbot 自动续期（免费）
- HTTP → HTTPS 强制重定向
- `client_max_body_size 20m`
- 兜底限流：20 req/s per IP

### 7.5 监控与日志

- JSON 结构化日志到 stdout
- 健康检查 + UptimeRobot 免费层（5 分钟间隔）
- 不引入 Prometheus/Grafana

**日志字段**：
```json
{
  "ts": "2026-07-06T10:23:45Z",
  "level": "INFO",
  "request_id": "9b1deb4d...",
  "api_key_hash": "a1b2c3...",
  "endpoint": "/v1/detect",
  "status": 200,
  "elapsed_ms": 2841,
  "image_size": [2480, 3508],
  "num_questions": 22
}
```

告警：UptimeRobot 检测 5xx 比例 > 5% 时邮件告警。

### 7.6 安全

- API Key 常量时间比较
- API Key 不写明文日志，只存哈希
- HTTPS-only（HTTP 强制 301）
- CORS 默认关闭
- 模型目录 `:ro` 挂载

### 7.7 备份与恢复

- 模型：本地保留 3 个版本
- 数据集：本地 + 云盘双备份
- 配置：`.env` 和 `nginx.conf` 在 git 仓库里
- RPO = 0，RTO = 30min

## 8. 成本估算

| 项 | 起步 | 较高并发 |
|---|---|---|
| 云服务器 | ~200 元 | ~500 元 |
| 带宽 (50GB/天外流) | ~80 元 | ~150 元 |
| 域名 | ~4 元/月 | ~4 元/月 |
| HTTPS 证书 | 0 | 0 |
| 训练 (Colab) | 0 | 0 |
| 监控 | 0 | 0 |
| **月合计** | **~280 元** | **~660 元** |

## 9. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 训练数据不足 | 中 | 中 | 先用 20 张试训，mAP>70 再扩量 |
| 双栏精度差 | 中 | 中 | 强制 20% 双栏样本；翻车样本入库再训 |
| 单点故障 | 低 | 中 | 接受 99% 可用性 |
| 试卷隐私 | 中 | 高 | 无状态 + 日志哈希 + HTTPS |
| 模型漂移 | 低 | 低 | 季度评估 + 增量微调 |
| API Key 滥用 | 低 | 中 | 限流 60 req/min + 告警 |
| PT/ONNX 数值差 | 低 | 低 | `verify_onnx.py` 一致性校验 |

## 10. 测试策略

- **单元测试**：preprocessing / viz / auth / schemas（pytest）
- **集成测试**：启动真实服务，5 张样例图端到端
- **冒烟测试**：部署后必跑，5 张图 elapsed_ms < 5000
- **压测**（可选）：locust 10 并发 × 5min，观察 P95

## 11. 验收标准

整个 MVP 被认为完成需要满足：

- [ ] 100 张标注数据训练后 mAP50 ≥ 0.85
- [ ] ONNX 与 PyTorch 输出差异 < 0.01
- [ ] API 三种 format (json/image/both) 全部正确
- [ ] 鉴权、限流、错误码全部按规范生效
- [ ] 5 张样例图冒烟测试通过
- [ ] Nginx HTTPS + 强制 HTTP 跳转正常
- [ ] 模型回滚链路 v1.0.0 → v1.1.0 → v1.0.0 验证

## 12. 未来工作（v2+）

- PDF 输入支持（pdf2image / PyMuPDF）
- 多页试卷
- 题目分类（选择题/填空题/解答题）作为可选第二类别
- 文字内容提取（OCR 集成）
- 题号识别与展示
- 相似题检索（向量库）
- 多租户与配额管理
