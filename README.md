# PaperCut

K12 试卷题目识别与切题框可视化服务。

> 📋 **当前进度**：代码 100% 完成（20/20 任务，50 个测试全过），模型训练待开始。详见 [PROGRESS.md](PROGRESS.md)。

## 快速开始

```bash
# 安装依赖
make install

# 跑测试
make test

# 本地启动
cp server/.env.example server/.env
# 编辑 .env 设置 API_KEY
make run
```

调用示例：

```bash
curl -X POST http://127.0.0.1:8000/v1/detect \
  -H "X-API-Key: $API_KEY" \
  -F "file=@paper.jpg" \
  -F "format=both"
```

## Docker 部署

```bash
cp .env.example .env
# 编辑 .env
make build
make up
```

需要先放置模型：
```bash
mkdir -p models/v1.0.0
cp /path/to/model.onnx models/v1.0.0/
```

## 训练模型

参见 [training/README.md](training/README.md)。

## 项目结构

```
server/      # 推理服务 (FastAPI)
training/    # 训练流水线
models/      # 模型版本 (git ignored)
nginx/       # 反向代理配置
docs/        # 设计与实施文档
```

## 文档

- 设计: [docs/superpowers/specs/2026-07-06-papercut-design.md](docs/superpowers/specs/2026-07-06-papercut-design.md)
- 实施: [docs/superpowers/plans/2026-07-06-papercut-impl.md](docs/superpowers/plans/2026-07-06-papercut-impl.md)