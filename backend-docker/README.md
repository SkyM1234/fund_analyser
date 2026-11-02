# 后端 Docker 部署与验证

本目录管理 FastAPI API、Celery Worker 和单实例 Beat。
先按[项目快速启动](../README.md#快速启动)启动数据库、Redis、Milvus 和 embedding 服务，
再复制 `.env.example` 配置 LLM 密钥、数据库密码和 JWT 密钥。

## 构建与启动

以下命令均在 `backend-docker/` 下执行：

```powershell
docker compose build backend worker beat
docker compose up -d --no-build backend
docker compose exec backend alembic -c /app/alembic.ini upgrade head
docker compose up -d --no-build worker beat
```

首次部署需先启动并迁移 backend，再启动 worker 和 beat，步骤见
[后端部署说明](../backend/README.md#docker-部署)。已有镜像且无依赖变更时可以直接使用 `up -d --no-build`。
增加 Worker 使用 `--scale worker=2`，Beat 保持单实例。

镜像默认安装 CPU 版 PyTorch；其 wheel 使用官方 CPU 源，其他 Python 依赖通过国内镜像安装。
这避免为 CPU 推理下载 CUDA 运行库，也避免从 PyTorch 源慢速下载普通依赖。
如需 GPU 镜像，可在构建时设置 `TORCH_INDEX_URL` 为对应 CUDA 源，并配置容器 GPU 设备及 `INTENT_CPU=false`。

## 本地分类器与挂载

默认启用规则、BGE 向量和 MacBERT 分类模型。准备以下本地文件：

- `../embedding_model/bge-base-zh-v1.5/`：向量路由模型。
- `../models/intent-macbert-200-v2-epoch6/best/`：分类模型，含 `intent_classifier_config.json`、权重与 tokenizer。
- `../intent_classifier/`：级联代码、规则和向量例句。

| 宿主机目录 | 容器目录 | 用途 |
| --- | --- | --- |
| `../backend` | `/app` | API、Agent、脚本与测试，只读 |
| `../intent_classifier` | `/opt/fund_analyser/intent_classifier` | 本地级联模块，只读 |
| `../models` | `/opt/fund_analyser/models` | 分类权重，只读 |
| `../embedding_model` | `/opt/fund_analyser/embedding_model` | 向量模型，只读 |
| `backend_logs` 命名卷 | `/app/logs` | 运行日志，可写 |

这些挂载和 `PYTHONPATH=/app:/opt/fund_analyser` 由 API、Worker、Beat 共用。
新增目录不挂到只读 `/app` 内，避免 Docker 无法创建子挂载点。
模型按 Worker 进程惰性加载并缓存；扩展 Worker 会增加独立的模型实例。

Compose 的 `.env` 支持：

```dotenv
INTENT_ROUTES=["rules","vector","classifier"]
INTENT_CPU=true
```

`INTENT_ROUTES=[]` 关闭本地级联，业务问题回退 LLM 路由。纯问候仍可由入口规则直接处理。
缺少模型或本地推理失败也会回退 LLM，出现此类日志时不能将请求视为已节省路由调用。
其他环境配置及阈值见[后端配置](../backend/README.md#配置)；通过 Compose 覆盖文件的 `environment`
传入未在本文件显式转发的配置，模型路径使用容器内路径。

## 更新代码、依赖与挂载

| 变更 | 操作 |
| --- | --- |
| 已挂载目录中的 Python 代码、规则、例句或模型 | 重启相应服务，重新加载进程和模型缓存 |
| Python/Node 依赖或 Dockerfile | 重建镜像，再用 `up -d` 更新容器 |
| 挂载、环境变量或 Compose 配置 | 用 `up -d` 重新创建容器；`restart` 不会更新容器配置 |

```powershell
# 仅更新代码或模型后重启
docker compose restart backend worker beat

# 更新镜像、挂载和环境后重新创建；保留两个 Worker 的部署规模
docker compose up -d --build --force-recreate --scale worker=2
```

## 验证

单元测试和本地模型检查可使用临时容器，API 无需先启动：

```powershell
docker compose run --rm --no-deps -T backend python -m unittest discover -s tests -q
docker compose run --rm --no-deps -T backend python -m unittest discover -s /opt/fund_analyser/intent_classifier/tests -q
docker compose run --rm --no-deps -T backend python -m scripts.verify_local_intent
```

`verify_local_intent` 加载真实模型，检查已接受样例的意图以及路由 LLM 零调用。
它打印拒识样例但不调用 LLM 回退；不是全链路回答评测。

服务启动后验证实际入口和 API/Celery/SSE/checkpoint：

```powershell
docker compose exec -T backend python -m scripts.verify_routing
docker compose exec -T backend python -m scripts.verify_phase_one --clarification
```

以上两个脚本会调用实际 LLM。`verify_phase_one` 创建独立临时账号和会话，验证后清理测试数据。
基金检索与答案质量的批量端到端评测见[评测框架](../backend/eval/README.md)。

## 接入验证记录

2026-11-02 接入验证：

- 新镜像中后端 127 项测试、意图模块 34 项测试通过。
- 真实本地模型检查 4 条样例，3 条被本地接受，已接受样例的路由 LLM 调用为 0；另 1 条拒识。
- 真实 LLM 的范围确认和规划输出通过字段校验；该检查的代码工具仅回显测试输入，不验证实际基金数据。
- 项目维护者已确认接入后的端到端验证通过；本次文档整理未重复执行该验证，也未补记覆盖率或耗时。

以上结果记录功能验证，不替代独立数据集上的准确率、成本和延迟评测。
