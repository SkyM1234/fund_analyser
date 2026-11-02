# 后端问答架构

API 接收请求后由 Celery Worker 执行 LangGraph，任务状态和事件通过 Redis 转为 SSE。
MySQL 保存业务数据，PostgreSQL 保存 checkpoint。部署方式见
[Docker 说明](../../backend-docker/README.md)，完整节点连线见 [Mermaid 导出](graph_mermaid.md)。

## 意图分流与上下文解析

入口使用本地六分类级联，顺序为规则 → 向量 → 分类模型。每层接受后立即结束本地级联。
明显指代、追问和补充对象等无法可靠地只看当前句分类的输入直接走原 LLM 路由；
本地拒识或加载、推理失败也回退 LLM。已有历史但当前问题能够独立理解时仍可走本地分类。

```mermaid
flowchart TD
    input[当前问题与对话历史] --> route[route：本地分类或 LLM 回退]
    route -->|fund_query| scope[fund_scope：确认范围并补全上下文]
    route -->|fund_screening| supervisor[supervisor：补全问题并规划]
    route -->|general_finance / chitchat| direct[direct_answer]
    route -->|sensitive / out_of_scope| refusal[固定拒答]
    route -->|LLM 确认缺少信息| clarify[clarification]
    scope -->|对象歧义或缺失| clarify
    scope -->|范围已确认| supervisor
    scope -->|模型或工具失败| failure[planning_failure_handler]
    supervisor -->|必要条件不足| clarify
    supervisor -->|计划校验失败| failure
    supervisor -->|计划有效| dispatch[task_dispatcher 与专家执行]
    dispatch --> reflection[batch_reflection]
    reflection -->|仍有任务| dispatch
    reflection -->|执行结束| synthesis[synthesizer]
    direct --> compliance[compliance]
    synthesis --> compliance
    compliance -->|通过| commit[commit_answer]
    compliance -->|允许重试| synthesis
    compliance -->|重试耗尽| compliance_failure[compliance_failure_handler]
```

本地命中时只确定 `intent`，不额外调用 LLM 补齐字段。`fund_scope` 在已有的范围确认调用中
提取线索、补全问题并判断歧义，之后 `supervisor` 使用补全后的问题和已确认范围规划。
没有预确认范围的 `fund_screening` 直接在规划调用中理解条件；需要澄清时返回空计划，禁止执行任务。
通用金融问题由回答节点结合历史理解，信息不足时直接请求补充。

## 路由状态与来源校验

| 字段 | 本地接受后的值 | 后续用途 |
| --- | --- | --- |
| `intent` | 六类意图之一 | 决定进入哪个节点 |
| `scope_basis` | `[]` | 基金范围节点输出原文线索及 `kind/value/source` |
| `resolved_query` | `""` | 基金范围或规划节点补全当前问题 |
| `needs_clarification` | `null` | 尚未判断；解析完成后为严格布尔值 |

`null` 表示上下文尚未解析，不应转成用户澄清。旧 checkpoint 省略该字段时仍使用默认 `false`，
以兼容原有状态。LLM 回退路径继续一次返回完整路由结果。

本地模块 `CascadeRouter` 的历史字段 `needs_clarification=true` 只表示拒识、需要 LLM 回退；
它与后端“需要用户补充信息”的同名字段语义不同，由适配层隔离，不能直接透传。

范围依据必须来自对应的当前原文或实际引用的历史原文；补全不得引入未引用的六位代码。
依据不等于基金已确认，名称和板块仍由工具匹配。工具异常进入失败分支，不伪装成用户信息不足。
板块候选覆盖不全保留 `candidate/incomplete`，不因数量限制自动要求澄清。

## 规划、执行与回答

Supervisor 提交的任务经过结构、基金代码范围、Agent 类型和依赖图校验。
已确认范围是计划中 `fund_codes` 的权威来源；条件反查使用空 `fund_codes` 交由全局检索。
相同数据源和指标优先合并为批量任务；仅分析上游结果的任务由 `analysis_agent` 执行，必须声明依赖。

调度器通过 `Send` 分发就绪任务，专家节点将结果汇入批次反思，再继续调度或生成答案。
通用金融回答和检索汇总的草稿均先经过合规检查，通过后由 `commit_answer` 归档，再向客户端发布。
拒答、澄清和失败分支直接结束本轮。

新问题在 `route` 清理旧计划、范围和执行结果，保留对话历史与归档。
checkpoint 恢复从待执行节点继续，不重新进行本轮路由。

## SSE 与调用次数

`route_result` 可在入口和 `fund_scope/supervisor` 完成上下文解析后多次发送。
客户端应使用最新值，不能将首个事件视为完整上下文已经确定。
字段契约及其他事件见 [后端 README](../README.md#流式问答)。

本地接受且直接进入下游的请求省去一次前置 LLM 路由阶段。
范围确认、工具调用、规划及其校验重试仍可能包含多次 LLM 调用，因此不能承诺每个问题固定只调用两次 LLM。
本地覆盖率也不等于系统最终的调用节省比例，需计入追问分流和回退。

代码与验证入口：

| 位置 | 职责 |
| --- | --- |
| [`services/local_intent.py`](../app/services/local_intent.py) | 模型按进程惰性加载、缓存及工作线程推理 |
| [`services/router.py`](../app/services/router.py) | 上下文分流、本地适配和 LLM 回退 |
| [`agent/fund_scope_agent.py`](../app/agent/fund_scope_agent.py) | 基金范围确认与上下文解析 |
| [`agent/supervisor.py`](../app/agent/supervisor.py) | 规划、条件澄清与计划校验 |
| [`tests/test_local_intent_integration.py`](../tests/test_local_intent_integration.py) | 分支、上下文校验和前置 LLM 调用次数回归 |
| [`scripts/verify_local_intent.py`](../scripts/verify_local_intent.py) | 真实本地模型检查，不调用外部 LLM |
